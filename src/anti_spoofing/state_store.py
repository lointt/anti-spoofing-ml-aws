"""Online Feature/State Store (Amazon DynamoDB) and S3 Prediction Logger.

Provides:
- `DynamoDBStateStore`: Sub-10ms online lookup/update of user's last-known GPS & recent
  coordinates via Gateway VPC Endpoint, with automatic 30-day TTL cleanup.
- `InMemoryStateStore`: Identical interface for fast local testing & pytest CI.
- `S3PredictionLogger`: Writes structured JSON prediction logs + feature snapshots to
  `s3://<bucket>/prediction-logs/year=.../month=.../day=.../` for QuickSight & Model Monitor.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Optional, Protocol

import boto3

logger = logging.getLogger(__name__)

TTL_SECONDS_30_DAYS = 30 * 24 * 3600


@dataclass
class UserLocationState:
    user_id_hash: str
    last_gps_lat: Optional[float] = None
    last_gps_lon: Optional[float] = None
    last_ts_epoch: Optional[float] = None
    recent_coords: list[tuple[float, float]] = field(default_factory=list)


class StateStore(Protocol):
    def get_user_state(self, user_id_hash: str) -> Optional[UserLocationState]: ...
    def update_user_state(
        self,
        user_id_hash: str,
        gps_lat: Optional[float],
        gps_lon: Optional[float],
        ts_epoch: float,
    ) -> None: ...


class InMemoryStateStore:
    """Thread-safe-enough local state store mirroring DynamoDB behavior for dev & pytest."""

    def __init__(self) -> None:
        self._store: dict[str, UserLocationState] = {}

    def get_user_state(self, user_id_hash: str) -> Optional[UserLocationState]:
        return self._store.get(user_id_hash)

    def update_user_state(
        self,
        user_id_hash: str,
        gps_lat: Optional[float],
        gps_lon: Optional[float],
        ts_epoch: float,
    ) -> None:
        existing = self._store.get(user_id_hash)
        coords = list(existing.recent_coords) if existing else []
        if gps_lat is not None and gps_lon is not None:
            coords.append((gps_lat, gps_lon))
            coords = coords[-5:]

        self._store[user_id_hash] = UserLocationState(
            user_id_hash=user_id_hash,
            last_gps_lat=gps_lat if gps_lat is not None else (existing.last_gps_lat if existing else None),
            last_gps_lon=gps_lon if gps_lon is not None else (existing.last_gps_lon if existing else None),
            last_ts_epoch=ts_epoch,
            recent_coords=coords,
        )


class DynamoDBStateStore:
    """Production Online State Store backed by Amazon DynamoDB (PAY_PER_REQUEST + TTL)."""

    def __init__(self, table_name: str, region_name: str = "ap-southeast-1") -> None:
        self.table_name = table_name
        self._table = boto3.resource("dynamodb", region_name=region_name).Table(table_name)

    def get_user_state(self, user_id_hash: str) -> Optional[UserLocationState]:
        resp = self._table.get_item(Key={"user_id_hash": user_id_hash})
        item = resp.get("Item")
        if not item:
            return None

        coords_raw = item.get("recent_coords", [])
        coords = [(float(c[0]), float(c[1])) for c in coords_raw if len(c) == 2]
        return UserLocationState(
            user_id_hash=user_id_hash,
            last_gps_lat=float(item["last_gps_lat"]) if "last_gps_lat" in item else None,
            last_gps_lon=float(item["last_gps_lon"]) if "last_gps_lon" in item else None,
            last_ts_epoch=float(item["last_ts_epoch"]) if "last_ts_epoch" in item else None,
            recent_coords=coords,
        )

    def update_user_state(
        self,
        user_id_hash: str,
        gps_lat: Optional[float],
        gps_lon: Optional[float],
        ts_epoch: float,
    ) -> None:
        existing = self.get_user_state(user_id_hash)
        coords = list(existing.recent_coords) if existing else []
        if gps_lat is not None and gps_lon is not None:
            coords.append((gps_lat, gps_lon))
            coords = coords[-5:]

        item: dict[str, Any] = {
            "user_id_hash": user_id_hash,
            "last_ts_epoch": Decimal(str(round(ts_epoch, 3))),
            "recent_coords": [[Decimal(str(round(lat, 6))), Decimal(str(round(lon, 6)))] for lat, lon in coords],
            "expires_at_epoch": int(time.time()) + TTL_SECONDS_30_DAYS,
        }
        final_lat = gps_lat if gps_lat is not None else (existing.last_gps_lat if existing else None)
        final_lon = gps_lon if gps_lon is not None else (existing.last_gps_lon if existing else None)
        if final_lat is not None and final_lon is not None:
            item["last_gps_lat"] = Decimal(str(round(final_lat, 6)))
            item["last_gps_lon"] = Decimal(str(round(final_lon, 6)))

        self._table.put_item(Item=item)


class S3PredictionLogger:
    """Logs prediction score, decision, and feature snapshot to S3 for QuickSight & Model Monitor."""

    def __init__(
        self,
        bucket: Optional[str],
        prefix: str = "prediction-logs",
        region_name: str = "ap-southeast-1",
    ) -> None:
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self._s3 = boto3.client("s3", region_name=region_name) if bucket else None

    def log_prediction(self, record: dict[str, Any]) -> None:
        if not self._s3 or not self.bucket:
            return
        try:
            now = datetime.now(timezone.utc)
            event_id = record.get("event_id", str(int(time.time() * 1000)))
            key = (
                f"{self.prefix}/year={now.year:04d}/month={now.month:02d}/"
                f"day={now.day:02d}/{event_id}.json"
            )
            self._s3.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=json.dumps(record, default=str).encode("utf-8"),
                ContentType="application/json",
            )
        except Exception as exc:  # pragma: no cover - never fail online prediction on logging error
            logger.warning("Failed to write prediction log to S3: %s", exc)
