"""Canonical event schema and feature contract for Anti-Spoofing ML.

Design principles:
- PII fields (`user_id_hash`, `device_id_hash`) are SHA-256 hashed before ingestion.
- `spoofing_type` is strictly metadata for slice-based error analysis and MUST NEVER
  be passed as a model feature.
- Missing GPS values are explicitly allowed (`Optional[float]`) to reflect real-world
  indoor/permission-denied geolocation traffic.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class IPType(str, Enum):
    RESIDENTIAL = "residential"
    MOBILE = "mobile"
    DATACENTER = "datacenter"
    VPN_PROXY = "vpn_proxy"


class OSType(str, Enum):
    IOS = "iOS"
    ANDROID = "Android"
    WEB = "Web"


class SpoofingType(str, Enum):
    NONE = "none"
    IMPOSSIBLE_TRAVEL = "impossible_travel"
    GPS_IP_MISMATCH = "gps_ip_mismatch"
    BORDER_HOPPING = "border_hopping"
    DEVICE_FARM_FROZEN_GPS = "device_farm_frozen_gps"


class GeolocationEvent(BaseModel):
    """Canonical geolocation check-in event (Bronze layer & Online API payload)."""

    event_id: str = Field(..., description="Unique UUID for deduplication and audit logging")
    user_id_hash: str = Field(..., description="SHA-256 hashed user identifier")
    device_id_hash: str = Field(..., description="SHA-256 hashed device fingerprint")
    timestamp: datetime = Field(..., description="UTC event timestamp")

    # GPS telemetry (nullable in real-world traffic)
    gps_lat: Optional[float] = Field(None, ge=-90.0, le=90.0)
    gps_lon: Optional[float] = Field(None, ge=-180.0, le=180.0)
    gps_accuracy_m: Optional[float] = Field(None, ge=0.0)

    # IP geolocation telemetry
    ip_lat: float = Field(..., ge=-90.0, le=90.0)
    ip_lon: float = Field(..., ge=-180.0, le=180.0)
    ip_accuracy_km: float = Field(..., gt=0.0)
    ip_type: IPType

    # Device & environment signals
    os_type: OSType
    is_emulator: int = Field(..., ge=0, le=1)
    timezone_offset: int = Field(..., ge=-12, le=14, description="Client UTC offset in hours")


class LabeledGeolocationEvent(GeolocationEvent):
    """Offline training/evaluation event with ground truth labels."""

    is_spoofing: int = Field(..., ge=0, le=1)
    spoofing_type: SpoofingType = Field(
        default=SpoofingType.NONE,
        description="Evaluation metadata ONLY — never used as a model feature",
    )


# Explicit feature contract shared between training and online serving
NUMERIC_FEATURES: list[str] = [
    "gps_missing_flag",
    "gps_accuracy_m",
    "ip_accuracy_km",
    "is_emulator",
    "gps_ip_distance_km",
    "gps_ip_mismatch_ratio",
    "velocity_kmh",
    "time_since_last_event_sec",
    "timezone_mismatch_hours",
    "coord_std_last_5",
    "unique_users_per_device_24h",
]

CATEGORICAL_FEATURES: list[str] = [
    "ip_type",
    "os_type",
]

MODEL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

METADATA_ONLY_COLUMNS: set[str] = {
    "event_id",
    "user_id_hash",
    "device_id_hash",
    "timestamp",
    "is_spoofing",
    "spoofing_type",
}


def hash_pii(raw_value: str, salt: str = "geocomply-anti-spoofing-v1") -> str:
    """Deterministically hash PII identifiers using SHA-256."""
    return hashlib.sha256(f"{salt}:{raw_value}".encode("utf-8")).hexdigest()[:16]
