"""Real-time Anti-Spoofing Online Serving API (FastAPI + ECS Fargate + DynamoDB).

Guarantees consistent preprocessing with offline training by importing the exact same
feature functions from `anti_spoofing.features` and using the bundled scikit-learn Pipeline.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from anti_spoofing.features import (
    compute_coord_jitter_std,
    compute_gps_ip_mismatch_ratio,
    compute_timezone_mismatch_hours,
    compute_velocity_kmh,
    haversine_km,
)
from anti_spoofing.schema import GeolocationEvent, MODEL_FEATURES
from anti_spoofing.state_store import (
    DynamoDBStateStore,
    InMemoryStateStore,
    S3PredictionLogger,
    StateStore,
)


class PredictionResponse(BaseModel):
    event_id: str
    spoofing_score: float = Field(..., description="Continuous spoofing risk score")
    decision: str = Field(..., description="allow | review | block")
    model_name: str
    block_threshold: float
    latency_ms: float
    signals: dict[str, Any]


class ModelService:
    """Encapsulates loaded Production model, metadata, state store, and prediction logger."""

    def __init__(
        self,
        model_dir: Path,
        state_store: StateStore,
        prediction_logger: S3PredictionLogger,
    ) -> None:
        self.model_dir = model_dir
        self.state_store = state_store
        self.prediction_logger = prediction_logger

        model_path = model_dir / "prod_model.joblib"
        meta_path = model_dir / "model_metadata.json"
        if not model_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Model artifacts not found in {model_dir}. "
                "Expected prod_model.joblib and model_metadata.json."
            )

        self.pipeline = joblib.load(model_path)
        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self.model_name: str = self.metadata["model_name"]
        self.block_threshold: float = float(self.metadata["block_threshold"])
        self.review_threshold: float = float(self.metadata["review_threshold"])

    def _score_row(self, feature_df: pd.DataFrame) -> float:
        if self.model_name == "isolation_forest":
            return float(-self.pipeline.decision_function(feature_df)[0])
        return float(self.pipeline.predict_proba(feature_df)[:, 1][0])

    def predict(self, event: GeolocationEvent) -> PredictionResponse:
        t0 = time.perf_counter()

        # 1. Lookup prior state from DynamoDB / InMemory store
        ts_epoch = event.timestamp.timestamp()
        prev_state = self.state_store.get_user_state(event.user_id_hash)

        if prev_state and prev_state.last_ts_epoch is not None:
            delta_sec = max(0.0, ts_epoch - prev_state.last_ts_epoch)
            dist_prev = haversine_km(
                prev_state.last_gps_lat,
                prev_state.last_gps_lon,
                event.gps_lat,
                event.gps_lon,
            )
            velocity_kmh = compute_velocity_kmh(dist_prev, delta_sec)
        else:
            delta_sec = -1.0
            velocity_kmh = -1.0

        # 2. Compute all features identically to offline Gold pipeline
        gps_missing_flag = 1 if (event.gps_lat is None or event.gps_lon is None) else 0
        gps_ip_dist = haversine_km(event.gps_lat, event.gps_lon, event.ip_lat, event.ip_lon)
        gps_ip_ratio = compute_gps_ip_mismatch_ratio(gps_ip_dist, event.ip_accuracy_km)
        tz_mismatch = compute_timezone_mismatch_hours(
            event.timezone_offset, event.gps_lon, event.ip_lon
        )

        recent_coords = list(prev_state.recent_coords) if prev_state else []
        if event.gps_lat is not None and event.gps_lon is not None:
            recent_coords.append((event.gps_lat, event.gps_lon))
            recent_coords = recent_coords[-5:]
        coord_std_5 = compute_coord_jitter_std(recent_coords)

        feature_row = {
            "gps_missing_flag": gps_missing_flag,
            "gps_accuracy_m": float(event.gps_accuracy_m) if event.gps_accuracy_m is not None else -1.0,
            "ip_accuracy_km": float(event.ip_accuracy_km),
            "is_emulator": int(event.is_emulator),
            "gps_ip_distance_km": float(gps_ip_dist),
            "gps_ip_mismatch_ratio": float(gps_ip_ratio),
            "velocity_kmh": float(velocity_kmh),
            "time_since_last_event_sec": float(delta_sec),
            "timezone_mismatch_hours": float(tz_mismatch),
            "coord_std_last_5": float(coord_std_5),
            "unique_users_per_device_24h": 1.0,
            "ip_type": event.ip_type.value,
            "os_type": event.os_type.value,
        }
        feature_df = pd.DataFrame([feature_row])[MODEL_FEATURES]

        # 3. Run inference with bundled Pipeline
        score = self._score_row(feature_df)
        if score >= self.block_threshold:
            decision = "block"
        elif score >= self.review_threshold:
            decision = "review"
        else:
            decision = "allow"

        # 4. Update user state in DynamoDB
        self.state_store.update_user_state(
            user_id_hash=event.user_id_hash,
            gps_lat=event.gps_lat,
            gps_lon=event.gps_lon,
            ts_epoch=ts_epoch,
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # 5. Log prediction + feature snapshot to S3 (for QuickSight & Model Monitor)
        self.prediction_logger.log_prediction(
            {
                "event_id": event.event_id,
                "user_id_hash": event.user_id_hash,
                "timestamp": event.timestamp.isoformat(),
                "model_name": self.model_name,
                "spoofing_score": score,
                "decision": decision,
                "latency_ms": latency_ms,
                "features": feature_row,
            }
        )

        return PredictionResponse(
            event_id=event.event_id,
            spoofing_score=round(score, 6),
            decision=decision,
            model_name=self.model_name,
            block_threshold=round(self.block_threshold, 6),
            latency_ms=latency_ms,
            signals={
                "velocity_kmh": round(velocity_kmh, 2),
                "gps_ip_distance_km": round(gps_ip_dist, 2),
                "gps_ip_mismatch_ratio": round(gps_ip_ratio, 2),
                "timezone_mismatch_hours": tz_mismatch,
                "coord_std_last_5": round(coord_std_5, 6),
            },
        )


def create_app(model_service: Optional[ModelService] = None) -> FastAPI:
    """FastAPI app factory supporting dependency injection for clean pytest testing."""
    state: dict[str, Any] = {"service": model_service}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["service"] is None:
            model_dir = Path(os.environ.get("MODEL_DIR", "artifacts"))
            ddb_table = os.environ.get("DYNAMODB_TABLE", "")
            s3_bucket = os.environ.get("S3_BUCKET", "")
            region = os.environ.get("AWS_DEFAULT_REGION", "ap-southeast-1")

            store: StateStore = (
                DynamoDBStateStore(table_name=ddb_table, region_name=region)
                if ddb_table
                else InMemoryStateStore()
            )
            pred_logger = S3PredictionLogger(bucket=s3_bucket or None, region_name=region)
            state["service"] = ModelService(model_dir=model_dir, state_store=store, prediction_logger=pred_logger)
        yield

    app = FastAPI(
        title="Anti-Spoofing ML Online Serving API",
        version="0.1.0",
        description="Real-time Geolocation Spoofing Detection API (ECS Fargate + DynamoDB)",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        svc: Optional[ModelService] = state["service"]
        if svc is None:
            raise HTTPException(status_code=503, detail="Model service not initialized")
        return {
            "status": "ok",
            "model_name": svc.model_name,
            "block_threshold": svc.block_threshold,
            "state_backend": type(svc.state_store).__name__,
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict(event: GeolocationEvent) -> PredictionResponse:
        svc: Optional[ModelService] = state["service"]
        if svc is None:
            raise HTTPException(status_code=503, detail="Model service not initialized")
        return svc.predict(event)

    return app


app = create_app()
