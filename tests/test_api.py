"""Unit tests for Online Serving ModelService & FastAPI endpoints."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from anti_spoofing.api import ModelService, create_app
from anti_spoofing.schema import GeolocationEvent, IPType, OSType, SpoofingType
from anti_spoofing.state_store import InMemoryStateStore, S3PredictionLogger
from anti_spoofing.train import train_and_evaluate_all


def _make_sample_gold_df(n_rows: int = 800, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    is_spoof = (rng.random(n_rows) < 0.08).astype(int)
    rows = []
    for i in range(n_rows):
        spoof = int(is_spoof[i])
        rows.append(
            {
                "event_id": f"ev_{i}",
                "user_id_hash": f"u_{i % 50}",
                "device_id_hash": f"d_{i % 50}",
                "timestamp": base + timedelta(minutes=10 * i),
                "gps_missing_flag": 0,
                "gps_accuracy_m": 1.0 if spoof else float(rng.uniform(8.0, 30.0)),
                "ip_accuracy_km": 10.0 if spoof else float(rng.uniform(10.0, 120.0)),
                "is_emulator": 1 if (spoof and rng.random() < 0.6) else 0,
                "gps_ip_distance_km": float(rng.uniform(500, 3000)) if spoof else float(rng.uniform(1, 40)),
                "gps_ip_mismatch_ratio": float(rng.uniform(20, 200)) if spoof else float(rng.uniform(0.1, 1.5)),
                "velocity_kmh": float(rng.uniform(1500, 8000)) if spoof else float(rng.uniform(0, 60)),
                "time_since_last_event_sec": float(rng.uniform(60, 3600)),
                "timezone_mismatch_hours": 6.0 if spoof else 0.0,
                "coord_std_last_5": 0.0 if spoof else float(rng.uniform(0.0001, 0.01)),
                "unique_users_per_device_24h": 4.0 if spoof else 1.0,
                "ip_type": IPType.DATACENTER.value if spoof else IPType.RESIDENTIAL.value,
                "os_type": OSType.ANDROID.value,
                "is_spoofing": spoof,
                "spoofing_type": SpoofingType.IMPOSSIBLE_TRAVEL.value if spoof else SpoofingType.NONE.value,
            }
        )
    return pd.DataFrame(rows)


def test_online_serving_detects_impossible_travel_and_updates_state(tmp_path) -> None:
    # 1. Train a lightweight test Prod Model into tmp_path/artifacts
    gold_df = _make_sample_gold_df(800, seed=42)
    model_dir = tmp_path / "artifacts"
    mlflow_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    train_and_evaluate_all(
        gold_df=gold_df,
        output_dir=model_dir,
        target_fpr=0.01,
        mlflow_tracking_uri=mlflow_uri,
        experiment_name="test-api-serving",
    )

    store = InMemoryStateStore()
    logger = S3PredictionLogger(bucket=None)  # Local no-op S3 logger
    svc = ModelService(model_dir=model_dir, state_store=store, prediction_logger=logger)

    t0 = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)

    # 2. First check-in: legitimate user in New York
    ev1 = GeolocationEvent(
        event_id="evt-001",
        user_id_hash="user_abc123",
        device_id_hash="dev_abc123",
        timestamp=t0,
        gps_lat=40.7128,
        gps_lon=-74.0060,
        gps_accuracy_m=15.0,
        ip_lat=40.7200,
        ip_lon=-74.0100,
        ip_accuracy_km=20.0,
        ip_type=IPType.RESIDENTIAL,
        os_type=OSType.IOS,
        is_emulator=0,
        timezone_offset=-5,
    )
    res1 = svc.predict(ev1)
    assert res1.decision == "allow"
    assert res1.signals["velocity_kmh"] == -1.0  # No prior history
    assert store.get_user_state("user_abc123") is not None

    # 3. Second check-in 3 minutes later: impossible jump to Las Vegas + datacenter + emulator
    ev2 = GeolocationEvent(
        event_id="evt-002",
        user_id_hash="user_abc123",
        device_id_hash="dev_abc123",
        timestamp=t0 + timedelta(minutes=3),
        gps_lat=36.1699,
        gps_lon=-115.1398,
        gps_accuracy_m=1.0,
        ip_lat=10.8231,
        ip_lon=106.6297,
        ip_accuracy_km=10.0,
        ip_type=IPType.DATACENTER,
        os_type=OSType.ANDROID,
        is_emulator=1,
        timezone_offset=7,
    )
    res2 = svc.predict(ev2)
    assert res2.signals["velocity_kmh"] > 50000.0
    assert res2.signals["gps_ip_mismatch_ratio"] > 100.0
    assert res2.decision == "block"
    assert res2.latency_ms >= 0.0

    # 4. Verify FastAPI app factory mounts /health and /predict routes
    app = create_app(model_service=svc)
    route_paths = {route.path for route in app.routes}
    assert "/health" in route_paths
    assert "/predict" in route_paths
