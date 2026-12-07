"""Unit tests for the training pipeline (time-based split, FPR threshold tuning, end-to-end)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from anti_spoofing.schema import IPType, OSType, SpoofingType
from anti_spoofing.train import (
    find_threshold_for_target_fpr,
    time_based_split,
    train_and_evaluate_all,
)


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


def test_time_based_split_has_no_temporal_leakage() -> None:
    df = _make_sample_gold_df(200)
    train_df, val_df, test_df = time_based_split(df, train_frac=0.7, val_frac=0.15)
    assert len(train_df) == 140
    assert len(val_df) == 30
    assert len(test_df) == 30
    assert train_df["timestamp"].max() <= val_df["timestamp"].min()
    assert val_df["timestamp"].max() <= test_df["timestamp"].min()


def test_find_threshold_respects_target_fpr() -> None:
    y = np.array([0] * 100 + [1] * 20)
    scores = np.concatenate([np.linspace(0.0, 0.5, 100), np.linspace(0.45, 0.99, 20)])
    thr = find_threshold_for_target_fpr(y, scores, target_fpr=0.01)
    fpr = ((scores >= thr) & (y == 0)).sum() / (y == 0).sum()
    assert fpr <= 0.01


def test_train_and_evaluate_all_exports_prod_model(tmp_path) -> None:
    gold_df = _make_sample_gold_df(800)
    out_dir = tmp_path / "artifacts"
    mlflow_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

    metadata = train_and_evaluate_all(
        gold_df=gold_df,
        output_dir=out_dir,
        target_fpr=0.01,
        mlflow_tracking_uri=mlflow_uri,
        experiment_name="test-anti-spoofing",
    )

    assert (out_dir / "prod_model.joblib").exists()
    assert (out_dir / "model_metadata.json").exists()
    assert metadata["model_name"] in {"logistic_regression", "isolation_forest", "lightgbm"}
    assert set(metadata["all_models_summary"].keys()) == {
        "logistic_regression",
        "isolation_forest",
        "lightgbm",
    }
