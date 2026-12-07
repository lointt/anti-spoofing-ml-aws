"""Production ML Training Pipeline for Anti-Spoofing (Time-Split + MLflow + Quality Gate).

Reads the Gold feature table (from Amazon S3 or local Parquet), trains and compares
3 complementary model paradigms:
  1. Logistic Regression (Linear Supervised Baseline)
  2. Isolation Forest (Unsupervised Anomaly Detection — no labels at fit time)
  3. LightGBM (Non-linear Supervised GBDT — Production Candidate)

Key production safeguards:
  - Strict chronological Time-based Split (70% train / 15% val / 15% test) -> zero leakage
  - Unified scikit-learn Pipeline bundling preprocessing + estimator -> consistent inference
  - Threshold tuned on Validation for target False Positive Rate (FPR <= 1%)
  - Slice-based Recall evaluation per `spoofing_type` + P99 single-row latency benchmark
  - Full experiment tracking in MLflow + Automated Quality Gate exporting Prod Model artifact
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import boto3
import joblib
import lightgbm as lgb
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from anti_spoofing.schema import (
    CATEGORICAL_FEATURES,
    METADATA_ONLY_COLUMNS,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    SpoofingType,
)


def download_s3_prefix(bucket: str, prefix: str, local_dir: Path) -> Path:
    """Download partitioned Parquet files from an S3 prefix (supports SSE-KMS)."""
    local_dir.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3")
    paginator = s3.get_paginator("list_objects_v2")
    downloaded = 0

    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if not key.endswith(".parquet"):
                continue
            rel_path = key[len(prefix) :].lstrip("/")
            dest = local_dir / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, key, str(dest))
            downloaded += 1

    if downloaded == 0:
        raise FileNotFoundError(f"No .parquet files found at s3://{bucket}/{prefix}")
    print(f"Downloaded {downloaded} Gold Parquet files -> {local_dir}")
    return local_dir


def load_gold_dataset(gold_dir: Path) -> pd.DataFrame:
    """Load Gold Parquet dataset and verify feature contract (no leakage columns in features)."""
    overlap = set(MODEL_FEATURES).intersection(METADATA_ONLY_COLUMNS)
    if overlap:
        raise ValueError(f"Data leakage detected! Metadata in MODEL_FEATURES: {overlap}")

    df = pd.read_parquet(gold_dir, engine="pyarrow")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def time_based_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological split (past -> train, middle -> val, future -> test) to prevent leakage."""
    df_sorted = df.sort_values("timestamp").reset_index(drop=True)
    n = len(df_sorted)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_df = df_sorted.iloc[:train_end].copy()
    val_df = df_sorted.iloc[train_end:val_end].copy()
    test_df = df_sorted.iloc[val_end:].copy()
    return train_df, val_df, test_df


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Build reusable ColumnTransformer bundled directly inside each model Pipeline."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="constant", fill_value=-1.0))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("cat", Pipeline(cat_steps), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def get_risk_scores(model_name: str, pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Return continuous spoofing risk score (higher = more likely spoofing) for all 3 models."""
    if model_name == "isolation_forest":
        # Negate decision_function so higher score = stronger anomaly
        return -pipeline.decision_function(X)
    return pipeline.predict_proba(X)[:, 1]


def find_threshold_for_target_fpr(
    y_true: np.ndarray,
    scores: np.ndarray,
    target_fpr: float = 0.01,
) -> float:
    """Select the lowest score threshold whose Validation FPR <= target_fpr (maximizing Recall)."""
    fpr, _tpr, thresholds = roc_curve(y_true, scores)
    valid_idx = np.where(fpr <= target_fpr)[0]
    if len(valid_idx) == 0:
        return float(np.max(scores))
    best_idx = valid_idx[-1]
    return float(thresholds[best_idx])


def benchmark_single_row_latency_ms(
    model_name: str,
    pipeline: Pipeline,
    X_sample: pd.DataFrame,
    n_runs: int = 100,
) -> float:
    """Measure P99 single-event inference latency in milliseconds (ECS Fargate SLA check)."""
    latencies: list[float] = []
    n_available = len(X_sample)
    for i in range(n_runs):
        row = X_sample.iloc[[i % n_available]]
        t0 = time.perf_counter()
        _ = get_risk_scores(model_name, pipeline, row)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return float(np.percentile(latencies, 99))


def evaluate_model(
    model_name: str,
    pipeline: Pipeline,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_fpr: float = 0.01,
) -> tuple[dict[str, float], float]:
    """Tune threshold on Validation (FPR <= target_fpr) and compute all 4 metric groups on Test."""
    X_val = val_df[MODEL_FEATURES]
    y_val = val_df["is_spoofing"].to_numpy()

    X_test = test_df[MODEL_FEATURES]
    y_test = test_df["is_spoofing"].to_numpy()

    val_scores = get_risk_scores(model_name, pipeline, X_val)
    threshold = find_threshold_for_target_fpr(y_val, val_scores, target_fpr=target_fpr)

    test_scores = get_risk_scores(model_name, pipeline, X_test)
    test_preds = (test_scores >= threshold).astype(int)

    tn, fp, _fn, _tp = confusion_matrix(y_test, test_preds, labels=[0, 1]).ravel()
    test_fpr = float(fp / max(fp + tn, 1))

    metrics: dict[str, float] = {
        "pr_auc": float(average_precision_score(y_test, test_scores)),
        "roc_auc": float(roc_auc_score(y_test, test_scores)),
        "threshold": threshold,
        "test_fpr": test_fpr,
        "test_recall": float(recall_score(y_test, test_preds, zero_division=0)),
        "test_precision": float(precision_score(y_test, test_preds, zero_division=0)),
        "test_f1": float(f1_score(y_test, test_preds, zero_division=0)),
        "p99_latency_ms": benchmark_single_row_latency_ms(model_name, pipeline, X_test, n_runs=100),
    }

    # Slice-based Recall per spoofing attack type (metadata-only evaluation!)
    if "spoofing_type" in test_df.columns:
        for st in SpoofingType:
            if st == SpoofingType.NONE:
                continue
            mask = (test_df["spoofing_type"] == st.value).to_numpy()
            if mask.sum() > 0:
                metrics[f"recall_{st.value}"] = float(test_preds[mask].mean())

    return metrics, threshold


def train_and_evaluate_all(
    gold_df: pd.DataFrame,
    output_dir: Path,
    target_fpr: float = 0.01,
    mlflow_tracking_uri: str | None = None,
    experiment_name: str = "anti-spoofing-ml",
    seed: int = 42,
) -> dict[str, Any]:
    """Train all 3 models, track in MLflow, apply Quality Gate, and export Prod Model."""
    train_df, val_df, test_df = time_based_split(gold_df)
    X_train = train_df[MODEL_FEATURES]
    y_train = train_df["is_spoofing"].to_numpy()

    pos_rate = float(y_train.mean())
    scale_pos_weight = float((1.0 - pos_rate) / max(pos_rate, 1e-6))

    print(
        f"Time-based split -> Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,} "
        f"(Train spoofing rate: {pos_rate:.2%})"
    )

    if mlflow_tracking_uri:
        mlflow.set_tracking_uri(mlflow_tracking_uri)
    else:
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(experiment_name)

    models: dict[str, Pipeline] = {
        "logistic_regression": Pipeline(
            [
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                (
                    "estimator",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "isolation_forest": Pipeline(
            [
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                (
                    "estimator",
                    IsolationForest(
                        n_estimators=150,
                        contamination=min(max(pos_rate, 0.01), 0.15),
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "lightgbm": Pipeline(
            [
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "estimator",
                    lgb.LGBMClassifier(
                        n_estimators=250,
                        learning_rate=0.05,
                        num_leaves=31,
                        subsample_for_bin=50000,
                        scale_pos_weight=scale_pos_weight,
                        random_state=seed,
                        n_jobs=-1,
                        verbose=-1,
                    ),
                ),
            ]
        ),
    }

    results: dict[str, dict[str, Any]] = {}

    for name, pipe in models.items():
        with mlflow.start_run(run_name=name):
            mlflow.log_params(
                {
                    "model_name": name,
                    "target_fpr": target_fpr,
                    "n_train": len(train_df),
                    "n_val": len(val_df),
                    "n_test": len(test_df),
                    "n_features": len(MODEL_FEATURES),
                }
            )

            t_start = time.perf_counter()
            if name == "isolation_forest":
                # Unsupervised: fit ONLY on X_train (no labels!)
                pipe.fit(X_train)
            else:
                pipe.fit(X_train, y_train)
            train_sec = time.perf_counter() - t_start

            metrics, threshold = evaluate_model(name, pipe, val_df, test_df, target_fpr=target_fpr)
            metrics["train_time_sec"] = float(train_sec)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                pipe,
                name="model",
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )

            results[name] = {
                "pipeline": pipe,
                "metrics": metrics,
                "threshold": threshold,
            }

            print(
                f"[{name:19s}] PR-AUC={metrics['pr_auc']:.4f} | ROC-AUC={metrics['roc_auc']:.4f} | "
                f"FPR={metrics['test_fpr']:.4f} | Recall@FPR={metrics['test_recall']:.4f} | "
                f"Precision={metrics['test_precision']:.4f} | P99={metrics['p99_latency_ms']:.2f}ms"
            )

    # Automated Quality Gate: prioritize models respecting FPR gate (<= target_fpr + 0.005 margin)
    eligible = [
        (name, info)
        for name, info in results.items()
        if info["metrics"]["test_fpr"] <= target_fpr + 0.005
    ]
    candidates = eligible if eligible else list(results.items())
    winner_name, winner_info = max(
        candidates,
        key=lambda item: (item[1]["metrics"]["test_recall"], item[1]["metrics"]["pr_auc"]),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "prod_model.joblib"
    meta_path = output_dir / "model_metadata.json"

    joblib.dump(winner_info["pipeline"], model_path)

    # Review threshold (moderate risk band below block threshold)
    block_threshold = winner_info["threshold"]
    review_threshold = float(block_threshold * 0.6) if block_threshold > 0 else float(block_threshold - 0.1)

    metadata = {
        "model_name": winner_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_fpr": target_fpr,
        "block_threshold": block_threshold,
        "review_threshold": review_threshold,
        "features": MODEL_FEATURES,
        "metrics": winner_info["metrics"],
        "all_models_summary": {k: v["metrics"] for k, v in results.items()},
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n=== QUALITY GATE WINNER ===")
    print(f"Selected Production Model: {winner_name}")
    print(f"Saved model -> {model_path}")
    print(f"Saved metadata -> {meta_path}")
    return metadata


def upload_artifacts_to_s3(output_dir: Path, bucket: str, prefix: str = "mlflow-artifacts/production") -> None:
    """Upload Production model artifact & metadata to S3."""
    s3 = boto3.client("s3")
    for fname in ("prod_model.joblib", "model_metadata.json"):
        local_file = output_dir / fname
        s3_key = f"{prefix.rstrip('/')}/{fname}"
        s3.upload_file(str(local_file), bucket, s3_key)
        print(f"Uploaded -> s3://{bucket}/{s3_key}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate 3 Anti-Spoofing ML models with MLflow.")
    parser.add_argument("--s3-bucket", type=str, default=os.environ.get("S3_BUCKET", ""))
    parser.add_argument("--s3-gold-prefix", type=str, default="gold/")
    parser.add_argument(
        "--gold-dir",
        type=Path,
        default=Path(os.environ.get("SM_CHANNEL_GOLD", "data/gold")),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("SM_MODEL_DIR", "artifacts")),
    )
    parser.add_argument("--target-fpr", type=float, default=float(os.environ.get("TARGET_FPR", "0.01")))
    parser.add_argument(
        "--mlflow-tracking-uri",
        type=str,
        default=os.environ.get("MLFLOW_TRACKING_URI", None),
    )
    parser.add_argument("--upload-to-s3", action="store_true", help="Upload winning Prod Model to S3 mlflow-artifacts/production/")
    args, _ = parser.parse_known_args()

    # Inside SageMaker Training, SM_CHANNEL_GOLD is already mounted from S3 by SageMaker
    if args.s3_bucket and "SM_CHANNEL_GOLD" not in os.environ:
        download_s3_prefix(args.s3_bucket, args.s3_gold_prefix, args.gold_dir)

    gold_df = load_gold_dataset(args.gold_dir)
    train_and_evaluate_all(
        gold_df=gold_df,
        output_dir=args.output_dir,
        target_fpr=args.target_fpr,
        mlflow_tracking_uri=args.mlflow_tracking_uri,
    )

    if args.upload_to_s3 and args.s3_bucket:
        upload_artifacts_to_s3(args.output_dir, args.s3_bucket)


if __name__ == "__main__":
    main()
