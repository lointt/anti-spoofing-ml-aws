# Anti-Spoofing ML System on AWS

Enterprise-grade **Location Spoofing Detection** platform built on AWS, following Medallion Lakehouse best practices (**S3 + AWS Glue PySpark + Amazon Athena + MLflow + ECS Fargate + DynamoDB + Terraform**).

## Architecture Overview

1. **Ingestion (Streaming & Batch):** `Amazon API Gateway` → `Amazon Kinesis Data Streams` → `S3 Bronze` (Hive-partitioned Parquet).
2. **Lakehouse & PySpark Feature Engineering:**
   - `AWS Glue (PySpark)` (`glue_jobs/bronze_to_silver.py`): Schema enforcement, `event_id` deduplication, data quality validation & quarantine.
   - `AWS Glue (PySpark)` (`glue_jobs/silver_to_gold.py`): Time-ordered Spark Window Functions (`velocity_kmh`, `gps_ip_mismatch_ratio`, `coord_std_last_5`, `unique_users_per_device_24h`) with zero future data leakage.
   - `Amazon Athena` (`sql/athena/data_quality_and_investigation.sql`): Ad-hoc SQL validation & anomaly investigation.
3. **Training & Experiment Tracking (Phase 2):** Time-based split, `LightGBM` / `XGBoost` tracked in `MLflow` with threshold tuning targeting **False Positive Rate (FPR) <= 1%**.
4. **Online Serving & Monitoring (Phase 3):** `FastAPI` + `Docker` (`Amazon ECR` → `Amazon ECS Fargate`) backed by `Amazon DynamoDB` (Online State Store) + `Amazon CloudWatch` / `SNS` alerts.
5. **Security & IaC:** All AWS resources provisioned via `Terraform` (`infra/terraform/`) with `AWS KMS` encryption, Least-Privilege `IAM`, and SHA-256 PII hashing.

## Repository Structure

```text
anti-spoofing-ml-aws/
├── infra/terraform/          # Enterprise AWS IaC (S3, KMS, Kinesis, Glue, Athena, DynamoDB, ECR, ECS, CloudWatch)
├── glue_jobs/                # AWS Glue 4.0 PySpark Medallion ETL (Bronze -> Silver -> Gold)
├── sql/athena/               # Amazon Athena SQL queries for data quality & spoofing investigation
├── src/anti_spoofing/        # Shared Python package (schema, deterministic feature math, Bronze generator)
├── tests/                    # Pytest unit tests (leakage checks, feature parity, hard negatives)
└── .github/workflows/ci.yml  # Automated CI (ruff, pytest, terraform validate)
```

## Quick Start

```bash
# 1. Install package with dev dependencies
pip install -e ".[dev]"

# 2. Run unit tests
pytest -v

# 3. Generate realistic Bronze dataset (with Hard Negatives + 4 Spoofing Attacks)
python -m anti_spoofing.data_generator --n-users 500 --events-per-user 20 --output-dir data/bronze

# 4. Validate Terraform infrastructure
cd infra/terraform
terraform init -backend=false
terraform validate
```
