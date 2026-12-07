# ============================================================================
# Streaming Ingestion (Kinesis) + Lakehouse ETL (AWS Glue PySpark + Athena)
# ============================================================================

resource "aws_kinesis_stream" "geo_events" {
  name             = "${var.project_name}-${var.environment}-geo-events"
  shard_count      = var.kinesis_shard_count
  retention_period = 24
  encryption_type  = "KMS"
  kms_key_id       = aws_kms_key.lakehouse.arn
}

# IAM Role for AWS Glue (Least Privilege)
data "aws_iam_policy_document" "glue_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["glue.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "glue_etl" {
  name               = "${var.project_name}-${var.environment}-glue-role"
  assume_role_policy = data.aws_iam_policy_document.glue_assume.json
}

resource "aws_iam_role_policy_attachment" "glue_service" {
  role       = aws_iam_role.glue_etl.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSGlueServiceRole"
}

data "aws_iam_policy_document" "glue_s3_kms" {
  statement {
    actions = [
      "s3:GetObject",
      "s3:PutObject",
      "s3:DeleteObject",
      "s3:ListBucket",
    ]
    resources = [
      aws_s3_bucket.lakehouse.arn,
      "${aws_s3_bucket.lakehouse.arn}/*",
    ]
  }

  statement {
    actions = [
      "kms:Decrypt",
      "kms:Encrypt",
      "kms:GenerateDataKey",
      "kms:DescribeKey",
    ]
    resources = [aws_kms_key.lakehouse.arn]
  }
}

resource "aws_iam_role_policy" "glue_s3_kms" {
  name   = "s3-and-kms-access"
  role   = aws_iam_role.glue_etl.id
  policy = data.aws_iam_policy_document.glue_s3_kms.json
}

# AWS Glue Data Catalog Database
resource "aws_glue_catalog_database" "lakehouse" {
  name        = "${replace(var.project_name, "-", "_")}_lakehouse_${var.environment}"
  description = "Medallion Data Catalog (Bronze/Silver/Gold) for Anti-Spoofing ML"
}

# Upload PySpark ETL scripts to S3 glue-scripts/
resource "aws_s3_object" "bronze_to_silver_script" {
  bucket = aws_s3_bucket.lakehouse.id
  key    = "glue-scripts/bronze_to_silver.py"
  source = "${path.module}/../../glue_jobs/bronze_to_silver.py"
  etag   = filemd5("${path.module}/../../glue_jobs/bronze_to_silver.py")
}

resource "aws_s3_object" "silver_to_gold_script" {
  bucket = aws_s3_bucket.lakehouse.id
  key    = "glue-scripts/silver_to_gold.py"
  source = "${path.module}/../../glue_jobs/silver_to_gold.py"
  etag   = filemd5("${path.module}/../../glue_jobs/silver_to_gold.py")
}

# AWS Glue PySpark Job 1: Bronze -> Silver
resource "aws_glue_job" "bronze_to_silver" {
  name              = "${var.project_name}-${var.environment}-bronze-to-silver"
  role_arn          = aws_iam_role.glue_etl.arn
  glue_version      = "4.0"
  worker_type       = var.glue_worker_type
  number_of_workers = var.glue_number_of_workers

  command {
    name            = "glueetl"
    python_version  = "3"
    script_location = "s3://${aws_s3_bucket.lakehouse.bucket}/${aws_s3_object.bronze_to_silver_script.key}"
  }

  default_arguments = {
    "--job-language"                     = "python"
    "--enable-metrics"                   = "true"
    "--enable-continuous-cloudwatch-log" = "true"
    "--SOURCE_S3_PATH"                   = "s3://${aws_s3_bucket.lakehouse.bucket}/bronze/"
    "--TARGET_S3_PATH"                   = "s3://${aws_s3_bucket.lakehouse.bucket}/silver/"
    "--QUARANTINE_PATH"                  = "s3://${aws_s3_bucket.lakehouse.bucket}/quarantine/bronze_invalid/"
  }
}

# AWS Glue PySpark Job 2: Silver -> Gold (Feature Engineering)
resource "aws_glue_job" "silver_to_gold" {
  name              = "${var.project_name}-${var.environment}-silver-to-gold"
  role_arn          = aws_iam_role.glue_etl.arn
  glue_version      = "4.0"
  worker_type       = var.glue_worker_type
  number_of_workers = var.glue_number_of_workers

  command {
    name            = "glueetl"
    python_version  = "3"
    script_location = "s3://${aws_s3_bucket.lakehouse.bucket}/${aws_s3_object.silver_to_gold_script.key}"
  }

  default_arguments = {
    "--job-language"                     = "python"
    "--enable-metrics"                   = "true"
    "--enable-continuous-cloudwatch-log" = "true"
    "--SOURCE_S3_PATH"                   = "s3://${aws_s3_bucket.lakehouse.bucket}/silver/"
    "--TARGET_S3_PATH"                   = "s3://${aws_s3_bucket.lakehouse.bucket}/gold/"
  }
}

# Glue Crawler for Gold Feature Table (enables instant Athena SQL queries)
resource "aws_glue_crawler" "gold_events" {
  name          = "${var.project_name}-${var.environment}-gold-crawler"
  database_name = aws_glue_catalog_database.lakehouse.name
  role          = aws_iam_role.glue_etl.arn
  table_prefix  = "gold_"

  s3_target {
    path = "s3://${aws_s3_bucket.lakehouse.bucket}/gold/"
  }
}

# Amazon Athena Workgroup for SQL Investigation & Data Validation
resource "aws_athena_workgroup" "anti_spoofing" {
  name = "${var.project_name}-${var.environment}-workgroup"

  configuration {
    enforce_workgroup_configuration = true
    result_configuration {
      output_location = "s3://${aws_s3_bucket.lakehouse.bucket}/athena-results/"
      encryption_configuration {
        encryption_option = "SSE_KMS"
        kms_key_arn       = aws_kms_key.lakehouse.arn
      }
    }
  }
}
