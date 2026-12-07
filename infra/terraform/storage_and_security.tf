# ============================================================================
# Security (KMS) & Storage (S3 Medallion Lakehouse + DynamoDB Online State)
# ============================================================================

resource "aws_kms_key" "lakehouse" {
  description             = "${var.project_name}-${var.environment} KMS key for S3 and DynamoDB encryption"
  deletion_window_in_days = 7
  enable_key_rotation     = true
}

resource "aws_kms_alias" "lakehouse" {
  name          = "alias/${var.project_name}-${var.environment}-lakehouse"
  target_key_id = aws_kms_key.lakehouse.key_id
}

# S3 Medallion Data Lakehouse Bucket (bronze/, silver/, gold/, prediction-logs/, mlflow/, glue-scripts/)
resource "aws_s3_bucket" "lakehouse" {
  bucket        = "${var.project_name}-${var.environment}-${data.aws_caller_identity.current.account_id}"
  force_destroy = var.environment == "dev" ? true : false
}

resource "aws_s3_bucket_versioning" "lakehouse" {
  bucket = aws_s3_bucket.lakehouse.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "lakehouse" {
  bucket = aws_s3_bucket.lakehouse.id

  rule {
    apply_server_side_encryption_by_default {
      kms_master_key_id = aws_kms_key.lakehouse.arn
      sse_algorithm     = "aws:kms"
    }
  }
}

resource "aws_s3_bucket_public_access_block" "lakehouse" {
  bucket                  = aws_s3_bucket.lakehouse.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# DynamoDB Online Feature/State Store for Real-Time Streaming Inference (<10ms lookup)
resource "aws_dynamodb_table" "user_location_state" {
  name         = "${var.project_name}-${var.environment}-user-state"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "user_id_hash"

  attribute {
    name = "user_id_hash"
    type = "S"
  }

  server_side_encryption {
    enabled     = true
    kms_key_arn = aws_kms_key.lakehouse.arn
  }

  ttl {
    attribute_name = "expires_at_epoch"
    enabled        = true
  }

  point_in_time_recovery {
    enabled = true
  }
}
