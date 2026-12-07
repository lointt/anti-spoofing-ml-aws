output "lakehouse_bucket_name" {
  description = "S3 Medallion Data Lakehouse bucket name"
  value       = aws_s3_bucket.lakehouse.bucket
}

output "glue_database_name" {
  description = "AWS Glue Data Catalog database name"
  value       = aws_glue_catalog_database.lakehouse.name
}

output "glue_jobs" {
  description = "AWS Glue PySpark ETL job names"
  value = {
    bronze_to_silver = aws_glue_job.bronze_to_silver.name
    silver_to_gold   = aws_glue_job.silver_to_gold.name
  }
}

output "kinesis_stream_name" {
  description = "Kinesis Data Stream for real-time geolocation events"
  value       = aws_kinesis_stream.geo_events.name
}

output "dynamodb_state_table" {
  description = "DynamoDB Online State Store table name"
  value       = aws_dynamodb_table.user_location_state.name
}

output "vpc_id" {
  description = "Multi-AZ Private VPC ID"
  value       = aws_vpc.main.id
}

output "api_gateway_endpoint" {
  description = "Amazon API Gateway (HTTP API) invoke URL"
  value       = aws_apigatewayv2_api.http_api.api_endpoint
}

output "ecr_repository_url" {
  description = "ECR repository URL for FastAPI inference container"
  value       = aws_ecr_repository.inference_api.repository_url
}

output "ecs_cluster_name" {
  description = "ECS Fargate serving cluster name"
  value       = aws_ecs_cluster.serving.name
}

output "sagemaker_execution_role_arn" {
  description = "IAM Execution Role ARN for Amazon SageMaker (Training, MLflow & Model Monitor)"
  value       = aws_iam_role.sagemaker_execution.arn
}

output "sagemaker_mlflow_tracking_server_arn" {
  description = "Amazon SageMaker Managed MLflow Tracking Server ARN"
  value       = aws_sagemaker_mlflow_tracking_server.main.arn
}

output "sns_alerts_topic_arn" {
  description = "Amazon SNS topic ARN for Drift & Latency alerts"
  value       = aws_sns_topic.ml_alerts.arn
}
