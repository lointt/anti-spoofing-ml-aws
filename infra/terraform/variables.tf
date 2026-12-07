variable "project_name" {
  description = "Project prefix for all AWS resources"
  type        = string
  default     = "anti-spoofing-ml"
}

variable "environment" {
  description = "Deployment environment (dev, staging, prod)"
  type        = string
  default     = "dev"
}

variable "aws_region" {
  description = "AWS region for deployment"
  type        = string
  default     = "ap-southeast-1"
}

variable "glue_worker_type" {
  description = "AWS Glue worker type (G.1X or G.2X)"
  type        = string
  default     = "G.1X"
}

variable "glue_number_of_workers" {
  description = "Number of DPUs/workers for AWS Glue PySpark jobs"
  type        = number
  default     = 2
}

variable "kinesis_shard_count" {
  description = "Number of shards for Kinesis Data Stream"
  type        = number
  default     = 1
}

variable "vpc_cidr" {
  description = "CIDR block for the Multi-AZ Private VPC"
  type        = string
  default     = "10.20.0.0/16"
}

variable "enable_interface_vpc_endpoints" {
  description = "Create Interface VPC Endpoints (ecr.api, ecr.dkr, logs) for air-gapped Private Subnets (hourly cost ~$0.01/hr each)"
  type        = bool
  default     = false
}

variable "enable_ecs_service" {
  description = "Deploy ECS Fargate Multi-AZ Serving Service (enable after first Docker image is pushed to ECR)"
  type        = bool
  default     = false
}

variable "serving_image_tag" {
  description = "Immutable Docker image tag in ECR to deploy to ECS Fargate"
  type        = string
  default     = "latest"
}

variable "ecs_desired_count" {
  description = "Number of ECS Fargate serving tasks across AZ-a and AZ-b"
  type        = number
  default     = 2
}
