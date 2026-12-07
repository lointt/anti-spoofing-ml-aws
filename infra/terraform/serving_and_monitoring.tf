# ============================================================================
# Online Serving (ECR + ECS Fargate), Offline ML (SageMaker IAM),
# and Production Monitoring (CloudWatch Alarm -> SNS & EventBridge)
# ============================================================================

resource "aws_ecr_repository" "inference_api" {
  name                 = "${var.project_name}-${var.environment}-inference"
  image_tag_mutability = "IMMUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }

  encryption_configuration {
    encryption_type = "KMS"
    kms_key         = aws_kms_key.lakehouse.arn
  }
}

resource "aws_ecs_cluster" "serving" {
  name = "${var.project_name}-${var.environment}-serving-cluster"

  setting {
    name  = "containerInsights"
    value = "enabled"
  }
}

resource "aws_cloudwatch_log_group" "inference_api" {
  name              = "/ecs/${var.project_name}-${var.environment}-inference"
  retention_in_days = 30
}

resource "aws_sns_topic" "ml_alerts" {
  name              = "${var.project_name}-${var.environment}-alerts"
  kms_master_key_id = aws_kms_key.lakehouse.id
}

# IAM Execution & Task Role for ECS Fargate Online Serving
data "aws_iam_policy_document" "ecs_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "ecs_execution" {
  name               = "${var.project_name}-${var.environment}-ecs-exec-role"
  assume_role_policy = data.aws_iam_policy_document.ecs_assume.json
}

resource "aws_iam_role_policy_attachment" "ecs_execution_managed" {
  role       = aws_iam_role.ecs_execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

resource "aws_iam_role" "ecs_task" {
  name               = "${var.project_name}-${var.environment}-ecs-task-role"
  assume_role_policy = data.aws_iam_policy_document.ecs_assume.json
}

data "aws_iam_policy_document" "ecs_task_access" {
  statement {
    actions = [
      "dynamodb:GetItem",
      "dynamodb:PutItem",
      "dynamodb:UpdateItem",
    ]
    resources = [aws_dynamodb_table.user_location_state.arn]
  }

  statement {
    actions = [
      "s3:GetObject",
      "s3:PutObject",
    ]
    resources = [
      "${aws_s3_bucket.lakehouse.arn}/mlflow-artifacts/*",
      "${aws_s3_bucket.lakehouse.arn}/prediction-logs/*",
    ]
  }

  statement {
    actions = [
      "kms:Decrypt",
      "kms:Encrypt",
      "kms:GenerateDataKey",
    ]
    resources = [aws_kms_key.lakehouse.arn]
  }
}

resource "aws_iam_role_policy" "ecs_task_access" {
  name   = "dynamodb-s3-kms-access"
  role   = aws_iam_role.ecs_task.id
  policy = data.aws_iam_policy_document.ecs_task_access.json
}

# ECS Fargate Task Definition & Multi-AZ Service (Private Subnets AZ-a & AZ-b)
resource "aws_ecs_task_definition" "serving" {
  family                   = "${var.project_name}-${var.environment}-serving"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = "512"
  memory                   = "1024"
  execution_role_arn       = aws_iam_role.ecs_execution.arn
  task_role_arn            = aws_iam_role.ecs_task.arn

  container_definitions = jsonencode([
    {
      name      = "anti-spoofing-api"
      image     = "${aws_ecr_repository.inference_api.repository_url}:${var.serving_image_tag}"
      essential = true
      portMappings = [
        {
          containerPort = 8000
          hostPort      = 8000
          protocol      = "tcp"
        }
      ]
      environment = [
        { name = "DYNAMODB_TABLE", value = aws_dynamodb_table.user_location_state.name },
        { name = "S3_BUCKET", value = aws_s3_bucket.lakehouse.bucket },
        { name = "AWS_DEFAULT_REGION", value = var.aws_region },
        { name = "MODEL_DIR", value = "/app/artifacts" }
      ]
      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = aws_cloudwatch_log_group.inference_api.name
          "awslogs-region"        = var.aws_region
          "awslogs-stream-prefix" = "api"
        }
      }
    }
  ])
}

resource "aws_ecs_service" "serving" {
  count                              = var.enable_ecs_service ? 1 : 0
  name                               = "${var.project_name}-${var.environment}-serving-service"
  cluster                            = aws_ecs_cluster.serving.id
  task_definition                    = aws_ecs_task_definition.serving.arn
  desired_count                      = var.ecs_desired_count
  launch_type                        = "FARGATE"
  deployment_minimum_healthy_percent = 100
  deployment_maximum_percent         = 200

  network_configuration {
    subnets          = [aws_subnet.private_a.id, aws_subnet.private_b.id]
    security_groups  = [aws_security_group.ecs_serving.id]
    assign_public_ip = false
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.ecs_serving.arn
    container_name   = "anti-spoofing-api"
    container_port   = 8000
  }

  lifecycle {
    ignore_changes = [task_definition]
  }
}

# ============================================================================
# Offline ML Plane: Amazon SageMaker (Training, Managed MLflow & Model Monitor)
# ============================================================================

data "aws_iam_policy_document" "sagemaker_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["sagemaker.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "sagemaker_execution" {
  name               = "${var.project_name}-${var.environment}-sagemaker-role"
  assume_role_policy = data.aws_iam_policy_document.sagemaker_assume.json
}

data "aws_iam_policy_document" "sagemaker_access" {
  statement {
    actions = [
      "s3:GetObject",
      "s3:PutObject",
      "s3:DeleteObject",
      "s3:ListBucket",
      "s3:GetBucketLocation",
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

  statement {
    actions = [
      "ecr:GetAuthorizationToken",
      "ecr:BatchCheckLayerAvailability",
      "ecr:GetDownloadUrlForLayer",
      "ecr:BatchGetImage",
    ]
    resources = ["*"]
  }

  statement {
    actions = [
      "sagemaker-mlflow:*",
      "sagemaker:AddTags",
      "sagemaker:CreateModelPackageGroup",
      "sagemaker:CreateModelPackage",
      "sagemaker:UpdateModelPackage",
      "sagemaker:DescribeModelPackageGroup",
      "sagemaker:DescribeModelPackage",
      "cloudwatch:PutMetricData",
      "logs:CreateLogGroup",
      "logs:CreateLogStream",
      "logs:PutLogEvents",
      "logs:DescribeLogStreams",
    ]
    resources = ["*"]
  }
}

resource "aws_iam_role_policy" "sagemaker_access" {
  name   = "s3-kms-cloudwatch-access"
  role   = aws_iam_role.sagemaker_execution.id
  policy = data.aws_iam_policy_document.sagemaker_access.json
}

# Amazon SageMaker Managed MLflow Tracking Server
resource "aws_sagemaker_mlflow_tracking_server" "main" {
  tracking_server_name         = "${var.project_name}-${var.environment}-mlflow"
  role_arn                     = aws_iam_role.sagemaker_execution.arn
  artifact_store_uri           = "s3://${aws_s3_bucket.lakehouse.bucket}/mlflow-artifacts/"
  tracking_server_size         = "Small"
  automatic_model_registration = true
}

# ============================================================================
# Data Drift Alarm (CloudWatch -> SNS Alert & EventBridge Retrain Trigger)
# ============================================================================

resource "aws_cloudwatch_metric_alarm" "data_drift_psi" {
  alarm_name          = "${var.project_name}-${var.environment}-data-drift-psi"
  alarm_description   = "Triggers when Population Stability Index (PSI) >= 0.2"
  comparison_operator = "GreaterThanOrEqualToThreshold"
  evaluation_periods  = 1
  metric_name         = "FeaturePSI"
  namespace           = "AntiSpoofingML/ModelMonitor"
  period              = 3600
  statistic           = "Maximum"
  threshold           = 0.2
  treat_missing_data  = "notBreaching"

  alarm_actions = [aws_sns_topic.ml_alerts.arn]
}

resource "aws_cloudwatch_event_rule" "drift_alarm_trigger" {
  name        = "${var.project_name}-${var.environment}-drift-retrain-rule"
  description = "Captures CloudWatch Alarm State Change (ALARM) to trigger SageMaker retraining"

  event_pattern = jsonencode({
    source      = ["aws.cloudwatch"]
    detail-type = ["CloudWatch Alarm State Change"]
    detail = {
      alarmName = [aws_cloudwatch_metric_alarm.data_drift_psi.alarm_name]
      state = {
        value = ["ALARM"]
      }
    }
  })
}
