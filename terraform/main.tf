terraform {
  required_version = ">= 1.5.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.5"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

variable "aws_region" {
  description = "Primary AWS region for S3, Glue, Athena, and Lambda (Dubai / me-central-1)"
  type        = string
  default     = "me-central-1"
}

variable "project_name" {
  description = "Project prefix for resource naming"
  type        = string
  default     = "tess-lakehouse"
}

variable "enable_lambda_etl" {
  description = "Enable containerized Lambda function & EventBridge trigger after pushing image to ECR"
  type        = bool
  default     = false
}

variable "lambda_image_tag" {
  description = "Docker image tag in ECR for the weekly ETL Lambda container"
  type        = string
  default     = "latest"
}

resource "random_id" "suffix" {
  byte_length = 4
}

locals {
  buckets = {
    bronze = "${var.project_name}-bronze-${random_id.suffix.hex}"
    silver = "${var.project_name}-silver-${random_id.suffix.hex}"
    gold   = "${var.project_name}-gold-${random_id.suffix.hex}"
  }

  common_tags = {
    Project     = "TESS-Lakehouse"
    Environment = "Portfolio"
    ManagedBy   = "Terraform"
  }
}

# 1. S3 Medallion Buckets (Bronze, Silver, Gold)
resource "aws_s3_bucket" "medallion" {
  for_each      = local.buckets
  bucket        = each.value
  force_destroy = true
  tags          = merge(local.common_tags, { Layer = each.key })
}

resource "aws_s3_bucket_public_access_block" "medallion" {
  for_each = aws_s3_bucket.medallion
  bucket   = each.value.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "medallion" {
  for_each = aws_s3_bucket.medallion
  bucket   = each.value.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

# FinOps Lifecycle Policy: Move raw Bronze CSVs to Standard-IA after 30 days
resource "aws_s3_bucket_lifecycle_configuration" "bronze_finops" {
  bucket = aws_s3_bucket.medallion["bronze"].id

  rule {
    id     = "transition-raw-snapshots-to-ia"
    status = "Enabled"

    filter {}

    transition {
      days          = 30
      storage_class = "STANDARD_IA"
    }

    expiration {
      days = 365
    }
  }
}

# 2. AWS Glue Data Catalog & Crawler
resource "aws_glue_catalog_database" "exoplanets" {
  name        = "tess_lakehouse_db"
  description = "Catalog for NASA Exoplanet Archive and TESS Parquet datasets"
}

resource "aws_iam_role" "glue_crawler_role" {
  name = "${var.project_name}-glue-crawler-role-${random_id.suffix.hex}"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action = "sts:AssumeRole"
      Effect = "Allow"
      Principal = {
        Service = "glue.amazonaws.com"
      }
    }]
  })

  tags = local.common_tags
}

resource "aws_iam_role_policy_attachment" "glue_service" {
  role       = aws_iam_role.glue_crawler_role.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSGlueServiceRole"
}

resource "aws_iam_role_policy" "glue_silver_read" {
  name = "least-privilege-silver-read"
  role = aws_iam_role.glue_crawler_role.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = [
        "s3:GetObject",
        "s3:ListBucket"
      ]
      Resource = [
        aws_s3_bucket.medallion["silver"].arn,
        "${aws_s3_bucket.medallion["silver"].arn}/*"
      ]
    }]
  })
}

resource "aws_glue_crawler" "silver_crawler" {
  name          = "${var.project_name}-silver-crawler"
  database_name = aws_glue_catalog_database.exoplanets.name
  role          = aws_iam_role.glue_crawler_role.arn
  schedule      = "cron(30 6 ? * FRI *)"

  s3_target {
    path = "s3://${aws_s3_bucket.medallion["silver"].bucket}/confirmed_planets/"
  }

  s3_target {
    path = "s3://${aws_s3_bucket.medallion["silver"].bucket}/tess_candidates/"
  }

  s3_target {
    path = "s3://${aws_s3_bucket.medallion["silver"].bucket}/tess_hz_vetted/"
  }

  schema_change_policy {
    delete_behavior = "LOG"
    update_behavior = "UPDATE_IN_DATABASE"
  }

  tags = local.common_tags
}

# 3. Amazon Athena Workgroup with FinOps Scan Guardrail (100 MB limit per query)
resource "aws_athena_workgroup" "analytics" {
  name          = "${var.project_name}-workgroup"
  force_destroy = true

  configuration {
    enforce_workgroup_configuration    = true
    publish_cloudwatch_metrics_enabled = true
    bytes_scanned_cutoff_per_query     = 104857600 # 100 MB FinOps cost guardrail

    result_configuration {
      output_location = "s3://${aws_s3_bucket.medallion["gold"].bucket}/athena-results/"
    }
  }

  tags = local.common_tags
}

# 4. Serverless Weekly ETL: Amazon ECR + Containerized AWS Lambda + EventBridge
resource "aws_ecr_repository" "etl_lambda" {
  name                 = "${var.project_name}-etl"
  image_tag_mutability = "MUTABLE"


  image_scanning_configuration {
    scan_on_push = true
  }

  tags = local.common_tags
}

resource "aws_ecr_lifecycle_policy" "etl_lambda_cleanup" {
  repository = aws_ecr_repository.etl_lambda.name

  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep only the 3 most recent container images (FinOps)"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 3
      }
      action = {
        type = "expire"
      }
    }]
  })
}

resource "aws_iam_role" "lambda_etl_role" {
  name = "${var.project_name}-lambda-etl-role-${random_id.suffix.hex}"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action = "sts:AssumeRole"
      Effect = "Allow"
      Principal = {
        Service = "lambda.amazonaws.com"
      }
    }]
  })

  tags = local.common_tags
}

resource "aws_iam_role_policy_attachment" "lambda_basic_execution" {
  role       = aws_iam_role.lambda_etl_role.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

resource "aws_iam_role_policy" "lambda_medallion_rw" {
  name = "least-privilege-bronze-silver-rw"
  role = aws_iam_role.lambda_etl_role.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = [
        "s3:GetObject",
        "s3:PutObject",
        "s3:ListBucket"
      ]
      Resource = [
        aws_s3_bucket.medallion["bronze"].arn,
        "${aws_s3_bucket.medallion["bronze"].arn}/*",
        aws_s3_bucket.medallion["silver"].arn,
        "${aws_s3_bucket.medallion["silver"].arn}/*"
      ]
    }]
  })
}

resource "aws_lambda_function" "weekly_etl" {
  count         = var.enable_lambda_etl ? 1 : 0
  function_name = "${var.project_name}-weekly-etl"
  role          = aws_iam_role.lambda_etl_role.arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.etl_lambda.repository_url}:${var.lambda_image_tag}"
  timeout       = 300
  memory_size   = 1024

  environment {
    variables = {
      BRONZE_BUCKET_NAME = aws_s3_bucket.medallion["bronze"].bucket
      SILVER_BUCKET_NAME = aws_s3_bucket.medallion["silver"].bucket
    }
  }

  tags = local.common_tags
}

resource "aws_cloudwatch_event_rule" "weekly_friday_etl" {
  count               = var.enable_lambda_etl ? 1 : 0
  name                = "${var.project_name}-weekly-friday-etl"
  description         = "Trigger weekly NASA TAP ingestion & Silver Parquet ETL Fridays at 06:00 UTC"
  schedule_expression = "cron(0 6 ? * FRI *)"
  tags                = local.common_tags
}

resource "aws_cloudwatch_event_target" "weekly_etl_lambda" {
  count     = var.enable_lambda_etl ? 1 : 0
  rule      = aws_cloudwatch_event_rule.weekly_friday_etl[0].name
  target_id = "WeeklyETLLambda"
  arn       = aws_lambda_function.weekly_etl[0].arn
}

resource "aws_lambda_permission" "allow_eventbridge" {
  count         = var.enable_lambda_etl ? 1 : 0
  statement_id  = "AllowExecutionFromEventBridge"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.weekly_etl[0].function_name
  principal     = "events.amazonaws.com"
  source_arn    = aws_cloudwatch_event_rule.weekly_friday_etl[0].arn
}

# Outputs for CLI / GitHub Actions integration
output "bronze_bucket" {
  value = aws_s3_bucket.medallion["bronze"].bucket
}

output "silver_bucket" {
  value = aws_s3_bucket.medallion["silver"].bucket
}

output "gold_bucket" {
  value = aws_s3_bucket.medallion["gold"].bucket
}

output "athena_workgroup" {
  value = aws_athena_workgroup.analytics.name
}

output "ecr_repository_url" {
  value = aws_ecr_repository.etl_lambda.repository_url
}
