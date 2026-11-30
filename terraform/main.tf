terraform {
  required_version = ">= 1.5.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

variable "aws_region" {
  default = "me-central-1"
}

variable "project_name" {
  default = "tess-lakehouse"
}

resource "random_id" "suffix" {
  byte_length = 4
}

# 1. S3 Medallion Data Lake Buckets (Bronze, Silver, Gold)
resource "aws_s3_bucket" "datalake" {
  for_each      = toset(["bronze", "silver", "gold"])
  bucket        = "${var.project_name}-${each.key}-${random_id.suffix.hex}"
  force_destroy = true
}

resource "aws_s3_bucket_lifecycle_configuration" "bronze_lifecycle" {
  bucket = aws_s3_bucket.datalake["bronze"].id

  rule {
    id     = "archive-old-raw-snapshots"
    status = "Enabled"

    filter {}

    transition {
      days          = 30
      storage_class = "STANDARD_IA"
    }
  }
}

# 2. AWS Glue Data Catalog & Crawler
resource "aws_glue_catalog_database" "astronomy_db" {
  name = "tess_lakehouse_catalog"
}

resource "aws_iam_role" "glue_crawler_role" {
  name = "${var.project_name}-glue-role-${random_id.suffix.hex}"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action = "sts:AssumeRole"
      Effect = "Allow"
      Principal = {
        Service = "://amazonaws.com"
      }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "glue_service" {
  role       = aws_iam_role.glue_crawler_role.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSGlueServiceRole"
}

resource "aws_iam_role_policy" "glue_s3_access" {
  name = "silver-bucket-read"
  role = aws_iam_role.glue_crawler_role.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = ["s3:GetObject", "s3:ListBucket"]
      Resource = [
        aws_s3_bucket.datalake["silver"].arn,
        "${aws_s3_bucket.datalake["silver"].arn}/*"
      ]
    }]
  })
}

resource "aws_glue_crawler" "silver_crawler" {
  database_name = aws_glue_catalog_database.astronomy_db.name
  name          = "${var.project_name}-silver-crawler"
  role          = aws_iam_role.glue_crawler_role.arn

  s3_target {
    path = "s3://${aws_s3_bucket.datalake["silver"].bucket}/exoplanets/"
  }
}

# 3. Amazon Athena Workgroup
resource "aws_athena_workgroup" "astronomy_wg" {
  name          = "${var.project_name}-wg"
  force_destroy = true

  configuration {
    result_configuration {
      output_location = "s3://${aws_s3_bucket.datalake["gold"].bucket}/athena-results/"
    }
  }
}

# 4. EventBridge Weekly Schedule (Fridays 06:00 UTC after NASA Thursday updates)
resource "aws_cloudwatch_event_rule" "weekly_nasa_sync" {
  name                = "${var.project_name}-weekly-friday-sync"
  description         = "Triggers weekly ingestion after NASA Thursday catalog updates"
  schedule_expression = "cron(0 6 ? * FRI *)"
}

output "bronze_bucket" {
  value = aws_s3_bucket.datalake["bronze"].bucket
}

output "silver_bucket" {
  value = aws_s3_bucket.datalake["silver"].bucket
}

output "gold_bucket" {
  value = aws_s3_bucket.datalake["gold"].bucket
}
