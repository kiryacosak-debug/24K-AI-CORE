terraform {
  required_version = ">= 1.6.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.40, < 7.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

variable "aws_region" {
  description = "AWS region for the private 24K CORE asset bucket."
  type        = string
}

variable "bucket_name" {
  description = "Globally unique private asset bucket name."
  type        = string
}

variable "force_destroy" {
  description = "Must remain false for production; true is only for disposable development buckets."
  type        = bool
  default     = false
}

resource "aws_s3_bucket" "core_private_assets" {
  bucket        = var.bucket_name
  force_destroy = var.force_destroy

  lifecycle {
    prevent_destroy = true
  }

  tags = {
    Application = "24K-AI-CORE"
    DataClass   = "PrivateUserMedia"
    ManagedBy   = "Terraform"
  }
}

resource "aws_s3_bucket_ownership_controls" "core_private_assets" {
  bucket = aws_s3_bucket.core_private_assets.id
  rule {
    object_ownership = "BucketOwnerEnforced"
  }
}

resource "aws_s3_bucket_public_access_block" "core_private_assets" {
  bucket                  = aws_s3_bucket.core_private_assets.id
  block_public_acls       = true
  ignore_public_acls      = true
  block_public_policy     = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_versioning" "core_private_assets" {
  bucket = aws_s3_bucket.core_private_assets.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "core_private_assets" {
  bucket = aws_s3_bucket.core_private_assets.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
    bucket_key_enabled = true
  }
}

data "aws_iam_policy_document" "tls_only" {
  statement {
    sid    = "DenyInsecureTransport"
    effect = "Deny"
    principals {
      type        = "*"
      identifiers = ["*"]
    }
    actions   = ["s3:*"]
    resources = [
      aws_s3_bucket.core_private_assets.arn,
      "${aws_s3_bucket.core_private_assets.arn}/*"
    ]
    condition {
      test     = "Bool"
      variable = "aws:SecureTransport"
      values   = ["false"]
    }
  }
}

resource "aws_s3_bucket_policy" "tls_only" {
  bucket = aws_s3_bucket.core_private_assets.id
  policy = data.aws_iam_policy_document.tls_only.json
}

output "private_asset_bucket" {
  description = "Set CORE_PRIVATE_ASSET_BUCKET to this value."
  value       = aws_s3_bucket.core_private_assets.bucket
}

output "private_asset_bucket_arn" {
  value = aws_s3_bucket.core_private_assets.arn
}
