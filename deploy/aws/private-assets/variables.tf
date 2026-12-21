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
