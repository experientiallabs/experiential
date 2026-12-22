variable "account_id" {
  description = "The dedicated CI AWS account (never production)."
  type        = string
}

variable "region" {
  type    = string
  default = "us-west-2"
}

variable "prefix" {
  description = "Name prefix for every resource the module creates."
  type        = string
  default     = "ci-runners"
}

variable "repository" {
  description = "owner/name of the one repository these runners serve."
  type        = string
}

variable "runner_group_name" {
  description = "Org runner group limited to that repository (create it first)."
  type        = string
  default     = "ci-runners"
}

variable "runner_label" {
  description = "The label jobs put in runs-on (and the value of the routing variable)."
  type        = string
  default     = "ci-8vcpu"
}

variable "image_name_prefix" {
  description = "Must match ami_name_prefix in runner-image.pkr.hcl."
  type        = string
  default     = "ci-runner-ubuntu-noble"
}

variable "github_app_id" {
  type = string
}

variable "github_app_key_ssm" {
  type    = string
  default = "/ci-runners/github-app/key-base64"
}

variable "github_app_webhook_secret_ssm" {
  type    = string
  default = "/ci-runners/github-app/webhook-secret"
}

variable "vpc_id" {
  description = "A VPC with public subnets (the account's default VPC works)."
  type        = string
}

variable "subnet_ids" {
  type = list(string)
}

variable "runners_maximum_count" {
  description = "Size to measured peak concurrent jobs; the vCPU quotas bound it too."
  type        = number
  default     = 100
}

variable "capacity_type" {
  description = "spot (with on-demand failover) or on-demand."
  type        = string
  default     = "spot"
  validation {
    condition     = contains(["on-demand", "spot"], var.capacity_type)
    error_message = "capacity_type must be on-demand or spot."
  }
}
