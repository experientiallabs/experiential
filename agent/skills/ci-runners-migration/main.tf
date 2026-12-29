# Ephemeral self-hosted GitHub Actions runners on EC2: one fresh instance per
# job, created when the job is queued and destroyed when it ends. Scaled by the
# open-source github-aws-runners module (MIT) from a GitHub App's workflow_job
# webhook. Fill in variables.tf; see SKILL.md for the whole procedure.

terraform {
  required_version = ">= 1.7.0"
  required_providers {
    aws    = { source = "hashicorp/aws", version = "~> 6.0" }
    random = { source = "hashicorp/random", version = "~> 3.6" }
  }
  backend "s3" {} # bucket, key and region at `terraform init -backend-config=...`
}

provider "aws" {
  region              = var.region
  allowed_account_ids = [var.account_id]
  default_tags { tags = { service = "ci-runners", managed-by = "terraform" } }
}

# The App's key (base64 PEM) and webhook secret live in SSM SecureString
# parameters, never in variables or tfvars.
data "aws_ssm_parameter" "app_key" {
  name = var.github_app_key_ssm
}

data "aws_ssm_parameter" "webhook_secret" {
  name = var.github_app_webhook_secret_ssm
}

locals {
  github_app = {
    id             = var.github_app_id
    key_base64     = data.aws_ssm_parameter.app_key.value
    webhook_secret = data.aws_ssm_parameter.webhook_secret.value
  }
}

module "runners" {
  # Pin an exact release at least two weeks old, the same one fetch_upstream.sh uses.
  source = "github.com/github-aws-runners/terraform-aws-github-runner?ref=v8.1.0"

  prefix     = var.prefix
  aws_region = var.region
  vpc_id     = var.vpc_id
  subnet_ids = var.subnet_ids
  # Public subnets with a public IP for egress and no inbound rule: no NAT gateway.
  associate_public_ipv4_address = true

  github_app                  = local.github_app
  enable_organization_runners = true
  repository_white_list       = [var.repository]
  # An org runner group limited to the one repository: in the Default group,
  # another repository's job with the same label could land on these runners.
  runner_group_name               = var.runner_group_name
  create_service_linked_role_spot = false # create AWSServiceRoleForEC2Spot once by hand

  # Lambda zips of the same release, fetched and attestation-verified by fetch_upstream.sh.
  webhook_lambda_zip                = "${path.module}/lambdas/webhook.zip"
  runners_lambda_zip                = "${path.module}/lambdas/runners.zip"
  runner_binaries_syncer_lambda_zip = "${path.module}/lambdas/runner-binaries-syncer.zip"

  # One job per machine.
  enable_ephemeral_runners = true
  enable_job_queued_check  = true
  delay_webhook_event      = 0
  # A queued job whose runner request was lost is re-checked up to three times;
  # with one attempt, jobs got stranded in the queue.
  job_retry = {
    enable           = true
    max_attempts     = 3
    delay_in_seconds = 90
  }

  # 8 vCPU across eight families so spot finds capacity. Spot first (its own
  # vCPU quota), falling back to on-demand when spot is full or unavailable.
  runner_extra_labels           = [var.runner_label]
  instance_types                = ["c7i.2xlarge", "c7a.2xlarge", "m7i.2xlarge", "m7a.2xlarge", "c6i.2xlarge", "c6a.2xlarge", "m6i.2xlarge", "m6a.2xlarge"]
  instance_target_capacity_type = var.capacity_type
  instance_allocation_strategy  = var.capacity_type == "spot" ? "price-capacity-optimized" : "lowest-price"
  enable_runner_on_demand_failover_for_errors = var.capacity_type == "spot" ? [
    "InsufficientInstanceCapacity",
    "MaxSpotInstanceCountExceeded",
    "UnfulfillableCapacity",
  ] : []

  # Keep one machine size per label. A smaller pool needs its own runner group or label.
  enable_dynamic_labels = false

  runners_maximum_count = var.runners_maximum_count
  # Allow concurrent launches during bursts. Size this with the account quota.
  scale_up_reserved_concurrent_executions = 10
  scale_down_schedule_expression          = "cron(* * * * ? *)"

  # The pre-built image (runner-image.pkr.hcl): Docker with buildx and compose,
  # build tools, the AWS CLI and the runner already installed, so a job starts
  # in about 35 s. Terraform pins the newest matching image at apply time.
  runner_os = "linux"
  # Root, as on CodeBuild: some scripts and tests assume it. Each instance runs one job.
  runner_run_as   = "root"
  enable_userdata = false
  ami = {
    filter = {
      name  = ["${var.image_name_prefix}-*"]
      state = ["available"]
    }
    owners = ["self"]
  }
  block_device_mappings = [{
    device_name                = "/dev/sda1"
    delete_on_termination      = true
    volume_type                = "gp3"
    volume_size                = 120
    encrypted                  = true
    iops                       = 6000
    throughput                 = 400
    kms_key_id                 = null
    snapshot_id                = null
    volume_initialization_rate = null
  }]

  enable_ssm_on_runners = false
  # On, the start script needs the CloudWatch agent, which this image does not
  # carry: every runner died right after registering. Job logs are in GitHub.
  enable_cloudwatch_agent   = false
  logging_retention_in_days = 30
}

# Points the App's webhook at the endpoint the module created.
module "webhook_github_app" {
  source           = "github.com/github-aws-runners/terraform-aws-github-runner//modules/webhook-github-app?ref=v8.1.0"
  depends_on       = [module.runners]
  github_app       = local.github_app
  webhook_endpoint = module.runners.webhook.endpoint
}

output "webhook_endpoint" {
  value = module.runners.webhook.endpoint
}
