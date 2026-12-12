# The runner image: Ubuntu 24.04 (like GitHub's ubuntu-24.04) with Docker
# (buildx, compose), build tools, the GitHub CLI, Ruby, the AWS CLI and a pinned
# GitHub Actions runner pre-installed, so a job starts in about 35 s instead of
# spending three minutes installing packages. The runner install and start
# steps are the module's own (upstream/, fetched by fetch_upstream.sh).
# Build: packer init . && packer build runner-image.pkr.hcl
# Then re-apply Terraform: it pins the newest matching image at apply time.

packer {
  required_plugins {
    amazon = {
      version = "~> 1.3"
      source  = "github.com/hashicorp/amazon"
    }
  }
}

variable "region" {
  type    = string
  default = "us-west-2"
}

variable "ami_name_prefix" {
  type    = string
  default = "ci-runner-ubuntu-noble"
}

variable "runner_version" {
  description = "actions/runner release (no v), pinned for a reproducible image."
  type        = string
  default     = "2.338.2"
}

source "amazon-ebs" "runner" {
  ami_name      = "${var.ami_name_prefix}-${formatdate("YYYYMMDDhhmm", timestamp())}"
  instance_type = "c7i.2xlarge"
  region        = var.region
  source_ami_filter {
    filters = {
      name                = "ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*"
      root-device-type    = "ebs"
      virtualization-type = "hvm"
    }
    most_recent = true
    owners      = ["099720109477"]
  }
  ssh_username                              = "ubuntu"
  associate_public_ip_address               = true
  temporary_security_group_source_public_ip = true
  launch_block_device_mappings {
    device_name           = "/dev/sda1"
    volume_size           = 30
    volume_type           = "gp3"
    delete_on_termination = true
  }
  tags = {
    service        = "ci-runners"
    runner_version = var.runner_version
  }
}

build {
  sources = ["source.amazon-ebs.runner"]

  provisioner "shell" {
    environment_vars = ["DEBIAN_FRONTEND=noninteractive"]
    inline = [
      "sudo cloud-init status --wait",
      "sudo apt-get -y update",
      "sudo apt-get -y upgrade",
      "sudo apt-get -y install --no-install-recommends ca-certificates curl gnupg jq git unzip zip build-essential pkg-config libssl-dev python3 python3-venv rsync xz-utils ruby file",
      "sudo install -m 0755 -d /etc/apt/keyrings",
      "sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc",
      "sudo chmod a+r /etc/apt/keyrings/docker.asc",
      "echo 'deb [arch=amd64 signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu noble stable' | sudo tee /etc/apt/sources.list.d/docker.list",
      "sudo apt-get -y update",
      "sudo apt-get -y install docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin",
      "sudo curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg -o /etc/apt/keyrings/githubcli-archive-keyring.gpg",
      "sudo chmod go+r /etc/apt/keyrings/githubcli-archive-keyring.gpg",
      "echo 'deb [arch=amd64 signed-by=/etc/apt/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main' | sudo tee /etc/apt/sources.list.d/github-cli.list",
      "sudo apt-get -y update",
      "sudo apt-get -y install gh",
      "sudo systemctl enable docker containerd",
      "sudo usermod -aG docker ubuntu",
      "curl -fsSL https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip -o /tmp/awscliv2.zip",
      "unzip -q /tmp/awscliv2.zip -d /tmp && sudo /tmp/aws/install && rm -rf /tmp/aws /tmp/awscliv2.zip",
    ]
  }

  provisioner "file" {
    content = templatefile("upstream/images_install-runner.sh", {
      install_runner = templatefile("upstream/modules_runners_templates_install-runner.sh", {
        ARM_PATCH                       = ""
        S3_LOCATION_RUNNER_DISTRIBUTION = ""
        RUNNER_ARCHITECTURE             = "x64"
      })
    })
    destination = "/tmp/install-runner.sh"
  }

  provisioner "shell" {
    environment_vars = [
      "RUNNER_TARBALL_URL=https://github.com/actions/runner/releases/download/v${var.runner_version}/actions-runner-linux-x64-${var.runner_version}.tar.gz",
    ]
    inline = [
      "sudo chmod +x /tmp/install-runner.sh",
      "echo ubuntu | tee /tmp/install-user.txt",
      "sudo RUNNER_ARCHITECTURE=x64 RUNNER_TARBALL_URL=$RUNNER_TARBALL_URL /tmp/install-runner.sh",
      "echo ImageOS=ubuntu24 | sudo tee -a /opt/actions-runner/.env",
    ]
  }

  provisioner "file" {
    content = templatefile("upstream/images_start-runner.sh", {
      start_runner = templatefile("upstream/modules_runners_templates_start-runner.sh", { metadata_tags = "enabled" })
    })
    destination = "/tmp/start-runner.sh"
  }

  provisioner "shell" {
    inline = [
      "sudo mv /tmp/start-runner.sh /var/lib/cloud/scripts/per-boot/start-runner.sh",
      "sudo chmod +x /var/lib/cloud/scripts/per-boot/start-runner.sh",
      # No `cloud-init clean`: it deletes /var/lib/cloud, this start script with
      # it, and every runner then boots idle.
    ]
  }
}
