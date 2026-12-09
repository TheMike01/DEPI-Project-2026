


resource "aws_sagemaker_notebook_instance" "fall_detection" {
  name                   = "depi-fall-detection-grad2026-notebook"
  role_arn               = "arn:aws:iam::036867256276:role/LabRole"
  instance_type          = "ml.m5.xlarge"
  platform_identifier    = "notebook-al2023-v1"
  volume_size            = 30
  direct_internet_access = "Enabled"
  root_access            = "Enabled"

  instance_metadata_service_configuration {
    minimum_instance_metadata_service_version = 2
  }

  lifecycle {
    prevent_destroy = true
  }
}


# SageMaker Notebook Power Management

resource "terraform_data" "sagemaker_notebook_power" {
  triggers_replace = [
    var.sagemaker_notebook_state
  ]

  depends_on = [
    aws_sagemaker_notebook_instance.fall_detection
  ]

  provisioner "local-exec" {
    interpreter = ["PowerShell", "-Command"]

    command = <<-EOT
      $ErrorActionPreference = "Stop"

      $name = "depi-fall-detection-grad2026-notebook"
      $desired = "${var.sagemaker_notebook_state}"

      $current = aws sagemaker describe-notebook-instance --notebook-instance-name $name --region ${var.aws_region} --query NotebookInstanceStatus --output text

      if ($LASTEXITCODE -ne 0) {
        throw "Could not read SageMaker Notebook status."
      }

      if ($desired -eq "running" -and $current -eq "Stopped") {
        aws sagemaker start-notebook-instance --notebook-instance-name $name --region ${var.aws_region}
      }
      elseif ($desired -eq "stopped" -and $current -eq "InService") {
        aws sagemaker stop-notebook-instance --notebook-instance-name $name --region ${var.aws_region}
      }
      elseif ($desired -eq "running" -and $current -eq "InService") {
        Write-Output "Notebook is already running."
      }
      elseif ($desired -eq "stopped" -and $current -eq "Stopped") {
        Write-Output "Notebook is already stopped."
      }
      else {
        throw "Notebook is in transition or unexpected state: $current. Wait and retry."
      }

      if ($LASTEXITCODE -ne 0) {
        throw "SageMaker power operation failed."
      }
    EOT
  }
}