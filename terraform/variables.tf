variable "aws_region" {
  description = "AWS region hosting the Fall Detection infrastructure"
  type        = string
  default     = "us-east-1"
}

variable "instance_state" {
  description = "Desired EC2 instance state"
  type        = string
  default     = "stopped"

  validation {
    condition     = contains(["running", "stopped"], var.instance_state)
    error_message = "instance_state must be running or stopped."
  }
}


variable "sagemaker_notebook_state" {
  description = "Desired SageMaker Notebook state"
  type        = string
  default     = "stopped"

  validation {
    condition     = contains(["running", "stopped"], var.sagemaker_notebook_state)
    error_message = "sagemaker_notebook_state must be running or stopped."
  }
}