
# EC2 Instance

resource "aws_instance" "fall_detection" {
  ami                    = "ami-0aacbf72109c53c0c"
  instance_type          = "m5.large"
  subnet_id              = data.aws_subnet.main.id
  vpc_security_group_ids = [aws_security_group.fall_detection.id]

  iam_instance_profile = "LabInstanceProfile"

  associate_public_ip_address = true
  ebs_optimized               = true
  monitoring                  = false

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 2
  }

  root_block_device {
    volume_size           = 30
    volume_type           = "gp3"
    iops                  = 3000
    throughput            = 125
    encrypted             = false
    delete_on_termination = true
  }

  tags = {
    Name = "my-new-instance"
  }

  lifecycle {
    prevent_destroy = true
  }
}

# EC2 Power State Management

resource "aws_ec2_instance_state" "fall_detection" {
  instance_id = aws_instance.fall_detection.id
  state       = var.instance_state
}
