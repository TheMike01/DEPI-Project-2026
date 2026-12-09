
# Elastic IP

resource "aws_eip" "fall_detection" {
  domain   = "vpc"
  instance = aws_instance.fall_detection.id

  lifecycle {
    prevent_destroy = true
  }
}


