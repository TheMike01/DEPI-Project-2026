# Existing EC2 lookup

data "aws_vpc" "main" {
  id = "vpc-068ff397ab9b43f39"
}

data "aws_subnet" "main" {
  id = "subnet-0b8adabdc12acdb2f"
}

# Existing Storage
data "aws_ebs_volume" "root" {
  most_recent = true

  filter {
    name   = "volume-id"
    values = ["vol-0618ab911559a137e"]
  }
}

data "aws_s3_bucket" "fall_detection" {
  bucket = "fall-detection-grad-2026-mike"
}