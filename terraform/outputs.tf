
# EC2 Instance Outputs
output "ec2_instance" {
  description = "Fall Detection EC2 instance"

  value = {
    id                = aws_instance.fall_detection.id
    type              = aws_instance.fall_detection.instance_type
    ami               = aws_instance.fall_detection.ami
    availability_zone = aws_instance.fall_detection.availability_zone
    public_ip         = aws_instance.fall_detection.public_ip
    private_ip        = aws_instance.fall_detection.private_ip
    subnet_id         = aws_instance.fall_detection.subnet_id
    security_groups   = aws_instance.fall_detection.vpc_security_group_ids
    iam_profile       = aws_instance.fall_detection.iam_instance_profile
    state             = var.instance_state
  }
}


# Network Outputs
output "network" {
  description = "Fall Detection network infrastructure"

  value = {
    vpc_id            = data.aws_vpc.main.id
    vpc_cidr          = data.aws_vpc.main.cidr_block
    subnet_id         = data.aws_subnet.main.id
    subnet_cidr       = data.aws_subnet.main.cidr_block
    availability_zone = data.aws_subnet.main.availability_zone
    security_group    = aws_security_group.fall_detection.id
  }
}

# Storage Outputs
output "root_volume" {
  description = "EC2 root EBS volume"

  value = {
    id                = data.aws_ebs_volume.root.id
    size              = data.aws_ebs_volume.root.size
    type              = data.aws_ebs_volume.root.volume_type
    availability_zone = data.aws_ebs_volume.root.availability_zone
  }
}

output "s3_bucket" {
  description = "Fall Detection project storage"

  value = {
    name = data.aws_s3_bucket.fall_detection.id
    arn  = data.aws_s3_bucket.fall_detection.arn
  }
}