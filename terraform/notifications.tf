
# SNS Notification Topic
resource "aws_sns_topic" "fall_detection" {
  name         = "fall-detection-alerts"
  display_name = "fall-detection-alerts"

  policy = jsonencode({
    Version = "2008-10-17"
    Id      = "__default_policy_ID"

    Statement = [
      {
        Sid    = "__default_statement_ID"
        Effect = "Allow"

        Principal = {
          AWS = "*"
        }

        Action = [
          "SNS:Publish",
          "SNS:RemovePermission",
          "SNS:SetTopicAttributes",
          "SNS:DeleteTopic",
          "SNS:ListSubscriptionsByTopic",
          "SNS:GetTopicAttributes",
          "SNS:AddPermission",
          "SNS:Subscribe"
        ]

        Resource = "arn:aws:sns:us-east-1:036867256276:fall-detection-alerts"

        Condition = {
          StringEquals = {
            "AWS:SourceAccount" = "036867256276"
          }
        }
      },
      {
        Sid    = "AllowEC2LabRoleToPublish"
        Effect = "Allow"

        Principal = {
          AWS = "arn:aws:iam::211125443438:role/LabRole"
        }

        Action   = "SNS:Publish"
        Resource = "arn:aws:sns:us-east-1:036867256276:fall-detection-alerts"
      }
    ]
  })

  lifecycle {
    prevent_destroy = true
  }
}


# SNS Email Subscription

resource "aws_sns_topic_subscription" "fall_detection_email" {
  topic_arn = aws_sns_topic.fall_detection.arn
  protocol  = "email"
  endpoint  = "fall-detection-alerts@googlegroups.com"
}