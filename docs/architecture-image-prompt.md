# AWS Architecture Diagram — Image Generation Prompt

Use this prompt with an image-generation tool to create a presentation-ready architecture illustration. The checked-in editable SVG at [architecture.svg](architecture.svg) is the current repository diagram.

```text
Create a polished, technically accurate AWS architecture workflow diagram for an AI Fall Detection System, using official AWS Architecture Icons and the visual language of AWS reference architectures.

CANVAS AND STYLE
- 16:9 landscape, high resolution, clean light background.
- Enterprise technical-documentation aesthetic; crisp vector shapes, subtle shadows, restrained AWS orange, navy, blue and neutral gray.
- Clear typography, consistent icon sizes, aligned cards, thin directional arrows and generous whitespace.
- Keep all labels readable at presentation size. Avoid decorative 3D effects, gradients, clutter and long paragraphs.

TITLE
AI-Powered Fall Detection System
Subtitle: Real-Time Video Monitoring, AI Inference & Emergency Notifications

SHOW TWO CLEARLY SEPARATED WORKFLOWS:

A. MODEL TRAINING AND ARTIFACT STORAGE
1. Prepared human-pose keypoint dataset.
2. Amazon S3 stores the source dataset and versioned model/configuration artifacts.
3. Amazon SageMaker CPU notebook reads the dataset from S3 and performs data audit, video-level train/validation/test splitting, feature engineering, model training and evaluation.
4. The trained Extra Trees model and configuration artifacts are written back to Amazon S3.
5. Show the model artifacts flowing from S3 to the live EC2 deployment.

B. LIVE INFERENCE AND NOTIFICATIONS
1. Input sources outside the AWS boundary: uploaded CCTV video and a mobile phone browser camera.
2. Secure HTTPS entry through Caddy reverse proxy.
3. Amazon EC2 hosts the Streamlit dashboard and FastAPI live-camera receiver.
4. The EC2 CPU inference pipeline performs YOLOv8 pose estimation, person tracking, temporal feature extraction and Extra Trees classification.
5. Event confirmation produces an annotated video/live status and an evidence snapshot.
6. Send Telegram alert messages with an evidence photo through the external Telegram Bot API.
7. Publish email notifications through Amazon SNS to caregiver/monitoring staff.

BOUNDARIES AND LABELS
- Draw an AWS Cloud / Region boundary around Amazon EC2, Amazon S3, Amazon SageMaker and Amazon SNS.
- Keep the mobile phone, uploaded-video source, Telegram Bot API and caregiver outside the AWS boundary.
- Label Amazon SageMaker as a CPU notebook used for training/experimentation, not a deployed inference endpoint.
- Label Amazon EC2 as the live application and inference host.
- Label Telegram as an external integration, not an AWS service.
- Show Amazon SNS only as the email notification service.

ACCURACY CONSTRAINTS
- Use only these AWS services: Amazon EC2, Amazon S3, Amazon SageMaker AI, Amazon SNS.
- Do not add AWS Lambda, API Gateway, ECS, EKS, DynamoDB, Rekognition, CloudWatch or any other service.
- Do not imply that evidence photos are stored in S3.
- Do not imply that SageMaker endpoints or managed training jobs are running.
- Use directional arrows that reflect the described data flow.
- Use official AWS service names and recognizable official architecture icons; never invent logos.

The finished diagram should look like an AWS Solutions Architecture reference diagram suitable for a university graduation-project review and technical handover.
```
