# AI Fall Detection System
### DEPI Graduation Project · 2026

<p align="center">
  <strong>Real-time fall-event monitoring using human pose estimation, temporal machine learning, and a phone camera.</strong>
</p>

<p align="center">
  <a href="https://github.com/TheMike01/DEPI-Project-2026/actions/workflows/validate.yml"><img src="https://github.com/TheMike01/DEPI-Project-2026/actions/workflows/validate.yml/badge.svg?branch=main" alt="Repository checks"></a>
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/AWS-EC2%20%7C%20S3%20%7C%20SageMaker%20%7C%20IAM%20%7C%20SNS%20%7C%20CloudFormation-orange?logo=amazonaws&logoColor=white" alt="AWS services">
  <img src="https://img.shields.io/badge/Interface-Streamlit-red?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Status-Academic%20Prototype-informational" alt="Academic prototype">
</p>

> **Important safety notice**  
> This is an academic research and demonstration prototype, not a medical device, certified alarm, or emergency-response service. It can miss falls and generate false alerts. It does not diagnose fainting, loss of consciousness, or any medical condition. Never use it as the only means of monitoring a person or replace direct supervision or emergency services.

---

## Overview

The project explores an end-to-end computer-vision workflow for identifying video events that may be consistent with a fall. It combines YOLO pose estimation, engineered motion features, a trained Extra Trees classifier, event-confirmation logic, and notification channels.

The system supports two workflows:

- **Recorded-video analysis:** upload a short clip in the Streamlit dashboard, inspect the analysis, and review the annotated output.
- **Live phone-camera monitoring:** open a secure camera page on a phone, stream frames to the server, and monitor annotated video and event status from a second browser.

## Highlights

| Capability | What it does |
|---|---|
| Recorded-video analysis | Upload MP4, MOV, or AVI clips and review annotated results |
| Live phone camera | Use a phone's rear camera as a wireless camera over HTTPS and WebSocket |
| Pose estimation | Extract human body keypoints with YOLO pose |
| Temporal classification | Apply engineered keypoint features and the trained Extra Trees model |
| Event confirmation | Track people over time and confirm candidate events before alerting |
| Live monitoring | View the annotated stream, detection state, people count, FPS, and latency |
| Notifications | Send Telegram alerts with an evidence snapshot and publish email alerts through Amazon SNS |
| Browser alarm | Enable an audible alarm in the live monitoring page |
| Deployment | Run the Streamlit app and FastAPI receiver behind Caddy on an AWS EC2 instance |

## Live deployment

The EC2 demo is available while its instance and services are running:

- **Main dashboard:** [Open the Fall Detection dashboard](https://184-194-29-16.sslip.io/)
- **Live monitoring screen:** [Open the live viewer](https://184-194-29-16.sslip.io/live)
- **Phone camera page:** [Connect a phone camera](https://184-194-29-16.sslip.io/phone)
- **Receiver health:** [Check receiver status](https://184-194-29-16.sslip.io/health)

To use a phone as the camera:

1. Open the **Phone camera page** on the phone using HTTPS.
2. Allow browser camera access.
3. Keep the phone in landscape orientation, approximately 2.5–3 m from the person, with the full body visible.
4. Tap **Start camera** and keep the browser page open.
5. Open the **Live monitoring screen** on a laptop or another device to see the annotated stream and system status.

The browser sends JPEG frames through a WebSocket connection. The server limits pose inference rate to protect CPU resources and reconstructs a model-rate timeline between detections. The live processor uses the same feature and event-monitoring pipeline as the recorded-video workflow.

## Screenshots

### Dashboard

![Fall Detection dashboard](docs/screenshots/app_interface.png)

### Recorded-video detection result

![Fall Detection analysis result](docs/screenshots/fall_detected.png)

## Project media

### Detection examples
- [Outdoor fall-detection screenshot](docs/screenshots/fall-detection-outdoor.png)
- [Hospital fall-detection screenshot](docs/screenshots/fall-detection-hospital.jpg)

### Architecture reference
- [AWS architecture reference image](docs/architecture/aws-architecture-reference.jpg)
- [System architecture diagram (SVG)](docs/architecture.svg)

### Project explainer
- [30-second animated project explainer](docs/media/project-explainer.mp4)

## AWS services

The project uses the following AWS services. Optional notebook-only features are labelled separately from the deployed application.

| AWS service | How it is used | Scope |
|---|---|---|
| **Amazon EC2** | Hosts the Streamlit dashboard, FastAPI live-camera receiver, inference pipeline, and Caddy reverse proxy. | Deployed application |
| **Amazon S3** | Stores the training keypoint dataset and versioned model/configuration artifacts; the training workflow reads and writes objects here. | Training and artifact storage |
| **Amazon SageMaker** | Provides the CPU notebook environment used for dataset preparation, model training, validation, evaluation, and artifact export. No hosted inference endpoint is required. | Model development |
| **AWS IAM** | Supplies role-based permissions for notebook and AWS service access; the project avoids hard-coded AWS access keys. | Access control |
| **AWS CloudFormation** | Used by the AWS Academy lab environment to provision the lab resources and execution role. It is not part of the deployed app's request path. | Lab setup only |
| **Amazon SNS** | Publishes confirmed-event notifications to an existing topic with configured email subscribers; SMS is possible if an SMS subscription is configured. | Notifications |
| **Amazon Polly** | Optional notebook alarm voice. The notebook can fall back to its built-in two-tone siren. It is not required by the EC2 live application. | Optional notebook feature |

Telegram notifications use the external Telegram Bot API; they are separate from AWS SNS.

---

## System architecture

![AWS architecture diagram](docs/architecture.svg)

The diagram below follows the checked-in training notebook, runtime modules, and deployment code. It distinguishes offline model training from CPU inference on EC2, and shows both uploaded-video and live phone-camera paths.

- **Training:** the notebook validates the long-format keypoint CSV, audits videos, builds video-level train/validation/test splits, creates 30-frame windows with stride 5, engineers temporal/body-geometry features, and trains an Extra Trees classifier (300 trees) on a CPU SageMaker notebook.
- **Artifacts:** Amazon S3 stores the training dataset and model/configuration artifacts. The app verifies artifact hashes before loading the model.
- **Inference:** EC2 runs Caddy, Streamlit, and the FastAPI camera receiver. YOLOv8n-pose extracts body keypoints; ByteTrack maintains person IDs; the shared feature pipeline creates temporal windows; Extra Trees scores them; event logic checks repeated high scores and down-posture evidence before confirmation.
- **Notifications:** Telegram is an external integration that sends an alert with an evidence photo. Amazon SNS publishes email notifications to an existing topic; SNS acceptance does not prove that an email was delivered or read.

**Compatibility caveat:** the training metadata does not identify the original pose extractor used to create the dataset keypoints. The deployed app uses YOLOv8n-pose. Keypoint coordinate and confidence compatibility must be validated; the diagram calls out this limitation rather than assuming the extractors are interchangeable.

```mermaid
flowchart LR
    subgraph Training["Model training · CPU SageMaker notebook"]
      D["Prepared keypoint dataset"] --> S3A[("Amazon S3")]
      S3A --> SM["Amazon SageMaker notebook"]
      SM -->|Model + configuration artifacts| S3A
    end

    subgraph Live["Live deployment · Amazon EC2"]
      I["Phone camera / uploaded video"] --> HTTPS["HTTPS · Caddy"]
      HTTPS --> APP["Streamlit dashboard + FastAPI receiver"]
      APP --> POSE["YOLOv8 pose estimation"]
      POSE --> FEAT["Temporal features + person tracking"]
      FEAT --> MODEL["Extra Trees classifier"]
      MODEL --> EVENT["Event confirmation"]
      S3A -->|Deployed model artifacts| MODEL
      EVENT --> VIEW["Dashboard / annotated video"]
      EVENT --> TG["Telegram + evidence snapshot"]
      EVENT --> SNS["Amazon SNS"]
    end
    SNS --> CARE["Caregiver email"]
```

### Main components

- `app.py` — Streamlit dashboard and recorded-video analysis.
- `receiver.py` — FastAPI endpoints, WebSocket camera ingestion, live viewer, and live notifications.
- `live_camera.py` — Live pose processing, temporal interpolation, tracking, and event confirmation.
- `fall_features.py` — Feature generation and artifact loading.
- `fall_runtime.py` — Pose tracking, model inference, and multi-person event logic.
- `fall_alerts.py` — Alarm audio and Amazon SNS helpers.
- `Caddyfile` — HTTPS reverse proxy and routing for the dashboard and receiver.
- `setup_receiver.sh` — One-time helper for configuring the live receiver on the prepared EC2 layout.
- `sim_phone.py`, `test_live_camera.py` — Camera simulation and live-processor checks.
- `Fall_Detection_AWS_Training.ipynb` — Training and evaluation workflow.

## Model evaluation

The following values are taken from the checked-in `artifacts/evaluation_metrics.json` file.

| Evaluation level | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Window-level test | 95.46% | 99.81% | 88.76% | 93.96% |
| Video/event-level test | — | 100.00% | 81.58% | — |

**How to interpret these results:** the video/event-level test missed some fall videos. The 100% precision value applies only to this particular held-out test split; it is not a guarantee of zero false alerts in real-world use. The recorded evaluation also notes weak window labels, uncalibrated scores, a single dataset, and no clinical validation.

## Repository layout

```text
.
├── .github/workflows/validate.yml
├── .env.example
├── .gitignore
├── Caddyfile
├── Fall_Detection_AWS_Training.ipynb
├── app.py
├── receiver.py
├── live_camera.py
├── fall_alerts.py
├── fall_features.py
├── fall_runtime.py
├── requirements.txt
├── setup_receiver.sh
├── sim_phone.py
├── test_live_camera.py
├── artifacts/
│   ├── artifact_hashes.json
│   ├── class_mapping.json
│   ├── evaluation_metrics.json
│   ├── event_config.json
│   ├── feature_config.json
│   ├── keypoint_schema.json
│   └── training_metadata.json
├── archive/
│   ├── backups/
│   └── legacy-tools/
└── docs/
    ├── architecture.svg
    ├── architecture-image-prompt.md
    └── screenshots/
        ├── app_interface.png
        └── fall_detected.png
```

Large model binaries, YOLO weights, raw datasets, and private/sample videos are intentionally excluded from Git. The runtime needs the trained `artifacts/model.joblib` and YOLO pose weights (`yolov8n-pose.pt`) in the configured locations. Obtain these from the project's authorized artifact storage; do not commit them to the repository.

## Run locally

### 1. Requirements

- Python 3.11 for the application and live receiver.
- The trained model artifact and YOLO pose weights.
- A CPU or GPU environment supported by the installed PyTorch/Ultralytics stack. CPU inference may be slower.

The training notebook records its experiment environment separately (Python 3.10).

### 2. Install

```bash
git clone https://github.com/TheMike01/DEPI-Project-2026.git
cd DEPI-Project-2026

python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Add model files

Place the authorized model files in the expected locations:

- `artifacts/model.joblib`
- `yolov8n-pose.pt` in the repository root, unless the code is configured to use another path.

### 4. Configure optional notifications

Copy the example file and edit the local copy:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Set only the notification values you intend to use:

| Variable | Purpose |
|---|---|
| `TELEGRAM_BOT_TOKEN` | Telegram bot token |
| `TELEGRAM_CHAT_IDS` | Comma-separated Telegram recipient IDs |
| `SNS_TOPIC_ARN` | Existing Amazon SNS topic ARN |
| `AWS_REGION` | AWS region for the SNS topic (default example: `us-east-1`) |

Never commit `.env`, Streamlit secrets, AWS credentials, or private camera footage. On EC2, prefer an attached IAM role for AWS access instead of static access keys.

### 5. Start the dashboard

```bash
streamlit run app.py
```

The recorded-video dashboard runs independently of the live receiver. The live phone-camera routes require the FastAPI receiver and a valid HTTPS reverse-proxy configuration. The included `setup_receiver.sh` is tailored to the prepared EC2 directory and virtual-environment layout; review it before adapting it to another server.

## Notifications and operational notes

- Live fall events trigger Telegram text notifications and attempt to attach an evidence snapshot.
- Amazon SNS accepts publish requests; an accepted request does not prove that an email was delivered or read.
- The live receiver applies a notification cooldown to reduce repeated alerts.
- The dashboard's **Configured** status only indicates that the required settings are present. Use the test-alert controls to verify actual delivery before a demonstration.
- Phone camera access requires a secure browser context (HTTPS) and explicit camera permission.
- Keep the phone powered, in landscape orientation, and prevent the browser from being suspended during a monitoring session.

## Reproducibility

The training metadata records:

- 4,614,582 keypoint rows in the source table.
- 2,030 source videos, with 1,500 eligible videos after the documented exclusions.
- 18,126 windows used for model development.
- A 70/15/15 train/validation/test split performed at video level.
- No row sampling applied to the recorded keypoint table.

See `artifacts/training_metadata.json`, `artifacts/feature_config.json`, and `artifacts/evaluation_metrics.json` for experiment details.

## Team

- Michael
- Phelo
- Marya
- Safwa
- Shorouk
- Sayed

---

<p align="center">
  <strong>DEPI AI & Machine Learning Engineering · 2026</strong><br>
  Built for academic research, experimentation, and demonstration.
</p>
