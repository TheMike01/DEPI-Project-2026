# AI Fall Detection System | DEPI Graduation Project 2026

An academic computer-vision prototype that analyzes video and identifies events that may be consistent with a fall. It combines human-pose keypoints, engineered temporal features, and a machine-learning classifier, with a Streamlit interface for recorded-video analysis.

> **Safety:** This is a research/demo prototype, not a medical device or emergency service. It can miss falls or generate false alerts. It does not diagnose fainting, loss of consciousness, or any medical condition, and must never be the sole means of monitoring a person.

## What it does

1. Accepts a short recorded video through Streamlit.
2. Uses YOLO pose estimation to detect people and extract body keypoints.
3. Builds temporal features from keypoint sequences.
4. Applies the trained classifier and event-confirmation logic.
5. Displays event details and an annotated video.
6. Can play a browser alarm and send configured Telegram / Amazon SNS notifications.

## Application screenshots

### Streamlit application

![Fall Detection application interface](docs/screenshots/app_interface.png)

### Fall detection result

![Fall detection analysis result](docs/screenshots/fall_detected.png)

## Architecture

```text
Video upload
    |
    v
YOLOv8 Pose -> Person tracking -> Keypoint sequences
                                      |
                                      v
                           Feature engineering
                                      |
                                      v
                         Trained ML classifier
                                      |
                                      v
                         Event confirmation logic
                                      |
                    +-----------------+-----------------+
                    |                 |                 |
                 Streamlit        Browser alarm    Telegram / SNS
               results/video       (optional)       (optional)
```

## Repository structure

```text
DEPI-Project-2026/
├── app.py
├── fall_alerts.py
├── fall_features.py
├── fall_runtime.py
├── requirements.txt
├── Fall_Detection_AWS_Training.ipynb
├── README.md
├── .env.example
├── .gitignore
├── docs/
│   └── screenshots/
│       ├── app_interface.png
│       └── fall_detected.png
└── artifacts/
    ├── artifact_hashes.json
    ├── class_mapping.json
    ├── evaluation_metrics.json
    ├── event_config.json
    ├── feature_config.json
    ├── keypoint_schema.json
    └── training_metadata.json
```

- `Fall_Detection_AWS_Training.ipynb` documents the training and evaluation workflow.
- `artifacts/` contains the model's feature/event configuration, class mapping, and evaluation metadata.
- `docs/screenshots/` contains representative screenshots of the running application.
- Large model binaries, YOLO weights, datasets, and private/sample videos are intentionally excluded from Git. The app requires the trained `model.joblib` under `artifacts/` and `yolov8n-pose.pt` in the repository root (or the paths configured in the code).

## Evaluation snapshot

The checked-in `artifacts/evaluation_metrics.json` reports the following held-out test results:

| Evaluation level | Metric | Result |
|---|---:|---:|
| Window-level | Accuracy | 95.46% |
| Window-level | Precision | 99.81% |
| Window-level | Recall | 88.76% |
| Window-level | F1 score | 93.96% |
| Video/event-level | Precision | 100.00% |
| Video/event-level | Recall | 81.58% |

**Interpretation:** Video/event-level recall means some fall videos were missed; the reported 100% precision is based on this particular test split and does not guarantee zero false alerts in real-world use. The metadata also notes weak window labels and the absence of clinical validation. These are experimental results, not a safety guarantee.

## Requirements

- Python version compatible with the pinned scientific packages (Python 3.10 is used in the training metadata).
- CPU/GPU-capable environment for Ultralytics pose inference; CPU inference may be slow.
- The trained model file `artifacts/model.joblib`.
- YOLO pose weights `yolov8n-pose.pt`.
- Optional AWS permissions and notification configuration if using Amazon SNS.

## Run locally

1. Clone the repository:

   ```bash
   git clone https://github.com/TheMike01/DEPI-Project-2026.git
   cd DEPI-Project-2026
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   Windows PowerShell:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

   macOS / Linux:

   ```bash
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Obtain the model and pose weights from the project's authorized artifact storage and place them at the paths listed above. Do not commit these large binaries or share private videos publicly.

5. Copy `.env.example` to `.env` and fill in only the notification settings you intend to use. Then start the app:

   ```bash
   streamlit run app.py
   ```

The application can also read values from Streamlit secrets. Never commit a real `.env` or `.streamlit/secrets.toml`.

## Configuration

| Variable | Purpose |
|---|---|
| `TELEGRAM_BOT_TOKEN` | Telegram bot token (optional) |
| `TELEGRAM_CHAT_IDS` | Comma-separated recipient chat IDs (optional) |
| `SNS_TOPIC_ARN` | Existing Amazon SNS topic ARN (optional) |
| `AWS_REGION` | AWS region for the SNS topic (optional; AWS SDK credentials/role are configured separately) |

For AWS, prefer an EC2 instance profile / IAM role or another secure credential provider. Do not put AWS access keys in source code, notebook cells, screenshots, or Git.

## Alerts: important behavior

- Telegram reports the number of successful API deliveries returned by Telegram.
- The app's SNS result indicates whether SNS accepted the publish request; it does **not** confirm that a subscriber received or read the message.
- Notification delivery depends on valid configuration, IAM permissions, network access, and active SNS subscriptions.
- Always test notification channels with the app's test-alert button before a demonstration.

## Dataset and reproducibility

The training metadata records 4,614,582 keypoint rows and a video-level split. The raw dataset is not included because of its size and potential privacy considerations. See `artifacts/training_metadata.json` and `artifacts/evaluation_metrics.json` for the recorded experiment configuration and metrics.

## Team

- Michael
- Phelo
- Marya
- Safwa
- Shorouk
- Sayed

## Disclaimer

This project is an academic prototype for computer-vision research and demonstration. It is not clinically validated, may produce false positives or false negatives, and is not a substitute for direct human supervision, emergency services, clinical assessment, or a certified safety system.
