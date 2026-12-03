# AI Fall Detection System | DEPI Graduation Project 2026

An academic prototype that analyzes video using pose/keypoint features and machine learning to identify events that may be consistent with a fall.

> **Safety note:** This is a research/demo prototype, not a medical device. It does not diagnose fainting, loss of consciousness, or any medical condition. It may miss events or generate false alerts and must not be used as the sole means of monitoring a person.

## Project overview

The project includes:
- A Streamlit application for uploading and analyzing recorded videos.
- Pose estimation and keypoint-based feature extraction.
- A scikit-learn model for fall-event classification.
- Annotated video and event summaries.
- Alerting components for configured notification channels.
- AWS storage/deployment components using Amazon S3 and Amazon EC2.

## Processing workflow

1. The user uploads a video through the Streamlit interface.
2. The runtime processes sampled frames and extracts pose landmarks.
3. Shared feature-processing logic converts keypoints into model features.
4. The trained model classifies windows and the event logic confirms potential fall events.
5. The app displays the analysis and annotated video.
6. When configured, alert components can play an alarm and send notifications.

## Repository contents

```text
DEPI-Project-2026/
├── app.py
├── fall_alerts.py
├── fall_features.py
├── fall_runtime.py
├── requirements.txt
├── Fall_Detection_AWS_Training.ipynb.ipynb
├── README.md
├── .gitignore
└── artifacts/
    ├── artifact_hashes.json
    ├── class_mapping.json
    ├── evaluation_metrics.json
    ├── event_config.json
    ├── feature_config.json
    ├── keypoint_schema.json
    └── training_metadata.json
```

The training notebook documents the model-development workflow. The JSON files in `artifacts/` contain model/configuration metadata. Large binary model files, pose-estimation weights, raw datasets, and sample videos are intentionally not stored in this repository; obtain the required runtime artifacts from the project's configured storage before running inference.

## Technology stack

- **Language:** Python
- **Machine learning:** scikit-learn
- **Computer vision / pose estimation:** OpenCV and Ultralytics
- **Application:** Streamlit
- **Cloud:** Amazon S3 and Amazon EC2
- **Notifications:** Telegram/email in the application; Amazon SNS and browser alarm support in the notebook alert workflow

## Run the application

These steps assume that the required model and pose-estimation files have been obtained and placed at the paths expected by the application.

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

3. Install dependencies and start Streamlit:

   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

## Configuration and security

- Configure notification settings using environment variables or Streamlit secrets as expected by the application.
- Never commit `.env` files, AWS access keys, Telegram bot tokens, email passwords, private keys, or personal data.
- Do not upload private/raw videos or large source datasets to this repository.
- Keep model files and other large deployment artifacts in the configured storage location and retrieve them securely when needed.

## Team

- Michael
- Phelo
- Marya
- Safwa
- Shorouk
- Sayed

## Disclaimer

This project is an academic prototype for computer-vision research and demonstration. It can produce false positives or miss falls. It is not a substitute for direct human supervision, emergency services, clinical assessment, or a certified safety system.
