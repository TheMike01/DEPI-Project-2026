# AI Fall Detection System | DEPI Graduation Project 2026

An AI-powered fall detection application designed to identify potential fall events from video and help caregivers respond sooner.

> **Project scope:** This system detects visual patterns associated with falls. It is not a medical device and does not diagnose fainting, loss of consciousness, or any medical condition.

## Overview

The project combines computer vision and machine learning with a web-based application. Users can submit a video for analysis, review the annotated output, and receive notifications when a fall event is detected.

## Key Features

- Video-based fall detection.
- Computer-vision / pose-keypoint feature processing.
- Machine-learning inference for fall-event classification.
- Annotated video output for review.
- Streamlit user interface.
- Notification integration (Telegram and email).
- AWS-based deployment components.

## Architecture

1. **Input:** A user uploads a video through the Streamlit application.
2. **Processing:** Video frames are analyzed and relevant visual/pose features are extracted.
3. **Inference:** The trained ML model evaluates the extracted features.
4. **Output:** The application reports detected events and provides an annotated video.
5. **Notification:** Configured Telegram and/or email notifications can be sent when a fall is detected.
6. **Cloud components:** Amazon S3 is used for model/artifact storage and Amazon EC2 hosts the application.

## Technology Stack

- **Language:** Python
- **Machine Learning:** scikit-learn (model pipeline)
- **Computer Vision:** OpenCV and pose/keypoint-based processing
- **Application:** Streamlit
- **Cloud:** AWS S3, AWS EC2
- **Notifications:** Telegram Bot API and email (SMTP)

*The exact model, package versions, and deployment configuration should be documented alongside the final source files.*

## Repository Structure

```text
DEPI-Project-2026/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── artifacts/
│   └── model.joblib
└── docs/
    └── screenshots/
```

The structure above describes the intended organization. Files will be added as the source code is published. Do not commit raw datasets, private videos, credentials, API tokens, or cloud access keys.

## Run Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/TheMike01/DEPI-Project-2026.git
   cd DEPI-Project-2026
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   Windows:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

   macOS / Linux:

   ```bash
   source .venv/bin/activate
   ```

3. Install dependencies and launch the app (after the corresponding files have been added):

   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

## Configuration & Security

Store notification credentials and other secrets in environment variables or Streamlit secrets. Never commit a `.env` file, AWS credentials, Telegram bot tokens, email passwords, or private keys. A safe example configuration file may be committed with placeholder values only.

## Team

- Michael
- Phelo
- Marya
- Safwa
- Shorouk
- Sayed

## Disclaimer

This project is an academic prototype for computer-vision research and demonstration. It may miss events or produce false alerts. It must not be used as the sole means of monitoring a person or as a substitute for emergency services, clinical assessment, or a certified safety system.
