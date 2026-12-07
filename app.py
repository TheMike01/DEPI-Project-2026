import os, json, subprocess, tempfile, urllib.request, urllib.parse, time
from pathlib import Path
from dotenv import load_dotenv
import cv2, pandas as pd, streamlit as st
import fall_features as ff, fall_runtime as fr, fall_alerts as fa

BASE = Path(__file__).parent
ART_DIR, WEIGHTS, SAMPLES = BASE / "artifacts", str(BASE / "yolov8n-pose.pt"), BASE / "samples"
MAX_SECONDS = 40

st.set_page_config(page_title="AI Fall Detection", page_icon="🚨", layout="wide")

st.markdown("""
<style>
.block-container {max-width:1450px; padding-top:1.5rem; padding-bottom:3rem;}
.hero {
    padding:30px 34px; border-radius:18px; color:white;
    background:linear-gradient(115deg,#14243a 0%,#1d4264 65%,#285778 100%);
    margin-bottom:18px;
    display:flex; align-items:center; justify-content:space-between;
    gap:24px; min-height:150px; flex-wrap:wrap;
    box-shadow:0 8px 28px rgba(0,0,0,.18);
}
.hero h1 {color:white; font-size:2.15rem; margin:0; font-weight:750;}
.hero p {color:#dce8f3; margin:10px 0 0; font-size:1rem;}
.camera-cta {
    display:inline-block; padding:14px 22px; border-radius:11px;
    background:#ffffff; color:#17334d !important;
    text-decoration:none !important; font-weight:700;
    white-space:nowrap; transition:all .2s ease;
}
.camera-cta:hover {background:#e5f1fb; transform:translateY(-2px);}
@media(max-width:700px) {
    .hero {padding:24px; gap:18px;}
    .hero h1 {font-size:1.65rem;}
}
div[data-testid="stMetric"] {
    background:rgba(128,128,128,.07);
    border:1px solid rgba(128,128,128,.18);
    padding:16px; border-radius:14px;
}
div.stButton > button, div.stLinkButton > a {
    border-radius:10px; font-weight:600; min-height:44px;
}

.section-title {font-size:1.15rem;font-weight:700;margin:1rem 0 .35rem;}
.section-subtitle {opacity:.72;font-size:.9rem;margin-bottom:1rem;}
div[data-testid="stFileUploader"] {
    border:1px dashed rgba(128,128,128,.45);
    border-radius:14px;padding:12px;
}
div[data-testid="stAlert"] {border-radius:12px;}
\n</style>
""", unsafe_allow_html=True)

load_dotenv(Path(__file__).resolve().parent / ".env")

def secret(k):
    v = os.environ.get(k)
    if v: return v
    try: return st.secrets[k]
    except Exception: return ""

@st.cache_resource
def load_art():
    return ff.load_artifacts(ART_DIR)

def telegram(msg):
    tok = secret("TELEGRAM_BOT_TOKEN").strip()
    ids = [c.strip() for c in secret("TELEGRAM_CHAT_IDS").split(",") if c.strip()]
    if not tok or not ids:
        return "not configured (set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_IDS)"
    ok = 0
    for cid in ids:
        data = urllib.parse.urlencode({"chat_id": cid, "text": msg}).encode()
        try:
            with urllib.request.urlopen(urllib.request.Request(
                    f"https://api.telegram.org/bot{tok}/sendMessage", data=data), timeout=10) as r:
                ok += bool(json.loads(r.read())["ok"])
        except Exception:
            pass
    return f"{ok}/{len(ids)} delivered"


def telegram_photo(photo_jpeg, caption):
    tok = secret("TELEGRAM_BOT_TOKEN").strip()
    ids = [c.strip() for c in secret("TELEGRAM_CHAT_IDS").split(",") if c.strip()]
    if not tok or not ids:
        return "not configured"

    ok = 0
    for cid in ids:
        boundary = "----FallDetectionTelegramBoundary"
        parts = []
        for name, value in [("chat_id", cid), ("caption", caption)]:
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            .encode()
            )
        parts.append(
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="photo"; filename="fall_evidence.jpg"\r\n'
            "Content-Type: image/jpeg\r\n\r\n".encode()
            + photo_jpeg + b"\r\n"
        )
        body = b"".join(parts) + f"--{boundary}--\r\n".encode()
        try:
            req = urllib.request.Request(
                f"https://api.telegram.org/bot{tok}/sendPhoto",
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
            )
            with urllib.request.urlopen(req, timeout=20) as r:
                ok += bool(json.loads(r.read()).get("ok"))
        except Exception as exc:
            print("Telegram photo failed:", type(exc).__name__, flush=True)

    return f"{ok}/{len(ids)} delivered"


def video_frame_jpeg(video_path, seconds):
    cap = cv2.VideoCapture(str(video_path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(seconds)) * 1000.0)
        ok, frame = cap.read()
        if not ok:
            return None
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return encoded.tobytes() if ok else None
    finally:
        cap.release()


def email(subject, msg):
    r = fa.send_sns(secret("SNS_TOPIC_ARN"), subject, msg)
    return "accepted by SNS" if r["ok"] else "failed"

def emergency_text(events, source):
    lines = [f"• person #{e['id']} at {e['confirm_s']:.1f}s (score {e['peak_score']:.2f})" for e in events[:5]]
    if len(events) > 5: lines.append(f"• +{len(events) - 5} more")
    return ("🚨🚨 EMERGENCY: POSSIBLE FALL 🚨🚨\n"
            f"📹 Source: {source}\n" + "\n".join(lines) +
            f"\n\n⚠️ Please check on the person now and contact local emergency services if needed.\n"
            "(Automatic prototype alert: it can be wrong.)")

def to_h264(src, dst):
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", src, "-vcodec", "libx264",
                    "-pix_fmt", "yuv420p", "-an", dst], check=True, capture_output=True)



def receiver_online():
    try:
        req = urllib.request.Request(
            "https://184-194-29-16.sslip.io/health",
            headers={"User-Agent": "FallDetectionDashboard/1.0"}
        )
        with urllib.request.urlopen(req, timeout=3) as response:
            data = json.loads(response.read().decode())
            return response.status == 200 and data.get("ok") is True
    except Exception:
        return False
def duration_s(path):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT); cap.release()
    return n / fps

art = load_art()
st.markdown("""
<div class="hero">
  <div>
    <h1>🚨 AI Fall Detection System</h1>
    <p>Intelligent video analysis and live camera monitoring</p>
  </div>
  <a class="camera-cta" href="/phone">📷 Open Live Camera →</a>
</div>
""", unsafe_allow_html=True)

st.caption("YOLOv8 Pose + Extra Trees | Research prototype — not a medical device.")
st.divider()

# System overview
camera_ok = receiver_online()
telegram_ok = bool(secret("TELEGRAM_BOT_TOKEN").strip() and
                   secret("TELEGRAM_CHAT_IDS").strip())
sns_ok = bool(secret("SNS_TOPIC_ARN").strip())

st.markdown('<div class="section-title">System Overview</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-subtitle">Live service and notification configuration</div>',
    unsafe_allow_html=True
)

sc1, sc2, sc3, sc4 = st.columns(4)
sc1.metric("AI Model", "Loaded" if art else "Unavailable")
sc2.metric("Camera Receiver", "Online" if camera_ok else "Offline")
sc3.metric("Telegram", "Configured" if telegram_ok else "Not configured")
sc4.metric("Email / SNS", "Configured" if sns_ok else "Not configured")

st.divider()

# Sidebar settings
with st.sidebar:
    st.title("Control Center")
    st.caption("Fall detection settings")

    with st.expander("Alert Channels", expanded=True):
        send_tg = st.checkbox("Telegram notifications", value=True)
        send_em = st.checkbox("Email notifications (SNS)", value=True)
        play_siren = st.checkbox("Browser siren", value=True)

    with st.expander("Test Notifications", expanded=False):
        st.caption("Sends a test message. It does not represent a real fall.")
        if st.button("Send Test Alert", use_container_width=True):
            if send_tg:
                st.write("Telegram:", telegram(
                    "TEST alert from the Fall Detection app (not a real event)"
                ))
            if send_em:
                st.write("Email:", email(
                    "TEST alert", "TEST alert from the Fall Detection app (not a real event)"
                ))

    st.divider()
    st.caption("AI Fall Detection · Research Prototype")

# Video analysis workspace
st.markdown('<div class="section-title">Video Analysis</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-subtitle">Choose a sample clip or upload your own video for analysis</div>',
    unsafe_allow_html=True
)

src = st.radio(
    "Video source",
    ["Sample video", "Upload video"],
    horizontal=True,
    label_visibility="collapsed"
)

video_path, label = None, ""

if src == "Sample video":
    files = sorted(p.name for p in SAMPLES.glob("*.mp4"))
    if files:
        label = st.selectbox("Select a sample video", files)
        video_path = str(SAMPLES / label)
    else:
        st.warning("No sample videos found in the samples folder.")
else:
    up = st.file_uploader(
        "Choose a video",
        type=["mp4", "mov", "avi"],
        help="Supported formats: MP4, MOV and AVI. Maximum duration: 40 seconds."
    )
    if up:
        tmp = Path(tempfile.mkdtemp()) / Path(up.name).name
        tmp.write_bytes(up.getbuffer())
        video_path, label = str(tmp), up.name

if video_path:
    file_size_mb = Path(video_path).stat().st_size / (1024 * 1024)
    clip_duration = duration_s(video_path)

    info1, info2, info3 = st.columns(3)
    info1.metric("Selected video", label[:28] + ("..." if len(label) > 28 else ""))
    info2.metric("File size", f"{file_size_mb:.1f} MB")
    info3.metric("Duration", f"{clip_duration:.1f}s")

    if clip_duration > MAX_SECONDS:
        st.error(f"Video exceeds the {MAX_SECONDS}-second limit.")
    elif clip_duration <= 0:
        st.error("Could not read this video. Please select another file.")
    else:
        with st.expander("Preview selected video", expanded=True):
            st.video(video_path)
if video_path:
    if st.button("▶ Analyze", type="primary"):
        if duration_s(video_path) > MAX_SECONDS:
            st.error(f"Video is longer than {MAX_SECONDS}s. Please use a shorter clip."); st.stop()
        out_raw = str(Path(tempfile.mkdtemp()) / "annotated_raw.mp4"); out_web = out_raw.replace("_raw", "_web")
        started = time.perf_counter()
        with st.status("Analyzing video...", expanded=True) as status:
            st.write("Initializing pose estimation model...")
            tracker = fr.make_tracker("ultralytics", art["cfg"]["roles"], art["cfg"]["coord_space"], WEIGHTS)
            st.write("Processing frames and detecting possible falls...")
            out = fr.run_video_multi(video_path, art, tracker, out_raw, 0, 10.0, 30.0, 60, True, 40.0,
                                     id_jump_torso=1.0, min_box_side=60)
            st.write("Preparing annotated output video...")
            to_h264(out["output_video"], out_web)
            status.update(label="Analysis completed", state="complete", expanded=False)

        elapsed = time.perf_counter() - started
        events = out["events"]

        st.divider()
        st.markdown(
            '<div class="section-title">Analysis Results</div>',
            unsafe_allow_html=True
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Frames Processed", f"{out['n_frames_processed']}/{out['n_frames']}")
        c2.metric("People Tracked", out["n_tracks"])
        c3.metric("Fall Events", len(events))
        c4.metric("Processing Time", f"{elapsed:.1f}s")

        if events:
            st.error(f"🚨 POSSIBLE FALL DETECTED — {len(events)} event(s)")
            msg = emergency_text(events, label)

            alert_results = []
            if send_tg:
                alert_results.append(("Telegram", telegram(msg)))
                for e in events[:5]:
                    photo = video_frame_jpeg(out_web, e["confirm_s"])
                    if photo:
                        caption = (
                            f"📸 Fall evidence — {label}\\n"
                            f"Person #{e['id']} | {e['confirm_s']:.1f}s | "
                            f"Score: {e['peak_score']:.2f}"
                        )
                        result = telegram_photo(photo, caption)
                    else:
                        result = "could not extract evidence frame"
                    alert_results.append((f"Telegram photo — person #{e['id']}", result))
            if send_em:
                alert_results.append((
                    "Email", email("EMERGENCY: possible fall detected", msg)
                ))

            if alert_results:
                with st.expander("Notification delivery results", expanded=True):
                    for channel, result in alert_results:
                        st.write(f"**{channel}:** {result}")

            if play_siren:
                wav, _ = fa.build_alarm_wav()
                try:
                    st.audio(wav, format="audio/wav", autoplay=True)
                except TypeError:
                    st.audio(wav, format="audio/wav")

            st.markdown("**Detected event details**")
            st.dataframe(
                pd.DataFrame(events)[["id", "start_s", "confirm_s", "peak_score"]],
                use_container_width=True,
                hide_index=True
            )
        else:
            st.success("No fall detected in this video.")

        st.markdown("**Processed video**")
        st.video(out_web)
