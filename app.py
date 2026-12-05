import os, json, subprocess, tempfile, urllib.request, urllib.parse
from pathlib import Path
import cv2, pandas as pd, streamlit as st
import fall_features as ff, fall_runtime as fr, fall_alerts as fa

BASE = Path(__file__).parent
ART_DIR, WEIGHTS, SAMPLES = BASE / "artifacts", str(BASE / "yolov8n-pose.pt"), BASE / "samples"
MAX_SECONDS = 40

st.set_page_config(page_title="Fall Detection", page_icon="🚨", layout="wide")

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

def duration_s(path):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT); cap.release()
    return n / fps

art = load_art()
st.title("🚨 AI Fall Detection System")
st.caption("Prototype: YOLOv8-pose + Extra Trees on body keypoints. Not a medical device or an emergency service.")

with st.sidebar:
    st.header("Alerts")
    send_tg = st.checkbox("Telegram", value=True)
    send_em = st.checkbox("Email (Amazon SNS)", value=True)
    play_siren = st.checkbox("Siren in browser", value=True)
    if st.button("Send test alert"):
        if send_tg: st.write("Telegram:", telegram("TEST alert from the Fall Detection app (not a real event)"))
        if send_em: st.write("Email:", email("TEST alert", "TEST alert from the Fall Detection app (not a real event)"))

src = st.radio("Video source", ["Sample video", "Upload video"], horizontal=True)
video_path, label = None, ""
if src == "Sample video":
    files = sorted(p.name for p in SAMPLES.glob("*.mp4"))
    if files:
        label = st.selectbox("Choose a sample", files); video_path = str(SAMPLES / label)
    else:
        st.warning("No sample videos found.")
else:
    up = st.file_uploader("Upload a short video (mp4/mov/avi, up to 40 s)", type=["mp4", "mov", "avi"])
    if up:
        tmp = Path(tempfile.mkdtemp()) / up.name
        tmp.write_bytes(up.getbuffer()); video_path, label = str(tmp), up.name

if video_path:
    st.video(video_path)
    if st.button("▶ Analyze", type="primary"):
        if duration_s(video_path) > MAX_SECONDS:
            st.error(f"Video is longer than {MAX_SECONDS}s. Please use a shorter clip."); st.stop()
        out_raw = str(Path(tempfile.mkdtemp()) / "annotated_raw.mp4"); out_web = out_raw.replace("_raw", "_web")
        with st.spinner("Running pose estimation and fall detection (CPU, can take a minute)..."):
            tracker = fr.make_tracker("ultralytics", art["cfg"]["roles"], art["cfg"]["coord_space"], WEIGHTS)
            out = fr.run_video_multi(video_path, art, tracker, out_raw, 0, 10.0, 30.0, 60, True, 40.0,
                                     id_jump_torso=1.0, min_box_side=60)
            to_h264(out["output_video"], out_web)
        events = out["events"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Frames processed", f"{out['n_frames_processed']}/{out['n_frames']}")
        c2.metric("People tracked", out["n_tracks"]); c3.metric("Fall events", len(events))
        if events:
            st.error(f"🚨 FALL DETECTED ({len(events)} event(s))")
            msg = emergency_text(events, label)
            if send_tg: st.write("Telegram:", telegram(msg))
            if send_em: st.write("Email:", email("EMERGENCY: possible fall detected", msg))
            if play_siren:
                wav, _ = fa.build_alarm_wav()
                try: st.audio(wav, format="audio/wav", autoplay=True)
                except TypeError: st.audio(wav, format="audio/wav")
            st.dataframe(pd.DataFrame(events)[["id", "start_s", "confirm_s", "peak_score"]])
        else:
            st.success("✅ No fall detected")
        st.video(out_web)
