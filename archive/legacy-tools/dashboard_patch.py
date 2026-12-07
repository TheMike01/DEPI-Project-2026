from pathlib import Path

p = Path("app.py")
s = p.read_text()

# 1. Add visual polish without changing the existing theme
css_addition = """
.section-title {font-size:1.15rem;font-weight:700;margin:1rem 0 .35rem;}
.section-subtitle {opacity:.72;font-size:.9rem;margin-bottom:1rem;}
div[data-testid="stFileUploader"] {
    border:1px dashed rgba(128,128,128,.45);
    border-radius:14px;padding:12px;
}
div[data-testid="stAlert"] {border-radius:12px;}
"""
if css_addition not in s:
    s = s.replace("</style>", css_addition + "\\n</style>", 1)

# 2. Add a real receiver health check
health_function = '''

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
'''
if "def receiver_online():" not in s:
    anchor = "def duration_s(path):"
    if anchor not in s:
        raise SystemExit("Could not find duration_s(). No changes written.")
    s = s.replace(anchor, health_function + "\\n" + anchor, 1)

# 3. Replace sidebar and video selection area
start = s.find("with st.sidebar:")
end = s.find("if video_path:", start)
if start < 0 or end < 0:
    raise SystemExit("Could not locate sidebar/video section. No changes written.")

new_ui = '''# System overview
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
'''

s = s[:start] + new_ui + s[end:]

# 4. Improve results presentation while preserving alert/inference behavior
old_results_start = '        events = out["events"]'
old_results_end = '        st.video(out_web)'

rstart = s.find(old_results_start)
rend = s.find(old_results_end, rstart)
if rstart < 0 or rend < 0:
    raise SystemExit("Could not locate results section. No changes written.")

rend += len(old_results_end)

new_results = '''        events = out["events"]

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
        st.video(out_web)'''

s = s[:rstart] + new_results + s[rend:]

p.write_text(s)
print("Dashboard patch applied successfully.")
