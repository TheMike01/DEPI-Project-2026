from pathlib import Path

p = Path("app.py")
s = p.read_text()

s = s.replace(
    'import os, json, subprocess, tempfile, urllib.request, urllib.parse',
    'import os, json, subprocess, tempfile, urllib.request, urllib.parse, time'
)

s = s.replace(
    'st.set_page_config(page_title="Fall Detection", page_icon="🚨", layout="wide")',
    '''st.set_page_config(page_title="AI Fall Detection", page_icon="🚨", layout="wide")

st.markdown("""
<style>
.block-container {max-width:1250px; padding-top:2rem; padding-bottom:3rem;}
.hero {
    padding:28px; border-radius:18px; color:white;
    background:linear-gradient(120deg,#14243a,#294d70);
    margin-bottom:18px;
}
.hero h1 {color:white; font-size:2.2rem; margin:0;}
.hero p {color:#dce8f3; margin:8px 0 0;}
div[data-testid="stMetric"] {
    background:rgba(128,128,128,.07);
    border:1px solid rgba(128,128,128,.18);
    padding:16px; border-radius:14px;
}
div.stButton > button, div.stLinkButton > a {
    border-radius:10px; font-weight:600; min-height:44px;
}
</style>
""", unsafe_allow_html=True)'''
)

s = s.replace(
    '''st.title("🚨 AI Fall Detection System")
st.caption("Prototype: YOLOv8-pose + Extra Trees on body keypoints. Not a medical device or an emergency service.")''',
    '''hero, camera = st.columns([3, 1])
with hero:
    st.markdown("""
    <div class="hero">
      <h1>🚨 AI Fall Detection System</h1>
      <p>Intelligent video analysis and live camera monitoring</p>
    </div>
    """, unsafe_allow_html=True)
with camera:
    st.write("")
    st.link_button(
        "📷 Open Live Camera",
        "https://184-194-29-16.sslip.io/phone",
        use_container_width=True
    )

st.caption("YOLOv8 Pose + Extra Trees | Research prototype — not a medical device.")
st.divider()'''
)

s = s.replace(
    '''        with st.spinner("Running pose estimation and fall detection (CPU, can take a minute)..."):
            tracker = fr.make_tracker("ultralytics", art["cfg"]["roles"], art["cfg"]["coord_space"], WEIGHTS)
            out = fr.run_video_multi(video_path, art, tracker, out_raw, 0, 10.0, 30.0, 60, True, 40.0,
                                     id_jump_torso=1.0, min_box_side=60)
            to_h264(out["output_video"], out_web)
        events = out["events"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Frames processed", f"{out['n_frames_processed']}/{out['n_frames']}")
        c2.metric("People tracked", out["n_tracks"]); c3.metric("Fall events", len(events))''',
    '''        started = time.perf_counter()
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
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Frames processed", f"{out['n_frames_processed']}/{out['n_frames']}")
        c2.metric("People tracked", out["n_tracks"])
        c3.metric("Fall events", len(events))
        c4.metric("Processing time", f"{elapsed:.1f}s")'''
)

p.write_text(s)
print("UI update written.")
