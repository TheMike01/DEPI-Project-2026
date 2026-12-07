from pathlib import Path

p = Path("app.py")
s = p.read_text()

s = s.replace(
    ".block-container {max-width:1250px; padding-top:2rem; padding-bottom:3rem;}",
    ".block-container {max-width:1450px; padding-top:1.5rem; padding-bottom:3rem;}"
)

s = s.replace(
    """.hero {
    padding:28px; border-radius:18px; color:white;
    background:linear-gradient(120deg,#14243a,#294d70);
    margin-bottom:18px;
}
.hero h1 {color:white; font-size:2.2rem; margin:0;}
.hero p {color:#dce8f3; margin:8px 0 0;}""",
    """.hero {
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
}"""
)

old = '''hero, camera = st.columns([3, 1])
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
'''

new = '''st.markdown("""
<div class="hero">
  <div>
    <h1>🚨 AI Fall Detection System</h1>
    <p>Intelligent video analysis and live camera monitoring</p>
  </div>
  <a class="camera-cta" href="/phone">📷 Open Live Camera →</a>
</div>
""", unsafe_allow_html=True)
'''

if old not in s:
    raise SystemExit("Header block not found. No changes were made.")

s = s.replace(old, new, 1)
p.write_text(s)
print("Dashboard layout polished.")
