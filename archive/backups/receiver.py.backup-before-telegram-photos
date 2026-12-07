"""Receiver service: phone camera -> fall detection -> live viewer + alerts.

Runs next to the Streamlit app (port 8000). Caddy sends these paths here:
  /phone               page that opens the phone camera
  /ws/camera           websocket: phone sends JPEG frames
  /live                live viewer for the laptop (video + status + QR code)
  /live/stream.mjpg    annotated video stream
  /live/qr.svg         QR code that opens /phone
  /api/live/status     JSON status
  /api/live/test-alert POST: send a test Telegram + email
Everything else stays on the Streamlit app (unchanged).
"""
import asyncio
import io
import json
import os
import threading
import time
import tomllib
import urllib.parse
import urllib.request
import uuid
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

import fall_alerts as fa
from live_camera import LiveCameraProcessor

BASE = Path(__file__).parent
CAMERA_LABEL = "Phone camera"
ALERT_COOLDOWN_S = 30.0          # never send two notifications closer than this
STREAM_JPEG_QUALITY = 70
TELEGRAM_API = os.environ.get("TELEGRAM_API_BASE", "https://api.telegram.org")

app = FastAPI(title="Fall Detection live receiver")


# ------------------------------------------------------------------ secrets
_toml_cache = None


def secret(key):
    """Same places as app.py: environment first, then .streamlit/secrets.toml."""
    global _toml_cache
    v = os.environ.get(key)
    if v:
        return v
    if _toml_cache is None:
        _toml_cache = {}
        for p in (BASE / ".streamlit" / "secrets.toml", Path.home() / ".streamlit" / "secrets.toml"):
            try:
                _toml_cache.update(tomllib.loads(p.read_text()))
            except Exception:
                pass
    return str(_toml_cache.get(key, ""))


# ------------------------------------------------------------------ notifications
def _multipart(fields, file_field, file_name, file_bytes, content_type="image/jpeg"):
    boundary = uuid.uuid4().hex
    out = io.BytesIO()
    for k, v in fields.items():
        out.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    out.write((f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; "
               f"filename=\"{file_name}\"\r\nContent-Type: {content_type}\r\n\r\n").encode())
    out.write(file_bytes)
    out.write(f"\r\n--{boundary}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={boundary}"


def telegram_send(msg, photo_jpeg=None):
    tok = secret("TELEGRAM_BOT_TOKEN").strip()
    ids = [c.strip() for c in secret("TELEGRAM_CHAT_IDS").split(",") if c.strip()]
    if not tok or not ids:
        return "not configured"
    ok = 0
    for cid in ids:
        try:
            data = urllib.parse.urlencode({"chat_id": cid, "text": msg}).encode()
            with urllib.request.urlopen(urllib.request.Request(
                    f"{TELEGRAM_API}/bot{tok}/sendMessage", data=data), timeout=10) as r:
                ok += bool(json.loads(r.read())["ok"])
        except Exception as exc:
            print("telegram text failed:", type(exc).__name__)
            continue
        if photo_jpeg and False:  # temporarily disabled; change False to True to re-enable
            try:
                body, ctype = _multipart({"chat_id": cid, "caption": "Evidence snapshot"},
                                         "photo", "fall.jpg", photo_jpeg)
                req = urllib.request.Request(f"{TELEGRAM_API}/bot{tok}/sendPhoto", data=body,
                                             headers={"Content-Type": ctype})
                urllib.request.urlopen(req, timeout=15).read()
            except Exception as exc:
                print("telegram photo failed:", type(exc).__name__)
    return f"{ok}/{len(ids)} delivered"


def email_send(subject, msg):
    try:
        r = fa.send_sns(secret("SNS_TOPIC_ARN"), subject, msg)
        return "accepted by SNS" if r["ok"] else "failed: " + fa.mask(r.get("error", ""))[:80]
    except Exception as exc:
        return "failed: " + type(exc).__name__


def emergency_text(ev):
    return ("🚨🚨 EMERGENCY: POSSIBLE FALL 🚨🚨\n"
            f"📹 Source: {CAMERA_LABEL} (live)\n"
            f"• person #{ev['id']} (score {ev['score']:.2f})\n\n"
            "⚠️ Please check on the person now and contact local emergency services if needed.\n"
            "(Automatic prototype alert: it can be wrong.)")


# ------------------------------------------------------------------ shared state
class Hub:
    def __init__(self):
        self.cond = threading.Condition()
        self.session = None
        self.latest = None            # (bytes, wall_time)
        self.seq = 0
        self.arrivals = deque(maxlen=30)
        self.done = deque(maxlen=30)
        self.last_jpeg = None
        self.jpeg_version = 0
        self.last_frame_wall = 0.0
        self.status = "WAITING FOR CAMERA"
        self.people = 0
        self.latency_ms = 0
        self.events = deque(maxlen=20)
        self.last_alert_wall = 0.0
        self.alert_lock = threading.Lock()

    def put(self, sid, data):
        with self.cond:
            if sid != self.session:
                return
            now = time.monotonic()
            self.latest = (data, now)
            self.arrivals.append(now)
            self.seq += 1
            self.cond.notify()


hub = Hub()
processor = None


def _rate(times):
    if len(times) < 2:
        return 0.0
    span = times[-1] - times[0]
    return round((len(times) - 1) / span, 1) if span > 0 else 0.0


def _placeholder(text):
    img = np.full((360, 640, 3), 30, np.uint8)
    cv2.putText(img, text, (40, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 220, 220), 2)
    return cv2.imencode(".jpg", img)[1].tobytes()


PLACEHOLDER = _placeholder("Waiting for the phone camera...")


# ------------------------------------------------------------------ worker thread
def notify_async(ev, jpeg):
    def run():
        with hub.alert_lock:
            now = time.monotonic()
            if now - hub.last_alert_wall < ALERT_COOLDOWN_S:
                ev["notify"] = {"skipped": "cooldown"}
                return
            hub.last_alert_wall = now
        msg = emergency_text(ev)
        ev["notify"] = {"telegram": "sending...", "email": "sending..."}
        ev["notify"]["telegram"] = telegram_send(msg, jpeg)
        ev["notify"]["email"] = email_send("EMERGENCY: possible fall detected", msg)
        print("ALERT sent:", ev["notify"])
    threading.Thread(target=run, daemon=True).start()


def worker():
    last_seq = 0
    while True:
        with hub.cond:
            hub.cond.wait_for(lambda: hub.seq != last_seq)
            data, t_in = hub.latest
            last_seq = hub.seq
            sid = hub.session
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None or sid is None:
            continue
        try:
            r = processor.process_frame(sid, frame)
        except RuntimeError:
            continue                       # session was replaced or closed
        except Exception as exc:
            print("process_frame error:", type(exc).__name__, exc)
            continue
        ok, buf = cv2.imencode(".jpg", r["frame"], [cv2.IMWRITE_JPEG_QUALITY, STREAM_JPEG_QUALITY])
        if not ok:
            continue
        jpeg = buf.tobytes()
        now = time.monotonic()
        hub.done.append(now)
        hub.latency_ms = int((now - t_in) * 1000)
        hub.status, hub.people = r["status"], r["people"]
        hub.last_jpeg, hub.last_frame_wall = jpeg, now
        hub.jpeg_version += 1
        for e in r["events"]:
            ev = {"clock": time.strftime("%H:%M:%S"), "id": e["id"], "score": e["peak_score"],
                  "confirm_s": e["confirm_s"], "notify": {}}
            hub.events.appendleft(ev)
            print("FALL EVENT:", ev)
            notify_async(ev, jpeg)


@app.on_event("startup")
def _startup():
    global processor
    if processor is None:
        processor = LiveCameraProcessor()
    threading.Thread(target=worker, daemon=True).start()


# ------------------------------------------------------------------ websocket from the phone
@app.websocket("/ws/camera")
async def ws_camera(ws: WebSocket):
    await ws.accept()
    sid = uuid.uuid4().hex[:8]
    try:
        await asyncio.to_thread(processor.start, sid, True)   # a new phone takes over
    except Exception as exc:
        await ws.send_json({"error": str(exc)})
        await ws.close()
        return
    hub.session = sid

    async def push_status():
        while True:
            await asyncio.sleep(0.5)
            await ws.send_json({"status": hub.status, "people": hub.people,
                                "fps": _rate(list(hub.done)), "latency_ms": hub.latency_ms})
    task = asyncio.create_task(push_status())
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes"):
                hub.put(sid, msg["bytes"])
    except Exception as exc:
        print("CAMERA WS ERROR:", type(exc).__name__, repr(exc), flush=True)
    finally:
        print("CAMERA WS CLOSED:", sid, flush=True)
        task.cancel()
        if hub.session == sid:
            hub.session = None
            hub.status = "WAITING FOR CAMERA"
        try:
            await asyncio.to_thread(processor.stop, sid)
        except Exception:
            pass


# ------------------------------------------------------------------ viewer API
def _active():
    return time.monotonic() - hub.last_frame_wall < 3.0


@app.get("/api/live/status")
def api_status():
    active = _active()
    return {"active": active,
            "status": hub.status if active else "WAITING FOR CAMERA",
            "people": hub.people if active else 0,
            "arrival_fps": _rate(list(hub.arrivals)) if active else 0,
            "processed_fps": _rate(list(hub.done)) if active else 0,
            "latency_ms": hub.latency_ms if active else 0,
            "events": list(hub.events)}


@app.post("/api/live/test-alert")
def api_test_alert():
    msg = "TEST alert from the Fall Detection live receiver (not a real event)"
    return {"telegram": telegram_send(msg), "email": email_send("TEST alert", msg)}


@app.get("/live/stream.mjpg")
async def stream():
    async def gen():
        version = -1
        while True:
            if _active() and hub.last_jpeg is not None:
                if hub.jpeg_version != version:
                    version, jpg = hub.jpeg_version, hub.last_jpeg
                else:
                    await asyncio.sleep(0.04)
                    continue
            else:
                jpg, version = PLACEHOLDER, -1
                await asyncio.sleep(0.5)
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


def _public_base(request: Request):
    host = request.headers.get("x-forwarded-host") or request.headers.get("host", "")
    proto = request.headers.get("x-forwarded-proto", "https")
    return f"{proto}://{host}"


@app.get("/live/qr.svg")
def qr(request: Request):
    import segno
    buf = io.BytesIO()
    segno.make(_public_base(request) + "/phone", error="m").save(buf, kind="svg", scale=6, border=2)
    return Response(buf.getvalue(), media_type="image/svg+xml")


@app.get("/health")
def health():
    return {"ok": True}


# ------------------------------------------------------------------ pages
PHONE_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Phone camera</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#111;color:#eee;text-align:center}
main{max-width:640px;margin:0 auto;padding:12px}
video{width:100%;border-radius:8px;background:#000}
button{font-size:20px;padding:14px 28px;border:0;border-radius:10px;margin:8px;color:#fff}
#start{background:#1b8a3a}#stop{background:#b3261e;display:none}
#st{font-size:22px;font-weight:600;margin:10px 0}
.small{color:#aaa;font-size:14px}
</style></head><body><main>
<h2>Fall detection camera</h2>
<video id="v" playsinline muted></video>
<div id="st">Tap Start</div>
<div class="small" id="info"></div>
<button id="start">Start camera</button><button id="stop">Stop</button>
<p class="small">Tips: hold the phone in <b>landscape</b>, 2.5 to 3 m from the person, full body visible
(head to feet). Keep the screen on and the phone charging.</p>
<canvas id="c" style="display:none"></canvas>
</main>
<script>
let ws=null,stream=null,running=false,timer=null,wake=null;
const v=document.getElementById('v'),c=document.getElementById('c'),ctx=c.getContext('2d');
const st=document.getElementById('st'),info=document.getElementById('info');
function setSt(t,col){st.textContent=t;st.style.color=col||'#eee';}
function connect(){
  const proto=location.protocol==='https:'?'wss://':'ws://';
  ws=new WebSocket(proto+location.host+'/ws/camera');
  ws.onopen=()=>setSt('Connected');
  ws.onmessage=(e)=>{
    const m=JSON.parse(e.data);
    if(m.error){setSt('Error: '+m.error,'#f66');return;}
    const col=m.status.indexOf('FALL')>=0?'#ff4d4d':(m.status==='MONITORING'?'#5be37d':'#ddd');
    setSt(m.status,col);
    info.textContent='people: '+m.people+'  |  server '+m.fps+' fps  |  delay '+m.latency_ms+' ms';
  };
  ws.onclose=()=>{ if(running){setSt('Reconnecting...','#fc6');setTimeout(connect,2000);} };
}
function sendFrame(){
  if(!ws||ws.readyState!==1||!v.videoWidth) return;
  if(ws.bufferedAmount>300000) return;
  const w=640,h=Math.round(v.videoHeight*640/v.videoWidth);
  c.width=w;c.height=h;ctx.drawImage(v,0,0,w,h);
  c.toBlob(b=>{ if(b&&ws&&ws.readyState===1) ws.send(b); },'image/jpeg',0.6);
}
async function getWake(){ try{ wake=await navigator.wakeLock.request('screen'); }catch(e){} }
document.addEventListener('visibilitychange',()=>{ if(running&&document.visibilityState==='visible') getWake(); });
document.getElementById('start').onclick=async()=>{
  try{
    stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'},width:{ideal:1280},height:{ideal:720}},audio:false});
  }catch(e){ setSt('Camera blocked: '+e.name,'#f66'); return; }
  v.srcObject=stream; await v.play();
  running=true; getWake(); connect();
  timer=setInterval(sendFrame,100);
  document.getElementById('start').style.display='none';
  document.getElementById('stop').style.display='inline-block';
};
document.getElementById('stop').onclick=()=>{
  running=false; clearInterval(timer);
  if(ws) ws.close();
  if(stream) stream.getTracks().forEach(t=>t.stop());
  if(wake) wake.release();
  setSt('Stopped');
  document.getElementById('start').style.display='inline-block';
  document.getElementById('stop').style.display='none';
};
</script></body></html>"""

VIEWER_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Live fall monitoring</title>
<style>
*{box-sizing:border-box}
body{font-family:system-ui,sans-serif;margin:0;background:#14161a;color:#e8e8e8;height:100vh;overflow:hidden}
header{height:52px;padding:12px 20px;background:#1d2127;font-size:20px;font-weight:600}
.wrap{display:flex;gap:16px;padding:12px;height:calc(100vh - 52px);overflow:hidden}
.video{flex:1;min-width:0;display:flex;align-items:center;justify-content:center}
.side{flex:0 0 320px;overflow-y:auto;min-height:0}
img.stream{width:100%;height:100%;max-height:100%;object-fit:contain;border-radius:8px;background:#000}
.card{background:#1d2127;border-radius:8px;padding:14px;margin-bottom:12px}
@media(max-width:800px){
 body{height:auto;min-height:100vh;overflow:auto}
 .wrap{height:auto;min-height:calc(100vh - 52px);flex-direction:column;overflow:visible}
 .video{min-height:45vh}
 img.stream{height:auto;max-height:65vh}
 .side{flex:auto;overflow:visible}
}
#badge{font-size:22px;font-weight:700;padding:14px;border-radius:8px;text-align:center;background:#333}
.ok{background:#1b6b32!important}.warn{background:#a86a00!important}.fall{background:#b3261e!important}
.small{color:#9aa;font-size:13px}
button{padding:8px 14px;border:0;border-radius:6px;background:#3b82f6;color:#fff;font-size:14px;margin-right:6px}
.ev{border-top:1px solid #333;padding:6px 0;font-size:14px}
</style></head><body>
<header>🚨 Live fall monitoring</header>
<div class="wrap">
 <div class="video"><img class="stream" src="/live/stream.mjpg" alt="live"></div>
 <div class="side">
  <div class="card"><div id="badge">WAITING FOR CAMERA</div>
   <div class="small" id="meta" style="margin-top:8px"></div></div>
  <div class="card"><b>Use your phone as the camera</b><br>
   <img src="/live/qr.svg" width="170" alt="QR"><br>
   <span class="small">Scan with the phone, tap Start camera.</span></div>
  <div class="card"><button id="snd">Enable alarm sound</button>
   <button id="test">Send test alert</button>
   <div class="small" id="testout" style="margin-top:6px"></div></div>
  <div class="card"><b>Fall events</b><div id="events" class="small">none yet</div></div>
 </div>
</div>
<script>
let sound=false,seen=0,ctx=null;
function beep(){ if(!sound) return; if(!ctx) ctx=new (window.AudioContext||window.webkitAudioContext)();
  let t=ctx.currentTime; for(let i=0;i<6;i++){ const o=ctx.createOscillator(),g=ctx.createGain();
  o.frequency.value=i%2?880:660;g.gain.value=0.2;o.connect(g);g.connect(ctx.destination);o.start(t+i*0.3);o.stop(t+i*0.3+0.25);} }
document.getElementById('snd').onclick=()=>{sound=true;beep();document.getElementById('snd').textContent='Sound on';};
document.getElementById('test').onclick=async()=>{
  const o=document.getElementById('testout');o.textContent='sending...';
  try{const r=await (await fetch('/api/live/test-alert',{method:'POST'})).json();
  o.textContent='Telegram: '+r.telegram+' | Email: '+r.email;}catch(e){o.textContent='failed';}};
async function tick(){
  try{
    const s=await (await fetch('/api/live/status')).json();
    const b=document.getElementById('badge');
    b.textContent=s.status;
    b.className=s.status.indexOf('FALL')>=0?'fall':(s.status==='MONITORING'?'ok':(s.status.indexOf('VERIFY')>=0?'warn':''));
    document.getElementById('meta').textContent=s.active?('people '+s.people+' | in '+s.arrival_fps+' fps | processed '+s.processed_fps+' fps | delay '+s.latency_ms+' ms'):'no frames yet';
    const el=document.getElementById('events');
    if(s.events.length){ el.innerHTML=s.events.map(e=>'<div class="ev">'+e.clock+' | person #'+e.id+' | score '+e.score.toFixed(2)+'<br>Telegram: '+(e.notify.telegram||e.notify.skipped||'...')+' | Email: '+(e.notify.email||'...')+'</div>').join(''); }
    if(s.events.length!==seen){ if(s.events.length>seen) beep(); seen=s.events.length; }
  }catch(e){}
}
setInterval(tick,700);tick();
</script></body></html>"""


@app.get("/phone", response_class=HTMLResponse)
def phone_page():
    return PHONE_HTML


@app.get("/live", response_class=HTMLResponse)
def viewer_page():
    return VIEWER_HTML
