"""Pretend to be a phone: sends a video file to the receiver like a camera would.
Usage: ./venv311/bin/python sim_phone.py samples/x.mp4 [send_fps] [ws_url]
Then open https://YOUR-NAME/live to watch the result."""
import sys
import time
import cv2
from websockets.sync.client import connect

video = sys.argv[1]
send_fps = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
url = sys.argv[3] if len(sys.argv) > 3 else "ws://127.0.0.1:8000/ws/camera"

cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
step = max(1, round(fps / send_fps))
last_status, i, sent = None, 0, 0
with connect(url, max_size=None) as ws:
    t0 = time.monotonic()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            h, w = frame.shape[:2]
            if w > 640:
                frame = cv2.resize(frame, (640, int(h * 640 / w)))
            ws.send(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])[1].tobytes())
            sent += 1
            wait = t0 + sent / send_fps - time.monotonic()   # keep real-time pace
            if wait > 0:
                time.sleep(wait)
        i += 1
        try:
            while True:
                m = ws.recv(timeout=0)
                import json
                st = json.loads(m)
                if st.get("status") != last_status:
                    last_status = st.get("status")
                    print("%5.1fs  server says: %s (people %s, %s fps)" % (
                        time.monotonic() - t0, last_status, st.get("people"), st.get("fps")))
        except TimeoutError:
            pass
print("video finished, sent", sent, "frames")
