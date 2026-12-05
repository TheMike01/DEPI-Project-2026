"""Replay a video through the LIVE code, like a phone sending ~N frames per second.
Usage: ./venv311/bin/python test_live_camera.py samples/some_fall.mp4 [arrival_fps]
Compare the number of falls with the normal video pipeline (should be the same)."""
import sys
import time
import cv2
import fall_features as ff
import fall_runtime as fr
from live_camera import LiveCameraProcessor, ART_DIR, WEIGHTS

video = sys.argv[1]
arrival_fps = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0

art = ff.load_artifacts(ART_DIR)
w = str(WEIGHTS) if WEIGHTS.exists() else "yolov8n-pose.pt"

print("== Normal video pipeline ==")
base = fr.monitor_video(video, art, fr.make_tracker("ultralytics", art["cfg"]["roles"], art["cfg"]["coord_space"], w))
print("falls found:", len(base["alerts"]), [round(a["start_s"], 2) for a in base["alerts"]])

print(f"== Live code, frames arriving at {arrival_fps} fps ==")
proc = LiveCameraProcessor(art=art)
proc.start("test")
cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
step = max(1, round(fps / arrival_fps))
events, i, t_start = [], 0, time.monotonic()
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if i % step == 0:
        r = proc.process_frame("test", frame, t=i / fps)
        events += r["events"]
    i += 1
summary = proc.stop("test")
print("falls found:", len(events), [e["start_s"] for e in events])
print("late events at stop:", summary["late_events"])
print("processing time: %.1fs for %.1fs of video" % (time.monotonic() - t_start, i / fps))
