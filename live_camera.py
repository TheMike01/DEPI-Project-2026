"""Live camera processor (phone / webcam) for the fall detection project.

Main ideas:
- The model was trained at ~30 fps. A live CPU server only gives ~8-12 fps.
  So we fill the gaps between two detections (interpolation) and feed the monitor
  a clean 30 fps timeline. Without this the model sees slow motion and misses falls.
- Each event is returned ONCE (cached/skipped frames return events=[]).
- A session that stops sending frames expires by itself (no restart needed).
"""
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import fall_features as ff
import fall_runtime as fr

BASE = Path(__file__).parent
ART_DIR = BASE / "artifacts"
WEIGHTS = BASE / "yolov8n-pose.pt"

MODEL_FPS = 30.0          # speed the model was trained on
MAX_DETECT_FPS = 12.0     # CPU protection: never run YOLO faster than this
MAX_GAP_S = 0.6           # bigger gap = network drop: do not invent frames
SESSION_TIMEOUT_S = 10.0  # no frames for this long = session is dead
FRAME_WIDTH = 640
COOLDOWN_SECONDS = 10.0
TRACK_TIMEOUT_FRAMES = 60  # in 30 fps frames (= 2 s), same as the video pipeline


def _lerp_det(a, b, alpha):
    """Blend two detections of the same person. alpha=0 -> a, alpha=1 -> b."""
    kp = a["kp"] + (b["kp"] - a["kp"]) * alpha
    kp = np.where(np.isnan(kp), a["kp"] if alpha < 0.5 else b["kp"], kp)
    box = tuple(float(x + (y - x) * alpha) for x, y in zip(a["box"], b["box"]))
    return {"id": b["id"], "kp": kp, "box": box}


class LiveCameraProcessor:
    def __init__(self, art_dir=ART_DIR, tracker_factory=None, art=None):
        self.lock = threading.RLock()
        self.art = art if art is not None else ff.load_artifacts(art_dir)
        self._tracker_factory = tracker_factory or self._default_tracker
        self._reset()

    # ---------- helpers ----------
    def _default_tracker(self):
        w = str(WEIGHTS) if WEIGHTS.exists() else "yolov8n-pose.pt"
        return fr.make_tracker("ultralytics", self.art["cfg"]["roles"],
                               self.art["cfg"]["coord_space"], w)

    def _reset(self):
        self.session_id = None
        self.tracker = None
        self.monitor = None
        self.started_wall = None
        self.last_seen_wall = 0.0
        self.t0 = None
        self.prev_t = None
        self.prev_dets = {}
        self.vclock = None
        self.vidx = 0
        self.last_result = None
        self.last_detect_t = -1e9
        self.reported = set()

    def _check_session(self, session_id):
        if self.session_id is None or session_id != self.session_id:
            raise RuntimeError("Invalid or inactive camera session.")

    def is_active(self):
        with self.lock:
            return (self.session_id is not None and
                    time.monotonic() - self.last_seen_wall <= SESSION_TIMEOUT_S)

    # ---------- public API ----------
    def start(self, session_id, force=False):
        with self.lock:
            if self.session_id is not None and not force:
                idle = time.monotonic() - self.last_seen_wall
                if idle <= SESSION_TIMEOUT_S:
                    raise RuntimeError("Another camera session is already active.")
            self._reset()
            self.tracker = self._tracker_factory()
            try:  # warm-up so the first real frame is not slow
                self.tracker.process(np.zeros((360, 640, 3), np.uint8), ts_ms=0)
            except Exception:
                pass
            ev = dict(self.art["event_cfg"])
            self.monitor = fr.MultiPersonMonitor(
                self.art, ev, int(COOLDOWN_SECONDS * MODEL_FPS),
                track_timeout=TRACK_TIMEOUT_FRAMES,
                require_upright_first=True, upright_deg=40.0,
                id_jump_torso=1.0, min_box_side=60,
            )
            self.session_id = session_id
            self.started_wall = self.last_seen_wall = time.monotonic()
            return {"session_id": session_id, "model_fps": MODEL_FPS, "status": "started"}

    def process_frame(self, session_id, frame, t=None):
        """frame: BGR image. t: arrival time in seconds (tests only; default = now)."""
        with self.lock:
            self._check_session(session_id)
            wall = time.monotonic()
            self.last_seen_wall = wall
            if t is None:
                t = wall
            if self.t0 is None:
                self.t0 = t
            tk = t - self.t0

            # too soon: reuse last picture, but NEVER repeat its events
            if self.last_result is not None and tk - self.last_detect_t < 1.0 / MAX_DETECT_FPS:
                return dict(self.last_result, events=[], cached=True)

            h, w = frame.shape[:2]
            if w > FRAME_WIDTH:
                frame = cv2.resize(frame, (FRAME_WIDTH, int(h * FRAME_WIDTH / w)),
                                   interpolation=cv2.INTER_AREA)

            dets = self.tracker.process(frame, ts_ms=int(tk * 1000))
            cur = {d["id"]: d for d in dets}
            new_events = self._feed_monitor(tk, cur)
            self.prev_t, self.prev_dets, self.last_detect_t = tk, cur, tk

            snap = self.monitor.snapshot()
            visible = [p for p in snap if p["visible"] and p["box"] is not None]
            if any(p["active"] for p in visible):
                status, color = "FALL CONFIRMED", (0, 0, 255)
            elif any(p["verifying"] for p in visible):
                status, color = "VERIFYING POSSIBLE FALL", (0, 165, 255)
            elif visible:
                status, color = "MONITORING", (0, 180, 0)
            else:
                status, color = "NO PERSON DETECTED", (180, 180, 180)

            annotated = fr._draw_people(frame.copy(), snap, self.art["cfg"]["coord_space"])
            cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 40), (25, 25, 25), -1)
            cv2.putText(annotated, "LIVE AI FALL DETECTION | " + status, (10, 27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            events = []
            for tid, e, score in new_events:
                self.reported.add(int(round(float(e["start_t"]))))
                events.append({
                    "id": int(tid),
                    "start_s": round(float(e["start_t"]) / MODEL_FPS, 2),
                    "confirm_s": round(float(e["confirm_t"]) / MODEL_FPS, 2),
                    "peak_score": float(score),
                })

            self.last_result = {
                "frame": annotated, "status": status, "people": len(visible),
                "events": events, "cached": False, "timestamp": round(tk, 2),
            }
            return self.last_result

    def stop(self, session_id):
        with self.lock:
            self._check_session(session_id)
            elapsed = time.monotonic() - self.started_wall
            final = self.monitor.finalize(self.vidx)
            late = [
                {"id": int(e["id"]), "start_s": round(float(e["start_t"]) / MODEL_FPS, 2),
                 "confirm_s": round(float(e["confirm_t"]) / MODEL_FPS, 2)}
                for e in final
                if int(round(float(e["start_t"]))) not in self.reported
            ]
            total = len(self.reported)
            self._reset()
            return {"status": "stopped", "duration_seconds": round(elapsed, 1),
                    "events_total": total, "late_events": late}

    # ---------- 30 fps timeline ----------
    def _feed_monitor(self, tk, cur):
        """Give the monitor one frame every 1/30 s between the previous and this detection."""
        out = []
        if self.prev_t is None or tk - self.prev_t > MAX_GAP_S or tk <= self.prev_t:
            out += self._update(list(cur.values()))
            self.vclock = tk
            return out
        n = max(1, int(round((tk - self.vclock) * MODEL_FPS)))
        span = tk - self.prev_t
        for i in range(1, n + 1):
            vt = self.vclock + i / MODEL_FPS
            alpha = min(1.0, max(0.0, (vt - self.prev_t) / span))
            dets = []
            for tid, d in cur.items():
                p = self.prev_dets.get(tid)
                dets.append(_lerp_det(p, d, alpha) if p is not None else d)
            out += self._update(dets)
        self.vclock += n / MODEL_FPS
        return out

    def _update(self, dets):
        ev = self.monitor.update(self.vidx, dets)
        self.vidx += 1
        return ev
