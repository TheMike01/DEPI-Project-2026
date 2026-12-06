"""fall_runtime.py -- pose backends, multi-person tracking and recorded-video inference (CPU).

Requires fall_features.py in the same folder and an artifacts directory created by the training notebook.
Notifications are NOT sent from here: monitor_video() calls on_event(info) as soon as a fall is confirmed
(see fall_alerts.py).

IMPORTANT: pose-estimator compatibility with the training keypoints must be validated before trusting results.
"""
import collections
import hashlib
import os
import time

import numpy as np

import fall_features as ff

MP_IDX = {"nose": 0, "left_shoulder": 11, "right_shoulder": 12, "left_hip": 23, "right_hip": 24,
          "left_knee": 25, "right_knee": 26, "left_ankle": 27, "right_ankle": 28}
COCO_IDX = {"nose": 0, "left_shoulder": 5, "right_shoulder": 6, "left_hip": 11, "right_hip": 12,
            "left_knee": 13, "right_knee": 14, "left_ankle": 15, "right_ankle": 16}


# --------------------------------------------------------------------------
# FIX (v3): FPS alignment. Windows are counted in FRAMES (30 frames, stride 5). The model was trained
# on clips of roughly TARGET_FPS; a 120 fps video gives 30-frame windows of 0.25 s, so per-frame
# velocities, jitter and "how much happened inside a window" no longer match training.
# frame_step=0 means "auto": keep about target_fps frames per second.
# --------------------------------------------------------------------------
def resolve_frame_step(frame_step, fps, ev, target_fps=None):
    if frame_step and int(frame_step) > 0:
        return int(frame_step)
    tf = float(target_fps or ev.get("target_fps") or 30.0)
    if not fps or not np.isfinite(fps) or fps <= 0:
        return 1
    return max(1, int(round(float(fps) / tf)))


def _target_period(ev, target_fps=None):
    return 1.0 / float(target_fps or ev.get("target_fps") or 30.0)


# --------------------------------------------------------------------------
# Pose backends: output one (R, 3) array [x, y, confidence] per frame, roles in cfg order
# --------------------------------------------------------------------------
class PoseBackend:
    name = "base"

    def __init__(self, roles, coord_space):
        self.roles = list(roles)
        self.coord_space = coord_space

    def _out(self, pts, w, h):
        """pts: dict role -> (x_norm_or_px, y, conf) in *pixel* units; convert to dataset coord space."""
        kp = np.full((len(self.roles), 3), np.nan)
        for i, r in enumerate(self.roles):
            if r in pts:
                x, y, c = pts[r]
                if self.coord_space == "normalized":
                    x, y = x / float(w), y / float(h)
                kp[i] = (x, y, c)
        return kp

    def process(self, frame_bgr, ts_ms=0):
        raise NotImplementedError

    def close(self):
        pass


class MediaPipeTasksBackend(PoseBackend):
    name = "mediapipe-tasks"

    def __init__(self, roles, coord_space, model_path):
        super().__init__(roles, coord_space)
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"MediaPipe pose model not found: {model_path}. Put the file in your S3 bucket "
                                    "and copy it to the notebook.")
        self._mp = mp
        opts = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO, num_poses=1)
        self._lm = vision.PoseLandmarker.create_from_options(opts)
        self._last_ts = -1

    def process(self, frame_bgr, ts_ms=0):
        import cv2
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ts = max(int(ts_ms), self._last_ts + 1)  # MediaPipe needs strictly increasing timestamps
        self._last_ts = ts
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._lm.detect_for_video(img, ts)
        pts = {}
        if res.pose_landmarks:
            lms = res.pose_landmarks[0]
            for r in self.roles:
                lm = lms[MP_IDX[r]]
                pts[r] = (lm.x * w, lm.y * h, float(getattr(lm, "visibility", 1.0) or 0.0))
        return self._out(pts, w, h)

    def close(self):
        self._lm.close()


class MediaPipeLegacyBackend(PoseBackend):
    name = "mediapipe-legacy"

    def __init__(self, roles, coord_space):
        super().__init__(roles, coord_space)
        import mediapipe as mp
        self._pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1,
                                            min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def process(self, frame_bgr, ts_ms=0):
        import cv2
        h, w = frame_bgr.shape[:2]
        res = self._pose.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        pts = {}
        if res.pose_landmarks:
            for r in self.roles:
                lm = res.pose_landmarks.landmark[MP_IDX[r]]
                pts[r] = (lm.x * w, lm.y * h, float(lm.visibility))
        return self._out(pts, w, h)

    def close(self):
        self._pose.close()


class UltralyticsBackend(PoseBackend):
    """YOLO-pose (COCO-17 keypoints). Largest detected person box is used (single-person assumption)."""
    name = "ultralytics"

    def __init__(self, roles, coord_space, weights="yolov8n-pose.pt"):
        super().__init__(roles, coord_space)
        from ultralytics import YOLO
        self._model = YOLO(weights)

    def process(self, frame_bgr, ts_ms=0):
        h, w = frame_bgr.shape[:2]
        res = self._model(frame_bgr, verbose=False)[0]
        pts = {}
        if res.keypoints is not None and len(res.keypoints) > 0 and res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            area = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
            k = int(np.argmax(area))
            xy = res.keypoints.xy.cpu().numpy()[k]
            conf = res.keypoints.conf.cpu().numpy()[k] if res.keypoints.conf is not None else np.ones(len(xy))
            for r in self.roles:
                i = COCO_IDX[r]
                pts[r] = (float(xy[i, 0]), float(xy[i, 1]), float(conf[i]))
        return self._out(pts, w, h)


def make_backend(name, roles, coord_space, mp_model_path="pose_landmarker_lite.task",
                 yolo_weights="yolov8n-pose.pt"):
    if name == "mediapipe":
        import mediapipe as mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
            return MediaPipeLegacyBackend(roles, coord_space)
        return MediaPipeTasksBackend(roles, coord_space, mp_model_path)
    if name == "ultralytics":
        return UltralyticsBackend(roles, coord_space, yolo_weights)
    raise ValueError(f"unknown backend {name!r} (use 'mediapipe' or 'ultralytics')")


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
_LINKS = [(0, 1), (2, 3), (0, 2), (1, 3)]  # shoulders, hips, left flank, right flank


def draw_overlay(frame, kp, coord_space, status, score, t_text, alert_active):
    import cv2
    h, w = frame.shape[:2]
    pts = []
    for i in range(kp.shape[0]):
        if np.isfinite(kp[i, 0]) and np.isfinite(kp[i, 1]):
            x, y = kp[i, 0], kp[i, 1]
            if coord_space == "normalized":
                x, y = x * w, y * h
            pts.append((int(x), int(y)))
        else:
            pts.append(None)
    for a, b in _LINKS:
        if pts[a] is not None and pts[b] is not None:
            cv2.line(frame, pts[a], pts[b], (0, 255, 255), 2)
    for p in pts:
        if p is not None:
            cv2.circle(frame, p, 4, (0, 200, 0), -1)
    color = (0, 0, 255) if alert_active else (0, 160, 0)
    cv2.rectangle(frame, (0, 0), (w, 56), color, -1)
    s_txt = "n/a" if score is None or not np.isfinite(score) else f"{score:.2f}"
    cv2.putText(frame, f"{status}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"model score (uncalibrated): {s_txt}   {t_text}", (10, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return frame


# --------------------------------------------------------------------------
# Recorded video
# --------------------------------------------------------------------------
def run_video(video_path, art, backend, out_path, frame_step=0, cooldown_seconds=10.0,
              fps_fallback=30.0, threshold=None, min_consecutive=None, target_fps=None):
    import cv2
    cfg, ev = art["cfg"], dict(art["event_cfg"])
    if threshold is not None:
        ev["threshold"] = float(threshold)
    if min_consecutive is not None:
        ev["min_consecutive"] = int(min_consecutive)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps_src = "video metadata"
    if not fps or fps < 1 or not np.isfinite(fps):
        fps, fps_src = float(fps_fallback), "FALLBACK (metadata missing)"
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_step = resolve_frame_step(frame_step, fps, ev, target_fps)

    kps, real_idx, idx = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % frame_step == 0:
            kps.append(backend.process(frame, ts_ms=int(idx * 1000.0 / fps)))
            real_idx.append(idx)
        idx += 1
    cap.release()
    n_frames_total = idx
    if not kps:
        raise RuntimeError("no frames could be read from the video")
    arr = np.stack(kps)
    real_idx = np.array(real_idx, dtype=np.int64)

    res = ff.featurize_video_array(arr, real_idx, cfg)
    scores = np.full(len(res["ok"]), np.nan)
    if res["ok"].any():
        scores[res["ok"]] = ff.predict_scores(art, res["features"][res["ok"]])
    det = ff.make_detector(ev, cooldown=cooldown_seconds * fps)
    for t, s, dn, u in zip(res["end_frame"], scores, res["down"], res["up"]):
        det.update(int(t), s, bool(dn), bool(u))
    det.finalize(int(res["end_frame"][-1]) if len(res["end_frame"]) else 0)
    events = [dict(e, start_s=e["start_t"] / fps, confirm_s=e["confirm_t"] / fps,
                   end_s=(e["end_t"] / fps if e["end_t"] is not None else None)) for e in det.events]

    # second pass: annotated video
    cap = cv2.VideoCapture(video_path)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        raise IOError(f"cannot open VideoWriter for {out_path}")
    wi, last_score, kpi, i = -1, np.nan, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        while wi + 1 < len(scores) and res["end_frame"][wi + 1] <= i:
            wi += 1
            last_score = scores[wi]
        while kpi + 1 < len(real_idx) and real_idx[kpi + 1] <= i:
            kpi += 1
        active = any(e["start_t"] <= i and (e["end_t"] is None or i <= e["end_t"]) for e in det.events)
        confirmed = any(e["confirm_t"] <= i and (e["end_t"] is None or i <= e["end_t"]) for e in det.events)
        rejected = any(r["start_t"] <= i <= r["rejected_t"] for r in det.rejected)
        status = ("FALL EVENT (confirmed)" if confirmed else ("possible fall (verifying posture)" if active else
                  ("No fall (candidate rejected: person not down)" if rejected else "No fall")))
        draw_overlay(frame, arr[kpi], cfg["coord_space"], status, last_score, f"t={i / fps:.1f}s", confirmed)
        writer.write(frame)
        i += 1
    cap.release()
    writer.release()
    return dict(events=events, n_frames=n_frames_total, n_frames_processed=int(len(real_idx)),
                fps=fps, fps_source=fps_src, n_windows=int(len(scores)),
                n_windows_with_pose=int(res["ok"].sum()), scores=scores,
                window_end_frames=res["end_frame"], output_video=out_path,
                resolution=(W, H), event_cfg=ev, features=res["features"], window_ok=res["ok"],
                frame_step=frame_step, rejected_candidates=det.rejected, window_down=res["down"], window_up=res["up"],
                window_posture=dict(torso_end=res["pst_torso_end"], gap_end=res["pst_gap_end"],
                                    aspect_end=res["pst_aspect_end"]))


# --------------------------------------------------------------------------
# MULTI-PERSON: detector+tracker backend, per-person state, monitor
# --------------------------------------------------------------------------
class UltralyticsTracker(PoseBackend):
    """YOLO-pose + ByteTrack. process() returns a LIST of dicts: id, kp (R,3), box (x1,y1,x2,y2) in pixels.
    Detections without a confirmed track id are ignored."""
    name = "ultralytics-bytetrack"

    def __init__(self, roles, coord_space, weights="yolov8n-pose.pt", tracker="bytetrack.yaml", conf=0.25, imgsz=512):
        super().__init__(roles, coord_space)
        from ultralytics import YOLO
        self.model, self.tracker, self.conf, self.imgsz = YOLO(weights), tracker, conf, imgsz

    def process(self, frame_bgr, ts_ms=0):
        h, w = frame_bgr.shape[:2]
        res = self.model.track(frame_bgr, persist=True, tracker=self.tracker, conf=self.conf,
                               imgsz=self.imgsz, verbose=False)[0]
        out = []
        if res.boxes is None or res.keypoints is None or res.boxes.id is None:
            return out
        ids = res.boxes.id.int().cpu().tolist()
        xyxy = res.boxes.xyxy.cpu().numpy()
        xy = res.keypoints.xy.cpu().numpy()
        kc = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else np.ones(xy.shape[:2])
        for k, tid in enumerate(ids):
            pts = {r: (float(xy[k, COCO_IDX[r], 0]), float(xy[k, COCO_IDX[r], 1]), float(kc[k, COCO_IDX[r]])) for r in self.roles}
            out.append(dict(id=int(tid), kp=self._out(pts, w, h), box=tuple(float(v) for v in xyxy[k])))
        return out


def make_tracker(name, roles, coord_space, weights="yolov8n-pose.pt"):
    if name == "ultralytics":
        return UltralyticsTracker(roles, coord_space, weights)
    raise ValueError("Multi-person mode needs the 'ultralytics' backend (MediaPipe here is single-person only).")


def _box_size(b):
    return max(b[2] - b[0], b[3] - b[1])


def _center_dist(a, b):
    return float(np.hypot((a[0] + a[2] - b[0] - b[2]) / 2.0, (a[1] + a[3] - b[1] - b[3]) / 2.0))


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _kp_center_scale(kp):
    c = np.asarray(kp, dtype=np.float64)[:4, :2]
    if not np.isfinite(c).all():
        return None, None
    sc, hc = (c[0] + c[1]) / 2.0, (c[2] + c[3]) / 2.0
    return (sc + hc) / 2.0, float(np.hypot(*(sc - hc)))


class TrackState:
    """Sliding window + event detector for ONE tracked person."""

    def __init__(self, tid, cfg, ev, cooldown, upright_idx):
        self.tid, self.cfg, self.upright_idx = tid, cfg, upright_idx
        self.buf = collections.deque(maxlen=cfg["window_frames"])
        self.det = ff.make_detector(ev, cooldown=cooldown)
        self.n_pushed, self.missing, self.score = 0, 0, np.nan
        self.seen_upright, self.box, self.kp = False, None, None
        self.last_center, self.last_torso, self.n_id_resets = None, None, 0
        self.posture = ff.PostureFilter(cfg)      # v3.1: sticky per-person 'down' state
        self.is_down = False

    def reset_window(self):
        """Forget the window (used after an ID switch): a window must never mix two people."""
        self.buf.clear()
        self.n_pushed = 0
        self.det.pending, self.det.pos_run, self.det.neg_run = None, 0, 0
        self.posture.reset()
        self.is_down = False

    def push(self, kp, box=None, id_jump_torso=None):
        if box is not None:
            # FIX (v3): ID-switch guard. ByteTrack can hand a track ID to a DIFFERENT person (crossing,
            # occlusion). The old code appended that person's keypoints to the same window, so the window
            # saw a body "jump" of several torso lengths in one frame = a perfect fake fall.
            cen, tl = _kp_center_scale(kp)
            if id_jump_torso and cen is not None and self.last_center is not None and self.last_torso:
                allowed = float(id_jump_torso) * max(self.last_torso, tl or 0.0) * max(1, self.missing)
                if np.hypot(*(cen - self.last_center)) > allowed:
                    self.reset_window()
                    self.n_id_resets += 1
            if cen is not None:
                # v3.1: reference torso = slowly decaying MAX, not the current value. A lying body (esp.
                # toward the camera) has a very short torso in the image, which made the allowed jump tiny,
                # so normal keypoint jitter of a lying person was treated as an ID switch and wiped the window.
                self.last_center = cen
                self.last_torso = tl if not self.last_torso else max(tl, 0.98 * self.last_torso)
        self.buf.append(kp)
        self.n_pushed += 1
        if box is not None:
            self.box, self.kp, self.missing = box, kp, 0


class MultiPersonMonitor:
    """Feeds each tracked person through the SAME window features / model / event logic.

    - A track is evaluated only after it has `window_frames` frames (short, spurious tracks never alert).
    - Frames where a known track is not detected are pushed as missing rows (time alignment kept) until
      `track_timeout` processed frames have passed, then the track is closed.
    - require_upright_first: a person is not evaluated until the track has shown an upright torso
      (torso angle < upright_deg) at least once. This suppresses alerts for people who are already lying
      (e.g. in bed) when first seen. It also means a fall that happens BEFORE tracking starts is not alerted.
    FIX (v3):
    - detections whose box LONGER side is under `min_box_side` px are ignored (far/partial people give noisy
      keypoints). v3.1: it used to be the box HEIGHT - a person lying on the floor has a short box, so every
      fallen person smaller than ~60 px tall was dropped and could never be confirmed (often all but the
      nearest person in 720x480 footage);
    - a track's window is reset when the body centre jumps more than `id_jump_torso` torso lengths (ID switch);
    - posture ('down') is passed to the event detector -> candidates must end lying to be confirmed;
    - cooldown is ALSO applied across tracks, but ONLY to catch an ID switch of the SAME person: the earlier
      alerted track must have disappeared AND the new box must overlap where it was (v3.1; before, any second
      person falling within 1.5 box sizes during the cooldown was silently suppressed).
    Every person has its own window, posture filter and event detector, so several people can be in
    'fall' at the same time.
    """

    def __init__(self, art, ev, cooldown, track_timeout=60, require_upright_first=True, upright_deg=40.0,
                 id_jump_torso=1.0, min_box_side=60, min_box_h=None, handover_frames=30):
        self.handover_frames = int(handover_frames)
        self.art, self.cfg, self.ev, self.cooldown = art, art["cfg"], ev, cooldown
        if min_box_h is not None:          # old keyword, kept for compatibility
            min_box_side = min_box_h
        self.track_timeout, self.require_upright, self.upright_deg = int(track_timeout), bool(require_upright_first), float(upright_deg)
        self.id_jump_torso, self.min_box_side = id_jump_torso, float(min_box_side or 0)
        self.upright_idx = art["feature_names"].index("torso_angle__min")
        self.tracks, self.closed, self.n_frames, self.feature_log = {}, [], 0, []
        self.recent_alerts, self.n_suppressed, self.window_log = [], 0, []

    def _suppressed(self, t, st):
        """True only when this alert is most likely the SAME person as an earlier alert (ID switch)."""
        if st.box is None:
            return False
        for al in self.recent_alerts:
            if al["tid"] == st.tid or (t - al["t"]) >= self.cooldown:
                continue
            other = self.tracks.get(al["tid"])
            if other is not None and other.missing == 0:
                continue                       # earlier person still visible -> this is a DIFFERENT person
            if _iou(st.box, al["box"]) >= 0.3 or _center_dist(st.box, al["box"]) < 0.5 * _box_size(al["box"]):
                return True
        self.recent_alerts.append(dict(t=t, tid=st.tid, box=tuple(st.box)))
        return False

    def _handover(self, d, current_ids):
        """v4 FIX: the tracker often gives a falling person a NEW id. The new track had never been seen upright,
        so its score was forced to 0 and the fall was missed. A recently lost track that overlaps the new box
        passes its whole state (window, posture, event, 'seen upright') to the new id."""
        best, best_iou = None, -1.0
        for tid, old in self.tracks.items():
            if tid in current_ids or old.box is None or old.missing > self.handover_frames:
                continue
            ov = _iou(d["box"], old.box)
            if (ov >= 0.3 or _center_dist(d["box"], old.box) < 0.5 * _box_size(old.box)) and ov > best_iou:
                best, best_iou = tid, ov
        if best is None:
            return None
        st = self.tracks.pop(best)
        st.tid = d["id"]
        self.tracks[d["id"]] = st
        return st

    def update(self, t, detections):
        """t: time value (frame index or seconds). Returns list of (track_id, event_dict, score)."""
        self.n_frames += 1
        seen, new_events = set(), []
        current = {d["id"] for d in detections}
        for d in detections:
            x1, y1, x2, y2 = d["box"]
            if max(y2 - y1, x2 - x1) < self.min_box_side:
                continue
            st = self.tracks.get(d["id"]) or self._handover(d, current)
            if st is None:
                st = self.tracks[d["id"]] = TrackState(d["id"], self.cfg, self.ev, self.cooldown, self.upright_idx)
            st.push(d["kp"], d["box"], self.id_jump_torso)
            seen.add(d["id"])
        R = len(self.cfg["roles"])
        for tid in list(self.tracks):
            st = self.tracks[tid]
            if tid not in seen:
                st.push(np.full((R, 3), np.nan))
                st.missing += 1
                if st.missing > self.track_timeout:
                    st.det.finalize(t)
                    self.closed.append(self.tracks.pop(tid))
                    continue
            if len(st.buf) == self.cfg["window_frames"] and st.n_pushed % self.cfg["stride"] == 0:
                feats, ok, pst = ff.window_features(np.stack(st.buf), self.cfg, return_posture=True,
                                                    ref_scale=st.posture.ref_scale)
                st.is_down = st.posture.update(pst, ok, pst.get("scale"))
                if not ok:
                    st.score = np.nan
                    st.det.update(t, np.nan, st.is_down, False)     # v4: lets stale candidates / events expire
                    continue
                if feats[self.upright_idx] < self.upright_deg:
                    st.seen_upright = True
                full = ff.predict_scores(self.art, feats[None, :])[0]
                st.score = float(full)
                self.feature_log.append(feats)
                use = full if (st.seen_upright or not self.require_upright) else 0.0
                e = st.det.update(t, use, st.is_down, bool(pst["is_up"]))
                self.window_log.append(dict(t=t, track_id=tid, score=float(full), used_score=float(use),
                                            down=bool(st.is_down), up=bool(pst["is_up"]), torso_end=pst["torso_end"],
                                            hip_ankle_gap_end=pst["gap_end"], aspect_end=pst["aspect_end"],
                                            verifying=st.det.pending is not None, active=st.det.active))
                if e is not None:
                    if self._suppressed(t, st):
                        st.det.events[-1]["suppressed"] = True
                        self.n_suppressed += 1
                    else:
                        new_events.append((tid, e, float(full)))
        return new_events

    def snapshot(self):
        out = []
        for tid, st in self.tracks.items():
            cur = st.det.events[-1] if (st.det.active and st.det.events) else None
            out.append(dict(id=tid, box=st.box, kp=st.kp, score=st.score,
                            active=bool(cur is not None and not cur.get("suppressed")),
                            verifying=st.det.pending is not None, visible=(st.missing == 0)))
        return out

    def rejected(self):
        return [dict(r, id=st.tid) for st in list(self.tracks.values()) + self.closed for r in st.det.rejected]

    def n_id_resets(self):
        return {st.tid: st.n_id_resets for st in list(self.tracks.values()) + self.closed if st.n_id_resets}

    def finalize(self, t):
        evs = []
        for st in list(self.tracks.values()) + self.closed:
            st.det.finalize(t)
            evs += [dict(e, id=st.tid) for e in st.det.events if not e.get("suppressed")]
        return sorted(evs, key=lambda e: e["confirm_t"])


def _draw_people(frame, snap, coord_space):
    import cv2
    h, w = frame.shape[:2]
    for p in snap:
        if p["box"] is None or not p["visible"]:
            continue
        color = (0, 0, 255) if p["active"] else ((0, 165, 255) if p.get("verifying") else (0, 160, 0))
        x1, y1, x2, y2 = [int(v) for v in p["box"]]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        s_txt = "" if p["score"] is None or not np.isfinite(p["score"]) else f" {p['score']:.2f}"
        tag = " FALL" if p["active"] else (" fall?" if p.get("verifying") else "")
        cv2.putText(frame, f"ID {p['id']}{s_txt}" + tag, (x1, max(14, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        kp = p["kp"]
        pts = []
        for i in range(kp.shape[0]):
            if np.isfinite(kp[i, 0]) and np.isfinite(kp[i, 1]):
                x, y = (kp[i, 0] * w, kp[i, 1] * h) if coord_space == "normalized" else (kp[i, 0], kp[i, 1])
                pts.append((int(x), int(y)))
            else:
                pts.append(None)
        for a, b in _LINKS:
            if pts[a] is not None and pts[b] is not None:
                cv2.line(frame, pts[a], pts[b], (0, 255, 255), 2)
    return frame


def run_video_multi(video_path, art, tracker, out_path, frame_step=0, cooldown_seconds=10.0, fps_fallback=30.0,
                    track_timeout=60,
                    require_upright_first=True, upright_deg=40.0, threshold=None, min_consecutive=None,
                    target_fps=None, id_jump_torso=1.0, min_box_side=60, min_box_h=None):
    import cv2
    cfg, ev = art["cfg"], dict(art["event_cfg"])
    if threshold is not None:
        ev["threshold"] = float(threshold)
    if min_consecutive is not None:
        ev["min_consecutive"] = int(min_consecutive)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps_src = "video metadata"
    if not fps or fps < 1 or not np.isfinite(fps):
        fps, fps_src = float(fps_fallback), "FALLBACK (metadata missing)"
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_step = resolve_frame_step(frame_step, fps, ev, target_fps)
    # track_timeout is given in PROCESSED frames; keep it ~2 s whatever the frame step
    mon = MultiPersonMonitor(art, ev, cooldown_seconds * fps, track_timeout, require_upright_first, upright_deg,
                             id_jump_torso=id_jump_torso, min_box_side=min_box_side, min_box_h=min_box_h)
    snaps, idx, n_proc, max_people = [], 0, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % frame_step == 0:
            dets = tracker.process(frame, ts_ms=int(idx * 1000.0 / fps))
            max_people = max(max_people, len(dets))
            mon.update(idx, dets)
            snaps.append((idx, mon.snapshot()))
            n_proc += 1
        idx += 1
    cap.release()
    events = mon.finalize(idx - 1)
    for e in events:
        e.update(start_s=e["start_t"] / fps, confirm_s=e["confirm_t"] / fps,
                 end_s=(e["end_t"] / fps if e["end_t"] is not None else None))
    cap = cv2.VideoCapture(video_path)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        raise IOError(f"cannot open VideoWriter for {out_path}")
    si, i = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        while si + 1 < len(snaps) and snaps[si + 1][0] <= i:
            si += 1
        snap = snaps[si][1] if snaps else []
        _draw_people(frame, snap, cfg["coord_space"])
        act = [p["id"] for p in snap if p["active"]]
        cv2.rectangle(frame, (0, 0), (W, 34), (0, 0, 255) if act else (0, 160, 0), -1)
        cv2.putText(frame, (f"FALL EVENT: ID {act}" if act else "No fall") + f"   people tracked: {len([p for p in snap if p['visible']])}   t={i / fps:.1f}s",
                    (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        writer.write(frame)
        i += 1
    cap.release()
    writer.release()
    ids = sorted({p["id"] for _, s in snaps for p in s})
    return dict(events=events, n_frames=idx, n_frames_processed=n_proc, fps=fps, fps_source=fps_src,
                track_ids_seen=ids, n_tracks=len(ids), max_people_in_a_frame=max_people,
                output_video=out_path, resolution=(W, H), event_cfg=ev,
                frame_step=frame_step, rejected_candidates=mon.rejected(), suppressed_events=mon.n_suppressed,
                id_switch_resets=mon.n_id_resets(), window_log=mon.window_log,
                features=(np.array(mon.feature_log) if mon.feature_log else np.zeros((0, len(art["feature_names"])))),
                window_ok=np.ones(len(mon.feature_log), dtype=bool))


# --------------------------------------------------------------------------
# STREAMING monitor: alerts at the moment of confirmation, not after the whole video
# --------------------------------------------------------------------------
class SinglePersonTracker:
    """Adapter so a single-person backend can use the same monitor (track id is always 1)."""

    def __init__(self, backend):
        self.backend = backend

    def process(self, frame_bgr, ts_ms=0):
        kp = self.backend.process(frame_bgr, ts_ms)
        ok = np.isfinite(kp[:, :2]).all(axis=1) & (kp[:, 2] > 0.3)
        if ok.sum() < 4:
            return []
        xy = kp[ok, :2].astype(float)
        if self.backend.coord_space == "normalized":
            xy = xy * [frame_bgr.shape[1], frame_bgr.shape[0]]
        return [dict(id=1, kp=kp, box=(*xy.min(0), *xy.max(0)))]


def file_id(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:20]


def monitor_video(video_path, art, tracker, on_event=None, camera_label="camera-1", frame_step=0,
                  cooldown_seconds=10.0, fps_fallback=30.0, track_timeout=60, require_upright_first=True,
                  upright_deg=40.0, id_jump_torso=1.0, min_box_side=60):
    """Read a recorded video once; call on_event(info) as soon as each fall is confirmed.
    Use a NEW tracker object for each video."""
    import cv2
    cfg, ev = art["cfg"], dict(art["event_cfg"])
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1 or not np.isfinite(fps):
        fps = float(fps_fallback)
        print(f"WARNING: video has no FPS metadata; assuming {fps}")
    step = resolve_frame_step(frame_step, fps, ev)
    mon = MultiPersonMonitor(art, ev, cooldown_seconds * fps, track_timeout, require_upright_first, upright_deg,
                             id_jump_torso=id_jump_torso, min_box_side=min_box_side)
    source_id, name = file_id(video_path), os.path.basename(video_path)
    idx, n_proc, n_with_person, alerts, errors, t0 = 0, 0, 0, [], [], time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                dets = tracker.process(frame, ts_ms=int(idx * 1000.0 / fps))
                n_proc += 1
                n_with_person += bool(dets)
                for tid, e, score in mon.update(idx, dets):
                    st = mon.tracks.get(tid)
                    info = dict(camera=camera_label, source_id=source_id, source_name=name, track_id=int(tid),
                                t_s=idx / fps, start_s=e["start_t"] / fps, score=float(score),
                                box=None if st is None or st.box is None else [float(v) for v in st.box],
                                processing_s=time.monotonic() - t0)
                    alerts.append(info)
                    if on_event is not None:
                        try:
                            on_event(info)
                        except Exception as exc:          # an alert failure must not stop monitoring
                            errors.append(f"{type(exc).__name__}: {exc}")
                            print("ALERT HANDLER FAILED:", errors[-1])
            idx += 1
    finally:
        cap.release()
    if idx == 0:
        raise RuntimeError("no frames could be read from the video")
    elapsed = max(time.monotonic() - t0, 1e-9)
    return dict(alerts=alerts, handler_errors=errors, duration_s=idx / fps, processing_s=elapsed,
                realtime_factor=elapsed / (idx / fps), processed_fps=n_proc / elapsed,
                person_frame_fraction=n_with_person / max(n_proc, 1))
