"""fall_features.py -- shared, deterministic feature + event logic.

This single module is imported by (1) the training notebook, (2) recorded-video
inference, (3) streaming alert monitoring and (4) the optional SageMaker inference
script, so that feature generation and feature ORDER are identical everywhere.

Dependencies: numpy (always); pandas only inside long-format reconstruction;
joblib only inside load_artifacts().
"""
import hashlib
import json
import os
import re
import warnings

import numpy as np

# --------------------------------------------------------------------------
# Keypoint roles
# --------------------------------------------------------------------------
CORE_ROLES = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
EXTENDED_ROLES = ["nose", "left_knee", "right_knee", "left_ankle", "right_ankle"]

ROLE_ALIASES = {
    "left_shoulder": ["leftshoulder", "lshoulder", "shoulderleft", "shoulderl"],
    "right_shoulder": ["rightshoulder", "rshoulder", "shoulderright", "shoulderr"],
    "left_hip": ["lefthip", "lhip", "hipleft", "hipl"],
    "right_hip": ["righthip", "rhip", "hipright", "hipr"],
    "nose": ["nose"],
    "left_knee": ["leftknee", "lknee", "kneeleft", "kneel"],
    "right_knee": ["rightknee", "rknee", "kneeright", "kneer"],
    "left_ankle": ["leftankle", "lankle", "ankleleft", "anklel"],
    "right_ankle": ["rightankle", "rankle", "ankleright", "ankler"],
}


class KeypointResolutionError(ValueError):
    pass


def normalize_name(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def resolve_roles(names, override=None):
    """Map anatomical roles to the keypoint names that exist in the data.

    Returns (roles, role_to_name). Core roles are mandatory (raises
    KeypointResolutionError otherwise). Extended roles are used only if ALL
    of them resolve unambiguously.
    """
    names = [str(n) for n in names]
    override = override or {}
    norm_to_names = {}
    for n in names:
        norm_to_names.setdefault(normalize_name(n), []).append(n)

    mapping, problems = {}, []
    for role in CORE_ROLES + EXTENDED_ROLES:
        if role in override:
            if override[role] in names:
                mapping[role] = override[role]
            else:
                problems.append(f"override for '{role}' = {override[role]!r} is not a keypoint name in the data")
            continue
        hits = []
        for alias in ROLE_ALIASES[role]:
            hits += norm_to_names.get(alias, [])
        hits = sorted(set(hits))
        if len(hits) == 1:
            mapping[role] = hits[0]
        elif len(hits) > 1 and role in CORE_ROLES:
            problems.append(f"role '{role}' is ambiguous: {hits}")

    missing = [r for r in CORE_ROLES if r not in mapping]
    if missing or problems:
        raise KeypointResolutionError(
            "Could not resolve the mandatory keypoint roles automatically. "
            f"Unresolved core roles: {missing}. Problems: {problems}. "
            "Inspect the keypoint names printed above and set KEYPOINT_ROLE_OVERRIDE "
            "in the configuration cell, e.g. {'left_shoulder': '<exact name in data>', ...}."
        )
    roles = list(CORE_ROLES)
    if all(r in mapping for r in EXTENDED_ROLES):
        roles += EXTENDED_ROLES
    return roles, {r: mapping[r] for r in roles}


# --------------------------------------------------------------------------
# Default preprocessing configuration (stored with the model artifacts)
# --------------------------------------------------------------------------
FEATURE_VERSION = "fv4-knee-fallback-rearm"


def default_cfg(roles):
    return dict(
        roles=list(roles),
        window_frames=30,
        stride=5,
        pad_short=True,
        conf_min=0.3,
        treat_zero_as_missing=True,
        max_interp_gap=3,
        min_valid_frac=0.5,
        coord_space="pixel",
        max_grid_frames=200000,
        feature_version=FEATURE_VERSION,
        # posture ("is the person DOWN at the end of the window?") - design choices, measured in Section 7
        down_torso_deg=55.0,     # torso tilt from vertical that counts as 'tilted'
        down_gap_max=0.6,        # (ankle_y - hip_y) / torso length below this = hips near floor level
        down_gap_tilted_max=1.2, # a tilted torso only counts as down if hips are not high above the feet
        down_aspect_min=1.2,     # body bbox width / height above this = horizontal body
        down_knee_gap_max=0.35,  # v4: ankles hidden -> a tilted torso is 'down' only if hips are about level with knees
        # v3.1 HYSTERESIS: once DOWN, the person STAYS down with these looser limits (lying + moving limbs /
        # rolling / turning toward the camera must not flip back to 'standing')
        stay_torso_deg=35.0,     # torso still tilted at least this much -> still down (if hips not high)
        stay_gap_max=1.0,        # hips no more than this above the feet -> still down (sitting/kneeling on the floor too)
        stay_gap_tilted_max=1.5,
        stay_aspect_min=0.9,
        down_exit_windows=2,     # windows that must FAIL the loose test before 'down' is dropped (debounce)
        # v3.1 'clearly UP' = standing again -> leaves 'down' at once and lets a fall event end quickly
        up_torso_deg=35.0,       # torso close to vertical
        up_gap_min=1.3,          # hips well above the feet (standing ~1.8; sitting on a chair ~0.9)
    )


def _cfgv(cfg, k, default):
    return cfg.get(k, default) if isinstance(cfg, dict) else default


# --------------------------------------------------------------------------
# Frame-grid helper (also used by the notebook's data audit)
# --------------------------------------------------------------------------
def grid_step(frames_sorted_unique):
    """Dominant positive frame step of a video (1 if irregular / single frame)."""
    f = np.asarray(frames_sorted_unique, dtype=np.int64)
    if f.size < 2:
        return 1
    d = np.diff(f)
    vals, cnts = np.unique(d[d > 0], return_counts=True)
    if vals.size == 0:
        return 1
    step = int(vals[np.argmax(cnts)])
    if step < 1 or np.any((f - f[0]) % step != 0):
        return 1
    return step


def _select_person_slot(d, core_names):
    """Keep ONE consistent person per frame when a frame holds several detections.

    d: rows of one video (Frame, Keypoint, X, Y, Confidence) in FILE ORDER.
    Assumption (checked by the notebook's audit, not guaranteed): the k-th row of a given
    keypoint inside a frame belongs to the k-th detected person of that frame.
    """
    d = d.copy()
    d["_slot"] = d.groupby(["Frame", "Keypoint"], sort=False).cumcount()
    if int(d["_slot"].max()) == 0:
        return d.drop(columns="_slot")
    core = d[d["Keypoint"].isin(core_names)]
    agg = core.groupby(["Frame", "_slot"]).agg(cx=("X", "mean"), cy=("Y", "mean"),
                                               conf=("Confidence", "mean"), n=("X", "size"))
    chosen, prev = {}, None
    for fr, g in agg.groupby(level=0, sort=True):
        g = g.droplevel(0)
        full = g[g["n"] >= len(core_names)]
        g = full if len(full) else g
        if prev is None or len(g) == 1:
            s = int(g["conf"].fillna(-1).idxmax())
        else:
            dist = np.hypot(g["cx"] - prev[0], g["cy"] - prev[1])
            s = int(dist.idxmin())
        chosen[fr] = s
        prev = (float(g.loc[s, "cx"]), float(g.loc[s, "cy"]))
    keep_slot = d["Frame"].map(chosen)
    d = d[keep_slot.isna() | (d["_slot"] == keep_slot)]
    return d.drop(columns="_slot")


# --------------------------------------------------------------------------
# Long format -> dense per-video array (T, R, 3) with columns x, y, confidence
# --------------------------------------------------------------------------
def reconstruct_video(vdf, role_to_name, roles, cfg):
    """vdf: pandas DataFrame of ONE video with Frame, Keypoint, X, Y, Confidence.

    Duplicate (Frame, Keypoint) rule: keep the row with the highest Confidence
    (NaN confidence ranks lowest; ties keep the first row in file order).
    Missing frames inside [first, last] stay in the grid as all-NaN rows.
    Returns None if the video has no usable frame numbers or the grid is too large.
    """
    import pandas as pd  # local import: keeps the module light for inference

    frame = vdf["Frame"].to_numpy(dtype=np.float64)
    ok = np.isfinite(frame) & (frame == np.floor(frame))
    if not ok.any():
        return None
    f_all = np.unique(frame[ok]).astype(np.int64)
    step = grid_step(f_all)
    fmin, fmax = int(f_all[0]), int(f_all[-1])
    n = (fmax - fmin) // step + 1
    if n > cfg["max_grid_frames"]:
        return None

    name_to_idx = {role_to_name[r]: i for i, r in enumerate(roles)}
    d = vdf.loc[ok & vdf["Keypoint"].isin(list(name_to_idx.keys()))].copy()
    n_dups = 0
    if len(d):
        before = len(d)
        # FIX (v3): the old rule kept the highest-confidence row PER KEYPOINT independently, so a frame
        # with two detected people could get e.g. the left shoulder of person A and the right hip of
        # person B ("Frankenstein" skeleton -> fake torso angle / fake drop). Now one whole PERSON SLOT
        # is chosen per frame (slot = k-th occurrence of that keypoint inside the frame, file order),
        # preferring the slot whose body centre is closest to the previous frame's choice.
        d = _select_person_slot(d, [role_to_name[r] for r in CORE_ROLES])
        d["_c"] = d["Confidence"].fillna(-np.inf)
        d["_o"] = np.arange(len(d))
        d = d.sort_values(["Frame", "Keypoint", "_c", "_o"], ascending=[True, True, False, True], kind="mergesort")
        d = d.drop_duplicates(subset=["Frame", "Keypoint"], keep="first")
        n_dups = before - len(d)

    arr = np.full((n, len(roles), 3), np.nan, dtype=np.float64)
    if len(d):
        pos = ((d["Frame"].to_numpy(dtype=np.int64) - fmin) // step).astype(np.int64)
        ridx = d["Keypoint"].map(name_to_idx).to_numpy(dtype=np.int64)
        arr[pos, ridx, 0] = d["X"].to_numpy(dtype=np.float64)
        arr[pos, ridx, 1] = d["Y"].to_numpy(dtype=np.float64)
        arr[pos, ridx, 2] = d["Confidence"].to_numpy(dtype=np.float64)
    frames = fmin + step * np.arange(n, dtype=np.int64)
    return dict(arr=arr, frames=frames, step=step, n_observed_frames=int(f_all.size),
                n_grid_frames=int(n), n_duplicate_rows_resolved=int(n_dups))


# --------------------------------------------------------------------------
# Window-level features
# --------------------------------------------------------------------------
_SERIES_CORE = ["torso_angle", "torso_ux", "torso_uy", "torso_ratio", "shoulder_width", "hip_width",
                "bc_x_rel", "bc_y_rel", "sc_y_rel", "hc_y_rel",
                "v_bc_x", "v_bc_y", "v_sc_y", "v_hc_y", "speed"]
# FIX (v3): leg geometry + head height. The old feature set had NO knee/ankle relation, so it could not
# tell "hips dropped onto a chair (knees bent, feet still under the hips)" or "torso tilted while the
# hips stay high (bending)" from "whole body ended near the floor" (fall).
_SERIES_EXT = ["bbox_aspect", "bbox_h_rel", "bbox_w_rel", "hip_ankle_gap", "knee_angle", "nose_hip_dy"]
# FIX (v3): 'end' = mean over the last third of the window = the END STATE of the movement.
# The old stats (mean/std/min/max/delta of positions relative to the first frame) only describe how
# much the body moved, which is the same for sitting down, bending and falling.
_STATS = ["mean", "std", "min", "max", "delta", "end"]


def feature_names(cfg):
    series = list(_SERIES_CORE) + (list(_SERIES_EXT) if len(cfg["roles"]) > len(CORE_ROLES) else [])
    names = [f"{s}__{st}" for s in series for st in _STATS]
    return names + ["conf_mean", "conf_min", "valid_frac"]


def _interp_gaps(a, max_gap):
    a = a.copy()
    valid = np.flatnonzero(np.isfinite(a))
    if valid.size < 2:
        return a
    for i0, i1 in zip(valid[:-1], valid[1:]):
        gap = i1 - i0 - 1
        if 0 < gap <= max_gap:
            a[i0 + 1:i1] = np.linspace(a[i0], a[i1], gap + 2)[1:-1]
    return a


def _stats(s):
    f = s[np.isfinite(s)]
    if f.size == 0:
        return [np.nan] * len(_STATS)
    k = max(1, int(np.ceil(f.size / 3.0)))
    return [float(f.mean()), float(f.std()), float(f.min()), float(f.max()), float(f[-1] - f[0]),
            float(f[-k:].mean())]


def _end(s):
    f = s[np.isfinite(s)]
    if f.size == 0:
        return np.nan
    k = max(1, int(np.ceil(f.size / 3.0)))
    return float(f[-k:].mean())


def _diff(a):
    return a[1:] - a[:-1]


def _nanmean_cols(*cols):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(np.stack(cols, 1), axis=1)


def _knee_angle(hx, hy, kx, ky, ax, ay):
    v1 = np.stack([hx - kx, hy - ky], 1)
    v2 = np.stack([ax - kx, ay - ky], 1)
    n = np.hypot(v1[:, 0], v1[:, 1]) * np.hypot(v2[:, 0], v2[:, 1])
    cos = np.where(n > 1e-9, (v1 * v2).sum(1) / np.where(n > 1e-9, n, 1.0), np.nan)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def posture_state(s, cfg, gap=None, ratio=None, knee_gap=None):
    """End-of-window posture. Returns dict:
      enter_down - strict test: the person ENDS the window low/horizontal (lying) -> may START 'down'
      stay_down  - loose test used only when already down (hysteresis): still low / still tilted
      is_up      - clearly standing again (torso near vertical AND hips well above the feet)
      is_down    - = enter_down (kept for compatibility; the STATEFUL decision is PostureFilter.down)
    gap / ratio: optional end-of-window hip-to-ankle gap and torso ratio measured against the person's
    STANDING torso length (see PostureFilter.ref_scale); default = per-window values.
    """
    torso = _end(s["torso_angle"])
    if gap is None:
        gap = _end(s["hip_ankle_gap"]) if "hip_ankle_gap" in s else np.nan
    aspect = _end(s["bbox_aspect"]) if "bbox_aspect" in s else np.nan
    if ratio is None:
        ratio = _end(s["torso_ratio"])
    g = lambda k, d: _cfgv(cfg, k, d)
    fin = np.isfinite
    tilted = fin(torso) and torso >= g("down_torso_deg", 55.0)
    gap_ok = fin(gap)
    low = gap_ok and gap <= g("down_gap_max", 0.6)
    wide = fin(aspect) and aspect >= g("down_aspect_min", 1.2)
    short_torso = fin(ratio) and ratio < 0.6
    if tilted:
        if gap_ok:
            enter = gap <= g("down_gap_tilted_max", 1.2)
        elif knee_gap is not None and fin(knee_gap):
            # v4 FIX: with ankles hidden, ANY deep bend used to count as 'down'
            enter = knee_gap <= g("down_knee_gap_max", 0.35)
        else:
            enter = True
    else:
        enter = low and (wide or short_torso)
    # loose 'still down' test (hysteresis)
    s_tilt = fin(torso) and torso >= g("stay_torso_deg", 35.0)
    if gap_ok:
        stay = gap <= g("stay_gap_max", 1.0) or (s_tilt and gap <= g("stay_gap_tilted_max", 1.5))
    else:
        stay = s_tilt or (fin(aspect) and aspect >= g("stay_aspect_min", 0.9)) or (fin(ratio) and ratio < 0.7)
    up = (fin(torso) and torso < g("up_torso_deg", 35.0)) and (
        (gap_ok and gap >= g("up_gap_min", 1.3)) or
        ((not gap_ok) and fin(ratio) and ratio >= 0.8 and fin(aspect) and aspect < 0.8))
    return dict(is_down=bool(enter), enter_down=bool(enter), stay_down=bool(stay), is_up=bool(up),
                torso_end=float(torso), gap_end=float(gap), aspect_end=float(aspect),
                tilted=bool(tilted), low=bool(low), wide=bool(wide))


class PostureFilter:
    """STATEFUL 'down' decision for ONE person, window after window (hysteresis + debounce).

    v3.1 FIX: posture_state() alone is memoryless, so a lying person whose torso angle / hip-to-ankle gap
    hovers around a threshold (rolling, moving a leg, lying diagonally toward the camera) flipped between
    down / not-down every few windows. Now:
      * enter 'down' with the STRICT test (enter_down);
      * stay 'down' while the LOOSE test holds (stay_down); leave only after `down_exit_windows` failures
        in a row, or IMMEDIATELY when the person is clearly up (is_up);
      * the hip-to-ankle gap is measured against the person's STANDING torso length (ref_scale, a slowly
        decaying max), because a lying body's own torso looks short and inflates the gap.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.down, self.fail, self.ref_scale = False, 0, None

    def update(self, pst, ok=True, scale=None):
        if not ok:
            return self.down                      # no usable pose: keep the state, never flip
        if scale is not None and np.isfinite(scale) and not self.down:
            self.ref_scale = float(scale) if self.ref_scale is None else max(float(scale), 0.995 * self.ref_scale)
        if not self.down:
            if pst["enter_down"]:
                self.down, self.fail = True, 0
        elif pst["is_up"]:
            self.down, self.fail = False, 0
        elif pst["stay_down"]:
            self.fail = 0
        else:
            self.fail += 1
            if self.fail >= int(_cfgv(self.cfg, "down_exit_windows", 2)):
                self.down, self.fail = False, 0
        return self.down


_NAN_POSTURE = dict(is_down=False, enter_down=False, stay_down=False, is_up=False, torso_end=np.nan,
                    gap_end=np.nan, aspect_end=np.nan, tilted=False, low=False, wide=False, scale=np.nan)


def window_features(win, cfg, return_posture=False, ref_scale=None):
    """win: array (W, R, 3) = x, y, confidence per role per frame (NaN = not detected).

    Returns (feature_vector float64 [len(feature_names(cfg))], ok: bool) and, if return_posture=True,
    a third item: posture dict (see posture_state) incl. 'scale' (this window's body scale).
    ref_scale (posture only, never changes the model features): the person's standing torso length.
    ok=False means the window has too few valid frames / no usable body scale.
    All steps (low-confidence masking, gap interpolation, normalization by body
    size, statistics) happen here, so every pipeline gets identical behaviour.
    """
    names = feature_names(cfg)
    w = np.array(win, dtype=np.float64, copy=True)
    W, R, _ = w.shape
    x, y, c = w[..., 0].copy(), w[..., 1].copy(), w[..., 2].copy()

    def _ret(out, ok, pst=None):
        return (out, ok, dict(pst or _NAN_POSTURE)) if return_posture else (out, ok)

    bad = ~np.isfinite(x) | ~np.isfinite(y) | ~np.isfinite(c) | (c < cfg["conf_min"])
    if cfg.get("treat_zero_as_missing", True):
        bad |= (x == 0) & (y == 0)
    x[bad] = np.nan
    y[bad] = np.nan
    conf_eff = np.where(np.isfinite(c), c, 0.0)

    for r in range(R):
        x[:, r] = _interp_gaps(x[:, r], cfg["max_interp_gap"])
        y[:, r] = _interp_gaps(y[:, r], cfg["max_interp_gap"])

    core_valid = np.isfinite(x[:, :4]).all(axis=1) & np.isfinite(y[:, :4]).all(axis=1)
    valid_frac = float(core_valid.mean())
    out = np.full(len(names), np.nan, dtype=np.float64)
    out[-1] = valid_frac
    out[-3] = float(conf_eff[:, :4].mean())
    out[-2] = float(conf_eff[:, :4].min())
    if valid_frac < cfg["min_valid_frac"] or core_valid.sum() < 2:
        return _ret(out, False)

    ls = np.stack([x[:, 0], y[:, 0]], 1)
    rs = np.stack([x[:, 1], y[:, 1]], 1)
    lh = np.stack([x[:, 2], y[:, 2]], 1)
    rh = np.stack([x[:, 3], y[:, 3]], 1)
    nanmask = ~core_valid
    for a in (ls, rs, lh, rh):
        a[nanmask] = np.nan
    sc, hc = (ls + rs) / 2.0, (lh + rh) / 2.0
    bc = (sc + hc) / 2.0
    t = sc - hc
    tl = np.hypot(t[:, 0], t[:, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # FIX (v3): body scale = a HIGH percentile of torso length, not the median. When someone bends
        # or sits facing the camera the torso foreshortens for most of the window; a median scale then
        # shrinks and inflates every normalised displacement (looks like a big drop).
        scale = np.nanpercentile(tl, 90)
    if not np.isfinite(scale) or scale <= 1e-9:
        return _ret(out, False)
    tl_safe = np.where(tl > 1e-9, tl, np.nan)

    first = int(np.flatnonzero(core_valid)[0])
    s = {}
    s["torso_angle"] = np.degrees(np.arctan2(np.abs(t[:, 0]), np.abs(t[:, 1])))
    s["torso_ux"] = t[:, 0] / tl_safe
    s["torso_uy"] = t[:, 1] / tl_safe
    s["torso_ratio"] = tl / scale
    s["shoulder_width"] = np.hypot(*(ls - rs).T) / scale
    s["hip_width"] = np.hypot(*(lh - rh).T) / scale
    s["bc_x_rel"] = (bc[:, 0] - bc[first, 0]) / scale
    s["bc_y_rel"] = (bc[:, 1] - bc[first, 1]) / scale
    s["sc_y_rel"] = (sc[:, 1] - sc[first, 1]) / scale
    s["hc_y_rel"] = (hc[:, 1] - hc[first, 1]) / scale
    s["v_bc_x"] = _diff(s["bc_x_rel"])
    s["v_bc_y"] = _diff(s["bc_y_rel"])
    s["v_sc_y"] = _diff(s["sc_y_rel"])
    s["v_hc_y"] = _diff(s["hc_y_rel"])
    s["speed"] = np.hypot(s["v_bc_x"], s["v_bc_y"])

    if R > len(CORE_ROLES):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            xmin, xmax = np.nanmin(x, axis=1), np.nanmax(x, axis=1)
            ymin, ymax = np.nanmin(y, axis=1), np.nanmax(y, axis=1)
        bw, bh = xmax - xmin, ymax - ymin
        bw[nanmask], bh[nanmask] = np.nan, np.nan
        bh_safe = np.where(bh > 1e-9, bh, np.nan)
        s["bbox_aspect"] = bw / bh_safe
        s["bbox_h_rel"] = bh / scale
        s["bbox_w_rel"] = bw / scale
        # roles order (EXTENDED_ROLES): 4 nose, 5 l_knee, 6 r_knee, 7 l_ankle, 8 r_ankle
        ank_y = _nanmean_cols(y[:, 7], y[:, 8])
        s["hip_ankle_gap"] = (ank_y - hc[:, 1]) / scale            # ~2 standing, ~1 seated, ~0 lying
        s["knee_angle"] = _nanmean_cols(_knee_angle(x[:, 2], y[:, 2], x[:, 5], y[:, 5], x[:, 7], y[:, 7]),
                                        _knee_angle(x[:, 3], y[:, 3], x[:, 6], y[:, 6], x[:, 8], y[:, 8]))
        s["nose_hip_dy"] = (hc[:, 1] - y[:, 4]) / scale            # head above hips > 0
        s["hip_knee_gap"] = (_nanmean_cols(y[:, 5], y[:, 6]) - hc[:, 1]) / scale   # posture only, NOT a model feature
        for k in ("hip_ankle_gap", "knee_angle", "nose_hip_dy", "hip_knee_gap"):
            s[k][nanmask] = np.nan

    vals = []
    for name in _SERIES_CORE + (_SERIES_EXT if R > len(CORE_ROLES) else []):
        vals += _stats(s[name])
    out[:len(vals)] = vals
    if not return_posture:
        return out, True
    pscale = max(scale, float(ref_scale)) if (ref_scale is not None and np.isfinite(ref_scale)) else scale
    gap_p = _end(s["hip_ankle_gap"] * scale / pscale) if "hip_ankle_gap" in s else np.nan
    knee_p = _end(s["hip_knee_gap"] * scale / pscale) if "hip_knee_gap" in s else np.nan
    pst = posture_state(s, cfg, gap=gap_p, ratio=_end(tl / pscale), knee_gap=knee_p)
    pst["scale"] = float(scale)
    return out, True, pst


# --------------------------------------------------------------------------
# Windows over a dense video array
# --------------------------------------------------------------------------
def window_starts(T, cfg):
    W, S = cfg["window_frames"], cfg["stride"]
    if T < W:
        return [0] if (cfg.get("pad_short", True) and T > 0) else []
    starts = list(range(0, T - W + 1, S))
    if starts[-1] != T - W:
        starts.append(T - W)
    return starts


def get_window(arr, start, cfg):
    """Return (window[W,R,3], padded: bool). Short videos are edge-padded (documented rule)."""
    W = cfg["window_frames"]
    T = arr.shape[0]
    if T < W:
        pad = np.repeat(arr[-1:], W - T, axis=0)
        return np.concatenate([arr, pad], axis=0), True
    return arr[start:start + W], False


def featurize_video_array(arr, frames, cfg):
    """All windows of one video -> dict of arrays (one row per window), incl. posture per window."""
    starts = window_starts(arr.shape[0], cfg)
    F = len(feature_names(cfg))
    n = len(starts)
    feats = np.full((n, F), np.nan, dtype=np.float64)
    ok = np.zeros(n, dtype=bool)
    padded = np.zeros(n, dtype=bool)
    down = np.zeros(n, dtype=bool)
    up = np.zeros(n, dtype=bool)
    p_torso, p_gap, p_aspect = (np.full(n, np.nan) for _ in range(3))
    pf = PostureFilter(cfg)          # v3.1: stateful down decision across consecutive windows
    sf = np.zeros(n, dtype=np.int64)
    ef = np.zeros(n, dtype=np.int64)
    for i, st in enumerate(starts):
        win, pad = get_window(arr, st, cfg)
        feats[i], ok[i], pst = window_features(win, cfg, return_posture=True, ref_scale=pf.ref_scale)
        down[i] = pf.update(pst, ok[i], pst.get("scale"))
        up[i] = bool(pst["is_up"]) and ok[i]
        p_torso[i], p_gap[i], p_aspect[i] = pst["torso_end"], pst["gap_end"], pst["aspect_end"]
        padded[i] = pad
        sf[i] = frames[st]
        ef[i] = frames[min(st + cfg["window_frames"], arr.shape[0]) - 1]
    return dict(features=feats, ok=ok, padded=padded, start_frame=sf, end_frame=ef,
                start_idx=np.array(starts, dtype=np.int64), down=down, up=up,
                pst_torso_end=p_torso, pst_gap_end=p_gap, pst_aspect_end=p_aspect)


# --------------------------------------------------------------------------
# Temporal fall-event logic
# --------------------------------------------------------------------------
class EventDetector:
    """Fall event = (1) CANDIDATE: `min_consecutive` consecutive windows with score >= threshold,
    then (2) VERIFY (optional, require_down=True): within `confirm_horizon` windows after the candidate
    starts, the person must be DOWN (lying / low-horizontal) for `down_min` consecutive windows.

    FIX (v3): the old detector confirmed on the candidate alone, and the tuned min_consecutive was 1,
    so ONE window with a high score raised an alert (sitting down, bending, a tracking glitch).
    A candidate that never reaches the 'down' state (person sits, bends and stands up, or keeps
    standing) is REJECTED and logged in `self.rejected`.

    v3.1 EXIT RULE (require_down=True): a confirmed event ends when the person is CLEARLY UP (standing)
    for `up_exit_windows` consecutive windows - NOT when the model score drops. The old rule waited for
    `reset_consecutive` low-score windows; the classifier keeps scoring the stand-up motion (and windows
    that still contain lying frames) high, so FALL lingered for seconds after standing, and a still,
    lying person whose score dropped could be cleared while still on the floor.

    update(t, score, down, up): t is any monotonically increasing time unit (frame index or seconds);
    `cooldown` is in the same unit. Non-finite scores ('unknown', e.g. pose lost) leave the state
    unchanged. With require_down=False it behaves like the original detector.
    """

    def __init__(self, threshold, min_consecutive=3, reset_consecutive=3, cooldown=0.0,
                 require_down=False, down_min=2, confirm_horizon=12, up_exit_windows=2,
                 max_pending_gap=6, rearm_after=30):
        self.threshold = float(threshold)
        self.min_consecutive = int(min_consecutive)
        self.reset_consecutive = int(reset_consecutive)
        self.cooldown = float(cooldown)
        self.require_down = bool(require_down)
        self.down_min = int(down_min)
        self.confirm_horizon = int(confirm_horizon)
        self.up_exit_windows = int(up_exit_windows)
        self.max_pending_gap = int(max_pending_gap)   # v4: unknown windows after which a candidate expires
        self.rearm_after = int(rearm_after)           # v4: windows unseen / not down after which an event ends
        self.reset()

    def reset(self):
        self.pos_run = 0
        self.neg_run = 0
        self.up_run = 0
        self.gap_run = 0
        self.notdown_run = 0
        self.run_start = None
        self.active = False
        self.last_alert_t = None
        self.events = []
        self.rejected = []
        self.pending = None
        self._cur = None

    def _cooldown_ok(self, t):
        return self.last_alert_t is None or (t - self.last_alert_t) >= self.cooldown

    def _end_event(self, t):
        self.active = False
        self._cur["end_t"] = t
        self._cur = None
        self.up_run = 0
        self.notdown_run = 0

    def update(self, t, score, down=None, up=None):
        is_down = bool(down) if down is not None else False
        if self.active and self.require_down and up is not None:
            # posture-based exit works even when the score is unknown (NaN)
            self.up_run = self.up_run + 1 if (bool(up) and not is_down) else 0
            if self.up_run >= self.up_exit_windows:
                self._end_event(t)
                return None
        known = score is not None and bool(np.isfinite(score))
        self.gap_run = 0 if known else self.gap_run + 1
        if self.active and self.require_down and down is not None:
            # v4 FIX: an event used to stay active for ever if the person left the view or ended seated,
            # so the NEXT fall was never reported.
            self.notdown_run = 0 if is_down else self.notdown_run + 1
            if self.gap_run >= self.rearm_after or self.notdown_run >= self.rearm_after:
                self._end_event(t)
                self.pos_run = 0
                return None
        if not known:
            if self.gap_run > self.max_pending_gap:
                self.pos_run = 0          # high scores separated by a long gap are not consecutive
                if self.pending is not None:
                    # v4 FIX: an old candidate could be confirmed minutes later
                    self.rejected.append(dict(start_t=self.pending["start_t"], cand_t=self.pending["cand_t"], rejected_t=t,
                                              peak_score=self.pending["peak_score"], reason="pose lost before confirmation"))
                    self.pending = None
            return None
        hi = score >= self.threshold
        if hi:
            if self.pos_run == 0:
                self.run_start = t
            self.pos_run += 1
            self.neg_run = 0
        else:
            self.pos_run = 0
            self.neg_run += 1

        if self.active:
            if hi and self._cur is not None:
                self._cur["peak_score"] = max(self._cur["peak_score"], float(score))
            if self.require_down and up is not None:
                return None               # v3.1: only 'clearly up' (handled above) ends the event
            if (not hi) and self.neg_run >= self.reset_consecutive and not (self.require_down and is_down):
                self._end_event(t)        # legacy rule (no posture information available)
            return None

        if self.pending is None:
            if hi and self.pos_run >= self.min_consecutive and self._cooldown_ok(t):
                self.pending = dict(start_t=self.run_start, cand_t=t, n=0, down_run=0, peak_score=float(score))
            else:
                return None
        p = self.pending
        p["n"] += 1
        p["peak_score"] = max(p["peak_score"], float(score))
        p["down_run"] = p["down_run"] + 1 if is_down else 0
        if (not self.require_down) or p["down_run"] >= self.down_min:
            self.pending = None
            self.active = True
            self.last_alert_t = t
            self._cur = dict(start_t=p["start_t"], confirm_t=t, end_t=None, peak_score=p["peak_score"])
            self.events.append(self._cur)
            return dict(self._cur)
        if p["n"] >= self.confirm_horizon:
            self.rejected.append(dict(start_t=p["start_t"], cand_t=p["cand_t"], rejected_t=t,
                                      peak_score=p["peak_score"], reason="never reached 'down' posture"))
            self.pending = None
            self.pos_run = 0          # a new candidate needs a NEW run of high scores
        return None

    def finalize(self, t):
        if self.active and self._cur is not None:
            self._cur["end_t"] = t
        if self.pending is not None:
            self.rejected.append(dict(start_t=self.pending["start_t"], cand_t=self.pending["cand_t"], rejected_t=t,
                                      peak_score=self.pending["peak_score"], reason="video ended before 'down' posture"))
            self.pending = None
        self.active = False
        self._cur = None
        return self.events


def make_detector(event_cfg, cooldown=None):
    """Build an EventDetector from a saved event_config.json dict (old configs still work)."""
    ev = event_cfg
    return EventDetector(ev["threshold"], ev["min_consecutive"], ev.get("reset_consecutive", 3),
                         ev.get("cooldown", 0.0) if cooldown is None else cooldown,
                         require_down=ev.get("require_down", False), down_min=ev.get("down_min", 2),
                         confirm_horizon=ev.get("confirm_horizon", 12), up_exit_windows=ev.get("up_exit_windows", 2),
                         max_pending_gap=ev.get("max_pending_gap", 6), rearm_after=ev.get("rearm_after", 30))


def detect_events(times, scores, event_cfg, downs=None, ups=None):
    """Run the detector over an ordered sequence of (time, score[, down[, up]])."""
    det = make_detector(event_cfg)
    if downs is None:
        downs = [None] * len(times)
    if ups is None:
        ups = [None] * len(times)
    for t, sc, dn, u in zip(times, scores, downs, ups):
        det.update(t, sc, dn, u)
    if len(times):
        det.finalize(times[-1])
    return det.events


# --------------------------------------------------------------------------
# Artifacts
# --------------------------------------------------------------------------
def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_artifacts(directory):
    """Load a trained model. joblib files can run code when loaded: only load artifacts you created."""
    import joblib
    d = str(directory)
    manifest = os.path.join(d, "artifact_hashes.json")
    if not os.path.exists(manifest):
        raise FileNotFoundError("artifact_hashes.json missing: retrain/save with this notebook version (Section 9).")
    with open(manifest) as fh:
        for name, digest in json.load(fh).items():
            if file_sha256(os.path.join(d, name)) != digest:
                raise ValueError(f"integrity check failed for {name}: do not load these artifacts")
    with open(os.path.join(d, "feature_config.json")) as fh:
        fc = json.load(fh)
    with open(os.path.join(d, "event_config.json")) as fh:
        ev = json.load(fh)
    saved = fc["preprocessing_cfg"].get("feature_version")
    if saved != FEATURE_VERSION:
        raise ValueError(f"artifacts use feature version {saved!r}, code is {FEATURE_VERSION!r}: retrain")
    model = joblib.load(os.path.join(d, "model.joblib"))
    clf = getattr(model, "named_steps", {}).get("clf")
    if clf is not None and "n_jobs" in clf.get_params():
        clf.set_params(n_jobs=1)          # one window at a time: thread start-up costs more than it saves
    sel = [fc["feature_names"].index(n) for n in fc["selected_features"]]
    return dict(model=model, cfg=fc["preprocessing_cfg"], feature_names=fc["feature_names"],
                selected_idx=sel, selected_features=fc["selected_features"], event_cfg=ev,
                role_to_name=fc["role_to_dataset_name"], dir=d)


def predict_scores(art, feats_full):
    """Fall probability (UNCALIBRATED model score) for full-width feature rows."""
    feats_full = np.atleast_2d(np.asarray(feats_full, dtype=np.float64))
    X = feats_full[:, art["selected_idx"]]
    return art["model"].predict_proba(X)[:, 1]
