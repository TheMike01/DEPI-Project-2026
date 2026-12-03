"""fall_alerts.py -- alarm sound, Amazon SNS notification, repeat protection and evaluation.

PROTOTYPE ONLY. Not a medical device and not a replacement for emergency services.
No credentials are read or stored here: boto3 uses the notebook's IAM role.
"""
import base64
import datetime as dt
import hashlib
import html
import io
import json
import os
import re
import time
import wave

import numpy as np

ARN_RE = re.compile(r"^arn:aws[a-zA-Z-]*:sns:([a-z0-9-]+):\d{12}:[A-Za-z0-9_-]{1,256}$")
SAMPLE_RATE = 16000
DISCLAIMER = "Prototype alert: it can be wrong or miss falls. Check on the person; call emergency services if needed."


def mask(text):
    """Hide 12-digit AWS account ids and phone numbers in anything that gets printed or logged."""
    text = re.sub(r"(?<!\d)\d{8}(\d{4})(?!\d)", r"********\1", str(text))
    return re.sub(r"\+\d{5,12}(\d{3})", r"+*****\1", text)


# ---------------------------------------------------------------- Amazon SNS
def make_sns_client(region):
    import boto3
    from botocore.config import Config
    # short timeouts: a network problem must not freeze the monitoring loop for minutes
    return boto3.client("sns", region_name=region,
                        config=Config(connect_timeout=3, read_timeout=5,
                                      retries={"mode": "standard", "total_max_attempts": 3}))


def send_sns(topic_arn, subject, message, region=None, sms_text=None, client=None):
    """Publish to an EXISTING standard topic. Never creates topics or subscriptions.

    ok=True means SNS ACCEPTED the message. It does not prove that a person received it.
    sms_text: short text used for SMS subscribers (email subscribers get `message`).
    """
    m = ARN_RE.match(str(topic_arn or ""))
    if not m:
        return dict(ok=False, error="SNS_TOPIC_ARN is blank or not a standard SNS topic ARN")
    arn_region = m.group(1)
    if region and region != arn_region:
        print(f"NOTE: using the topic's Region ({arn_region}), not the session Region ({region}).")
    subject = re.sub(r"[\x00-\x1f\x7f]+", " ", str(subject)).encode("ascii", "ignore").decode()
    subject = " ".join(subject.split())[:99] or "Fall alert"       # SNS: fewer than 100 characters
    kwargs = dict(TopicArn=topic_arn, Subject=subject, Message=str(message))
    if sms_text:
        sms = str(sms_text).encode("ascii", "ignore").decode()[:140]
        kwargs.update(MessageStructure="json",
                      Message=json.dumps({"default": str(message), "email": str(message), "sms": sms}),
                      MessageAttributes={"AWS.SNS.SMS.SMSType": {"DataType": "String", "StringValue": "Transactional"}})
    try:
        client = client or make_sns_client(arn_region)
        resp = client.publish(**kwargs)
        return dict(ok=True, message_id=resp.get("MessageId"))
    except Exception as exc:                       # report, never crash the detection loop
        return dict(ok=False, error=mask(f"{type(exc).__name__}: {exc}"))


# ---------------------------------------------------------------- Audible alarm
def _tone(freq, seconds, volume=0.6):
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    ramp = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.01)
    return (volume * ramp * np.sin(2 * np.pi * freq * t) * 32767).astype("<i2")


def build_alarm_wav(polly_client=None, voice="Joanna",
                    text="Warning. Possible fall detected. Please check on the person now."):
    """Return (wav_bytes, description). Two-tone siren, plus an Amazon Polly voice if a client works."""
    parts = [_tone(f, 0.35) for _ in range(3) for f in (880, 660)]
    how = "two-tone siren"
    if polly_client is not None:
        try:
            r = polly_client.synthesize_speech(Text=text, VoiceId=voice, Engine="standard",
                                               OutputFormat="pcm", SampleRate=str(SAMPLE_RATE))
            pcm = r["AudioStream"].read()
            parts += [np.zeros(SAMPLE_RATE // 4, dtype="<i2"), np.frombuffer(pcm[:len(pcm) // 2 * 2], dtype="<i2")]
            how = "two-tone siren + Amazon Polly voice"
        except Exception as exc:
            how = f"two-tone siren only (Polly unavailable: {type(exc).__name__})"
    parts.append(np.zeros(SAMPLE_RATE // 2, dtype="<i2"))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(np.concatenate(parts).tobytes())
    return buf.getvalue(), how


def show_alarm(wav_bytes, text):
    """Play a LOOPING alarm in the browser tab that shows this notebook (press pause to silence)."""
    from IPython.display import HTML, display
    src = base64.b64encode(wav_bytes).decode()
    display(HTML(
        '<div style="background:#b00020;color:#fff;padding:12px;font-size:18px;font-weight:bold">'
        f'ALARM: {html.escape(str(text))}<br>'
        f'<audio autoplay loop controls src="data:audio/wav;base64,{src}"></audio><br>'
        '<span style="font-size:13px">No sound? Press play, unmute the tab, and check the device volume.</span></div>'))


# ---------------------------------------------------------------- Repeat protection
def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / union if union > 0 else 0.0


class AlertGate:
    """Decides what to do with a confirmed event and remembers it in a JSON ledger on the notebook disk.

    decide() returns one of
      'duplicate'  same recording + same person/place within cooldown_s (also true when you re-run a video)
      'alarm_only' sound the alarm but do not notify again (another clip of this camera was just notified,
                   or the hourly cap is reached)
      'send'       sound the alarm and notify
    A failed publish never blocks a later attempt. Designed for ONE running kernel (no file locking).
    """

    def __init__(self, ledger_path, cooldown_s=60.0, cross_clip_cooldown_s=60.0, max_per_hour=6,
                 pending_timeout_s=120.0, clock=time.time):
        self.path = str(ledger_path)
        self.cooldown_s, self.cross_s = float(cooldown_s), float(cross_clip_cooldown_s)
        self.max_per_hour, self.pending_timeout_s, self.clock = int(max_per_hour), float(pending_timeout_s), clock
        self.records = self._load()

    def _load(self):
        if not os.path.exists(self.path):
            return []
        try:
            with open(self.path) as fh:
                return list(json.load(fh))
        except Exception as exc:               # fail OPEN: a damaged ledger must not silence alerts
            os.replace(self.path, self.path + ".corrupt")
            print(f"WARNING: alert ledger unreadable ({type(exc).__name__}); starting a new one.")
            return []

    def _save(self):
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(self.records[-2000:], fh, indent=1)
            os.replace(tmp, self.path)
        except OSError as exc:
            print(f"WARNING: could not save the alert ledger ({exc}); repeat protection is memory-only.")

    def _counts(self, r, now):
        return r["status"] == "sent" or (r["status"] == "pending" and now - r["wall"] < self.pending_timeout_s)

    def decide(self, mode, camera, source_id, t_s, track_id, box=None):
        now = self.clock()
        eid = hashlib.sha256(f"{mode}|{camera}|{source_id}|{track_id}|{t_s:.1f}".encode()).hexdigest()[:16]
        prior = [r for r in self.records if r["mode"] == mode and r["camera"] == camera and self._counts(r, now)]
        for r in prior:
            same_who = r["track_id"] == track_id or box is None or r["box"] is None or _iou(box, r["box"]) >= 0.3
            if r["source_id"] == source_id and abs(t_s - r["t_s"]) < self.cooldown_s and same_who:
                return "duplicate", eid, f"already notified as event {r['event_id']}"
        decision, why = "send", ""
        if any(r["source_id"] != source_id and 0 <= now - r["wall"] < self.cross_s for r in prior):
            decision, why = "alarm_only", f"this camera was notified less than {self.cross_s:.0f}s ago"
        elif sum(1 for r in self.records if r["mode"] == mode and self._counts(r, now) and now - r["wall"] < 3600) >= self.max_per_hour:
            decision, why = "alarm_only", f"hourly cap of {self.max_per_hour} notifications reached"
        self.records.append(dict(event_id=eid, mode=mode, camera=camera, source_id=source_id, t_s=float(t_s),
                                 track_id=track_id, box=None if box is None else [float(v) for v in box],
                                 wall=now, status="pending" if decision == "send" else "alarm_only", detail=why))
        self._save()
        return decision, eid, why

    def mark(self, event_id, status, detail=""):
        for r in reversed(self.records):
            if r["event_id"] == event_id:
                r.update(status=status, detail=str(detail))
                break
        self._save()

    def reset(self):
        """Forget all history. Use only for testing."""
        self.records = []
        self._save()


class AlertDispatcher:
    """Callable used by fall_runtime.monitor_video: alarm first, then SNS, with a console fallback."""

    def __init__(self, gate, topic_arn="", region=None, dry_run=True, alarm=None, sms=False, sns_client=None):
        self.gate, self.topic_arn, self.region = gate, topic_arn, region
        self.dry_run, self.alarm, self.sms, self.sns_client = bool(dry_run), alarm, bool(sms), sns_client
        self.log = []

    def __call__(self, info):
        mode = "dry" if self.dry_run else "live"
        decision, eid, why = self.gate.decide(mode, info["camera"], info["source_id"], info["t_s"],
                                              info["track_id"], info.get("box"))
        out = dict(info, event_id=eid, decision=decision, reason=why, alarm_ok=None, sns=None)
        self.log.append(out)
        if decision == "duplicate":
            print(f"Repeat suppressed ({why}).")
            return out
        when = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        short = f"POSSIBLE FALL {info['camera']} {when[11:16]}UTC id {eid[:8]}. Check now. Prototype alert."
        body = (f"POSSIBLE FALL detected.\nCamera/location: {info['camera']}\nAlert time: {when}\n"
                f"Recording: {info.get('source_name', '?')} at {info['t_s']:.1f}s, person track {info['track_id']}\n"
                f"Model score (not a probability): {info['score']:.2f}\nEvent ID: {eid}\n\n{DISCLAIMER}")
        if self.alarm is not None:
            try:
                self.alarm(f"possible fall - {info['camera']} - event {eid[:8]}")
                out["alarm_ok"] = True              # the player was shown; only a person can confirm it was heard
            except Exception as exc:
                out["alarm_ok"] = False
                print(f"ALARM FAILED: {type(exc).__name__}: {exc}")
        if decision == "alarm_only":
            print(f"Notification not repeated ({why}).")
            return out
        if self.dry_run:
            print(f"[DRY RUN - nothing sent]\n{body}")
            self.gate.mark(eid, "sent", "dry run")
            out["sns"] = dict(ok=True, dry_run=True)
            return out
        r = send_sns(self.topic_arn, f"Possible fall: {info['camera']}", body, self.region,
                     sms_text=short if self.sms else None, client=self.sns_client)
        out["sns"] = r
        self.gate.mark(eid, "sent" if r["ok"] else "failed", r.get("message_id") or r.get("error"))
        if r["ok"]:
            print(f"SNS accepted the alert (MessageId {r['message_id']}).")
        else:
            print("!" * 70 + f"\nSNS FAILED: {r['error']}\nNOBODY HAS BEEN NOTIFIED. Message was:\n{body}\n" + "!" * 70)
        return out


# ---------------------------------------------------------------- Measuring misses and false alarms
def wilson_interval(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))


def score_alerts(falls, alerts, durations_s, early_s=0.5, max_delay_s=10.0):
    """falls: list of (video, start_s, end_s). alerts: list of (video, alert_s).
    durations_s: {video: seconds} for EVERY evaluated video, including those with no fall or no alert.
    One alert can detect one fall: window [start - early_s, end + max_delay_s]. Extra alerts for an
    already-detected fall are 'repeats'; alerts matching no fall are false alarms.
    """
    unknown = ({f[0] for f in falls} | {a[0] for a in alerts}) - set(durations_s)
    if unknown:
        raise ValueError(f"videos missing from durations_s: {sorted(unknown)}")
    falls = sorted(falls, key=lambda f: (f[0], f[1]))
    hit, delays, false_alarms, repeats = [False] * len(falls), [], [], 0
    for video, t in sorted(alerts, key=lambda a: (a[0], a[1])):
        cand = [i for i, (v, s, e) in enumerate(falls) if v == video and s - early_s <= t <= e + max_delay_s]
        free = [i for i in cand if not hit[i]]
        if free:
            hit[free[0]] = True
            delays.append(t - falls[free[0]][1])
        elif cand:
            repeats += 1
        else:
            false_alarms.append((video, t))
    n, tp, fp = len(falls), sum(hit), len(false_alarms)
    hours = sum(durations_s.values()) / 3600.0
    return dict(falls=n, detected=tp, missed=n - tp, sensitivity=tp / n if n else float("nan"),
                sensitivity_95ci=wilson_interval(tp, n), false_alarms=fp, hours=hours,
                false_alarms_per_hour=fp / hours if hours else float("nan"),
                precision=tp / (tp + fp) if tp + fp else float("nan"), repeats=repeats,
                median_delay_s=float(np.median(delays)) if delays else float("nan"),
                missed_list=[f for f, h in zip(falls, hit) if not h], false_alarm_list=false_alarms)
