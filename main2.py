"""
AutismBuds backend (laptop-audio build) — FastAPI server that:
  - accepts a WebSocket connection from the ESP32 wearable (/ws/device),
    which now ONLY sends sensor readings (no Bluetooth/A2DP on the ESP32)
  - runs irregular-heartbeat detection on each incoming reading
  - plays an alert .mp3 locally on THIS machine's default audio output
    (i.e. through whatever Bluetooth earbuds/speaker the laptop itself is
    paired to and using) instead of telling the ESP32 to play it — which
    sound plays is controlled by the "sound_mode" setting (see below)
  - broadcasts live state to any number of dashboard browsers (/ws/dashboard)
  - exposes the same small REST API for history/stats/alerts/settings/CSV export

Use this build if the ESP32 has trouble pairing with the earbuds directly:
pair the earbuds with the laptop the normal OS way instead, and run this.
The dashboard itself lives in ../frontend/sensesooth (Next.js) and talks to this
server cross-origin (its own dev/prod server on a different port), hence CORS below.

Alert sounds: drop two mp3 files in backend/sounds/ named exactly
"sound1.mp3" (Sound 1) and "sound2.mp3" (Sound 2). Which one plays on a given
alert is controlled by Settings.sound_mode:
  - "sound1"      always play sound1.mp3
  - "sound2"      always play sound2.mp3
  - "random"      pick one at random on each alert
  - "alternating" flip between the two on every new alert

Extra dependency vs. main.py:  pygame (mp3 decode + playback)  (see requirements2.txt)

Run with:  uvicorn main2:app --reload --host 0.0.0.0 --port 8000
"""

import csv
import io
import logging
import random
import time
from collections import deque
from pathlib import Path
from typing import Literal, Optional

import pygame
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

logger = logging.getLogger("autismbuds")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s", datefmt="%H:%M:%S")

app = FastAPI(title="AutismBuds Backend (laptop audio)")

# Browser dashboard (Next.js, typically http://localhost:3000) calls this API
# cross-origin. Wide open for a local science-fair demo — no cookies/auth involved.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Config / tunable thresholds (live-editable via POST /api/settings)
# ---------------------------------------------------------------------------

SoundMode = Literal["sound1", "sound2", "random", "alternating"]


class Settings(BaseModel):
    low_bpm: float = 50.0          # below this = irregular (bradycardia-ish)
    high_bpm: float = 120.0        # above this = irregular (tachycardia-ish)
    confirm_readings: int = 3      # consecutive out-of-band readings to flag irregular
    clear_readings: int = 3        # consecutive in-band readings to clear irregular
    alert_max_seconds: float = 8.0  # hard cap on how long the alert sound plays
    sound_mode: SoundMode = "alternating"  # which mp3 plays on each alert


settings = Settings()

HISTORY_MAXLEN = 300  # ~5 min at 1 reading/sec

# ---------------------------------------------------------------------------
# In-memory session state
# ---------------------------------------------------------------------------

history: deque = deque(maxlen=HISTORY_MAXLEN)
alert_log: list = []  # [{start_ts, end_ts, reason, peak_bpm}]

state = {
    "bpm": 0.0,
    "finger_detected": False,
    "status": "unknown",       # "regular" | "irregular" | "unknown"
    "sound_on": False,
    "device_connected": False,
    "last_seen": None,
    "out_of_band_streak": 0,
    "in_band_streak": 0,
    "alert_started_at": None,
    "current_alert": None,     # index into alert_log while an alert is open
}


class ConnectionManager:
    def __init__(self):
        self.dashboards: set[WebSocket] = set()
        self.device: Optional[WebSocket] = None

    async def broadcast_dashboards(self, payload: dict):
        dead = []
        for ws in self.dashboards:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.dashboards.discard(ws)


manager = ConnectionManager()


def public_state() -> dict:
    return {
        "bpm": round(state["bpm"], 1),
        "finger_detected": state["finger_detected"],
        "status": state["status"],
        "sound_on": state["sound_on"],
        "device_connected": state["device_connected"],
        "last_seen": state["last_seen"],
        "ts": time.time(),
    }


# ---------------------------------------------------------------------------
# Local alert audio — plays an mp3 through the laptop's current default
# output device. Pair your Bluetooth earbuds/speaker with the laptop the
# normal OS way and make sure they're selected as the output device; this
# just plays through whatever that is.
# ---------------------------------------------------------------------------

SOUNDS_DIR = Path(__file__).resolve().parent / "sounds"
SOUND_FILES: dict[str, Path] = {
    "sound1": SOUNDS_DIR / "sound1.mp3",
    "sound2": SOUNDS_DIR / "sound2.mp3",
}

pygame.mixer.init()

# Which sound "alternating" mode plays next; flips every time it's used.
_next_alternating_key = "sound1"


def _pick_sound_key() -> str:
    """Decide which sound file to play for a newly-starting alert, per the
    current sound_mode setting."""
    global _next_alternating_key

    mode = settings.sound_mode
    if mode == "sound1" or mode == "sound2":
        return mode
    if mode == "random":
        return random.choice(["sound1", "sound2"])

    # "alternating"
    key = _next_alternating_key
    _next_alternating_key = "sound2" if key == "sound1" else "sound1"
    return key


class AlertPlayer:
    """Loops one mp3 (via pygame.mixer.music) through this machine's current
    default output device until stop() is called."""

    def __init__(self):
        self._playing_key: Optional[str] = None

    def start(self, key: str):
        path = SOUND_FILES.get(key)
        if path is None or not path.exists():
            logger.warning(
                "alert audio: %s not found (expected %s) — drop your mp3 files in backend/sounds/",
                key, path,
            )
            return
        try:
            pygame.mixer.music.load(str(path))
            pygame.mixer.music.play(loops=-1)  # loop until stop() — alert_max_seconds caps how long
            self._playing_key = key
            logger.info("alert audio: started (%s -> %s)", key, path.name)
        except Exception:
            logger.exception("alert audio playback failed")

    def stop(self):
        if self._playing_key is not None:
            pygame.mixer.music.stop()
            logger.info("alert audio: stopped")
            self._playing_key = None


alert_player = AlertPlayer()


async def evaluate_reading(reading: dict):
    """Apply irregularity rules to one incoming sensor reading and update state."""
    bpm = float(reading.get("bpm", 0))
    finger = bool(reading.get("finger_detected", False))
    now = time.time()

    state["bpm"] = bpm
    state["finger_detected"] = finger
    state["device_connected"] = True
    state["last_seen"] = now

    if finger and bpm > 0:
        history.append({"ts": now, "bpm": bpm})

    out_of_band = finger and bpm > 0 and (bpm < settings.low_bpm or bpm > settings.high_bpm)

    if not finger or bpm <= 0:
        # no reliable reading right now; don't flip status on noise
        state["status"] = "unknown"
    elif out_of_band:
        state["out_of_band_streak"] += 1
        state["in_band_streak"] = 0
        if state["out_of_band_streak"] >= settings.confirm_readings:
            state["status"] = "irregular"
    else:
        state["in_band_streak"] += 1
        state["out_of_band_streak"] = 0
        if state["in_band_streak"] >= settings.clear_readings:
            state["status"] = "regular"

    update_alert(now, bpm)


def update_alert(now: float, bpm: float):
    """Start/stop the local alert sound based on current status, and log events."""
    should_sound = state["status"] == "irregular"

    if should_sound and not state["sound_on"]:
        state["sound_on"] = True
        state["alert_started_at"] = now
        alert_log.append({"start_ts": now, "end_ts": None, "reason": "bpm_out_of_band", "peak_bpm": bpm})
        state["current_alert"] = len(alert_log) - 1
        alert_player.start(_pick_sound_key())

    elif state["sound_on"]:
        timed_out = state["alert_started_at"] is not None and (now - state["alert_started_at"]) >= settings.alert_max_seconds
        if not should_sound or timed_out:
            state["sound_on"] = False
            state["alert_started_at"] = None
            if state["current_alert"] is not None:
                alert_log[state["current_alert"]]["end_ts"] = now
                state["current_alert"] = None
            alert_player.stop()
        elif bpm and state["current_alert"] is not None:
            entry = alert_log[state["current_alert"]]
            entry["peak_bpm"] = max(entry["peak_bpm"], bpm)


# ---------------------------------------------------------------------------
# WebSocket: ESP32 device (sensor readings only in this build)
# ---------------------------------------------------------------------------

@app.websocket("/ws/device")
async def ws_device(websocket: WebSocket):
    await websocket.accept()
    manager.device = websocket
    state["device_connected"] = True
    client = f"{websocket.client.host}:{websocket.client.port}" if websocket.client else "unknown"
    logger.info("ESP32 connected (%s)", client)
    try:
        while True:
            data = await websocket.receive_json()
            logger.info(
                "reading: bpm=%s finger_detected=%s ir=%s",
                data.get("bpm"), data.get("finger_detected"), data.get("ir"),
            )
            await evaluate_reading(data)
            await manager.broadcast_dashboards(public_state())
    except WebSocketDisconnect:
        logger.info("ESP32 disconnected (%s)", client)
    finally:
        if manager.device is websocket:
            manager.device = None
        state["device_connected"] = False
        await manager.broadcast_dashboards(public_state())


# ---------------------------------------------------------------------------
# WebSocket: dashboard browsers
# ---------------------------------------------------------------------------

@app.websocket("/ws/dashboard")
async def ws_dashboard(websocket: WebSocket):
    await websocket.accept()
    manager.dashboards.add(websocket)
    try:
        await websocket.send_json(public_state())
        while True:
            # dashboards don't need to send anything; keep the socket alive
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        manager.dashboards.discard(websocket)


# ---------------------------------------------------------------------------
# REST API
# ---------------------------------------------------------------------------

@app.get("/api/status")
def get_status():
    return public_state()


@app.get("/api/history")
def get_history():
    return list(history)


@app.get("/api/stats")
def get_stats():
    bpms = [h["bpm"] for h in history]
    if not bpms:
        return {"min_bpm": None, "max_bpm": None, "avg_bpm": None, "alert_count": len(alert_log), "readings": 0}
    return {
        "min_bpm": round(min(bpms), 1),
        "max_bpm": round(max(bpms), 1),
        "avg_bpm": round(sum(bpms) / len(bpms), 1),
        "alert_count": len(alert_log),
        "readings": len(bpms),
    }


@app.get("/api/alerts")
def get_alerts():
    return alert_log


@app.get("/api/settings")
def get_settings():
    return settings


@app.post("/api/settings")
def post_settings(new_settings: Settings):
    global settings
    settings = new_settings
    return settings


@app.post("/api/test-alert")
async def test_alert():
    """Manually trigger the local alert sound for demo purposes, independent of real readings."""
    alert_player.start(_pick_sound_key())
    state["sound_on"] = True
    state["alert_started_at"] = time.time()
    await manager.broadcast_dashboards(public_state())
    return {"ok": True}


@app.post("/api/test-alert-stop")
async def test_alert_stop():
    """Manually stop the local alert sound (in case a demo test-alert needs cutting short)."""
    alert_player.stop()
    state["sound_on"] = False
    state["alert_started_at"] = None
    await manager.broadcast_dashboards(public_state())
    return {"ok": True}


@app.get("/api/export")
def export_csv():
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["timestamp", "bpm"])
    for row in history:
        writer.writerow([row["ts"], row["bpm"]])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=autismbuds_session.csv"},
    )
