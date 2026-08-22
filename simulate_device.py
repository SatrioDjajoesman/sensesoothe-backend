"""
Fake ESP32 for testing the backend + dashboard without the physical hardware built yet.

Streams a plausible BPM around 75, then injects a forced irregular burst (fast then slow)
so you can see the whole alert pipeline (status flip, sound_on flip, alert log entry) work
end to end. Run this alongside `uvicorn main:app --reload`.

Usage:
    python simulate_device.py
"""

import asyncio
import json
import math
import random
import time

import websockets

WS_URL = "ws://localhost:8000/ws/device"


async def run():
    async with websockets.connect(WS_URL) as ws:
        print(f"connected to {WS_URL}")
        t0 = time.time()

        async def receiver():
            async for msg in ws:
                print("<- backend:", msg)

        asyncio.create_task(receiver())

        tick = 0
        while True:
            elapsed = time.time() - t0
            # normal resting heart rate with a little natural wobble
            bpm = 75 + 4 * math.sin(elapsed / 5) + random.uniform(-2, 2)

            # force an irregular burst every ~30s for ~6s so you can watch the alert fire
            if 30 < (elapsed % 45) < 36:
                bpm = 145 + random.uniform(-3, 3)  # tachycardia-range burst

            reading = {
                "bpm": round(bpm, 1),
                "ir": 85000 + random.randint(-500, 500),
                "finger_detected": True,
                "ts": time.time(),
            }
            await ws.send(json.dumps(reading))
            tick += 1
            await asyncio.sleep(1)


if __name__ == "__main__":
    asyncio.run(run())
