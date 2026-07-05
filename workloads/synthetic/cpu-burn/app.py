"""CPU burn service with configurable intensity modes."""

from __future__ import annotations

import hashlib
import math
import os
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Event, Thread

MODE_INTENSITY = {
    "idle": 0.05,
    "medium": 0.40,
    "high": 0.75,
    "burst": 0.95,
}


class CPUBurnWorker:
    """Background CPU burn worker."""

    def __init__(self, intensity: float = 0.5) -> None:
        self.intensity = max(0.0, min(1.0, intensity))
        self._stop = Event()
        self._thread: Thread | None = None

    def start(self) -> None:
        self._thread = Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def set_intensity(self, intensity: float) -> None:
        self.intensity = max(0.0, min(1.0, intensity))

    def _run(self) -> None:
        while not self._stop.is_set():
            work_duration = self.intensity * 0.1
            idle_duration = (1.0 - self.intensity) * 0.1
            end = time.time() + work_duration
            while time.time() < end and not self._stop.is_set():
                _ = math.sqrt(hashlib.sha256(str(time.time()).encode()).hexdigest())
            if idle_duration > 0:
                self._stop.wait(idle_duration)


worker = CPUBurnWorker(float(os.environ.get("CPU_INTENSITY", "0.5")))
mode = os.environ.get("CPU_MODE", "medium")
if mode in MODE_INTENSITY:
    worker.set_intensity(MODE_INTENSITY[mode])
worker.start()


class Handler(BaseHTTPRequestHandler):
    """HTTP handler for health checks and mode control."""

    def log_message(self, format: str, *args) -> None:
        pass

    def do_GET(self) -> None:
        global mode
        if self.path == "/health":
            self._respond(200, {"status": "healthy", "mode": mode, "intensity": worker.intensity})
        elif self.path == "/ready":
            self._respond(200, {"status": "ready"})
        elif self.path.startswith("/mode/"):
            new_mode = self.path.split("/")[-1]
            if new_mode in MODE_INTENSITY:
                mode = new_mode
                worker.set_intensity(MODE_INTENSITY[new_mode])
                self._respond(200, {"mode": mode, "intensity": worker.intensity})
            else:
                self._respond(400, {"error": f"Unknown mode: {new_mode}"})
        else:
            self._respond(200, {"service": "cpu-burn", "mode": mode})

    def _respond(self, code: int, body: dict) -> None:
        import json

        payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def shutdown(signum, frame) -> None:
    worker.stop()
    sys.exit(0)


signal.signal(signal.SIGTERM, shutdown)
signal.signal(signal.SIGINT, shutdown)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    server = HTTPServer(("0.0.0.0", port), Handler)
    print(f"CPU burn service listening on :{port}, mode={mode}")
    server.serve_forever()
