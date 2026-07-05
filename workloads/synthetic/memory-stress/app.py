"""Memory stress service with gradual and sudden pressure modes."""

from __future__ import annotations

import gc
import json
import os
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Event, Lock, Thread


class MemoryAllocator:
    """Controlled memory allocation engine."""

    def __init__(self, target_mb: int = 256, mode: str = "gradual") -> None:
        self.target_bytes = target_mb * 1024 * 1024
        self.mode = mode
        self._blocks: list[bytearray] = []
        self._lock = Lock()
        self._stop = Event()

    @property
    def allocated_mb(self) -> float:
        return sum(len(b) for b in self._blocks) / (1024 * 1024)

    def allocate(self, mb: int | None = None) -> None:
        target = (mb * 1024 * 1024) if mb else self.target_bytes
        if self.mode == "sudden":
            with self._lock:
                self._blocks.append(bytearray(target))
        else:
            chunk_size = 1024 * 1024
            allocated = 0
            while allocated < target and not self._stop.is_set():
                with self._lock:
                    self._blocks.append(bytearray(min(chunk_size, target - allocated)))
                allocated += chunk_size
                time.sleep(0.05)

    def release(self) -> None:
        with self._lock:
            self._blocks.clear()
        gc.collect()

    def stop(self) -> None:
        self._stop.set()
        self.release()


allocator = MemoryAllocator(
    target_mb=int(os.environ.get("MEMORY_TARGET_MB", "256")),
    mode=os.environ.get("MEMORY_MODE", "gradual"),
)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass

    def do_GET(self) -> None:
        if self.path == "/health":
            self._json(200, {"status": "healthy", "allocated_mb": round(allocator.allocated_mb, 2)})
        elif self.path == "/ready":
            self._json(200, {"status": "ready"})
        elif self.path.startswith("/allocate/"):
            mb = int(self.path.split("/")[-1])
            Thread(target=allocator.allocate, args=(mb,), daemon=True).start()
            self._json(200, {"action": "allocating", "target_mb": mb})
        elif self.path == "/release":
            allocator.release()
            self._json(200, {"action": "released"})
        else:
            self._json(200, {"service": "memory-stress", "allocated_mb": round(allocator.allocated_mb, 2)})

    def _json(self, code: int, body: dict) -> None:
        payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)


def shutdown(signum, frame) -> None:
    allocator.stop()
    sys.exit(0)


signal.signal(signal.SIGTERM, shutdown)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    if os.environ.get("AUTO_ALLOCATE", "true").lower() == "true":
        Thread(target=allocator.allocate, daemon=True).start()
    server = HTTPServer(("0.0.0.0", port), Handler)
    print(f"Memory stress service on :{port}")
    server.serve_forever()
