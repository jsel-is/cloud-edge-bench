"""Disk I/O generator with sequential and random patterns."""

from __future__ import annotations

import json
import os
import random
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Event, Thread

DATA_DIR = Path(os.environ.get("DATA_DIR", "/tmp/iobench"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

_stop = Event()
_io_stats = {"bytes_written": 0, "bytes_read": 0, "operations": 0}


def sequential_write(file_size_mb: int = 100) -> None:
    """Sequential write pattern."""
    filepath = DATA_DIR / f"seq_{int(time.time())}.dat"
    chunk = os.urandom(1024 * 1024)
    with filepath.open("wb") as handle:
        for _ in range(file_size_mb):
            if _stop.is_set():
                break
            handle.write(chunk)
            _io_stats["bytes_written"] += len(chunk)
            _io_stats["operations"] += 1


def random_io(file_size_mb: int = 50, block_size: int = 4096) -> None:
    """Random read/write pattern."""
    filepath = DATA_DIR / "random_io.dat"
    total_size = file_size_mb * 1024 * 1024
    with filepath.open("r+b") as handle:
        handle.seek(0)
        handle.write(os.urandom(min(total_size, 10 * 1024 * 1024)))
        while not _stop.is_set():
            offset = random.randint(0, max(0, total_size - block_size))
            handle.seek(offset)
            if random.random() > 0.5:
                handle.write(os.urandom(block_size))
                _io_stats["bytes_written"] += block_size
            else:
                handle.read(block_size)
                _io_stats["bytes_read"] += block_size
            _io_stats["operations"] += 1
            time.sleep(0.01)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass

    def do_GET(self) -> None:
        if self.path == "/health":
            self._json(200, {"status": "healthy", **_io_stats})
        elif self.path == "/ready":
            self._json(200, {"status": "ready"})
        elif self.path.startswith("/io/"):
            pattern = self.path.split("/")[-1]
            if pattern == "sequential":
                Thread(target=sequential_write, daemon=True).start()
            elif pattern == "random":
                Thread(target=random_io, daemon=True).start()
            self._json(200, {"action": pattern, "stats": _io_stats})
        else:
            self._json(200, {"service": "storage-io", **_io_stats})

    def _json(self, code: int, body: dict) -> None:
        payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)


def shutdown(signum, frame) -> None:
    _stop.set()
    sys.exit(0)


signal.signal(signal.SIGTERM, shutdown)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    if os.environ.get("AUTO_IO", "false").lower() == "true":
        pattern = os.environ.get("IO_PATTERN", "sequential")
        fn = sequential_write if pattern == "sequential" else random_io
        Thread(target=fn, daemon=True).start()
    server = HTTPServer(("0.0.0.0", port), Handler)
    print(f"Storage I/O service on :{port}")
    server.serve_forever()
