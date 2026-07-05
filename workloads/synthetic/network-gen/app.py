"""Network traffic generator with bandwidth and connection control."""

from __future__ import annotations

import json
import os
import signal
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Event

_executor = ThreadPoolExecutor(max_workers=int(os.environ.get("MAX_CONNECTIONS", "50")))
_stop = Event()
_active_connections = 0
_bytes_sent = 0


def generate_traffic(host: str, port: int, duration: float, payload_size: int) -> int:
    """Generate TCP traffic to target."""
    global _active_connections, _bytes_sent
    sent = 0
    _active_connections += 1
    try:
        end = time.time() + duration
        payload = b"X" * payload_size
        while time.time() < end and not _stop.is_set():
            try:
                sock = socket.create_connection((host, port), timeout=5)
                sock.sendall(payload)
                sent += len(payload)
                sock.close()
            except OSError:
                time.sleep(0.1)
    finally:
        _active_connections -= 1
        _bytes_sent += sent
    return sent


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass

    def do_GET(self) -> None:
        if self.path == "/health":
            self._json(200, {"status": "healthy", "active_connections": _active_connections, "bytes_sent": _bytes_sent})
        elif self.path == "/ready":
            self._json(200, {"status": "ready"})
        elif self.path.startswith("/generate"):
            params = dict(p.split("=") for p in self.path.split("?")[-1].split("&") if "=" in p) if "?" in self.path else {}
            host = params.get("host", os.environ.get("TARGET_HOST", "frontend"))
            port = int(params.get("port", os.environ.get("TARGET_PORT", "80")))
            duration = float(params.get("duration", "10"))
            conns = int(params.get("connections", os.environ.get("CONCURRENT_CONNECTIONS", "10")))
            for _ in range(conns):
                _executor.submit(generate_traffic, host, port, duration, 1024)
            self._json(200, {"action": "generating", "connections": conns, "target": f"{host}:{port}"})
        else:
            self._json(200, {"service": "network-gen", "bytes_sent": _bytes_sent})

    def _json(self, code: int, body: dict) -> None:
        payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)


def shutdown(signum, frame) -> None:
    _stop.set()
    _executor.shutdown(wait=False)
    sys.exit(0)


signal.signal(signal.SIGTERM, shutdown)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    server = HTTPServer(("0.0.0.0", port), Handler)
    print(f"Network generator on :{port}")
    server.serve_forever()
