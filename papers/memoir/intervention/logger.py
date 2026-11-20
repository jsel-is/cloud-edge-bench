"""Append-only JSONL; only the background worker writes decision logs."""

import json
import math
import threading
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


def serializable(value: Any) -> Any:
    if is_dataclass(value):
        return serializable(asdict(value))
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class InterventionLogger:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, record: dict) -> None:
        line = json.dumps(serializable(record), allow_nan=False, sort_keys=True)
        with self._lock, self.path.open("a") as stream:
            stream.write(line + "\n")
