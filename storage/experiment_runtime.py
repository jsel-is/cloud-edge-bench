"""Shared experiment runtime state for cross-process visibility."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

from telemetry.schemas.config import get_settings

ExperimentRuntimeStatus = Literal[
    "idle", "running", "stopping", "stopped", "completed", "failed"
]

_DEFAULT: dict[str, Any] = {
    "experiment_id": "",
    "status": "idle",
    "updated_at": 0.0,
}


def _runtime_path(base_dir: Path | None = None) -> Path:
    settings = get_settings()
    root = base_dir or settings.data_dir
    path = root / "logs" / "experiments" / "runtime.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def read_experiment_runtime(base_dir: Path | None = None) -> dict[str, Any]:
    """Return current experiment runtime state."""
    path = _runtime_path(base_dir)
    if not path.exists():
        return dict(_DEFAULT)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return dict(_DEFAULT)
    return {
        "experiment_id": str(data.get("experiment_id", "")),
        "status": str(data.get("status", "idle")),
        "updated_at": float(data.get("updated_at", 0.0)),
    }


def set_experiment_runtime(
    experiment_id: str,
    status: ExperimentRuntimeStatus,
    *,
    base_dir: Path | None = None,
) -> None:
    """Persist experiment runtime state."""
    payload = {
        "experiment_id": experiment_id,
        "status": status,
        "updated_at": time.time(),
    }
    path = _runtime_path(base_dir)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def experiment_is_running(base_dir: Path | None = None) -> bool:
    runtime = read_experiment_runtime(base_dir)
    return runtime.get("status") in {"running", "stopping"}
