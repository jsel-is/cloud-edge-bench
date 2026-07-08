"""Dataset catalog and CSV loading for the research UI."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from telemetry.schemas.config import get_settings


class DatasetService:
    """List and load CSV datasets from the storage layer."""

    def __init__(self, base_dir: Path | None = None) -> None:
        settings = get_settings()
        self.base_dir = base_dir or settings.data_dir
        self.experiments_dir = self.base_dir / "logs" / "experiments"
        self.controllers_dir = self.base_dir / "logs" / "controllers"
        self.telemetry_dir = self.base_dir / "logs" / "telemetry"
        self.offline_dir = self.base_dir / "logs" / "offline_training"

    def _allowed_roots(self) -> list[Path]:
        return [
            self.experiments_dir.resolve(),
            self.controllers_dir.resolve(),
            self.telemetry_dir.resolve(),
            self.offline_dir.resolve(),
        ]

    def _safe_name(self, value: str) -> str:
        cleaned = Path(value).name.strip()
        if not cleaned or cleaned in {".", ".."}:
            raise ValueError("invalid name")
        return cleaned

    def resolve_path(self, group: str, file: str, item: str | None = None) -> Path:
        file_name = self._safe_name(file)
        if group == "experiments":
            if not item:
                raise ValueError("item is required for experiments")
            path = self.experiments_dir / self._safe_name(item) / file_name
        elif group == "controllers":
            path = self.controllers_dir / file_name
        elif group == "telemetry":
            if not item:
                raise ValueError("item is required for telemetry")
            path = self.telemetry_dir / self._safe_name(item) / file_name
        elif group == "offline_training":
            path = self.offline_dir / file_name
        else:
            raise ValueError(f"unknown group: {group}")

        resolved = path.resolve()
        if not any(str(resolved).startswith(str(root)) for root in self._allowed_roots()):
            raise ValueError("path outside dataset roots")
        return path

    def catalog(self) -> dict[str, Any]:
        experiments: list[dict[str, Any]] = []
        if self.experiments_dir.exists():
            for directory in sorted(self.experiments_dir.iterdir()):
                if not directory.is_dir():
                    continue
                files = sorted(path.name for path in directory.glob("*.csv"))
                if files:
                    experiments.append({"id": directory.name, "label": directory.name, "files": files})

        controller_files = sorted(path.name for path in self.controllers_dir.glob("*.csv"))

        offline_files = sorted(path.name for path in self.offline_dir.glob("*.csv")) if self.offline_dir.exists() else []

        telemetry_items: list[dict[str, Any]] = []
        if self.telemetry_dir.exists():
            for directory in sorted(self.telemetry_dir.iterdir()):
                if not directory.is_dir():
                    continue
                files = sorted(path.name for path in directory.glob("telemetry_*.csv"))
                if files:
                    telemetry_items.append(
                        {"id": directory.name, "label": directory.name, "files": files}
                    )

        return {
            "groups": [
                {
                    "id": "experiments",
                    "name": "Experiment Metrics",
                    "items": experiments,
                },
                {
                    "id": "controllers",
                    "name": "Controller Actions",
                    "files": controller_files,
                },
                {
                    "id": "offline_training",
                    "name": "Offline RL Training",
                    "files": offline_files,
                },
                {
                    "id": "telemetry",
                    "name": "Telemetry Archives",
                    "items": telemetry_items,
                },
            ]
        }

    def load(
        self,
        group: str,
        file: str,
        *,
        item: str | None = None,
        limit: int = 2000,
    ) -> dict[str, Any]:
        path = self.resolve_path(group, file, item)
        if not path.exists():
            raise FileNotFoundError(file)

        limit = max(1, min(limit, 5000))
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = list(reader.fieldnames or [])
            rows: list[dict[str, str]] = []
            total = 0
            for row in reader:
                total += 1
                if len(rows) < limit:
                    rows.append(dict(row))

        return {
            "group": group,
            "item": item,
            "file": path.name,
            "path": str(path.relative_to(self.base_dir)),
            "columns": columns,
            "rows": rows,
            "row_count": total,
            "truncated": total > len(rows),
        }
