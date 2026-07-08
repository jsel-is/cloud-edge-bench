"""Persist advisor chat history and runtime LLM preferences."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from telemetry.schemas.config import get_settings


class AdvisorStore:
    def __init__(self, base_dir: Path | None = None) -> None:
        settings = get_settings()
        self.base_dir = base_dir or (settings.data_dir / "logs" / "advisor")
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.chat_path = self.base_dir / "chat_history.json"
        self.settings_path = self.base_dir / "settings.json"

    def load_chat(self) -> list[dict[str, Any]]:
        if not self.chat_path.exists():
            return []
        try:
            payload = json.loads(self.chat_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        messages = payload.get("messages") if isinstance(payload, dict) else payload
        if not isinstance(messages, list):
            return []
        return [msg for msg in messages if isinstance(msg, dict) and msg.get("role") in {"user", "assistant"}]

    def save_chat(self, messages: list[dict[str, Any]]) -> None:
        self.chat_path.write_text(
            json.dumps({"messages": messages}, indent=2),
            encoding="utf-8",
        )

    def append_messages(self, new_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        messages = self.load_chat()
        messages.extend(new_messages)
        self.save_chat(messages)
        return messages

    def clear_chat(self) -> None:
        self.save_chat([])

    def load_settings(self) -> dict[str, Any]:
        if not self.settings_path.exists():
            return {}
        try:
            payload = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return payload if isinstance(payload, dict) else {}

    def save_settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        merged = {**self.load_settings(), **settings}
        self.settings_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        return merged

    def get_model_override(self) -> str | None:
        model = self.load_settings().get("model")
        if model is None:
            return None
        text = str(model).strip()
        return text or None

    def set_model(self, model: str) -> str:
        cleaned = model.strip()
        self.save_settings({"model": cleaned, "updated_at": time.time()})
        return cleaned
