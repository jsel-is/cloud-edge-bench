"""LLM supervisory layer for long-horizon strategic guidance."""

from __future__ import annotations

import copy
import json
import re
import threading
import time
from typing import Any

import httpx

from papers.memoir.config import MemoirConfig
from papers.memoir.guidance import StrategicGuidance
from papers.memoir.memory import MemoryItem

SYSTEM_PROMPT = """You are the long-horizon orchestration supervisor for a cloud-edge Kubernetes testbed (MEMOIR).

Given cognitive infrastructure context and retrieved high-quality historical orchestration experiences,
produce strategic guidance for a short-horizon autoscaling controller.

Output ONLY valid JSON with this schema:
{
  "imin": <int >= 1>,
  "imax": <int >= imin>,
  "omega_lat": <float 0..1>,
  "omega_res": <float 0..1>,
  "omega_stab": <float 0..1>,
  "rationale": "<one short sentence>"
}

Rules:
- Prefer higher omega_lat when latency/pressure is high or SLA is at risk.
- Prefer higher omega_res when the service looks over-provisioned.
- Prefer higher omega_stab to reduce thrashing under noisy load.
- Keep imin/imax within [1, max_replicas] and avoid extreme swings unless pressure is critical.
- Condition on retrieved experiences when they are relevant.
"""


class LLMSupervisor:
    """Periodic LLM planner that emits StrategicGuidance g_t.

    LLM calls run in a background thread so the short-horizon /act loop
    never blocks on inference latency.
    """

    def __init__(self, config: MemoirConfig | None = None) -> None:
        self.config = config or MemoirConfig()
        self._last_guidance = StrategicGuidance(imax=self.config.default_imax, source="default")
        self._last_ts = 0.0
        self._lock = threading.Lock()
        self._refreshing = False
        self._bottleneck_hypotheses: list[dict[str, Any]] = []

    @property
    def bottleneck_hypotheses(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._bottleneck_hypotheses)

    @property
    def current(self) -> StrategicGuidance:
        with self._lock:
            return self._last_guidance

    def maybe_refresh(
        self,
        cognitive_context: dict[str, Any],
        *,
        max_replicas: int | None = None,
        force: bool = False,
    ) -> StrategicGuidance:
        now = time.time()
        max_r = int(max_replicas or self.config.default_imax)

        with self._lock:
            due = force or (now - self._last_ts) >= self.config.llm_interval_seconds
            if self._last_guidance.source == "default":
                self._last_guidance = self._fallback(cognitive_context, max_r)
            current = self._last_guidance
            start_refresh = due and not self._refreshing

        if start_refresh:
            self._spawn_refresh(dict(cognitive_context), max_r)
        return current

    def _spawn_refresh(self, cognitive_context: dict[str, Any], max_replicas: int) -> None:
        with self._lock:
            if self._refreshing:
                return
            self._refreshing = True

        def _worker() -> None:
            try:
                guidance = self.generate(cognitive_context, max_replicas=max_replicas)
                with self._lock:
                    self._last_guidance = guidance
                    self._last_ts = time.time()
            finally:
                with self._lock:
                    self._refreshing = False

        threading.Thread(target=_worker, name="memoir-llm-refresh", daemon=True).start()

    def generate(
        self,
        cognitive_context: dict[str, Any],
        *,
        max_replicas: int | None = None,
    ) -> StrategicGuidance:
        max_r = int(max_replicas or self.config.default_imax)
        try:
            raw = self._chat(cognitive_context, max_r)
            parsed = self._extract_json(raw)
            g = StrategicGuidance.from_dict(parsed, default_imax=max_r)
            g.imax = min(max(g.imax, g.imin), max_r)
            g.imin = max(1, min(g.imin, g.imax))
            g.source = "llm"
            if self.config.mop_enabled and self.config.mop_llm_hypotheses:
                # Optional extension failures cannot alter legacy guidance/fallback.
                hypotheses = []
                try:
                    from papers.memoir.intervention.telemetry import parse_services, validate_hypotheses

                    services = parse_services((cognitive_context.get("intervention_telemetry") or {}).get("services", []))
                    valid = validate_hypotheses(parsed.get("bottleneck_hypotheses", []), services)
                    hypotheses = [{
                        "suspected_bottleneck": h.suspected_bottleneck,
                        "affected_service": h.affected_service,
                        "supporting_telemetry_evidence": [{"service": e.service, "metric": e.metric, "value": e.value} for e in h.evidence],
                        "recommended_planners": list(h.recommended_planners), "explanation": h.explanation,
                    } for h in valid]
                except Exception:
                    pass
                with self._lock:
                    self._bottleneck_hypotheses = hypotheses
            return g
        except Exception:  # noqa: BLE001
            if self.config.mop_enabled and self.config.mop_llm_hypotheses:
                with self._lock:
                    self._bottleneck_hypotheses = []
            return self._fallback(cognitive_context, max_r)

    def _chat(self, context: dict[str, Any], max_replicas: int) -> str:
        user = (
            f"max_replicas={max_replicas}\n"
            f"Cognitive context JSON:\n{json.dumps(context, indent=2)}\n"
            "Return strategic guidance JSON only."
        )
        prompt = SYSTEM_PROMPT
        if self.config.mop_enabled and self.config.mop_llm_hypotheses:
            prompt += (
                '\nOptionally add "bottleneck_hypotheses": [{"suspected_bottleneck": "...", '
                '"affected_service": "...", "supporting_telemetry_evidence": '
                '[{"service": "...", "metric": "exact unit-bearing field from intervention_telemetry.services", "value": 0.0}], '
                '"recommended_planners": ["resource"], "explanation": "..."}]. '
                'Use only supplied measured telemetry. Planner names: dreamer, resource, graph, recovery. '
                'These are hypotheses, not causal evidence or execution instructions. Omit if evidence is unavailable.'
            )
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user},
        ]
        if self.config.llm_provider == "sglang":
            return self._chat_sglang(messages)
        return self._chat_ollama(messages)

    def _chat_ollama(self, messages: list[dict[str, str]]) -> str:
        payload = {
            "model": self.config.llm_model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2},
        }
        with httpx.Client(timeout=self.config.llm_timeout_seconds) as client:
            resp = client.post(f"{self.config.llm_base_url.rstrip('/')}/api/chat", json=payload)
            resp.raise_for_status()
            return str(resp.json().get("message", {}).get("content", ""))

    def _chat_sglang(self, messages: list[dict[str, str]]) -> str:
        payload = {
            "model": self.config.llm_model,
            "messages": messages,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }
        with httpx.Client(timeout=self.config.llm_timeout_seconds) as client:
            resp = client.post(f"{self.config.llm_base_url.rstrip('/')}/v1/chat/completions", json=payload)
            resp.raise_for_status()
            choices = resp.json().get("choices") or []
            if not choices:
                return "{}"
            return str(choices[0].get("message", {}).get("content", ""))

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        cleaned = text.strip()
        fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
        if fence:
            cleaned = fence.group(1).strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]*\}", cleaned)
            if not match:
                raise
            return json.loads(match.group(0))

    def _fallback(self, context: dict[str, Any], max_replicas: int) -> StrategicGuidance:
        svc = context.get("service") or {}
        pressure = float(svc.get("pressure", 0.0) or 0.0)
        replicas = int(float(svc.get("replicas", 1) or 1))
        cpu = float(svc.get("cpu", 0.0) or 0.0)
        if pressure > 0.65 or cpu > 0.8:
            return StrategicGuidance(
                imin=max(1, replicas),
                imax=max_replicas,
                omega_lat=0.65,
                omega_res=0.2,
                omega_stab=0.15,
                rationale="Fallback: prioritize latency under elevated pressure.",
                source="fallback",
            )
        if pressure < 0.25 and cpu < 0.3 and replicas > 1:
            return StrategicGuidance(
                imin=1,
                imax=max(2, replicas),
                omega_lat=0.25,
                omega_res=0.55,
                omega_stab=0.2,
                rationale="Fallback: prioritize efficiency under low load.",
                source="fallback",
            )
        return StrategicGuidance(
            imin=1,
            imax=max_replicas,
            omega_lat=0.4,
            omega_res=0.35,
            omega_stab=0.25,
            rationale="Fallback: balanced priorities.",
            source="fallback",
        )


def format_retrieved_for_prompt(items: list[MemoryItem]) -> list[dict[str, Any]]:
    return [
        {
            "action_delta": int(it.action) - 1 if it.action in (0, 1, 2) else it.action,
            "quality": round(it.quality, 3),
            "service": (it.metadata or {}).get("service"),
        }
        for it in items
    ]
