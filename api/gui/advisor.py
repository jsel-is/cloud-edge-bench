"""LLM cluster advisor — context assembly and Ollama/SGLang clients."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from typing import Any, Literal

import httpx

from common.logging import get_logger
from storage.advisor_store import AdvisorStore
from storage.controller_io import ControllerStorage
from telemetry.schemas.config import get_settings

logger = get_logger(__name__)

LlmProvider = Literal["ollama", "sglang"]

_ollama_proc: subprocess.Popen[Any] | None = None

SYSTEM_PROMPT = """You are a cloud-edge Kubernetes operations advisor for the Cloud-Edge Bench testbed.

Given cluster telemetry, controller decisions, and optional user questions:
1. Diagnose issues (latency SLA target 200ms p95, success rate, node utilization, failed scaling).
2. Suggest concrete remediations ranked by priority.

Rules:
- Only reference services and nodes present in the context.
- Prefer scale_up when latency is high and utilization is high; scale_down when over-provisioned with low load.
- Mention operational checks (disk pressure, port-forward, experiment stop) when metrics are missing or zero.
- Output ONLY valid JSON (no markdown fences) with this schema:
{
  "summary": "one paragraph",
  "severity": "healthy" | "warning" | "critical",
  "remediations": [
    {
      "id": "short-id",
      "title": "short title",
      "reason": "why this helps",
      "action_type": "scale_up" | "scale_down" | "maintain" | "inspect" | "stop_experiment" | "operational",
      "target_service": "service name or empty",
      "confidence": 0.0 to 1.0,
      "manual_steps": ["step 1", "step 2"]
    }
  ]
}
"""


def llm_settings() -> dict[str, Any]:
    settings = get_settings()
    provider = str(getattr(settings, "llm_provider", "ollama")).lower()
    if provider not in {"ollama", "sglang"}:
        provider = "ollama"
    base_url = str(getattr(settings, "llm_base_url", "") or "").strip()
    if not base_url:
        base_url = "http://localhost:11434" if provider == "ollama" else "http://localhost:30000"
    model = str(getattr(settings, "llm_model", "") or "llama3.2")
    override = AdvisorStore().get_model_override()
    if override:
        model = override
    timeout = float(getattr(settings, "llm_timeout_seconds", 120))
    return {
        "provider": provider,
        "base_url": base_url.rstrip("/"),
        "model": model,
        "timeout_seconds": timeout,
    }


def _check_llm_health_sync() -> dict[str, Any]:
    cfg = llm_settings()
    provider = cfg["provider"]
    base = cfg["base_url"]
    try:
        with httpx.Client(timeout=5.0) as client:
            if provider == "ollama":
                resp = client.get(f"{base}/api/tags")
                resp.raise_for_status()
                models = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
                return {"reachable": True, "provider": provider, "base_url": base, "models": models}
            resp = client.get(f"{base}/v1/models")
            resp.raise_for_status()
            data = resp.json()
            models = [m.get("id", "") for m in data.get("data", []) if m.get("id")]
            return {"reachable": True, "provider": provider, "base_url": base, "models": models}
    except Exception as exc:  # noqa: BLE001
        return {
            "reachable": False,
            "provider": provider,
            "base_url": base,
            "error": str(exc),
            "models": [],
        }


def ollama_runtime_status() -> dict[str, Any]:
    global _ollama_proc
    health = _check_llm_health_sync()
    managed = _ollama_proc is not None and _ollama_proc.poll() is None
    return {
        "reachable": health["reachable"],
        "managed": managed,
        "pid": _ollama_proc.pid if managed and _ollama_proc else None,
        "binary": shutil.which("ollama"),
        "error": health.get("error"),
    }


def start_ollama_serve(*, wait_seconds: float = 3.0) -> dict[str, Any]:
    """Start `ollama serve` if not already reachable."""
    global _ollama_proc

    health = _check_llm_health_sync()
    if health["reachable"]:
        return {
            "started": False,
            "already_running": True,
            "reachable": True,
            **ollama_runtime_status(),
        }

    if _ollama_proc is not None and _ollama_proc.poll() is None:
        time.sleep(wait_seconds)
        health = _check_llm_health_sync()
        return {
            "started": False,
            "already_running": True,
            "reachable": health["reachable"],
            **ollama_runtime_status(),
        }

    ollama_bin = shutil.which("ollama")
    if not ollama_bin:
        return {
            "started": False,
            "reachable": False,
            "error": "ollama binary not found in PATH",
            **ollama_runtime_status(),
        }

    try:
        _ollama_proc = subprocess.Popen(
            [ollama_bin, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        logger.warning("advisor_ollama_start_failed", error=str(exc))
        return {
            "started": False,
            "reachable": False,
            "error": str(exc),
            **ollama_runtime_status(),
        }

    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        health = _check_llm_health_sync()
        if health["reachable"]:
            break
        time.sleep(0.25)

    health = _check_llm_health_sync()
    return {
        "started": True,
        "already_running": False,
        "reachable": health["reachable"],
        "error": None if health["reachable"] else health.get("error"),
        **ollama_runtime_status(),
    }


def stop_ollama_serve(*, wait_seconds: float = 5.0) -> dict[str, Any]:
    """Stop `ollama serve` only if it was started by this GUI process."""
    global _ollama_proc

    if _ollama_proc is None or _ollama_proc.poll() is not None:
        _ollama_proc = None
        return {
            "stopped": False,
            "was_managed": False,
            "error": "Ollama was not started by the GUI",
            **ollama_runtime_status(),
        }

    pid = _ollama_proc.pid
    try:
        _ollama_proc.terminate()
        try:
            _ollama_proc.wait(timeout=wait_seconds)
        except subprocess.TimeoutExpired:
            _ollama_proc.kill()
            _ollama_proc.wait(timeout=2)
    except OSError as exc:
        logger.warning("advisor_ollama_stop_failed", error=str(exc), pid=pid)
        return {
            "stopped": False,
            "was_managed": True,
            "error": str(exc),
            **ollama_runtime_status(),
        }
    finally:
        _ollama_proc = None

    health = _check_llm_health_sync()
    return {
        "stopped": not health["reachable"],
        "was_managed": True,
        "pid": pid,
        "reachable": health["reachable"],
        "error": None if not health["reachable"] else "Ollama is still reachable",
        **ollama_runtime_status(),
    }


def set_advisor_model(model: str) -> str:
    cleaned = AdvisorStore().set_model(model)
    return cleaned


def _kubectl_node_issues(namespace: str = "cloud-edge-bench") -> list[str]:
    """Best-effort node pressure / pod issue hints."""
    issues: list[str] = []
    try:
        result = subprocess.run(
            [
                "kubectl",
                "get",
                "nodes",
                "-o",
                "jsonpath={range .items[*]}{.metadata.name}{': '}{.status.conditions[?(@.status=='True')].type}{'\\n'}{end}",
            ],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            for line in result.stdout.strip().splitlines():
                if any(k in line for k in ("Pressure", "Unavailable", "NotReady")):
                    issues.append(line.strip())
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.debug("advisor_kubectl_nodes_skipped", error=str(exc))

    try:
        result = subprocess.run(
            [
                "kubectl",
                "get",
                "pods",
                "-n",
                namespace,
                "--field-selector=status.phase!=Running",
                "-o",
                "custom-columns=NAME:.metadata.name,STATUS:.status.phase,REASON:.status.reason",
                "--no-headers",
            ],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        if result.returncode == 0:
            for line in result.stdout.strip().splitlines()[:10]:
                if line.strip():
                    issues.append(f"pod: {line.strip()}")
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.debug("advisor_kubectl_pods_skipped", error=str(exc))

    return issues


def build_advisor_context(
    dashboard: dict[str, Any],
    controllers: dict[str, Any] | None = None,
    *,
    action_limit: int = 15,
) -> dict[str, Any]:
    """Compact cluster context for the LLM."""
    storage = ControllerStorage()
    recent_actions = storage.load_action_history(action_limit)

    hot_nodes = sorted(
        dashboard.get("node_load") or [],
        key=lambda n: float(n.get("utilization", 0)),
        reverse=True,
    )[:6]
    hot_services = sorted(
        dashboard.get("cluster_table") or [],
        key=lambda s: float(s.get("latency_ms", 0)),
        reverse=True,
    )[:10]

    monitor = (controllers or {}).get("monitor") or {}
    timeline = (controllers or {}).get("timeline") or []

    return {
        "experiment": dashboard.get("experiment"),
        "sla": {
            "latency_ms": dashboard.get("latency"),
            "success_rate": dashboard.get("success_rate"),
        },
        "nodes": hot_nodes,
        "services": hot_services,
        "controller": {
            "selected_id": (controllers or {}).get("selected_id"),
            "mode": (controllers or {}).get("mode"),
            "last_action": monitor.get("last_action"),
            "target_service": monitor.get("target_service"),
            "action_accepted": monitor.get("action_accepted"),
            "rejection_reason": monitor.get("rejection_reason"),
            "sla_status": monitor.get("sla_status"),
        },
        "recent_controller_actions": recent_actions[-action_limit:],
        "recent_timeline": timeline[:8],
        "kubernetes_issues": _kubectl_node_issues(),
    }


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            return json.loads(match.group(0))
        raise


async def check_llm_health() -> dict[str, Any]:
    return _check_llm_health_sync()


async def _chat_ollama(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: float,
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.2},
    }
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(f"{base_url}/api/chat", json=payload)
        resp.raise_for_status()
        return str(resp.json().get("message", {}).get("content", ""))


async def _chat_sglang(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: float,
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
    }
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(f"{base_url}/v1/chat/completions", json=payload)
        resp.raise_for_status()
        choices = resp.json().get("choices") or []
        if not choices:
            return "{}"
        return str(choices[0].get("message", {}).get("content", ""))


async def analyze_cluster(
    context: dict[str, Any],
    user_message: str | None = None,
) -> dict[str, Any]:
    """Call configured LLM and return structured advisor response."""
    cfg = llm_settings()
    provider: LlmProvider = cfg["provider"]
    base_url = cfg["base_url"]
    model = cfg["model"]
    timeout = cfg["timeout_seconds"]

    user_content = (
        f"Cluster context JSON:\n{json.dumps(context, indent=2)}\n\n"
        f"User question: {user_message or 'Analyze the cluster and suggest remediations.'}"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    try:
        if provider == "ollama":
            raw = await _chat_ollama(base_url, model, messages, timeout)
        else:
            raw = await _chat_sglang(base_url, model, messages, timeout)
        parsed = _extract_json(raw)
    except httpx.HTTPError as exc:
        logger.warning("advisor_llm_http_error", error=str(exc))
        return _fallback_response(context, f"LLM unreachable: {exc}")
    except (json.JSONDecodeError, KeyError, ValueError) as exc:
        logger.warning("advisor_llm_parse_error", error=str(exc))
        return _fallback_response(context, f"Could not parse LLM response: {exc}")
    except Exception as exc:  # noqa: BLE001
        logger.warning("advisor_llm_error", error=str(exc))
        return _fallback_response(context, str(exc))

    summary = str(parsed.get("summary", ""))
    severity = str(parsed.get("severity", "warning")).lower()
    if severity not in {"healthy", "warning", "critical"}:
        severity = "warning"
    remediations = parsed.get("remediations") or []
    if not isinstance(remediations, list):
        remediations = []

    normalized = []
    for idx, item in enumerate(remediations):
        if not isinstance(item, dict):
            continue
        normalized.append(
            {
                "id": str(item.get("id") or f"remediation-{idx}"),
                "title": str(item.get("title") or "Remediation"),
                "reason": str(item.get("reason") or ""),
                "action_type": str(item.get("action_type") or "operational"),
                "target_service": str(item.get("target_service") or ""),
                "confidence": float(item.get("confidence", 0.5)),
                "manual_steps": list(item.get("manual_steps") or []),
            }
        )

    return {
        "summary": summary,
        "severity": severity,
        "remediations": normalized,
        "provider": provider,
        "model": model,
        "fallback": False,
    }


def _fallback_response(context: dict[str, Any], error: str) -> dict[str, Any]:
    """Rule-based advisor when LLM is unavailable."""
    cfg = llm_settings()
    latency = (context.get("sla") or {}).get("latency_ms") or {}
    success = (context.get("sla") or {}).get("success_rate") or {}
    p95 = float(latency.get("p95_ms", 0) or 0)
    success_pct = float(success.get("pct", 100) or 100)
    sla_status = str(success.get("sla_status", "healthy"))

    remediations: list[dict[str, Any]] = []
    if p95 > 200:
        hot = (context.get("services") or [{}])[0]
        svc = hot.get("service", "frontend")
        remediations.append(
            {
                "id": "scale-hot-service",
                "title": f"Scale up {svc}",
                "reason": f"P95 latency {p95:.0f}ms exceeds 200ms SLA target",
                "action_type": "scale_up",
                "target_service": svc,
                "confidence": 0.75,
                "manual_steps": [
                    "Open Controllers tab → start Dueling DDQN or Threshold controller",
                    f"Or: kubectl scale deployment/{svc} -n cloud-edge-bench --replicas=+1",
                ],
            }
        )
    if success_pct < 95:
        remediations.append(
            {
                "id": "check-success-rate",
                "title": "Investigate elevated error rate",
                "reason": f"Success rate {success_pct:.1f}% (SLA: {sla_status})",
                "action_type": "inspect",
                "target_service": "",
                "confidence": 0.7,
                "manual_steps": [
                    "Check kubectl get pods -n cloud-edge-bench",
                    "Ensure make port-forward is running",
                ],
            }
        )
    for node in context.get("nodes") or []:
        util = float(node.get("utilization", 0) or 0)
        if util >= 85:
            remediations.append(
                {
                    "id": f"relieve-{node.get('name', 'node')}",
                    "title": f"Relieve pressure on {node.get('name')}",
                    "reason": f"Node utilization {util:.0f}%",
                    "action_type": "inspect",
                    "target_service": "",
                    "confidence": 0.65,
                    "manual_steps": [
                        "Consider scaling services away from this node",
                        "kubectl describe node " + str(node.get("name", "")),
                    ],
                }
            )
            break

    exp = context.get("experiment") or {}
    if exp.get("status") == "running" and p95 > 500:
        remediations.append(
            {
                "id": "stop-experiment",
                "title": "Stop active experiment",
                "reason": "Severe latency during experiment — validate if chaos is expected",
                "action_type": "stop_experiment",
                "target_service": "",
                "confidence": 0.6,
                "manual_steps": ["Experiments tab → Stop", "Or: POST /api/stop"],
            }
        )

    if not remediations:
        remediations.append(
            {
                "id": "no-action",
                "title": "No immediate action required",
                "reason": "Metrics within normal bounds",
                "action_type": "maintain",
                "target_service": "",
                "confidence": 0.9,
                "manual_steps": ["Continue monitoring via Overview tab"],
            }
        )

    return {
        "summary": f"Rule-based analysis (LLM unavailable: {error}).",
        "severity": "critical" if p95 > 300 or success_pct < 90 else "warning" if p95 > 200 else "healthy",
        "remediations": remediations,
        "provider": cfg["provider"],
        "model": cfg["model"],
        "fallback": True,
    }
