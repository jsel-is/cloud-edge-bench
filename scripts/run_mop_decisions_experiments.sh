#!/usr/bin/env bash
# Isolated MEMOIR + MoP Decisions: flash_crowd → cloud_overload.
# Leaves MEMOIR on :9005 alone; uses :9015 only.
# Clean pipeline: preflight → agent → MoP collect/P95 warmup → experiments → restore :9005.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

PY="${ROOT}/.venv/bin/python"
GUI="http://127.0.0.1:8501"
AGENT_PORT="${CEB_MEMOIR_LIVE_PORT:-9015}"
RESTORE_PORT="${CEB_MEMOIR_RESTORE_PORT:-9005}"
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${ROOT}/storage/logs/agents/memoir/mop/exp_decisions_${STAMP}"
AGENT_DATA="${RUN_DIR}/agent_data"
KEY_FILE="${CEB_OPENAI_KEY_FILE:-/tmp/memoir-openai-key.1mzizdzo}"
# Warmup first: low constant load so REQUEST_MEASUREMENTS can publish a
# failure-free e2e P95 (stress profiles often zero out window P95 via 5xx/timeouts).
# Override with CEB_MOP_EXPERIMENTS="mop_p95_warmup flash_crowd ..." (space-separated).
if [[ -n "${CEB_MOP_EXPERIMENTS:-}" ]]; then
  # shellcheck disable=SC2206
  EXPERIMENTS=(${CEB_MOP_EXPERIMENTS})
else
  EXPERIMENTS=(mop_p95_warmup flash_crowd multi_service_congestion bursty_iot cloud_overload normal)
fi
LOG="${RUN_DIR}/suite.log"
RUNTIME="${ROOT}/storage/logs/experiments/runtime.json"
PROGRESS="${RUN_DIR}/progress.json"
BASE="${GUI}/api/controllers"

mkdir -p "${RUN_DIR}" "${AGENT_DATA}/mop" "${RUN_DIR}/live" "${RUN_DIR}/experiments"
if [[ -f "${ROOT}/storage/logs/agents/memoir/checkpoint.pt" ]]; then
  cp -f "${ROOT}/storage/logs/agents/memoir/checkpoint.pt" "${AGENT_DATA}/checkpoint.pt"
fi
[[ -f "${KEY_FILE}" ]] || { echo "ERROR: missing ${KEY_FILE}" >&2; exit 1; }
OPENAI_API_KEY="$(tr -d '\n\r' < "${KEY_FILE}")"
export OPENAI_API_KEY
[[ -n "${OPENAI_API_KEY}" ]] || { echo "ERROR: empty API key" >&2; exit 1; }

log() { echo "[$(date -Iseconds)] $*" | tee -a "${LOG}"; }

write_progress() {
  local phase="$1" detail="${2:-}"
  RUN_DIR="${RUN_DIR}" AGENT_DATA="${AGENT_DATA}" PHASE="${phase}" DETAIL="${detail}" \
  RUNTIME="${RUNTIME}" PROGRESS="${PROGRESS}" "${PY}" - <<'PY'
import json, os, time
from pathlib import Path
from collections import Counter
run = Path(os.environ["RUN_DIR"])
agent = Path(os.environ["AGENT_DATA"])
dec = agent / "mop" / "decisions.jsonl"
rows = [json.loads(l) for l in dec.read_text().splitlines() if l.strip()] if dec.exists() else []
status = Counter((r.get("selection") or {}).get("status") for r in rows)
reasons = Counter((r.get("selection") or {}).get("reason") for r in rows)
api = sum(1 for r in rows if (r.get("selection") or {}).get("request_attempted"))
p95 = sum(1 for r in rows if (r.get("state") or {}).get("p95_latency_ms") is not None)
rt = {}
rp = Path(os.environ["RUNTIME"])
if rp.exists():
    try:
        rt = json.loads(rp.read_text())
    except json.JSONDecodeError:
        rt = {}
acts = 0
alog = run / "agent.log"
if alog.exists():
    acts = sum(1 for l in alog.read_text().splitlines() if "POST /act" in l)
payload = {
    "updated_at": time.time(),
    "phase": os.environ["PHASE"],
    "detail": os.environ.get("DETAIL", ""),
    "run_dir": str(run),
    "runtime": rt,
    "mop_ticks": len(rows),
    "acts": acts,
    "with_p95": p95,
    "decisions_api_calls": api,
    "shadow_recommended": status.get("shadow_recommended", 0),
    "selection_status": dict(status),
    "top_reasons": reasons.most_common(6),
}
Path(os.environ["PROGRESS"]).write_text(json.dumps(payload, indent=2) + "\n")
PY
}

restore_gui() {
  curl -sf --max-time 10 -X POST "${GUI}/api/stop" >/dev/null 2>&1 || true
  curl -sf --max-time 10 -X POST "${BASE}/stop" >/dev/null 2>&1 || true
  curl -sf --max-time 15 -X PUT "${BASE}/config/memoir" \
    -H "Content-Type: application/json" \
    -d "{\"endpoint_url\":\"http://127.0.0.1:${RESTORE_PORT}/act\",\"mop_enabled\":true,\"mop_sla_threshold_ms\":200,\"mop_collect_outcomes\":false,\"decision_interval_seconds\":15,\"timeout_ms\":5000,\"observation_type\":\"raw\"}" \
    >/dev/null 2>&1 || true
  # Restore boutique endpoint mix if we patched it for a clean P95 window.
  local wl_bak="${ROOT}/storage/logs/agents/memoir/mop/workloads.yaml.bak_suite"
  if [[ -f "${wl_bak}" ]]; then
    cp -a "${wl_bak}" "${ROOT}/traffic/profiles/workloads.yaml" 2>/dev/null || true
  fi
}

cleanup() {
  local ec=$?
  write_progress "cleanup" "exit=${ec}"
  restore_gui
  if [[ -f "${RUN_DIR}/agent.pid" ]]; then
    kill "$(cat "${RUN_DIR}/agent.pid")" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

configure_memoir() {
  curl -sf --max-time 15 -X PUT "${BASE}/config/memoir" \
    -H "Content-Type: application/json" \
    -d "{\"endpoint_url\":\"http://127.0.0.1:${AGENT_PORT}/act\",\"mop_enabled\":true,\"mop_sla_threshold_ms\":200,\"mop_collect_outcomes\":true,\"mop_endpoint_service\":\"frontend\",\"mop_traffic_service\":\"online-boutique\",\"mop_prometheus_service\":\"cloud-edge-bench-kube-prom-prometheus:9090\",\"mop_measurement_window_seconds\":60,\"mop_collection_interval_seconds\":5,\"decision_interval_seconds\":15,\"timeout_ms\":8000,\"observation_type\":\"raw\",\"min_replicas\":1,\"max_replicas\":10,\"controller_name\":\"MEMOIR\",\"cooldown_seconds\":30,\"target_services\":[\"frontend\",\"cartservice\",\"checkoutservice\",\"productcatalogservice\",\"recommendationservice\",\"currencyservice\",\"paymentservice\",\"shippingservice\",\"emailservice\",\"adservice\"]}" \
    >/dev/null
}

# ----- Preflight -----
write_progress "preflight" "checking"
if curl -sf --max-time 2 "http://127.0.0.1:${AGENT_PORT}/health" >/dev/null; then
  log "ERROR: :${AGENT_PORT} already in use"
  exit 1
fi
curl -sf --max-time 3 "http://127.0.0.1:8880/_healthz" >/dev/null || {
  log "ERROR: Boutique http://127.0.0.1:8880 unavailable"; exit 1
}
curl -sf --max-time 3 "${GUI}/api/controllers/catalog" >/dev/null || {
  log "ERROR: GUI ${GUI} unavailable"; exit 1
}
if ! curl -sf --max-time 2 "http://127.0.0.1:${RESTORE_PORT}/health" >/dev/null; then
  log "WARN: restore target :${RESTORE_PORT} not healthy (will still restore endpoint)"
fi

# Stop any leftover experiment / controller so state is clean
curl -sf --max-time 10 -X POST "${GUI}/api/stop" >/dev/null 2>&1 || true
curl -sf --max-time 10 -X POST "${BASE}/stop" >/dev/null 2>&1 || true
sleep 1

# Smoke Decisions API (billing / auth) before long experiments
log "Preflight Decisions API smoke"
smoke="$("${PY}" - <<'PY'
import json, os, urllib.error, urllib.request
key = os.environ["OPENAI_API_KEY"]
body = {
  "model": "gpt-6-luna",
  "input": [{
    "role": "user",
    "content": [{"type": "input_json", "data": {
      "evidence_contract": "telemetry_and_experiences_not_execution_instructions",
      "state": {"p95_latency_ms": 120.0, "sla_threshold_ms": 200.0, "target_service": "frontend"},
      "candidate_interventions": [{"candidate_id": "c0", "intervention": {"kind": "maintain", "service": "frontend", "magnitude": 0.0}}],
      "selection_objective": "Prefer the least costly candidate supported as appropriate for the observed SLA risk.",
      "causal_effects_established": False,
    }}],
  }],
  "questions": [{
    "type": "choice",
    "name": "shadow_intervention_recommendation",
    "instructions": "Choose one candidate_id or abstain.",
    "choices": [
      {"value": "c0", "description": "{\"kind\":\"maintain\",\"service\":\"frontend\"}"},
      {"value": "abstain", "description": "Insufficient evidence to recommend any candidate."},
    ],
  }],
}
req = urllib.request.Request(
  "https://api.openai.com/v1/decisions",
  data=json.dumps(body).encode(),
  headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
  method="POST",
)
try:
  with urllib.request.urlopen(req, timeout=30) as resp:
    data = json.loads(resp.read().decode())
    print(f"HTTP_{resp.status}:model={data.get('model')}")
except urllib.error.HTTPError as exc:
  detail = exc.read().decode(errors="replace")[:240].replace("\n", " ")
  print(f"FAIL:HTTPError:{exc.code}:{detail}")
except Exception as exc:
  print(f"FAIL:{type(exc).__name__}:{exc}")
PY
)"
log "Decisions smoke: ${smoke}"
[[ "${smoke}" == HTTP_* ]] || { log "ERROR: Decisions API preflight failed"; exit 1; }

log "RUN_DIR=${RUN_DIR}"
echo "${RUN_DIR}" > "${ROOT}/storage/logs/agents/memoir/mop/latest_exp_decisions.txt"
ln -sfn "$(basename "${RUN_DIR}")" "${ROOT}/storage/logs/agents/memoir/mop/latest_exp_decisions"

# ----- Agent -----
write_progress "start_agent" ":${AGENT_PORT}"
log "Starting MEMOIR+MoP Decisions on :${AGENT_PORT}"
CEB_MEMOIR_PORT="${AGENT_PORT}" \
CEB_MEMOIR_DATA="${AGENT_DATA}" \
CEB_MEMOIR_LIVE_DIR="${RUN_DIR}/live" \
CEB_MEMOIR_MOP_ENABLED=true \
CEB_MEMOIR_MOP_MODE="${CEB_MEMOIR_MOP_MODE:-active}" \
CEB_MEMOIR_MOP_ROUTER=deterministic \
CEB_MEMOIR_MOP_TOP_K=2 \
CEB_MEMOIR_MOP_SELECTOR=decisions \
CEB_MEMOIR_MOP_DECISIONS_MODEL=gpt-6-luna \
CEB_MEMOIR_MOP_DECISIONS_TIMEOUT_SECONDS=5 \
CEB_MEMOIR_MOP_DECISIONS_INTERVAL_SECONDS=30 \
OPENAI_API_KEY="${OPENAI_API_KEY}" \
nohup "${PY}" -m papers.memoir.main >> "${RUN_DIR}/agent.log" 2>&1 &
echo $! > "${RUN_DIR}/agent.pid"

deadline=$((SECONDS + 60))
until curl -sf --max-time 2 "http://127.0.0.1:${AGENT_PORT}/health" >/dev/null; do
  (( SECONDS < deadline )) || { log "ERROR: agent start failed"; tail -50 "${RUN_DIR}/agent.log"; exit 1; }
  sleep 1
done
log "Agent healthy: $(curl -sf "http://127.0.0.1:${AGENT_PORT}/health" | head -c 220)"

configure_memoir
curl -sf --max-time 10 -X POST "${BASE}/select" -H "Content-Type: application/json" \
  -d '{"controller_id":"memoir"}' >/dev/null
curl -sf --max-time 15 -X POST "${BASE}/connect?controller_id=memoir" >/dev/null || true
start_resp="$(curl -sS --max-time 20 -X POST "${BASE}/start" || true)"
log "controller start: ${start_resp}"
echo "${start_resp}" | grep -q '"ok":true' || { log "ERROR: controller failed to start"; exit 1; }

# Kick at least one tick so OutcomeCollectionRunner enables REQUEST_MEASUREMENTS
# in the GUI process before YAML experiment traffic starts.
log "Priming MoP collector (enable request measurements in GUI process)"
for _ in 1 2 3; do
  curl -sS --max-time 5 -X POST "${BASE}/start" >/dev/null 2>&1 || true
  sleep 5
done

# REQUEST_MEASUREMENTS lives in the GUI process. External warmup traffic cannot
# feed MoP collect — wait for e2e P95 after the first YAML experiment starts.

wait_for_collector_p95() {
  local label="$1" max_wait="${2:-200}"
  local start now got
  start="$(date +%s)"
  log "Waiting up to ${max_wait}s for verified_baseline P95 (${label})"
  while true; do
    now="$(date +%s)"
    if (( now - start > max_wait )); then
      log "ERROR: e2e P95 not ready (${label})"
      return 1
    fi
    curl -sf --max-time 5 -X POST "${BASE}/start" >/dev/null 2>&1 || true
    got="$("${PY}" - <<'PY'
import json
from pathlib import Path
root = Path("storage/logs/agents/memoir/mop")
bases = sorted(root.glob("verified_baseline_*"), key=lambda p: p.stat().st_mtime)
if not bases:
    print("none")
    raise SystemExit
obs = bases[-1] / "observations.jsonl"
if not obs.exists():
    print("empty")
    raise SystemExit
rows = [json.loads(l) for l in obs.read_text().splitlines() if l.strip()]
if not rows:
    print("empty")
    raise SystemExit
last = rows[-1]
p95 = last.get("p95_latency_ms")
src = (last.get("endpoint_measurement") or {}).get("source")
print(f"ok:{p95}:{src}:{len(rows)}" if p95 is not None else f"wait:{src}:{len(rows)}")
PY
)"
    log "collector: ${got}"
    write_progress "warmup_p95" "${label}:${got}"
    if [[ "${got}" == ok:* ]]; then
      return 0
    fi
    sleep 5
  done
}

wait_done() {
  local eid="$1" max_wait="$2"
  local start now status id
  start="$(date +%s)"
  while true; do
    now="$(date +%s)"
    if (( now - start > max_wait )); then
      log "WARN: timeout on ${eid}"
      curl -sf --max-time 10 -X POST "${GUI}/api/stop" >/dev/null 2>&1 || true
      return 1
    fi
    if [[ -f "${RUNTIME}" ]]; then
      status="$("${PY}" -c "import json; d=json.load(open('${RUNTIME}')); print(d.get('status',''))")"
      id="$("${PY}" -c "import json; d=json.load(open('${RUNTIME}')); print(d.get('experiment_id',''))")"
      if [[ "${id}" == "${eid}" && "${status}" =~ ^(completed|failed|stopped)$ ]]; then
        log "${eid} → ${status}"
        return 0
      fi
    fi
    write_progress "experiment:${eid}" "elapsed=$((now - start))s status=${status:-?} id=${id:-?}"
    # Keep controller alive if it dropped
    curl -sf --max-time 5 -X POST "${BASE}/start" >/dev/null 2>&1 || true
    sleep 10
  done
}

for eid in "${EXPERIMENTS[@]}"; do
  dur="$("${PY}" - <<PY
import yaml
from pathlib import Path
print(int(yaml.safe_load(Path("experiments/${eid}.yaml").read_text())["experiment"]["duration_seconds"]))
PY
)"
  max_wait=$((dur + 300))
  write_progress "experiment:${eid}" "starting planned=${dur}s"
  log "=== ${eid} planned=${dur}s wait≤${max_wait}s ==="
  # Re-assert MoP collect config (GUI may reset between runs)
  configure_memoir
  curl -sf --max-time 10 -X POST "${BASE}/select" -H "Content-Type: application/json" \
    -d '{"controller_id":"memoir"}' >/dev/null || true
  # /start returns 400 if already active — that is fine
  curl -sS --max-time 15 -X POST "${BASE}/start" >/dev/null 2>&1 || true
  resp="$(curl -sS --max-time 30 -X POST "${GUI}/api/run/${eid}" || true)"
  log "run: ${resp}"
  echo "${resp}" | grep -q '"status":"started"' || {
    log "ERROR: could not start ${eid}: ${resp}"
    continue
  }
  # First experiment must prove the live pipeline before we treat the suite as clean.
  if [[ "${eid}" == "${EXPERIMENTS[0]}" ]]; then
    wait_for_collector_p95 "${eid}" 200 || {
      log "ERROR: aborting suite — pipeline P95 not established"
      exit 1
    }
    # Require /act + MoP tick with measured P95 (not only missing_required_telemetry).
    deadline=$((SECONDS + 180))
    while true; do
      acts="$(grep -c 'POST /act' "${RUN_DIR}/agent.log" 2>/dev/null || true)"
      acts="${acts:-0}"
      lines=0
      [[ -f "${AGENT_DATA}/mop/decisions.jsonl" ]] && lines="$(wc -l < "${AGENT_DATA}/mop/decisions.jsonl" | tr -d '[:space:]')"
      lines="${lines:-0}"
      with_p95="$("${PY}" - <<PY
import json
from pathlib import Path
p = Path("${AGENT_DATA}/mop/decisions.jsonl")
rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
print(sum(1 for r in rows if (r.get("state") or {}).get("p95_latency_ms") is not None))
PY
)"
      with_p95="${with_p95:-0}"
      log "pipeline check: acts=${acts} mop_ticks=${lines} with_p95=${with_p95}"
      write_progress "pipeline_check" "acts=${acts} mop_ticks=${lines} with_p95=${with_p95}"
      if [[ "${acts}" -ge 1 && "${lines}" -ge 1 && "${with_p95}" -ge 1 ]]; then
        log "Pipeline clean: GUI traffic→P95→/act→MoP Decisions path verified (mode=${CEB_MEMOIR_MOP_MODE:-active})"
        break
      fi
      if (( SECONDS >= deadline )); then
        log "ERROR: MoP P95 tick never appeared"
        exit 1
      fi
      sleep 10
      curl -sf --max-time 5 -X POST "${BASE}/start" >/dev/null 2>&1 || true
    done
  fi
  wait_done "${eid}" "${max_wait}" || true
  curl -sf --max-time 10 -X POST "${GUI}/api/stop" >/dev/null 2>&1 || true
  sleep 5
  if [[ -d "${ROOT}/storage/logs/experiments/${eid}" ]]; then
    rm -rf "${RUN_DIR}/experiments/${eid}"
    cp -a "${ROOT}/storage/logs/experiments/${eid}" "${RUN_DIR}/experiments/"
  fi
  lines=0
  [[ -f "${AGENT_DATA}/mop/decisions.jsonl" ]] && lines="$(wc -l < "${AGENT_DATA}/mop/decisions.jsonl")"
  log "mop decisions lines=${lines}"
  write_progress "experiment:${eid}:done" "mop_ticks=${lines}"
done

export RUN_DIR AGENT_DATA
export EXPERIMENTS_CSV="$(IFS=,; echo "${EXPERIMENTS[*]}")"
"${PY}" - <<'PY' | tee "${RUN_DIR}/mop_summary.json" | tee -a "${LOG}"
import json, os
from pathlib import Path
from collections import Counter
agent_data = Path(os.environ["AGENT_DATA"])
run_dir = os.environ["RUN_DIR"]
experiments = os.environ["EXPERIMENTS_CSV"].split(",")
root = agent_data / "mop" / "decisions.jsonl"
rows = [json.loads(l) for l in root.read_text().splitlines() if l.strip()] if root.exists() else []
status = Counter((r.get("selection") or {}).get("status") for r in rows)
reasons = Counter((r.get("selection") or {}).get("reason") for r in rows)
planners = Counter(p for r in rows for p in (r.get("selected_planners") or []))
props = Counter((p.get("planner") for r in rows for p in (r.get("proposals") or [])))
api_ms = [float((r.get("selection") or {})["api_elapsed_ms"])
          for r in rows if (r.get("selection") or {}).get("api_elapsed_ms") is not None]
api_records = []
for r in rows:
    sel = r.get("selection") or {}
    if not sel.get("request_attempted"):
        continue
    api_records.append({
        "experiment_id": r.get("experiment_id"),
        "p95": (r.get("state") or {}).get("p95_latency_ms"),
        "status": sel.get("status"),
        "reason": sel.get("reason"),
        "confidence": sel.get("confidence"),
        "selected_planners": r.get("selected_planners"),
        "api_ms": sel.get("api_elapsed_ms"),
        "recommendation": sel.get("recommendation"),
    })
print(json.dumps({
  "run_dir": run_dir,
  "experiments": experiments,
  "mop_ticks": len(rows),
  "with_p95": sum(1 for r in rows if (r.get("state") or {}).get("p95_latency_ms") is not None),
  "selection_status": dict(status),
  "top_reasons": reasons.most_common(8),
  "selected_planners": dict(planners),
  "proposal_planners": dict(props),
  "decisions_api_calls": sum(1 for r in rows if (r.get("selection") or {}).get("request_attempted")),
  "shadow_recommended": status.get("shadow_recommended", 0),
  "median_api_ms": sorted(api_ms)[len(api_ms)//2] if api_ms else None,
  "api_records": api_records,
}, indent=2))
PY

write_progress "done" "summary written"
log "Done → ${RUN_DIR}"
