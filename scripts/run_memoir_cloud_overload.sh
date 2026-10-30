#!/usr/bin/env bash
# One-shot: run cloud_overload under MEMOIR and isolate metrics in a fresh folder.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -f "${PROJECT_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${PROJECT_ROOT}/.env"
  set +a
fi

PY="${PROJECT_ROOT}/.venv/bin/python"
CONTROLLER_ID="${CEB_MEMOIR_CONTROLLER_ID:-memoir}"
AGENT_PORT="${CEB_MEMOIR_PORT:-9005}"
GUI_PORT="${CEB_GUI_PORT:-8501}"
EXPERIMENT_ID="cloud_overload"
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${CEB_MEMOIR_RUN_DIR:-${PROJECT_ROOT}/storage/logs/agents/memoir/live_cloud_overload_${STAMP}}"
export CEB_AGENT_PORT="${AGENT_PORT}"
export CEB_MEMOIR_LIVE_DIR="${RUN_DIR}"
export CEB_MEMOIR_DATA="${PROJECT_ROOT}/storage/logs/agents/memoir"
export CEB_TRAFFIC_MODE="${CEB_TRAFFIC_MODE:-local}"
export CEB_TRAFFIC_BOUTIQUE_URL="${CEB_TRAFFIC_BOUTIQUE_URL:-http://localhost:8880}"
export CEB_TRAFFIC_TEASTORE_URL="${CEB_TRAFFIC_TEASTORE_URL:-http://localhost:8881}"

mkdir -p "${RUN_DIR}/experiments"
LOG_FILE="${RUN_DIR}/run.log"
ln -sfn "$(basename "${RUN_DIR}")" "${PROJECT_ROOT}/storage/logs/agents/memoir/latest_cloud_overload"
echo "${RUN_DIR}" > "${PROJECT_ROOT}/storage/logs/agents/memoir/latest_cloud_overload_run.txt"

# shellcheck source=/dev/null
source "${SCRIPT_DIR}/agent_training_common.sh"

log() {
  local msg="[$(date -Iseconds)] $*"
  echo "${msg}"
  echo "${msg}" >> "${LOG_FILE}"
}

gui_url() { echo "http://127.0.0.1:${GUI_PORT}"; }
agent_url() { echo "http://127.0.0.1:${AGENT_PORT}"; }

probe() {
  local url="$1"
  local code
  code="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 5 "${url}" 2>/dev/null || true)"
  [[ "${code}" =~ ^[1-4][0-9][0-9]$ ]]
}

ensure_port_forwards() {
  if probe "http://127.0.0.1:9090/-/ready" \
    && probe "http://127.0.0.1:8880/_healthz" \
    && probe "http://127.0.0.1:8881/"; then
    log "Port-forwards already up"
    return 0
  fi
  log "Starting port-forwards..."
  nohup bash "${SCRIPT_DIR}/port-forward.sh" >> "${RUN_DIR}/port-forward.log" 2>&1 &
  echo $! > "${RUN_DIR}/port-forward.pid"
  local deadline=$((SECONDS + 60))
  while (( SECONDS < deadline )); do
    if probe "http://127.0.0.1:8880/_healthz" && probe "http://127.0.0.1:8881/"; then
      log "Traffic endpoints ready"
      return 0
    fi
    sleep 2
  done
  log "ERROR: traffic endpoints not ready (see ${RUN_DIR}/port-forward.log)"
  return 1
}

ensure_gui() {
  if curl -sf --max-time 3 "$(gui_url)/api/controllers/catalog" >/dev/null; then
    log "GUI already up on :${GUI_PORT}"
    return 0
  fi
  log "Starting GUI on :${GUI_PORT}..."
  nohup env CEB_TRAFFIC_MODE="${CEB_TRAFFIC_MODE}" \
    CEB_TRAFFIC_BOUTIQUE_URL="${CEB_TRAFFIC_BOUTIQUE_URL}" \
    CEB_TRAFFIC_TEASTORE_URL="${CEB_TRAFFIC_TEASTORE_URL}" \
    make -C "${PROJECT_ROOT}" gui >> "${RUN_DIR}/gui.log" 2>&1 &
  echo $! > "${RUN_DIR}/gui.pid"
  local deadline=$((SECONDS + 90))
  while (( SECONDS < deadline )); do
    if curl -sf --max-time 3 "$(gui_url)/api/controllers/catalog" >/dev/null; then
      log "GUI ready"
      return 0
    fi
    sleep 2
  done
  log "ERROR: GUI not ready (see ${RUN_DIR}/gui.log)"
  return 1
}

start_memoir() {
  if curl -sf --max-time 3 "$(agent_url)/health" >/dev/null; then
    local active
    active="$(curl -sf --max-time 3 "$(agent_url)/health" | "${PY}" -c 'import json,sys; print(json.load(sys.stdin).get("live_dir",""))' || true)"
    if [[ "${active}" == "${RUN_DIR}" ]]; then
      log "MEMOIR already logging to ${RUN_DIR}"
      return 0
    fi
    log "Restarting MEMOIR so metrics go to ${RUN_DIR}"
    pkill -f 'python.*-m papers\.memoir\.main' 2>/dev/null || true
    sleep 2
  fi
  log "Starting MEMOIR on :${AGENT_PORT} → ${RUN_DIR}"
  CEB_MEMOIR_PORT="${AGENT_PORT}" \
  CEB_MEMOIR_LIVE_DIR="${RUN_DIR}" \
  CEB_MEMOIR_DATA="${CEB_MEMOIR_DATA}" \
  nohup "${PY}" -m papers.memoir.main >> "${RUN_DIR}/agent.log" 2>&1 &
  echo $! > "${RUN_DIR}/agent.pid"
  local deadline=$((SECONDS + 60))
  while (( SECONDS < deadline )); do
    if curl -sf --max-time 3 "$(agent_url)/health" >/dev/null; then
      log "MEMOIR healthy: $(curl -sf "$(agent_url)/health")"
      return 0
    fi
    sleep 1
  done
  log "ERROR: MEMOIR failed to start (see ${RUN_DIR}/agent.log)"
  return 1
}

bind_controller() {
  local base endpoint
  base="$(gui_url)/api/controllers"
  endpoint="http://127.0.0.1:${AGENT_PORT}/act"
  log "Stopping any active controller, binding ${CONTROLLER_ID} → MEMOIR"
  curl -sf --max-time 10 -X POST "$(gui_url)/api/stop" >/dev/null 2>&1 || true
  curl -sf --max-time 10 -X POST "${base}/stop" >/dev/null 2>&1 || true
  sleep 1
  curl -sf --max-time 10 -X PUT "${base}/config/${CONTROLLER_ID}" \
    -H "Content-Type: application/json" \
    -d "{\"endpoint_url\":\"${endpoint}\",\"decision_interval_seconds\":5,\"timeout_ms\":3000,\"controller_name\":\"MEMOIR\",\"observation_type\":\"raw\",\"min_replicas\":1,\"max_replicas\":8,\"target_services\":[\"frontend\",\"productcatalogservice\",\"recommendationservice\",\"cartservice\",\"checkoutservice\",\"paymentservice\",\"shippingservice\",\"currencyservice\",\"emailservice\",\"adservice\",\"teastore-auth\",\"teastore-image\",\"teastore-persistence\",\"teastore-recommender\"]}" >/dev/null
  curl -sf --max-time 10 -X POST "${base}/select" \
    -H "Content-Type: application/json" \
    -d "{\"controller_id\":\"${CONTROLLER_ID}\"}" >/dev/null
  curl -sf --max-time 15 -X POST "${base}/connect?controller_id=${CONTROLLER_ID}" >/dev/null || true
  curl -sf --max-time 10 -X POST "${base}/start" >/dev/null
  log "MEMOIR controller started"
}

snapshot_results() {
  local src dst
  src="${PROJECT_ROOT}/storage/logs/experiments/${EXPERIMENT_ID}"
  dst="${RUN_DIR}/experiments/${EXPERIMENT_ID}"
  if [[ -d "${src}" ]]; then
    rm -rf "${dst}"
    cp -a "${src}" "${dst}"
    log "Copied experiment CSVs → ${dst}"
  fi
  # Filter action_history rows for this run window if present
  "${PY}" - <<PY
import csv, json, statistics, time
from pathlib import Path
from collections import Counter

run = Path("${RUN_DIR}")
steps = run / "live_step_metrics.csv"
summary = {
    "controller": "memoir",
    "experiment_id": "${EXPERIMENT_ID}",
    "run_dir": str(run),
    "finalized_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
if steps.exists():
    rows = list(csv.DictReader(steps.open()))
    summary["n_steps"] = len(rows)
    if rows:
        summary["first_ts"] = rows[0].get("timestamp")
        summary["last_ts"] = rows[-1].get("timestamp")
        summary["actions"] = dict(Counter(r.get("action","") for r in rows))
        summary["services"] = dict(Counter(r.get("target_service","") for r in rows))
        def f(x):
            try: return float(x)
            except: return None
        rewards = [f(r.get("reward")) for r in rows]
        rewards = [v for v in rewards if v is not None]
        p95 = [f(r.get("p95_ms")) for r in rows]
        p95 = [v for v in p95 if v is not None]
        if rewards:
            summary["reward_mean"] = statistics.mean(rewards)
            summary["reward_median"] = statistics.median(rewards)
        if p95:
            summary["p95_mean"] = statistics.mean(p95)
            summary["p95_median"] = statistics.median(p95)
            summary["p95_max"] = max(p95)
(run / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
PY
}

main() {
  log "=== MEMOIR cloud_overload one-shot ==="
  log "Results: ${RUN_DIR}"
  cat > "${RUN_DIR}/run_meta.json" <<EOF
{
  "controller": "memoir",
  "experiment_id": "${EXPERIMENT_ID}",
  "started_at_iso": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "run_dir": "${RUN_DIR}",
  "agent_port": ${AGENT_PORT},
  "controller_id": "${CONTROLLER_ID}"
}
EOF

  ensure_port_forwards
  ensure_gui
  start_memoir
  bind_controller

  # brief settle so first decisions land before load
  log "Warmup 30s under MEMOIR (no experiment)"
  sleep 30

  local duration max_wait
  duration="$("${PY}" - <<'PY'
import yaml
from pathlib import Path
cfg = yaml.safe_load(Path("experiments/cloud_overload.yaml").read_text())
print(int(cfg.get("duration_seconds") or 600))
PY
)"
  max_wait=$(( duration + 180 ))
  log "Starting ${EXPERIMENT_ID} (planned ${duration}s, wait up to ${max_wait}s)"
  run_experiment_via_gui "${EXPERIMENT_ID}" "${max_wait}" || true

  snapshot_results
  log "Done. Metrics: ${RUN_DIR}/live_step_metrics.csv"
  log "Summary: ${RUN_DIR}/summary.json"
}

main "$@"
