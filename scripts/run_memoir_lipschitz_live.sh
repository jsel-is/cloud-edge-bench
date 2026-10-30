#!/usr/bin/env bash
# Live same-traffic ablation: unconstrained MEMOIR vs Lipschitz+margin.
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
GUI_PORT="${CEB_GUI_PORT:-8501}"
AGENT_PORT="${CEB_MEMOIR_LIVE_PORT:-9015}"
KUBE_CONTEXT="${CEB_KUBE_CONTEXT:-k3d-cloud-edge-bench}"
NAMESPACE="${CEB_NAMESPACE:-cloud-edge-bench}"
EXPERIMENT_ID="bursty_service_density_smoke"
STAMP="$(date +%Y%m%d_%H%M%S)"
SUITE_DIR="${CEB_LIPSCHITZ_LIVE_DIR:-${PROJECT_ROOT}/storage/logs/suites/memoir_lipschitz_live_${STAMP}}"
ACTION_HISTORY="${PROJECT_ROOT}/storage/logs/controllers/action_history.csv"
EXPERIMENT_DIR="${PROJECT_ROOT}/storage/logs/experiments/${EXPERIMENT_ID}"
LOCK_FILE="${PROJECT_ROOT}/storage/logs/suites/memoir_lipschitz_live.lock"
SERVICES=(frontend cartservice checkoutservice productcatalogservice recommendationservice currencyservice paymentservice shippingservice emailservice adservice)

mkdir -p "${SUITE_DIR}" "${PROJECT_ROOT}/storage/logs/suites"
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "ERROR: another MEMOIR Lipschitz live suite is running" >&2
  exit 1
fi
LOG_FILE="${SUITE_DIR}/suite.log"
GUI_STARTED=0
AGENT_PID=""

log() {
  echo "[$(date -Iseconds)] $*" | tee -a "${LOG_FILE}"
}

gui_url() { echo "http://127.0.0.1:${GUI_PORT}"; }
agent_url() { echo "http://127.0.0.1:${AGENT_PORT}"; }

probe() {
  curl -sf --max-time 5 "$1" >/dev/null 2>&1
}

cleanup() {
  curl -sf --max-time 5 -X POST "$(gui_url)/api/controllers/stop" >/dev/null 2>&1 || true
  curl -sf --max-time 5 -X POST "$(gui_url)/api/stop" >/dev/null 2>&1 || true
  if [[ -n "${AGENT_PID}" ]]; then
    kill "${AGENT_PID}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

require_prerequisites() {
  [[ -x "${PY}" ]] || { log "ERROR: missing virtualenv Python"; return 1; }
  kubectl --context "${KUBE_CONTEXT}" -n "${NAMESPACE}" get deployment frontend >/dev/null 2>&1 || {
    log "ERROR: Online Boutique is not deployed in ${NAMESPACE}"
    return 1
  }
  probe "http://127.0.0.1:8880/_healthz" || {
    log "ERROR: Boutique endpoint http://127.0.0.1:8880 is unavailable"
    return 1
  }
}

ensure_gui() {
  if probe "$(gui_url)/api/controllers/catalog"; then
    log "GUI already available"
    return 0
  fi
  log "Starting GUI on port ${GUI_PORT}"
  CEB_TRAFFIC_MODE=local CEB_TRAFFIC_BOUTIQUE_URL=http://127.0.0.1:8880 \
    nohup "${PY}" -m api.gui.app >> "${SUITE_DIR}/gui.log" 2>&1 &
  echo $! > "${SUITE_DIR}/gui.pid"
  GUI_STARTED=1
  local deadline=$((SECONDS + 90))
  while (( SECONDS < deadline )); do
    probe "$(gui_url)/api/controllers/catalog" && return 0
    sleep 2
  done
  log "ERROR: GUI failed to start"
  return 1
}

stop_isolated_agent() {
  if [[ -n "${AGENT_PID}" ]]; then
    kill "${AGENT_PID}" >/dev/null 2>&1 || true
    wait "${AGENT_PID}" >/dev/null 2>&1 || true
    AGENT_PID=""
  fi
}

start_isolated_agent() {
  local variant="$1" lipschitz="$2" margin="$3"
  local run_dir="${SUITE_DIR}/${variant}"
  mkdir -p "${run_dir}"
  stop_isolated_agent
  if probe "$(agent_url)/health"; then
    log "ERROR: port ${AGENT_PORT} is already occupied; use CEB_MEMOIR_LIVE_PORT"
    return 1
  fi
  log "Starting MEMOIR ${variant} lipschitz=${lipschitz} margin=${margin}"
  CEB_MEMOIR_PORT="${AGENT_PORT}" \
  CEB_MEMOIR_DATA="${run_dir}/agent_data" \
  CEB_MEMOIR_LIVE_DIR="${run_dir}/live" \
  CEB_MEMOIR_LIPSCHITZ="${lipschitz}" \
  CEB_MEMOIR_DECISION_MARGIN="${margin}" \
    nohup "${PY}" -m papers.memoir.main >> "${run_dir}/agent.log" 2>&1 &
  AGENT_PID=$!
  echo "${AGENT_PID}" > "${run_dir}/agent.pid"
  local deadline=$((SECONDS + 60))
  while (( SECONDS < deadline )); do
    if probe "$(agent_url)/health"; then
      curl -sf "$(agent_url)/health" > "${run_dir}/agent_health.json"
      return 0
    fi
    sleep 1
  done
  log "ERROR: MEMOIR ${variant} failed to start"
  return 1
}

json_services() {
  "${PY}" -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "$@"
}

stop_controller() {
  curl -sf --max-time 10 -X POST "$(gui_url)/api/stop" >/dev/null 2>&1 || true
  curl -sf --max-time 10 -X POST "$(gui_url)/api/controllers/stop" >/dev/null 2>&1 || true
  sleep 2
}

start_memoir_controller() {
  local base services_json
  base="$(gui_url)/api/controllers"
  services_json="$(json_services "${SERVICES[@]}")"
  stop_controller
  curl -sf --max-time 10 -X PUT "${base}/config/memoir" \
    -H "Content-Type: application/json" \
    -d "{\"endpoint_url\":\"http://127.0.0.1:${AGENT_PORT}/act\",\"decision_interval_seconds\":15,\"timeout_ms\":5000,\"controller_name\":\"MEMOIR\",\"observation_type\":\"raw\",\"min_replicas\":1,\"max_replicas\":10,\"cooldown_seconds\":30,\"target_workloads\":[],\"target_services\":${services_json}}" >/dev/null
  curl -sf --max-time 10 -X POST "${base}/select" \
    -H "Content-Type: application/json" \
    -d '{"controller_id":"memoir"}' >/dev/null
  curl -sf --max-time 15 -X POST "${base}/connect?controller_id=memoir" >/dev/null
  curl -sf --max-time 10 -X POST "${base}/start" >/dev/null
}

reset_replicas() {
  log "Resetting Boutique deployments to one replica"
  local service
  for service in "${SERVICES[@]}"; do
    kubectl --context "${KUBE_CONTEXT}" -n "${NAMESPACE}" \
      scale "deployment/${service}" --replicas=1 >/dev/null
  done
  for service in "${SERVICES[@]}"; do
    kubectl --context "${KUBE_CONTEXT}" -n "${NAMESPACE}" \
      rollout status "deployment/${service}" --timeout=90s >/dev/null
  done
  sleep 20
}

action_cursor() {
  if [[ -f "${ACTION_HISTORY}" ]]; then
    wc -l < "${ACTION_HISTORY}" | tr -d ' '
  else
    echo 0
  fi
}

wait_for_job() {
  local job_id="$1"
  local deadline=$((SECONDS + 480))
  while (( SECONDS < deadline )); do
    local status
    status="$(curl -sf --max-time 5 "$(gui_url)/api/jobs" | "${PY}" -c '
import json,sys
job_id=sys.argv[1]
jobs=(json.load(sys.stdin).get("jobs") or [])
row=next((x for x in jobs if x.get("job_id")==job_id or x.get("id")==job_id), {})
print(row.get("status","missing"))
' "${job_id}" 2>/dev/null || echo missing)"
    case "${status}" in
      completed) return 0 ;;
      failed|stopped)
        log "ERROR: job ${job_id} ended as ${status}"
        return 1
        ;;
    esac
    sleep 10
  done
  log "ERROR: job ${job_id} exceeded timeout"
  return 1
}

snapshot_run() {
  local variant="$1" cursor="$2"
  local out="${SUITE_DIR}/${variant}"
  mkdir -p "${out}"
  cp -a "${EXPERIMENT_DIR}" "${out}/experiment"
  curl -sf "$(gui_url)/api/controllers/config?controller_id=memoir" > "${out}/controller_config.json" || true
  curl -sf "$(agent_url)/health" > "${out}/agent_health.json" || true
  "${PY}" - <<PY
import csv, json
from pathlib import Path
src=Path("${ACTION_HISTORY}")
dst=Path("${out}/action_history.csv")
cursor=int("${cursor}")
rows=[]
if src.exists():
    with src.open(newline="", encoding="utf-8") as handle:
        all_rows=list(csv.DictReader(handle))
    for row in all_rows[max(0, cursor-1):]:
        name=str(row.get("controller","")).lower()
        if name not in {"memoir"}:
            continue
        if row.get("experiment_id") and row.get("experiment_id") != "${EXPERIMENT_ID}":
            continue
        rows.append(row)
fields=list(rows[0].keys()) if rows else []
with dst.open("w", newline="", encoding="utf-8") as handle:
    if fields:
        writer=csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
Path("${out}/meta.json").write_text(json.dumps({
  "condition": "${variant}",
  "controller": "memoir",
  "managed_service_count": ${#SERVICES[@]},
  "managed_services": $(json_services "${SERVICES[@]}"),
  "decision_interval_seconds": 15,
  "min_replicas": 1,
  "max_replicas": 10,
  "duration_seconds": 300,
}, indent=2) + "\n")
PY
}

run_condition() {
  local variant="$1" lipschitz="$2" margin="$3"
  start_isolated_agent "${variant}" "${lipschitz}" "${margin}"
  reset_replicas
  start_memoir_controller
  sleep 15
  local cursor response job_id
  cursor="$(action_cursor)"
  log "Starting ${EXPERIMENT_ID} for ${variant}"
  response="$(curl -sf --max-time 15 -X POST "$(gui_url)/api/run/${EXPERIMENT_ID}")"
  job_id="$(printf '%s' "${response}" | "${PY}" -c 'import json,sys; print(json.load(sys.stdin).get("job_id",""))')"
  [[ -n "${job_id}" ]] || { log "ERROR: no job id"; return 1; }
  wait_for_job "${job_id}"
  snapshot_run "${variant}" "${cursor}"
  stop_controller
  stop_isolated_agent
  log "Completed ${variant}"
}

main() {
  require_prerequisites
  ensure_gui
  kubectl --context "${KUBE_CONTEXT}" get nodes -o wide > "${SUITE_DIR}/nodes.txt"
  run_condition unconstrained 0 0
  run_condition lipschitz 1 0.05
  "${PY}" "${PROJECT_ROOT}/scripts/analyze_memoir_lipschitz_live.py" --suite "${SUITE_DIR}"
  echo "${SUITE_DIR}" > "${PROJECT_ROOT}/storage/logs/suites/latest_memoir_lipschitz_live.txt"
  ln -sfn "$(basename "${SUITE_DIR}")" "${PROJECT_ROOT}/storage/logs/suites/latest_memoir_lipschitz_live"
  log "Suite complete: ${SUITE_DIR}"
}

main "$@"
