#!/usr/bin/env bash
# Smoke-scale managed-service sensitivity: HPA-formula vs frozen MIND.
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
AGENT_PORT="${CEB_AGENT_PORT:-9002}"
KUBE_CONTEXT="${CEB_KUBE_CONTEXT:-k3d-cloud-edge-bench}"
NAMESPACE="${CEB_NAMESPACE:-cloud-edge-bench}"
EXPERIMENT_ID="bursty_service_density_smoke"
STAMP="$(date +%Y%m%d_%H%M%S)"
SUITE_DIR="${CEB_DENSITY_SUITE_DIR:-${PROJECT_ROOT}/storage/logs/suites/mind_vs_hpa_density_${STAMP}}"
CHECKPOINT="${PROJECT_ROOT}/storage/logs/agents/dueling_ddqn/checkpoint.pt"
ACTION_HISTORY="${PROJECT_ROOT}/storage/logs/controllers/action_history.csv"
EXPERIMENT_DIR="${PROJECT_ROOT}/storage/logs/experiments/${EXPERIMENT_ID}"
LOCK_FILE="${PROJECT_ROOT}/storage/logs/suites/mind_vs_hpa_density.lock"

SERVICES_5=(frontend cartservice checkoutservice productcatalogservice recommendationservice)
SERVICES_10=(frontend cartservice checkoutservice productcatalogservice recommendationservice currencyservice paymentservice shippingservice emailservice adservice)

mkdir -p "${SUITE_DIR}" "${PROJECT_ROOT}/storage/logs/suites"
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "ERROR: another MIND/HPA density suite is running" >&2
  exit 1
fi
LOG_FILE="${SUITE_DIR}/suite.log"
AGENT_STARTED=0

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
  if [[ "${AGENT_STARTED}" == "1" && -f "${SUITE_DIR}/mind_agent.pid" ]]; then
    kill "$(cat "${SUITE_DIR}/mind_agent.pid")" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

require_prerequisites() {
  [[ -x "${PY}" ]] || { log "ERROR: missing virtualenv Python"; return 1; }
  [[ -f "${CHECKPOINT}" ]] || { log "ERROR: missing frozen MIND checkpoint ${CHECKPOINT}"; return 1; }
  probe "$(gui_url)/api/controllers/catalog" || {
    log "ERROR: GUI API is unavailable on port ${GUI_PORT}"
    return 1
  }
  kubectl --context "${KUBE_CONTEXT}" -n "${NAMESPACE}" get deployment frontend >/dev/null 2>&1 || {
    log "ERROR: Online Boutique is not deployed in ${NAMESPACE}"
    return 1
  }
  probe "http://127.0.0.1:8880/_healthz" || {
    log "ERROR: Boutique endpoint http://127.0.0.1:8880 is unavailable"
    return 1
  }
}

ensure_eval_agent() {
  if probe "$(agent_url)/health"; then
    local frozen
    frozen="$(curl -sf "$(agent_url)/health" | "${PY}" -c '
import json,sys
health=json.load(sys.stdin)
print(str(bool(health.get("eval_mode")) and float(health.get("epsilon", 1)) == 0).lower())
')"
    if [[ "${frozen}" == "true" ]]; then
      log "Frozen MIND agent already running"
      return 0
    fi
    log "ERROR: port ${AGENT_PORT} has a non-evaluation DQN agent; stop it before running the suite"
    return 1
  fi
  log "Starting frozen MIND agent on port ${AGENT_PORT}"
  CEB_AGENT_EVAL_MODE=1 CEB_AGENT_PORT="${AGENT_PORT}" \
    nohup "${PY}" -m external_agents.dqn.main >> "${SUITE_DIR}/mind_agent.log" 2>&1 &
  echo $! > "${SUITE_DIR}/mind_agent.pid"
  AGENT_STARTED=1
  local deadline=$((SECONDS + 60))
  while (( SECONDS < deadline )); do
    if probe "$(agent_url)/health"; then
      curl -sf "$(agent_url)/health" > "${SUITE_DIR}/mind_agent_health.json"
      return 0
    fi
    sleep 1
  done
  log "ERROR: frozen MIND agent failed to start"
  return 1
}

json_services() {
  "${PY}" -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "$@"
}

stop_controller() {
  curl -sf --max-time 10 -X POST "$(gui_url)/api/controllers/stop" >/dev/null 2>&1 || true
  sleep 2
}

start_controller() {
  local controller="$1"
  shift
  local services_json base config
  services_json="$(json_services "$@")"
  base="$(gui_url)/api/controllers"
  stop_controller

  if [[ "${controller}" == "hpa" ]]; then
    config="{\"decision_interval_seconds\":15,\"min_replicas\":1,\"max_replicas\":10,\"cooldown_seconds\":30,\"target_cpu_util_pct\":70,\"observation_type\":\"raw\",\"target_workloads\":[],\"target_services\":${services_json}}"
  else
    config="{\"endpoint_url\":\"http://127.0.0.1:${AGENT_PORT}/act\",\"decision_interval_seconds\":15,\"timeout_ms\":5000,\"min_replicas\":1,\"max_replicas\":10,\"cooldown_seconds\":30,\"target_cpu_util_pct\":70,\"observation_type\":\"embedding\",\"scaling_policy\":\"utilization\",\"target_workloads\":[],\"target_services\":${services_json}}"
  fi

  curl -sf --max-time 10 -X PUT "${base}/config/${controller}" \
    -H "Content-Type: application/json" -d "${config}" >/dev/null
  curl -sf --max-time 10 -X POST "${base}/select" \
    -H "Content-Type: application/json" \
    -d "{\"controller_id\":\"${controller}\"}" >/dev/null
  curl -sf --max-time 15 -X POST "${base}/connect?controller_id=${controller}" >/dev/null
  curl -sf --max-time 10 -X POST "${base}/start" >/dev/null
}

reset_replicas() {
  log "Resetting Boutique application deployments to one replica"
  for service in "${SERVICES_10[@]}"; do
    kubectl --context "${KUBE_CONTEXT}" -n "${NAMESPACE}" \
      scale "deployment/${service}" --replicas=1 >/dev/null
  done
  for service in "${SERVICES_10[@]}"; do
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
  local controller="$1" count="$2" cursor="$3" services_json="$4"
  local condition="${controller}_n${count}"
  local out="${SUITE_DIR}/${condition}"
  mkdir -p "${out}"
  cp -a "${EXPERIMENT_DIR}" "${out}/experiment"
  curl -sf "$(gui_url)/api/controllers/config?controller_id=${controller}" > "${out}/controller_config.json" || true
  if [[ "${controller}" == "dueling_ddqn" ]]; then
    curl -sf "$(agent_url)/health" > "${out}/agent_health.json"
  fi
  "${PY}" - <<PY
import csv
from pathlib import Path
src=Path("${ACTION_HISTORY}")
dst=Path("${out}/action_history.csv")
cursor=int("${cursor}")
controller="${controller}"
rows=[]
if src.exists():
    with src.open(newline="", encoding="utf-8") as handle:
        all_rows=list(csv.DictReader(handle))
    for row in all_rows[max(0, cursor-1):]:
        name=str(row.get("controller","")).lower()
        if controller == "hpa" and name != "hpa":
            continue
        if controller == "dueling_ddqn" and name not in {"dueling_ddqn","dueling-ddqn","dqn","ddqn"}:
            continue
        if row.get("experiment_id") and row.get("experiment_id") != "${EXPERIMENT_ID}":
            continue
        rows.append(row)
fields=list(rows[0].keys()) if rows else []
with dst.open("w", newline="", encoding="utf-8") as handle:
    if fields:
        writer=csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
Path("${out}/meta.json").write_text("""{
  "condition": "${condition}",
  "controller": "${controller}",
  "managed_service_count": ${count},
  "managed_services": ${services_json},
  "decision_interval_seconds": 15,
  "min_replicas": 1,
  "max_replicas": 10,
  "duration_seconds": 300,
  "completed_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
""")
PY
}

run_condition() {
  local controller="$1" count="$2"
  shift 2
  local services=("$@")
  local services_json cursor response job_id
  services_json="$(json_services "${services[@]}")"
  reset_replicas
  start_controller "${controller}" "${services[@]}"
  sleep 15
  cursor="$(action_cursor)"
  log "Starting ${controller} with N=${count}"
  response="$(curl -sf --max-time 15 -X POST "$(gui_url)/api/run/${EXPERIMENT_ID}")"
  job_id="$(printf '%s' "${response}" | "${PY}" -c 'import json,sys; print(json.load(sys.stdin).get("job_id",""))')"
  [[ -n "${job_id}" ]] || { log "ERROR: no job id"; return 1; }
  wait_for_job "${job_id}"
  snapshot_run "${controller}" "${count}" "${cursor}" "${services_json}"
  stop_controller
  log "Completed ${controller} N=${count}"
}

main() {
  require_prerequisites
  ensure_eval_agent
  sha256sum "${CHECKPOINT}" > "${SUITE_DIR}/mind_checkpoint.sha256"
  kubectl --context "${KUBE_CONTEXT}" get nodes -o wide > "${SUITE_DIR}/nodes.txt"
  kubectl --context "${KUBE_CONTEXT}" -n "${NAMESPACE}" get deployments -o wide > "${SUITE_DIR}/deployments_before.txt"

  run_condition hpa 5 "${SERVICES_5[@]}"
  run_condition dueling_ddqn 5 "${SERVICES_5[@]}"
  run_condition hpa 10 "${SERVICES_10[@]}"
  run_condition dueling_ddqn 10 "${SERVICES_10[@]}"

  "${PY}" "${PROJECT_ROOT}/scripts/analyze_mind_hpa_density.py" \
    --suite "${SUITE_DIR}"
  echo "${SUITE_DIR}" > "${PROJECT_ROOT}/storage/logs/suites/latest_mind_hpa_density.txt"
  ln -sfn "$(basename "${SUITE_DIR}")" "${PROJECT_ROOT}/storage/logs/suites/latest_mind_hpa_density"
  log "Suite complete: ${SUITE_DIR}"
}

main "$@"
