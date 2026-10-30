#!/usr/bin/env bash
# 5-hour real MEMOIR experiment schedule on the live cluster:
#   - Cycle all experiment scenarios in shuffled order
#   - Pattern: idle → experiment → idle → experiment → ...
#   - Rich live metrics under storage/logs/agents/memoir/live_5h/
#
# Prerequisites (separate terminals):
#   make port-forward
#   make gui
#   MEMOIR agent on :9005 (this script can start it)
#
# Background:
#   bash scripts/run_memoir_5h.sh --detach
#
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
DURATION_HOURS="${CEB_MEMOIR_5H_HOURS:-5}"
IDLE_MINUTES="${CEB_MEMOIR_5H_IDLE_MIN:-12}"
EXP_MAX_WAIT_SEC="${CEB_MEMOIR_5H_EXP_MAX_WAIT:-1500}"
DETACH=false
CONTROLLER_ID="${CEB_MEMOIR_CONTROLLER_ID:-ppo}"
RUN_DIR="${CEB_MEMOIR_RUN_DIR:-${PROJECT_ROOT}/storage/logs/agents/memoir/live_$(date +%Y%m%d_%H%M%S)}"

export CEB_AGENT_PORT="${CEB_MEMOIR_PORT:-9005}"
export CEB_AGENT_DAY_START_CONTROLLER="${CEB_AGENT_DAY_START_CONTROLLER:-true}"

LOG_FILE="${RUN_DIR}/run.log"
PID_FILE="${RUN_DIR}/live_5h.pid"
export CEB_MEMOIR_LIVE_DIR="${RUN_DIR}"
export CEB_MEMOIR_DATA="${PROJECT_ROOT}/storage/logs/agents/memoir"
MANAGED_PF_PIDS=()
TRAFFIC_WATCHDOGS_STARTED=false

# Deterministic order gives a one-hour validation baseline, spike, multi-service
# load, and infrastructure stress before moving to longer fault scenarios.
EXPERIMENT_POOL=(
    normal
    flash_crowd
    multi_service_congestion
    edge_overload
    cloud_overload
    bursty_iot
    network_degradation
    node_failure
    disaster
)

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Run MEMOIR for ${DURATION_HOURS}h on the live cluster:
  • ${IDLE_MINUTES} min idle (controller acts on live telemetry)
  • run next experiment from the full scenario pool (shuffled, then round-robin)
  • repeat until the session ends

Live metrics (plot-ready):
  ${RUN_DIR}/live_step_metrics.csv
  ${RUN_DIR}/live_llm_guidance.jsonl
  ${RUN_DIR}/live_events.jsonl
  ${PROJECT_ROOT}/storage/logs/controllers/action_history.csv
  ${PROJECT_ROOT}/storage/logs/experiments/<scenario>/

Options:
  --hours N           Total runtime (default: ${DURATION_HOURS})
  --idle-min N        Idle minutes between experiments (default: ${IDLE_MINUTES})
  --exp-wait SEC      Max seconds to wait for each experiment (default: ${EXP_MAX_WAIT_SEC})
  --controller ID     External controller catalog id to rebind (default: ${CONTROLLER_ID})
  --run-dir PATH      Fresh output directory (default: timestamped)
  --no-controller     Do not auto-start controller
  --detach            Run in background
  -h, --help          Show this help

Requires:
  make port-forward && make gui && Ollama with a small model

Logs: ${LOG_FILE}
EOF
}

cleanup() {
    local code=$?
    trap - EXIT INT TERM
    stop_checkpoint_loop 2>/dev/null || true
    save_checkpoint "final" || true
    if gui_healthy; then
        curl -sf --max-time 10 -X POST "$(gui_url)/api/stop" >/dev/null 2>&1 || true
        curl -sf --max-time 10 -X POST "$(gui_url)/api/controllers/stop" >/dev/null 2>&1 || true
    fi
    for pid in "${MANAGED_PF_PIDS[@]:-}"; do
        kill "${pid}" 2>/dev/null || true
    done
    rm -f "${PID_FILE}"
    log "MEMOIR session ended (exit=${code})"
    exit "${code}"
}

format_ts() {
    date -d "@$1" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -r "$1" '+%Y-%m-%d %H:%M:%S'
}

format_duration() {
    local total_sec="$1"
    local hours=$(( total_sec / 3600 ))
    local minutes=$(( (total_sec % 3600) / 60 ))
    local seconds=$(( total_sec % 60 ))
    printf '%dh %02dm %02ds' "${hours}" "${minutes}" "${seconds}"
}

sleep_until() {
    local target_ts="$1"
    local label="${2:-deadline}"
    while true; do
        local now
        now=$(date +%s)
        if (( now >= target_ts )); then
            return 0
        fi
        local remaining=$(( target_ts - now ))
        log "${label}: sleeping $(format_duration "${remaining}") (until $(format_ts "${target_ts}"))"
        local chunk=$(( remaining < 60 ? remaining : 60 ))
        sleep "${chunk}"
    done
}

run_idle_period() {
    local started_at="$1"
    local end_at="$2"
    local idle_sec=$(( IDLE_MINUTES * 60 ))
    local idle_end=$(( started_at + idle_sec ))

    if (( idle_end > end_at )); then
        idle_end=${end_at}
    fi
    if (( idle_end <= started_at )); then
        return 1
    fi

    log "Idle period (${IDLE_MINUTES} min) — no experiment, MEMOIR collects live telemetry"
    echo "{\"event\":\"idle\",\"started_at\":${started_at},\"ends_at\":${idle_end}}" >> "${RUN_DIR}/schedule.jsonl"
    sleep_until "${idle_end}" "Idle"
    return 0
}

build_experiment_queue() {
    EXPERIMENT_QUEUE=("${EXPERIMENT_POOL[@]}")
    EXPERIMENT_INDEX=0
    log "Experiment queue (${#EXPERIMENT_QUEUE[@]} scenarios): ${EXPERIMENT_QUEUE[*]}"
}

probe_url() {
    local url="$1"
    local code
    code="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 5 "${url}" 2>/dev/null || true)"
    [[ "${code}" =~ ^[1-4][0-9][0-9]$ ]]
}

port_forward_watchdog() {
    local label="$1"
    local service="$2"
    local port="$3"
    local probe="$4"
    local forward_pid=""

    trap '[[ -n "${forward_pid}" ]] && kill "${forward_pid}" 2>/dev/null || true' EXIT INT TERM

    while true; do
        if probe_url "${probe}"; then
            sleep 5
            continue
        fi

        log "Starting managed ${label} port-forward on ${port}"
        kubectl --context "${CEB_KUBE_CONTEXT:-k3d-cloud-edge-bench}" \
            -n "${CEB_NAMESPACE:-cloud-edge-bench}" \
            port-forward "svc/${service}" "${port}:8080" \
            >> "${RUN_DIR}/traffic_forward.log" 2>&1 &
        forward_pid=$!
        while kill -0 "${forward_pid}" 2>/dev/null; do
            if probe_url "${probe}"; then
                sleep 5
            else
                sleep 2
                if ! probe_url "${probe}"; then
                    kill "${forward_pid}" 2>/dev/null || true
                    wait "${forward_pid}" 2>/dev/null || true
                    break
                fi
            fi
        done
        if kill -0 "${forward_pid}" 2>/dev/null; then
            kill "${forward_pid}" 2>/dev/null || true
        fi
        wait "${forward_pid}" 2>/dev/null || true
        forward_pid=""
        sleep 1
    done
}

start_traffic_watchdogs() {
    if [[ "${TRAFFIC_WATCHDOGS_STARTED}" == "true" ]]; then
        return
    fi
    port_forward_watchdog "Boutique" "frontend" 8880 "http://127.0.0.1:8880/_healthz" &
    MANAGED_PF_PIDS+=("$!")
    port_forward_watchdog "TeaStore" "teastore-recommender" 8881 "http://127.0.0.1:8881/" &
    MANAGED_PF_PIDS+=("$!")
    TRAFFIC_WATCHDOGS_STARTED=true
}

ensure_traffic_endpoints() {
    local deadline=$((SECONDS + 30))
    while (( SECONDS < deadline )); do
        if probe_url "http://127.0.0.1:8880/_healthz" \
            && probe_url "http://127.0.0.1:8881/"; then
            return 0
        fi
        sleep 1
    done
    log "ERROR: Boutique or TeaStore traffic endpoint is unreachable"
    return 1
}

experiment_duration_seconds() {
    local experiment_id="$1"
    curl -sf --max-time 5 "$(gui_url)/api/experiments" | "${PY}" -c "
import json, sys
experiment_id = sys.argv[1]
data = json.load(sys.stdin)
for item in data.get('experiments', []):
    if item.get('id') == experiment_id:
        print(int(item.get('duration_seconds') or 600))
        break
else:
    print(600)
" "${experiment_id}" 2>/dev/null || echo 600
}

validate_experiment_traffic() {
    local experiment_id="$1"
    "${PY}" - "${PROJECT_ROOT}/storage/logs/experiments/${experiment_id}/summary.csv" <<'PY'
import ast
import csv
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.exists():
    raise SystemExit(1)
with path.open(newline="") as handle:
    rows = list(csv.DictReader(handle))
if not rows:
    raise SystemExit(1)
raw = rows[-1].get("workload_summary") or "{}"
try:
    summary = json.loads(raw)
except json.JSONDecodeError:
    summary = ast.literal_eval(raw)
requests = int(summary.get("requests_total") or 0)
enabled = bool(summary.get("traffic_enabled"))
print(f"traffic_enabled={enabled} requests_total={requests}")
raise SystemExit(0 if enabled and requests > 0 else 1)
PY
}

run_scheduled_experiment() {
    local cycle="$1"
    local session_end="$2"
    local experiment_id
    experiment_id="${EXPERIMENT_QUEUE[EXPERIMENT_INDEX]}"
    EXPERIMENT_INDEX=$(( (EXPERIMENT_INDEX + 1) % ${#EXPERIMENT_QUEUE[@]} ))

    ensure_traffic_endpoints || return 1

    local duration remaining max_wait
    duration="$(experiment_duration_seconds "${experiment_id}")"
    remaining=$(( session_end - $(date +%s) ))
    max_wait=$(( duration + 120 ))
    (( max_wait > EXP_MAX_WAIT_SEC )) && max_wait=${EXP_MAX_WAIT_SEC}
    (( max_wait > remaining )) && max_wait=${remaining}
    if (( max_wait < 30 )); then
        log "Session deadline too close to start ${experiment_id}"
        return 2
    fi

    log "Cycle ${cycle} — running experiment: ${experiment_id}"
    echo "{\"event\":\"experiment\",\"cycle\":${cycle},\"experiment_id\":\"${experiment_id}\",\"started_at\":$(date +%s),\"planned_duration_seconds\":${duration}}" >> "${RUN_DIR}/schedule.jsonl"
    run_experiment_via_gui "${experiment_id}" "${max_wait}" || true
    if ! validate_experiment_traffic "${experiment_id}" | tee -a "${LOG_FILE}"; then
        log "ERROR: ${experiment_id} produced no real HTTP traffic; aborting run"
        return 1
    fi
    save_checkpoint "cycle-${cycle}-${experiment_id}" || true
}

# Override common helpers for MEMOIR (port 9005 + PPO external slot).
start_memoir_agent_if_needed() {
    if agent_healthy; then
        local active_live_dir
        active_live_dir="$(curl -sf --max-time 3 "$(agent_url)/health" | "${PY}" -c \
            'import json,sys; print(json.load(sys.stdin).get("live_dir", ""))' 2>/dev/null || true)"
        if [[ "${active_live_dir}" == "${RUN_DIR}" ]]; then
            log "MEMOIR already reachable on port ${AGENT_PORT}"
            return 0
        fi
        log "Restarting MEMOIR to isolate metrics in ${RUN_DIR}"
        pkill -f 'python.*-m papers\.memoir\.main' 2>/dev/null || true
        local deadline=$((SECONDS + 20))
        while agent_healthy && (( SECONDS < deadline )); do
            sleep 1
        done
    fi

    if [[ ! -x "${PY}" ]]; then
        echo "Python venv not found at ${PY}. Run: make install" >&2
        exit 1
    fi

    local agent_log="${RUN_DIR}/agent.log"
    mkdir -p "${RUN_DIR}"
    log "Starting MEMOIR agent on port ${AGENT_PORT}..."
    CEB_MEMOIR_PORT="${AGENT_PORT}" \
    CEB_MEMOIR_LIVE_DIR="${CEB_MEMOIR_LIVE_DIR}" \
    CEB_MEMOIR_DATA="${CEB_MEMOIR_DATA}" \
    nohup "${PY}" -m papers.memoir.main >> "${agent_log}" 2>&1 &
    AGENT_PID=$!
    echo "${AGENT_PID}" > "${RUN_DIR}/agent.pid"
    MANAGED_AGENT=true

    if ! wait_for_agent; then
        log "ERROR: MEMOIR did not become healthy within 60s (see ${agent_log})"
        exit 1
    fi
    log "MEMOIR started (pid=${AGENT_PID})"
}

try_start_memoir_controller() {
    if [[ "${START_CONTROLLER}" != "true" ]]; then
        log "Skipping controller auto-start"
        return 0
    fi

    if ! gui_healthy; then
        log "GUI not reachable on port ${GUI_PORT} — start 'make gui' manually"
        return 0
    fi

    local base
    base="$(gui_url)/api/controllers"
    local endpoint="http://127.0.0.1:${AGENT_PORT}/act"

    log "Binding ${CONTROLLER_ID} → ${endpoint} and starting controller..."
    curl -sf --max-time 10 -X PUT "${base}/config/${CONTROLLER_ID}" \
        -H "Content-Type: application/json" \
        -d "{\"endpoint_url\":\"${endpoint}\",\"decision_interval_seconds\":5,\"timeout_ms\":3000,\"controller_name\":\"MEMOIR\",\"min_replicas\":1,\"max_replicas\":8,\"target_services\":[\"frontend\",\"productcatalogservice\",\"recommendationservice\",\"cartservice\",\"checkoutservice\",\"paymentservice\",\"shippingservice\",\"currencyservice\",\"emailservice\",\"adservice\",\"teastore-auth\",\"teastore-image\",\"teastore-persistence\",\"teastore-recommender\"]}" >/dev/null || true

    curl -sf --max-time 10 -X POST "${base}/select" \
        -H "Content-Type: application/json" \
        -d "{\"controller_id\":\"${CONTROLLER_ID}\"}" >/dev/null || true

    curl -sf --max-time 15 -X POST "${base}/connect?controller_id=${CONTROLLER_ID}" >/dev/null || true

    if curl -sf --max-time 10 -X POST "${base}/start" >/dev/null; then
        log "Controller started (active mode → MEMOIR)"
    else
        log "WARN: controller start failed — use Controllers tab"
    fi
}

run_session() {
    mkdir -p "${RUN_DIR}"
    # Point common CKPT paths at memoir live dir for backups
    CKPT_DIR="${CEB_MEMOIR_DATA}"
    BACKUP_DIR="${RUN_DIR}/backups"
    mkdir -p "${BACKUP_DIR}"

    local started_at end_at now cycle=0

    started_at=$(date +%s)
    end_at=$((started_at + DURATION_HOURS * 3600))

    build_experiment_queue

    {
        echo "{"
        echo "  \"started_at\": ${started_at},"
        echo "  \"end_at\": ${end_at},"
        echo "  \"hours\": ${DURATION_HOURS},"
        echo "  \"idle_min\": ${IDLE_MINUTES},"
        echo "  \"exp_wait_sec\": ${EXP_MAX_WAIT_SEC},"
        echo "  \"controller_id\": \"${CONTROLLER_ID}\","
        echo "  \"memoir_port\": ${AGENT_PORT},"
        echo "  \"experiment_queue\": $(printf '%s\n' "${EXPERIMENT_QUEUE[@]}" | "${PY}" -c 'import json,sys; print(json.dumps([line.strip() for line in sys.stdin if line.strip()]))'),"
        echo "  \"resource_profile\": \"boutique_teastore_low_cpu_v1\","
        echo "  \"live_dir\": \"${RUN_DIR}\""
        echo "}"
    } > "${RUN_DIR}/run_meta.json"

    log "=== MEMOIR real experiment started ==="
    log "Duration: ${DURATION_HOURS}h | Idle: ${IDLE_MINUTES} min | Pattern: idle → experiment → idle → experiment"
    log "Experiments: all ${#EXPERIMENT_POOL[@]} scenarios (deterministic round-robin)"
    log "Live metrics: ${RUN_DIR}"
    log "Session end: $(format_ts "${end_at}")"

    if ! gui_healthy; then
        log "ERROR: GUI not reachable on port ${GUI_PORT}. Start: make gui"
        exit 1
    fi
    start_traffic_watchdogs
    if ! ensure_traffic_endpoints; then
        log "ERROR: real traffic endpoints are unavailable"
        exit 1
    fi

    start_memoir_agent_if_needed
    save_checkpoint "initial" || true
    try_start_memoir_controller
    start_checkpoint_loop

    while (( $(date +%s) < end_at )); do
        now=$(date +%s)

        if ! run_idle_period "${now}" "${end_at}"; then
            break
        fi

        now=$(date +%s)
        if (( now >= end_at )); then
            break
        fi

        cycle=$((cycle + 1))
        local experiment_result=0
        run_scheduled_experiment "${cycle}" "${end_at}" || experiment_result=$?
        if (( experiment_result == 1 )); then
            log "ERROR: stopping because traffic validation failed"
            return 1
        fi
        if (( experiment_result == 2 )); then
            break
        fi

        now=$(date +%s)
        if (( now >= end_at )); then
            break
        fi
    done

    log "=== MEMOIR real experiment finished (${cycle} experiments) ==="
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --hours) DURATION_HOURS="$2"; shift 2 ;;
        --idle-min) IDLE_MINUTES="$2"; shift 2 ;;
        --exp-wait) EXP_MAX_WAIT_SEC="$2"; shift 2 ;;
        --controller) CONTROLLER_ID="$2"; shift 2 ;;
        --run-dir) RUN_DIR="$2"; shift 2 ;;
        --no-controller) export CEB_AGENT_DAY_START_CONTROLLER=false; shift ;;
        --detach) DETACH=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

LOG_FILE="${RUN_DIR}/run.log"
PID_FILE="${RUN_DIR}/live_5h.pid"
export CEB_MEMOIR_LIVE_DIR="${RUN_DIR}"

if [[ "${DETACH}" == "true" ]]; then
    mkdir -p "${RUN_DIR}"
    if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
        echo "Already running (pid=$(cat "${PID_FILE}"))" >&2
        exit 1
    fi
    nohup bash "${SCRIPT_DIR}/run_memoir_5h.sh" \
        --hours "${DURATION_HOURS}" \
        --idle-min "${IDLE_MINUTES}" \
        --exp-wait "${EXP_MAX_WAIT_SEC}" \
        --controller "${CONTROLLER_ID}" \
        --run-dir "${RUN_DIR}" \
        $([[ "${CEB_AGENT_DAY_START_CONTROLLER:-true}" == "false" ]] && echo --no-controller) \
        >> "${RUN_DIR}/runner.stdout.log" 2>&1 &
    echo $! > "${PID_FILE}"
    echo "Started MEMOIR ${DURATION_HOURS}h experiment in background (pid=$(cat "${PID_FILE}"))"
    echo "Tail: tail -f ${LOG_FILE}"
    echo "Metrics: ${RUN_DIR}/live_step_metrics.csv"
    exit 0
fi

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/agent_training_common.sh"

# MEMOIR uses /checkpoint (alias /checkpoint/save added in server)
CKPT_DIR="${CEB_MEMOIR_DATA}"
BACKUP_DIR="${RUN_DIR}/backups"

trap cleanup EXIT INT TERM
run_session
