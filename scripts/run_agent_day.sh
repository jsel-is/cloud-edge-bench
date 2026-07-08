#!/usr/bin/env bash
# Run the Dueling DDQN agent for ~24 hours with periodic checkpoint saves.
#
# Typical usage (background):
#   nohup bash scripts/run_agent_day.sh >> storage/logs/agents/dueling_ddqn/day_run/run.log 2>&1 &
#
# Foreground (same terminal):
#   bash scripts/run_agent_day.sh
#
# Prerequisites for learning (not managed by this script):
#   - make port-forward  (Prometheus + workloads)
#   - make gui           (controller loop + embeddings)
#   - An experiment running or steady traffic (Experiments tab → Run)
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
AGENT_PORT="${CEB_AGENT_PORT:-9002}"
GUI_PORT="${CEB_GUI_PORT:-8501}"
DURATION_HOURS="${CEB_AGENT_DAY_HOURS:-24}"
SAVE_INTERVAL_SEC="${CEB_AGENT_SAVE_INTERVAL:-300}"
START_CONTROLLER="${CEB_AGENT_DAY_START_CONTROLLER:-true}"
DETACH=false
HOURS="${DURATION_HOURS}"
INTERVAL="${SAVE_INTERVAL_SEC}"

CKPT_DIR="${PROJECT_ROOT}/storage/logs/agents/dueling_ddqn"
BACKUP_DIR="${CKPT_DIR}/backups"
RUN_DIR="${CKPT_DIR}/day_run"
LOG_FILE="${RUN_DIR}/run.log"
PID_FILE="${RUN_DIR}/agent_day.pid"
AGENT_PID_FILE="${RUN_DIR}/agent.pid"

MANAGED_AGENT=false
AGENT_PID=""
STARTED_AT=0
END_AT=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Run the external Dueling DDQN agent and save checkpoints on a schedule.

Options:
  --hours N           Total runtime (default: ${DURATION_HOURS})
  --interval SEC      Seconds between checkpoint saves (default: ${SAVE_INTERVAL_SEC})
  --no-controller     Do not auto-start controller via GUI API
  --detach            Fork to background (writes ${PID_FILE})
  -h, --help          Show this help

Environment:
  CEB_AGENT_PORT                  Agent HTTP port (default: 9002)
  CEB_GUI_PORT                    GUI port for controller API (default: 8501)
  CEB_AGENT_DAY_HOURS             Default duration hours (default: 24)
  CEB_AGENT_SAVE_INTERVAL         Save interval seconds (default: 300)
  CEB_AGENT_DAY_START_CONTROLLER  Auto-start controller (default: true)

Checkpoints:
  Latest:  storage/logs/agents/dueling_ddqn/checkpoint.pt
  Backups: storage/logs/agents/dueling_ddqn/backups/checkpoint_<timestamp>.pt

Recommended stack (separate terminals):
  make port-forward
  make gui
  bash scripts/run_agent_day.sh --detach
EOF
}

log() {
    echo "[$(date -Iseconds)] $*"
}

log_to_file() {
    mkdir -p "${RUN_DIR}"
    log "$*" | tee -a "${LOG_FILE}"
}

agent_url() {
    echo "http://127.0.0.1:${AGENT_PORT}"
}

gui_url() {
    echo "http://127.0.0.1:${GUI_PORT}"
}

agent_healthy() {
    curl -sf --max-time 3 "$(agent_url)/health" >/dev/null 2>&1
}

gui_healthy() {
    curl -sf --max-time 3 "$(gui_url)/api/advisor/health" >/dev/null 2>&1 \
        || curl -sf --max-time 3 "$(gui_url)/api/controllers/catalog" >/dev/null 2>&1
}

wait_for_agent() {
    local deadline=$((SECONDS + 60))
    while (( SECONDS < deadline )); do
        if agent_healthy; then
            return 0
        fi
        sleep 1
    done
    return 1
}

start_agent_if_needed() {
    if agent_healthy; then
        log_to_file "Agent already reachable on port ${AGENT_PORT}"
        return 0
    fi

    if [[ ! -x "${PY}" ]]; then
        echo "Python venv not found at ${PY}. Run: make install" >&2
        exit 1
    fi

    log_to_file "Starting Dueling DDQN agent on port ${AGENT_PORT}..."
    mkdir -p "${RUN_DIR}"
    CEB_AGENT_PORT="${AGENT_PORT}" nohup "${PY}" -m external_agents.dqn.main >> "${RUN_DIR}/agent.log" 2>&1 &
    AGENT_PID=$!
    echo "${AGENT_PID}" > "${AGENT_PID_FILE}"
    MANAGED_AGENT=true

    if ! wait_for_agent; then
        log_to_file "ERROR: Agent did not become healthy within 60s (see ${RUN_DIR}/agent.log)"
        exit 1
    fi
    log_to_file "Agent started (pid=${AGENT_PID})"
}

save_checkpoint() {
    local label="${1:-scheduled}"
    local response
    local steps="?"
    local ts
    ts="$(date +%Y%m%d_%H%M%S)"

    if ! agent_healthy; then
        log_to_file "WARN: skip save (${label}) — agent unreachable"
        return 1
    fi

    response="$(curl -sf --max-time 10 -X POST "$(agent_url)/checkpoint/save" 2>/dev/null || true)"
    if [[ -z "${response}" ]]; then
        log_to_file "WARN: checkpoint save failed (${label})"
        return 1
    fi

    steps="$(echo "${response}" | "${PY}" -c "import json,sys; d=json.load(sys.stdin); print(d.get('steps','?'))" 2>/dev/null || echo "?")"

    mkdir -p "${BACKUP_DIR}"
    if [[ -f "${CKPT_DIR}/checkpoint.pt" ]]; then
        cp "${CKPT_DIR}/checkpoint.pt" "${BACKUP_DIR}/checkpoint_${ts}.pt"
    fi

    log_to_file "Checkpoint saved (${label}) steps=${steps} → checkpoint.pt + backups/checkpoint_${ts}.pt"
    return 0
}

try_start_controller() {
    if [[ "${START_CONTROLLER}" != "true" ]]; then
        log_to_file "Skipping controller auto-start (CEB_AGENT_DAY_START_CONTROLLER=false)"
        return 0
    fi

    if ! gui_healthy; then
        log_to_file "GUI not reachable on port ${GUI_PORT} — start 'make gui' and controller manually"
        return 0
    fi

    local base
    base="$(gui_url)/api/controllers"

    log_to_file "Selecting Dueling DDQN controller via GUI..."
    curl -sf --max-time 10 -X POST "${base}/select" \
        -H "Content-Type: application/json" \
        -d '{"controller_id":"dueling_ddqn"}' >/dev/null || true

    log_to_file "Connecting to agent..."
    curl -sf --max-time 15 -X POST "${base}/connect?controller_id=dueling_ddqn" >/dev/null || true

    log_to_file "Starting controller (active mode)..."
    if curl -sf --max-time 10 -X POST "${base}/start" >/dev/null; then
        log_to_file "Controller started — agent will receive /act calls every ~10s"
    else
        log_to_file "WARN: controller start failed — connect/start manually in Controllers tab"
    fi
}

cleanup() {
    local code=$?
    trap - EXIT INT TERM

    log_to_file "Shutting down (signal=${code})..."
    save_checkpoint "final" || true

    if [[ "${MANAGED_AGENT}" == "true" && -n "${AGENT_PID}" ]]; then
        log_to_file "Agent left running (pid=${AGENT_PID}) — stop manually if needed"
    fi

    rm -f "${PID_FILE}"
    log_to_file "Done. Latest checkpoint: ${CKPT_DIR}/checkpoint.pt"
    exit "${code}"
}

run_session() {
    mkdir -p "${RUN_DIR}" "${BACKUP_DIR}"
    STARTED_AT=$(date +%s)
    END_AT=$((STARTED_AT + HOURS * 3600))

    log_to_file "=== Agent day run started ==="
    log_to_file "Duration: ${HOURS}h | Save every: ${INTERVAL}s | Agent: $(agent_url)"
    log_to_file "Logs: ${LOG_FILE} | Agent stdout: ${RUN_DIR}/agent.log"

    start_agent_if_needed
    save_checkpoint "initial" || true
    try_start_controller

    while (( $(date +%s) < END_AT )); do
        sleep "${INTERVAL}"
        if (( $(date +%s) >= END_AT )); then
            break
        fi
        save_checkpoint "scheduled" || true
        local remaining=$(( END_AT - $(date +%s) ))
        local elapsed=$(( $(date +%s) - STARTED_AT ))
        log_to_file "Progress: ${elapsed}s elapsed, ~$(( remaining / 3600 ))h $(( (remaining % 3600) / 60 ))m remaining"
    done

    log_to_file "Duration complete (${HOURS}h)"
    save_checkpoint "final" || true
    log_to_file "=== Agent day run finished ==="
}

# --- parse args ---
while [[ $# -gt 0 ]]; do
    case "$1" in
        --hours)
            HOURS="$2"
            shift 2
            ;;
        --interval)
            INTERVAL="$2"
            shift 2
            ;;
        --no-controller)
            START_CONTROLLER=false
            shift
            ;;
        --detach)
            DETACH=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage
            exit 1
            ;;
    esac
done

if [[ "${DETACH}" == "true" ]]; then
    mkdir -p "${RUN_DIR}"
    if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
        echo "Already running (pid=$(cat "${PID_FILE}")). Stop it first or remove ${PID_FILE}" >&2
        exit 1
    fi
    nohup bash "${SCRIPT_DIR}/run_agent_day.sh" --hours "${HOURS}" --interval "${INTERVAL}" \
        $([[ "${START_CONTROLLER}" == "false" ]] && echo --no-controller) \
        >> "${LOG_FILE}" 2>&1 &
    echo $! > "${PID_FILE}"
    echo "Started in background (pid=$(cat "${PID_FILE}"))"
    echo "Tail log: tail -f ${LOG_FILE}"
    exit 0
fi

trap cleanup EXIT INT TERM
run_session
