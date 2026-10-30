#!/usr/bin/env bash
# Shared helpers for agent training scripts (source, do not execute).
# Expects PROJECT_ROOT and PY to be set by the caller.

: "${PROJECT_ROOT:?PROJECT_ROOT required}"
: "${PY:?PY required}"

AGENT_PORT="${CEB_AGENT_PORT:-9002}"
GUI_PORT="${CEB_GUI_PORT:-8501}"
SAVE_INTERVAL_SEC="${CEB_AGENT_SAVE_INTERVAL:-300}"
START_CONTROLLER="${CEB_AGENT_DAY_START_CONTROLLER:-true}"

CKPT_DIR="${PROJECT_ROOT}/storage/logs/agents/dueling_ddqn"
BACKUP_DIR="${CKPT_DIR}/backups"

MANAGED_AGENT=false
AGENT_PID=""

at_log() {
    echo "[$(date -Iseconds)] $*"
}

log() {
    at_log "$@"
    if [[ -n "${LOG_FILE:-}" ]]; then
        mkdir -p "$(dirname "${LOG_FILE}")"
        at_log "$*" >> "${LOG_FILE}"
    fi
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
    curl -sf --max-time 3 "$(gui_url)/api/controllers/catalog" >/dev/null 2>&1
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
        log "Agent already reachable on port ${AGENT_PORT}"
        return 0
    fi

    if [[ ! -x "${PY}" ]]; then
        echo "Python venv not found at ${PY}. Run: make install" >&2
        exit 1
    fi

    local agent_log="${RUN_DIR}/agent.log"
    mkdir -p "${RUN_DIR}"
    log "Starting Dueling DDQN agent on port ${AGENT_PORT}..."
    CEB_AGENT_PORT="${AGENT_PORT}" nohup "${PY}" -m external_agents.dqn.main >> "${agent_log}" 2>&1 &
    AGENT_PID=$!
    echo "${AGENT_PID}" > "${RUN_DIR}/agent.pid"
    MANAGED_AGENT=true

    if ! wait_for_agent; then
        log "ERROR: Agent did not become healthy within 60s (see ${agent_log})"
        exit 1
    fi
    log "Agent started (pid=${AGENT_PID})"
}

save_checkpoint() {
    local label="${1:-scheduled}"
    local response
    local steps="?"
    local ts
    ts="$(date +%Y%m%d_%H%M%S)"

    if ! agent_healthy; then
        log "WARN: skip checkpoint (${label}) — agent unreachable"
        return 1
    fi

    response="$(curl -sf --max-time 10 -X POST "$(agent_url)/checkpoint/save" 2>/dev/null || true)"
    if [[ -z "${response}" ]]; then
        log "WARN: checkpoint save failed (${label})"
        return 1
    fi

    steps="$("${PY}" -c "import json,sys; d=json.load(sys.stdin); print(d.get('steps','?'))" <<< "${response}" 2>/dev/null || echo "?")"

    mkdir -p "${BACKUP_DIR}"
    if [[ -f "${CKPT_DIR}/checkpoint.pt" ]]; then
        cp "${CKPT_DIR}/checkpoint.pt" "${BACKUP_DIR}/checkpoint_${ts}.pt"
    fi

    log "Checkpoint saved (${label}) steps=${steps}"
    return 0
}

try_start_controller() {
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

    log "Selecting Dueling DDQN controller..."
    curl -sf --max-time 10 -X POST "${base}/select" \
        -H "Content-Type: application/json" \
        -d '{"controller_id":"dueling_ddqn"}' >/dev/null || true

    curl -sf --max-time 15 -X POST "${base}/connect?controller_id=dueling_ddqn" >/dev/null || true

    if curl -sf --max-time 10 -X POST "${base}/start" >/dev/null; then
        log "Controller started (active mode)"
    else
        log "WARN: controller start failed — use Controllers tab"
    fi
}

start_checkpoint_loop() {
    CHECKPOINT_LOOP_PID=""
    (
        while true; do
            sleep "${SAVE_INTERVAL_SEC}"
            save_checkpoint "background" || true
        done
    ) &
    CHECKPOINT_LOOP_PID=$!
}

stop_checkpoint_loop() {
    if [[ -n "${CHECKPOINT_LOOP_PID:-}" ]] && kill -0 "${CHECKPOINT_LOOP_PID}" 2>/dev/null; then
        kill "${CHECKPOINT_LOOP_PID}" 2>/dev/null || true
        wait "${CHECKPOINT_LOOP_PID}" 2>/dev/null || true
    fi
}

experiment_job_status() {
    "${PY}" -c "
import json, sys
try:
    data = json.load(sys.stdin)
except json.JSONDecodeError:
    print('unknown')
    sys.exit(0)
jobs = data.get('jobs') or []
active = [j for j in jobs if j.get('status') in ('running', 'stopping')]
if active:
    print(active[0].get('status', 'running'))
else:
    print('idle')
" 2>/dev/null || echo "unknown"
}

wait_for_experiment_idle() {
    local timeout="${1:-7200}"
    local deadline=$((SECONDS + timeout))
    while (( SECONDS < deadline )); do
        local status
        status="$(curl -sf --max-time 5 "$(gui_url)/api/jobs" 2>/dev/null | experiment_job_status || echo unknown)"
        if [[ "${status}" == "idle" ]]; then
            return 0
        fi
        if [[ "${status}" == "unknown" ]]; then
            log "WARN: could not read GUI job status; retrying"
        fi
        sleep 10
    done
    log "WARN: experiment wait timed out after ${timeout}s — requesting stop"
    curl -sf --max-time 10 -X POST "$(gui_url)/api/stop" >/dev/null 2>&1 || true
    wait_for_experiment_idle 120
    return 1
}

run_experiment_via_gui() {
    local experiment_id="$1"
    local max_wait="${2:-1320}"

    if ! gui_healthy; then
        log "ERROR: GUI unreachable — cannot run experiment ${experiment_id}"
        return 1
    fi

    wait_for_experiment_idle 30 || true

    log "Starting experiment: ${experiment_id}"
    local response
    response="$(curl -sf --max-time 15 -X POST "$(gui_url)/api/run/${experiment_id}" 2>/dev/null || true)"
    if [[ -z "${response}" ]]; then
        log "ERROR: failed to start experiment ${experiment_id}"
        return 1
    fi

    if wait_for_experiment_idle "${max_wait}"; then
        log "Experiment finished: ${experiment_id}"
        return 0
    fi
    return 1
}

pick_random_experiments() {
    local count="$1"
    shift
    "${PY}" -c "
import random, sys
count = int(sys.argv[1])
pool = sys.argv[2:]
random.shuffle(pool)
for item in pool[:count]:
    print(item)
" "${count}" "$@"
}
