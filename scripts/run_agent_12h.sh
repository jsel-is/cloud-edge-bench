#!/usr/bin/env bash
# 12-hour agent training schedule:
#   - Cycle all experiment scenarios in shuffled order
#   - Pattern: 30 min idle → experiment → 30 min idle → experiment → ...
#   - Goal: frequent scaling events across diverse workload phases
#
# Prerequisites (separate terminals):
#   make port-forward
#   make gui
#
# Background:
#   make agent-12h-bg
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
DURATION_HOURS="${CEB_AGENT_12H_HOURS:-12}"
IDLE_MINUTES="${CEB_AGENT_12H_IDLE_MIN:-30}"
EXP_MAX_WAIT_SEC="${CEB_AGENT_12H_EXP_MAX_WAIT:-1500}"
DETACH=false

RUN_DIR="${PROJECT_ROOT}/storage/logs/agents/dueling_ddqn/training_12h"
LOG_FILE="${RUN_DIR}/run.log"
PID_FILE="${RUN_DIR}/training_12h.pid"

# All scenario experiments (excludes sustained_production — 1 h baseline run).
EXPERIMENT_POOL=(
    normal
    flash_crowd
    bursty_iot
    multi_service_congestion
    edge_overload
    cloud_overload
    network_degradation
    node_failure
    disaster
)

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Run Dueling DDQN for ${DURATION_HOURS}h with checkpoint saves and an alternating schedule:
  • ${IDLE_MINUTES} min idle (agent trains on live cluster telemetry)
  • run next experiment from the full scenario pool (shuffled, then round-robin)
  • repeat until the session ends

Options:
  --hours N           Total runtime (default: ${DURATION_HOURS})
  --idle-min N        Idle minutes between experiments (default: ${IDLE_MINUTES})
  --exp-wait SEC      Max seconds to wait for each experiment (default: ${EXP_MAX_WAIT_SEC})
  --no-controller     Do not auto-start Dueling DDQN controller
  --detach            Run in background
  -h, --help          Show this help

Requires:
  make port-forward && make gui

Logs: ${LOG_FILE}
EOF
}

cleanup() {
    local code=$?
    trap - EXIT INT TERM
    stop_checkpoint_loop 2>/dev/null || true
    save_checkpoint "final" || true
    rm -f "${PID_FILE}"
    log "Training session ended (exit=${code})"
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

    log "Idle period (${IDLE_MINUTES} min) — no experiment, agent collects telemetry"
    sleep_until "${idle_end}" "Idle"
    return 0
}

build_experiment_queue() {
    mapfile -t EXPERIMENT_QUEUE < <(pick_random_experiments "${#EXPERIMENT_POOL[@]}" "${EXPERIMENT_POOL[@]}")
    EXPERIMENT_INDEX=0
    log "Experiment queue (${#EXPERIMENT_QUEUE[@]} scenarios): ${EXPERIMENT_QUEUE[*]}"
}

next_experiment_id() {
    if (( ${#EXPERIMENT_QUEUE[@]} == 0 )); then
        build_experiment_queue
    fi
    echo "${EXPERIMENT_QUEUE[EXPERIMENT_INDEX]}"
    EXPERIMENT_INDEX=$(( (EXPERIMENT_INDEX + 1) % ${#EXPERIMENT_QUEUE[@]} ))
}

run_scheduled_experiment() {
    local cycle="$1"
    local experiment_id
    experiment_id="$(next_experiment_id)"
    log "Cycle ${cycle} — running experiment: ${experiment_id}"
    run_experiment_via_gui "${experiment_id}" "${EXP_MAX_WAIT_SEC}" || true
    save_checkpoint "cycle-${cycle}-${experiment_id}" || true
}

run_session() {
    mkdir -p "${RUN_DIR}" "${BACKUP_DIR}"
    local started_at end_at now cycle=0

    started_at=$(date +%s)
    end_at=$((started_at + DURATION_HOURS * 3600))

    build_experiment_queue

    log "=== 12h agent training started ==="
    log "Duration: ${DURATION_HOURS}h | Idle: ${IDLE_MINUTES} min | Pattern: idle → experiment → idle → experiment"
    log "Experiments: all ${#EXPERIMENT_POOL[@]} scenarios (shuffled round-robin)"
    log "Session end: $(format_ts "${end_at}")"

    if ! gui_healthy; then
        log "ERROR: GUI not reachable on port ${GUI_PORT}. Start: make gui"
        exit 1
    fi

    start_agent_if_needed
    save_checkpoint "initial" || true
    try_start_controller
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
        run_scheduled_experiment "${cycle}" || true

        now=$(date +%s)
        if (( now >= end_at )); then
            break
        fi
    done

    log "=== 12h agent training finished (${cycle} experiments) ==="
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --hours) DURATION_HOURS="$2"; shift 2 ;;
        --idle-min) IDLE_MINUTES="$2"; shift 2 ;;
        --exp-wait) EXP_MAX_WAIT_SEC="$2"; shift 2 ;;
        --no-controller) export CEB_AGENT_DAY_START_CONTROLLER=false; shift ;;
        --detach) DETACH=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ "${DETACH}" == "true" ]]; then
    mkdir -p "${RUN_DIR}"
    if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
        echo "Already running (pid=$(cat "${PID_FILE}"))" >&2
        exit 1
    fi
    nohup bash "${SCRIPT_DIR}/run_agent_12h.sh" \
        --hours "${DURATION_HOURS}" \
        --idle-min "${IDLE_MINUTES}" \
        --exp-wait "${EXP_MAX_WAIT_SEC}" \
        $([[ "${CEB_AGENT_DAY_START_CONTROLLER:-true}" == "false" ]] && echo --no-controller) \
        >> "${LOG_FILE}" 2>&1 &
    echo $! > "${PID_FILE}"
    echo "Started 12h training in background (pid=$(cat "${PID_FILE}"))"
    echo "Tail: tail -f ${LOG_FILE}"
    exit 0
fi

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/agent_training_common.sh"

trap cleanup EXIT INT TERM
run_session
