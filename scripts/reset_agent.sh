#!/usr/bin/env bash
# Reset Dueling DDQN to untrained state (ε=1, fresh weights, empty replay).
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

AGENT_PORT="${CEB_AGENT_PORT:-9002}"
AGENT_URL="http://127.0.0.1:${AGENT_PORT}"

if curl -sf --max-time 3 "${AGENT_URL}/health" >/dev/null 2>&1; then
    echo "Resetting live agent at ${AGENT_URL}..."
    curl -sf --max-time 10 -X POST "${AGENT_URL}/checkpoint/reset" | "${PROJECT_ROOT}/.venv/bin/python" -m json.tool
    echo ""
    echo "Done. Agent is training from scratch (epsilon=1.0)."
    exit 0
fi

CKPT="${PROJECT_ROOT}/storage/logs/agents/dueling_ddqn/checkpoint.pt"
LEGACY="${PROJECT_ROOT}/storage/logs/agents/dqn/checkpoint.pt"
BACKUP_DIR="${PROJECT_ROOT}/storage/logs/agents/dueling_ddqn/backups"
TS="$(date +%Y%m%d_%H%M%S)"

mkdir -p "${BACKUP_DIR}"
for path in "${CKPT}" "${LEGACY}"; do
    if [[ -f "${path}" ]]; then
        cp "${path}" "${BACKUP_DIR}/checkpoint_before_reset_${TS}.pt"
        rm -f "${path}"
        echo "Archived and removed ${path}"
    fi
done

echo "Agent not running. Checkpoint removed — start with: make agent"
echo "Next start loads fresh weights (epsilon=1.0)."
