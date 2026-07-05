#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
CLUSTER_NAME="${CEB_K3D_CLUSTER:-cloud-edge-bench}"

echo "=== Cleaning up Cloud-edge Bench ==="
k3d cluster delete "${CLUSTER_NAME}" 2>/dev/null || true
rm -rf "$PROJECT_ROOT/storage/snapshots/"* "$PROJECT_ROOT/storage/embeddings/"* "$PROJECT_ROOT/storage/logs/"* 2>/dev/null || true
echo "Cleanup complete."
