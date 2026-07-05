#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
SYNTHETIC="$PROJECT_ROOT/workloads/synthetic"

TAG="${CEB_IMAGE_TAG:-1.0.0}"
for svc in cpu-burn memory-stress network-gen storage-io; do
    docker build -t "cloud-edge-bench/${svc}:${TAG}" "$SYNTHETIC/${svc}/"
done
