#!/usr/bin/env bash
# Import locally built Docker images into the k3d cluster (one image at a time for reliability).
set -euo pipefail

CLUSTER_NAME="${CEB_K3D_CLUSTER:-cloud-edge-bench}"
TAG="${CEB_IMAGE_TAG:-1.0.0}"
IMPORT_MODE="${CEB_K3D_IMPORT_MODE:-direct}"
IMPORT_RETRIES="${CEB_K3D_IMPORT_RETRIES:-3}"

IMAGES=(
    "cloud-edge-bench/cpu-burn:${TAG}"
    "cloud-edge-bench/memory-stress:${TAG}"
    "cloud-edge-bench/network-gen:${TAG}"
    "cloud-edge-bench/storage-io:${TAG}"
    "cloud-edge-bench/state-encoder:${TAG}"
)

if [[ "${CEB_SKIP_IMAGE_IMPORT:-false}" == "true" ]]; then
    echo "Skipping k3d image import (CEB_SKIP_IMAGE_IMPORT=true)."
    exit 0
fi

if ! k3d cluster get "${CLUSTER_NAME}" >/dev/null 2>&1; then
    echo "Error: k3d cluster '${CLUSTER_NAME}' not found. Run: make deploy-local"
    exit 1
fi

server_node="k3d-${CLUSTER_NAME}-server-0"

image_in_cluster() {
    local image="${1:-}"
    [[ -n "${image}" ]] || return 1
    local ref="${image#docker.io/}"
    docker exec "${server_node}" ctr -n k8s.io images ls -q 2>/dev/null \
        | grep -F "${ref}" >/dev/null 2>&1
}

import_one() {
    local image="${1:-}"
    [[ -n "${image}" ]] || return 1
    local attempt=1
    while [[ "${attempt}" -le "${IMPORT_RETRIES}" ]]; do
        if k3d image import "${image}" -c "${CLUSTER_NAME}" -m "${IMPORT_MODE}" 2>&1; then
            return 0
        fi
        if [[ "${attempt}" -lt "${IMPORT_RETRIES}" ]]; then
            echo "  retry ${attempt}/${IMPORT_RETRIES} for ${image} in 5s..." >&2
            sleep 5
        fi
        attempt=$((attempt + 1))
    done
    return 1
}

echo "Importing ${#IMAGES[@]} images into k3d cluster '${CLUSTER_NAME}' (mode=${IMPORT_MODE}, one at a time)..."
failed=0
for image in "${IMAGES[@]}"; do
    echo "  -> ${image}"
    if image_in_cluster "${image}" && [[ "${image}" != *state-encoder* ]]; then
        echo "     already present in cluster, skipping"
        continue
    fi
    if ! import_one "${image}"; then
        echo "Error: failed to import ${image}" >&2
        failed=1
    fi
done

if [[ "${failed}" -ne 0 ]]; then
    echo "" >&2
    echo "k3d image import failed. Common causes: Docker Desktop disk pressure or I/O errors." >&2
    echo "Try:" >&2
    echo "  1. Restart Docker Desktop, then: docker system prune -f" >&2
    echo "  2. make cleanup && make deploy-local" >&2
    echo "  3. CEB_HELM_TIMEOUT=30m make deploy-workloads" >&2
    echo "  4. Skip import if images are already loaded: CEB_SKIP_IMAGE_IMPORT=true make deploy-local" >&2
    exit 1
fi

echo "Images imported successfully."
