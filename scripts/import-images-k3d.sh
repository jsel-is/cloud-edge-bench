#!/usr/bin/env bash
# Import locally built Docker images into the k3d cluster.
set -euo pipefail

CLUSTER_NAME="${CEB_K3D_CLUSTER:-cloud-edge-bench}"

IMAGES=(
    "cloud-edge-bench/cpu-burn:1.0.0"
    "cloud-edge-bench/memory-stress:1.0.0"
    "cloud-edge-bench/network-gen:1.0.0"
    "cloud-edge-bench/storage-io:1.0.0"
    "cloud-edge-bench/state-encoder:1.0.0"
)

echo "Importing images into k3d cluster '${CLUSTER_NAME}'..."
k3d image import "${IMAGES[@]}" -c "${CLUSTER_NAME}"
echo "Images imported successfully."
