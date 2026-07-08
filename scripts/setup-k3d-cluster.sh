#!/usr/bin/env bash
# Create or attach to the k3d cloud-edge-bench cluster and switch kubectl context.
set -euo pipefail

CLUSTER_NAME="${CEB_K3D_CLUSTER:-cloud-edge-bench}"
K3D_CONTEXT="k3d-${CLUSTER_NAME}"
# 1 server (cloud) + N agents (edge) — matches config/topology.yaml edge node count
AGENT_COUNT="${CEB_K3D_AGENTS:-5}"
RECREATE="${CEB_K3D_RECREATE:-false}"

if ! command -v k3d &>/dev/null; then
    echo "k3d not found. Installing..."
    if command -v brew &>/dev/null; then
        brew install k3d
    else
        curl -s https://raw.githubusercontent.com/k3d-io/k3d/main/install.sh | bash
    fi
fi

if ! command -v docker &>/dev/null || ! docker info &>/dev/null; then
    echo "Error: Docker must be running to use k3d."
    exit 1
fi

cluster_exists() {
    k3d cluster list --no-headers 2>/dev/null | awk '{print $1}' | grep -qx "${CLUSTER_NAME}"
}

if cluster_exists; then
    if [[ "${RECREATE}" == "true" ]]; then
        echo "Deleting existing k3d cluster '${CLUSTER_NAME}'..."
        k3d cluster delete "${CLUSTER_NAME}"
    else
        echo "k3d cluster '${CLUSTER_NAME}' already exists — reusing it."
    fi
fi

if ! cluster_exists; then
    echo "Creating k3d cluster '${CLUSTER_NAME}' (1 server + ${AGENT_COUNT} agents)..."
    K3D_API_PORT="${CEB_K3D_API_PORT:-6550}"
    K3D_TIMEOUT="${CEB_K3D_TIMEOUT:-600s}"
    K3D_IMAGE="${CEB_K3D_IMAGE:-rancher/k3s:v1.32.5-k3s1}"

    K3D_ARGS=(
        --agents "${AGENT_COUNT}"
        --api-port "${K3D_API_PORT}"
        --image "${K3D_IMAGE}"
        --k3s-arg "--disable=traefik@server:0"
        --wait
        --timeout "${K3D_TIMEOUT}"
    )

    # Rootless Docker/Podman: kubelet needs user-namespace mode (see k3d.io advanced/podman).
    if docker info 2>/dev/null | grep -qi rootless; then
        echo "Rootless container runtime detected — enabling KubeletInUserNamespace."
        K3D_ARGS+=(
            --k3s-arg "--kubelet-arg=feature-gates=KubeletInUserNamespace=true@server:*"
            --k3s-arg "--kubelet-arg=feature-gates=KubeletInUserNamespace=true@agent:*"
            --k3s-arg "--kube-proxy-arg=conntrack-max-per-core=0@server:*"
            --k3s-arg "--kube-proxy-arg=conntrack-max-per-core=0@agent:*"
            --k3s-arg "--kubelet-arg=eviction-hard=nodefs.available<1%,imagefs.available<1%@server:*"
            --k3s-arg "--kubelet-arg=eviction-hard=nodefs.available<1%,imagefs.available<1%@agent:*"
            --k3s-arg "--kubelet-arg=eviction-soft=nodefs.available<1%,imagefs.available<1%@server:*"
            --k3s-arg "--kubelet-arg=eviction-soft=nodefs.available<1%,imagefs.available<1%@agent:*"
            --k3s-arg "--kubelet-arg=eviction-soft-grace-period=nodefs.available=0s,imagefs.available=0s@server:*"
            --k3s-arg "--kubelet-arg=eviction-soft-grace-period=nodefs.available=0s,imagefs.available=0s@agent:*"
        )
    fi

    k3d cluster create "${CLUSTER_NAME}" "${K3D_ARGS[@]}"
fi

echo "Switching kubectl context to ${K3D_CONTEXT}..."
kubectl config use-context "${K3D_CONTEXT}"

current_ctx="$(kubectl config current-context)"
if [[ "${current_ctx}" != "${K3D_CONTEXT}" ]]; then
    echo "Error: failed to switch context (current: ${current_ctx}, expected: ${K3D_CONTEXT})"
    exit 1
fi

echo "Active context: ${current_ctx}"
kubectl get nodes -o wide
