#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

CLUSTER_NAME="${CEB_K3D_CLUSTER:-cloud-edge-bench}"
K3D_CONTEXT="k3d-${CLUSTER_NAME}"
IMAGE_TAG="${CEB_AGENT_IMAGE_TAG:-1.0.0}"
IMAGE="cloud-edge-bench/dqn-controller:${IMAGE_TAG}"
NAMESPACE="${CEB_NAMESPACE:-cloud-edge-bench}"

echo "=== Deploy External Dueling DDQN Controller ==="

if ! kubectl cluster-info --context "${K3D_CONTEXT}" >/dev/null 2>&1; then
    echo "Cluster ${K3D_CONTEXT} not reachable. Run: make deploy-local"
    exit 1
fi

echo "Building agent image ${IMAGE}..."
docker build -f Dockerfile.agent -t "${IMAGE}" .

if command -v k3d >/dev/null 2>&1 && k3d cluster list -o json | grep -q "\"name\":\"${CLUSTER_NAME}\""; then
    echo "Importing image into k3d cluster ${CLUSTER_NAME}..."
    k3d image import "${IMAGE}" -c "${CLUSTER_NAME}"
fi

kubectl apply -f "${PROJECT_ROOT}/infra/agent/dqn-controller.yaml" --context "${K3D_CONTEXT}"

kubectl rollout status deployment/dqn-controller -n "${NAMESPACE}" --context "${K3D_CONTEXT}" --timeout=180s

echo ""
echo "Dueling DDQN controller deployed."
echo "  In-cluster URL:  http://dqn-controller.${NAMESPACE}.svc.cluster.local:9002/act"
echo "  Health:          http://dqn-controller.${NAMESPACE}.svc.cluster.local:9002/health"
echo ""
echo "For local GUI (testbed on host), port-forward and use localhost:"
echo "  kubectl port-forward -n ${NAMESPACE} svc/dqn-controller 9002:9002 --context ${K3D_CONTEXT}"
echo "  Dashboard endpoint: http://localhost:9002/act"
