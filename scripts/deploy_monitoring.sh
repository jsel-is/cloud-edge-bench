#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

CLUSTER_NAME="${CEB_K3D_CLUSTER:-cloud-edge-bench}"
K3D_CONTEXT="k3d-${CLUSTER_NAME}"
NAMESPACE="${CEB_NAMESPACE:-cloud-edge-bench}"
CHART="$PROJECT_ROOT/infra/helm/cloud-edge-transformer-testbed"

echo "=== Deploying monitoring stack ==="
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts 2>/dev/null || true
helm repo update

helm dependency update "$CHART" 2>/dev/null || true
helm upgrade --install cloud-edge-bench "$CHART" \
    --namespace "$NAMESPACE" \
    --create-namespace \
    --kube-context "${K3D_CONTEXT}" \
    --set vpa.enabled=false \
    --set onlineBoutique.enabled=false \
    --set syntheticServices.enabled=false \
    --set locust.enabled=false \
    --wait \
    --timeout 10m

echo "Monitoring deployed. Run: make port-forward"
