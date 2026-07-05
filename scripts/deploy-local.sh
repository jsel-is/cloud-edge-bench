#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

CLUSTER_NAME="${CEB_K3D_CLUSTER:-cloud-edge-bench}"
K3D_CONTEXT="k3d-${CLUSTER_NAME}"
CHART="$PROJECT_ROOT/infra/helm/cloud-edge-transformer-testbed"

echo "=== Cloud-edge Bench: Local Deployment ==="

bash "$SCRIPT_DIR/bootstrap_cluster.sh"

if ! command -v helm &>/dev/null; then
    curl https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash
fi

helm repo add prometheus-community https://prometheus-community.github.io/helm-charts 2>/dev/null || true
helm repo add chaos-mesh https://charts.chaos-mesh.org 2>/dev/null || true
helm repo update

kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
kubectl rollout status deployment/metrics-server -n kube-system --timeout=120s 2>/dev/null || true
kubectl patch deployment metrics-server -n kube-system --type=json \
    -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]' \
    2>/dev/null || true

IMAGE_TAG="${CEB_IMAGE_TAG:-1.0.0}"
export CEB_IMAGE_TAG="${IMAGE_TAG}"
bash "$SCRIPT_DIR/build-synthetic-images.sh"
docker build -f Dockerfile.state-encoder -t "cloud-edge-bench/state-encoder:${IMAGE_TAG}" .
CEB_IMAGE_TAG="${IMAGE_TAG}" bash "$PROJECT_ROOT/infra/k3s/import-images.sh"

for node in $(kubectl get nodes --context "${K3D_CONTEXT}" -o jsonpath='{.items[*].metadata.name}'); do
    if [[ "${node}" == *"-server-"* ]]; then
        kubectl label node "${node}" node-role=cloud tier=cloud --overwrite --context "${K3D_CONTEXT}"
    elif [[ "${node}" == *"-agent-"* ]]; then
        kubectl label node "${node}" node-role=edge tier=edge --overwrite --context "${K3D_CONTEXT}"
    fi
done

helm dependency update "$CHART" 2>/dev/null || true

_install_helm() {
    helm upgrade --install cloud-edge-bench "$CHART" \
        --namespace cloud-edge-bench \
        --create-namespace \
        --kube-context "${K3D_CONTEXT}" \
        --set vpa.enabled=false \
        --set stateEncoder.image.tag="${IMAGE_TAG}" \
        --wait \
        --timeout 10m
}

if ! _install_helm; then
    echo ""
    echo "Helm upgrade failed (often a stale release after a partial deploy)."
    echo "Uninstalling and retrying clean install..."
    helm uninstall cloud-edge-bench -n cloud-edge-bench --kube-context "${K3D_CONTEXT}" 2>/dev/null || true
    kubectl delete namespace cloud-edge-bench --context "${K3D_CONTEXT}" --ignore-not-found --wait=false 2>/dev/null || true
    sleep 5
    _install_helm
fi

helm upgrade --install chaos-mesh chaos-mesh/chaos-mesh \
    --namespace chaos-mesh \
    --create-namespace \
    --kube-context "${K3D_CONTEXT}" \
    --set chaosDaemon.runtime=containerd \
    --set chaosDaemon.socketPath=/run/k3s/containerd/containerd.sock \
    --set dashboard.securityMode=false \
    --wait \
    --timeout 5m 2>/dev/null || echo "Chaos Mesh installation skipped"

echo ""
echo "=== Deployment Complete ==="
echo "API:         make api   (port 8081)"
echo "GUI:         make gui   (port 8501)"
echo "Port-fwd:    make port-forward"
