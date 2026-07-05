#!/usr/bin/env bash
# Port-forward all Cloud-Edge Bench services for local testing.
# Press Ctrl+C to stop all forwards.
set -euo pipefail

NAMESPACE="${CEB_NAMESPACE:-cloud-edge-bench}"
CLUSTER_NAME="${CEB_K3D_CLUSTER:-cloud-edge-bench}"
KUBE_CONTEXT="${CEB_KUBE_CONTEXT:-k3d-${CLUSTER_NAME}}"

# Local ports (override via env)
PF_PROMETHEUS="${CEB_PF_PROMETHEUS:-9090}"
PF_FRONTEND="${CEB_PF_FRONTEND:-8880}"
PF_TEASTORE="${CEB_PF_TEASTORE:-8881}"
PF_STATE_ENCODER="${CEB_PF_STATE_ENCODER:-8082}"
PF_LOCUST="${CEB_PF_LOCUST:-8089}"
PF_GRAFANA="${CEB_PF_GRAFANA:-3000}"

PIDS=()

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Start kubectl port-forwards for Cloud-Edge Bench services.

Options:
  --prometheus-only   Forward Prometheus only (9090)
  --no-grafana        Skip Grafana forward
  --no-locust         Skip Locust forward
  --no-frontend       Skip Boutique frontend forward
  --no-encoder        Skip in-cluster state-encoder forward
  -h, --help          Show this help

Environment:
  CEB_NAMESPACE           Kubernetes namespace (default: cloud-edge-bench)
  CEB_KUBE_CONTEXT        kubectl context (default: k3d-cloud-edge-bench)
  CEB_PF_PROMETHEUS       Local Prometheus port (default: 9090)
  CEB_PF_FRONTEND         Local frontend port (default: 8880)
  CEB_PF_STATE_ENCODER    Local state-encoder port (default: 8082)
  CEB_PF_LOCUST           Local Locust port (default: 8089)
  CEB_PF_GRAFANA          Local Grafana port (default: 3000)

After starting, set for local API/GUI/experiments:
  export CEB_PROMETHEUS_URL=http://localhost:${PF_PROMETHEUS}
  export CEB_FRONTEND_PROBE_URL=http://localhost:${PF_FRONTEND}
  export CEB_TRAFFIC_MODE=local
  export CEB_TRAFFIC_BOUTIQUE_URL=http://localhost:${PF_FRONTEND}
  export CEB_TRAFFIC_TEASTORE_URL=http://localhost:${PF_TEASTORE}

Note: make api defaults to port 8081 (CEB_API_PORT); in-cluster encoder uses ${PF_STATE_ENCODER}.
EOF
}

cleanup() {
    echo ""
    echo "Stopping port-forwards..."
    for pid in "${PIDS[@]}"; do
        kill "${pid}" 2>/dev/null || true
    done
    wait 2>/dev/null || true
    echo "Done."
    exit 0
}

trap cleanup SIGINT SIGTERM

resolve_svc() {
    local pattern="$1"
    local fallback="$2"
    local name
    name=$(kubectl get svc -n "${NAMESPACE}" --context "${KUBE_CONTEXT}" \
        -o jsonpath='{range .items[*]}{.metadata.name}{"\n"}{end}' 2>/dev/null \
        | grep -i "${pattern}" | head -1 || true)
    echo "${name:-${fallback}}"
}

start_forward() {
    local label="$1"
    local svc="$2"
    local local_port="$3"
    local remote_port="$4"

    if ! kubectl get svc "${svc}" -n "${NAMESPACE}" --context "${KUBE_CONTEXT}" &>/dev/null; then
        echo "  [skip] ${label}: service '${svc}' not found"
        return
    fi

    kubectl port-forward "svc/${svc}" "${local_port}:${remote_port}" \
        -n "${NAMESPACE}" --context "${KUBE_CONTEXT}" &>/dev/null &
    PIDS+=($!)
    echo "  [ok]   ${label}: http://localhost:${local_port}  (svc/${svc}:${remote_port})"
}

DO_PROMETHEUS=true
DO_FRONTEND=true
DO_ENCODER=true
DO_LOCUST=true
DO_GRAFANA=true
PROMETHEUS_ONLY=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prometheus-only) PROMETHEUS_ONLY=true; DO_FRONTEND=false; DO_ENCODER=false; DO_LOCUST=false; DO_GRAFANA=false ;;
        --no-grafana) DO_GRAFANA=false ;;
        --no-locust) DO_LOCUST=false ;;
        --no-frontend) DO_FRONTEND=false ;;
        --no-encoder) DO_ENCODER=false ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1"; usage; exit 1 ;;
    esac
    shift
done

if ! kubectl config get-contexts "${KUBE_CONTEXT}" &>/dev/null; then
    echo "Error: kubectl context '${KUBE_CONTEXT}' not found."
    echo "Run: make deploy-local   or   kubectl config use-context ${KUBE_CONTEXT}"
    exit 1
fi

PROM_SVC=$(resolve_svc "prometheus" "cloud-edge-bench-kube-prometheus-prometheus")
GRAFANA_SVC=$(resolve_svc "grafana" "cloud-edge-bench-grafana")

echo "=== Cloud-Edge Bench Port Forwards ==="
echo "Context:   ${KUBE_CONTEXT}"
echo "Namespace: ${NAMESPACE}"
echo ""

start_forward "Prometheus" "${PROM_SVC}" "${PF_PROMETHEUS}" "9090"

if [[ "${PROMETHEUS_ONLY}" != "true" ]]; then
    [[ "${DO_FRONTEND}" == "true" ]] && start_forward "Boutique frontend" "frontend" "${PF_FRONTEND}" "8080"
    [[ "${DO_FRONTEND}" == "true" ]] && start_forward "TeaStore recommender" "teastore-recommender" "${PF_TEASTORE}" "8080"
    [[ "${DO_ENCODER}" == "true" ]] && start_forward "State encoder (in-cluster)" "state-encoder" "${PF_STATE_ENCODER}" "8080"
    [[ "${DO_LOCUST}" == "true" ]] && start_forward "Locust UI" "locust-master" "${PF_LOCUST}" "8089"
    [[ "${DO_GRAFANA}" == "true" ]] && start_forward "Grafana" "${GRAFANA_SVC}" "${PF_GRAFANA}" "80"
fi

echo ""
echo "Traffic URLs (GUI experiments send real HTTP load automatically):"
echo "  export CEB_TRAFFIC_MODE=local"
echo "  export CEB_TRAFFIC_BOUTIQUE_URL=http://localhost:${PF_FRONTEND}"
echo "  export CEB_TRAFFIC_TEASTORE_URL=http://localhost:${PF_TEASTORE}"
echo ""
echo "Prometheus URL for make api / make gui / experiments:"
echo "  export CEB_PROMETHEUS_URL=http://localhost:${PF_PROMETHEUS}"
echo ""
echo "Grafana login: admin / cloud-edge-admin"
echo "Press Ctrl+C to stop all port-forwards."
echo ""

wait
