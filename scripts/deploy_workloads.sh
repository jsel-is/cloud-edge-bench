#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# shellcheck source=scripts/helm_helpers.sh
source "${SCRIPT_DIR}/helm_helpers.sh"

CLUSTER_NAME="${CEB_K3D_CLUSTER:-cloud-edge-bench}"
K3D_CONTEXT="k3d-${CLUSTER_NAME}"
NAMESPACE="${CEB_NAMESPACE:-cloud-edge-bench}"
CHART="${PROJECT_ROOT}/infra/helm/cloud-edge-transformer-testbed"
HELM_TIMEOUT="${CEB_HELM_TIMEOUT:-25m}"

COMMON_HELM_ARGS=(
    --set vpa.enabled=false
    --set locust.enabled=false
    --set deathstarbench.enabled=false
    --set sockShop.enabled=false
    --set synthetic.enabled=false
)

recover_helm_release cloud-edge-bench "${NAMESPACE}" "${K3D_CONTEXT}"

echo ""
echo "=== Stage 1/2: Online Boutique ==="
helm_stage_upgrade cloud-edge-bench "${CHART}" "${NAMESPACE}" "${K3D_CONTEXT}" "${HELM_TIMEOUT}" \
    "${COMMON_HELM_ARGS[@]}" \
    --set onlineBoutique.enabled=true \
    --set teastore.enabled=false

echo ""
echo "=== Stage 2/2: TeaStore ==="
helm_stage_upgrade cloud-edge-bench "${CHART}" "${NAMESPACE}" "${K3D_CONTEXT}" "${HELM_TIMEOUT}" \
    "${COMMON_HELM_ARGS[@]}" \
    --reuse-values \
    --set teastore.enabled=true

wait_for_pods "${NAMESPACE}" "app=teastore-persistence" "600s" "${K3D_CONTEXT}"

echo ""
echo "=== Workloads deployed ==="
echo "  Online Boutique, TeaStore"
echo "Next: make port-forward"
