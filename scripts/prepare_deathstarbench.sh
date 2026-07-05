#!/usr/bin/env bash
# Clone DeathStarBench config and create Kubernetes ConfigMaps for the social network stack.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
DSB_CACHE="${PROJECT_ROOT}/.cache/DeathStarBench"
NAMESPACE="${CEB_NAMESPACE:-cloud-edge-bench}"
CLUSTER_NAME="${CEB_K3D_CLUSTER:-cloud-edge-bench}"
KUBE_CONTEXT="${CEB_KUBE_CONTEXT:-k3d-${CLUSTER_NAME}}"

SN_DIR="${DSB_CACHE}/socialNetwork"

if [[ ! -d "${SN_DIR}/config" ]]; then
    echo "=== Cloning DeathStarBench (shallow) ==="
    rm -rf "${DSB_CACHE}"
    git clone --depth 1 https://github.com/delimitrou/DeathStarBench.git "${DSB_CACHE}"
fi

if [[ ! -f "${SN_DIR}/config/service-config.json" ]]; then
    echo "Error: DeathStarBench config not found at ${SN_DIR}/config"
    exit 1
fi

if [[ ! -d "${SN_DIR}/gen-lua" ]]; then
    echo "Warning: gen-lua missing — nginx may fail until DeathStarBench is built locally."
fi

echo "=== Creating DeathStarBench ConfigMaps in ${NAMESPACE} ==="

kubectl create configmap dsb-service-config \
    --from-file="${SN_DIR}/config/" \
    -n "${NAMESPACE}" --context "${KUBE_CONTEXT}" \
    --dry-run=client -o yaml | kubectl apply --context "${KUBE_CONTEXT}" -f -

JAEGER_CONFIG="${PROJECT_ROOT}/infra/deathstarbench/jaeger-config.disabled.json"

kubectl create configmap dsb-nginx-conf \
    --from-file=nginx.conf="${SN_DIR}/nginx-web-server/conf/nginx.conf" \
    --from-file=jaeger-config.json="${JAEGER_CONFIG}" \
    -n "${NAMESPACE}" --context "${KUBE_CONTEXT}" \
    --dry-run=client -o yaml | kubectl apply --context "${KUBE_CONTEXT}" -f -

kubectl create configmap dsb-nginx-lua \
    --from-file="${SN_DIR}/nginx-web-server/lua-scripts/" \
    -n "${NAMESPACE}" --context "${KUBE_CONTEXT}" \
    --dry-run=client -o yaml | kubectl apply --context "${KUBE_CONTEXT}" -f -

kubectl create configmap dsb-nginx-pages \
    --from-file="${SN_DIR}/nginx-web-server/pages/" \
    -n "${NAMESPACE}" --context "${KUBE_CONTEXT}" \
    --dry-run=client -o yaml | kubectl apply --context "${KUBE_CONTEXT}" -f -

if [[ -d "${SN_DIR}/gen-lua" ]]; then
    kubectl create configmap dsb-gen-lua \
        --from-file="${SN_DIR}/gen-lua/" \
        -n "${NAMESPACE}" --context "${KUBE_CONTEXT}" \
        --dry-run=client -o yaml | kubectl apply --context "${KUBE_CONTEXT}" -f -
fi

if [[ -d "${SN_DIR}/docker/openresty-thrift/lua-thrift" ]]; then
    kubectl create configmap dsb-lua-thrift \
        --from-file="${SN_DIR}/docker/openresty-thrift/lua-thrift/" \
        -n "${NAMESPACE}" --context "${KUBE_CONTEXT}" \
        --dry-run=client -o yaml | kubectl apply --context "${KUBE_CONTEXT}" -f -
fi

echo "DeathStarBench ConfigMaps ready."
