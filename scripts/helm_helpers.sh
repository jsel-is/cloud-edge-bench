#!/usr/bin/env bash
# Shared Helm recovery and staged upgrade helpers.
set -euo pipefail

recover_helm_release() {
    local release="${1:?release name required}"
    local namespace="${2:?namespace required}"
    local kube_context="${3:-}"

    local ctx_args=()
    local kubectl_ctx=()
    if [[ -n "${kube_context}" ]]; then
        ctx_args=(--kube-context "${kube_context}")
        kubectl_ctx=(--context "${kube_context}")
    fi

    local helm_status
    helm_status="$(helm status "${release}" -n "${namespace}" "${ctx_args[@]}" -o json 2>/dev/null \
        | python3 -c "import json,sys; print(json.load(sys.stdin).get('info',{}).get('status','unknown'))" \
        2>/dev/null || echo "unknown")"

    if [[ "${helm_status}" != "pending-upgrade" && "${helm_status}" != "pending-rollback" ]]; then
        return 0
    fi

    echo "Helm release '${release}' is stuck (${helm_status}). Attempting recovery..."

    local last_deployed
    last_deployed="$(helm history "${release}" -n "${namespace}" "${ctx_args[@]}" -o json 2>/dev/null \
        | python3 -c "
import json, sys
revs = json.load(sys.stdin)
deployed = [r['revision'] for r in revs if r.get('status') == 'deployed']
print(deployed[-1] if deployed else '')
" 2>/dev/null || echo "")"

    if [[ -n "${last_deployed}" ]]; then
        echo "Clearing stuck revisions after last deployed revision ${last_deployed}..."
    else
        echo "No deployed revision found; clearing stuck revision secrets..."
    fi

    local current_rev
    current_rev="$(helm status "${release}" -n "${namespace}" "${ctx_args[@]}" -o json 2>/dev/null \
        | python3 -c "import json,sys; print(json.load(sys.stdin).get('version',0))" \
        2>/dev/null || echo "0")"

    local start_rev=1
    if [[ -n "${last_deployed}" ]]; then
        start_rev=$((last_deployed + 1))
    fi

    local rev="${current_rev}"
    while [[ "${rev}" -ge "${start_rev}" && "${rev}" -gt 0 ]]; do
        local secret="sh.helm.release.v1.${release}.v${rev}"
        if kubectl get secret "${secret}" -n "${namespace}" "${kubectl_ctx[@]}" &>/dev/null; then
            kubectl delete secret "${secret}" -n "${namespace}" "${kubectl_ctx[@]}" --ignore-not-found
            echo "Deleted stuck revision secret ${secret}"
        fi
        rev=$((rev - 1))
    done

    helm_status="$(helm status "${release}" -n "${namespace}" "${ctx_args[@]}" -o json 2>/dev/null \
        | python3 -c "import json,sys; print(json.load(sys.stdin).get('info',{}).get('status','unknown'))" \
        2>/dev/null || echo "unknown")"
    echo "Helm release status after recovery: ${helm_status}"

    if [[ "${helm_status}" == "pending-upgrade" || "${helm_status}" == "pending-rollback" ]]; then
        echo "Warning: release still stuck after secret cleanup. Try: helm rollback ${release} ${last_deployed:-1} -n ${namespace} --force"
        return 1
    fi
}

helm_stage_upgrade() {
    local release="${1:?}"
    local chart="${2:?}"
    local namespace="${3:?}"
    local kube_context="${4:-}"
    local timeout="${5:-20m}"
    shift 5

    local ctx_args=()
    if [[ -n "${kube_context}" ]]; then
        ctx_args=(--kube-context "${kube_context}")
    fi

    recover_helm_release "${release}" "${namespace}" "${kube_context}"

    echo ">>> helm upgrade --install ${release} (${*})"
    echo "    (waiting up to ${timeout} for pods to become ready — Boutique + Prometheus can take several minutes)"
    helm upgrade --install "${release}" "${chart}" \
        --namespace "${namespace}" \
        "${ctx_args[@]}" \
        --atomic \
        --wait \
        --timeout "${timeout}" \
        "$@"
}

wait_for_pods() {
    local namespace="${1:?}"
    local selector="${2:?}"
    local timeout="${3:-600s}"
    local kube_context="${4:-}"

    local ctx_args=()
    if [[ -n "${kube_context}" ]]; then
        ctx_args=(--context "${kube_context}")
    fi

    kubectl wait --for=condition=ready pod \
        -n "${namespace}" \
        "${ctx_args[@]}" \
        -l "${selector}" \
        --timeout="${timeout}" 2>/dev/null || true
}
