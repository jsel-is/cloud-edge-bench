#!/usr/bin/env bash
# Install kwokctl if needed and run the isolated KWOK control-plane scale test.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

PY="${PROJECT_ROOT}/.venv/bin/python"
TOOLS_DIR="${PROJECT_ROOT}/.tools"
KWOKCTL="${CEB_KWOKCTL:-${TOOLS_DIR}/kwokctl}"
KWOK_VERSION="${CEB_KWOK_VERSION:-v0.7.0}"
COUNTS="${CEB_KWOK_COUNTS:-1,5,10,25,50,100}"
REPEATS="${CEB_KWOK_REPEATS:-20}"
OUT="${CEB_KWOK_OUT:-${PROJECT_ROOT}/storage/logs/suites/kwok_controller_scalability_$(date +%Y%m%d_%H%M%S)}"

install_kwokctl() {
  if [[ -x "${KWOKCTL}" ]]; then
    return 0
  fi
  if command -v kwokctl >/dev/null 2>&1; then
    KWOKCTL="$(command -v kwokctl)"
    return 0
  fi
  mkdir -p "${TOOLS_DIR}"
  local os arch url
  os="$(uname -s | tr '[:upper:]' '[:lower:]')"
  case "$(uname -m)" in
    x86_64|amd64) arch="amd64" ;;
    aarch64|arm64) arch="arm64" ;;
    *) echo "ERROR: unsupported architecture $(uname -m)" >&2; return 1 ;;
  esac
  url="https://github.com/kubernetes-sigs/kwok/releases/download/${KWOK_VERSION}/kwokctl-${os}-${arch}"
  echo "Downloading ${url}"
  curl -fsSL -o "${KWOKCTL}" "${url}"
  chmod +x "${KWOKCTL}"
}

main() {
  [[ -x "${PY}" ]] || { echo "ERROR: missing .venv" >&2; exit 1; }
  install_kwokctl
  export CEB_KWOKCTL="${KWOKCTL}"
  "${KWOKCTL}" --help >/dev/null
  PYTHONPATH="${PROJECT_ROOT}" "${PY}" "${PROJECT_ROOT}/experiments/kwok_controller_scalability.py" \
    --counts "${COUNTS}" \
    --repeats "${REPEATS}" \
    --out "${OUT}" \
    "$@"
  echo "${OUT}" > "${PROJECT_ROOT}/storage/logs/suites/latest_kwok_scalability.txt"
  ln -sfn "$(basename "${OUT}")" "${PROJECT_ROOT}/storage/logs/suites/latest_kwok_scalability"
  echo "KWOK scalability results: ${OUT}"
}

main "$@"
