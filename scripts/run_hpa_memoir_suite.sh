#!/usr/bin/env bash
# Run bursty_iot → flash_crowd → multi_service_congestion → cloud_overload
# first under HPA, then under MEMOIR. Snapshot each experiment into a suite folder.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -f "${PROJECT_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${PROJECT_ROOT}/.env"
  set +a
fi

PY="${PROJECT_ROOT}/.venv/bin/python"
GUI_PORT="${CEB_GUI_PORT:-8501}"
AGENT_PORT="${CEB_MEMOIR_PORT:-9005}"
STAMP="$(date +%Y%m%d_%H%M%S)"
SUITE_DIR="${CEB_SUITE_DIR:-${PROJECT_ROOT}/storage/logs/suites/hpa_vs_memoir_${STAMP}}"
EXPERIMENTS=(bursty_iot flash_crowd multi_service_congestion cloud_overload)
export CEB_TRAFFIC_MODE="${CEB_TRAFFIC_MODE:-local}"
export CEB_TRAFFIC_BOUTIQUE_URL="${CEB_TRAFFIC_BOUTIQUE_URL:-http://localhost:8880}"
export CEB_TRAFFIC_TEASTORE_URL="${CEB_TRAFFIC_TEASTORE_URL:-http://localhost:8881}"
export CEB_AGENT_PORT="${AGENT_PORT}"

mkdir -p "${SUITE_DIR}"/{hpa,memoir} "${PROJECT_ROOT}/storage/logs/suites"
LOCK_FILE="${PROJECT_ROOT}/storage/logs/suites/hpa_vs_memoir.lock"
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "ERROR: another hpa_vs_memoir suite is already running (lock ${LOCK_FILE})" >&2
  exit 1
fi
echo $$ > "${PROJECT_ROOT}/storage/logs/suites/hpa_vs_memoir.pid"
echo "${SUITE_DIR}" > "${PROJECT_ROOT}/storage/logs/suites/latest_hpa_vs_memoir.txt"
ln -sfn "$(basename "${SUITE_DIR}")" "${PROJECT_ROOT}/storage/logs/suites/latest_hpa_vs_memoir"
LOG_FILE="${SUITE_DIR}/suite.log"

# shellcheck source=/dev/null
source "${SCRIPT_DIR}/agent_training_common.sh"

log() {
  local msg="[$(date -Iseconds)] $*"
  echo "${msg}" | tee -a "${LOG_FILE}"
}

gui_url() { echo "http://127.0.0.1:${GUI_PORT}"; }
agent_url() { echo "http://127.0.0.1:${AGENT_PORT}"; }

probe() {
  local code
  code="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 5 "$1" 2>/dev/null || true)"
  [[ "${code}" =~ ^[1-4][0-9][0-9]$ ]]
}

ensure_traffic() {
  if ! probe "http://127.0.0.1:8880/_healthz"; then
    log "Starting Boutique port-forward"
    kubectl --context "${CEB_KUBE_CONTEXT:-k3d-cloud-edge-bench}" -n "${CEB_NAMESPACE:-cloud-edge-bench}" \
      port-forward svc/frontend 8880:8080 >> "${SUITE_DIR}/port-forward.log" 2>&1 &
    echo $! >> "${SUITE_DIR}/pf.pids"
  fi
  if ! probe "http://127.0.0.1:8881/"; then
    log "Starting TeaStore port-forward"
    pkill -f 'port-forward svc/teastore-recommender 8881' 2>/dev/null || true
    sleep 1
    kubectl --context "${CEB_KUBE_CONTEXT:-k3d-cloud-edge-bench}" -n "${CEB_NAMESPACE:-cloud-edge-bench}" \
      port-forward svc/teastore-recommender 8881:8080 >> "${SUITE_DIR}/port-forward.log" 2>&1 &
    echo $! >> "${SUITE_DIR}/pf.pids"
  fi
  local deadline=$((SECONDS + 45))
  while (( SECONDS < deadline )); do
    if probe "http://127.0.0.1:8880/_healthz" && probe "http://127.0.0.1:8881/"; then
      log "Traffic endpoints ready"
      return 0
    fi
    sleep 2
  done
  log "WARN: TeaStore may be unhealthy; continuing (Boutique=$(probe http://127.0.0.1:8880/_healthz && echo up || echo down))"
}

ensure_gui() {
  if curl -sf --max-time 3 "$(gui_url)/api/controllers/catalog" >/dev/null; then
    return 0
  fi
  log "Starting GUI..."
  nohup make -C "${PROJECT_ROOT}" gui >> "${SUITE_DIR}/gui.log" 2>&1 &
  echo $! > "${SUITE_DIR}/gui.pid"
  local deadline=$((SECONDS + 90))
  while (( SECONDS < deadline )); do
    curl -sf --max-time 3 "$(gui_url)/api/controllers/catalog" >/dev/null && return 0
    sleep 2
  done
  log "ERROR: GUI not ready"; return 1
}

stop_controller() {
  curl -sf --max-time 10 -X POST "$(gui_url)/api/stop" >/dev/null 2>&1 || true
  curl -sf --max-time 10 -X POST "$(gui_url)/api/controllers/stop" >/dev/null 2>&1 || true
  sleep 2
}

start_hpa() {
  local base
  base="$(gui_url)/api/controllers"
  stop_controller
  log "Selecting HPA controller"
  curl -sf --max-time 10 -X POST "${base}/select" \
    -H "Content-Type: application/json" \
    -d '{"controller_id":"hpa"}' >/dev/null
  curl -sf --max-time 10 -X PUT "${base}/config/hpa" \
    -H "Content-Type: application/json" \
    -d '{"decision_interval_seconds":15,"min_replicas":1,"max_replicas":10,"cooldown_seconds":30,"target_cpu_util_pct":70,"observation_type":"raw"}' >/dev/null || true
  curl -sf --max-time 15 -X POST "${base}/connect?controller_id=hpa" >/dev/null || true
  curl -sf --max-time 10 -X POST "${base}/start" >/dev/null
  log "HPA started"
}

start_memoir_agent() {
  local run_dir="$1"
  mkdir -p "${run_dir}"
  export CEB_MEMOIR_LIVE_DIR="${run_dir}"
  export CEB_MEMOIR_DATA="${PROJECT_ROOT}/storage/logs/agents/memoir"
  if curl -sf --max-time 3 "$(agent_url)/health" >/dev/null; then
    local active
    active="$(curl -sf "$(agent_url)/health" | "${PY}" -c 'import json,sys; print(json.load(sys.stdin).get("live_dir",""))' || true)"
    if [[ "${active}" != "${run_dir}" ]]; then
      log "Restarting MEMOIR for isolated dir ${run_dir}"
      pkill -f 'python.*-m papers\.memoir\.main' 2>/dev/null || true
      sleep 2
    else
      log "MEMOIR already on ${run_dir}"
      return 0
    fi
  fi
  log "Starting MEMOIR → ${run_dir}"
  CEB_MEMOIR_PORT="${AGENT_PORT}" CEB_MEMOIR_LIVE_DIR="${run_dir}" CEB_MEMOIR_DATA="${CEB_MEMOIR_DATA}" \
    nohup "${PY}" -m papers.memoir.main >> "${run_dir}/agent.log" 2>&1 &
  echo $! > "${run_dir}/agent.pid"
  local deadline=$((SECONDS + 60))
  while (( SECONDS < deadline )); do
    curl -sf --max-time 3 "$(agent_url)/health" >/dev/null && return 0
    sleep 1
  done
  log "ERROR: MEMOIR failed"; return 1
}

start_memoir_controller() {
  local base endpoint
  base="$(gui_url)/api/controllers"
  endpoint="http://127.0.0.1:${AGENT_PORT}/act"
  stop_controller
  log "Selecting MEMOIR controller"
  curl -sf --max-time 10 -X PUT "${base}/config/memoir" \
    -H "Content-Type: application/json" \
    -d "{\"endpoint_url\":\"${endpoint}\",\"decision_interval_seconds\":5,\"timeout_ms\":3000,\"controller_name\":\"MEMOIR\",\"observation_type\":\"raw\",\"min_replicas\":1,\"max_replicas\":8,\"target_services\":[\"frontend\",\"productcatalogservice\",\"recommendationservice\",\"cartservice\",\"checkoutservice\",\"paymentservice\",\"shippingservice\",\"currencyservice\",\"emailservice\",\"adservice\",\"teastore-auth\",\"teastore-image\",\"teastore-persistence\",\"teastore-recommender\"]}" >/dev/null
  curl -sf --max-time 10 -X POST "${base}/select" \
    -H "Content-Type: application/json" \
    -d '{"controller_id":"memoir"}' >/dev/null
  curl -sf --max-time 15 -X POST "${base}/connect?controller_id=memoir" >/dev/null || true
  curl -sf --max-time 10 -X POST "${base}/start" >/dev/null
  log "MEMOIR controller started"
}

exp_duration() {
  local eid="$1"
  "${PY}" - <<PY
import yaml
from pathlib import Path
cfg = yaml.safe_load(Path("experiments/${eid}.yaml").read_text())
print(int((cfg.get("experiment") or cfg).get("duration_seconds") or 600))
PY
}

wait_for_job() {
  local job_id="$1"
  local timeout="$2"
  local deadline=$((SECONDS + timeout))
  while (( SECONDS < deadline )); do
    local status
    status="$(curl -sf --max-time 5 "$(gui_url)/api/jobs" | "${PY}" -c "
import json,sys
job_id=sys.argv[1]
data=json.load(sys.stdin)
jobs=data.get('jobs') or []
# jobs list may omit job_id; match via API shape
# Prefer explicit id field if present
found=None
for j in jobs:
    if j.get('job_id')==job_id or j.get('id')==job_id:
        found=j
        break
if found is None and jobs:
    # fall back: most recent matching running/completed for tracking
    for j in reversed(jobs):
        if j.get('job_id')==job_id:
            found=j; break
print((found or {}).get('status','missing'))
" "${job_id}" 2>/dev/null || echo missing)"
    case "${status}" in
      completed) return 0 ;;
      failed|stopped)
        log "WARN: job ${job_id} ended as ${status}"
        return 1
        ;;
      running|stopping) ;;
      *)
        # still starting
        ;;
    esac
    sleep 10
  done
  log "WARN: job ${job_id} timed out after ${timeout}s"
  return 1
}

run_one_experiment() {
  local eid="$1"
  local max_wait="$2"
  # Ensure idle before start (do NOT stop a healthy idle state)
  local idle_deadline=$((SECONDS + 60))
  while (( SECONDS < idle_deadline )); do
    local st
    st="$(curl -sf --max-time 5 "$(gui_url)/api/jobs" | experiment_job_status || echo unknown)"
    [[ "${st}" == "idle" ]] && break
    sleep 5
  done
  if [[ "$(curl -sf --max-time 5 "$(gui_url)/api/jobs" | experiment_job_status || echo unknown)" != "idle" ]]; then
    log "Stopping leftover experiment before ${eid}"
    curl -sf --max-time 10 -X POST "$(gui_url)/api/stop" >/dev/null 2>&1 || true
    sleep 5
  fi

  log "Starting experiment: ${eid}"
  local response job_id
  response="$(curl -sf --max-time 15 -X POST "$(gui_url)/api/run/${eid}" 2>/dev/null || true)"
  if [[ -z "${response}" ]]; then
    log "ERROR: failed to start ${eid}"
    return 1
  fi
  job_id="$("${PY}" -c 'import json,sys; print(json.load(sys.stdin).get("job_id",""))' <<<"${response}")"
  log "job_id=${job_id} response=${response}"
  if [[ -z "${job_id}" ]]; then
    return 1
  fi
  # Wait until this job is no longer running
  local deadline=$((SECONDS + max_wait))
  while (( SECONDS < deadline )); do
    local status progress
    read -r status progress < <(curl -sf --max-time 5 "$(gui_url)/api/jobs" | "${PY}" -c "
import json,sys
job_id=sys.argv[1]
data=json.load(sys.stdin)
for j in data.get('jobs') or []:
    if j.get('job_id')==job_id:
        print(j.get('status','?'), j.get('progress') if j.get('progress') is not None else '')
        break
else:
    print('missing','')
" "${job_id}")
    if [[ "${status}" == "completed" ]]; then
      log "Experiment finished: ${eid} (job ${job_id})"
      return 0
    fi
    if [[ "${status}" == "failed" || "${status}" == "stopped" ]]; then
      log "ERROR: ${eid} ${status}"
      return 1
    fi
    sleep 10
  done
  log "ERROR: ${eid} timed out — leaving job running status unchecked"
  return 1
}

mark_action_cursor() {
  local hist="${PROJECT_ROOT}/storage/logs/controllers/action_history.csv"
  if [[ -f "${hist}" ]]; then
    wc -l < "${hist}" | tr -d ' '
  else
    echo 0
  fi
}

snapshot_experiment() {
  local controller="$1"
  local eid="$2"
  local started_line="$3"
  local out="${SUITE_DIR}/${controller}/${eid}"
  local src="${PROJECT_ROOT}/storage/logs/experiments/${eid}"
  mkdir -p "${out}"
  if [[ -d "${src}" ]]; then
    rm -rf "${out}/experiment"
    cp -a "${src}" "${out}/experiment"
  fi
  # Slice action_history from cursor
  "${PY}" - <<PY
import csv
from pathlib import Path
hist = Path("${PROJECT_ROOT}/storage/logs/controllers/action_history.csv")
out = Path("${out}/action_history.csv")
start_line = int("${started_line}")  # 1-based including header count from wc -l before run
rows = []
if hist.exists():
    with hist.open(newline="", encoding="utf-8") as f:
        lines = f.readlines()
    # wc -l before run = total lines; new data starts at start_line (0-index start_line)
    # If file had N lines, next append is line N+1; skip first start_line lines
    body = lines[max(start_line, 1):]  # keep no header from slice; rewrite with header
    header = lines[0] if lines else ""
    ctrl = "${controller}".lower()
    eid = "${eid}"
    import io
    reader = csv.DictReader(io.StringIO(header + "".join(body)))
    fields = reader.fieldnames or []
    kept = []
    for row in reader:
        c = str(row.get("controller","")).lower()
        # HPA rows say hpa; MEMOIR may say memoir or external name
        if ctrl == "hpa" and c != "hpa":
            continue
        if ctrl == "memoir" and c not in {"memoir", "ppo", "external", ""}:
            # keep memoir-tagged; also keep if experiment matches during memoir phase
            if "memoir" not in c and row.get("experiment_id") != eid:
                continue
        if row.get("experiment_id") and row.get("experiment_id") != eid:
            continue
        kept.append(row)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(kept)
    print(f"action_rows={len(kept)}")
PY
  # Copy memoir live metrics filtered if present
  if [[ "${controller}" == "memoir" && -f "${SUITE_DIR}/memoir/live_step_metrics.csv" ]]; then
    "${PY}" - <<PY
import csv
from pathlib import Path
src = Path("${SUITE_DIR}/memoir/live_step_metrics.csv")
dst = Path("${out}/live_step_metrics.csv")
rows = [r for r in csv.DictReader(src.open()) if r.get("experiment_id") == "${eid}"]
if rows:
    with dst.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(f"memoir_steps={len(rows)}")
PY
  fi
  echo "{\"controller\":\"${controller}\",\"experiment_id\":\"${eid}\",\"finished_at\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" > "${out}/meta.json"
  log "Snapshot ${controller}/${eid} → ${out}"
}

run_phase() {
  local controller="$1"
  log "===== PHASE: ${controller} ====="
  ensure_traffic
  if [[ "${controller}" == "hpa" ]]; then
    start_hpa
  else
    start_memoir_agent "${SUITE_DIR}/memoir"
    # symlink live metrics into suite memoir root (agent writes here via CEB_MEMOIR_LIVE_DIR)
    start_memoir_controller
  fi
  sleep 20
  local eid duration cursor
  for eid in "${EXPERIMENTS[@]}"; do
    ensure_traffic
    duration="$(exp_duration "${eid}")"
    cursor="$(mark_action_cursor)"
    log "RUN ${controller}/${eid} duration=${duration}s action_cursor=${cursor}"
    echo "{\"event\":\"start\",\"controller\":\"${controller}\",\"experiment_id\":\"${eid}\",\"ts\":$(date +%s)}" >> "${SUITE_DIR}/schedule.jsonl"
    if ! run_one_experiment "${eid}" "$((duration + 240))"; then
      log "WARN: ${eid} did not complete cleanly — snapshotting anyway"
    fi
    # Validate roughly full duration
    "${PY}" - <<PY || log "WARN: ${eid} look short/empty"
import csv
from pathlib import Path
p = Path("storage/logs/experiments/${eid}/summary.csv")
assert p.exists(), "missing summary"
rows=list(csv.DictReader(p.open()))
assert rows, "empty summary"
dur=float(rows[-1].get("duration_seconds") or 0)
samples=float(rows[-1].get("samples_collected") or 0)
print(f"validate ${eid}: duration={dur:.1f}s samples={samples}")
if dur < 0.7 * ${duration}:
    raise SystemExit(f"short run {dur} < 0.7*${duration}")
PY
    snapshot_experiment "${controller}" "${eid}" "${cursor}"
    echo "{\"event\":\"end\",\"controller\":\"${controller}\",\"experiment_id\":\"${eid}\",\"ts\":$(date +%s)}" >> "${SUITE_DIR}/schedule.jsonl"
    log "Idle 60s between experiments"
    sleep 60
  done
}

build_table() {
  log "Building comparison table..."
  SUITE_DIR="${SUITE_DIR}" "${PY}" - <<'PY'
import csv, json, os, statistics
from pathlib import Path
from collections import Counter

suite = Path(os.environ["SUITE_DIR"])
exps = ["bursty_iot", "flash_crowd", "multi_service_congestion", "cloud_overload"]
controllers = ["hpa", "memoir"]

def f(x):
    try: return float(x)
    except Exception: return None

def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None

def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None

def pct(n, d):
    return (100.0 * n / d) if d else None

rows_out = []
for ctrl in controllers:
    for eid in exps:
        base = suite / ctrl / eid
        rec = {"controller": ctrl, "experiment_id": eid}
        # experiment latency / success
        lat_p = base / "experiment" / "latency.csv"
        sr_p = base / "experiment" / "success_rate.csv"
        sum_p = base / "experiment" / "summary.csv"
        if lat_p.exists():
            lrows = list(csv.DictReader(lat_p.open()))
            vals = [f(r.get("mean_ms")) for r in lrows]
            p95s = [f(r.get("p95_ms")) for r in lrows]
            rec["latency_mean_ms"] = mean(vals)
            rec["latency_median_ms"] = median(vals)
            rec["latency_max_ms"] = max([v for v in vals if v is not None], default=None)
            rec["p95_mean_ms"] = mean(p95s)
            rec["p95_median_ms"] = median(p95s)
            rec["latency_samples"] = len(lrows)
        if sr_p.exists():
            srows = list(csv.DictReader(sr_p.open()))
            succ = [f(r.get("success_pct")) for r in srows]
            rec["success_pct_mean"] = mean(succ)
            rec["sla_status_mode"] = Counter(r.get("sla_status") for r in srows).most_common(1)[0][0] if srows else None
        if sum_p.exists():
            s = list(csv.DictReader(sum_p.open()))
            if s:
                rec["duration_seconds"] = f(s[-1].get("duration_seconds"))
                rec["samples_collected"] = f(s[-1].get("samples_collected"))

        # controller actions
        ah = base / "action_history.csv"
        if ah.exists():
            arows = list(csv.DictReader(ah.open()))
            rec["controller_steps"] = len(arows)
            acts = Counter()
            ups = downs = maint = 0
            cpu = []
            rew = []
            for r in arows:
                a = (r.get("action") or "").lower()
                old, new = f(r.get("old_replicas")), f(r.get("new_replicas"))
                if a == "set_replicas" and old is not None and new is not None:
                    if new > old: ups += 1
                    elif new < old: downs += 1
                    else: maint += 1
                elif "up" in a: ups += 1
                elif "down" in a: downs += 1
                elif "maintain" in a: maint += 1
                acts[a] += 1
                if f(r.get("cluster_cpu_avg_pct")) is not None:
                    cpu.append(f(r.get("cluster_cpu_avg_pct")))
                if f(r.get("reward_preview")) is not None:
                    rew.append(f(r.get("reward_preview")))
            rec["scale_up"] = ups
            rec["scale_down"] = downs
            rec["maintain"] = maint
            rec["change_rate_pct"] = pct(ups + downs, len(arows)) if arows else None
            rec["cluster_cpu_mean"] = mean(cpu)
            rec["cluster_cpu_max"] = max(cpu) if cpu else None
            rec["reward_preview_mean"] = mean(rew)
            # HPA hard SLA proxy from action latency_ms is decision latency — skip

        # MEMOIR live steps
        ms = base / "live_step_metrics.csv"
        # also suite-level live file
        if not ms.exists() and ctrl == "memoir":
            src = suite / "memoir" / "live_step_metrics.csv"
            if src.exists():
                allr = [r for r in csv.DictReader(src.open()) if r.get("experiment_id") == eid]
                if allr:
                    ms.parent.mkdir(parents=True, exist_ok=True)
                    with ms.open("w", newline="") as fh:
                        w = csv.DictWriter(fh, fieldnames=allr[0].keys())
                        w.writeheader(); w.writerows(allr)
        if ms.exists():
            mrows = list(csv.DictReader(ms.open()))
            rec["memoir_steps"] = len(mrows)
            p95 = [f(r.get("p95_ms")) for r in mrows]
            rew = [f(r.get("reward")) for r in mrows]
            hard = sum(1 for r in mrows if (f(r.get("p95_ms")) or 0) > 200 or (f(r.get("success_pct")) or 100) < 95)
            soft = [f(r.get("sla_violation")) for r in mrows]
            acts = Counter(r.get("action") for r in mrows)
            rec["memoir_reward_mean"] = mean(rew)
            rec["memoir_p95_mean"] = mean(p95)
            rec["memoir_p95_median"] = median(p95)
            rec["memoir_step_sla_violation_pct"] = pct(hard, len(mrows))
            rec["sla_violation_soft_mean"] = mean(soft)
            rec["memoir_scale_up"] = acts.get("scale_up", 0)
            rec["memoir_scale_down"] = acts.get("scale_down", 0)
            rec["memoir_maintain"] = acts.get("maintain", 0)
            rec["guidance"] = dict(Counter(r.get("guidance_source") for r in mrows))
            if rec.get("scale_up") is None:
                rec["scale_up"] = rec["memoir_scale_up"]
                rec["scale_down"] = rec["memoir_scale_down"]
                rec["maintain"] = rec["memoir_maintain"]
                rec["change_rate_pct"] = pct(rec["memoir_scale_up"] + rec["memoir_scale_down"], len(mrows))

        # Fair SLA% for both: experiment latency sample mean/p95 > 200 ms
        if lat_p.exists():
            lrows = list(csv.DictReader(lat_p.open()))
            hard = sum(1 for r in lrows if (f(r.get("p95_ms")) or f(r.get("mean_ms")) or 0) > 200)
            rec["sla_violation_pct"] = pct(hard, len(lrows)) if lrows else None

        rows_out.append(rec)

# write csv
fields = [
    "controller","experiment_id","duration_seconds","latency_mean_ms","latency_median_ms","latency_max_ms",
    "p95_mean_ms","p95_median_ms","success_pct_mean","sla_violation_pct","sla_violation_soft_mean",
    "controller_steps","scale_up","scale_down","maintain","change_rate_pct",
    "cluster_cpu_mean","cluster_cpu_max","reward_preview_mean",
    "memoir_steps","memoir_reward_mean","memoir_p95_mean","memoir_p95_median",
    "memoir_scale_up","memoir_scale_down","memoir_maintain","latency_samples","samples_collected","sla_status_mode",
]
csv_path = suite / "comparison_table.csv"
with csv_path.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    for r in rows_out:
        w.writerow(r)

# markdown
def fmt(v, nd=1):
    if v is None: return "—"
    if isinstance(v, float): return f"{v:.{nd}f}"
    return str(v)

md = []
md.append("# HPA vs MEMOIR suite comparison\n")
md.append(f"Suite dir: `{suite}`\n")
md.append("| Controller | Experiment | Lat mean (ms) | Lat median | Lat max | SLA viol % | Steps | ↑ | ↓ | Maintain | Change % | CPU mean | Reward |\n")
md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
for r in rows_out:
    reward = r.get("memoir_reward_mean") if r["controller"]=="memoir" else r.get("reward_preview_mean")
    ups = r.get("memoir_scale_up") if r["controller"]=="memoir" and r.get("memoir_steps") else r.get("scale_up")
    downs = r.get("memoir_scale_down") if r["controller"]=="memoir" and r.get("memoir_steps") else r.get("scale_down")
    maint = r.get("memoir_maintain") if r["controller"]=="memoir" and r.get("memoir_steps") else r.get("maintain")
    steps = r.get("memoir_steps") or r.get("controller_steps")
    md.append(
        f"| {r['controller'].upper()} | {r['experiment_id']} | {fmt(r.get('latency_mean_ms'))} | {fmt(r.get('latency_median_ms'))} | {fmt(r.get('latency_max_ms'))} | {fmt(r.get('sla_violation_pct'))} | {fmt(steps,0)} | {fmt(ups,0)} | {fmt(downs,0)} | {fmt(maint,0)} | {fmt(r.get('change_rate_pct'))} | {fmt(r.get('cluster_cpu_mean'))} | {fmt(reward,3)} |\n"
    )

# side-by-side delta table
md.append("\n## Side-by-side (MEMOIR − HPA)\n")
md.append("| Experiment | Δ Lat mean (ms) | Δ SLA viol pp | Winner (lower latency) |\n")
md.append("|---|---:|---:|---|\n")
by = {(r["controller"], r["experiment_id"]): r for r in rows_out}
for eid in exps:
    h, m = by.get(("hpa", eid), {}), by.get(("memoir", eid), {})
    hl, ml = h.get("latency_mean_ms"), m.get("latency_mean_ms")
    hs, ms_ = h.get("sla_violation_pct"), m.get("sla_violation_pct")
    dlat = (ml - hl) if hl is not None and ml is not None else None
    dsla = (ms_ - hs) if hs is not None and ms_ is not None else None
    if hl is None or ml is None:
        winner = "—"
    else:
        winner = "MEMOIR" if ml < hl else ("HPA" if hl < ml else "tie")
    md.append(f"| {eid} | {fmt(dlat)} | {fmt(dsla)} | {winner} |\n")

(suite / "comparison_table.md").write_text("".join(md))
(suite / "comparison_table.json").write_text(json.dumps(rows_out, indent=2))
print("".join(md))
print(f"\nWrote {csv_path}")
PY
}

main() {
  cat > "${SUITE_DIR}/run_meta.json" <<EOF
{
  "suite": "hpa_then_memoir",
  "started_at_iso": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "experiments": $(printf '%s\n' "${EXPERIMENTS[@]}" | "${PY}" -c 'import json,sys; print(json.dumps([l.strip() for l in sys.stdin if l.strip()]))'),
  "suite_dir": "${SUITE_DIR}"
}
EOF
  log "Suite dir: ${SUITE_DIR}"
  ensure_gui
  ensure_traffic
  run_phase hpa
  run_phase memoir
  stop_controller || true
  build_table
  log "SUITE COMPLETE → ${SUITE_DIR}/comparison_table.md"
}

main "$@"
