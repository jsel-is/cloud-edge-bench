#!/usr/bin/env bash
# Capture / finalize an HPA experiment into storage/logs/agents/hpa/<run>/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HPA_ROOT="${ROOT}/storage/logs/agents/hpa"
CTRL_HISTORY="${ROOT}/storage/logs/controllers/action_history.csv"
EXP_ROOT="${ROOT}/storage/logs/experiments"

usage() {
  cat <<EOF
Usage:
  $0 start              Create a new HPA run folder and print its path
  $0 sync               Copy new HPA rows from action_history into latest run
  $0 finalize [exp_id]  Snapshot experiment CSVs into latest run and write summary
  $0 path               Print latest run directory
EOF
}

ensure_latest() {
  if [[ ! -e "${HPA_ROOT}/latest" && ! -f "${HPA_ROOT}/latest_run.txt" ]]; then
    echo "No HPA run folder. Run: $0 start" >&2
    exit 1
  fi
  if [[ -f "${HPA_ROOT}/latest_run.txt" ]]; then
    cat "${HPA_ROOT}/latest_run.txt"
  else
    readlink -f "${HPA_ROOT}/latest"
  fi
}

cmd_start() {
  local stamp run
  stamp="$(date +%Y%m%d_%H%M%S)"
  run="${HPA_ROOT}/live_${stamp}"
  mkdir -p "${run}/experiments"
  ln -sfn "live_${stamp}" "${HPA_ROOT}/latest"
  echo "${run}" > "${HPA_ROOT}/latest_run.txt"
  python3 - <<PY
import json, time
from pathlib import Path
run = Path("${run}")
meta = {
    "controller": "hpa",
    "started_at": time.time(),
    "started_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "run_dir": str(run),
}
(run / "run_meta.json").write_text(json.dumps(meta, indent=2))
print(run)
PY
}

cmd_sync() {
  local run
  run="$(ensure_latest)"
  python3 - <<PY
import csv
from pathlib import Path

src = Path("${CTRL_HISTORY}")
dst = Path("${run}") / "action_history.csv"
fields = None
if not src.exists():
    raise SystemExit("no controller action_history yet")

# Existing timestamps already captured
seen = set()
if dst.exists():
    with dst.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seen.add(row.get("timestamp", ""))
            fields = list(row.keys()) or fields

rows = []
with src.open(newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    fields = reader.fieldnames or fields
    for row in reader:
        if str(row.get("controller", "")).lower() != "hpa":
            continue
        if row.get("timestamp", "") in seen:
            continue
        rows.append(row)

if not rows:
    print(f"no new hpa rows -> {dst}")
else:
    write_header = not dst.exists()
    with dst.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerows(rows)
    print(f"appended {len(rows)} hpa rows -> {dst}")
PY
}

cmd_finalize() {
  local run exp_id
  run="$(ensure_latest)"
  exp_id="${1:-}"
  cmd_sync
  python3 - <<PY
import csv, json, shutil, time
from pathlib import Path
from collections import Counter

run = Path("${run}")
exp_root = Path("${EXP_ROOT}")
exp_id = "${exp_id}".strip()
dst_exp = run / "experiments"
dst_exp.mkdir(exist_ok=True)

# Snapshot experiment folders that appear in this run's actions, or the given id.
actions_path = run / "action_history.csv"
exps = set()
n = 0
actions = Counter()
services = Counter()
if actions_path.exists():
    with actions_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n += 1
            actions[row.get("action", "")] += 1
            services[row.get("service", "")] += 1
            if row.get("experiment_id"):
                exps.add(row["experiment_id"])
if exp_id:
    exps.add(exp_id)

copied = []
for eid in sorted(exps):
    src = exp_root / eid
    if not src.is_dir():
        continue
    out = dst_exp / eid
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out)
    copied.append(eid)

summary = {
    "finalized_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "run_dir": str(run),
    "hpa_action_rows": n,
    "actions": dict(actions),
    "services": dict(services),
    "experiments_copied": copied,
}
(run / "summary.json").write_text(json.dumps(summary, indent=2))
meta_path = run / "run_meta.json"
meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
meta.update(summary)
meta_path.write_text(json.dumps(meta, indent=2))
print(json.dumps(summary, indent=2))
PY
}

cmd_path() {
  ensure_latest
}

case "${1:-}" in
  start) cmd_start ;;
  sync) cmd_sync ;;
  finalize) shift || true; cmd_finalize "${1:-}" ;;
  path) cmd_path ;;
  *) usage; exit 1 ;;
esac
