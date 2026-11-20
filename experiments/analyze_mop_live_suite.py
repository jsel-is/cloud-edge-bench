"""Summarize measured live-suite artifacts without counterfactual claims."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path


def records(path):
    if not path.exists():
        return []
    result = []
    for line in path.read_text().splitlines():
        try:
            result.append(json.loads(line))
        except ValueError:
            continue  # tolerate a partial trailing append during progress checks
    return result


def summarize(root):
    summaries = []
    for directory in (root / name for name in ("steady", "bursty", "recovery")):
        if not (directory / "case.json").exists():
            continue
        case = json.loads((directory / "case.json").read_text())
        observations = records(directory / "verified/observations.jsonl")
        trials = records(directory / "verified/trials.jsonl")
        decisions = records(directory / "agent_data/mop/decisions.jsonl")
        live_path = directory / "live/live_step_metrics.csv"
        with live_path.open() if live_path.exists() else open("/dev/null") as stream:
            live = list(csv.DictReader(stream))
        actions_path = directory / "manager/logs/controllers/action_history.csv"
        with (
            actions_path.open()
            if actions_path.exists()
            else open("/dev/null") as stream
        ):
            actions = list(csv.DictReader(stream))
        p95 = [
            r["p95_latency_ms"]
            for r in observations
            if r.get("p95_latency_ms") is not None
        ]
        sla_windows = [
            r
            for r in observations
            if r.get("p95_latency_ms") is not None
            and r.get("sla_threshold_ms") is not None
        ]
        replicas = [
            d["desired_replicas"]
            for r in observations
            for d in r.get("deployments", [])
            if d["name"] == "frontend"
        ]
        planning = [d["total_mop_ms"] for d in decisions if "total_mop_ms" in d]
        changes = [
            r
            for r in actions
            if r["accepted"].lower() == "true"
            and r["old_replicas"] != r["new_replicas"]
        ]
        traffic = case.get("traffic", {})
        summary = {
            "case": directory.name,
            "status": case["status"],
            "requests": traffic.get("requests_total"),
            "failed_requests": traffic.get("requests_failed"),
            "observation_windows": len(observations),
            "valid_p95_windows": len(p95),
            "median_window_p95_ms": statistics.median(p95) if p95 else None,
            "max_window_p95_ms": max(p95) if p95 else None,
            "sla_violating_window_fraction": sum(
                r["p95_latency_ms"] > r["sla_threshold_ms"] for r in sla_windows
            )
            / len(sla_windows)
            if sla_windows
            else None,
            "sla_threshold_ms": sla_windows[0]["sla_threshold_ms"]
            if sla_windows
            else None,
            "min_frontend_replicas": min(replicas) if replicas else None,
            "max_frontend_replicas": max(replicas) if replicas else None,
            "decisions": len(actions),
            "accepted_replica_changes": len(changes),
            "action_counts": dict(Counter(r["action"] for r in actions)),
            "rejection_reasons": dict(
                Counter(
                    r["rejection_reason"]
                    for r in actions
                    if r["accepted"].lower() != "true"
                )
            ),
            "qualified_trials": sum(t["eligible_for_training"] for t in trials),
            "qualified_trial_actions": dict(
                Counter(
                    t["execution"]["action"]
                    for t in trials
                    if t["eligible_for_training"]
                )
            ),
            "excluded_trial_reasons": dict(
                Counter(reason for t in trials for reason in t["exclusion_reasons"])
            ),
            "shadow_decisions": sum("arbitration" in d for d in decisions),
            "shadow_recommendations": sum(
                d.get("arbitration", {}).get("status") == "recommended"
                for d in decisions
            ),
            "decisions_api_requests": sum(
                d.get("selection", {}).get("request_attempted", False)
                for d in decisions
            ),
            "decisions_shadow_recommendations": sum(
                d.get("selection", {}).get("status") == "shadow_recommended"
                for d in decisions
            ),
            "decisions_abstention_reasons": dict(
                Counter(
                    d["selection"]["reason"]
                    for d in decisions
                    if d.get("selection", {}).get("status") == "no_recommendation"
                )
            ),
            "median_decisions_api_ms": statistics.median(
                [
                    d["selection"]["api_elapsed_ms"]
                    for d in decisions
                    if d.get("selection", {}).get("api_elapsed_ms") is not None
                ]
            )
            if any(
                d.get("selection", {}).get("api_elapsed_ms") is not None
                for d in decisions
            )
            else None,
            "shadow_planner_counts": dict(
                Counter(p for d in decisions for p in d.get("selected_planners", []))
            ),
            "shadow_proposal_counts": dict(
                Counter(p["planner"] for d in decisions for p in d.get("proposals", []))
            ),
            "candidate_feasibility_counts": dict(
                Counter(
                    e["feasibility"]["status"]
                    for d in decisions
                    for e in d.get("arbitration", {}).get("evaluations", [])
                )
            ),
            "predictor_versions": dict(
                Counter(
                    d["predictor_version"]
                    for d in decisions
                    if "predictor_version" in d
                )
            ),
            "guidance_sources": dict(Counter(r.get("guidance_source") for r in live)),
            "median_shadow_compute_ms": statistics.median(planning)
            if planning
            else None,
            "final_replicas": case.get("final_frontend_replicas"),
            "restoration": case.get("restoration"),
        }
        summaries.append(summary)
    return summaries


def write_report(root, output):
    output.mkdir(parents=True, exist_ok=False)
    summaries = summarize(root)
    (output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    fields = [
        "case",
        "status",
        "requests",
        "failed_requests",
        "median_window_p95_ms",
        "max_window_p95_ms",
        "sla_violating_window_fraction",
        "accepted_replica_changes",
        "qualified_trials",
        "shadow_decisions",
        "shadow_recommendations",
        "decisions_api_requests",
        "decisions_shadow_recommendations",
        "median_decisions_api_ms",
        "median_shadow_compute_ms",
        "final_replicas",
    ]
    with (output / "summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
    lines = [
        "# Live MEMOIR + MoP shadow experiments",
        "",
        "Original Dreamer decisions were applied through the existing manager/safety/executor pipeline. MoP proposals were shadow-only. Only frontend replicas within 1–3 were permitted; CPU/memory allocations were unchanged.",
        "",
        "| Case | Requests | Failed | Median window P95 (ms) | SLA-violating windows | Applied replica changes | Qualified trials |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summaries:
        latency = (
            f"{r['median_window_p95_ms']:.2f}"
            if r["median_window_p95_ms"] is not None
            else "unavailable"
        )
        violation = (
            f"{100 * r['sla_violating_window_fraction']:.1f}%"
            if r["sla_violating_window_fraction"] is not None
            else "unavailable"
        )
        lines.append(
            f"| {r['case']} | {r['requests']} | {r['failed_requests']} | {latency} | {violation} | {r['accepted_replica_changes']} | {r['qualified_trials']} |"
        )
    lines += [
        "",
        "Latency values summarize overlapping 15-second measured request windows. Their median is not the P95 of all requests pooled across a run. SLA thresholds are read from the measurement records (200 ms in the default study configuration).",
        "",
        "These are bounded descriptive workload experiments, not a causal comparison of orchestration algorithms. No QoS or cost improvement is attributed to MoP. Predictor-based recommendations require a validated predictor; unavailable predictions continue to abstain.",
        "The optional Decisions selector is summarized separately in summary.json/CSV: these are unvalidated API judgments, never measured outcomes or SLA guarantees. The predictor-based arbiter remains unchanged.",
        "",
        "Detailed action counts, rejections, outcome exclusions and measured shadow compute time are in summary.json. Raw observations, execution acknowledgements, action CSVs and agent logs remain in each case directory. The suite's training_readiness/training_report.json records whether the collected replica data can train a model.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    plot(root, summaries, output)
    return summaries


def plot(root, summaries, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        len(summaries), 2, figsize=(11, 2.8 * len(summaries)), squeeze=False
    )
    for index, summary in enumerate(summaries):
        observations = records(root / summary["case"] / "verified/observations.jsonl")
        if not observations:
            continue
        start = observations[0]["observed_at"]
        valid = [r for r in observations if r.get("p95_latency_ms") is not None]
        ax = axes[index][0]
        ax.plot(
            [r["observed_at"] - start for r in valid],
            [r["p95_latency_ms"] for r in valid],
            lw=1.2,
        )
        if summary["sla_threshold_ms"] is not None:
            ax.axhline(
                summary["sla_threshold_ms"],
                color="red",
                ls="--",
                lw=0.8,
                label=f"SLA {summary['sla_threshold_ms']:g} ms",
            )
        ax.set(
            title=summary["case"] + ": measured 15 s window P95",
            ylabel="Latency (ms)",
            xlabel="Elapsed seconds",
        )
        ax.legend(fontsize=8)
        pairs = [
            (r["observed_at"] - start, d["desired_replicas"])
            for r in observations
            for d in r.get("deployments", [])
            if d["name"] == "frontend"
        ]
        ax = axes[index][1]
        ax.step([p[0] for p in pairs], [p[1] for p in pairs], where="post")
        ax.set(
            title="Actual frontend desired replicas",
            ylabel="Replicas",
            xlabel="Elapsed seconds",
            ylim=(0.8, 3.2),
            yticks=[1, 2, 3],
        )
    fig.tight_layout()
    fig.savefig(output / "live_timeseries.png", dpi=180)
    fig.savefig(output / "live_timeseries.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(write_report(args.suite, args.output), indent=2))


if __name__ == "__main__":
    main()
