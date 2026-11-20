"""Conservative, action-conditioned replica predictor and gated offline training.

Uses verified observational baseline trials; this is not a causal-effect model.
CPU/memory interventions and unsupported/out-of-distribution contexts abstain.
No model artifact is produced when data or held-out validation is insufficient.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .outcomes import conditions_verified, deployment, measured_endpoint, ready
from .predictor import Prediction
from .schema import Intervention, InterventionState, number

FEATURES = (
    "p95_before_ms",
    "replicas_before",
    "cpu_request_millicores",
    "memory_request_mib",
    "cpu_usage_millicores",
    "memory_usage_mib",
    "endpoint_request_rate_rps",
)
KINDS = ("replica_down", "maintain", "replica_up")


def features(snapshot: dict, service: str) -> list[float] | None:
    endpoint = measured_endpoint(snapshot)
    svc = next((s for s in snapshot.get("services", []) if s["name"] == service), None)
    if endpoint is None or svc is None:
        return None
    values = [
        endpoint["p95_latency_ms"],
        svc.get("replicas"),
        svc.get("cpu_request_millicores"),
        svc.get("memory_request_mib"),
        svc.get("cpu_usage_millicores"),
        svc.get("memory_usage_mib"),
        endpoint["sample_count"] / (endpoint["window_end"] - endpoint["window_start"]),
    ]
    return (
        [float(v) for v in values]
        if all(number(v) is not None for v in values)
        else None
    )


def sample_from_trial(trial: dict) -> tuple[dict | None, str | None]:
    """Recheck proof contracts when importing; never trust an eligible flag alone."""
    try:
        if (
            trial.get("schema_version") != "memoir-replica-trial-v1"
            or trial.get("eligible_for_training") is not True
            or trial.get("shadow_recommendation") is not False
            or trial.get("exclusion_reasons")
            or trial.get("study_design") != "observational_baseline"
        ):
            return None, "unqualified_or_shadow_record"
        ack, before, after, proof = (
            trial[k] for k in ("execution", "before", "after", "verification")
        )
        if not conditions_verified(before, after):
            return None, "experiment_conditions_changed_or_unverified"
        if (
            ack["controller"] != "memoir"
            or ack["accepted"] is not True
            or ack["dry_run"] is not False
            or ack.get("decision_metadata", {}).get("error")
        ):
            return None, "unverified_execution"
        kind = {
            "scale_down": "replica_down",
            "maintain": "maintain",
            "scale_up": "replica_up",
        }.get(ack["action"])
        expected = {"replica_down": -1, "maintain": 0, "replica_up": 1}.get(kind)
        if (
            expected is None
            or ack["replicas_after"] - ack["replicas_before"] != expected
        ):
            return None, "action_count_mismatch"
        old, new = (
            deployment(before, ack["deployment_name"]),
            deployment(after, ack["deployment_name"]),
        )
        if (
            not ready(old, ack["replicas_before"])
            or not ready(new, ack["replicas_after"])
            or old["uid"] != new["uid"]
            or old.get("template_resources") != new.get("template_resources")
            or not old.get("template_fingerprint")
            or old["template_fingerprint"] != new.get("template_fingerprint")
        ):
            return None, "rollout_or_identity_not_verified"
        if expected:
            response = json.loads(ack["kubernetes_response"])
            if (
                response.get("deployment") != ack["deployment_name"]
                or response.get("replicas") != ack["replicas_after"]
            ):
                return None, "patch_ack_missing"
        start = proof["ready_since"] + proof["settle_seconds"]
        if (
            proof["settle_seconds"] < 0
            or not ack["timestamp"] <= proof["ready_since"] <= after["observed_at"]
        ):
            return None, "invalid_rollout_verification_time"
        if before.get("execution_queue_dropped", 0) or after.get(
            "execution_queue_dropped", 0
        ):
            return None, "execution_queue_incomplete"

        def other_deployments(snapshot):
            return {
                d["name"]: (
                    d.get("uid"),
                    d.get("desired_replicas"),
                    d.get("template_fingerprint"),
                )
                for d in snapshot.get("deployments", [])
                if d["name"] != ack["deployment_name"]
            }

        if other_deployments(before) != other_deployments(after):
            return None, "other_deployment_changed"
        m0, m1 = measured_endpoint(before), measured_endpoint(after, not_before=start)
        if (
            not m0
            or not m1
            or m0["window_end"] > ack["timestamp"]
            or m0["endpoint_service"] != m1["endpoint_service"]
            or m0.get("metric") != m1.get("metric")
            or m0.get("selector") != m1.get("selector")
            or m1["measurement_id"] != proof["measurement_id"]
            or not 0 <= ack["timestamp"] - before["observed_at"] <= 30
            or before.get("sla_threshold_ms") != after.get("sla_threshold_ms")
        ):
            return None, "measurement_window_not_verified"
        r0 = m0["sample_count"] / (m0["window_end"] - m0["window_start"])
        r1 = m1["sample_count"] / (m1["window_end"] - m1["window_start"])
        if abs(r1 - r0) / max(r0, 1e-6) > 0.2:
            return None, "workload_drift"
        vector = features(before, ack["service"])
        if vector is None or vector[1] != ack["replicas_before"]:
            return None, "missing_predictor_features"
        run = before.get("collection_run_id")
        if not run or not ack.get("execution_id") or not ack.get("experiment_id"):
            return None, "missing_run_or_execution_identity"
        return {
            "x": vector,
            "y": m1["p95_latency_ms"],
            "kind": kind,
            "service": ack["service"],
            "endpoint_service": m0["endpoint_service"],
            "group": f"{run}/{ack['experiment_id']}",
            "execution_id": ack["execution_id"],
            "start": m0["window_start"],
            "end": m1["window_end"],
            "sla_threshold_ms": before["sla_threshold_ms"],
            "measurement_contract": f"{m0['source']}|{m0.get('metric')}|{m0.get('selector')}",
        }, None
    except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError):
        return None, "malformed_verification_record"


@dataclass(frozen=True)
class TrainingPolicy:
    min_train: int = 120
    min_calibration: int = 60
    min_test: int = 60
    min_train_per_action: int = 20
    min_heldout_per_action: int = 5
    neighbors: int = 10
    alpha: float = 0.05
    max_normalized_distance: float = 2.0
    min_test_coverage: float = 0.9
    max_mae_fraction_of_sla: float = 0.2

    def __post_init__(self):
        if any(
            v < 1
            for v in (
                self.min_train,
                self.min_calibration,
                self.min_test,
                self.min_train_per_action,
                self.min_heldout_per_action,
                self.neighbors,
            )
        ):
            raise ValueError("Training counts and neighborhood size must be positive")
        if not 0 < self.alpha < 1 or not 0 < self.min_test_coverage <= 1:
            raise ValueError("Invalid calibration or coverage target")
        if (
            not math.isfinite(self.max_normalized_distance)
            or self.max_normalized_distance <= 0
            or not 0 < self.max_mae_fraction_of_sla < 1
        ):
            raise ValueError("Invalid support or error threshold")


def estimate_context(
    model: dict, x: list[float], cohort: tuple
) -> tuple[float, float] | None:
    train = [
        r
        for r in model["training_rows"]
        if (r["service"], r["endpoint_service"], r["kind"], r["measurement_contract"])
        == cohort
    ]
    neighbors = model["policy"]["neighbors"]
    if len(train) < neighbors:
        return None
    matrix = np.asarray([r["x"] for r in train], dtype=float)
    scale = np.asarray(model["feature_scale"])
    x = np.asarray(x)
    if np.any(x < matrix.min(axis=0) - 0.1 * scale) or np.any(
        x > matrix.max(axis=0) + 0.1 * scale
    ):
        return None
    distance = np.linalg.norm((matrix - x) / scale, axis=1) / math.sqrt(len(FEATURES))
    selected = np.argsort(distance)[:neighbors]
    if distance[selected[-1]] > model["policy"]["max_normalized_distance"]:
        return None
    mean = float(np.mean([train[int(i)]["y"] for i in selected]))
    return mean, float(distance[selected[-1]])


class ReplicaOutcomePredictor:
    def __init__(self, path: Path):
        raw = path.read_bytes()
        self.model = json.loads(raw)
        if (
            self.model.get("schema_version") != "memoir-replica-predictor-v1"
            or self.model.get("validation", {}).get("passed") is not True
            or self.model.get("feature_names") != list(FEATURES)
        ):
            raise ValueError(
                "Only compatible models passing held-out validation may be loaded"
            )
        self.version = "replica-knn-v1-" + hashlib.sha256(raw).hexdigest()[:12]
        self.trained = True

    def predict(
        self, state: InterventionState, intervention: Intervention
    ) -> Prediction:
        def unavailable(reason):
            return Prediction(reason=reason)

        if intervention.kind not in KINDS or (
            intervention.kind != "maintain" and intervention.magnitude != 1
        ):
            return unavailable("replica model does not support this intervention")
        if (
            state.observed_at is None
            or not 0 <= state.timestamp - state.observed_at <= 30
        ):
            return unavailable("fresh verified endpoint snapshot required")
        snapshot = {
            "services": [asdict(s) for s in state.services.values()],
            "observed_at": state.observed_at,
            "endpoint_measurement": state.endpoint_measurement,
        }
        vector = features(snapshot, intervention.service)
        if vector is None:
            return unavailable("verified predictor features missing")
        cohort = (
            intervention.service,
            state.endpoint_measurement["endpoint_service"],
            intervention.kind,
            f"{state.endpoint_measurement['source']}|{state.endpoint_measurement.get('metric')}|{state.endpoint_measurement.get('selector')}",
        )
        estimate = estimate_context(self.model, vector, cohort)
        key = json.dumps(cohort)
        if estimate is None or key not in self.model["calibration_upper_residual_ms"]:
            return unavailable(
                "no validated in-distribution support for service/action"
            )
        mean, _ = estimate
        upper = mean + self.model["calibration_upper_residual_ms"][key]
        return Prediction(
            True,
            mean,
            upper_p95_latency_ms=upper,
            predicted_at=state.timestamp,
            reason="held-out-calibrated observational replica estimate; not a causal guarantee",
        )


def read_trials(path: Path):
    """Import the unified collection CSV or the historical verified JSONL."""
    if path.suffix.lower() == ".csv":
        csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024 * 1024))
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("record_type") == "outcome" and row.get("trial_json"):
                    try:
                        yield json.loads(row["trial_json"])
                    except ValueError:
                        yield {}
    else:
        with path.open() as stream:
            for line in stream:
                try:
                    yield json.loads(line)
                except ValueError:
                    yield {}


def train(
    inputs: list[Path], output: Path, policy: TrainingPolicy | None = None
) -> dict:
    policy = policy or TrainingPolicy()
    output.mkdir(parents=True, exist_ok=False)
    paths = sorted(
        {
            p
            for entry in inputs
            for p in (entry.rglob("trials.jsonl") if entry.is_dir() else [entry])
            if p.is_file()
        }
    )
    rows, excluded, seen = [], Counter(), set()
    for path in paths:
        for trial in read_trials(path):
            row, reason = sample_from_trial(trial)
            if row is None:
                excluded[reason] += 1
            elif row["execution_id"] in seen:
                excluded["duplicate_execution_id"] += 1
            else:
                seen.add(row["execution_id"])
                rows.append(row)
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    ordered = sorted(groups, key=lambda group: min(r["start"] for r in groups[group]))
    report = {
        "status": "insufficient_data",
        "eligible_trials": len(rows),
        "independent_runs": len(groups),
        "excluded_records": dict(excluded),
        "action_counts": dict(Counter(r["kind"] for r in rows)),
        "policy": asdict(policy),
        "reasons": [],
        "model_written": False,
        "data_requirements": {
            "minimum_independent_runs": 3,
            "minimum_total_qualified_trials": policy.min_train
            + policy.min_calibration
            + policy.min_test,
            "required_action_kinds": list(KINDS),
        },
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
        },
        "interpretation": "observational action-conditioned prediction; no causal or QoS improvement claim",
    }

    def finish():
        (output / "training_report.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        return report

    if len(groups) < 3:
        report["reasons"].append("at_least_three_independent_collection_runs_required")
        return finish()
    # Preserve run boundaries and chronology; never randomly split overlapping windows.
    train_groups, calibration_groups, test_groups = (
        ordered[:-2],
        ordered[-2:-1],
        ordered[-1:],
    )
    parts = [
        [r for g in split for r in groups[g]]
        for split in (train_groups, calibration_groups, test_groups)
    ]
    minimums = (policy.min_train, policy.min_calibration, policy.min_test)
    for index, (part, minimum) in enumerate(zip(parts, minimums)):
        if len(part) < minimum:
            report["reasons"].append(f"split_{index}_requires_{minimum}_samples")
        for kind in KINDS:
            count = sum(r["kind"] == kind for r in part)
            need = (
                policy.min_train_per_action
                if index == 0
                else policy.min_heldout_per_action
            )
            if count < need:
                report["reasons"].append(
                    f"split_{index}_{kind}_requires_{need}_samples"
                )
    for before, after in zip(parts, parts[1:]):
        if (
            before
            and after
            and max(r["end"] for r in before) >= min(r["start"] for r in after)
        ):
            report["reasons"].append("measurement_windows_overlap_between_splits")
    report["split_sizes"] = list(map(len, parts))
    if report["reasons"]:
        return finish()
    training, calibration, test = parts
    matrix = np.asarray([r["x"] for r in training])
    scale = np.maximum(
        np.percentile(matrix, 75, axis=0) - np.percentile(matrix, 25, axis=0), 1.0
    )
    model = {
        "schema_version": "memoir-replica-predictor-v1",
        "feature_names": list(FEATURES),
        "feature_scale": scale.tolist(),
        "policy": asdict(policy),
        "training_rows": training,
        "calibration_upper_residual_ms": {},
        "validation": {"passed": False},
    }
    residuals = defaultdict(list)
    for row in calibration:
        cohort = (
            row["service"],
            row["endpoint_service"],
            row["kind"],
            row["measurement_contract"],
        )
        estimate = estimate_context(model, row["x"], cohort)
        if estimate:
            residuals[json.dumps(cohort)].append(max(0, row["y"] - estimate[0]))
    for cohort, values in residuals.items():
        if len(values) >= policy.min_heldout_per_action:
            rank = math.ceil((len(values) + 1) * (1 - policy.alpha))
            if rank <= len(values):
                model["calibration_upper_residual_ms"][cohort] = sorted(values)[
                    rank - 1
                ]
    errors, baseline_errors, covered = [], [], []
    supported_counts = Counter()
    for row in test:
        cohort = (
            row["service"],
            row["endpoint_service"],
            row["kind"],
            row["measurement_contract"],
        )
        estimate = estimate_context(model, row["x"], cohort)
        residual = model["calibration_upper_residual_ms"].get(json.dumps(cohort))
        if estimate is None or residual is None:
            continue
        errors.append(abs(row["y"] - estimate[0]))
        baseline_errors.append(abs(row["y"] - row["x"][0]))
        covered.append(row["y"] <= estimate[0] + residual)
        supported_counts[row["kind"]] += 1
    validation = {
        "supported_test_samples": len(errors),
        "test_samples": len(test),
        "mae_ms": float(np.mean(errors)) if errors else None,
        "persistence_baseline_mae_ms": float(np.mean(baseline_errors))
        if errors
        else None,
        "upper_bound_coverage": float(np.mean(covered)) if errors else None,
    }
    sla = min(r["sla_threshold_ms"] for r in rows)
    passed = bool(
        len(errors) >= policy.min_test
        and all(supported_counts[k] >= policy.min_heldout_per_action for k in KINDS)
        and validation["upper_bound_coverage"] >= policy.min_test_coverage
        and validation["mae_ms"] <= policy.max_mae_fraction_of_sla * sla
        and validation["mae_ms"] <= 0.95 * validation["persistence_baseline_mae_ms"]
    )
    validation["passed"] = passed
    model["validation"] = validation
    report.update(
        status="validated" if passed else "validation_failed", validation=validation
    )
    if passed:
        (output / "replica_model.json").write_text(
            json.dumps(model, allow_nan=False) + "\n"
        )
        report["model_written"] = True
    return finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(train(args.inputs, args.output), indent=2))


if __name__ == "__main__":
    main()
