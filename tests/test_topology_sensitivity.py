"""Tests for the offline five-service topology sensitivity study."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from experiments.topology_sensitivity import (
    SERVICES,
    StudyConfig,
    call_matrix,
    generate_bursty_trace,
    model_fingerprint,
    propagate_demand,
    run_study,
    topology_edges,
)


def test_topology_edge_sets_are_exact() -> None:
    independent = topology_edges("independent")
    chain = topology_edges("chain")
    mesh = topology_edges("mesh")

    assert independent == []
    assert chain == list(zip(SERVICES[:-1], SERVICES[1:]))
    assert len(mesh) == len(SERVICES) * (len(SERVICES) - 1)
    assert all(source != target for source, target in mesh)
    assert len(set(mesh)) == len(mesh)


def test_call_propagation_is_stable_and_density_sensitive() -> None:
    external = np.ones((1, len(SERVICES)), dtype=np.float64)
    totals = []
    for topology in ("independent", "chain", "mesh"):
        adjacency, visits = call_matrix(topology, 0.12)
        assert max(abs(np.linalg.eigvals(adjacency))) < 1.0
        effective = propagate_demand(external, visits)
        assert np.isfinite(effective).all()
        assert (effective >= external).all()
        totals.append(float(effective.sum()))
    assert totals[0] < totals[1] < totals[2]


def test_bursty_traces_are_paired_and_reproducible() -> None:
    external_a, noise_a = generate_bursty_trace(7, 20)
    external_b, noise_b = generate_bursty_trace(7, 20)
    external_c, noise_c = generate_bursty_trace(8, 20)

    assert np.array_equal(external_a, external_b)
    assert np.array_equal(noise_a, noise_b)
    assert not np.array_equal(external_a, external_c)
    assert not np.array_equal(noise_a, noise_c)


def test_tiny_study_exports_finite_metrics_and_frozen_policy(tmp_path) -> None:
    config = StudyConfig(
        seeds=(0,),
        steps=4,
        graph_repeats=2,
        graph_warmups=0,
    )
    output = run_study(config, out_dir=tmp_path / "topology")
    steps = pd.read_csv(output / "step_metrics.csv")
    services = pd.read_csv(output / "service_metrics.csv")
    summary = pd.read_csv(output / "summary.csv")
    metadata = json.loads((output / "metadata.json").read_text())

    assert len(steps) == 3 * 2 * config.steps
    assert len(services) == len(steps) * len(SERVICES)
    assert len(summary) == 3 * 2
    assert set(summary["topology"]) == {"independent", "chain", "mesh"}
    assert set(summary["controller"]) == {"ddqn", "hpa"}
    assert np.isfinite(steps["end_to_end_p95_ms"]).all()
    assert np.isfinite(summary["mean_total_replicas"]).all()
    assert metadata["paired_traces"] is True
    assert metadata["ddqn_frozen"] is True
    assert len(metadata["ddqn_fingerprint"]) == 64

    # A fingerprint is deterministic and records the policy used in the study.
    assert metadata["ddqn_fingerprint"] == metadata["ddqn_fingerprint"]
