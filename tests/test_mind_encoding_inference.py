from __future__ import annotations

from experiments.mind_encoding_inference_scalability import (
    complete_latency_telemetry,
    complete_latency_topology,
    latency_matrix_entries,
    run_benchmark,
    summarize,
)
import pandas as pd


def test_complete_latency_matrix_is_square() -> None:
    topology = complete_latency_topology(5)
    telemetry = complete_latency_telemetry(5, seed=1)

    assert len(topology.all_nodes) == 5
    assert len(topology.proximity_edges) == 20
    assert latency_matrix_entries(5) == 25
    assert len(telemetry["network_metrics"]) == 25
    assert telemetry["network_metrics"]["node-2->node-2:latency_ms"] == 0.0


def test_summary_matches_table_columns() -> None:
    raw = pd.DataFrame(
        [
            {
                "nodes": 5,
                "latency_matrix_size": 25,
                "encoding_ms": 1.0,
                "inference_ms": 0.2,
                "graph_ms": 0.4,
                "encoder_ms": 0.6,
                "graph_nodes": 6,
                "graph_edges": 21,
            },
            {
                "nodes": 5,
                "latency_matrix_size": 25,
                "encoding_ms": 3.0,
                "inference_ms": 0.4,
                "graph_ms": 1.0,
                "encoder_ms": 2.0,
                "graph_nodes": 6,
                "graph_edges": 21,
            },
        ]
    )
    summary = summarize(raw)
    assert list(summary["nodes"]) == [5]
    assert int(summary.iloc[0]["latency_matrix_size"]) == 25
    assert abs(float(summary.iloc[0]["encoding_ms_mean"]) - 2.0) < 1e-9
    assert abs(float(summary.iloc[0]["inference_ms_mean"]) - 0.3) < 1e-9


def test_tiny_encoding_inference_run(tmp_path) -> None:
    output = run_benchmark(
        node_counts=(3, 4),
        repeats=2,
        warmups=0,
        seed=7,
        out_dir=tmp_path / "mind-encode",
        require_checkpoint=False,
    )
    summary = pd.read_csv(output / "mind_encoding_inference_summary.csv")
    table = (output / "paper_table.txt").read_text(encoding="utf-8")

    assert set(summary["nodes"].astype(int)) == {3, 4}
    assert (summary["latency_matrix_size"] == summary["nodes"] ** 2).all()
    assert (summary["encoding_ms_mean"] >= 0).all()
    assert (summary["inference_ms_mean"] >= 0).all()
    assert "Latency Matrix (|V|^2)" in table
    assert "Encoding (ms)" in table
    assert "Inference Latency (ms)" in table
