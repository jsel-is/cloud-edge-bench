"""Tests for feature engineering."""

from graph_builder.features import FeatureEngineer


def test_node_feature_processing() -> None:
    fe = FeatureEngineer(node_dim=32, edge_dim=16, service_dim=24)
    raw = {"cpu_utilization": 75.0, "memory_utilization": 50.0}
    features = fe.process_node_features(raw)
    assert len(features) == 32
    assert all(isinstance(f, float) for f in features)


def test_edge_feature_processing() -> None:
    fe = FeatureEngineer()
    raw = {"latency_ms": 20.0, "bandwidth_mbps": 500.0, "proximity": 0.85}
    features = fe.process_edge_features(raw)
    assert len(features) == 16


def test_batch_mask() -> None:
    fe = FeatureEngineer()
    mask = fe.create_batch_mask(10, 32)
    assert len(mask) == 32
    assert sum(mask) == 10


def test_global_aggregation() -> None:
    fe = FeatureEngineer()
    node_feats = [[0.5, 0.8], [0.3, 0.6]]
    edge_feats = [[0.1, 0.2]]
    global_feats = fe.aggregate_global_features(node_feats, edge_feats)
    assert len(global_feats) == 8
