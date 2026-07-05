"""Feature engineering for graph state representation."""

from __future__ import annotations

from collections import deque

import numpy as np

from common.logging import get_logger

logger = get_logger(__name__)


class FeatureEngineer:
    """Normalize, scale, and aggregate features for the encoder."""

    def __init__(
        self,
        node_dim: int = 32,
        edge_dim: int = 16,
        service_dim: int = 24,
        smoothing_alpha: float = 0.3,
        window_size: int = 12,
    ) -> None:
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.service_dim = service_dim
        self.smoothing_alpha = smoothing_alpha
        self.window_size = window_size
        self._history: dict[str, deque[float]] = {}
        self._running_stats: dict[str, dict[str, float]] = {}

    def process_node_features(self, raw: dict[str, float]) -> list[float]:
        """Process node features with normalization and padding."""
        values = self._normalize_dict(raw)
        values = self._temporal_smooth("node", values)
        values = self._handle_missing(values)
        return self._pad_or_truncate(values, self.node_dim)

    def process_edge_features(self, raw: dict[str, float]) -> list[float]:
        """Process edge features with normalization and padding."""
        values = self._normalize_dict(raw)
        values = self._temporal_smooth("edge", values)
        values = self._handle_missing(values)
        return self._pad_or_truncate(values, self.edge_dim)

    def process_service_features(self, raw: dict[str, float]) -> list[float]:
        """Process service features with normalization and padding."""
        values = self._normalize_dict(raw)
        values = self._temporal_smooth("service", values)
        values = self._handle_missing(values)
        return self._pad_or_truncate(values, self.service_dim)

    def aggregate_global_features(
        self,
        node_features: list[list[float]],
        edge_features: list[list[float]],
    ) -> list[float]:
        """Aggregate graph-level statistics."""
        if not node_features:
            return [0.0] * 8

        def _flat_stats(feats: list[list[float]]) -> tuple[float, float, float, float]:
            if not feats:
                return 0.0, 0.0, 0.0, 0.0
            max_dim = max(len(f) for f in feats)
            padded = [f + [0.0] * (max_dim - len(f)) for f in feats]
            arr = np.array(padded, dtype=np.float32)
            return float(np.mean(arr)), float(np.std(arr)), float(np.max(arr)), float(np.min(arr))

        n_mean, n_std, n_max, n_min = _flat_stats(node_features)
        e_mean, e_std, _, _ = _flat_stats(edge_features)

        return [
            n_mean,
            n_std,
            n_max,
            n_min,
            float(len(node_features)),
            float(len(edge_features)),
            e_mean,
            e_std,
        ]

    def create_batch_mask(self, num_nodes: int, max_nodes: int) -> list[bool]:
        """Create attention mask for variable-size graphs."""
        return [True] * num_nodes + [False] * (max_nodes - num_nodes)

    def _normalize_dict(self, raw: dict[str, float]) -> list[float]:
        """Min-max normalize feature values using running statistics."""
        normalized: list[float] = []
        for key, value in raw.items():
            stats = self._running_stats.setdefault(key, {"min": value, "max": value, "count": 0})
            stats["min"] = min(stats["min"], value)
            stats["max"] = max(stats["max"], value)
            stats["count"] += 1
            range_val = stats["max"] - stats["min"]
            if range_val > 1e-8:
                normalized.append((value - stats["min"]) / range_val)
            else:
                normalized.append(0.5)
        return normalized

    def _temporal_smooth(self, prefix: str, values: list[float]) -> list[float]:
        """Apply exponential moving average smoothing."""
        key = f"{prefix}:{'_'.join(str(v) for v in values[:3])}"
        history = self._history.setdefault(key, deque(maxlen=self.window_size))
        if history:
            smoothed = []
            for i, val in enumerate(values):
                prev = history[-1][i] if i < len(history[-1]) else val
                smoothed.append(self.smoothing_alpha * val + (1 - self.smoothing_alpha) * prev)
            history.append(smoothed)
            return smoothed
        history.append(values)
        return values

    def _handle_missing(self, values: list[float]) -> list[float]:
        """Replace NaN/Inf with zeros."""
        return [0.0 if not np.isfinite(v) else v for v in values]

    def _pad_or_truncate(self, values: list[float], target_dim: int) -> list[float]:
        """Pad with zeros or truncate to target dimension."""
        if len(values) >= target_dim:
            return values[:target_dim]
        return values + [0.0] * (target_dim - len(values))

    def reset(self) -> None:
        """Reset running statistics and history."""
        self._history.clear()
        self._running_stats.clear()
        logger.info("feature_engineer_reset")
