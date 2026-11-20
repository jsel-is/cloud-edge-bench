"""Orchestration memory M_t with Top-K retrieval (MEMOIR Eqs. 2, 7)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from papers.memoir.config import MemoirConfig

try:
    import faiss  # type: ignore

    _HAS_FAISS = True
except ImportError:  # pragma: no cover
    faiss = None
    _HAS_FAISS = False


@dataclass
class MemoryItem:
    state: list[float]
    action: int
    quality: float
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryItem:
        return cls(
            state=[float(x) for x in data["state"]],
            action=int(data["action"]),
            quality=float(data["quality"]),
            metadata=dict(data.get("metadata") or {}),
        )


class OrchestrationMemory:
    """Vector memory of high-quality (x_τ, a_τ, z_τ) experiences."""

    def __init__(self, config: MemoirConfig | None = None) -> None:
        self.config = config or MemoirConfig()
        self.dim = int(self.config.memory_dim)
        self.items: list[MemoryItem] = []
        self._index = None
        self._vectors: np.ndarray | None = None
        if _HAS_FAISS:
            self._index = faiss.IndexFlatIP(self.dim)

    def __len__(self) -> int:
        return len(self.items)

    def _normalize(self, vec: np.ndarray) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float32).reshape(-1)
        if v.shape[0] < self.dim:
            v = np.pad(v, (0, self.dim - v.shape[0]))
        elif v.shape[0] > self.dim:
            v = v[: self.dim]
        norm = float(np.linalg.norm(v)) + 1e-8
        return (v / norm).astype(np.float32)

    def add(
        self,
        state: np.ndarray | list[float],
        action: int,
        quality: float,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Insert experience if quality is above retention threshold (Eq. 7 text)."""
        if quality < self.config.min_quality_retain:
            return False
        item = MemoryItem(
            state=self._normalize(np.asarray(state)).tolist(),
            action=int(action),
            quality=float(quality),
            metadata=metadata or {},
        )
        if len(self.items) >= self.config.memory_capacity:
            # Drop lowest-quality entry
            worst_idx = int(np.argmin([it.quality for it in self.items]))
            self.items.pop(worst_idx)
            self._rebuild_index()
        self.items.append(item)
        vec = np.asarray(item.state, dtype=np.float32).reshape(1, -1)
        if self._index is not None:
            self._index.add(vec)
        if self._vectors is None:
            self._vectors = vec
        else:
            self._vectors = np.vstack([self._vectors, vec])
        return True

    def _rebuild_index(self) -> None:
        if not self.items:
            self._vectors = None
            if _HAS_FAISS:
                self._index = faiss.IndexFlatIP(self.dim)
            return
        mat = np.asarray([it.state for it in self.items], dtype=np.float32)
        self._vectors = mat
        if _HAS_FAISS:
            self._index = faiss.IndexFlatIP(self.dim)
            self._index.add(mat)

    def retrieve(self, state: np.ndarray | list[float], top_k: int | None = None) -> list[MemoryItem]:
        """Top-K retrieval; ranking controlled by ``config.retrieval_ranking``.

        * ``quality_aware`` (default / Eq. 7): take a similarity shortlist of size
          ``2K``, then re-rank that shortlist by stored quality ``z``.
        * ``similarity``: return the Top-K by embedding similarity only.
        """
        if not self.items:
            return []
        k = min(top_k or self.config.top_k, len(self.items))
        ranking = str(getattr(self.config, "retrieval_ranking", "quality_aware")).lower()
        shortlist = k if ranking == "similarity" else min(len(self.items), k * 2)
        query = self._normalize(np.asarray(state)).reshape(1, -1)
        if self._index is not None and _HAS_FAISS:
            _scores, indices = self._index.search(query, shortlist)
            idxs = [int(i) for i in indices[0] if i >= 0]
        else:
            assert self._vectors is not None
            sims = (self._vectors @ query.T).reshape(-1)
            idxs = list(np.argsort(-sims)[:shortlist])
        candidates = [self.items[i] for i in idxs if 0 <= i < len(self.items)]
        if ranking != "similarity":
            candidates.sort(key=lambda it: it.quality, reverse=True)
        return candidates[:k]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"items": [it.to_dict() for it in self.items], "dim": self.dim}
        path.write_text(json.dumps(payload))

    def load(self, path: Path) -> None:
        if not path.exists():
            return
        payload = json.loads(path.read_text())
        self.dim = int(payload.get("dim", self.dim))
        self.items = [MemoryItem.from_dict(x) for x in payload.get("items", [])]
        self._rebuild_index()
