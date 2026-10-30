"""MEMOIR: Memory-Informed Resource Orchestration for Multi-Timescale 6G Networks.

Hierarchical LLM-in-the-loop orchestration on Cloud-Edge Bench:
- Long horizon: LLM supervisory layer + orchestration memory (FAISS)
- Short horizon: Dreamer-inspired reactive controller with action Δi ∈ {-1, 0, +1}
"""

from papers.memoir.config import MemoirConfig
from papers.memoir.guidance import StrategicGuidance

__all__ = ["MemoirConfig", "StrategicGuidance"]
