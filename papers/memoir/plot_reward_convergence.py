"""Plot MEMOIR reward convergence with vs without LLM guidance.

Uses episode_metrics + step_metrics from a sim eval run. Episodes are split by
``guidance_source`` (``llm`` vs ``fallback``). Curves show a rolling-window
mean episode reward ± std across episodes in that window.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _load_episodes(root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    eps = list(csv.DictReader((root / "episode_metrics.csv").open()))
    episodes = np.array([int(r["episode"]) for r in eps])
    mean_reward = np.array([float(r["mean_reward"]) for r in eps])
    src = np.array([r["guidance_source"] for r in eps])

    step_rewards: dict[int, list[float]] = {int(e): [] for e in episodes}
    with (root / "step_metrics.csv").open() as f:
        for row in csv.DictReader(f):
            step_rewards[int(row["episode"])].append(float(row["reward"]))
    ep_std = np.array(
        [float(np.std(step_rewards[int(e)])) if step_rewards[int(e)] else 0.0 for e in episodes]
    )
    return episodes, mean_reward, src, ep_std


def rolling_stats(mask: np.ndarray, values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, means, stds = [], [], []
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        vals = values[lo : i + 1][mask[lo : i + 1]]
        if len(vals) < max(5, window // 10):
            continue
        xs.append(i)
        means.append(float(np.mean(vals)))
        stds.append(float(np.std(vals)))
    return np.asarray(xs), np.asarray(means), np.asarray(stds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("storage/logs/agents/memoir/eval_1000ep_20260915_203129"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    parser.add_argument("--window", type=int, default=50)
    args = parser.parse_args()

    episodes, mean_reward, src, ep_std = _load_episodes(args.run_dir)
    window = args.window
    mask_llm = src == "llm"
    mask_fb = src == "fallback"
    x_llm, m_llm, s_llm = rolling_stats(mask_llm, mean_reward, window)
    x_fb, m_fb, s_fb = rolling_stats(mask_fb, mean_reward, window)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)
    ax = axes[0]
    ax.plot(x_llm, m_llm, color="#1f4e79", lw=2.0, label="With LLM guidance")
    ax.fill_between(x_llm, m_llm - s_llm, m_llm + s_llm, color="#1f4e79", alpha=0.22, linewidth=0)
    ax.plot(x_fb, m_fb, color="#b85c38", lw=2.0, label="Without LLM (fallback)")
    ax.fill_between(x_fb, m_fb - s_fb, m_fb + s_fb, color="#b85c38", alpha=0.22, linewidth=0)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode mean reward")
    ax.set_title(f"Reward convergence (rolling {window}-ep mean ± std)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, len(episodes) - 1)

    ax = axes[1]
    x_llm_s, m_llm_s, _ = rolling_stats(mask_llm, ep_std, window)
    x_fb_s, m_fb_s, _ = rolling_stats(mask_fb, ep_std, window)
    ax.plot(x_llm_s, m_llm_s, color="#1f4e79", lw=2.0, label="With LLM guidance")
    ax.plot(x_fb_s, m_fb_s, color="#b85c38", lw=2.0, label="Without LLM (fallback)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Std of step reward (per episode)")
    ax.set_title(f"Within-episode reward variability (rolling {window})")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, len(episodes) - 1)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    stem = args.out_dir / "memoir_reward_convergence_llm_vs_fallback"
    fig.savefig(f"{stem}.png", dpi=300)
    fig.savefig(f"{stem}.pdf")

    fig2, ax = plt.subplots(figsize=(5.8, 3.6), constrained_layout=True)
    ax.plot(x_llm, m_llm, color="#1f4e79", lw=2.2, label="With LLM (Qwen3-4B)")
    ax.fill_between(x_llm, m_llm - s_llm, m_llm + s_llm, color="#1f4e79", alpha=0.25, linewidth=0)
    ax.plot(x_fb, m_fb, color="#b85c38", lw=2.2, label="Without LLM (fallback)")
    ax.fill_between(x_fb, m_fb - s_fb, m_fb + s_fb, color="#b85c38", alpha=0.25, linewidth=0)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Mean reward per episode")
    ax.set_title("MEMOIR reward convergence")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, len(episodes) - 1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    paper = args.out_dir / "memoir_reward_convergence_paper"
    fig2.savefig(f"{paper}.png", dpi=300)
    fig2.savefig(f"{paper}.pdf")
    print(f"wrote {stem}.png / .pdf and {paper}.png / .pdf")
    print(
        f"llm episodes={int(mask_llm.sum())} mean_reward={mean_reward[mask_llm].mean():.4f}; "
        f"fallback episodes={int(mask_fb.sum())} mean_reward={mean_reward[mask_fb].mean():.4f}"
    )


if __name__ == "__main__":
    main()
