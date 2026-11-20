"""Unit tests for MEMOIR core modules."""

from __future__ import annotations

import numpy as np

from papers.memoir.config import MemoirConfig
from papers.memoir.dreamer import (
    MAINTAIN_ACTION,
    DreamerController,
    RewardModel,
    TransitionModel,
    action_to_delta,
    apply_scaling_action,
    build_observation,
    delta_to_action,
)
from papers.memoir.guidance import StrategicGuidance
from papers.memoir.memory import OrchestrationMemory
from papers.memoir.quality import quality_score
from papers.memoir.reward import compute_reward
from papers.memoir.state import build_controller_state, build_memory_embedding


def test_quality_score_bounds() -> None:
    q = quality_score(violation_ratio=0.0, overprovision=0.0, delta_replicas=0.0)
    assert 0.0 <= q.z <= 1.0
    assert q.sla == 1.0


def test_guidance_clip() -> None:
    g = StrategicGuidance(imin=2, imax=4)
    assert g.clip_replicas(1) == 2
    assert g.clip_replicas(9) == 4
    assert g.clip_replicas(3) == 3


def test_guidance_from_dict_clips_and_normalizes_weights() -> None:
    g = StrategicGuidance.from_dict(
        {
            "imin": 2,
            "imax": 5,
            "omega_lat": 0.8,
            "omega_res": 0.8,
            "omega_stab": 0.7,
        }
    )
    weights = [g.omega_lat, g.omega_res, g.omega_stab]
    assert all(0.0 <= weight <= 1.0 for weight in weights)
    assert np.isclose(sum(weights), 1.0)


def test_action_delta_roundtrip() -> None:
    for d in (-1, 0, 1):
        assert action_to_delta(delta_to_action(d)) == d


def test_apply_scaling_action() -> None:
    assert apply_scaling_action(2, current_replicas=3, min_replicas=1, max_replicas=5) == 4
    assert apply_scaling_action(0, current_replicas=1, min_replicas=1, max_replicas=5) == 1
    assert apply_scaling_action(2, current_replicas=5, min_replicas=1, max_replicas=5) == 5
    assert apply_scaling_action(1, current_replicas=3, min_replicas=1, max_replicas=5) == 3


def test_build_observation() -> None:
    telemetry = np.arange(16, dtype=np.float32)
    guidance = np.asarray([1.0, 5.0, 0.7, 0.2, 0.1], dtype=np.float32)
    obs = build_observation(telemetry, guidance)
    assert obs.shape == (21,)
    assert np.allclose(obs[:16], telemetry)
    assert np.allclose(obs[16:], guidance)


def test_memory_retrieve(tmp_path) -> None:
    cfg = MemoirConfig(memory_dim=16, top_k=2, min_quality_retain=0.1)
    mem = OrchestrationMemory(cfg)
    for i in range(5):
        vec = np.zeros(16, dtype=np.float32)
        vec[0] = i / 5.0
        mem.add(vec, action=1, quality=0.5 + 0.1 * i, metadata={"i": i})
    query = np.zeros(16, dtype=np.float32)
    query[0] = 0.8
    hits = mem.retrieve(query, top_k=2)
    assert len(hits) == 2
    path = tmp_path / "memory.json"
    mem.save(path)
    mem2 = OrchestrationMemory(cfg)
    mem2.load(path)
    assert len(mem2) == len(mem)


def test_retrieval_ranking_quality_vs_similarity() -> None:
    """Quality-aware re-rank can prefer high-z over nearest-by-similarity."""
    base = dict(memory_dim=8, top_k=2, min_quality_retain=0.0, memory_capacity=16)
    sim_cfg = MemoirConfig(**base, retrieval_ranking="similarity")
    qual_cfg = MemoirConfig(**base, retrieval_ranking="quality_aware")
    sim_mem = OrchestrationMemory(sim_cfg)
    qual_mem = OrchestrationMemory(qual_cfg)

    # Near query but low quality
    near = np.zeros(8, dtype=np.float32)
    near[0] = 1.0
    # Farther query but high quality
    far = np.zeros(8, dtype=np.float32)
    far[0] = 0.6
    far[1] = 0.4
    filler = np.zeros(8, dtype=np.float32)
    filler[2] = 1.0
    for mem in (sim_mem, qual_mem):
        mem.add(near, action=1, quality=0.2, metadata={"tag": "near_low_z"})
        mem.add(far, action=1, quality=0.95, metadata={"tag": "mid_high_z"})
        mem.add(filler, action=0, quality=0.5, metadata={"tag": "other"})

    query = near.copy()
    sim_hits = sim_mem.retrieve(query, top_k=2)
    qual_hits = qual_mem.retrieve(query, top_k=2)
    assert [h.metadata["tag"] for h in sim_hits][0] == "near_low_z"
    assert [h.metadata["tag"] for h in qual_hits][0] == "mid_high_z"
    assert len(sim_hits) == len(qual_hits) == 2


def test_dreamer_act_and_train() -> None:
    ctrl = DreamerController(obs_dim=21, config=MemoirConfig(batch_size=8, train_every=1))
    obs = np.random.randn(21).astype(np.float32)
    a = ctrl.act(obs)
    assert a in (0, 1, 2)
    for _ in range(12):
        nxt = np.random.randn(21).astype(np.float32)
        ctrl.push(obs, a, 0.1, nxt)
        obs = nxt
        a = ctrl.act(obs)


def test_dreamer_actor_ce_targets_imagined_preferred_action() -> None:
    """Actor CE must use ā_t = argmax imagined return, not the replayed action."""
    import torch

    ctrl = DreamerController(
        obs_dim=21,
        config=MemoirConfig(
            batch_size=8,
            train_every=1,
            imagination_horizon=3,
            lambda_act=1.0,
            world_model_warmup=0,
        ),
    )
    obs = np.random.randn(21).astype(np.float32)
    # Fill replay with a fixed behavior action (0) unrelated to imagination preference
    for _ in range(16):
        nxt = np.random.randn(21).astype(np.float32)
        ctrl.push(obs, 0, float(np.random.rand()), nxt)
        obs = nxt

    stats = ctrl.train_step()
    assert "actor_loss" in stats
    assert "bar_a_match_replay" in stats
    assert stats["actor_updated"] == 1.0
    # Preferred action from imagination must be in {0,1,2}
    h = torch.zeros(4, ctrl.config.latent_dim, device=ctrl.device)
    bar_a = ctrl.preferred_action_from_imagination(h)
    assert bar_a.shape == (4,)
    assert set(bar_a.tolist()).issubset({0, 1, 2})


def test_sequence_replay_never_crosses_episode_boundaries() -> None:
    cfg = MemoirConfig(
        batch_size=1,
        sequence_length=3,
        burn_in_steps=1,
        train_every=1_000,
    )
    ctrl = DreamerController(obs_dim=21, config=cfg)
    ctrl.steps = 1
    obs = np.zeros(21, dtype=np.float32)
    for episode in range(2):
        ctrl.reset_latent()
        for step in range(4):
            nxt = np.full(21, episode * 10 + step + 1, dtype=np.float32)
            ctrl.push(obs, 1, 0.1, nxt, done=step == 3)
            obs = nxt

    starts = ctrl._valid_sequence_starts()
    assert starts == [0, 1, 4, 5]
    for sequence in ctrl._sample_sequences():
        assert len({item.episode_id for item in sequence}) == 1
        assert not any(item.done for item in sequence[:-1])


def test_reward_model_is_trained_on_transition_prior() -> None:
    import torch

    cfg = MemoirConfig(
        batch_size=1,
        sequence_length=4,
        burn_in_steps=1,
        multi_step_weights=(1.0,),
        world_model_warmup=10_000,
        train_every=1_000,
    )
    ctrl = DreamerController(obs_dim=21, config=cfg)
    ctrl.steps = 1
    obs = np.zeros(21, dtype=np.float32)
    for step in range(4):
        nxt = np.full(21, step + 1, dtype=np.float32)
        ctrl.push(obs, 1, 0.1, nxt, done=step == 3)
        obs = nxt

    priors: list[torch.Tensor] = []
    reward_inputs: list[torch.Tensor] = []
    transition_hook = ctrl.transition.register_forward_hook(
        lambda _m, _args, output: priors.append(output.detach().clone())
    )
    reward_hook = ctrl.reward_model.register_forward_pre_hook(
        lambda _m, args: reward_inputs.append(args[0].detach().clone())
    )
    stats = ctrl.train_step()
    transition_hook.remove()
    reward_hook.remove()

    assert stats["actor_updated"] == 0.0
    assert len(priors) == len(reward_inputs) > 0
    assert all(torch.allclose(a, b) for a, b in zip(priors, reward_inputs))


def test_actor_warmup_and_ema_target_update() -> None:
    import torch

    cfg = MemoirConfig(
        batch_size=1,
        sequence_length=3,
        burn_in_steps=1,
        world_model_warmup=5,
        train_every=1_000,
        target_ema_tau=0.5,
    )
    ctrl = DreamerController(obs_dim=21, config=cfg)
    ctrl.steps = 1
    obs = np.zeros(21, dtype=np.float32)
    for step in range(3):
        nxt = np.full(21, step + 1, dtype=np.float32)
        ctrl.push(obs, 1, 0.1, nxt)
        obs = nxt
    assert ctrl.train_step()["actor_updated"] == 0.0

    for step in range(2):
        nxt = np.full(21, step + 10, dtype=np.float32)
        ctrl.push(obs, 1, 0.1, nxt)
        obs = nxt
    assert ctrl.train_step()["actor_updated"] == 1.0

    target_before = next(ctrl.target_actor.parameters()).detach().clone()
    with torch.no_grad():
        next(ctrl.actor.parameters()).add_(1.0)
    source = next(ctrl.actor.parameters()).detach().clone()
    ctrl._ema_update_targets()
    target_after = next(ctrl.target_actor.parameters()).detach()
    assert torch.allclose(target_after, 0.5 * target_before + 0.5 * source)


def test_world_model_uses_spectral_norm() -> None:
    lip = TransitionModel(8, 16, lipschitz=True)
    plain = TransitionModel(8, 16, lipschitz=False)
    assert any(name.endswith("weight_orig") for name, _ in lip.named_parameters())
    assert all(not name.endswith("weight_orig") for name, _ in plain.named_parameters())
    assert any(
        name.endswith("weight_orig")
        for name, _ in RewardModel(8, 16, lipschitz=True).named_parameters()
    )


def test_decision_margin_keeps_maintain_when_advantage_small(monkeypatch) -> None:
    import torch

    ctrl = DreamerController(
        obs_dim=21,
        config=MemoirConfig(imagination_decision_margin=0.2, lipschitz_world_model=True),
    )
    h = torch.zeros(2, ctrl.config.latent_dim)

    def small_advantage(_h, **_kwargs):
        returns = torch.zeros(_h.size(0), 3)
        returns[:, MAINTAIN_ACTION] = 1.0
        returns[:, 2] = 1.1
        return returns

    monkeypatch.setattr(ctrl, "_imagined_action_returns", small_advantage)
    assert ctrl.preferred_action_from_imagination(h).tolist() == [
        MAINTAIN_ACTION,
        MAINTAIN_ACTION,
    ]

    def large_advantage(_h, **_kwargs):
        returns = torch.zeros(_h.size(0), 3)
        returns[:, MAINTAIN_ACTION] = 1.0
        returns[:, 2] = 1.5
        return returns

    monkeypatch.setattr(ctrl, "_imagined_action_returns", large_advantage)
    assert ctrl.preferred_action_from_imagination(h).tolist() == [2, 2]


def test_transition_local_lipschitz_is_bounded() -> None:
    lip = DreamerController(
        obs_dim=21,
        config=MemoirConfig(lipschitz_world_model=True, imagination_decision_margin=0.05),
    )
    plain = DreamerController(
        obs_dim=21,
        config=MemoirConfig(lipschitz_world_model=False),
    )
    lip_l = lip.estimate_transition_lipschitz(samples=64, epsilon=1e-2)
    plain_l = plain.estimate_transition_lipschitz(samples=64, epsilon=1e-2)
    assert lip_l < 3.0
    assert lip_l < plain_l


def test_load_plain_world_model_weights_into_lipschitz_heads(tmp_path) -> None:
    plain = DreamerController(
        obs_dim=21,
        config=MemoirConfig(lipschitz_world_model=False),
    )
    path = tmp_path / "plain.pt"
    plain.save(str(path))
    lip = DreamerController(
        obs_dim=21,
        config=MemoirConfig(lipschitz_world_model=True),
    )
    lip.load(str(path))
    assert lip.act(np.zeros(21, dtype=np.float32), explore=False) in (0, 1, 2)


def test_lipschitz_ablation_uses_shared_demand(tmp_path) -> None:
    from papers.memoir.lipschitz_ablation import build_demand_schedule, run_ablation

    names_a, traces_a = build_demand_schedule(
        episodes=2, steps=4, scenarios=("normal", "bursty_iot"), seed=3
    )
    names_b, traces_b = build_demand_schedule(
        episodes=2, steps=4, scenarios=("normal", "bursty_iot"), seed=3
    )
    assert names_a == names_b == ["normal", "bursty_iot"]
    assert traces_a == traces_b

    report = run_ablation(episodes=2, steps=6, seed=3, out_dir=tmp_path / "lip")
    assert set(report["variants"]) == {"unconstrained", "lipschitz"}
    assert report["shared_scenarios"] == ["normal", "bursty_iot"]
    for summary in report["variants"].values():
        assert summary["episodes"] == 2
        assert np.isfinite(summary["mean_p95_ms"])
        assert summary["total_replica_changes"] >= 0


def test_state_and_reward() -> None:
    observation = {
        "metadata": {
            "services": [
                {
                    "name": "frontend",
                    "cpu_pct": 80.0,
                    "memory_pct": 40.0,
                    "running_pods": 2,
                    "latency_ms": 250.0,
                }
            ],
            "nodes": [{"cpu_pct": 50.0, "memory_pct": 40.0}] * 6,
            "sla": {"p95_latency_ms": 250.0, "success_rate_pct": 98.0},
        }
    }
    g = StrategicGuidance(imin=1, imax=5, omega_lat=0.7)
    st = build_controller_state(observation, "frontend", g)
    assert st.shape[0] == 21
    emb = build_memory_embedding(observation, "frontend")
    assert emb.shape[0] == 32
    r = compute_reward(
        observation,
        1,
        replicas_before=2,
        replicas_after=3,
        guidance=g,
        target_service="frontend",
    )
    assert isinstance(r, float)
