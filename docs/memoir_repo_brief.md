# MEMOIR — Repository Brief for External LLMs

Use this document to understand how **MEMOIR** is implemented and evaluated inside the `cloud-edge-bench` repo. Prefer this over guessing from file names.

---

## 1. What this repo is

`cloud-edge-bench` is a Kubernetes cloud–edge testbed (k3d) for autoscaling research. Workloads include Online Boutique, TeaStore, and optional synthetic services. Telemetry comes from Prometheus; experiments are driven through a GUI and controller HTTP agents.

**MEMOIR** is one controller in that stack: a hierarchical orchestrator with

1. long-horizon **LLM strategic guidance**,
2. **orchestration memory** (FAISS / numpy Top-K retrieval),
3. short-horizon **Dreamer-like** reactive scaling.

It is **not** the same as **MIND** (frozen Dueling DDQN on Graph Transformer embeddings) or the in-process **HPA-formula baseline**.

Paper framing: *MEMOIR: Memory-Informed Resource Orchestration for Multi-Timescale 6G Networks* (Selis et al.).

---

## 2. Hierarchy (paper → code)

```
Telemetry / observation from GUI-manager
        │
        ├─► Cognitive context C_t          (state.py)
        ├─► Memory retrieve Top-K          (memory.py)
        └─► LLM supervisor (~60s)          (llm_supervisor.py)
                    │
                    ▼
            StrategicGuidance g_t
            (imin, imax, ω_lat, ω_res, ω_stab)
                    │
Telemetry x_t + g_t ─► o_t = [x_t, g_t] (dim 21)
                    │
                    ▼
            DreamerController              (dreamer.py)
            imagines H=3 steps, chooses Δi ∈ {-1, 0, +1}
                    │
                    ▼
            clip(replicas + Δi, imin, imax)
                    │
                    ▼
            Quality z_t + reward r_t        (quality.py, reward.py)
            retain in memory if z_t ≥ threshold
```

Important design rule: the **LLM is not in the fast control loop**. Dreamer always acts locally. The LLM refreshes guidance on a timer (default 60s), asynchronously, with a rule-based **fallback** if Ollama is down.

---

## 3. Code map (`papers/memoir/`)

| File | Role |
|------|------|
| `config.py` | `MemoirConfig` — quality λs, reward α/β/γ, memory, Dreamer, Lipschitz, LLM, paths |
| `guidance.py` | `StrategicGuidance` dataclass + clip / normalize weights |
| `state.py` | Service/node features, cognitive context, memory embedding, controller state |
| `memory.py` | `OrchestrationMemory` — FAISS IndexFlatIP or numpy; quality retention |
| `quality.py` | \(z_t = \lambda_{sla}S_{sla}+\lambda_{res}S_{res}+\lambda_{stab}S_{stab}\) |
| `reward.py` | \(r = \alpha S_{sla}+\beta S_{res}-\gamma\mathbb{I}(\Delta i\neq 0)\) blended with ωs |
| `llm_supervisor.py` | Ollama HTTP call; JSON schema for g_t; async refresh + fallback |
| `dreamer.py` | RSSM-style repr/transition/reward + actor; imagination; Lipschitz option |
| `server.py` | FastAPI `/act`, `/health`, `/reset`; live logging |
| `main.py` | uvicorn entry (`make memoir`, port **9005**) |
| `live_logger.py` | Persist live steps / LLM guidance JSONL |
| `eval_runner.py` | Offline simulated eval vs HPA shadow |
| `ablation_runner.py` | Variants: `memoir` / `no_memory` / `rl_only` |
| `scalability_runner.py` | Offline CPU scalability (telemetry, graph, decision) |
| `lipschitz_ablation.py` | Lipschitz-on vs unconstrained Dreamer sim |
| `metrics_report.py` | Aggregate metrics helpers |
| `README.md` | Short human README |

Related outside this package:

- `controllers/catalog.py` — GUI catalog entry `memoir` → `http://localhost:9005/act`
- `controllers/adapters/hpa.py` — utilization-formula HPA baseline (not a native HPA CR)
- `external_agents/dqn/` — MIND Dueling DDQN (separate agent, often port 9002)
- `graph_builder/`, `encoder/` — Graph Transformer path used by MIND / live encoding; MEMOIR’s live obs is **21-d telemetry+guidance**, not the 256-d graph embedding
- `docs/figures/` — paper figures for MEMOIR ablations, guidance, live Oct2, scalability
- `storage/logs/agents/memoir/` — checkpoints, memory, eval/ablation/live run dirs

---

## 4. Observation and action

**Observation dim = 21** (see `server.py` / `state.py`):

- 4 service features: cpu, mem, replicas (normalized), pressure
- 6 node CPU + 6 node mem (padded)
- 5 guidance: `imin, imax, omega_lat, omega_res, omega_stab`

**Actions** (discrete):

| Index | Name | Δreplicas |
|------:|------|----------:|
| 0 | `scale_down` | −1 |
| 1 | `maintain` | 0 |
| 2 | `scale_up` | +1 |

Dreamer selects by maximizing imagined return \(G(h,a)\) over horizon `imagination_horizon=3`, with optional **Lipschitz** spectral-norm transition/reward and a maintain **decision margin** (`imagination_decision_margin=0.05`) for safer no-ops.

Replica bounds come from guidance (`imin`/`imax`), further clipped by the manager/safety layer (often 1–10 live).

---

## 5. How to run live MEMOIR

```bash
# Agent (default port 9005)
make memoir
# or: CEB_MEMOIR_PORT=9005 .venv/bin/python -m papers.memoir.main
```

GUI Controllers tab → **MEMOIR Dreamer Controller** → Connect → Start → run experiment scenarios.

| Env var | Default | Meaning |
|---------|---------|---------|
| `CEB_MEMOIR_PORT` | `9005` | HTTP port |
| `CEB_LLM_PROVIDER` | `ollama` | LLM backend |
| `CEB_LLM_BASE_URL` | `http://localhost:11434` | Ollama URL |
| `CEB_LLM_MODEL` | `qwen3:1.7b` | Model name |
| `CEB_MEMOIR_LLM_INTERVAL` | `60` | Guidance refresh period (s) |
| `CEB_MEMOIR_DATA` | `storage/logs/agents/memoir` | Checkpoint + memory dir |
| `CEB_MEMOIR_LIPSCHITZ` | (config default True) | Lipschitz world model |
| `CEB_MEMOIR_DECISION_MARGIN` | (config default 0.05) | Imagination maintain margin |

Do **not** kill an existing MEMOIR process on 9005 unless the user asks; other suites may depend on it.

---

## 6. Experiments that already exist

### 6.1 Live cluster

- Live logger under `storage/logs/agents/memoir/live*` and `live_cloud_overload_*`
- Summarized Oct 2 figures: `docs/figures/live_oct2/`
  - Guidance mix ≈ **711 LLM / 12 fallback**, 85 LLM updates
  - LLM guidance trajectory, guidance-source share, QoS / reward / overhead plots
- Dedicated LLM vs fallback reward plots:
  - `docs/figures/memoir_live_reward_llm_vs_fallback.*`
  - `docs/figures/memoir_reward_convergence_llm_vs_fallback.*`
- Guidance parameter trajectories: `docs/figures/memoir_guidance_params_*`

### 6.2 Offline simulation

| Runner | Purpose | Typical output |
|--------|---------|----------------|
| `eval_runner.py` | Full MEMOIR vs HPA shadow; logs `llm_guidance.jsonl` | `storage/logs/agents/memoir/eval_*` |
| `ablation_runner.py` | `memoir` (LLM+memory) vs `no_memory` (LLM only) vs `rl_only` (no LLM) | `ablation_*` dirs |
| `scalability_runner.py` | Telemetry / service-graph / decision CPU cost vs scale | `scalability_offline_*` |
| `lipschitz_ablation.py` | Lipschitz on vs off | `lipschitz_ablation_*` |
| Model compare dirs | Small qwen3 1.7b vs 4b evals | `model_compare_30ep_*` |

`make memoir-eval` wraps the offline eval runner.

### 6.3 Related but not MEMOIR-only

- **MIND vs HPA** managed-service density and CPU overhead: `experiments/mind_controller_scalability.py`, `scripts/run_mind_hpa_density_suite.sh`
- **KWOK** control-plane get→decide→scale for HPA / MIND / MEMOIR: `experiments/kwok_controller_scalability.py` → `storage/logs/suites/kwok_controller_scalability_*`
- **MIND encoding vs inference table** (latency matrix \|V\|²): `experiments/mind_encoding_inference_scalability.py`

When comparing controllers, language must stay honest:

- HPA in this repo is an **in-process utilization formula**, not a native Kubernetes HPA CR.
- Live N=5/N=10 “density” changes **managed service count**, not physical add-service density (Boutique graph stays deployed).
- KWOK measures **API + decision + scale** cost with fake kubelets; **no** real QoS / traffic.
- Offline scalability excludes network RTT and K8s actuation latency.

---

## 7. Baselines and siblings

| System | Role | Typical port / path |
|--------|------|---------------------|
| **MEMOIR** | Hierarchical LLM + memory + Dreamer | `:9005`, `papers/memoir/` |
| **MIND** | Frozen Dueling DDQN on 256-d graph embedding | `:9002`, `external_agents/dqn/` |
| **HPA-formula** | CPU/mem utilization replica formula | `controllers/adapters/hpa.py` (in-process) |

Live actuation goes through `controllers/manager.py` → safety → `KubernetesScalingExecutor`. MEMOIR’s `/act` returns an action; the manager applies replica patches.

---

## 8. Key hyperparameters (defaults)

From `MemoirConfig`:

- Quality: λ_sla=0.45, λ_res=0.35, λ_stab=0.20; retain if \(z_t \ge 0.35\)
- Reward: α=1.0, β=0.6, γ=0.25 (then blended with LLM ωs)
- Memory: dim=32, top_k=5, capacity=4096
- Dreamer: latent=64, hidden=128, horizon=3, γ=0.99, train_every=4
- Lipschitz world model: **on** by default; decision margin 0.05
- Default replica band before LLM: imin=1, imax=5 (live often widens via guidance / action_space)

Checkpoint + memory typically:

- `storage/logs/agents/memoir/checkpoint.pt`
- `storage/logs/agents/memoir/memory.json`

---

## 9. LLM contract

`LLMSupervisor` asks the model for **JSON only**:

```json
{
  "imin": <int >= 1>,
  "imax": <int >= imin>,
  "omega_lat": <float 0..1>,
  "omega_res": <float 0..1>,
  "omega_stab": <float 0..1>,
  "rationale": "<one short sentence>"
}
```

Weights are clipped and L1-normalized. Source field becomes `llm`, `fallback`, or `default`. The LLM never directly outputs `scale_up` / `scale_down`; Dreamer does.

Ablation meaning:

- **memoir** = LLM + memory + Dreamer
- **no_memory** = LLM + Dreamer (no retrieval / retention path)
- **rl_only** = Dreamer without LLM guidance refresh (fixed / default guidance)

---

## 10. Figures and prose assets

Primary figure directory: `docs/figures/`

Useful stems:

- `live_oct2/` — multi-hour live campaign summary
- `memoir_*llm_vs_fallback*` — LLM contribution plots
- `memoir_guidance_params_*` — imin/imax/ω trajectories
- `memoir_scalability_ieee*` — offline computational scalability
- `memoir_ablation_*`, `memoir_h3_qos_ablation*` — component ablations
- `system-model.png`, `microservice-dependency-graph.png`, `system-interaction-graph.png` — testbed / service graphs

Service dependency edges used by the live graph builder (Boutique) live in `graph_builder/topology.py` → `_service_dependencies()`.

---

## 11. Honest limitations (do not overclaim)

1. LLM guidance quality depends on Ollama availability and model size; fallback is rule-based, not “no controller”.
2. Live MEMOIR observation is **hand-crafted 21-d**, not the Graph Transformer 256-d embedding used by MIND.
3. Simulated evals use a compact dynamics model in `eval_runner.py`; they are not a substitute for closed-loop Boutique QoS.
4. Scalability runners measure **local compute**, not end-to-end user latency on larger physical clusters.
5. KWOK sweeps are control-plane overhead only.
6. Lipschitz continuity improves imagination smoothness / conservative maintain; short live ablations may be too thin to claim QoS wins.

---

## 12. Suggested reading order for another LLM

1. `papers/memoir/README.md`
2. This brief
3. `config.py` → `guidance.py` → `state.py` → `llm_supervisor.py` → `dreamer.py` → `server.py`
4. `ablation_runner.py` + `eval_runner.py` for experiment protocol
5. `docs/figures/live_oct2/summary.json` for one real live footprint
6. Only then dig into `controllers/manager.py` for how actions hit Kubernetes

---

## 13. One-sentence summary

**MEMOIR** is a multi-timescale autoscaler: an LLM infrequently sets replica bounds and objective weights, memory retrieves past high-quality episodes, and a local Dreamer-like policy chooses scale-down / maintain / scale-up every decision tick inside those bounds.
