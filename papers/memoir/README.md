"""
# MEMOIR on Cloud-Edge Bench

Implementation of **MEMOIR: Memory-Informed Resource Orchestration for Multi-Timescale 6G Networks**
(Selis et al.) integrated with this Kubernetes cloud–edge testbed.

## Architecture (paper → code)

| Paper component | Module | Role |
|-----------------|--------|------|
| Cognitive context \(C_t\) | `state.py` | Service/node features + anomaly narrative |
| Orchestration memory \(M_t\) + Top-K retrieval | `memory.py` | FAISS (or numpy) experience store |
| Quality score \(z_t\) (Eqs. 3–6) | `quality.py` | SLA / resource / stability scores |
| LLM supervisory layer | `llm_supervisor.py` | Emits \(g_t = (i_{min}, i_{max}, \omega_{lat}, \omega_{res}, \omega_{stab})\) |
| Short-horizon Dreamer controller | `dreamer.py` | Latent imagination, action \(\Delta i \in \{-1,0,+1\}\) |
| Reward (Eq. 11) | `reward.py` | \(\alpha S_{sla} + \beta S_{res} - \gamma \mathbb{I}(\Delta i \neq 0)\) |
| HTTP controller | `server.py` | `/act`, `/health` for the testbed GUI |

```
Telemetry → state/cognitive context
                │
                ├─► Orchestration Memory (retrieve Top-K)
                │
                └─► LLM Supervisor (every ~60s) → StrategicGuidance g_t
                                                    │
Telemetry + g_t ─► Dreamer short-horizon π(o_t, g_t) → scale_down|maintain|scale_up
                                                    │
                                         clip(i + Δi, i_min, i_max)
```

## Prerequisites

- Running Cloud-Edge Bench stack (`make gui`, port-forwards, workloads)
- Ollama with a model (default `qwen3:1.7b`) for the LLM layer
- Python deps: `torch`, `fastapi`, `httpx`, `numpy`, optional `faiss-cpu`

## Run

```bash
# Terminal A — MEMOIR agent (port 9005)
make memoir
# Or: CEB_MEMOIR_PORT=9005 .venv/bin/python -m papers.memoir.main
```

Then in the GUI **Controllers** tab:

1. Select **MEMOIR Dreamer Controller** (catalog id `memoir`, endpoint `http://localhost:9005/act`)
2. Connect → Start
3. Run experiments as usual

Environment variables:

| Variable | Default | Meaning |
|----------|---------|---------|
| `CEB_MEMOIR_PORT` | `9005` | Agent HTTP port |
| `CEB_LLM_BASE_URL` | `http://localhost:11434` | Ollama / SGLang |
| `CEB_LLM_MODEL` | `qwen3:1.7b` | LLM model name |
| `CEB_MEMOIR_LLM_INTERVAL` | `60` | Seconds between LLM planning calls |
| `CEB_MEMOIR_DATA` | `storage/logs/agents/memoir` | Checkpoints + memory |

## Design notes

- Optional **MEMOIR-MoP shadow mode** adds four planners, evidence routing,
  separate intervention memory and cost-aware arbitration without changing the
  returned Dreamer action. See [the implementation guide](intervention/README.md)
  for configuration, telemetry contracts and experimental limitations.
  An optional `CEB_MEMOIR_MOP_SELECTOR=decisions` uses the OpenAI Decisions API
  for asynchronous, memory-conditioned shadow choices. It keeps Qwen, Dreamer,
  and the predictor-based arbiter unchanged; see the same guide for setup.
  For a complete walkthrough with diagrams, planner rules, memory/data flow,
  examples and recorded experimental evidence, see the
  [detailed MoP workflow](../../docs/memoir_mop_workflow.md).

- The LLM is **not** in the 10s control loop; it refreshes guidance on a slow timer and on cold start.
- The reactive controller always executes locally (Dreamer latent imagination).
- Experiences with low \(z_t\) are not retained in memory (paper retention rule).
- If Ollama is down, a rule-based fallback still produces guidance so experiments can continue.

## Cite

Selis et al., *MEMOIR: Memory-Informed Resource Orchestration for Multi-Timescale 6G Networks*.
"""
