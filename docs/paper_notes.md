# Paper Notes

## Research Context

Zero-Touch Elastic Cloud/Edge Networks using Transformer-based State Representation.

## Key Contributions

1. **Heterogeneous cloud-edge testbed** with real microservice benchmarks on k3d.
2. **Dynamic graph construction** from live Prometheus telemetry.
3. **Graph Transformer encoder** producing fixed-size latent embeddings for external RL agents (PPO/SAC/DQN).
4. **Reproducible experiment scenarios** with chaos engineering and traffic profiles.

## Embedding API

- `POST /encode` — encode current system state → 256-dim vector
- Controller loop (Dueling DDQN / external agents) builds observations each tick via the same Graph Transformer encoder (`controllers/encoding.py`), not the legacy 32-dim stub.
- `GET /state` — raw graph snapshot
- `GET /health` — service health
- `GET /vpa` — VPA recommendations (optional)

## Future Work

- Pre-trained encoder weights on historical experiment data
- Multi-agent RL integration
- Cross-benchmark generalization (DeathStarBench, TeaStore, Sock Shop)
