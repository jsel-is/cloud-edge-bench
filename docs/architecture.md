# Cloud-edge Bench — Architecture

## Pipeline

```
Traffic (built-in HTTP generator) → k3d Cluster → Workloads → Prometheus
    → Graph Builder → Graph Transformer → Embedding API → External RL Agent
```

## Modules

| Module | Role |
|--------|------|
| `infra/` | k3d cluster, Helm chart, topology, netem, monitoring |
| `workloads/` | Online Boutique, DeathStarBench, TeaStore, Sock Shop, synthetic |
| `traffic/` | Built-in HTTP traffic generator, profiles (`workloads.yaml`), optional Locust |
| `chaos/` | Chaos Mesh controller and scenario definitions |
| `telemetry/` | Prometheus client, collectors, schemas |
| `graph_builder/` | Dynamic graph construction from telemetry |
| `encoder/` | Graph Transformer model, preprocessing, inference |
| `api/` | FastAPI REST endpoints and GUI |
| `experiments/` | Per-scenario YAML configs and runner |
| `storage/` | CSV experiment metrics, snapshots, embeddings, logs |

## Data Flow

1. **TelemetryCollector** queries Prometheus for node, network, app, and cluster metrics.
2. **GraphBuilder** constructs a heterogeneous graph (cloud/edge/service nodes + network/placement/dependency edges).
3. **GraphTransformerEncoder** compresses the variable-size graph into a 256-dim latent vector.
4. **ControllerManager** (`controllers/encoding.py`) feeds those embeddings to external RL agents each decision tick.
5. **StorageManager** persists telemetry, snapshots, and embeddings under `storage/`.
