# Cloud-Edge Bench

**Research-grade cloud-edge orchestration testbed** for PhD research on *Zero-Touch Elastic Cloud/Edge Networks using Transformer-based State Representation*.

This platform simulates heterogeneous cloud-edge Kubernetes environments, collects real-time telemetry, constructs dynamic system graphs, and compresses them into fixed-size latent embeddings via a **Graph Transformer** — ready for external RL agents (PPO/SAC/DQN). **No RL algorithms are implemented here.**

---

## Architecture

```
cloud-edge-transformer-testbed/
├── infra/              # k3d, Helm, monitoring, netem, topology
├── workloads/          # online-boutique, teastore, synthetic
├── traffic/            # HTTP traffic profiles + built-in generator (optional Locust)
├── chaos/              # chaos-mesh controller, scenarios
├── telemetry/          # prometheus client, collectors, schemas
├── graph_builder/      # topology, features, graph snapshots, exporter
├── encoder/            # model, dataset, preprocessing, inference
├── api/                # FastAPI REST + GUI
├── experiments/        # per-scenario YAML configs + runner
├── storage/            # CSV metrics, snapshots, embeddings, logs
├── scripts/            # bootstrap, deploy, run, cleanup
└── docs/               # architecture, deployment, experiments, paper notes
```

## Prerequisites

- Docker, k3d, kubectl, Helm 3
- Python 3.11+
- Node.js / npm (for GUI build)

---

## Full Stack Deployment

### 1. One-time setup

```bash
make install
make gui-build
```

### 2. Deploy cluster and workloads

```bash
# k3d cluster + Helm chart + metrics-server + Chaos Mesh + state-encoder image
make deploy-local

# Boutique + TeaStore benchmark workloads
make deploy-workloads
```

`deploy-workloads` runs in **two stages** (Boutique → TeaStore) with Helm `--atomic` rollback on failure. Allow **15+ minutes** on first run (image pulls). Override timeout: `CEB_HELM_TIMEOUT=30m make deploy-workloads`.

If a previous upgrade left Helm stuck (`pending-upgrade`), the script auto-recovers; you can also run `helm rollback cloud-edge-bench -n cloud-edge-bench`.

Optional — deploy the Dueling DDQN agent **inside** the cluster:

```bash
make deploy-agent
```

If `make deploy-local` fails with a Helm error, reset and retry:

```bash
helm uninstall cloud-edge-bench -n cloud-edge-bench
kubectl delete namespace cloud-edge-bench
make deploy-local
```

### 3. Port-forwards (keep this terminal open)

```bash
make port-forward
```

Forwards Prometheus `:9090`, Boutique `:8880`, TeaStore `:8881`, and more.

Start port-forwards **before** using the GUI (otherwise workloads show 0 pods and latency stays unavailable).

### 4. Environment variables

Set these in each terminal that runs the GUI, experiments, or controllers:

```bash
export CEB_PROMETHEUS_URL=http://localhost:9090
export CEB_TRAFFIC_MODE=local
export CEB_TRAFFIC_BOUTIQUE_URL=http://localhost:8880
export CEB_TRAFFIC_TEASTORE_URL=http://localhost:8881
```

### 5. Run the application

```bash
# Terminal A — dashboard (required)
make gui          # http://localhost:8501

# Terminal B — external RL agent (optional)
make agent        # http://localhost:9002

# Terminal C — standalone research API (optional)
make api          # http://localhost:8081
```

**You do not need `make api` for normal GUI use.** The dashboard (`make gui` on port 8501) is self-contained: experiments, controllers, WebSocket updates, and Graph Transformer observations all run inside it. Only start `make api` if you want direct REST access to `/encode`, `/state`, `/health`, and `/vpa` on port 8081 (curl, scripts, external tools).

| Command | Port | Required? | Purpose |
|---------|------|-----------|---------|
| `make gui` | 8501 | **Yes** (for dashboard) | GUI + experiments + controllers + WebSocket |
| `make agent` | 9002 | No | External Dueling DDQN training |
| `make api` | 8081 | No | Standalone embedding/state REST API |

Dev mode with hot reload:

```bash
make gui-dev     # Vite dev server at http://localhost:5173
```

### 6. Tests

```bash
# Full Python test suite
make test

# Lint (optional)
make lint

# Frontend build check
cd frontend && npm run build
```

### 7. Run experiments

From the GUI (**Experiments** tab → **Run**), or from the CLI:

```bash
python scripts/run_experiment.py --list
python scripts/run_experiment.py -e normal
python scripts/run_experiment.py -e node_failure   # uses Chaos Mesh
python scripts/run_experiment.py -e disaster
```

**Real HTTP traffic:** clicking **Run** in the GUI (or running the CLI above) automatically sends load to each scenario's microservices.

Experiments **with** Chaos Mesh: `node_failure`, `edge_overload`, `cloud_overload`, `network_degradation`, `disaster`.

Experiments **without** chaos: `normal`, `flash_crowd`, `multi_service_congestion`, `sustained_production`, `bursty_iot`.

### 8. Cleanup

```bash
make cleanup      # delete k3d cluster and storage data
```

### Minimal copy-paste flow

```bash
make install
make deploy-local
make deploy-workloads
make gui-build
```

Terminal 1:

```bash
make port-forward
```

Terminal 2:

```bash
export CEB_PROMETHEUS_URL=http://localhost:9090
export CEB_TRAFFIC_MODE=local
export CEB_TRAFFIC_BOUTIQUE_URL=http://localhost:8880
export CEB_TRAFFIC_TEASTORE_URL=http://localhost:8881
make gui
```

Terminal 3 (tests):

```bash
make test
```

---

## Staged deployment (optional)

```bash
make bootstrap             # k3d cluster only
make deploy-monitoring     # Prometheus + Grafana
make deploy-workloads      # all benchmark microservices
```

See [docs/deployment.md](docs/deployment.md) for Docker Compose and other options.

---

## Experiment CSV Output

Each run writes time-series metrics under `storage/logs/experiments/{experiment_id}/`:

| File | Contents |
|------|----------|
| `node_utilization.csv` | Node CPU, memory, network utilization per timestamp |
| `replica_utilization.csv` | Service replica CPU/memory utilization per timestamp |
| `latency.csv` | Mean, P95, and current end-to-end latency (ms) |
| `service_latency.csv` | Per-service latency and request rate |
| `success_rate.csv` | Success %, error rate, request rate, SLA status |
| `summary.csv` | Run metadata |
| `samples.csv` | Per-sample summary rows |

See [docs/experiments.md](docs/experiments.md) for full details.

## GUI

Research monitoring dashboard — see [Full Stack Deployment](#full-stack-deployment) for setup. Tabs (WebSocket updates every 1s):

- **Overview** — run/stop experiments, node load, latency, success rate
- **Network State** — topology summary + interactive force-directed graph
- **Live Cluster** — sortable, filterable service table

Stack: React, TypeScript, TailwindCSS, shadcn/ui, React Flow, Recharts.

## External RL Agent (Dueling DDQN)

See [Full Stack Deployment](#full-stack-deployment) for `make agent`. Quick workflow:

```bash
make agent        # Terminal 1 — port 9002
make gui          # Terminal 2
# Controllers tab → External Dueling DDQN → Connect → Start
# Experiments tab → Run normal
```

Deploy the agent **inside** the cluster (k3d):

```bash
make deploy-agent
kubectl port-forward -n cloud-edge-bench svc/dqn-controller 9002:9002
```

Checkpoints are saved to `storage/logs/agents/dueling_ddqn/checkpoint.pt` (legacy: `storage/logs/agents/dqn/checkpoint.pt`).

The controller sends **256-dim Graph Transformer embeddings** to the agent each decision tick (`observation_type: embedding`). Restart `make agent` after upgrading from older 32-dim checkpoints — incompatible weights are ignored and training starts fresh.

## API Endpoints

Served by `make api` on **http://localhost:8081** (optional — not required for the GUI):

| Endpoint | Description |
|----------|-------------|
| `POST /encode` | Encode system state → 256-dim embedding |
| `GET /state` | Raw graph snapshot |
| `GET /health` | Service health |
| `GET /vpa` | VPA recommendations |

The GUI and controller loop use the Graph Transformer **in-process**; they do not call this REST API unless you wire an external client to it.

## Documentation

- [Architecture](docs/architecture.md)
- [Deployment](docs/deployment.md)
- [Experiments](docs/experiments.md)
- [Paper Notes](docs/paper_notes.md)

## License

Apache-2.0
