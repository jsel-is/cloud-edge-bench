# Experiment Scenarios

Each experiment is defined in `experiments/<name>.yaml`.

| ID | File | Description | Focus nodes | Focus pods / services |
|----|------|-------------|-------------|------------------------|
| `normal` | `normal.yaml` | Steady-state baseline | `cloud-1`, `edge-1` … `edge-5` | Online Boutique (frontend entry + full microservice stack) |
| `flash_crowd` | `flash_crowd.yaml` | Sudden traffic spike | All cluster nodes | Online Boutique — traffic spike hits `frontend` and downstream services |
| `edge_overload` | `edge_overload.yaml` | Edge saturation + CPU stress | All edge nodes (`edge-1` … `edge-5`) | Online Boutique + `synthetic-cpu-burn`; CPU stress on edge tier |
| `node_failure` | `node_failure.yaml` | Edge node failure with recovery | `edge-2` | Online Boutique pods scheduled on `edge-2` |
| `disaster` | `disaster.yaml` | Multi-failure disaster scenario | `edge-2` + all nodes (network `all`) | `checkoutservice` pod kill; edge memory stress; cluster-wide network collapse |
| `cloud_overload` | `cloud_overload.yaml` | Cloud backend saturated | `cloud-1` | Online Boutique — cloud-tier services (`checkoutservice`, `paymentservice`, `productcatalogservice`) |
| `network_degradation` | `network_degradation.yaml` | Progressive network quality degradation | All edge nodes | Edge-tier Boutique pods (`frontend`, `cartservice`, `recommendationservice`, `redis`) |
| `multi_service_congestion` | `multi_service_congestion.yaml` | Multiple workloads concurrently | All cluster nodes | Online Boutique + TeaStore stacks |
| `sustained_production` | `sustained_production.yaml` | Long-running diurnal pattern | All cluster nodes | Online Boutique |
| `bursty_iot` | `bursty_iot.yaml` | Poisson IoT-style bursts | Cloud + edge nodes | Online Boutique + `synthetic-network-gen`; elevated edge↔cloud latency |

## Running

```bash
python scripts/run_experiment.py --list
python scripts/run_experiment.py -e normal
python scripts/run_experiment.py -e disaster
```

Or use the **Experiments** panel in the GUI (`make gui`). Click **Run** — the testbed automatically sends real HTTP traffic to each scenario's microservices (Boutique, TeaStore) using the configured workload profile.

**Local setup** (after `make port-forward`):

```bash
export CEB_TRAFFIC_MODE=local
export CEB_TRAFFIC_BOUTIQUE_URL=http://localhost:8880
export CEB_TRAFFIC_TEASTORE_URL=http://localhost:8881
make gui
```

Deploy all benchmark apps with `make deploy-workloads`. Unreachable services are skipped; at least one must respond.

Traffic profiles and microservice endpoints are defined in `traffic/profiles/workloads.yaml` (`traffic_profiles` + `services`). Experiments use the built-in HTTP generator — not Locust or k6. See `traffic/optional/README.md` for optional manual Locust.

Legacy aliases: `normal_operation` → `normal`, `disaster_scenario` → `disaster`.

## Topology reference

Cluster nodes (from `infra/topology/topology.yaml`):

| Node | Role |
|------|------|
| `cloud-1` | Cloud backend |
| `edge-1` … `edge-5` | Edge sites |

Online Boutique placement preferences:

| Tier | Services |
|------|----------|
| Edge | `frontend`, `cartservice`, `recommendationservice`, `redis` |
| Cloud | `checkoutservice`, `paymentservice`, `productcatalogservice` |
| Any | `currencyservice`, `shippingservice`, `emailservice`, `adservice` |

Chaos `target` values map as follows:

| Target | Meaning |
|--------|---------|
| `edge-2` (etc.) | Specific Kubernetes node hostname |
| `edge` | All edge nodes |
| `cloud` | All cloud nodes |
| `all` | Entire cluster |
| `checkoutservice` (etc.) | Pod label `app=<service>` |

## Output

After each experiment, metrics are saved as CSV under `storage/logs/experiments/{experiment_id}/`:

| File | Contents |
|------|----------|
| `summary.csv` | Run metadata (duration, samples collected, etc.) |
| `samples.csv` | Per-sample summary (timestamp, latency, success rate) |
| `node_utilization.csv` | Timestamp, node name, CPU/memory/network utilization |
| `replica_utilization.csv` | Timestamp, service, replicas, CPU/memory per service |
| `latency.csv` | Timestamp, mean/P95/current latency (ms) |
| `service_latency.csv` | Timestamp, per-service latency and request rate |
| `success_rate.csv` | Timestamp, success %, error rate, request rate, SLA status |

Rows are appended on each sample interval (~5s) during the run.
