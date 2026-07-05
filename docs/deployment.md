# Deployment Guide

## Prerequisites

- Docker, k3d, kubectl, Helm 3
- Python 3.11+

## Quick Start

```bash
make install
make deploy-local          # k3d cluster + full Helm stack
make port-forward          # Prometheus :9090, frontend :8880, etc.
export CEB_PROMETHEUS_URL=http://localhost:9090
make api                   # :8081
make gui                   # :8501
```

## Staged Deployment

```bash
make bootstrap             # k3d cluster only
make deploy-monitoring     # Prometheus + Grafana
make deploy-workloads      # all benchmarks (4-stage, ~25 min first run)
```

`deploy-workloads` enables TeaStore (with `teastore-db`) in two staged Helm upgrades alongside Online Boutique. Synthetic, Sock Shop, and DeathStarBench are disabled by default. Set `CEB_HELM_TIMEOUT=30m` if image pulls are slow.

## Docker Compose

```bash
docker compose up api gui
```

## Cleanup

```bash
make cleanup               # Delete k3d cluster and storage data
```
