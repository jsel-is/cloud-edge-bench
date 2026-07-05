# Optional external load tools

The testbed uses the **built-in HTTP traffic generator** (`traffic/generator.py`) for all GUI and CLI experiments. Configuration lives in `traffic/profiles/workloads.yaml`.

## Locust (optional, not used by experiments)

Helm can deploy Locust master/worker pods (`locust.enabled=true`). Use this only if you want manual load testing via the Locust web UI on port 8089.

```bash
helm upgrade cloud-edge-bench infra/helm/cloud-edge-transformer-testbed \
  --set locust.enabled=true
make port-forward   # includes Locust UI on :8089
```

Scripts: `traffic/optional/locust/locustfile.py` (reference implementation for Boutique).

Experiments do **not** invoke Locust automatically.

## k6

Not integrated. Traffic profiles in `workloads.yaml` replace any k6-style configuration.
