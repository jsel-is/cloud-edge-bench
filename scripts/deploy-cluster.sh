#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
TOPOLOGY="$PROJECT_ROOT/config/topology.yaml"

echo "=== Cloud-Edge Bench: Multi-Node Cluster Deployment ==="

bash "$SCRIPT_DIR/setup-k3d-cluster.sh"

if [ ! -f "$TOPOLOGY" ]; then
    echo "Error: topology.yaml not found at $TOPOLOGY"
    exit 1
fi

echo "Reading topology configuration..."
CLOUD_NODES=$(python3 -c "
import yaml
with open('$TOPOLOGY') as f:
    data = yaml.safe_load(f)
print(len(data.get('nodes', {}).get('cloud', [])))
")
EDGE_NODES=$(python3 -c "
import yaml
with open('$TOPOLOGY') as f:
    data = yaml.safe_load(f)
print(len(data.get('nodes', {}).get('edge', [])))
")

echo "Topology: $CLOUD_NODES cloud node(s), $EDGE_NODES edge node(s)"

echo "Applying node labels from topology..."
python3 << 'PYEOF'
import yaml

with open("config/topology.yaml") as f:
    topo = yaml.safe_load(f)

import subprocess

for node in topo.get("nodes", {}).get("cloud", []):
    name = node["name"]
    labels = node.get("labels", {})
    for k, v in labels.items():
        subprocess.run(["kubectl", "label", "node", name, f"{k}={v}", "--overwrite"], check=False)

for node in topo.get("nodes", {}).get("edge", []):
    name = node["name"]
    labels = node.get("labels", {})
    for k, v in labels.items():
        subprocess.run(["kubectl", "label", "node", name, f"{k}={v}", "--overwrite"], check=False)

print("Node labels applied.")
PYEOF

bash "$SCRIPT_DIR/deploy-local.sh"

echo "Enabling network emulation for edge nodes..."
helm upgrade cloud-edge-bench deploy/helm/cloud-edge-bench \
    --namespace cloud-edge-bench \
    --reuse-values \
    --set networkEmulation.enabled=true \
    --set networkEmulation.profile=edge_to_cloud

echo "=== Multi-Node Deployment Complete ==="
