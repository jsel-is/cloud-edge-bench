import { InteractiveTopology } from "@/components/topology/InteractiveTopology";
import { Panel } from "@/components/shared/Panel";
import type { DashboardSnapshot } from "@/lib/types";

interface TopologyPageProps {
  data: DashboardSnapshot | null;
}

export function TopologyPage({ data }: TopologyPageProps) {
  const topology = data?.topology ?? {
    nodes: [],
    edges: [],
    metadata: { num_nodes: 0, num_edges: 0, timestamp: null, cluster: null },
  };

  return (
    <div className="space-y-2 animate-fade-in">
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Metric label="Nodes" value={topology.nodes.length} />
        <Metric label="Links" value={topology.edges.length} />
        <Metric label="Services" value={topology.nodes.filter((n) => n.type === "service").length} />
        <Metric label="Cluster" value={topology.metadata.cluster ?? "—"} />
      </div>
      <InteractiveTopology nodes={topology.nodes} edges={topology.edges} />
      <Panel title="Placement Summary" subtitle="Service distribution">
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
          {(data?.cluster_table ?? []).slice(0, 12).map((row) => (
            <div key={row.service} className="rounded-md border border-border px-3 py-2 text-sm">
              <p className="font-medium">{row.service}</p>
              <p className="text-xs text-muted-foreground">
                {row.node} · {row.replicas} · {row.latency_ms} ms
              </p>
            </div>
          ))}
        </div>
      </Panel>
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="panel px-4 py-3">
      <p className="text-[11px] uppercase tracking-wide text-muted-foreground">{label}</p>
      <p className="mt-1 text-xl font-semibold tabular-nums">{value}</p>
    </div>
  );
}
