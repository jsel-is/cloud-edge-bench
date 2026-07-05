import { useMemo, useState } from "react";
import { LatencyTimeline } from "@/components/charts/LatencyTimeline";
import { ControllerTimeline } from "@/components/overview/ControllerTimeline";
import { ExperimentInfoPanel } from "@/components/overview/ExperimentInfoPanel";
import { InteractiveTopology } from "@/components/topology/InteractiveTopology";
import { KpiRow } from "@/components/overview/KpiRow";
import { NodeList } from "@/components/overview/NodeList";
import type { DashboardSnapshot } from "@/lib/types";

interface OverviewPageProps {
  data: DashboardSnapshot | null;
  now: number;
}

export function OverviewPage({ data, now }: OverviewPageProps) {
  const [selectedNode, setSelectedNode] = useState<string | null>(null);

  const topology = data?.topology ?? { nodes: [], edges: [], metadata: {} };
  const latency = data?.latency ?? { current_ms: 0, mean_ms: 0, p95_ms: 0, p99_ms: 0, history: [] };

  const highlightId = useMemo(() => {
    if (!selectedNode) return null;
    const match = topology.nodes.find(
      (n) => n.label === selectedNode || n.id.includes(selectedNode),
    );
    return match?.id ?? null;
  }, [selectedNode, topology.nodes]);

  return (
    <div className="space-y-2 animate-fade-in">
      <KpiRow data={data} />

      <div className="grid grid-cols-1 gap-2 xl:grid-cols-[minmax(0,65fr)_minmax(0,35fr)]">
        <InteractiveTopology
          nodes={topology.nodes}
          edges={topology.edges}
          highlightNode={highlightId}
          onNodeSelect={(id) => {
            if (!id) {
              setSelectedNode(null);
              return;
            }
            const label = topology.nodes.find((n) => n.id === id)?.label;
            setSelectedNode(label ?? null);
          }}
        />
        <NodeList
          nodes={data?.node_load ?? []}
          cluster={data?.cluster_table ?? []}
          selectedNode={selectedNode}
          onSelectNode={setSelectedNode}
        />
      </div>

      <div className="grid grid-cols-1 gap-2 lg:grid-cols-3">
        <ControllerTimeline timeline={data?.controllers?.timeline ?? []} />
        <LatencyTimeline
          history={latency.history}
          current={latency.current_ms}
          p95={latency.p95_ms}
          p99={latency.p99_ms}
        />
        <ExperimentInfoPanel data={data} now={now} />
      </div>
    </div>
  );
}
