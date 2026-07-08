import { memo, useMemo } from "react";
import { Panel } from "@/components/shared/Panel";
import { Badge } from "@/components/ui/badge";
import { cn, loadColor } from "@/lib/utils";
import type { ClusterRow, NodeLoadCard } from "@/lib/types";

export interface EnrichedNode extends NodeLoadCard {
  services: string[];
  request_rate: number;
}

function enrichNodes(nodes: NodeLoadCard[], cluster: ClusterRow[]): EnrichedNode[] {
  const byNode = new Map<string, { services: Set<string>; rps: number }>();
  for (const row of cluster) {
    const nodeKey = row.node.split(" ")[0];
    const entry = byNode.get(nodeKey) ?? { services: new Set<string>(), rps: 0 };
    entry.services.add(row.service);
    entry.rps += row.requests_per_sec;
    byNode.set(nodeKey, entry);
  }

  return nodes
    .map((node) => {
      const extra = byNode.get(node.name);
      return {
        ...node,
        services: extra ? [...extra.services].sort() : [],
        request_rate: extra?.rps ?? 0,
      };
    })
    .sort((a, b) => b.utilization - a.utilization);
}

interface NodeListProps {
  nodes: NodeLoadCard[];
  cluster: ClusterRow[];
  selectedNode?: string | null;
  onSelectNode?: (name: string) => void;
}

function NodeCard({
  node,
  selected,
  onClick,
}: {
  node: EnrichedNode;
  selected: boolean;
  onClick: () => void;
}) {
  const tier = node.tier.toLowerCase().includes("cloud") ? "cloud" : "edge";
  const utilColor = loadColor(node.utilization);

  return (
    <button
      type="button"
      onClick={onClick}
      className={cn(
        "w-full rounded-md border px-3 py-2.5 text-left transition-all duration-200",
        selected
          ? "border-accent/50 bg-accent/10 shadow-panel-hover scale-[1.01]"
          : "border-border bg-surface/50 hover:border-info/30 hover:bg-surface-hover hover:shadow-sm",
      )}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <p className="truncate text-sm font-medium">{node.name}</p>
          <Badge variant={tier === "cloud" ? "cloud" : "edge"} className="mt-1">
            {tier === "cloud" ? "Cloud" : "Edge"}
          </Badge>
        </div>
        <div
          className="h-8 w-1 rounded-full"
          style={{ backgroundColor: utilColor }}
          title={`${node.utilization.toFixed(0)}% utilization`}
        />
      </div>

      <div className="mt-2 grid grid-cols-3 gap-2 text-[11px] text-muted-foreground">
        <div>
          <p>CPU</p>
          <p className="font-medium tabular-nums text-foreground">{node.cpu_pct.toFixed(0)}%</p>
        </div>
        <div>
          <p>Memory</p>
          <p className="font-medium tabular-nums text-foreground">{node.memory_pct.toFixed(0)}%</p>
        </div>
        <div>
          <p>Network</p>
          <p className="font-medium tabular-nums text-foreground">{node.network_util_pct.toFixed(0)}%</p>
        </div>
      </div>

      <div className="mt-2 flex items-center justify-between text-[11px]">
        <span className="text-muted-foreground">{node.pods} pods</span>
        <span className="tabular-nums text-foreground">{node.request_rate.toFixed(1)} req/s</span>
      </div>

      {node.services.length > 0 && (
        <p className="mt-2 truncate text-[11px] text-muted-foreground">
          {node.services.slice(0, 4).join(", ")}
          {node.services.length > 4 ? ` +${node.services.length - 4}` : ""}
        </p>
      )}
    </button>
  );
}

const NodeCardMemo = memo(NodeCard);

export function NodeList({ nodes, cluster, selectedNode, onSelectNode }: NodeListProps) {
  const enriched = useMemo(() => enrichNodes(nodes, cluster), [nodes, cluster]);

  return (
    <Panel
      title="Node List"
      subtitle={`${enriched.length} nodes`}
      units="Sorted by utilization"
      className="h-full min-h-[520px]"
    >
      <div className="max-h-[560px] space-y-2 overflow-y-auto pr-1">
        {enriched.length === 0 ? (
          <p className="py-8 text-center text-sm text-muted-foreground">No nodes detected</p>
        ) : (
          enriched.map((node) => (
            <NodeCardMemo
              key={node.name}
              node={node}
              selected={selectedNode === node.name}
              onClick={() => onSelectNode?.(node.name)}
            />
          ))
        )}
      </div>
    </Panel>
  );
}
