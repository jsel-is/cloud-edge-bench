import { memo, useCallback, useEffect, useMemo, useState } from "react";
import {
  Background,
  Controls,
  Edge,
  Handle,
  MiniMap,
  Node,
  Position,
  ReactFlow,
  ReactFlowProvider,
  useEdgesState,
  useNodesState,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import {
  forceCenter,
  forceCollide,
  forceLink,
  forceManyBody,
  forceSimulation,
  SimulationLinkDatum,
  SimulationNodeDatum,
} from "d3-force";
import * as Tooltip from "@radix-ui/react-tooltip";
import { Panel } from "@/components/shared/Panel";
import { cn, loadColor } from "@/lib/utils";
import type { TopologyEdge, TopologyNode } from "@/lib/types";

interface SimNode extends SimulationNodeDatum {
  id: string;
}

interface SimLink extends SimulationLinkDatum<SimNode> {
  source: string | SimNode;
  target: string | SimNode;
}

interface TopologyNodeData extends Record<string, unknown> {
  label: string;
  type: string;
  cpu_pct: number;
  memory_pct: number;
  pods: number;
  requests: number;
  utilization: number;
  highlighted?: boolean;
  dimmed?: boolean;
}

function TopologyNodeView({ data }: { data: TopologyNodeData }) {
  const size = data.type === "service" ? 28 : 24 + Math.min(16, data.utilization / 6);
  const color = loadColor(data.utilization);
  const opacity = data.dimmed ? 0.2 : 1;

  return (
    <Tooltip.Root>
      <Tooltip.Trigger asChild>
        <div
          className="relative flex flex-col items-center transition-opacity duration-200"
          style={{ opacity }}
        >
          <Handle type="target" position={Position.Top} className="!opacity-0 !h-0 !w-0" />
          <div
            className={cn(
              "rounded-full border transition-all duration-200",
              data.highlighted && "ring-1 ring-accent/50",
            )}
            style={{
              width: size,
              height: size,
              backgroundColor: `${color}22`,
              borderColor: data.highlighted ? "hsl(var(--accent))" : color,
            }}
          />
          <span className="mt-1 max-w-[64px] truncate text-[9px] text-muted-foreground">
            {data.label}
          </span>
          <Handle type="source" position={Position.Bottom} className="!opacity-0 !h-0 !w-0" />
        </div>
      </Tooltip.Trigger>
      <Tooltip.Portal>
        <Tooltip.Content
          className="z-50 max-w-[200px] rounded-md border border-border bg-card px-3 py-2 text-xs shadow-none"
          sideOffset={6}
        >
          <p className="font-medium">{data.label}</p>
          <p className="mt-1 text-muted-foreground">Type: {data.type}</p>
          <p>CPU {data.cpu_pct}% · Memory {data.memory_pct}%</p>
          <p>Pods {data.pods} · {data.requests.toFixed(1)} req/s</p>
          <Tooltip.Arrow className="fill-border" />
        </Tooltip.Content>
      </Tooltip.Portal>
    </Tooltip.Root>
  );
}

const nodeTypes = { topology: memo(TopologyNodeView) };

function layoutGraph(
  topologyNodes: TopologyNode[],
  topologyEdges: TopologyEdge[],
  width: number,
  height: number,
): Map<string, { x: number; y: number }> {
  if (topologyNodes.length === 0) return new Map();

  const simNodes: SimNode[] = topologyNodes.map((node) => ({ id: node.id }));
  const nodeIndex = new Map(simNodes.map((node, index) => [node.id, index]));
  const simLinks: SimLink[] = topologyEdges
    .filter((edge) => nodeIndex.has(edge.source) && nodeIndex.has(edge.target))
    .map((edge) => ({ source: edge.source, target: edge.target }));

  const charge = topologyNodes.length > 80 ? -120 : -200;
  const ticks = topologyNodes.length > 80 ? 60 : 100;

  const simulation = forceSimulation(simNodes)
    .force(
      "link",
      forceLink<SimNode, SimLink>(simLinks).id((node) => node.id).distance(70).strength(0.35),
    )
    .force("charge", forceManyBody().strength(charge))
    .force("center", forceCenter(width / 2, height / 2))
    .force("collide", forceCollide(topologyNodes.length > 100 ? 20 : 28))
    .stop();

  for (let i = 0; i < ticks; i += 1) simulation.tick();

  const positions = new Map<string, { x: number; y: number }>();
  simNodes.forEach((node) => {
    positions.set(node.id, { x: node.x ?? width / 2, y: node.y ?? height / 2 });
  });
  return positions;
}

interface InteractiveTopologyProps {
  nodes: TopologyNode[];
  edges: TopologyEdge[];
  highlightNode?: string | null;
  onNodeSelect?: (nodeId: string | null) => void;
  compact?: boolean;
}

function InteractiveTopologyInner({
  nodes,
  edges,
  highlightNode,
  onNodeSelect,
  compact,
}: InteractiveTopologyProps) {
  const [flowNodes, setFlowNodes, onNodesChange] = useNodesState<Node<TopologyNodeData>>([]);
  const [flowEdges, setFlowEdges, onEdgesChange] = useEdgesState<Edge>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const activeId = highlightNode ?? selectedId;

  const neighborIds = useMemo(() => {
    if (!activeId) return new Set<string>();
    const ids = new Set<string>([activeId]);
    edges.forEach((edge) => {
      if (edge.source === activeId) ids.add(edge.target);
      if (edge.target === activeId) ids.add(edge.source);
    });
    return ids;
  }, [activeId, edges]);

  useEffect(() => {
    const positions = layoutGraph(nodes, edges, 800, compact ? 480 : 560);
    const nextNodes: Node<TopologyNodeData>[] = nodes.map((node) => {
      const pos = positions.get(node.id) ?? { x: 400, y: 280 };
      const highlighted = activeId ? neighborIds.has(node.id) : false;
      const dimmed = activeId ? !neighborIds.has(node.id) : false;
      return {
        id: node.id,
        type: "topology",
        position: pos,
        data: {
          label: node.label,
          type: node.type,
          cpu_pct: node.cpu_pct,
          memory_pct: node.memory_pct,
          pods: node.pods,
          requests: node.requests,
          utilization: node.utilization,
          highlighted,
          dimmed,
        },
      };
    });

    const maxLatency = Math.max(...edges.map((e) => e.latency_ms), 1);
    const nextEdges: Edge[] = edges.map((edge) => {
      const active = !activeId || (neighborIds.has(edge.source) && neighborIds.has(edge.target));
      const intensity = edge.latency_ms / maxLatency;
      const strokeWidth = 0.8 + intensity * 2.2;
      return {
        id: edge.id,
        source: edge.source,
        target: edge.target,
        animated: active && intensity > 0.35,
        style: {
          stroke: active ? `hsl(var(--info) / ${0.35 + intensity * 0.55})` : "hsl(220 9% 20%)",
          strokeWidth: active ? strokeWidth : 0.8,
          opacity: active ? 0.85 : 0.15,
        },
      };
    });

    setFlowNodes(nextNodes);
    setFlowEdges(nextEdges);
  }, [nodes, edges, activeId, neighborIds, compact, setFlowNodes, setFlowEdges]);

  const onNodeClick = useCallback(
    (_: React.MouseEvent, node: Node) => {
      const next = selectedId === node.id ? null : node.id;
      setSelectedId(next);
      onNodeSelect?.(next);
    },
    [selectedId, onNodeSelect],
  );

  const height = compact ? "h-[480px]" : "h-[560px]";

  return (
    <Panel
      title="Network Topology"
      subtitle="Interactive placement graph"
      units={`${nodes.length} nodes · ${edges.length} links`}
      className="h-full"
      noPadding
    >
      <div className={cn("w-full overflow-hidden bg-background", height)}>
        <ReactFlow
          nodes={flowNodes}
          edges={flowEdges}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          onNodeClick={onNodeClick}
          nodeTypes={nodeTypes}
          fitView
          fitViewOptions={{ padding: 0.15 }}
          minZoom={0.05}
          maxZoom={2.5}
          proOptions={{ hideAttribution: true }}
          onlyRenderVisibleElements
        >
          <Background gap={20} color="hsl(220 9% 16%)" size={1} />
          <Controls showInteractive={false} />
          <MiniMap
            nodeColor={(node) => loadColor((node.data as TopologyNodeData).utilization)}
            maskColor="hsl(220 13% 9% / 0.85)"
            className="!border-border !bg-card"
            pannable
            zoomable
          />
        </ReactFlow>
      </div>
    </Panel>
  );
}

export function InteractiveTopology(props: InteractiveTopologyProps) {
  return (
    <Tooltip.Provider delayDuration={200}>
      <ReactFlowProvider>
        <InteractiveTopologyInner {...props} />
      </ReactFlowProvider>
    </Tooltip.Provider>
  );
}
