import * as Tooltip from "@radix-ui/react-tooltip";

interface FocusHoverListProps {
  label: string;
  title: string;
  items?: string[];
  empty?: string;
}

export function FocusHoverList({ label, title, items, empty = "—" }: FocusHoverListProps) {
  if (!items?.length) {
    return <span className="text-muted-foreground">{empty}</span>;
  }

  return (
    <Tooltip.Root>
      <Tooltip.Trigger asChild>
        <button
          type="button"
          className="cursor-default text-left text-sm text-muted-foreground underline decoration-dotted decoration-muted-foreground/50 underline-offset-4 hover:text-foreground"
        >
          {label}
        </button>
      </Tooltip.Trigger>
      <Tooltip.Portal>
        <Tooltip.Content
          side="top"
          align="start"
          sideOffset={8}
          className="z-50 w-max max-w-xs rounded-lg border border-border bg-card px-3 py-2.5 shadow-lg data-[state=delayed-open]:animate-in data-[state=delayed-open]:fade-in-0 data-[state=delayed-open]:zoom-in-95"
        >
          <p className="mb-2 text-xs font-medium text-foreground">{title}</p>
          <ul className="max-h-52 space-y-1 overflow-y-auto">
            {items.map((item) => (
              <li
                key={item}
                className="rounded-md border border-border/70 bg-muted/50 px-2 py-1 font-mono text-[11px] leading-snug text-foreground"
              >
                {item}
              </li>
            ))}
          </ul>
          <Tooltip.Arrow className="fill-border" />
        </Tooltip.Content>
      </Tooltip.Portal>
    </Tooltip.Root>
  );
}

const CLUSTER_NODE_NAMES = ["cloud-1", "edge-1", "edge-2", "edge-3", "edge-4", "edge-5"];

export function nodeFocusLabel(nodes: string[]): string {
  if (nodes.length === 1) return nodes[0];

  const sorted = [...nodes].sort();
  const isFullCluster =
    sorted.length === CLUSTER_NODE_NAMES.length &&
    CLUSTER_NODE_NAMES.every((name) => sorted.includes(name));
  if (isFullCluster) return "All cluster nodes";

  const edgeNodes = sorted.filter((name) => name.startsWith("edge-"));
  if (edgeNodes.length === sorted.length) {
    return edgeNodes.length === 5 ? "All edge nodes" : `${edgeNodes.length} edge nodes`;
  }

  const cloudNodes = sorted.filter((name) => name.startsWith("cloud-"));
  if (cloudNodes.length === sorted.length) {
    return cloudNodes.length === 1 ? cloudNodes[0] : `${cloudNodes.length} cloud nodes`;
  }

  return `${nodes.length} nodes`;
}

export function podFocusLabel(pods: string[]): string {
  if (pods.length === 1) return pods[0];
  if (pods.length === 2) return pods.join(" · ");
  return `${pods.length} services`;
}
