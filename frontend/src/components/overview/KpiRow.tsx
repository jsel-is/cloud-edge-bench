import { AnimatedNumber } from "@/components/shared/AnimatedNumber";
import { KpiCard } from "@/components/shared/Panel";
import { Badge } from "@/components/ui/badge";
import { cn, slaColor } from "@/lib/utils";
import type { ControllerSnapshot, DashboardSnapshot } from "@/lib/types";

interface KpiRowProps {
  data: DashboardSnapshot | null;
}

function avg(values: number[]): number {
  if (!values.length) return 0;
  return values.reduce((a, b) => a + b, 0) / values.length;
}

export function KpiRow({ data }: KpiRowProps) {
  const nodes = data?.node_load ?? [];
  const latency = data?.latency;
  const success = data?.success_rate;
  const controllers = data?.controllers;

  const cpuAvg = avg(nodes.map((n) => n.cpu_pct));
  const memAvg = avg(nodes.map((n) => n.memory_pct));
  const maxUtil = nodes.length ? Math.max(...nodes.map((n) => n.utilization)) : 0;

  return (
    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-4">
      <KpiCard
        title="Node Utilization"
        subtitle="Cluster aggregate"
        accentColor="hsl(var(--info))"
        primary={
          <div className="space-y-1">
            <p className="metric-value">
              <AnimatedNumber value={maxUtil} suffix="%" />
            </p>
            <p className="metric-sub">Peak node load</p>
          </div>
        }
        secondary={
          <div className="text-right text-xs text-muted-foreground">
            <p>
              CPU{" "}
              <span className="font-medium tabular-nums text-foreground">
                {cpuAvg.toFixed(1)}%
              </span>
            </p>
            <p>
              Memory{" "}
              <span className="font-medium tabular-nums text-foreground">
                {memAvg.toFixed(1)}%
              </span>
            </p>
          </div>
        }
      />

      <KpiCard
        title="End-to-End Latency"
        subtitle={
          latency?.available === false
            ? "No metrics — run make port-forward"
            : latency?.source === "probe"
              ? "HTTP probe (frontend)"
              : "Prometheus telemetry"
        }
        accentColor="hsl(var(--warning))"
        primary={
          <div className="space-y-1">
            <p className="metric-value">
              {latency?.available === false ? (
                "—"
              ) : (
                <AnimatedNumber value={latency?.current_ms ?? 0} suffix=" ms" />
              )}
            </p>
            <p className="metric-sub">
              {latency?.source === "prometheus" && latency?.available ? "Current" : "Unavailable"}
            </p>
          </div>
        }
        secondary={
          <div className="text-right text-xs text-muted-foreground">
            <p>
              P95{" "}
              <span className="font-medium tabular-nums text-foreground">
                {(latency?.p95_ms ?? 0).toFixed(1)} ms
              </span>
            </p>
            <p>
              Mean{" "}
              <span className="font-medium tabular-nums text-foreground">
                {(latency?.mean_ms ?? 0).toFixed(1)} ms
              </span>
            </p>
          </div>
        }
      />

      <KpiCard
        title="Success Rate"
        subtitle="SLA compliance"
        accentColor="hsl(var(--healthy))"
        primary={
          <div className="space-y-1">
            <p className={cn("metric-value", slaColor(success?.sla_status ?? "healthy"))}>
              <AnimatedNumber value={success?.pct ?? 100} decimals={2} suffix="%" />
            </p>
            <Badge variant={success?.sla_status ?? "healthy"}>{success?.sla_status ?? "healthy"}</Badge>
          </div>
        }
        secondary={
          <div className="text-right text-xs text-muted-foreground">
            <p>
              Errors{" "}
              <span className="font-medium tabular-nums text-foreground">
                {(success?.error_rate ?? 0).toFixed(2)}%
              </span>
            </p>
            <p>
              Req/s{" "}
              <span className="font-medium tabular-nums text-foreground">
                {(success?.request_rate ?? 0).toFixed(1)}
              </span>
            </p>
          </div>
        }
      />

      <ControllerKpi controllers={controllers} />
    </div>
  );
}

function ControllerKpi({ controllers }: { controllers?: ControllerSnapshot }) {
  const monitor = controllers?.monitor;
  const selected = controllers?.controllers.find((c) => c.selected);
  const name = monitor?.active_controller ?? selected?.name ?? "None";
  const latency = monitor?.controller_latency_ms;

  return (
    <KpiCard
      title="Current Controller"
      subtitle={controllers?.mode ?? "stopped"}
      accentColor="hsl(var(--accent))"
      primary={
        <div className="space-y-1">
          <p className="text-lg font-semibold tracking-tight">{name}</p>
          <p className="metric-sub">
            Last decision: {monitor?.last_action ?? "—"}
          </p>
        </div>
      }
      secondary={
        <div className="text-right text-xs text-muted-foreground">
          <p>
            Inference{" "}
            <span className="font-medium tabular-nums text-foreground">
              {latency != null ? `${latency} ms` : "—"}
            </span>
          </p>
          <p>
            Target{" "}
            <span className="font-medium text-foreground">
              {monitor?.target_service ?? "—"}
            </span>
          </p>
        </div>
      }
    />
  );
}
