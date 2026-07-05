import { Badge } from "@/components/ui/badge";
import { cn, formatDuration, formatTime } from "@/lib/utils";
import type { DashboardSnapshot } from "@/lib/types";

interface TopBarProps {
  data: DashboardSnapshot | null;
  connected: boolean;
  now: number;
}

function Stat({ label, value, className }: { label: string; value: React.ReactNode; className?: string }) {
  return (
    <div className={cn("min-w-0", className)}>
      <p className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground">{label}</p>
      <p className="truncate text-sm font-medium text-foreground">{value}</p>
    </div>
  );
}

export function TopBar({ data, connected, now }: TopBarProps) {
  const experiment = data?.experiment;
  const activeJob = data?.active_job;
  const controllers = data?.controllers;
  const status = experiment?.status ?? "idle";

  const runningSeconds =
    activeJob?.status === "running" && activeJob.started_at
      ? Math.max(0, now - activeJob.started_at)
      : 0;

  const controllerName =
    controllers?.monitor.active_controller ??
    controllers?.controllers.find((c) => c.selected)?.name ??
    "None";

  const controllerStatus = controllers?.controllers.find((c) => c.active)?.status ?? "available";

  return (
    <header className="border-b border-border bg-card">
      <div className="flex flex-col gap-4 px-4 py-4 sm:px-6 lg:flex-row lg:items-center lg:justify-between">
        <div className="min-w-0">
          <p className="text-xs font-medium text-muted-foreground">Cloud-Edge Research Testbed</p>
          <h1 className="mt-0.5 truncate text-lg font-semibold tracking-tight">
            Observability Console
          </h1>
        </div>

        <div className="grid grid-cols-2 gap-x-6 gap-y-3 sm:grid-cols-4 lg:grid-cols-7 lg:gap-x-8">
          <Stat label="Experiment" value={experiment?.name ?? "—"} />
          <Stat label="Controller" value={controllerName} />
          <Stat label="Scenario" value={experiment?.id?.replace(/_/g, " ") ?? "—"} />
          <Stat
            label="Running Time"
            value={runningSeconds > 0 ? formatDuration(runningSeconds) : "—"}
          />
          <Stat
            label="System Status"
            value={
              <Badge variant={status === "running" ? "running" : status === "failed" ? "critical" : "healthy"}>
                {status}
              </Badge>
            }
          />
          <Stat label="Clock" value={formatTime(now)} />
          <Stat
            label="Controller Status"
            value={
              <span className="inline-flex items-center gap-2">
                <span
                  className={cn(
                    "h-1.5 w-1.5 rounded-full",
                    connected ? "bg-healthy" : "bg-critical",
                  )}
                />
                {controllerStatus}
              </span>
            }
          />
        </div>
      </div>
    </header>
  );
}
