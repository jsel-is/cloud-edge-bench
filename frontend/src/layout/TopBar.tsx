import { Badge } from "@/components/ui/badge";
import { ThemeToggle } from "@/components/shared/ThemeToggle";
import { cn, formatDuration, formatTime } from "@/lib/utils";
import type { Theme } from "@/hooks/useTheme";
import type { DashboardSnapshot } from "@/lib/types";

interface TopBarProps {
  data: DashboardSnapshot | null;
  connected: boolean;
  now: number;
  theme: Theme;
  onToggleTheme: () => void;
}

function Stat({
  label,
  value,
  className,
  accent,
}: {
  label: string;
  value: React.ReactNode;
  className?: string;
  accent?: "info" | "healthy" | "warning" | "critical";
}) {
  return (
    <div
      className={cn(
        "min-w-0 rounded-md px-2 py-1 transition-colors hover:bg-surface/80",
        className,
      )}
    >
      <p className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
        {label}
      </p>
      <p
        className={cn(
          "truncate text-sm font-medium",
          accent === "info" && "text-info",
          accent === "healthy" && "text-healthy",
          accent === "warning" && "text-warning",
          accent === "critical" && "text-critical",
          !accent && "text-foreground",
        )}
      >
        {value}
      </p>
    </div>
  );
}

export function TopBar({ data, connected, now, theme, onToggleTheme }: TopBarProps) {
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
    <header className="relative border-b border-border bg-card/95 backdrop-blur-sm">
      <div className="pointer-events-none absolute inset-x-0 bottom-0 h-px bg-gradient-to-r from-transparent via-accent/40 to-transparent" />

      <div className="flex flex-col gap-4 px-4 py-4 sm:px-6 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex min-w-0 items-start justify-between gap-4 lg:block">
          <div className="min-w-0">
            <p className="text-xs font-medium text-muted-foreground">Cloud-Edge</p>
            <h1 className="mt-0.5 truncate text-lg font-semibold tracking-tight">
              <span className="text-gradient-accent">Bench</span>
            </h1>
          </div>
          <ThemeToggle theme={theme} onToggle={onToggleTheme} compact className="lg:hidden" />
        </div>

        <div className="flex flex-col gap-4 sm:flex-row sm:items-center">
          <div className="grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-4 lg:grid-cols-7 lg:gap-x-6">
            <Stat label="Experiment" value={experiment?.name ?? "—"} />
            <Stat label="Controller" value={controllerName} accent="info" />
            <Stat label="Scenario" value={experiment?.id?.replace(/_/g, " ") ?? "—"} />
            <Stat
              label="Running Time"
              value={runningSeconds > 0 ? formatDuration(runningSeconds) : "—"}
              accent={runningSeconds > 0 ? "healthy" : undefined}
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
              label="Live Feed"
              value={
                <span className="inline-flex items-center gap-2">
                  <span className="relative flex h-2 w-2">
                    {connected && (
                      <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-healthy opacity-50" />
                    )}
                    <span
                      className={cn(
                        "relative inline-flex h-2 w-2 rounded-full",
                        connected ? "bg-healthy" : "bg-critical",
                      )}
                    />
                  </span>
                  {connected ? controllerStatus : "disconnected"}
                </span>
              }
              accent={connected ? "healthy" : "critical"}
            />
          </div>

          <ThemeToggle theme={theme} onToggle={onToggleTheme} className="hidden shrink-0 lg:inline-flex" />
        </div>
      </div>
    </header>
  );
}
