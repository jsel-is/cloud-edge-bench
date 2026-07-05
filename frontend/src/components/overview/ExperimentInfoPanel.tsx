import { Panel } from "@/components/shared/Panel";
import { Badge } from "@/components/ui/badge";
import { formatDuration } from "@/lib/utils";
import type { ActiveJob, DashboardSnapshot, ExperimentInfo } from "@/lib/types";

interface ExperimentInfoPanelProps {
  data: DashboardSnapshot | null;
  now: number;
}

function findExperiment(data: DashboardSnapshot | null): ExperimentInfo | undefined {
  if (!data?.experiments?.length) return undefined;
  const id = data.active_job?.experiment_id ?? data.experiment.id;
  return data.experiments.find((e) => e.id === id) ?? data.experiments[0];
}

function phaseLabel(job: ActiveJob | null | undefined, now: number): string {
  if (!job || job.status !== "running") return "Idle";
  const elapsed = now - job.started_at;
  const warmup = 60;
  if (elapsed < warmup) return "Warmup";
  const progress = job.progress ?? 0;
  if (progress > 85) return "Cooldown";
  return "Steady state";
}

export function ExperimentInfoPanel({ data, now }: ExperimentInfoPanelProps) {
  const exp = findExperiment(data);
  const job = data?.active_job;
  const remaining =
    job?.status === "running"
      ? Math.max(0, job.duration_seconds - (now - job.started_at))
      : exp?.duration_seconds ?? 0;

  return (
    <Panel
      title="Experiment Information"
      subtitle={exp?.name ?? "No scenario selected"}
      className="h-full min-h-[280px]"
    >
      <dl className="space-y-3 text-sm">
        <Row label="Scenario" value={exp?.id?.replace(/_/g, " ") ?? "—"} />
        <Row label="Traffic profile" value={exp?.workload_profile ?? "—"} />
        <Row label="Current phase" value={phaseLabel(job, now)} />
        <Row
          label="Remaining time"
          value={job?.status === "running" ? formatDuration(remaining) : "—"}
        />
        <Row
          label="Current workload"
          value={
            exp?.workload_profile
              ? `${exp.workload_profile} (${exp.duration_seconds}s)`
              : "—"
          }
        />
        <Row
          label="Failures injected"
          value={
            <Badge variant={(exp?.chaos_events ?? 0) > 0 ? "warning" : "healthy"}>
              {exp?.chaos_events ?? 0} events
            </Badge>
          }
        />
        <Row
          label="Progress"
          value={
            job?.status === "running" ? (
              <div className="space-y-1">
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
                  <div
                    className="h-full bg-info transition-all duration-500"
                    style={{ width: `${job.progress}%` }}
                  />
                </div>
                <span className="text-xs text-muted-foreground">{job.progress.toFixed(0)}%</span>
              </div>
            ) : (
              "—"
            )
          }
        />
      </dl>
    </Panel>
  );
}

function Row({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex items-start justify-between gap-4 border-b border-border pb-2 last:border-0">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="text-right text-sm font-medium">{value}</dd>
    </div>
  );
}
