import { useState } from "react";
import { Loader2, Play, Square } from "lucide-react";
import { FocusHoverList, nodeFocusLabel, podFocusLabel } from "@/components/shared/FocusHoverList";
import { Panel } from "@/components/shared/Panel";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import * as Tooltip from "@radix-ui/react-tooltip";
import { formatDuration, cn } from "@/lib/utils";
import type { ActiveJob, ExperimentInfo } from "@/lib/types";

interface ExperimentsPageProps {
  experiments: ExperimentInfo[];
  activeJob: ActiveJob | null;
  experimentStatus: string;
  onRun: (id: string) => Promise<void>;
  onStop: () => Promise<void>;
}

function formatExpDuration(seconds: number): string {
  if (seconds >= 3600) return `${Math.round(seconds / 3600)}h`;
  if (seconds >= 60) return `${Math.round(seconds / 60)}m`;
  return `${seconds}s`;
}

export function ExperimentsPage({
  experiments,
  activeJob,
  experimentStatus,
  onRun,
  onStop,
}: ExperimentsPageProps) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const isRunning = experimentStatus === "running";
  const isStopping = activeJob?.status === "stopping";

  const handleRun = async (id: string) => {
    setBusy(true);
    setError(null);
    try {
      await onRun(id);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to start");
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    setError(null);
    try {
      await onStop();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to stop");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-2 animate-fade-in">
      {error && (
        <div className="rounded-md border border-critical/25 bg-critical/10 px-4 py-2 text-sm text-critical">
          {error}
        </div>
      )}

      {activeJob && (
        <div className="panel-interactive flex items-center justify-between border-info/20 bg-info/5 px-4 py-3">
          <div>
            <p className="text-sm font-medium">{activeJob.name}</p>
            <p className="text-xs text-muted-foreground">
              {activeJob.progress.toFixed(0)}% · {formatDuration(Math.max(0, Date.now() / 1000 - activeJob.started_at))} elapsed
              {isStopping && " · stopping…"}
              {isRunning && !isStopping && " · sending real HTTP traffic to experiment services"}
            </p>
          </div>
          {isRunning && !isStopping && (
            <Button variant="destructive" size="sm" disabled={busy} onClick={handleStop}>
              {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Square className="h-3.5 w-3.5" />}
              Stop
            </Button>
          )}
          {isStopping && (
            <Badge variant="warning" className="shrink-0">
              Stopping…
            </Badge>
          )}
        </div>
      )}

      <Panel title="Experiment Catalog" subtitle="Run starts real HTTP load to all services in each scenario" noPadding>
        <Tooltip.Provider delayDuration={150}>
        <Table>
          <TableHeader>
            <TableRow className="hover:bg-transparent">
              <TableHead>Scenario</TableHead>
              <TableHead>Status</TableHead>
              <TableHead>Duration</TableHead>
              <TableHead>Traffic</TableHead>
              <TableHead>Nodes</TableHead>
              <TableHead>Pods / Services</TableHead>
              <TableHead>Description</TableHead>
              <TableHead className="text-right">Action</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {experiments.map((exp) => {
              const running = activeJob?.experiment_id === exp.id && (isRunning || isStopping);
              return (
                <TableRow
                  key={exp.id}
                  className={cn(
                    "text-sm transition-colors",
                    running && "bg-info/5",
                    !running && "hover:bg-surface/80",
                  )}
                >
                  <TableCell className="font-medium">{exp.name}</TableCell>
                  <TableCell>
                    <Badge variant={running ? (isStopping ? "warning" : "running") : "default"}>
                      {running ? (isStopping ? "stopping" : "running") : "idle"}
                    </Badge>
                  </TableCell>
                  <TableCell className="tabular-nums">{formatExpDuration(exp.duration_seconds)}</TableCell>
                  <TableCell>{exp.workload_profile ?? "—"}</TableCell>
                  <TableCell>
                    <FocusHoverList
                      label={nodeFocusLabel(exp.nodes ?? [])}
                      title="Affected nodes"
                      items={exp.nodes}
                    />
                  </TableCell>
                  <TableCell>
                    <FocusHoverList
                      label={podFocusLabel(exp.pods ?? [])}
                      title="Affected pods / services"
                      items={exp.pods}
                    />
                  </TableCell>
                  <TableCell className="max-w-md truncate text-muted-foreground" title={exp.chaos_targets?.join("; ") ?? exp.description}>
                    {exp.chaos_targets?.length ? exp.chaos_targets.join("; ") : exp.description}
                  </TableCell>
                  <TableCell className="text-right">
                    <Button
                      size="sm"
                      variant={running ? "accent" : "outline"}
                      disabled={busy || isStopping || (isRunning && !running)}
                      onClick={() => handleRun(exp.id)}
                    >
                      {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
                      Run
                    </Button>
                  </TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
        </Tooltip.Provider>
      </Panel>
    </div>
  );
}
