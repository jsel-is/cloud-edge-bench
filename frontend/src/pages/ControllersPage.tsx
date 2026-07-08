import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  CheckCircle2,
  Link2,
  Loader2,
  Play,
  RotateCcw,
  Save,
  ShieldCheck,
  Square,
  TestTube2,
  XCircle,
} from "lucide-react";
import { Panel } from "@/components/shared/Panel";
import { FALLBACK_WORKLOAD_CATALOG, WorkloadPicker } from "@/components/controllers/WorkloadPicker";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { cn, formatTime } from "@/lib/utils";
import type {
  ClusterRow,
  ControllerConfig,
  ControllerSnapshot,
  ControllerStatus,
} from "@/lib/types";

interface ControllersPageProps {
  data?: ControllerSnapshot;
  clusterRows?: ClusterRow[];
}

interface ActionLogEntry {
  id: number;
  action: string;
  ok: boolean;
  at: number;
  summary: string;
  details: Record<string, unknown>;
}

async function apiPostJson(path: string): Promise<Record<string, unknown>> {
  const r = await fetch(path, { method: "POST" });
  const body = (await r.json().catch(() => ({}))) as Record<string, unknown> & { detail?: string };
  if (!r.ok) throw new Error(String(body.detail ?? `HTTP ${r.status}`));
  return body;
}

async function apiSelect(id: string) {
  const r = await fetch("/api/controllers/select", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ controller_id: id }),
  });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.detail ?? `HTTP ${r.status}`);
  return body as Record<string, unknown>;
}

async function apiSave(id: string, config: ControllerConfig) {
  const r = await fetch(`/api/controllers/config/${id}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config),
  });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.detail ?? `HTTP ${r.status}`);
  return body as Record<string, unknown>;
}

const LIFECYCLE_ACTIONS = [
  {
    id: "connect",
    label: "Connect",
    hint: "Check agent endpoint health",
    icon: Link2,
    variant: "outline" as const,
  },
  {
    id: "validate",
    label: "Validate",
    hint: "Verify config and action space",
    icon: ShieldCheck,
    variant: "outline" as const,
  },
  {
    id: "start",
    label: "Start",
    hint: "Begin scaling loop (applies actions)",
    icon: Play,
    variant: "default" as const,
  },
  {
    id: "stop",
    label: "Stop",
    hint: "Stop sending actions to cluster",
    icon: Square,
    variant: "secondary" as const,
  },
  {
    id: "dry-run",
    label: "Dry Run",
    hint: "Decide without applying replicas",
    icon: TestTube2,
    variant: "outline" as const,
  },
  {
    id: "reset",
    label: "Reset",
    hint: "Clear controller state and history",
    icon: RotateCcw,
    variant: "ghost" as const,
  },
  {
    id: "save-checkpoint",
    label: "Save Agent",
    hint: "Persist Dueling DDQN weights to disk",
    icon: Save,
    variant: "outline" as const,
  },
  {
    id: "reset-agent",
    label: "Reset Agent",
    hint: "Fresh training: ε=1, empty replay, new weights",
    icon: RotateCcw,
    variant: "destructive" as const,
  },
];

function statusBadge(status: ControllerStatus) {
  if (status === "running") return "running";
  if (status === "connected") return "healthy";
  if (status === "failed") return "critical";
  if (status === "disconnected") return "warning";
  return "default";
}

function summarizeAction(action: string, result: Record<string, unknown>): string {
  switch (action) {
    case "connect":
      return result.connected
        ? `Connected (${result.latency_ms ?? "?"} ms)`
        : `Failed: ${result.message ?? "unreachable"}`;
    case "validate":
      return result.valid
        ? "Configuration valid"
        : `Invalid: ${((result.errors as string[]) ?? []).join(", ")}`;
    case "start":
      return result.ok ? `Controller started (${result.mode})` : String(result.message ?? "Start failed");
    case "stop":
      return "Controller stopped";
    case "dry-run":
      return result.ok ? `Dry-run active (${result.mode})` : String(result.message ?? "Dry-run failed");
    case "reset":
      return "Controller state reset";
    case "save-checkpoint":
      return result.saved
        ? `Checkpoint saved (${result.steps ?? "?"} steps)`
        : "Checkpoint save failed";
    case "reset-agent":
      return result.reset
        ? `Agent reset (ε=${result.epsilon ?? "?"}, steps=${result.steps ?? 0})`
        : "Agent reset failed";
    default:
      return "Done";
  }
}

export function ControllersPage({ data, clusterRows = [] }: ControllersPageProps) {
  const snapshot = data ?? emptySnapshot();
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [actionLog, setActionLog] = useState<ActionLogEntry[]>([]);
  const [draft, setDraft] = useState<ControllerConfig>(snapshot.config);
  const draftDirtyRef = useRef(false);
  const lastSelectedIdRef = useRef(snapshot.selected_id);
  const logId = useCallback(() => Date.now(), []);

  const serverConfigKey = useMemo(
    () => JSON.stringify(snapshot.config ?? {}),
    [snapshot.config],
  );

  const patchDraft = useCallback((patch: Partial<ControllerConfig>) => {
    draftDirtyRef.current = true;
    setDraft((prev) => ({ ...prev, ...patch }));
  }, []);

  useEffect(() => {
    if (snapshot.selected_id !== lastSelectedIdRef.current) {
      lastSelectedIdRef.current = snapshot.selected_id;
      draftDirtyRef.current = false;
      setDraft(snapshot.config);
      return;
    }
    if (!draftDirtyRef.current) {
      setDraft(snapshot.config);
    }
  }, [serverConfigKey, snapshot.selected_id, snapshot.config]);

  const deployedServices = useMemo(
    () =>
      clusterRows
        .filter((row) => row.status === "Running" || /^\d+\/\d+$/.test(row.replicas))
        .map((row) => row.service),
    [clusterRows],
  );

  const workloadCatalog =
    snapshot.workload_catalog && snapshot.workload_catalog.length > 0
      ? snapshot.workload_catalog
      : FALLBACK_WORKLOAD_CATALOG;

  const previewServices = useMemo(() => {
    const ids = (draft.target_workloads ?? []).map((w) => w.trim().toLowerCase()).filter(Boolean);
    if (!ids.length) return [];
    const names = new Set<string>();
    for (const raw of ids) {
      const entry =
        workloadCatalog.find((w) => w.id === raw) ??
        workloadCatalog.find((w) => w.aliases?.includes(raw));
      entry?.services.forEach((s) => names.add(s));
    }
    return [...names].sort();
  }, [draft.target_workloads, workloadCatalog]);

  const resolvedServices =
    (snapshot.resolved_target_services?.length ?? 0) > 0
      ? snapshot.resolved_target_services!
      : previewServices;

  const pushLog = useCallback(
    (action: string, ok: boolean, summary: string, details: Record<string, unknown>) => {
      setActionLog((prev) => [
        { id: logId(), action, ok, at: Date.now() / 1000, summary, details },
        ...prev.slice(0, 7),
      ]);
    },
    [logId],
  );

  const run = useCallback(
    async (action: string) => {
      setBusyAction(action);
      try {
        const result = await apiPostJson(`/api/controllers/${action}`);
        pushLog(action, true, summarizeAction(action, result), result);
      } catch (e) {
        const message = e instanceof Error ? e.message : "Action failed";
        pushLog(action, false, message, { error: message });
      } finally {
        setBusyAction(null);
      }
    },
    [pushLog],
  );

  const monitor = snapshot.monitor;
  const agent = snapshot.agent_training;
  const ckpt = agent?.checkpoint;
  const isRunning = snapshot.mode === "active" || snapshot.mode === "dry-run";
  const isExternalAgent = ["dueling_ddqn", "ppo", "sac", "offline_rl"].includes(snapshot.selected_id);
  const latestLog = actionLog[0];

  return (
    <div className="space-y-2 animate-fade-in">
      {latestLog && (
        <div
          className={cn(
            "flex items-start gap-3 rounded-md border px-4 py-3 text-sm",
            latestLog.ok
              ? "border-healthy/25 bg-healthy/10 text-foreground"
              : "border-critical/25 bg-critical/10 text-critical",
          )}
        >
          {latestLog.ok ? (
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-healthy" />
          ) : (
            <XCircle className="mt-0.5 h-4 w-4 shrink-0" />
          )}
          <div className="min-w-0 flex-1">
            <p className="font-medium capitalize">{latestLog.action.replace("-", " ")}</p>
            <p className={cn("mt-0.5", latestLog.ok ? "text-muted-foreground" : "")}>{latestLog.summary}</p>
          </div>
          <Badge variant={latestLog.ok ? "healthy" : "critical"}>
            {latestLog.ok ? "Success" : "Failed"}
          </Badge>
        </div>
      )}

      <div className="grid grid-cols-1 gap-2 xl:grid-cols-[minmax(0,1fr)_360px]">
        <Panel title="Controller Selection" subtitle="One active controller at a time">
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
            {snapshot.controllers.map((ctrl) => (
              <button
                key={ctrl.id}
                type="button"
                disabled={busyAction !== null || isRunning}
                onClick={async () => {
                  setBusyAction("select");
                  try {
                    const result = await apiSelect(ctrl.id);
                    pushLog("select", true, `Selected ${ctrl.name}`, result);
                  } catch (e) {
                    pushLog("select", false, String(e), {});
                  } finally {
                    setBusyAction(null);
                  }
                }}
                className={cn(
                  "rounded-md border px-3 py-3 text-left transition-colors",
                  ctrl.selected
                    ? "border-accent/35 bg-accent/5"
                    : "border-border hover:bg-muted/40",
                  isRunning && !ctrl.selected && "opacity-50",
                )}
              >
                <div className="flex items-center justify-between gap-2">
                  <p className="text-sm font-medium">{ctrl.name}</p>
                  <Badge variant={statusBadge(ctrl.status)}>{ctrl.status}</Badge>
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  {ctrl.kind} · {ctrl.observation_input}
                </p>
              </button>
            ))}
          </div>
        </Panel>

        <Panel title="Live Status" subtitle={`Mode: ${snapshot.mode}`}>
          <dl className="space-y-2 text-sm">
            <StatusRow label="Connection" value={snapshot.controllers.find((c) => c.selected)?.status ?? "—"} />
            <StatusRow label="Health" value={<Badge variant={monitor.sla_status}>{monitor.sla_status}</Badge>} />
            <StatusRow label="Last inference" value={formatDecisionTime(monitor.last_observation_timestamp)} />
            <StatusRow label="Last action" value={monitor.last_action ?? "—"} />
            <StatusRow label="Target" value={monitor.target_service ?? "—"} />
            <StatusRow
              label="Replicas"
              value={
                monitor.previous_replicas != null
                  ? `${monitor.previous_replicas} → ${monitor.new_replicas ?? "—"}`
                  : "—"
              }
            />
            <StatusRow
              label="Decision latency"
              value={
                monitor.controller_latency_ms != null ? `${monitor.controller_latency_ms} ms` : "—"
              }
            />
            {monitor.embedding_dim != null && (
              <StatusRow label="Observation" value={`${monitor.embedding_dim}-dim embedding`} />
            )}
            {monitor.encoder_latency_ms != null && (
              <StatusRow label="Encoder latency" value={`${monitor.encoder_latency_ms} ms`} />
            )}
            <StatusRow
              label="Result"
              value={
                monitor.action_accepted == null ? (
                  "—"
                ) : monitor.action_accepted ? (
                  <span className="text-healthy">Accepted</span>
                ) : (
                  <span className="text-critical">Rejected</span>
                )
              }
            />
            {monitor.rejection_reason && (
              <StatusRow label="Reason" value={monitor.rejection_reason} />
            )}
          </dl>
        </Panel>
      </div>

      <div className="grid grid-cols-1 gap-2 lg:grid-cols-[1fr_320px_280px]">
        <Panel title="Configuration" subtitle={snapshot.selected_id}>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            <Field label="controller_name" value={draft.controller_name ?? ""} onChange={(v) => patchDraft({ controller_name: v })} />
            <Field label="endpoint_url" value={draft.endpoint_url ?? ""} onChange={(v) => patchDraft({ endpoint_url: v })} />
            <Field label="observation_type" value={draft.observation_type ?? "embedding"} onChange={(v) => patchDraft({ observation_type: v })} />
            <Field label="decision_interval_seconds" value={String(draft.decision_interval_seconds ?? 10)} onChange={(v) => patchDraft({ decision_interval_seconds: Number(v) })} />
            <Field label="target_namespace" value={draft.target_namespace ?? ""} onChange={(v) => patchDraft({ target_namespace: v })} />

            <WorkloadPicker
              catalog={workloadCatalog}
              selected={draft.target_workloads ?? []}
              onChange={(target_workloads) => patchDraft({ target_workloads })}
              deployedServices={deployedServices}
            />

            <details className="col-span-full rounded-md border border-border bg-muted/10 px-3 py-2">
              <summary className="cursor-pointer text-[11px] text-muted-foreground">
                Advanced: override individual services
              </summary>
              <div className="mt-2">
                <Field
                  label="target_services"
                  value={(draft.target_services ?? []).join(", ")}
                  onChange={(v) =>
                    patchDraft({
                      target_services: v.split(",").map((s) => s.trim()).filter(Boolean),
                    })
                  }
                />
              </div>
            </details>

            {resolvedServices.length > 0 && snapshot.mode !== "stopped" && (
              <p className="col-span-full text-[11px] text-muted-foreground">
                Live resolved targets:{" "}
                <span className="text-foreground">{resolvedServices.join(", ")}</span>
              </p>
            )}
            <Field label="min_replicas" value={String(draft.min_replicas ?? 1)} onChange={(v) => patchDraft({ min_replicas: Number(v) })} />
            <Field label="max_replicas (K)" value={String(draft.max_replicas ?? 10)} onChange={(v) => patchDraft({ max_replicas: Number(v) })} />
            <SelectField
              label="scaling_policy"
              value={draft.scaling_policy ?? "step"}
              options={[
                { value: "step", label: "step (±1 replica)" },
                { value: "utilization", label: "utilization (1→K from load)" },
              ]}
              onChange={(v) => patchDraft({ scaling_policy: v as ControllerConfig["scaling_policy"] })}
            />
            {(draft.scaling_policy ?? "step") === "utilization" && (
              <Field
                label="target_cpu_util_pct"
                value={String(draft.target_cpu_util_pct ?? 70)}
                onChange={(v) => patchDraft({ target_cpu_util_pct: Number(v) })}
              />
            )}
            <Field label="timeout_ms" value={String(draft.timeout_ms ?? 1000)} onChange={(v) => patchDraft({ timeout_ms: Number(v) })} />
          </div>
          <Button
            variant="outline"
            size="sm"
            className="mt-4"
            disabled={busyAction !== null}
            onClick={async () => {
              setBusyAction("save-config");
              try {
                const result = await apiSave(snapshot.selected_id, draft);
                const saved = (result.config as ControllerConfig | undefined) ?? draft;
                draftDirtyRef.current = false;
                setDraft(saved);
                pushLog("save-config", true, "Configuration saved", result);
              } catch (e) {
                pushLog("save-config", false, String(e), {});
              } finally {
                setBusyAction(null);
              }
            }}
          >
            {busyAction === "save-config" ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
            Save configuration
          </Button>
        </Panel>

        <Panel title="Lifecycle" subtitle="Run in order: Connect → Validate → Start">
          <div className="flex flex-col gap-2">
            {LIFECYCLE_ACTIONS.map(({ id, label, hint, icon: Icon, variant }) => {
              const disabled =
                busyAction !== null ||
                (id === "start" && snapshot.mode === "active") ||
                (id === "dry-run" && snapshot.mode === "dry-run") ||
                (id === "stop" && snapshot.mode === "stopped") ||
                (id === "save-checkpoint" && !isExternalAgent) ||
                (id === "reset-agent" && !isExternalAgent);

              return (
                <div key={id} className="space-y-1">
                  <Button
                    variant={variant}
                    size="sm"
                    className="w-full justify-start"
                    disabled={disabled}
                    onClick={() => run(id)}
                  >
                    {busyAction === id ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Icon className="h-3.5 w-3.5" />
                    )}
                    {label}
                  </Button>
                  <p className="px-1 text-[10px] text-muted-foreground">{hint}</p>
                </div>
              );
            })}
          </div>
        </Panel>

        <Panel title="Agent Training" subtitle={agent?.reachable ? "External agent online" : "Start make agent"}>
          {!agent?.reachable ? (
            <p className="text-sm text-muted-foreground">
              Run <code className="text-foreground">make agent</code> then Connect. Checkpoint saves
              automatically every 50 decisions and on agent shutdown.
            </p>
          ) : (
            <dl className="space-y-2 text-sm">
              <StatusRow label="Steps" value={agent.steps ?? ckpt?.steps ?? "—"} />
              <StatusRow label="Epsilon" value={agent.epsilon ?? ckpt?.epsilon ?? "—"} />
              <StatusRow label="Replay memory" value={agent.memory ?? ckpt?.memory_size ?? "—"} />
              <StatusRow label="Device" value={agent.device ?? ckpt?.device ?? "—"} />
              <StatusRow
                label="Checkpoint"
                value={ckpt?.exists ? "On disk" : "Not yet saved"}
              />
              {ckpt?.path && (
                <dd className="break-all rounded-md bg-muted/40 p-2 font-mono text-[10px] text-muted-foreground">
                  {ckpt.path}
                </dd>
              )}
            </dl>
          )}
        </Panel>
      </div>

      {actionLog.length > 0 && (
        <Panel title="Action Output" subtitle="Results from lifecycle buttons">
          <div className="space-y-2">
            {actionLog.map((entry) => (
              <div
                key={entry.id}
                className="rounded-md border border-border bg-muted/20 px-3 py-2"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-medium capitalize">{entry.action.replace("-", " ")}</span>
                  <span className="text-[10px] text-muted-foreground">{formatTime(entry.at)}</span>
                </div>
                <p className={cn("mt-1 text-sm", entry.ok ? "text-foreground" : "text-critical")}>
                  {entry.summary}
                </p>
                <pre className="mt-2 max-h-24 overflow-auto rounded bg-background p-2 font-mono text-[10px] text-muted-foreground">
                  {JSON.stringify(entry.details, null, 2)}
                </pre>
              </div>
            ))}
          </div>
        </Panel>
      )}

      <Panel title="Decision Log" subtitle="Recent scaling decisions" noPadding>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Time</TableHead>
              <TableHead>Service</TableHead>
              <TableHead>Action</TableHead>
              <TableHead>Replicas</TableHead>
              <TableHead>Latency</TableHead>
              <TableHead>Status</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {snapshot.timeline.length === 0 ? (
              <TableRow>
                <TableCell colSpan={6} className="py-6 text-center text-sm text-muted-foreground">
                  No decisions yet — Connect, Validate, then Start or Dry Run
                </TableCell>
              </TableRow>
            ) : (
              snapshot.timeline.slice(0, 20).map((row, i) => (
                <TableRow key={`${row.timestamp}-${i}`} className="text-xs">
                  <TableCell>{formatTime(Number(row.timestamp))}</TableCell>
                  <TableCell>{row.service}</TableCell>
                  <TableCell>{row.action}</TableCell>
                  <TableCell>
                    {row.old_replicas} → {row.new_replicas}
                  </TableCell>
                  <TableCell>{row.latency_ms} ms</TableCell>
                  <TableCell>
                    <Badge variant={row.accepted === "True" || row.accepted === "true" ? "healthy" : "critical"}>
                      {row.accepted === "True" || row.accepted === "true" ? "Accepted" : "Rejected"}
                    </Badge>
                  </TableCell>
                </TableRow>
              ))
            )}
          </TableBody>
        </Table>
      </Panel>
    </div>
  );
}

function Field({
  label,
  value,
  onChange,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
}) {
  return (
    <label className="block space-y-1">
      <span className="text-[11px] text-muted-foreground">{label}</span>
      <Input value={value} onChange={(e) => onChange(e.target.value)} className="h-8 text-sm" />
    </label>
  );
}

function SelectField({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: string;
  options: { value: string; label: string }[];
  onChange: (v: string) => void;
}) {
  return (
    <label className="block space-y-1">
      <span className="text-[11px] text-muted-foreground">{label}</span>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="flex h-8 w-full rounded-md border border-input bg-background px-2 text-sm"
      >
        {options.map((opt) => (
          <option key={opt.value} value={opt.value}>
            {opt.label}
          </option>
        ))}
      </select>
    </label>
  );
}

function StatusRow({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex justify-between gap-4 border-b border-border pb-2 last:border-0">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="text-right text-sm font-medium">{value}</dd>
    </div>
  );
}

function formatDecisionTime(ts: string | null): string {
  if (!ts) return "—";
  const d = new Date(ts);
  return Number.isNaN(d.getTime()) ? ts : d.toLocaleTimeString();
}

function emptySnapshot(): ControllerSnapshot {
  return {
    controllers: [],
    selected_id: "hpa",
    config: {},
    mode: "stopped",
    monitor: {
      active_controller: null,
      mode: "stopped",
      last_observation_timestamp: null,
      last_action: null,
      target_service: null,
      previous_replicas: null,
      new_replicas: null,
      action_accepted: null,
      rejection_reason: null,
      controller_latency_ms: null,
      encoder_latency_ms: null,
      embedding_dim: null,
      reward_preview: null,
      sla_status: "healthy",
    },
    validation_errors: [],
    timeline: [],
    latency_history: [],
  };
}
