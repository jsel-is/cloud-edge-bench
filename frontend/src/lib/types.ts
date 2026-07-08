export type ExperimentStatus = "idle" | "running" | "completed" | "failed" | "stopped";
export type SlaStatus = "healthy" | "warning" | "critical";
export type NodeType = "cloud" | "edge" | "service";

export interface TopologyNode {
  id: string;
  label: string;
  type: NodeType;
  cpu_pct: number;
  memory_pct: number;
  pods: number;
  requests: number;
  utilization: number;
}

export interface TopologyEdge {
  id: string;
  source: string;
  target: string;
  type: string;
  latency_ms: number;
}

export interface NodeLoadCard {
  name: string;
  tier: string;
  cpu_pct: number;
  memory_pct: number;
  pods: number;
  network_util_pct: number;
  utilization: number;
}

export interface LatencyPoint {
  t: number;
  current: number;
  mean: number;
  p95: number;
  p99?: number;
}

export interface SuccessPoint {
  t: number;
  pct: number;
  request_rate: number;
}

export interface ClusterRow {
  service: string;
  node: string;
  namespace: string;
  replicas: string;
  cpu_pct: number;
  memory_pct: number;
  requests_per_sec: number;
  latency_ms: number;
  status: string;
}

export interface ExperimentInfo {
  id: string;
  name: string;
  description: string;
  duration_seconds: number;
  workload_profile?: string;
  network_profile?: string;
  chaos_events?: number;
  warmup_seconds?: number;
  workloads?: string[];
  nodes?: string[];
  pods?: string[];
  chaos_targets?: string[];
  focus_summary?: string;
}

export interface ActiveJob {
  job_id: string;
  experiment_id: string;
  name: string;
  status: string;
  started_at: number;
  duration_seconds: number;
  progress: number;
  samples: number | null;
  error: string | null;
}

export interface DashboardSnapshot {
  timestamp: number;
  experiment: {
    id: string;
    name: string;
    status: ExperimentStatus;
  };
  experiments?: ExperimentInfo[];
  active_job?: ActiveJob | null;
  recent_jobs?: ActiveJob[];
  topology: {
    nodes: TopologyNode[];
    edges: TopologyEdge[];
    metadata: {
      num_nodes: number;
      num_edges: number;
      timestamp: number | null;
      cluster: string | null;
    };
  };
  node_load: NodeLoadCard[];
  latency: {
    current_ms: number;
    mean_ms: number;
    p95_ms: number;
    p99_ms?: number;
    available?: boolean;
    source?: string;
    history: LatencyPoint[];
  };
  success_rate: {
    pct: number;
    request_rate: number;
    error_rate: number;
    sla_status: SlaStatus;
    history: SuccessPoint[];
  };
  cluster_table: ClusterRow[];
  controllers?: ControllerSnapshot;
}

export type ControllerKind = "baseline" | "kubernetes" | "rl" | "external";
export type ControllerStatus =
  | "available"
  | "connected"
  | "disconnected"
  | "running"
  | "failed";
export type ControllerMode = "stopped" | "dry-run" | "active";

export interface ControllerCard {
  id: string;
  name: string;
  kind: ControllerKind;
  status: ControllerStatus;
  supported_actions: string[];
  observation_input: string;
  last_decision_time: number | null;
  selected: boolean;
  active: boolean;
}

export interface ControllerConfig {
  controller_name?: string;
  endpoint_url?: string;
  observation_type?: string;
  action_type?: string;
  decision_interval_seconds?: number;
  target_namespace?: string;
  target_workloads?: string[];
  target_services?: string[];
  min_replicas?: number;
  max_replicas?: number;
  scaling_policy?: "step" | "utilization";
  target_cpu_util_pct?: number;
  timeout_ms?: number;
  fallback_policy?: string;
  cooldown_seconds?: number;
}

export interface ControllerMonitor {
  active_controller: string | null;
  mode: ControllerMode;
  last_observation_timestamp: string | null;
  last_action: string | null;
  target_service: string | null;
  previous_replicas: number | null;
  new_replicas: number | null;
  action_accepted: boolean | null;
  rejection_reason: string | null;
  controller_latency_ms: number | null;
  encoder_latency_ms?: number | null;
  embedding_dim?: number | null;
  reward_preview: number | null;
  sla_status: SlaStatus;
}

export interface ControllerTimelineRow {
  timestamp: string;
  service: string;
  observation_type: string;
  action: string;
  old_replicas: string;
  new_replicas: string;
  latency_ms: string;
  success_rate: string;
  sla_status: string;
  accepted: string;
  rejection_reason?: string;
  mode: string;
}

export interface WorkloadCatalogEntry {
  id: string;
  label: string;
  entry_pods: string[];
  services: string[];
  aliases?: string[];
}

export interface ControllerSnapshot {
  controllers: ControllerCard[];
  selected_id: string;
  config: ControllerConfig;
  workload_catalog?: WorkloadCatalogEntry[];
  resolved_target_services?: string[];
  resolved_target_workloads?: string[];
  mode: ControllerMode;
  monitor: ControllerMonitor;
  validation_errors: string[];
  timeline: ControllerTimelineRow[];
  latency_history: number[];
  agent_training?: AgentTrainingInfo | null;
}

export interface AgentTrainingInfo {
  reachable: boolean;
  endpoint?: string;
  controller?: string;
  device?: string;
  epsilon?: number;
  steps?: number;
  memory?: number;
  error?: string;
  checkpoint?: {
    path: string;
    exists: boolean;
    steps: number;
    epsilon: number;
    memory_size: number;
    last_loss: number | null;
    device: string;
  };
}

export interface DatasetItem {
  id: string;
  label: string;
  files: string[];
}

export interface DatasetGroup {
  id: "experiments" | "controllers" | "telemetry" | "offline_training";
  name: string;
  items?: DatasetItem[];
  files?: string[];
}

export interface DatasetCatalog {
  groups: DatasetGroup[];
}

export interface DatasetPayload {
  group: string;
  item: string | null;
  file: string;
  path: string;
  columns: string[];
  rows: Record<string, string>[];
  row_count: number;
  truncated: boolean;
}

export type RemediationActionType =
  | "scale_up"
  | "scale_down"
  | "maintain"
  | "inspect"
  | "stop_experiment"
  | "operational";

export interface Remediation {
  id: string;
  title: string;
  reason: string;
  action_type: RemediationActionType | string;
  target_service: string;
  confidence: number;
  manual_steps: string[];
}

export interface AdvisorAnalysis {
  summary: string;
  severity: "healthy" | "warning" | "critical";
  remediations: Remediation[];
  provider: string;
  model: string;
  fallback: boolean;
}

export interface AdvisorHealth {
  provider: string;
  base_url: string;
  model: string;
  timeout_seconds: number;
  reachable: boolean;
  error?: string;
  models?: string[];
  managed?: boolean;
  pid?: number | null;
}

export interface AdvisorOllamaStatus {
  reachable: boolean;
  managed: boolean;
  pid: number | null;
  binary: string | null;
  error?: string;
}

export interface AdvisorChatMessage {
  role: "user" | "assistant";
  content: string;
  analysis?: AdvisorAnalysis;
  timestamp: number;
}
