"""Configuration models and YAML loaders."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass


class NodeResources(BaseModel):
    cpu: str = "2"
    memory: str = "4Gi"
    gpu: str = "0"


class NodeNetwork(BaseModel):
    bandwidth_mbps: float = 1000.0
    base_latency_ms: float = 10.0
    jitter_ms: float = 1.0
    packet_loss_pct: float = 0.0


class TopologyNode(BaseModel):
    name: str
    role: str
    labels: dict[str, str] = Field(default_factory=dict)
    resources: NodeResources = Field(default_factory=NodeResources)
    network: NodeNetwork = Field(default_factory=NodeNetwork)
    proximity: dict[str, float] = Field(default_factory=dict)


class ProximityEdge(BaseModel):
    source: str
    target: str
    weight: float


class NetworkProfile(BaseModel):
    latency_ms: float = 0.0
    jitter_ms: float = 0.0
    loss_pct: float = 0.0
    bandwidth_mbps: float = 0.0


class TopologyConfig(BaseModel):
    cluster_name: str = "cloud-edge-bench"
    namespace: str = "cloud-edge-bench"
    cloud_nodes: list[TopologyNode] = Field(default_factory=list)
    edge_nodes: list[TopologyNode] = Field(default_factory=list)
    proximity_edges: list[ProximityEdge] = Field(default_factory=list)
    network_profiles: dict[str, NetworkProfile] = Field(default_factory=dict)
    placement: dict[str, list[str]] = Field(default_factory=dict)

    @property
    def all_nodes(self) -> list[TopologyNode]:
        return self.cloud_nodes + self.edge_nodes


class ChaosAction(BaseModel):
    type: str
    target: str
    start_after: int = 0
    duration: int = 60
    intensity: float | None = None
    latency_ms: float | None = None
    jitter_ms: float | None = None
    loss_pct: float | None = None
    recovery: bool = False


class ExperimentScenario(BaseModel):
    name: str
    description: str = ""
    duration_seconds: int = 600
    warmup_seconds: int = 60
    sample_interval_seconds: int = 5
    workload_profile: str = "constant"
    workload_params: dict[str, Any] = Field(default_factory=dict)
    chaos: list[ChaosAction] = Field(default_factory=list)
    network_profile: str = "default"
    services: list[str] = Field(default_factory=list)


class ExperimentConfig(BaseModel):
    defaults: dict[str, Any] = Field(default_factory=dict)
    experiments: dict[str, ExperimentScenario] = Field(default_factory=dict)


class MetricQuery(BaseModel):
    query: str
    name: str
    unit: str = ""


class TelemetryConfig(BaseModel):
    prometheus_url: str = "http://localhost:9090"
    scrape_interval: str = "5s"
    query_timeout: str = "10s"
    node_metrics: list[MetricQuery] = Field(default_factory=list)
    network_metrics: list[MetricQuery] = Field(default_factory=list)
    application_metrics: list[MetricQuery] = Field(default_factory=list)
    cluster_metrics: list[MetricQuery] = Field(default_factory=list)
    vpa_metrics: list[MetricQuery] = Field(default_factory=list)
    storage_base_dir: str = "storage"
    snapshot_interval_seconds: int = 5


class GraphConfig(BaseModel):
    node_feature_dim: int = 32
    edge_feature_dim: int = 16
    service_feature_dim: int = 24
    max_nodes: int = 256
    max_edges: int = 1024
    temporal_window_seconds: int = 60
    smoothing_alpha: float = 0.3


class EncoderConfig(BaseModel):
    embedding_dim: int = 256
    num_heads: int = 8
    num_layers: int = 4
    dropout: float = 0.1
    ffn_dim: int = 512
    max_seq_len: int = 512
    node_input_dim: int = 32
    edge_input_dim: int = 16


class WorkloadConfig(BaseModel):
    profiles: dict[str, Any] = Field(default_factory=dict)
    services: dict[str, Any] = Field(default_factory=dict)


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CEB_",
        env_file=".env",
        extra="ignore",
    )

    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "storage"
    prometheus_url: str = "http://localhost:9090"
    frontend_probe_url: str = "http://localhost:8880"
    traffic_mode: str = "local"
    api_host: str = "0.0.0.0"
    api_port: int = 8081
    gui_port: int = 8501
    log_level: str = "INFO"
    device: str = "cpu"
    model_checkpoint: Path | None = None
    vpa_enabled: bool = False
    llm_provider: str = "ollama"
    llm_base_url: str = ""
    llm_model: str = "llama3.2"
    llm_timeout_seconds: float = 120.0


@lru_cache
def get_settings() -> AppSettings:
    return AppSettings()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_topology(path: Path | None = None) -> TopologyConfig:
    raw = load_yaml(path or PROJECT_ROOT / "infra" / "topology" / "topology.yaml")
    cluster = raw.get("cluster", {})
    nodes = raw.get("nodes", {})
    proximity = raw.get("proximity_graph", {})
    profiles = raw.get("network_profiles", {})

    cloud_nodes = [TopologyNode(**n) for n in nodes.get("cloud", [])]
    edge_nodes = [TopologyNode(**n) for n in nodes.get("edge", [])]

    proximity_edges: list[ProximityEdge] = []
    for edge in proximity.get("edges", []):
        if len(edge) == 3:
            proximity_edges.append(ProximityEdge(source=edge[0], target=edge[1], weight=edge[2]))

    network_profiles = {k: NetworkProfile(**v) for k, v in profiles.items()}

    return TopologyConfig(
        cluster_name=cluster.get("name", "cloud-edge-bench"),
        namespace=cluster.get("namespace", "cloud-edge-bench"),
        cloud_nodes=cloud_nodes,
        edge_nodes=edge_nodes,
        proximity_edges=proximity_edges,
        network_profiles=network_profiles,
        placement=raw.get("placement", {}),
    )


def load_experiments(experiments_dir: Path | None = None) -> ExperimentConfig:
    """Load experiment scenarios from individual YAML files."""
    directory = experiments_dir or PROJECT_ROOT / "experiments"
    defaults: dict[str, Any] = {
        "duration_seconds": 600,
        "warmup_seconds": 60,
        "sample_interval_seconds": 5,
        "namespace": "cloud-edge-bench",
        "output_dir": "storage/logs",
    }
    experiments: dict[str, ExperimentScenario] = {}

    for yaml_path in sorted(directory.glob("*.yaml")):
        if yaml_path.name.startswith("_"):
            continue
        raw = load_yaml(yaml_path)
        exp_id = yaml_path.stem
        if "experiment" in raw:
            raw = raw["experiment"]
        experiments[exp_id] = ExperimentScenario(**raw)

    return ExperimentConfig(defaults=defaults, experiments=experiments)


def load_telemetry(path: Path | None = None) -> TelemetryConfig:
    raw = load_yaml(path or PROJECT_ROOT / "telemetry" / "schemas" / "telemetry.yaml")
    prom = raw.get("prometheus", {})
    storage = raw.get("storage", {})

    def parse_metrics(section: list[dict[str, str]]) -> list[MetricQuery]:
        return [MetricQuery(**m) for m in section]

    return TelemetryConfig(
        prometheus_url=get_settings().prometheus_url,
        scrape_interval=prom.get("scrape_interval", "5s"),
        query_timeout=prom.get("query_timeout", "10s"),
        node_metrics=parse_metrics(prom.get("node_metrics", [])),
        network_metrics=parse_metrics(prom.get("network_metrics", [])),
        application_metrics=parse_metrics(prom.get("application_metrics", [])),
        cluster_metrics=parse_metrics(prom.get("cluster_metrics", [])),
        vpa_metrics=parse_metrics(prom.get("vpa_metrics", [])),
        storage_base_dir=storage.get("base_dir", "storage"),
        snapshot_interval_seconds=storage.get("snapshot_interval_seconds", 5),
    )


def load_graph_config(path: Path | None = None) -> GraphConfig:
    raw = load_yaml(path or PROJECT_ROOT / "telemetry" / "schemas" / "telemetry.yaml")
    return GraphConfig(**raw.get("graph", {}))


def load_encoder_config(path: Path | None = None) -> EncoderConfig:
    raw = load_yaml(path or PROJECT_ROOT / "telemetry" / "schemas" / "telemetry.yaml")
    graph = raw.get("graph", {})
    encoder = raw.get("encoder", {})
    return EncoderConfig(
        node_input_dim=graph.get("node_feature_dim", 32),
        edge_input_dim=graph.get("edge_feature_dim", 16),
        **encoder,
    )


def load_workloads(path: Path | None = None) -> WorkloadConfig:
    raw = load_yaml(path or PROJECT_ROOT / "traffic" / "profiles" / "workloads.yaml")
    profiles = raw.get("traffic_profiles")
    if profiles is None:
        # Legacy layouts
        profiles = raw.get("locust", {}).get("profiles", {})
    return WorkloadConfig(
        profiles=profiles or {},
        services=raw.get("services", {}),
    )
