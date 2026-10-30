"""Dynamic graph construction from telemetry and topology."""

from __future__ import annotations

import time
from typing import Any

from telemetry.schemas.config import GraphConfig, TopologyConfig, load_graph_config, load_topology
from graph_builder.features import FeatureEngineer
from graph_builder.graph_snapshot import GraphEdge, GraphNode, GraphSnapshot, NodeType, SystemGraph
from common.logging import get_logger
from telemetry.collectors.collector import TelemetryCollector

logger = get_logger(__name__)


class GraphBuilder:
    """Build system state graphs from telemetry and topology."""

    NODE_FEATURE_NAMES = [
        "cpu_utilization",
        "memory_utilization",
        "disk_utilization",
        "pod_count",
        "load_average",
        "gpu_utilization",
        "network_rx_mbps",
        "network_tx_mbps",
    ]

    EDGE_FEATURE_NAMES = [
        "latency_ms",
        "jitter_ms",
        "bandwidth_mbps",
        "packet_loss_pct",
        "proximity",
        "hop_count",
        "link_utilization",
        "rtt_ms",
    ]

    SERVICE_FEATURE_NAMES = [
        "request_rate",
        "latency_p99",
        "latency_p50",
        "error_rate",
        "queue_length",
        "replicas",
        "replicas_available",
        "cpu_requests",
        "memory_requests_mb",
        "vpa_cpu_target",
        "vpa_memory_target_mb",
        "sla_violations",
    ]

    def __init__(
        self,
        topology: TopologyConfig | None = None,
        graph_config: GraphConfig | None = None,
        feature_engineer: FeatureEngineer | None = None,
        service_dependencies: list[tuple[str, str]] | None = None,
    ) -> None:
        self.topology = topology or load_topology()
        self.graph_config = graph_config or load_graph_config()
        self.feature_engineer = feature_engineer or FeatureEngineer(
            node_dim=self.graph_config.node_feature_dim,
            edge_dim=self.graph_config.edge_feature_dim,
            service_dim=self.graph_config.service_feature_dim,
        )
        self.service_dependencies = service_dependencies
        self._last_snapshot: GraphSnapshot | None = None

    def build_from_telemetry(
        self,
        telemetry: dict[str, Any],
        timestamp: float | None = None,
    ) -> SystemGraph:
        """Build graph from collected telemetry data."""
        ts = timestamp or time.time()
        nodes: list[GraphNode] = []
        edges: list[GraphEdge] = []

        node_metrics = telemetry.get("node_metrics", {})
        network_metrics = telemetry.get("network_metrics", {})
        app_metrics = telemetry.get("application_metrics", {})
        cluster_metrics = telemetry.get("cluster_metrics", {})
        vpa_metrics = telemetry.get("vpa_metrics", {})

        for node in self.topology.all_nodes:
            raw_features = self._extract_node_features(node.name, node_metrics, network_metrics)
            features = self.feature_engineer.process_node_features(raw_features)
            nodes.append(
                GraphNode(
                    id=f"node:{node.name}",
                    node_type=NodeType.CLOUD if node.role == "cloud" else NodeType.EDGE,
                    name=node.name,
                    features=features,
                    metadata={
                        "role": node.role,
                        "zone": node.labels.get("zone", ""),
                        "cpu_capacity": node.resources.cpu,
                        "memory_capacity": node.resources.memory,
                    },
                )
            )

        for edge in self.topology.proximity_edges:
            edge_features = self._build_link_features(
                edge.source,
                edge.target,
                edge.weight,
                node_metrics,
                network_metrics,
            )
            processed = self.feature_engineer.process_edge_features(edge_features)
            edges.append(
                GraphEdge(
                    source=f"node:{edge.source}",
                    target=f"node:{edge.target}",
                    edge_type="network_link",
                    features=processed,
                    metadata={"proximity": edge.weight},
                )
            )

        services = self._discover_services(app_metrics, cluster_metrics)
        for svc_name in services:
            svc_features = self._extract_service_features(
                svc_name, app_metrics, cluster_metrics, vpa_metrics
            )
            processed = self.feature_engineer.process_service_features(svc_features)
            # Pad service features to node_dim for uniform encoder input
            padded = processed + [0.0] * max(0, self.graph_config.node_feature_dim - len(processed))
            nodes.append(
                GraphNode(
                    id=f"service:{svc_name}",
                    node_type=NodeType.SERVICE,
                    name=svc_name,
                    features=padded[: self.graph_config.node_feature_dim],
                    metadata={"service": svc_name},
                )
            )
            placement_node = self._find_placement(svc_name, cluster_metrics)
            if placement_node:
                svc_edge_features = self._service_link_features(svc_name, placement_node, app_metrics)
                edges.append(
                    GraphEdge(
                        source=f"node:{placement_node}",
                        target=f"service:{svc_name}",
                        edge_type="placement",
                        features=self.feature_engineer.process_edge_features(svc_edge_features),
                        metadata={"placement": placement_node},
                    )
                )

        service_deps = self._service_dependencies()
        for src, dst in service_deps:
            if any(n.id == f"service:{src}" for n in nodes) and any(
                n.id == f"service:{dst}" for n in nodes
            ):
                edges.append(
                    GraphEdge(
                        source=f"service:{src}",
                        target=f"service:{dst}",
                        edge_type="service_call",
                        features=self.feature_engineer.process_edge_features(
                            {"latency_ms": 5.0, "request_rate": 1.0}
                        ),
                        metadata={"dependency": True},
                    )
                )

        global_features = self.feature_engineer.aggregate_global_features(
            [n.features for n in nodes],
            [e.features for e in edges],
        )

        snapshot = GraphSnapshot(
            timestamp=ts,
            nodes=nodes,
            edges=edges,
            global_features=global_features,
            metadata={
                "cluster": self.topology.cluster_name,
                "num_cloud_nodes": len(self.topology.cloud_nodes),
                "num_edge_nodes": len(self.topology.edge_nodes),
            },
        )
        self._last_snapshot = snapshot
        logger.info(
            "graph_built",
            nodes=snapshot.num_nodes,
            edges=snapshot.num_edges,
            timestamp=ts,
        )
        return SystemGraph(snapshot)

    async def build_live(self, collector: TelemetryCollector) -> SystemGraph:
        """Build graph from live telemetry collection."""
        telemetry = await collector.collect_all()
        return self.build_from_telemetry(telemetry)

    def get_last_snapshot(self) -> GraphSnapshot | None:
        """Return the most recently built snapshot."""
        return self._last_snapshot

    def _extract_node_features(
        self,
        node_name: str,
        node_metrics: dict[str, Any],
        network_metrics: dict[str, Any],
    ) -> dict[str, float]:
        """Extract raw node feature values."""
        features: dict[str, float] = {}
        for name in self.NODE_FEATURE_NAMES:
            key = f"{node_name}:{name}"
            if name in ("network_rx_mbps", "network_tx_mbps"):
                metric_key = "rx_bandwidth_mbps" if "rx" in name else "tx_bandwidth_mbps"
                features[name] = float(network_metrics.get(f"{node_name}:{metric_key}", 0.0))
            else:
                features[name] = float(node_metrics.get(key, node_metrics.get(name, 0.0)))
        return features

    def _build_link_features(
        self,
        source: str,
        target: str,
        proximity: float,
        node_metrics: dict[str, Any],
        network_metrics: dict[str, Any],
    ) -> dict[str, float]:
        """Build edge features for network links."""
        src_node = self._find_topology_node(source)
        tgt_node = self._find_topology_node(target)
        base_latency = 0.0
        if src_node and tgt_node:
            base_latency = (src_node.network.base_latency_ms + tgt_node.network.base_latency_ms) / 2

        link_key = f"{source}->{target}"
        return {
            "latency_ms": float(network_metrics.get(f"{link_key}:latency_ms", base_latency)),
            "jitter_ms": float(network_metrics.get(f"{link_key}:jitter_ms", 1.0)),
            "bandwidth_mbps": float(network_metrics.get(f"{link_key}:bandwidth_mbps", 100.0)),
            "packet_loss_pct": float(network_metrics.get(f"{link_key}:packet_loss_pct", 0.0)),
            "proximity": proximity,
            "hop_count": 1.0 if proximity > 0.5 else 2.0,
            "link_utilization": float(network_metrics.get(f"{link_key}:utilization", 0.0)),
            "rtt_ms": float(network_metrics.get(f"{link_key}:rtt_ms", base_latency * 2)),
        }

    def _extract_service_features(
        self,
        service: str,
        app_metrics: dict[str, Any],
        cluster_metrics: dict[str, Any],
        vpa_metrics: dict[str, Any],
    ) -> dict[str, float]:
        """Extract service-level features."""
        mem_req = float(cluster_metrics.get(f"{service}:memory_requests", 0.0))
        vpa_mem = float(vpa_metrics.get(f"{service}:vpa_memory_recommendation", 0.0))
        return {
            "request_rate": float(app_metrics.get(f"{service}:request_rate", 0.0)),
            "latency_p99": float(app_metrics.get(f"{service}:latency_p99", 0.0)),
            "latency_p50": float(app_metrics.get(f"{service}:latency_p50", 0.0)),
            "error_rate": float(app_metrics.get(f"{service}:error_rate", 0.0)),
            "queue_length": float(app_metrics.get(f"{service}:queue_length", 0.0)),
            "replicas": float(cluster_metrics.get(f"{service}:deployment_replicas", 1.0)),
            "replicas_available": float(cluster_metrics.get(f"{service}:replicas_available", 1.0)),
            "cpu_requests": float(cluster_metrics.get(f"{service}:cpu_requests", 0.0)),
            "memory_requests_mb": mem_req / (1024 * 1024) if mem_req else 0.0,
            "vpa_cpu_target": float(vpa_metrics.get(f"{service}:vpa_cpu_recommendation", 0.0)),
            "vpa_memory_target_mb": vpa_mem / (1024 * 1024) if vpa_mem else 0.0,
            "sla_violations": float(app_metrics.get(f"{service}:sla_violations", 0.0)),
        }

    def _find_topology_node(self, name: str):
        """Find topology node by name."""
        for node in self.topology.all_nodes:
            if node.name == name:
                return node
        return None

    def _discover_services(
        self,
        app_metrics: dict[str, Any],
        cluster_metrics: dict[str, Any],
    ) -> list[str]:
        """Discover services from metrics keys."""
        services: set[str] = set()
        for key in app_metrics:
            if ":" in key:
                services.add(key.split(":")[0])
        for key in cluster_metrics:
            if ":" in key:
                services.add(key.split(":")[0])
        default_services = [
            "frontend",
            "productcatalogservice",
            "recommendationservice",
            "cartservice",
            "checkoutservice",
            "paymentservice",
            "shippingservice",
            "currencyservice",
            "emailservice",
            "adservice",
            "redis",
        ]
        if not services:
            services.update(default_services)
        return sorted(services)

    def _find_placement(self, service: str, cluster_metrics: dict[str, Any]) -> str | None:
        """Find node where service is primarily placed."""
        for key, value in cluster_metrics.items():
            if service in key and "node" in key.lower() and value:
                parts = key.split(":")
                if len(parts) >= 2:
                    return parts[-1]
        for tier, svcs in self.topology.placement.items():
            if service in svcs:
                if tier == "cloud_services" and self.topology.cloud_nodes:
                    return self.topology.cloud_nodes[0].name
                if tier == "edge_services" and self.topology.edge_nodes:
                    return self.topology.edge_nodes[0].name
        if self.topology.cloud_nodes:
            return self.topology.cloud_nodes[0].name
        return None

    def _service_link_features(
        self,
        service: str,
        node: str,
        app_metrics: dict[str, Any],
    ) -> dict[str, float]:
        """Build features for service-to-node placement edges."""
        return {
            "latency_ms": float(app_metrics.get(f"{service}:latency_p50", 1.0)),
            "jitter_ms": 0.5,
            "bandwidth_mbps": float(app_metrics.get(f"{service}:request_rate", 0.0)),
            "packet_loss_pct": float(app_metrics.get(f"{service}:error_rate", 0.0)),
            "proximity": 1.0,
            "hop_count": 0.0,
            "link_utilization": 0.0,
            "rtt_ms": float(app_metrics.get(f"{service}:latency_p50", 1.0)) * 2,
        }

    def _service_dependencies(self) -> list[tuple[str, str]]:
        """Return known microservice dependency edges (Online Boutique)."""
        if self.service_dependencies is not None:
            return self.service_dependencies
        return [
            ("frontend", "productcatalogservice"),
            ("frontend", "cartservice"),
            ("frontend", "recommendationservice"),
            ("frontend", "currencyservice"),
            ("frontend", "adservice"),
            ("cartservice", "redis"),
            ("checkoutservice", "cartservice"),
            ("checkoutservice", "productcatalogservice"),
            ("checkoutservice", "currencyservice"),
            ("checkoutservice", "paymentservice"),
            ("checkoutservice", "shippingservice"),
            ("checkoutservice", "emailservice"),
            ("recommendationservice", "productcatalogservice"),
        ]
