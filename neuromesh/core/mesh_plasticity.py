"""Lean 1-hop RF mesh graph with continuous-time liveness decay."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from neuromesh.core.types import RobotState, SynapseEdge


@dataclass(slots=True)
class MeshConfig:
    """Configuration for 1-hop RF neighbor graph."""

    tau_hb_s: float = 1.5
    theta_dead: float = 0.25


@dataclass
class MeshNetwork:
    """Maintains active 1-hop RF links and fast neighbor lookups."""

    config: MeshConfig = field(default_factory=MeshConfig)
    edges: dict[tuple[str, str], SynapseEdge] = field(default_factory=dict)
    neighbors: dict[str, list[str]] = field(default_factory=dict)
    total_links_formed: int = 0
    total_patches_shared: int = 0

    @staticmethod
    def _edge_key(a: str, b: str) -> tuple[str, str]:
        return (a, b) if a < b else (b, a)

    def reset(self) -> None:
        self.edges.clear()
        self.neighbors.clear()
        self.total_links_formed = 0
        self.total_patches_shared = 0

    def update(
        self,
        physical_edges: list[tuple[str, str, float]],
        robots: dict[str, RobotState],
        timestamp_s: float,
        dt: float,
    ) -> list[tuple[str, str]]:
        """Update active edges, decay missing edges, and return newly formed edge keys."""
        decay = math.exp(-max(0.0, dt) / max(self.config.tau_hb_s, 1e-6))
        seen_keys: set[tuple[str, str]] = set()
        newly_formed: list[tuple[str, str]] = []

        for a, b, dist_m in physical_edges:
            if a not in robots or b not in robots:
                continue
            key = self._edge_key(a, b)
            seen_keys.add(key)
            edge = self.edges.get(key)
            if edge is None:
                self.edges[key] = SynapseEdge(
                    src_id=key[0],
                    dst_id=key[1],
                    liveness=1.0,
                    distance_m=dist_m,
                    last_active_t=timestamp_s,
                )
                newly_formed.append(key)
                self.total_links_formed += 1
            else:
                edge.liveness = 1.0
                edge.distance_m = dist_m
                edge.last_active_t = timestamp_s

        for key in list(self.edges.keys()):
            if key in seen_keys:
                continue
            edge = self.edges[key]
            edge.liveness *= decay
            if edge.liveness < self.config.theta_dead:
                del self.edges[key]

        adj: dict[str, list[str]] = {rid: [] for rid in robots}
        for edge in self.edges.values():
            adj[edge.src_id].append(edge.dst_id)
            adj[edge.dst_id].append(edge.src_id)
        self.neighbors = adj
        return newly_formed

    def active_edge_list(self) -> list[SynapseEdge]:
        return list(self.edges.values())
