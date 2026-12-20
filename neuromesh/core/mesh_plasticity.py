"""Multi-hop RF mesh graph with transitive connected components, hop distances, and bridge detection."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from neuromesh.core.types import RobotState, SynapseEdge

BASE_ANCHOR_ID = "BASE_N0"


@dataclass(slots=True)
class MeshConfig:
    """Configuration for RF mesh links and liveness decay."""

    tau_hb_s: float = 1.5
    theta_dead: float = 0.25


@dataclass
class MeshNetwork:
    """Maintains 1-hop RF edges and derived arbitrary-hop connected components & relay metrics."""

    config: MeshConfig = field(default_factory=MeshConfig)
    edges: dict[tuple[str, str], SynapseEdge] = field(default_factory=dict)
    neighbors: dict[str, list[str]] = field(default_factory=dict)
    components: list[list[str]] = field(default_factory=list)
    node_component: dict[str, int] = field(default_factory=dict)
    hop_to_base: dict[str, int] = field(default_factory=dict)
    base_component_robots: list[str] = field(default_factory=list)
    bridge_nodes: set[str] = field(default_factory=set)
    max_hop_to_base: int = 0
    total_links_formed: int = 0
    total_patches_shared: int = 0
    total_messages_relayed: int = 0

    @staticmethod
    def _edge_key(a: str, b: str) -> tuple[str, str]:
        return (a, b) if a < b else (b, a)

    def reset(self) -> None:
        self.edges.clear()
        self.neighbors.clear()
        self.components.clear()
        self.node_component.clear()
        self.hop_to_base.clear()
        self.base_component_robots.clear()
        self.bridge_nodes.clear()
        self.max_hop_to_base = 0
        self.total_links_formed = 0
        self.total_patches_shared = 0
        self.total_messages_relayed = 0

    def update(
        self,
        physical_edges: list[tuple[str, str, float]],
        robots: dict[str, RobotState],
        timestamp_s: float,
        dt: float,
        base_id: str | None = BASE_ANCHOR_ID,
    ) -> list[tuple[str, str]]:
        """Update active edges, decay missing edges, and recompute multi-hop topology."""
        valid_ids = set(robots.keys())
        if base_id is not None:
            valid_ids.add(base_id)

        decay = math.exp(-max(0.0, dt) / max(self.config.tau_hb_s, 1e-6))
        seen_keys: set[tuple[str, str]] = set()
        newly_formed: list[tuple[str, str]] = []

        for a, b, dist_m in physical_edges:
            if a not in valid_ids or b not in valid_ids:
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

        # Build adjacency over robots + optional fixed base anchor
        adj: dict[str, list[str]] = {nid: [] for nid in valid_ids}
        for edge in self.edges.values():
            adj[edge.src_id].append(edge.dst_id)
            adj[edge.dst_id].append(edge.src_id)
        self.neighbors = adj

        # 1) Multi-hop BFS from base anchor (arbitrary hop count)
        hop_map: dict[str, int] = {nid: 999 for nid in valid_ids}
        if base_id is not None and base_id in adj:
            hop_map[base_id] = 0
            q: deque[str] = deque([base_id])
            while q:
                cur = q.popleft()
                ch = hop_map[cur]
                for nbr in adj[cur]:
                    if hop_map[nbr] > ch + 1:
                        hop_map[nbr] = ch + 1
                        q.append(nbr)
        self.hop_to_base = hop_map

        # Annotate edge hop rank for visualization
        for edge in self.edges.values():
            ha = hop_map.get(edge.src_id, 999)
            hb = hop_map.get(edge.dst_id, 999)
            edge.hop_rank = max(ha, hb) if max(ha, hb) < 999 else 0

        # 2) Connected components (robots can talk transitively across ANY number of relays!)
        visited: set[str] = set()
        comps: list[list[str]] = []
        node_comp: dict[str, int] = {}
        base_comp_robots: list[str] = []

        for nid in sorted(valid_ids):
            if nid in visited:
                continue
            cid = len(comps)
            comp_nodes: list[str] = []
            q_c: deque[str] = deque([nid])
            visited.add(nid)
            has_base = False
            while q_c:
                cur = q_c.popleft()
                if cur == base_id:
                    has_base = True
                else:
                    comp_nodes.append(cur)
                node_comp[cur] = cid
                for nbr in adj[cur]:
                    if nbr not in visited:
                        visited.add(nbr)
                        q_c.append(nbr)
            if comp_nodes:
                comps.append(comp_nodes)
                if has_base:
                    base_comp_robots = comp_nodes

        self.components = comps
        self.node_component = node_comp
        self.base_component_robots = base_comp_robots

        # 3) Articulation-point (bridge node) detection — O(V + E) Tarjan DFS
        self.bridge_nodes = self._find_articulation_points(adj, exclude_id=base_id)

        # 4) Sync derived fields onto RobotState
        max_h = 0
        for rid, robot in robots.items():
            h = hop_map.get(rid, 999)
            robot.hop_to_base = h
            robot.is_bridge_node = rid in self.bridge_nodes
            robot.component_id = node_comp.get(rid, -1)
            if h < 999 and h > max_h:
                max_h = h
        self.max_hop_to_base = max_h
        return newly_formed

    @staticmethod
    def _find_articulation_points(
        adj: dict[str, list[str]], exclude_id: str | None = None
    ) -> set[str]:
        disc: dict[str, int] = {}
        low: dict[str, int] = {}
        parent: dict[str, str | None] = {}
        bridges: set[str] = set()
        timer = [0]

        def dfs(u: str) -> None:
            disc[u] = low[u] = timer[0]
            timer[0] += 1
            children = 0
            for v in adj[u]:
                if v not in disc:
                    children += 1
                    parent[v] = u
                    dfs(v)
                    low[u] = min(low[u], low[v])
                    if parent[u] is None and children > 1:
                        bridges.add(u)
                    if parent[u] is not None and low[v] >= disc[u]:
                        bridges.add(u)
                elif v != parent[u]:
                    low[u] = min(low[u], disc[v])

        for nid in adj:
            if nid not in disc:
                parent[nid] = None
                dfs(nid)
        if exclude_id is not None:
            bridges.discard(exclude_id)
        return bridges

    def robot_neighbors(self, rid: str, exclude_id: str | None = BASE_ANCHOR_ID) -> list[str]:
        """Return 1-hop robot neighbor IDs (excluding fixed base anchor)."""
        nbrs = self.neighbors.get(rid, ())
        if exclude_id is None:
            return list(nbrs)
        return [n for n in nbrs if n != exclude_id]

    def component_peers(self, rid: str) -> list[str]:
        """Return ALL robot IDs transitively reachable from rid through any number of relays."""
        cid = self.node_component.get(rid)
        if cid is None:
            return []
        for comp in self.components:
            if rid in comp:
                return [p for p in comp if p != rid]
        return []

    def record_multihop_delivery(self, src_id: str, dst_id: str, robots: dict[str, RobotState]) -> int:
        """Count relay hops used when a message crosses 2+ edges in a connected component."""
        if src_id == dst_id:
            return 0
        # Quick BFS path length to attribute forwarded messages to intermediate relays
        q: deque[tuple[str, list[str]]] = deque([(src_id, [src_id])])
        seen = {src_id}
        while q:
            cur, path = q.popleft()
            if cur == dst_id:
                relays = [nid for nid in path[1:-1] if nid in robots]
                for rid in relays:
                    robots[rid].messages_relayed += 1
                self.total_messages_relayed += len(relays)
                return len(relays)
            for nbr in self.neighbors.get(cur, ()):
                if nbr not in seen:
                    seen.add(nbr)
                    q.append((nbr, path + [nbr]))
        return 0

    def active_edge_list(self) -> list[SynapseEdge]:
        return list(self.edges.values())
