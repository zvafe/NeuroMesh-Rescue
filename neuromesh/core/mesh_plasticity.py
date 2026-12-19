"""Dynamic RF mesh graph, continuous-time liveness lease attenuation, thermal- & SoC-gated stigmergic link plasticity, and spike routing."""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from neuromesh.core.types import (
    OccupancyPatch,
    PacketType,
    RobotHealthState,
    RobotState,
    SpikePacket,
    SynapseEdge,
    TargetSighting,
    Task,
)


@dataclass(slots=True)
class PlasticityConfig:
    """Parameters governing continuous-time liveness lease attenuation and stigmergic link plasticity."""

    tau_hb_s: float = 1.5
    theta_dead: float = 0.25
    w_init: float = 1.0
    w_min: float = 0.1
    w_max: float = 3.0
    eta_hebb: float = 0.15
    lambda_0: float = 0.04
    alpha_t: float = 25.0
    alpha_b: float = 2.0
    t_ambient_c: float = 25.0
    t_safe_c: float = 65.0
    t_lethal_c: float = 95.0
    plasticity_enabled: bool = True
    relay_reuse_enabled: bool = True
    norm_packet_scale: float = 5.0
    link_drop_prob: float = 0.0

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> PlasticityConfig:
        comm = cfg.get("comm", {})
        haz = cfg.get("hazards", {})
        return cls(
            tau_hb_s=float(comm.get("tau_hb_s", 1.5)),
            theta_dead=float(comm.get("theta_dead", 0.25)),
            t_ambient_c=float(haz.get("ambient_temp_c", 25.0)),
            t_safe_c=float(haz.get("temp_safe_c", 65.0)),
            t_lethal_c=float(haz.get("temp_lethal_c", 95.0)),
            link_drop_prob=float(comm.get("link_drop_prob", 0.0)),
        )


@dataclass(slots=True)
class ActivePulse:
    """Transient visual pulse recording a spike hop across an active edge."""

    src_id: str
    dst_id: str
    packet_type: PacketType
    timestamp_s: float


@dataclass
class MeshNetwork:
    """Decentralized synaptic mesh maintaining per-edge liveness, weights, and multi-hop gossip."""

    config: PlasticityConfig = field(default_factory=PlasticityConfig)
    portal_id: str = "portal"
    edges: dict[tuple[str, str], SynapseEdge] = field(default_factory=dict)
    _interval_delivered: dict[tuple[str, str], int] = field(default_factory=dict)
    _packet_queue: deque[SpikePacket] = field(default_factory=deque)
    _next_packet_id: int = 1
    _seen_flood_ids: dict[str, set[int]] = field(default_factory=dict)
    _peer_leased_tasks: dict[str, set[str]] = field(default_factory=dict)
    node_known_tasks: dict[str, dict[str, Task]] = field(default_factory=dict)
    node_hop_dist: dict[str, int] = field(default_factory=dict)
    pruned_events: list[tuple[float, str, str]] = field(default_factory=list)
    total_packets_routed: int = 0
    total_packets_delivered_portal: int = 0
    recent_pulses: deque[ActivePulse] = field(default_factory=lambda: deque(maxlen=250))

    def _edge_key(self, a: str, b: str) -> tuple[str, str]:
        return (a, b) if a < b else (b, a)

    def _can_transmit(self, robot: RobotState) -> bool:
        if robot.is_portal:
            return True
        if robot.health == RobotHealthState.ALIVE:
            return True
        if robot.health == RobotHealthState.IMMOBILIZED_RELAY:
            return self.config.relay_reuse_enabled
        return False

    def new_packet(
        self,
        packet_type: PacketType,
        src_id: str,
        dst_id: str | None = None,
        timestamp_s: float = 0.0,
        ttl: int = 12,
        payload: dict[str, Any] | None = None,
    ) -> SpikePacket:
        pid = self._next_packet_id
        self._next_packet_id += 1
        return SpikePacket(
            packet_id=pid,
            packet_type=packet_type,
            src_id=src_id,
            hop_from_id=src_id,
            dst_id=dst_id,
            timestamp_s=timestamp_s,
            ttl=ttl,
            payload=payload or {},
        )

    def enqueue_packet(self, packet: SpikePacket) -> None:
        self._packet_queue.append(packet)

    def compute_lambda_eff(self, temp_c: float, soc: float) -> float:
        """Physiological fatigue decay rate modulated by temperature and battery SoC."""
        cfg = self.config
        denom = max(cfg.t_lethal_c - cfg.t_ambient_c, 1e-6)
        t_hat = (temp_c - cfg.t_ambient_c) / denom
        t_safe_hat = (cfg.t_safe_c - cfg.t_ambient_c) / denom
        excess_t = max(0.0, t_hat - t_safe_hat)
        return cfg.lambda_0 * (
            1.0 + cfg.alpha_t * (excess_t * excess_t) + cfg.alpha_b * max(0.0, 1.0 - soc)
        )

    def record_task_lease(self, robot_id: str, task_id: str) -> None:
        self._peer_leased_tasks.setdefault(robot_id, set()).add(task_id)

    def release_task_lease(self, robot_id: str, task_id: str) -> None:
        leases = self._peer_leased_tasks.get(robot_id)
        if leases is not None:
            leases.discard(task_id)

    def update_topology_and_heartbeats(
        self,
        physical_edges: list[tuple[str, str, float]],
        robots: dict[str, RobotState],
        timestamp_s: float,
        dt: float,
    ) -> list[SpikePacket]:
        """Apply continuous-time heartbeat membrane decay and prune dead synapses."""
        cfg = self.config
        decay = math.exp(-max(0.0, dt) / max(cfg.tau_hb_s, 1e-6))

        # Active heartbeats received this epoch (filtered by relay reuse policy)
        seen_keys: set[tuple[str, str]] = set()
        for a, b, dist_m in physical_edges:
            ra = robots.get(a)
            rb = robots.get(b)
            if ra is None or rb is None:
                continue
            if not (self._can_transmit(ra) and self._can_transmit(rb)):
                continue
            key = self._edge_key(a, b)
            seen_keys.add(key)
            edge = self.edges.get(key)
            if edge is None:
                self.edges[key] = SynapseEdge(
                    src_id=key[0],
                    dst_id=key[1],
                    weight=cfg.w_init,
                    liveness=1.0,
                    distance_m=dist_m,
                    last_active_t=timestamp_s,
                    delivered_count=0,
                )
            else:
                edge.liveness = 1.0
                edge.distance_m = dist_m
                edge.last_active_t = timestamp_s

        # Decay silent edges and prune below theta_dead
        peer_lost_packets: list[SpikePacket] = []
        for key in list(self.edges.keys()):
            if key in seen_keys:
                continue
            edge = self.edges[key]
            edge.liveness *= decay
            if edge.liveness < cfg.theta_dead:
                del self.edges[key]
                self._interval_delivered.pop(key, None)
                self.pruned_events.append((timestamp_s, edge.src_id, edge.dst_id))

                # Determine if either endpoint actually went silent/dead and orphan its tasks
                for observer_id, peer_id in ((edge.src_id, edge.dst_id), (edge.dst_id, edge.src_id)):
                    obs = robots.get(observer_id)
                    if obs is None or not self._can_transmit(obs):
                        continue
                    orphaned_ids = list(self._peer_leased_tasks.get(peer_id, ()))
                    obs_tasks = self.node_known_tasks.get(observer_id, {})
                    for tid in orphaned_ids:
                        if tid in obs_tasks:
                            obs_tasks[tid].orphaned = True
                            if obs_tasks[tid].assigned_to == peer_id:
                                obs_tasks[tid].assigned_to = None
                    pkt = self.new_packet(
                        packet_type=PacketType.PEER_LOST,
                        src_id=observer_id,
                        dst_id=None,
                        timestamp_s=timestamp_s,
                        ttl=2,
                        payload={"lost_peer_id": peer_id, "orphaned_tasks": orphaned_ids},
                    )
                    peer_lost_packets.append(pkt)
                    self.enqueue_packet(pkt)

        # Update hop counts from Portal over live edges
        self.recompute_hop_distances(robots)
        return peer_lost_packets

    @staticmethod
    def integrate_stigmergic_weight(
        w_old: float,
        phi_rate: float,
        lam_eff: float,
        eta: float,
        dt: float,
        w_min: float = 0.1,
        w_max: float = 3.0,
    ) -> float:
        """Exact analytical integrator for dw/dt = eta * phi_rate - lam_eff * w over interval dt."""
        dt = max(0.0, float(dt))
        if lam_eff >= 1e-9:
            w_new = (
                w_old * math.exp(-lam_eff * dt)
                + (eta * phi_rate / lam_eff) * (-math.expm1(-lam_eff * dt))
            )
        else:
            w_new = w_old + eta * phi_rate * dt
        return float(np.clip(w_new, w_min, w_max))

    def record_acked_downstream(self, from_id: str, to_id: str) -> bool:
        """Record an ACKed packet hop ONLY if it strictly progresses toward Portal Neuron 0."""
        if to_id == self.portal_id:
            progresses = from_id != self.portal_id
        else:
            d_from = self.node_hop_dist.get(from_id, 999)
            d_to = self.node_hop_dist.get(to_id, 999)
            progresses = d_to < d_from and d_to < 999
        if not progresses:
            return False
        key = self._edge_key(from_id, to_id)
        edge = self.edges.get(key)
        if edge is not None:
            edge.delivered_count += 1
            self._interval_delivered[key] = self._interval_delivered.get(key, 0) + 1
        return True

    def update_stigmergic_weights(self, robots: dict[str, RobotState], dt: float) -> None:
        """Update stigmergic link weights w_ij via exact exponential integration over dt."""
        cfg = self.config
        if not cfg.plasticity_enabled:
            for edge in self.edges.values():
                edge.weight = 1.0
            self._interval_delivered.clear()
            return
        if dt <= 0.0:
            return

        for key, edge in self.edges.items():
            acked_downstream = self._interval_delivered.pop(key, 0)
            # Normalized ACKed downstream traffic rate (packets/s)
            phi_rate = acked_downstream / max(dt, 1e-9)

            ra = robots.get(edge.src_id)
            rb = robots.get(edge.dst_id)
            # Fatigue is driven by the hotter / lower-battery endpoint
            lam_a = self.compute_lambda_eff(ra.temp_c, ra.soc) if ra and not ra.is_portal else cfg.lambda_0
            lam_b = self.compute_lambda_eff(rb.temp_c, rb.soc) if rb and not rb.is_portal else cfg.lambda_0
            lam_eff = max(lam_a, lam_b)

            edge.weight = self.integrate_stigmergic_weight(
                w_old=edge.weight,
                phi_rate=phi_rate,
                lam_eff=lam_eff,
                eta=cfg.eta_hebb,
                dt=dt,
                w_min=cfg.w_min,
                w_max=cfg.w_max,
            )

    # Backward-compatible alias for earlier callers/tests
    update_hebbian_weights = update_stigmergic_weights

    def get_neighbors(self, node_id: str) -> list[tuple[str, SynapseEdge]]:
        """Return active 1-hop neighbors (neighbor_id, SynapseEdge) for node_id."""
        nbrs: list[tuple[str, SynapseEdge]] = []
        for edge in self.edges.values():
            if edge.liveness < self.config.theta_dead:
                continue
            if edge.src_id == node_id:
                nbrs.append((edge.dst_id, edge))
            elif edge.dst_id == node_id:
                nbrs.append((edge.src_id, edge))
        return nbrs

    def get_adjacency(self) -> dict[str, list[tuple[str, SynapseEdge]]]:
        adj: dict[str, list[tuple[str, SynapseEdge]]] = {}
        theta = self.config.theta_dead
        for edge in self.edges.values():
            if edge.liveness < theta:
                continue
            adj.setdefault(edge.src_id, []).append((edge.dst_id, edge))
            adj.setdefault(edge.dst_id, []).append((edge.src_id, edge))
        return adj

    def recompute_hop_distances(self, robots: dict[str, RobotState]) -> dict[str, int]:
        """Compute minimum hop distance from Portal Neuron 0 across live mesh edges."""
        adj = self.get_adjacency()
        dists: dict[str, int] = {rid: 999 for rid in robots}
        if self.portal_id in robots:
            dists[self.portal_id] = 0
            q: deque[str] = deque([self.portal_id])
            while q:
                cur = q.popleft()
                cd = dists[cur]
                for nbr, _ in adj.get(cur, ()):
                    if cd + 1 < dists.get(nbr, 999):
                        dists[nbr] = cd + 1
                        q.append(nbr)
        for rid, d in dists.items():
            robots[rid].hop_dist_to_portal = d
        self.node_hop_dist = dists
        return dists

    def get_connected_component(self, root_id: str) -> set[str]:
        """Return all node_ids reachable from root_id over live mesh edges."""
        adj = self.get_adjacency()
        visited: set[str] = {root_id}
        q: deque[str] = deque([root_id])
        while q:
            cur = q.popleft()
            for nbr, _ in adj.get(cur, ()):
                if nbr not in visited:
                    visited.add(nbr)
                    q.append(nbr)
        return visited

    def select_next_hop(
        self,
        src_id: str,
        dst_id: str,
        robots: dict[str, RobotState],
        use_weights: bool = True,
    ) -> str | None:
        """Select next hop along the lowest-cost path weighted by 1/w_ij (or unit hops)."""
        if src_id == dst_id:
            return None
        adj = self.get_adjacency()
        dist: dict[str, float] = {src_id: 0.0}
        first_hop: dict[str, str] = {}
        heap: list[tuple[float, str]] = [(0.0, src_id)]

        while heap:
            cost, cur = heapq.heappop(heap)
            if cost > dist.get(cur, 1e18):
                continue
            if cur == dst_id:
                return first_hop.get(cur)
            for nbr, edge in adj.get(cur, ()):
                rb = robots.get(nbr)
                if rb is None or not self._can_transmit(rb):
                    continue
                if use_weights and self.config.plasticity_enabled:
                    # Prefer strong, cool links; penalize hot/depressed links naturally
                    step_cost = 1.0 / max(edge.weight, 0.05)
                else:
                    step_cost = 1.0
                nc = cost + step_cost
                if nc < dist.get(nbr, 1e18):
                    dist[nbr] = nc
                    first_hop[nbr] = nbr if cur == src_id else first_hop[cur]
                    heapq.heappush(heap, (nc, nbr))
        return None

    def _record_hop(
        self,
        from_id: str,
        to_id: str,
        pkt: SpikePacket,
        robots: dict[str, RobotState],
        acked: bool = True,
    ) -> None:
        if acked:
            self.record_acked_downstream(from_id, to_id)
        self.total_packets_routed += 1
        if from_id != self.portal_id and from_id in robots and from_id != pkt.src_id:
            robots[from_id].packets_forwarded += 1
        self.recent_pulses.append(
            ActivePulse(
                src_id=from_id,
                dst_id=to_id,
                packet_type=pkt.packet_type,
                timestamp_s=pkt.timestamp_s,
            )
        )

    def _apply_node_task_update(self, node_id: str, pkt: SpikePacket) -> None:
        known = self.node_known_tasks.setdefault(node_id, {})
        if pkt.packet_type == PacketType.OPERATOR_HOTSPOT:
            task: Task | None = pkt.payload.get("task")
            if task is not None:
                # Copy locally so nodes do not alias mutable task state across partitions
                known[task.task_id] = Task(
                    task_id=task.task_id,
                    task_type=task.task_type,
                    x=task.x,
                    y=task.y,
                    priority_bias=task.priority_bias,
                    operator_current=task.operator_current,
                    created_at=task.created_at,
                    source=task.source,
                    assigned_to=known[task.task_id].assigned_to if task.task_id in known else None,
                    completed=task.completed,
                    orphaned=task.orphaned,
                )
        elif pkt.packet_type == PacketType.TASK_PRIORITY:
            ranks: dict[str, float] = pkt.payload.get("priority_biases", {})
            for tid, bias in ranks.items():
                if tid in known:
                    known[tid].priority_bias = float(bias)
        elif pkt.packet_type == PacketType.PEER_LOST:
            for tid in pkt.payload.get("orphaned_tasks", ()):
                if tid in known:
                    known[tid].orphaned = True
                    if known[tid].assigned_to == pkt.payload.get("lost_peer_id"):
                        known[tid].assigned_to = None

    def route_packets(
        self,
        robots: dict[str, RobotState],
        portal_belief_merge_cb: Any = None,
        portal_casualty_cb: Any = None,
        max_hops_per_step: int = 8,
        rng: np.random.Generator | None = None,
    ) -> list[ActivePulse]:
        """Forward queued spike packets strictly along active live RF edges."""
        pulses: list[ActivePulse] = []
        adj = self.get_adjacency()
        pending = list(self._packet_queue)
        self._packet_queue.clear()
        p_drop = float(np.clip(self.config.link_drop_prob, 0.0, 1.0))

        def _is_dropped() -> bool:
            if p_drop <= 0.0:
                return False
            if rng is not None:
                return bool(rng.random() < p_drop)
            return bool(np.random.random() < p_drop)

        for pkt in pending:
            if pkt.ttl <= 0:
                continue

            if pkt.dst_id is not None:
                # Unicast multi-hop routing (e.g., toward Portal Neuron 0)
                cur = pkt.hop_from_id
                hops = 0
                dropped = False
                while cur != pkt.dst_id and hops < min(pkt.ttl, max_hops_per_step):
                    nxt = self.select_next_hop(cur, pkt.dst_id, robots)
                    if nxt is None:
                        break
                    if _is_dropped():
                        # Unacked / dropped packet: do NOT potentiate link weight w_ij
                        self.total_packets_routed += 1
                        dropped = True
                        break
                    self._record_hop(cur, nxt, pkt, robots, acked=True)
                    pulses.append(self.recent_pulses[-1])
                    cur = nxt
                    hops += 1
                    pkt.hop_from_id = cur
                    pkt.ttl -= 1

                if dropped:
                    continue

                if cur == pkt.dst_id:
                    if pkt.dst_id == self.portal_id:
                        self.total_packets_delivered_portal += 1
                        if pkt.packet_type == PacketType.MAP_PATCH and portal_belief_merge_cb is not None:
                            patch: OccupancyPatch | None = pkt.payload.get("patch")
                            if patch is not None:
                                portal_belief_merge_cb(patch)
                        elif pkt.packet_type == PacketType.CASUALTY_REPORT and portal_casualty_cb is not None:
                            sighting: TargetSighting | None = pkt.payload.get("sighting")
                            if sighting is not None:
                                portal_casualty_cb(sighting)
                elif pkt.ttl > 0 and cur != pkt.dst_id:
                    if self.select_next_hop(cur, pkt.dst_id, robots) is not None:
                        self._packet_queue.append(pkt)
            else:
                # Local / multi-hop flood strictly inside the sender's connected component
                start = pkt.hop_from_id
                seen_src = self._seen_flood_ids.setdefault(start, set())
                seen_src.add(pkt.packet_id)
                self._apply_node_task_update(start, pkt)

                q: deque[tuple[str, int]] = deque([(start, pkt.ttl)])
                while q:
                    cur, rem_ttl = q.popleft()
                    if rem_ttl <= 0:
                        continue
                    for nbr, _ in adj.get(cur, ()):
                        rb = robots.get(nbr)
                        if rb is None or not self._can_transmit(rb):
                            continue
                        seen_nbr = self._seen_flood_ids.setdefault(nbr, set())
                        if pkt.packet_id in seen_nbr:
                            continue
                        if _is_dropped():
                            self.total_packets_routed += 1
                            continue
                        seen_nbr.add(pkt.packet_id)
                        self._record_hop(cur, nbr, pkt, robots, acked=True)
                        pulses.append(self.recent_pulses[-1])
                        self._apply_node_task_update(nbr, pkt)
                        if rem_ttl - 1 > 0:
                            q.append((nbr, rem_ttl - 1))

        return pulses

    def relay_load_gini(self, robot_ids: list[str], robots: dict[str, RobotState]) -> float:
        """Compute Gini coefficient of packet-forwarding load across robots (paper metric)."""
        if not robot_ids:
            return 0.0
        loads = np.array([robots[rid].packets_forwarded for rid in robot_ids], dtype=np.float64)
        total = float(loads.sum())
        if total <= 0.0:
            return 0.0
        sorted_loads = np.sort(loads)
        n = sorted_loads.size
        idx = np.arange(1, n + 1, dtype=np.float64)
        return float((2.0 * np.sum(idx * sorted_loads) / (n * total)) - (n + 1.0) / n)
