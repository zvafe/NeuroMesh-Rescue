"""Dynamic RF mesh graph, continuous-time liveness lease attenuation, thermal- & SoC-gated stigmergic link plasticity, distance-vector routing, and spike forwarding."""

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
    TaskType,
)

MAX_DV_HOPS = 12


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
    link_drop_prob: float = 0.0
    relay_drop_penalty: float = 0.0
    relay_range_scale: float = 1.0
    r_comm_m: float = 18.0
    decay_mode: str = "symmetric_max"      # "symmetric_max" or "downstream_to"
    routing_mode: str = "distance_vector"  # "distance_vector" (default) or "global_dijkstra" (diagnostic)
    retransmit_cooldown_s: float = 2.0
    lease_ttl_s: float = 3.5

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
            relay_drop_penalty=float(comm.get("relay_drop_penalty", 0.0)),
            relay_range_scale=float(comm.get("relay_range_scale", 1.0)),
            r_comm_m=float(comm.get("r_comm_m", 18.0)),
            decay_mode=str(comm.get("decay_mode", "symmetric_max")),
            routing_mode=str(comm.get("routing_mode", "distance_vector")),
            retransmit_cooldown_s=float(comm.get("retransmit_cooldown_s", 2.0)),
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
    """Decentralized synaptic mesh maintaining per-edge liveness, weights, DV tables, and gossip."""

    config: PlasticityConfig = field(default_factory=PlasticityConfig)
    portal_id: str = "portal"
    edges: dict[tuple[str, str], SynapseEdge] = field(default_factory=dict)
    _interval_delivered: dict[tuple[str, str], int] = field(default_factory=dict)
    _packet_queue: deque[SpikePacket] = field(default_factory=deque)
    _next_packet_id: int = 1
    _seen_flood_ids: dict[str, set[int]] = field(default_factory=dict)
    # Strictly local per-node task leases:
    #   node_local_lease[rid][tid] = (lease_seq, ttl_s, x, y)
    #   node_heard_leases[observer][peer][tid] = (lease_seq, remaining_ttl_s, x, y)
    node_local_lease: dict[str, dict[str, tuple[int, float, float, float]]] = field(default_factory=dict)
    node_heard_leases: dict[str, dict[str, dict[str, tuple[int, float, float, float]]]] = field(default_factory=dict)
    _lease_seq_counter: dict[str, int] = field(default_factory=dict)
    _last_casualty_tx: dict[tuple[str, str], float] = field(default_factory=dict)
    # Distance-vector routing tables: node_id -> {dst_id: (cost, hops, next_hop_id)}
    _dv_table: dict[str, dict[str, tuple[float, int, str]]] = field(default_factory=dict)
    _rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    node_known_tasks: dict[str, dict[str, Task]] = field(default_factory=dict)
    node_hop_dist: dict[str, int] = field(default_factory=dict)
    pruned_events: list[tuple[float, str, str]] = field(default_factory=list)
    total_packets_routed: int = 0
    total_packets_delivered_portal: int = 0
    total_heartbeats_dropped: int = 0
    total_rollover_sos: int = 0
    total_task_releases: int = 0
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

    def _is_immobilized_edge(
        self, a_id: str, b_id: str, robots: dict[str, RobotState]
    ) -> bool:
        ra = robots.get(a_id)
        rb = robots.get(b_id)
        if ra is not None and ra.health == RobotHealthState.IMMOBILIZED_RELAY:
            return True
        if rb is not None and rb.health == RobotHealthState.IMMOBILIZED_RELAY:
            return True
        return False

    def _edge_drop_prob(
        self, a_id: str, b_id: str, robots: dict[str, RobotState]
    ) -> float:
        p = float(self.config.link_drop_prob)
        if self.config.relay_drop_penalty > 0.0 and self._is_immobilized_edge(a_id, b_id, robots):
            p += float(self.config.relay_drop_penalty)
        return float(min(1.0, max(0.0, p)))

    def _edge_within_range(
        self, a_id: str, b_id: str, dist_m: float, robots: dict[str, RobotState]
    ) -> bool:
        if self.config.relay_range_scale < 1.0 and self._is_immobilized_edge(a_id, b_id, robots):
            return dist_m <= self.config.r_comm_m * float(self.config.relay_range_scale)
        return True

    def _link_step_cost(self, from_id: str, to_id: str, edge: SynapseEdge, robots: dict[str, RobotState], use_weights: bool = True) -> float:
        _ = from_id, to_id, robots
        if use_weights and self.config.plasticity_enabled:
            return 1.0 / max(edge.weight, 0.05)
        return 1.0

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
            payload=payload if payload is not None else {},
        )

    def enqueue_packet(self, packet: SpikePacket) -> None:
        self._packet_queue.append(packet)

    def can_emit_casualty_report(self, reporter_id: str, casualty_id: str, timestamp_s: float) -> bool:
        """Rate-limit casualty report retransmissions per (reporter, casualty) using cooldown."""
        last_t = self._last_casualty_tx.get((reporter_id, casualty_id))
        if last_t is None:
            return True
        return (timestamp_s - last_t) >= float(self.config.retransmit_cooldown_s)

    def mark_casualty_report_emitted(self, reporter_id: str, casualty_id: str, timestamp_s: float) -> None:
        self._last_casualty_tx[(reporter_id, casualty_id)] = float(timestamp_s)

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

    def record_task_lease(
        self,
        robot_id: str,
        task_id: str,
        x: float = 0.0,
        y: float = 0.0,
        ttl_s: float | None = None,
    ) -> int:
        """Record a task lease strictly in robot_id's own local lease table (gossiped on heartbeats)."""
        eff_ttl = float(self.config.lease_ttl_s if ttl_s is None else ttl_s)
        seq = self._lease_seq_counter.get(robot_id, 0) + 1
        self._lease_seq_counter[robot_id] = seq
        self.node_local_lease.setdefault(robot_id, {})[task_id] = (seq, eff_ttl, float(x), float(y))
        own_tasks = self.node_known_tasks.get(robot_id)
        if own_tasks is not None and task_id in own_tasks:
            t = own_tasks[task_id]
            t.assigned_to = robot_id
            t.orphaned = False
            t.lease_seq = seq
            t.lease_ttl_s = eff_ttl
            if not t.completed:
                t.state = "CLAIMED"
        return seq

    def release_task_lease(
        self,
        robot_id: str,
        task_id: str,
        timestamp_s: float = 0.0,
        broadcast: bool = False,
        x: float | None = None,
        y: float | None = None,
    ) -> SpikePacket | None:
        """Release a single local task lease; optionally flood TASK_RELEASE inside live RF cluster."""
        own_leases = self.node_local_lease.get(robot_id)
        entry = own_leases.pop(task_id, None) if own_leases is not None else None
        tx = float(x) if x is not None else (entry[2] if entry is not None else None)
        ty = float(y) if y is not None else (entry[3] if entry is not None else None)
        own_tasks = self.node_known_tasks.get(robot_id)
        if own_tasks is not None and task_id in own_tasks:
            t = own_tasks[task_id]
            if t.assigned_to == robot_id:
                t.assigned_to = None
                t.orphaned = True
                t.lease_ttl_s = 0.0
                if not t.completed:
                    t.state = "ORPHANED"
        if broadcast:
            self.total_task_releases += 1
            coords: dict[str, tuple[float, float]] = {}
            if tx is not None and ty is not None:
                coords[task_id] = (tx, ty)
            pkt = self.new_packet(
                packet_type=PacketType.TASK_RELEASE,
                src_id=robot_id,
                dst_id=None,
                timestamp_s=timestamp_s,
                ttl=2,
                payload={
                    "released_by": robot_id,
                    "orphaned_tasks": [task_id],
                    "task_coords": coords,
                },
            )
            self.enqueue_packet(pkt)
            return pkt
        return None

    def _pop_local_leases(self, robot_id: str) -> tuple[list[str], dict[str, tuple[float, float]]]:
        leases = self.node_local_lease.pop(robot_id, {})
        orphaned = list(leases.keys())
        coords: dict[str, tuple[float, float]] = {}
        own_tasks = self.node_known_tasks.get(robot_id)
        for tid, (_seq, _ttl, lx, ly) in leases.items():
            coords[tid] = (lx, ly)
            if own_tasks is not None and tid in own_tasks and own_tasks[tid].assigned_to == robot_id:
                own_tasks[tid].orphaned = True
                own_tasks[tid].assigned_to = None
                own_tasks[tid].lease_ttl_s = 0.0
                if not own_tasks[tid].completed:
                    own_tasks[tid].state = "ORPHANED"
        return orphaned, coords

    def release_all_task_leases(
        self,
        robot_id: str,
        timestamp_s: float = 0.0,
        broadcast: bool = False,
    ) -> list[str]:
        """Release ONLY robot_id's own local leases (zero global mutation across partitions).

        Disconnected clusters never see this release until their local heard lease TTL expires
        or the peer's heartbeat liveness drops below theta_dead. If broadcast=True (radio alive),
        enqueues a 2-hop TASK_RELEASE flood strictly within the live connected component.
        """
        orphaned, coords = self._pop_local_leases(robot_id)
        if broadcast and orphaned:
            self.total_task_releases += 1
            pkt = self.new_packet(
                packet_type=PacketType.TASK_RELEASE,
                src_id=robot_id,
                dst_id=None,
                timestamp_s=timestamp_s,
                ttl=2,
                payload={
                    "released_by": robot_id,
                    "orphaned_tasks": orphaned,
                    "task_coords": coords,
                },
            )
            self.enqueue_packet(pkt)
        return orphaned

    def handle_rollover_fault(self, robot_id: str, timestamp_s: float) -> SpikePacket:
        """On RUBBLE_ROLLOVER: clear own local leases and emit a 2-hop SOS_STATIC_RELAY flood."""
        orphaned, coords = self._pop_local_leases(robot_id)
        self.total_rollover_sos += 1
        self.total_task_releases += 1 if orphaned else 0
        pkt = self.new_packet(
            packet_type=PacketType.SOS_STATIC_RELAY,
            src_id=robot_id,
            dst_id=None,
            timestamp_s=timestamp_s,
            ttl=2,
            payload={
                "relay_id": robot_id,
                "orphaned_tasks": orphaned,
                "task_coords": coords,
            },
        )
        self.enqueue_packet(pkt)
        return pkt

    def update_distance_vectors(
        self,
        robots: dict[str, RobotState],
        active_hb_keys: set[tuple[str, str]] | None = None,
        rounds: int = 1,
    ) -> dict[str, int]:
        """Update per-node distance-vector tables strictly via live 1-hop neighbor exchanges.

        Each node advertises its own (cost, hops) table across non-dropped live edges only.
        Routes whose next_hop is no longer a live neighbor are invalidated immediately.
        """
        adj = self.get_adjacency()
        # Ensure every active node has a self-route (0, 0, self)
        for rid, r in robots.items():
            tbl = self._dv_table.setdefault(rid, {})
            if self._can_transmit(r):
                tbl[rid] = (0.0, 0, rid)
            else:
                tbl.clear()

        # Invalidate any cached routes whose next_hop is no longer reachable via live edge
        for rid in list(self._dv_table.keys()):
            live_nbrs = {nbr for nbr, _ in adj.get(rid, ())}
            tbl = self._dv_table[rid]
            for dst in list(tbl.keys()):
                if dst == rid:
                    continue
                _, _, nh = tbl[dst]
                if nh not in live_nbrs:
                    del tbl[dst]

        # Run local neighbor-to-neighbor advertisement rounds (only across non-dropped links)
        for _ in range(max(1, rounds)):
            # Snapshot advertisements so updates within one round are synchronous 1-hop exchanges
            snapshots: dict[str, dict[str, tuple[float, int, str]]] = {
                rid: dict(tbl) for rid, tbl in self._dv_table.items()
            }
            for u, nbrs in adj.items():
                ru = robots.get(u)
                if ru is None or not self._can_transmit(ru):
                    continue
                u_tbl = self._dv_table.setdefault(u, {u: (0.0, 0, u)})
                for v, edge in nbrs:
                    key = self._edge_key(u, v)
                    if active_hb_keys is not None and key not in active_hb_keys:
                        continue
                    rv = robots.get(v)
                    if rv is None or not self._can_transmit(rv):
                        continue
                    step_cost = self._link_step_cost(u, v, edge, robots, use_weights=True)
                    v_snap = snapshots.get(v, {})
                    # Also check if u currently routes through v for dst and v's cost increased/vanished
                    for dst in list(u_tbl.keys()):
                        if dst == u:
                            continue
                        _, _, nh = u_tbl[dst]
                        if nh == v:
                            if dst not in v_snap:
                                del u_tbl[dst]
                            else:
                                vc, vh, vnh = v_snap[dst]
                                if vnh == u or vh + 1 > MAX_DV_HOPS:
                                    del u_tbl[dst]
                                else:
                                    u_tbl[dst] = (vc + step_cost, vh + 1, v)
                    # Relax any better route advertised by neighbor v (split-horizon: skip vnh == u)
                    for dst, (vc, vh, vnh) in v_snap.items():
                        if dst == u or vnh == u:
                            continue
                        nhops = vh + 1
                        if nhops > MAX_DV_HOPS:
                            continue
                        ncost = vc + step_cost
                        cur = u_tbl.get(dst)
                        if cur is None or ncost < cur[0] - 1e-9 or (
                            abs(ncost - cur[0]) <= 1e-9 and nhops < cur[1]
                        ):
                            u_tbl[dst] = (ncost, nhops, v)

        dists: dict[str, int] = {}
        for rid, r in robots.items():
            entry = self._dv_table.get(rid, {}).get(self.portal_id)
            d = int(entry[1]) if entry is not None else 999
            if rid == self.portal_id:
                d = 0
            dists[rid] = d
            r.hop_dist_to_portal = d
        self.node_hop_dist = dists
        return dists

    def update_topology_and_heartbeats(
        self,
        physical_edges: list[tuple[str, str, float]],
        robots: dict[str, RobotState],
        timestamp_s: float,
        dt: float,
        rng: np.random.Generator | None = None,
        dv_rounds: int = 1,
    ) -> list[SpikePacket]:
        """Apply continuous-time heartbeat membrane decay (with p_drop!) and prune dead synapses."""
        cfg = self.config
        eff_rng = rng if rng is not None else self._rng
        decay = math.exp(-max(0.0, dt) / max(cfg.tau_hb_s, 1e-6))

        # Active heartbeats received this epoch (filtered by relay reuse, range scale, and p_drop!)
        seen_keys: set[tuple[str, str]] = set()
        for a, b, dist_m in physical_edges:
            ra = robots.get(a)
            rb = robots.get(b)
            if ra is None or rb is None:
                continue
            if not (self._can_transmit(ra) and self._can_transmit(rb)):
                continue
            if not self._edge_within_range(a, b, dist_m, robots):
                continue
            key = self._edge_key(a, b)
            p_drop = self._edge_drop_prob(a, b, robots)
            if p_drop > 0.0 and float(eff_rng.random()) < p_drop:
                # Heartbeat dropped by RF channel loss; liveness will decay below!
                self.total_heartbeats_dropped += 1
                continue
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

            # Strictly local 1-hop heartbeat lease gossip across this non-dropped live link
            for sender_id, receiver_id in ((a, b), (b, a)):
                sender_leases = self.node_local_lease.get(sender_id)
                if not sender_leases:
                    continue
                heard_map = self.node_heard_leases.setdefault(receiver_id, {}).setdefault(sender_id, {})
                rx_tasks = self.node_known_tasks.get(receiver_id)
                for tid, (lseq, lttl, lx, ly) in sender_leases.items():
                    prev = heard_map.get(tid)
                    if prev is None or lseq >= prev[0]:
                        heard_map[tid] = (lseq, lttl, lx, ly)
                        if rx_tasks is not None and tid in rx_tasks and not rx_tasks[tid].completed:
                            rx_tasks[tid].assigned_to = sender_id
                            rx_tasks[tid].orphaned = False
                            rx_tasks[tid].lease_seq = lseq
                            rx_tasks[tid].lease_ttl_s = lttl
                            rx_tasks[tid].state = "CLAIMED"

        # Locally decay TTL for heard peer leases (independent per node across partitions)
        for obs_id, peers_map in list(self.node_heard_leases.items()):
            obs = robots.get(obs_id)
            if obs is None or not self._can_transmit(obs):
                continue
            obs_tasks = self.node_known_tasks.get(obs_id, {})
            for peer_id, tid_map in list(peers_map.items()):
                for tid, (lseq, rem_ttl, lx, ly) in list(tid_map.items()):
                    # Do not decay if freshly refreshed on a live edge this tick
                    if self._edge_key(obs_id, peer_id) in seen_keys and tid in self.node_local_lease.get(peer_id, {}):
                        continue
                    new_ttl = rem_ttl - max(0.0, dt)
                    if new_ttl <= 0.0:
                        del tid_map[tid]
                        if tid in obs_tasks and obs_tasks[tid].assigned_to == peer_id and not obs_tasks[tid].completed:
                            obs_tasks[tid].orphaned = True
                            obs_tasks[tid].assigned_to = None
                            obs_tasks[tid].lease_ttl_s = 0.0
                            obs_tasks[tid].state = "ORPHANED"
                    else:
                        tid_map[tid] = (lseq, new_ttl, lx, ly)
                        if tid in obs_tasks and obs_tasks[tid].assigned_to == peer_id:
                            obs_tasks[tid].lease_ttl_s = new_ttl

        # Decay silent edges (including those whose heartbeats were dropped or nodes moved/died)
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

                for observer_id, peer_id in ((edge.src_id, edge.dst_id), (edge.dst_id, edge.src_id)):
                    obs = robots.get(observer_id)
                    if obs is None or not self._can_transmit(obs):
                        continue
                    # Read ONLY observer's locally heard leases for peer_id (zero global reads!)
                    heard_peer = self.node_heard_leases.get(observer_id, {}).pop(peer_id, {})
                    orphaned_ids = list(heard_peer.keys())
                    task_coords = {tid: (v[2], v[3]) for tid, v in heard_peer.items()}
                    obs_tasks = self.node_known_tasks.get(observer_id, {})
                    for tid in orphaned_ids:
                        if tid in obs_tasks and not obs_tasks[tid].completed:
                            obs_tasks[tid].orphaned = True
                            obs_tasks[tid].lease_ttl_s = 0.0
                            obs_tasks[tid].state = "ORPHANED"
                            if obs_tasks[tid].assigned_to == peer_id:
                                obs_tasks[tid].assigned_to = None
                    pkt = self.new_packet(
                        packet_type=PacketType.PEER_LOST,
                        src_id=observer_id,
                        dst_id=None,
                        timestamp_s=timestamp_s,
                        ttl=2,
                        payload={
                            "lost_peer_id": peer_id,
                            "orphaned_tasks": orphaned_ids,
                            "task_coords": task_coords,
                        },
                    )
                    peer_lost_packets.append(pkt)
                    self.enqueue_packet(pkt)

        # Update hop counts & routing tables according to routing_mode
        if cfg.routing_mode == "global_dijkstra":
            self.recompute_hop_distances(robots)
        else:
            self.update_distance_vectors(robots, active_hb_keys=seen_keys, rounds=dv_rounds)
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
            phi_rate = acked_downstream / max(dt, 1e-9)

            ra = robots.get(edge.src_id)
            rb = robots.get(edge.dst_id)
            lam_a = self.compute_lambda_eff(ra.temp_c, ra.soc) if ra and not ra.is_portal else cfg.lambda_0
            lam_b = self.compute_lambda_eff(rb.temp_c, rb.soc) if rb and not rb.is_portal else cfg.lambda_0

            if cfg.decay_mode == "downstream_to":
                # Use only the downstream (closer-to-portal) endpoint's fatigue rate
                da = self.node_hop_dist.get(edge.src_id, 999)
                db = self.node_hop_dist.get(edge.dst_id, 999)
                if da < db:
                    lam_eff = lam_a
                elif db < da:
                    lam_eff = lam_b
                else:
                    lam_eff = max(lam_a, lam_b)
            else:
                # Default symmetric_max: hotter / lower-battery endpoint dominates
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
        """Diagnostic global BFS hop distance from Portal Neuron 0 (used ONLY when routing_mode='global_dijkstra')."""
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

    def _select_next_hop_dv(
        self,
        src_id: str,
        dst_id: str,
        robots: dict[str, RobotState],
        prev_hop: str | None = None,
    ) -> str | None:
        """Select next hop strictly from node src_id's local distance-vector table."""
        entry = self._dv_table.get(src_id, {}).get(dst_id)
        if entry is None:
            return None
        _, _, nh = entry
        if nh == src_id or nh == prev_hop:
            return None
        rb = robots.get(nh)
        if rb is None or not self._can_transmit(rb):
            return None
        edge = self.edges.get(self._edge_key(src_id, nh))
        if edge is None or edge.liveness < self.config.theta_dead:
            return None
        return nh

    def select_next_hop(
        self,
        src_id: str,
        dst_id: str,
        robots: dict[str, RobotState],
        use_weights: bool = True,
        prev_hop: str | None = None,
    ) -> str | None:
        """Select next hop using local distance_vector (default) or diagnostic global_dijkstra."""
        if src_id == dst_id:
            return None
        if self.config.routing_mode != "global_dijkstra":
            return self._select_next_hop_dv(src_id, dst_id, robots, prev_hop=prev_hop)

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
                if cur == src_id and nbr == prev_hop:
                    continue
                rb = robots.get(nbr)
                if rb is None or not self._can_transmit(rb):
                    continue
                step_cost = self._link_step_cost(cur, nbr, edge, robots, use_weights=use_weights)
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
        elif pkt.packet_type in (PacketType.PEER_LOST, PacketType.SOS_STATIC_RELAY, PacketType.TASK_RELEASE):
            lost_id = (
                pkt.payload.get("lost_peer_id")
                or pkt.payload.get("relay_id")
                or pkt.payload.get("released_by")
            )
            task_coords: dict[str, tuple[float, float]] = pkt.payload.get("task_coords", {})
            heard_for_node = self.node_heard_leases.get(node_id, {})
            if lost_id and lost_id in heard_for_node:
                for tid in pkt.payload.get("orphaned_tasks", ()):
                    heard_for_node[lost_id].pop(tid, None)
            for tid in pkt.payload.get("orphaned_tasks", ()):
                if tid in known:
                    if not known[tid].completed:
                        known[tid].orphaned = True
                        known[tid].lease_ttl_s = 0.0
                        known[tid].state = "ORPHANED"
                        if known[tid].assigned_to == lost_id:
                            known[tid].assigned_to = None
                elif tid in task_coords:
                    tx, ty = task_coords[tid]
                    known[tid] = Task(
                        task_id=tid,
                        task_type=TaskType.EXPLORE_ZONE,
                        x=float(tx),
                        y=float(ty),
                        created_at=pkt.timestamp_s,
                        source="handoff",
                        assigned_to=None,
                        completed=False,
                        orphaned=True,
                        state="ORPHANED",
                    )

    def route_packets(
        self,
        robots: dict[str, RobotState],
        portal_belief_merge_cb: Any = None,
        portal_casualty_cb: Any = None,
        casualty_ack_cb: Any = None,
        max_hops_per_step: int = 8,
        rng: np.random.Generator | None = None,
    ) -> list[ActivePulse]:
        """Forward queued spike packets strictly along active live RF edges."""
        pulses: list[ActivePulse] = []
        adj = self.get_adjacency()
        pending = list(self._packet_queue)
        self._packet_queue.clear()
        eff_rng = rng if rng is not None else self._rng

        def _is_dropped(a_id: str, b_id: str) -> bool:
            p = self._edge_drop_prob(a_id, b_id, robots)
            if p <= 0.0:
                return False
            return bool(eff_rng.random() < p)

        ack_packets_to_enqueue: list[SpikePacket] = []

        for pkt in pending:
            if pkt.ttl <= 0:
                continue

            if pkt.dst_id is not None:
                cur = pkt.hop_from_id
                prev_hop: str | None = pkt.payload.get("_prev_hop")
                hops = 0
                dropped = False
                while cur != pkt.dst_id and hops < min(pkt.ttl, max_hops_per_step):
                    nxt = self.select_next_hop(cur, pkt.dst_id, robots, prev_hop=prev_hop)
                    if nxt is None:
                        break
                    if _is_dropped(cur, nxt):
                        self.total_packets_routed += 1
                        dropped = True
                        break
                    self._record_hop(cur, nxt, pkt, robots, acked=True)
                    pulses.append(self.recent_pulses[-1])
                    prev_hop = cur
                    cur = nxt
                    hops += 1
                    pkt.hop_from_id = cur
                    pkt.payload["_prev_hop"] = prev_hop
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
                                # Emit RF CASUALTY_ACK back to reporter (no global teleport!)
                                ack_pkt = self.new_packet(
                                    packet_type=PacketType.CASUALTY_ACK,
                                    src_id=self.portal_id,
                                    dst_id=pkt.src_id,
                                    timestamp_s=pkt.timestamp_s,
                                    ttl=16,
                                    payload={"casualty_id": sighting.casualty_id},
                                )
                                ack_packets_to_enqueue.append(ack_pkt)
                    elif pkt.packet_type == PacketType.CASUALTY_ACK:
                        cid = pkt.payload.get("casualty_id")
                        if cid is not None and casualty_ack_cb is not None:
                            casualty_ack_cb(pkt.dst_id, cid)
                elif pkt.ttl > 0 and cur != pkt.dst_id:
                    if self.select_next_hop(cur, pkt.dst_id, robots, prev_hop=prev_hop) is not None:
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
                        if _is_dropped(cur, nbr):
                            self.total_packets_routed += 1
                            continue
                        seen_nbr.add(pkt.packet_id)
                        self._record_hop(cur, nbr, pkt, robots, acked=True)
                        pulses.append(self.recent_pulses[-1])
                        self._apply_node_task_update(nbr, pkt)
                        if rem_ttl - 1 > 0:
                            q.append((nbr, rem_ttl - 1))

        # Queue newly created portal ACKs for delivery on subsequent/next routing pass
        for ack_pkt in ack_packets_to_enqueue:
            self._packet_queue.append(ack_pkt)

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
