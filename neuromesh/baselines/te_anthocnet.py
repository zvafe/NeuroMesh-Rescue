"""Post-audit baseline: Thermal- and SoC-Aware Classical Routing + Greedy Dispatch (T-E-AntHocNet).

Directly tests whether NeuroMesh outperforms classical bio-inspired/thermal MANET routing
(AntHocNet, ACOLBR, Ant Backpressure, TARA, HTTRP) given the EXACT same node temperature T_j,
battery SoC_j, liveness lease timeout, and immobilized-relay policy.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from neuromesh.core.mesh_plasticity import MeshNetwork, PlasticityConfig
from neuromesh.core.types import PacketType, RobotHealthState, RobotRole, RobotState
from neuromesh.sim.sim_backend import SimBackend


class TEAntHocNetMesh(MeshNetwork):
    """Adaptive pheromone routing with quadratic thermal & residual-SoC next-hop cost."""

    def __init__(
        self,
        config: PlasticityConfig | None = None,
        portal_id: str = "portal",
    ) -> None:
        super().__init__(config=config or PlasticityConfig(), portal_id=portal_id)

    def composite_link_cost(
        self,
        neighbor: RobotState,
        pheromone: float,
    ) -> float:
        """Composite classical cost combining inverse pheromone, quadratic temp, and SoC."""
        cfg = self.config
        if neighbor.is_portal:
            return 1.0 / max(pheromone, 0.05)
        denom = max(cfg.t_lethal_c - cfg.t_ambient_c, 1e-6)
        t_hat = (neighbor.temp_c - cfg.t_ambient_c) / denom
        t_safe_hat = (cfg.t_safe_c - cfg.t_ambient_c) / denom
        excess_t = max(0.0, t_hat - t_safe_hat)
        fatigue = 1.0 + cfg.alpha_t * (excess_t * excess_t) + cfg.alpha_b * max(0.0, 1.0 - neighbor.soc)
        return fatigue / max(pheromone, 0.05)

    def select_next_hop(
        self,
        src_id: str,
        dst_id: str,
        robots: dict[str, RobotState],
        use_weights: bool = True,
    ) -> str | None:
        """Choose next hop minimizing composite thermal + SoC + pheromone evaporation cost."""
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
                if use_weights:
                    step_cost = self.composite_link_cost(rb, edge.weight)
                else:
                    step_cost = 1.0
                nc = cost + step_cost
                if nc < dist.get(nbr, 1e18):
                    dist[nbr] = nc
                    first_hop[nbr] = nbr if cur == src_id else first_hop[cur]
                    heapq.heappush(heap, (nc, nbr))
        return None


class TEAntHocNetBaseline:
    """Classical thermal-/SoC-aware AntHocNet-style routing paired with greedy dispatch."""

    def __init__(
        self,
        sim: SimBackend,
        relay_reuse_enabled: bool = True,
        link_drop_prob: float = 0.0,
        proactive_thermal_rotation: bool = True,
    ) -> None:
        self.sim = sim
        self.proactive_thermal_rotation = bool(proactive_thermal_rotation)
        cfg = PlasticityConfig.from_config(sim.config)
        cfg.plasticity_enabled = True
        cfg.relay_reuse_enabled = relay_reuse_enabled
        cfg.link_drop_prob = float(link_drop_prob)
        self.mesh = TEAntHocNetMesh(config=cfg, portal_id=sim.portal_id)
        self._rng = np.random.default_rng(sim.seed + 131)
        self._claimed_goals: dict[str, tuple[float, float]] = {}

    def _pick_local_frontier_goal(self, rid: str) -> tuple[float, float]:
        robot = self.sim.robots[rid]
        ctrl = self.sim.controllers[rid]
        bmap = ctrl.belief_map
        tmap = self.sim.tunnel_map

        best_pt: tuple[float, float] | None = None
        best_score = 1e18
        for _ in range(25):
            cx = float(self._rng.uniform(6.0, tmap.width_m - 4.0))
            cy = float(self._rng.uniform(3.0, tmap.height_m - 3.0))
            if not tmap.is_free(cx, cy, inflated=True):
                continue
            gx, gy = tmap.world_to_grid(cx, cy)
            if bmap.grid[gy, gx] != -1:
                continue
            too_close = any(
                math.hypot(cx - ox, cy - oy) < 5.0
                for other, (ox, oy) in self._claimed_goals.items()
                if other != rid
            )
            if too_close:
                continue
            d = math.hypot(cx - robot.x, cy - robot.y)
            if d < best_score:
                best_score = d
                best_pt = (cx, cy)

        if best_pt is not None:
            return best_pt
        return tmap.sample_free_point(self._rng, inflated=True)

    def step(self, dt: float | None = None, enable_random_faults: bool = True) -> None:
        sim = self.sim
        step_dt = sim.default_dt_s if dt is None else float(dt)

        sim.step(dt=step_dt, enable_random_faults=enable_random_faults)
        self.mesh.update_topology_and_heartbeats(
            sim.get_active_edges(), sim.robots, sim.time_s, step_dt
        )

        for rid, robot in sim.robots.items():
            if robot.is_portal or robot.health == RobotHealthState.DEAD:
                continue
            ctrl = sim.controllers[rid]
            patch = sim.get_local_occupancy_patch(rid)
            if patch is not None and len(patch) > 0:
                self.mesh.enqueue_packet(
                    self.mesh.new_packet(
                        PacketType.MAP_PATCH, rid, sim.portal_id, sim.time_s, payload={"patch": patch}
                    )
                )
            for cid in list(ctrl.unexfiltrated_ids):
                sighting = ctrl.local_casualties.get(cid)
                if sighting is not None:
                    self.mesh.enqueue_packet(
                        self.mesh.new_packet(
                            PacketType.CASUALTY_REPORT,
                            rid,
                            sim.portal_id,
                            sim.time_s,
                            payload={"sighting": sighting},
                        )
                    )

        self.mesh.route_packets(
            sim.robots,
            portal_belief_merge_cb=sim.portal_belief_map.merge_patch,
            portal_casualty_cb=sim.record_portal_casualty,
            rng=self._rng,
        )
        self.mesh.update_stigmergic_weights(sim.robots, step_dt)

        portal_xy = sim.get_portal_xy()
        t_retreat = (
            sim.hazard_field.temp_safe_c
            if self.proactive_thermal_rotation
            else sim.hazard_field.temp_distress_c
        )
        for rid, robot in sim.robots.items():
            if robot.is_portal or not robot.is_mobile:
                continue
            ctrl = sim.controllers[rid]
            if robot.temp_c >= t_retreat:
                sim.send_waypoint_goal(rid, portal_xy[0], portal_xy[1], RobotRole.RETREAT.value)
                self._claimed_goals[rid] = portal_xy
            elif robot.unexfil_casualties > 0 and robot.hop_dist_to_portal >= 999:
                sim.send_waypoint_goal(rid, portal_xy[0], portal_xy[1], RobotRole.MULE.value)
                self._claimed_goals[rid] = portal_xy
            elif not ctrl.path:
                gx, gy = self._pick_local_frontier_goal(rid)
                sim.send_waypoint_goal(rid, gx, gy, RobotRole.SCOUT.value)
                self._claimed_goals[rid] = (gx, gy)
