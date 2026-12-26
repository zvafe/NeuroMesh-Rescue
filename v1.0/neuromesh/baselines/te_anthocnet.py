"""Post-audit baseline: Thermal- and SoC-Aware Classical Routing + Greedy Dispatch (T-E-AntHocNet).

Directly tests whether NeuroMesh outperforms classical bio-inspired/thermal MANET routing
(AntHocNet, ACOLBR, Ant Backpressure, TARA, HTTRP) given the EXACT same node temperature T_j,
battery SoC_j, liveness lease timeout, and immobilized-relay policy.
"""

from __future__ import annotations

import math

import numpy as np

from neuromesh.core.mesh_plasticity import MeshNetwork, PlasticityConfig
from neuromesh.core.types import PacketType, RobotHealthState, RobotRole, RobotState, SynapseEdge
from neuromesh.sim.sim_backend import SimBackend


class TEAntHocNetMesh(MeshNetwork):
    """Adaptive pheromone routing with quadratic thermal & residual-SoC next-hop cost.

    Avoids double-penalizing temperature/SoC: pheromone weights evaporate at constant
    baseline rate lambda_0 while fatigue enters solely via composite_link_cost.
    """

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

    def _link_step_cost(
        self,
        from_id: str,
        to_id: str,
        edge: SynapseEdge,
        robots: dict[str, RobotState],
        use_weights: bool = True,
    ) -> float:
        _ = from_id
        if not use_weights:
            return 1.0
        rb = robots.get(to_id)
        if rb is None:
            return 1.0 / max(edge.weight, 0.05)
        return self.composite_link_cost(rb, edge.weight)

    def update_stigmergic_weights(self, robots: dict[str, RobotState], dt: float) -> None:
        """Update pheromone weights with constant baseline evaporation lambda_0 (no double-penalty)."""
        cfg = self.config
        if not cfg.plasticity_enabled:
            for edge in self.edges.values():
                edge.weight = 1.0
            self._interval_delivered.clear()
            return
        if dt <= 0.0:
            return
        _ = robots
        for key, edge in self.edges.items():
            acked_downstream = self._interval_delivered.pop(key, 0)
            phi_rate = acked_downstream / max(dt, 1e-9)
            edge.weight = self.integrate_stigmergic_weight(
                w_old=edge.weight,
                phi_rate=phi_rate,
                lam_eff=cfg.lambda_0,
                eta=cfg.eta_hebb,
                dt=dt,
                w_min=cfg.w_min,
                w_max=cfg.w_max,
            )


class TEAntHocNetBaseline:
    """Classical thermal-/SoC-aware AntHocNet-style routing paired with greedy dispatch."""

    def __init__(
        self,
        sim: SimBackend,
        relay_reuse_enabled: bool = True,
        link_drop_prob: float = 0.0,
        proactive_thermal_rotation: bool = False,
    ) -> None:
        self.sim = sim
        self.proactive_thermal_rotation = bool(proactive_thermal_rotation)
        cfg = PlasticityConfig.from_config(sim.config)
        cfg.plasticity_enabled = True
        cfg.relay_reuse_enabled = relay_reuse_enabled
        cfg.link_drop_prob = float(link_drop_prob)
        self.mesh = TEAntHocNetMesh(config=cfg, portal_id=sim.portal_id)
        self.sim.mesh = self.mesh
        self._rng = np.random.default_rng(sim.seed + 131)
        self._claimed_goals: dict[str, tuple[float, float]] = {}
        self._retreating: set[str] = set()

    def _on_casualty_ack(self, robot_id: str, casualty_id: str) -> None:
        ctrl = self.sim.controllers.get(robot_id)
        if ctrl is not None:
            ctrl.mark_casualty_exfiltrated(casualty_id)

    def _pick_local_frontier_goal(self, rid: str) -> tuple[float, float]:
        robot = self.sim.robots[rid]
        ctrl = self.sim.controllers[rid]
        bmap = ctrl.belief_map
        tmap = self.sim.tunnel_map

        # Strictly restrict goal deconfliction to live 1-hop neighbors (no global dict!)
        nbr_ids = {nid for nid, _ in self.mesh.get_neighbors(rid)}
        peer_goals = [
            self._claimed_goals[nid]
            for nid in nbr_ids
            if nid in self._claimed_goals
        ]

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
            if any(math.hypot(cx - ox, cy - oy) < 5.0 for ox, oy in peer_goals):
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
            sim.get_active_edges(), sim.robots, sim.time_s, step_dt, rng=self._rng
        )

        for rid, robot in sim.robots.items():
            if robot.is_portal or robot.health == RobotHealthState.DEAD:
                continue
            ctrl = sim.controllers[rid]
            patch = sim.get_local_occupancy_patch(rid)
            if patch is not None and len(patch) > 0:
                self.mesh.enqueue_packet(
                    self.mesh.new_packet(
                        PacketType.MAP_PATCH, rid, sim.portal_id, sim.time_s, ttl=16, payload={"patch": patch}
                    )
                )
            for cid in list(ctrl.unexfiltrated_ids):
                if not self.mesh.can_emit_casualty_report(rid, cid, sim.time_s):
                    continue
                sighting = ctrl.local_casualties.get(cid)
                if sighting is not None:
                    self.mesh.mark_casualty_report_emitted(rid, cid, sim.time_s)
                    self.mesh.enqueue_packet(
                        self.mesh.new_packet(
                            PacketType.CASUALTY_REPORT,
                            rid,
                            sim.portal_id,
                            sim.time_s,
                            ttl=16,
                            payload={"sighting": sighting},
                        )
                    )

        self.mesh.route_packets(
            sim.robots,
            portal_belief_merge_cb=sim.portal_belief_map.merge_patch,
            portal_casualty_cb=sim.record_portal_casualty,
            casualty_ack_cb=self._on_casualty_ack,
            rng=self._rng,
        )
        self.mesh.update_stigmergic_weights(sim.robots, step_dt)

        portal_xy = sim.get_portal_xy()
        # Standardized thermal retreat hysteresis: enter >=80C (or 65C if proactive), exit <65C
        t_safe = sim.hazard_field.temp_safe_c
        t_retreat = (
            t_safe
            if self.proactive_thermal_rotation
            else sim.hazard_field.temp_distress_c
        )
        for rid, robot in sim.robots.items():
            if robot.is_portal or not robot.is_mobile:
                self._retreating.discard(rid)
                continue
            ctrl = sim.controllers[rid]
            if robot.temp_c >= t_retreat:
                self._retreating.add(rid)
            elif rid in self._retreating and robot.temp_c < t_safe:
                self._retreating.discard(rid)
            if rid in self._retreating:
                sim.send_waypoint_goal(rid, portal_xy[0], portal_xy[1], RobotRole.RETREAT.value)
                self._claimed_goals[rid] = portal_xy
            elif robot.unexfil_casualties > 0 and robot.hop_dist_to_portal >= 999:
                sim.send_waypoint_goal(rid, portal_xy[0], portal_xy[1], RobotRole.MULE.value)
                self._claimed_goals[rid] = portal_xy
            elif not ctrl.path or robot.role == RobotRole.RETREAT:
                gx, gy = self._pick_local_frontier_goal(rid)
                sim.send_waypoint_goal(rid, gx, gy, RobotRole.SCOUT.value)
                self._claimed_goals[rid] = (gx, gy)
