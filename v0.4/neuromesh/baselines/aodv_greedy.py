"""Baseline 1: Classical AODV-style shortest-hop routing + greedy nearest-task dispatch."""

from __future__ import annotations

import math

import numpy as np

from neuromesh.core.mesh_plasticity import MeshNetwork, PlasticityConfig
from neuromesh.core.types import PacketType, RobotHealthState, RobotRole
from neuromesh.sim.sim_backend import SimBackend


class AODVGreedyBaseline:
    """Decentralized non-learning baseline using shortest-hop routing and greedy exploration."""

    def __init__(self, sim: SimBackend, relay_reuse_enabled: bool = True) -> None:
        self.sim = sim
        cfg = PlasticityConfig.from_config(sim.config)
        cfg.plasticity_enabled = False  # Classical fixed-weight shortest-hop AODV
        cfg.relay_reuse_enabled = relay_reuse_enabled
        self.mesh = MeshNetwork(config=cfg, portal_id=sim.portal_id)
        self._rng = np.random.default_rng(sim.seed + 77)
        self._claimed_goals: dict[str, tuple[float, float]] = {}

    def _pick_local_frontier_goal(self, rid: str) -> tuple[float, float]:
        robot = self.sim.robots[rid]
        ctrl = self.sim.controllers[rid]
        bmap = ctrl.belief_map
        tmap = self.sim.tunnel_map

        # Prefer nearest unknown cell sampled strictly outside known cells in local belief map
        best_pt: tuple[float, float] | None = None
        best_d = 1e18
        for _ in range(25):
            cx = float(self._rng.uniform(6.0, tmap.width_m - 4.0))
            cy = float(self._rng.uniform(3.0, tmap.height_m - 3.0))
            if not tmap.is_free(cx, cy, inflated=True):
                continue
            gx, gy = tmap.world_to_grid(cx, cy)
            if bmap.grid[gy, gx] != -1:
                continue
            # Soft deconfliction against 1-hop neighbors' claimed goals
            too_close = any(
                math.hypot(cx - ox, cy - oy) < 5.0
                for other, (ox, oy) in self._claimed_goals.items()
                if other != rid
            )
            if too_close:
                continue
            d = math.hypot(cx - robot.x, cy - robot.y)
            if d < best_d:
                best_d = d
                best_pt = (cx, cy)

        if best_pt is not None:
            return best_pt
        return tmap.sample_free_point(self._rng, inflated=True)

    def step(self, dt: float | None = None, enable_random_faults: bool = True) -> None:
        sim = self.sim
        step_dt = sim.default_dt_s if dt is None else float(dt)

        # 1. Advance simulator physics
        sim.step(dt=step_dt, enable_random_faults=enable_random_faults)

        # 2. Update shortest-hop AODV mesh topology
        self.mesh.update_topology_and_heartbeats(
            sim.get_active_edges(), sim.robots, sim.time_s, step_dt
        )

        # 3. Emit local map patches and casualty detections toward Portal Neuron 0
        for rid, robot in sim.robots.items():
            if robot.is_portal or robot.health == RobotHealthState.DEAD:
                continue
            ctrl = sim.controllers[rid]
            patch = sim.get_local_occupancy_patch(rid)
            if patch is not None and len(patch) > 0:
                pkt = self.mesh.new_packet(
                    packet_type=PacketType.MAP_PATCH,
                    src_id=rid,
                    dst_id=sim.portal_id,
                    timestamp_s=sim.time_s,
                    ttl=16,
                    payload={"patch": patch},
                )
                self.mesh.enqueue_packet(pkt)

            for cid in list(ctrl.unexfiltrated_ids):
                sighting = ctrl.local_casualties.get(cid)
                if sighting is not None:
                    pkt = self.mesh.new_packet(
                        packet_type=PacketType.CASUALTY_REPORT,
                        src_id=rid,
                        dst_id=sim.portal_id,
                        timestamp_s=sim.time_s,
                        ttl=16,
                        payload={"sighting": sighting},
                    )
                    self.mesh.enqueue_packet(pkt)

        # 4. Route packets across live edges (only arriving at Portal when connected!)
        self.mesh.route_packets(
            sim.robots,
            portal_belief_merge_cb=sim.portal_belief_map.merge_patch,
            portal_casualty_cb=sim.record_portal_casualty,
        )

        # 5. Greedy per-robot dispatch using strictly local state
        portal_xy = sim.get_portal_xy()
        t_distress = sim.hazard_field.temp_distress_c
        for rid, robot in sim.robots.items():
            if robot.is_portal or not robot.is_mobile:
                continue
            ctrl = sim.controllers[rid]
            if robot.temp_c >= t_distress:
                sim.send_waypoint_goal(rid, portal_xy[0], portal_xy[1], RobotRole.RETREAT.value)
                self._claimed_goals[rid] = portal_xy
            elif robot.unexfil_casualties > 0 and robot.hop_dist_to_portal >= 999:
                sim.send_waypoint_goal(rid, portal_xy[0], portal_xy[1], RobotRole.MULE.value)
                self._claimed_goals[rid] = portal_xy
            elif not ctrl.path:
                gx, gy = self._pick_local_frontier_goal(rid)
                sim.send_waypoint_goal(rid, gx, gy, RobotRole.SCOUT.value)
                self._claimed_goals[rid] = (gx, gy)
