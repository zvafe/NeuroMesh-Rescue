"""Privileged Global Oracle Teacher (Stage 1 BC/DAgger & Baseline 2 upper bound)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from neuromesh.core.types import RobotHealthState, RobotRole, Task, TaskType
from neuromesh.sim.sim_backend import SimBackend


@dataclass(slots=True)
class OracleDecision:
    """High-level teacher assignment for a single robot."""

    robot_id: str
    role: RobotRole
    goal_xy: tuple[float, float]
    task_id: str | None = None


class OracleTeacher:
    """Centralized omniscient solver assuming infinite Wi-Fi range and zero latency."""

    def __init__(self, thermal_rotate_frac: float = 0.72, relay_count: int = 2) -> None:
        self.thermal_rotate_frac = float(thermal_rotate_frac)
        self.relay_count = int(relay_count)

    def _safe_staging_spot(self, sim: SimBackend, robot_idx: int) -> tuple[float, float]:
        """Spread cooling/retreating robots around the portal vestibule so they never pile up."""
        tmap = sim.tunnel_map
        sb = tmap.spawn_box
        x_lo, x_hi = float(sb["x_min"]), float(sb["x_max"])
        y_lo, y_hi = float(sb["y_min"]), float(sb["y_max"])
        # Deterministic lattice spread inside the cool staging area
        cols = 3
        rows = 6
        c = robot_idx % cols
        r = (robot_idx // cols) % rows
        fx = x_lo + (x_hi - x_lo) * ((c + 0.5) / cols)
        fy = y_lo + (y_hi - y_lo) * ((r + 0.5) / rows)
        if tmap.is_free(fx, fy, inflated=False):
            return (fx, fy)
        return tmap.portal_xy

    def _generate_candidate_waypoints(
        self,
        sim: SimBackend,
        operator_tasks: list[Task] | None = None,
    ) -> list[tuple[str, float, float, float]]:
        """Build list of (task_id, x, y, priority_bonus) candidates.

        Includes:
          1. Operator-injected "Explore More Here" hotspots (highest priority).
          2. Ground-truth casualties not yet exfiltrated.
          3. Unexplored free sectors spread across both bores / mine galleries.
          4. Cooler fallback patrol sectors so robots never collapse onto Neuron 0.
        """
        candidates: list[tuple[str, float, float, float]] = []
        tmap = sim.tunnel_map

        # 1. Operator-injected hotspots (weighted by neuromodulatory current + priority_bias)
        if operator_tasks:
            for t in operator_tasks:
                if t.task_type == TaskType.OPERATOR_HOTSPOT and not t.completed:
                    if tmap.is_free(t.x, t.y, inflated=False):
                        bonus = -25.0 - 8.0 * max(0.0, t.operator_current + t.priority_bias)
                        candidates.append((t.task_id, t.x, t.y, bonus))

        # 2. High priority: ground-truth casualties not yet exfiltrated
        for cid, cas in sim.ground_truth_casualties.items():
            if not cas.exfiltrated:
                candidates.append((f"CAS_{cid}", cas.x, cas.y, -35.0))

        # 3. Unexplored coarse sectors across the entire arena
        xs = np.linspace(12.0, tmap.width_m - 6.0, 14)
        ys = np.linspace(4.0, tmap.height_m - 4.0, 5)
        fallback_cool: list[tuple[str, float, float, float]] = []
        for ix, x in enumerate(xs):
            for iy, y in enumerate(ys):
                fx, fy = float(x), float(y)
                if not tmap.is_free(fx, fy, inflated=True):
                    continue
                gx, gy = tmap.world_to_grid(fx, fy)
                env_t = sim.hazard_field.ambient_temp(fx, fy, sim.time_s)
                if sim.portal_belief_map.grid[gy, gx] == -1:
                    candidates.append((f"SEC_{ix}_{iy}", fx, fy, 0.0))
                elif env_t < sim.hazard_field.temp_safe_c:
                    fallback_cool.append((f"PATROL_{ix}_{iy}", fx, fy, 10.0))

        # Only add cool patrol sectors if fewer than 6 frontier/casualty targets remain
        if len(candidates) < 6:
            candidates.extend(fallback_cool)

        if not candidates:
            # Spread across safe staging slots instead of collapsing onto exact portal point
            candidates.append(("STAGE_0", *self._safe_staging_spot(sim, 0), 0.0))
        return candidates

    def plan(
        self,
        sim: SimBackend,
        operator_tasks: list[Task] | None = None,
    ) -> dict[str, OracleDecision]:
        """Compute optimal global team assignments using Hungarian min-cost matching."""
        decisions: dict[str, OracleDecision] = {}
        t_lethal = sim.hazard_field.temp_lethal_c
        t_rotate = self.thermal_rotate_frac * t_lethal

        mobile_ids: list[str] = []
        for rid, robot in sim.robots.items():
            if robot.is_portal or robot.health == RobotHealthState.DEAD:
                continue
            if robot.health == RobotHealthState.IMMOBILIZED_RELAY:
                decisions[rid] = OracleDecision(
                    robot_id=rid,
                    role=RobotRole.IMMOBILIZED_RELAY,
                    goal_xy=(robot.x, robot.y),
                    task_id=None,
                )
                continue
            # Proactive thermal rotation toward a SPREAD staging spot before burnout
            if robot.temp_c >= t_rotate:
                spot = self._safe_staging_spot(sim, robot.node_idx)
                decisions[rid] = OracleDecision(
                    robot_id=rid,
                    role=RobotRole.RETREAT,
                    goal_xy=spot,
                    task_id="THERMAL_RETREAT",
                )
                continue
            # Mule exfiltration if carrying unexfiltrated casualty while disconnected
            if robot.unexfil_casualties > 0 and robot.hop_dist_to_portal >= 999:
                spot = self._safe_staging_spot(sim, robot.node_idx)
                decisions[rid] = OracleDecision(
                    robot_id=rid,
                    role=RobotRole.MULE,
                    goal_xy=spot,
                    task_id="MULE_EXFIL",
                )
                continue
            mobile_ids.append(rid)

        if not mobile_ids:
            return decisions

        # Hold a small number of cool units at cross-passages as relay bridges
        relay_spots = [
            (float(cp["x"]), 0.5 * (float(cp["y_min"]) + float(cp["y_max"])))
            for cp in sim.tunnel_map.cross_passages
        ]
        n_relays = min(self.relay_count, len(relay_spots), max(0, len(mobile_ids) // 5))
        for r_idx in range(n_relays):
            rx, ry = relay_spots[r_idx]
            best_rid = min(
                mobile_ids,
                key=lambda rid: math.hypot(sim.robots[rid].x - rx, sim.robots[rid].y - ry)
                + 0.2 * max(0.0, sim.robots[rid].temp_c - sim.hazard_field.ambient_temp_c),
            )
            mobile_ids.remove(best_rid)
            decisions[best_rid] = OracleDecision(
                robot_id=best_rid,
                role=RobotRole.RELAY,
                goal_xy=(rx, ry),
                task_id=f"RELAY_{r_idx + 1}",
            )

        if not mobile_ids:
            return decisions

        candidates = self._generate_candidate_waypoints(sim, operator_tasks=operator_tasks)
        n_rob = len(mobile_ids)
        n_cand = len(candidates)
        cost = np.zeros((n_rob, n_cand), dtype=np.float64)

        for i, rid in enumerate(mobile_ids):
            r = sim.robots[rid]
            for j, (_, cx, cy, pri_bonus) in enumerate(candidates):
                dist = math.hypot(cx - r.x, cy - r.y)
                env_t = sim.hazard_field.ambient_temp(cx, cy, sim.time_s)
                heat_pen = max(0.0, env_t - sim.hazard_field.temp_safe_c) * 0.45
                cost[i, j] = dist + pri_bonus + heat_pen

        row_ind, col_ind = linear_sum_assignment(cost)
        assigned: set[str] = set()
        for i, j in zip(row_ind, col_ind):
            rid = mobile_ids[i]
            tid, cx, cy, _ = candidates[j]
            assigned.add(rid)
            decisions[rid] = OracleDecision(
                robot_id=rid,
                role=RobotRole.SCOUT,
                goal_xy=(cx, cy),
                task_id=tid,
            )

        # Fallback: spread any surplus robots evenly across remaining candidates
        for k, rid in enumerate(mobile_ids):
            if rid not in assigned:
                tid, cx, cy, _ = candidates[k % len(candidates)]
                decisions[rid] = OracleDecision(
                    robot_id=rid,
                    role=RobotRole.SCOUT,
                    goal_xy=(cx, cy),
                    task_id=tid,
                )

        return decisions
