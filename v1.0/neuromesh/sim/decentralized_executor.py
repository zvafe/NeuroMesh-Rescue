"""Strictly decentralized local role executor with zero oracle leakage.

Translates a robot's predicted role (SCOUT, RELAY, MULE, RETREAT) into waypoint
goals using ONLY:
  - the robot's own LocalBeliefMap and local sensor sightings
  - its own somatic telemetry (pose, temp, dT/dt, SoC, hop_dist)
  - 1-hop live RF neighbor states and gossiped node_known_tasks
  - fixed mission-launch portal_xy / vestibule spawn_box coordinates

NEVER reads OracleTeacher, ground_truth_casualties, portal_belief_map,
tunnel_map.find_path, or tunnel_map.is_free.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from neuromesh.core.mesh_plasticity import MeshNetwork
from neuromesh.core.snn_cell import TASK_FEAT_DIM, resolve_lateral_inhibition
from neuromesh.core.types import RobotHealthState, RobotRole
from neuromesh.sim.sim_backend import SimBackend


def sector_key(x: float, y: float, cell_m: float = 8.0) -> str:
    """Coarse spatial task sector ID used for decentralized lateral inhibition claims."""
    sx = int(math.floor(x / max(cell_m, 1e-6)))
    sy = int(math.floor(y / max(cell_m, 1e-6)))
    return f"SEC_{sx}_{sy}"


class DecentralizedExecutor:
    """Executes policy role outputs across active mobile robots using strictly local info."""

    def __init__(
        self,
        seed: int = 0,
        sector_m: float = 8.0,
        disable_thermal_rotation: bool = False,
        disable_lateral_inhibition: bool = False,
        soc_low_threshold: float = 0.25,
        soc_high_threshold: float = 0.85,
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self.sector_m = float(sector_m)
        self.disable_thermal_rotation = bool(disable_thermal_rotation)
        self.disable_lateral_inhibition = bool(disable_lateral_inhibition)
        self.soc_low_threshold = float(soc_low_threshold)
        self.soc_high_threshold = float(soc_high_threshold)

        self._thermal_retreating: set[str] = set()
        self._low_soc_retreating: set[str] = set()
        self._last_task_id: dict[str, str] = {}
        self._last_goal_xy: dict[str, tuple[float, float]] = {}

        # True per-fault recovery tracking
        self._pending_faults: list[dict[str, object]] = []
        self.fault_recovery_latencies_s: list[float] = []

        # Per-step role & task-handoff telemetry
        self.role_history: list[dict[str, Any]] = []
        self.total_tasks_released: int = 0
        self.total_tasks_inhibited: int = 0

    @property
    def _retreating(self) -> set[str]:
        return self._thermal_retreating | self._low_soc_retreating

    def reset(self) -> None:
        self._thermal_retreating.clear()
        self._low_soc_retreating.clear()
        self._last_task_id.clear()
        self._last_goal_xy.clear()
        self._pending_faults.clear()
        self.fault_recovery_latencies_s.clear()
        self.role_history.clear()
        self.total_tasks_released = 0
        self.total_tasks_inhibited = 0

    def register_fault_events(self, events: list[Any], sim: SimBackend) -> None:
        """Record newly faulted non-RETREAT robots' last task/position for recovery-latency tracking."""
        for ev in events:
            prev_tid = self._last_task_id.get(ev.robot_id)
            if prev_tid != "RETREAT":
                prev_goal = self._last_goal_xy.get(ev.robot_id)
                fx, fy = prev_goal if prev_goal is not None else (ev.x, ev.y)
                self._pending_faults.append(
                    {
                        "robot_id": ev.robot_id,
                        "x": fx,
                        "y": fy,
                        "sector": sector_key(fx, fy, self.sector_m),
                        "t_fault": float(ev.timestamp_s),
                        "reclaimed": False,
                    }
                )
            self._thermal_retreating.discard(ev.robot_id)
            self._low_soc_retreating.discard(ev.robot_id)
            self._last_task_id.pop(ev.robot_id, None)
            self._last_goal_xy.pop(ev.robot_id, None)
        _ = sim

    def _safe_staging_spot(self, sim: SimBackend, rid: str, robot_idx: int) -> tuple[float, float]:
        """Spread retreating/charging robots across the fixed portal vestibule dock."""
        sb = sim.tunnel_map.spawn_box
        x_lo, x_hi = float(sb["x_min"]), float(sb["x_max"])
        y_lo, y_hi = float(sb["y_min"]), float(sb["y_max"])
        cols, rows = 3, 6
        c = robot_idx % cols
        r = (robot_idx // cols) % rows
        fx = x_lo + (x_hi - x_lo) * ((c + 0.5) / cols)
        fy = y_lo + (y_hi - y_lo) * ((r + 0.5) / rows)
        bmap = sim.controllers[rid].belief_map
        if not bmap.is_wall_world(fx, fy):
            return (fx, fy)
        return sim.get_portal_xy()

    def _estimate_return_soc_cost(self, sim: SimBackend, x: float, y: float) -> float:
        """Estimate energy needed to return to the portal charging dock (conservative 1.35x factor)."""
        px, py = sim.get_portal_xy()
        dist = 1.35 * math.hypot(x - px, y - py)
        time_s = dist / max(sim.max_speed_mps, 1e-6)
        base_cost = time_s * sim.battery_drain_per_s + dist * sim.battery_drain_per_m
        return float(base_cost * sim.battery_drain_scale)

    def _score_with_task_head(
        self,
        snn_model: Any,
        fr_i: torch.Tensor,
        cands: list[tuple[str, float, float, float]],
        robot_x: float,
        robot_y: float,
        soc: float,
        map_diag: float,
        known_tasks: dict[str, Any],
    ) -> list[tuple[str, float, float, float]]:
        """Optionally add bounded learned task_head affinity score via score_tasks()."""
        if snn_model is None or not hasattr(snn_model, "score_tasks") or not cands:
            return cands
        feats = np.zeros((len(cands), TASK_FEAT_DIM), dtype=np.float32)
        diag = max(map_diag, 1e-6)
        for i, (tid, tx, ty, _base) in enumerate(cands):
            dx = tx - robot_x
            dy = ty - robot_y
            dist_n = math.hypot(dx, dy) / diag
            t_obj = known_tasks.get(tid)
            op_bias = float(t_obj.operator_current + t_obj.priority_bias) if t_obj is not None else 0.0
            is_orph = 1.0 if (t_obj is not None and t_obj.orphaned) else 0.0
            feats[i] = (dx / diag, dy / diag, dist_n, float(np.clip(op_bias / 5.0, -1.0, 1.0)), is_orph, soc)
        with torch.no_grad():
            model_dev = next(snn_model.parameters()).device
            tf = torch.from_numpy(feats).to(model_dev)
            raw_scores = snn_model.score_tasks(fr_i.to(model_dev), tf).cpu().numpy()
        rescored = [
            (tid, tx, ty, base + 0.5 * float(math.tanh(float(raw_scores[i]))))
            for i, (tid, tx, ty, base) in enumerate(cands)
        ]
        rescored.sort(key=lambda item: item[3], reverse=True)
        return rescored

    def _pick_frontier_candidates(
        self,
        sim: SimBackend,
        rid: str,
        mesh: MeshNetwork,
        blocked_sectors: set[str],
        snn_model: Any = None,
        fr_i: torch.Tensor | None = None,
    ) -> list[tuple[str, float, float, float]]:
        """Generate local (task_id, x, y, bid_score) frontier & gossiped task candidates.

        Strictly uses this robot's OWN LocalBeliefMap and node_known_tasks (zero ground-truth reads).
        Power-aware: lower SoC applies a steeper distance penalty so healthier peers win deep tasks.
        """
        robot = sim.robots[rid]
        ctrl = sim.controllers[rid]
        bmap = ctrl.belief_map
        res = bmap.resolution_m
        g = bmap.grid
        h, w = g.shape
        cands: list[tuple[str, float, float, float]] = []

        # Power-aware distance penalty: healthier robots outbid low-SoC robots on distant sectors
        soc_deficit = max(0.0, 1.0 - float(robot.soc))
        dist_pen_task = 0.15 + 0.40 * soc_deficit
        dist_pen_front = 0.12 + 0.40 * soc_deficit

        # 1. Locally known gossiped operator hotspots or fresh unexplored orphaned handoff tasks
        known_tasks = mesh.node_known_tasks.get(rid, {})
        for tid, task in known_tasks.items():
            if task.completed or task.state == "COMPLETED":
                continue
            if tid in blocked_sectors:
                continue
            d = math.hypot(task.x - robot.x, task.y - robot.y)
            if task.source == "handoff":
                gx_t, gy_t = bmap.world_to_grid(task.x, task.y)
                already_seen = bmap.in_bounds_grid(gx_t, gy_t) and bmap.grid[gy_t, gx_t] != -1
                age_s = sim.time_s - float(task.created_at)
                if d <= 2.5 or already_seen or age_s > 12.0:
                    task.completed = True
                    task.state = "COMPLETED"
                    task.orphaned = False
                    task.assigned_to = None
                    continue
                bonus = 11.0 + (6.0 if (task.orphaned or task.state == "ORPHANED") else 0.0)
                cands.append((tid, task.x, task.y, bonus - dist_pen_task * d))
            else:
                bonus = 20.0 + 4.0 * max(0.0, task.operator_current + task.priority_bias)
                if task.orphaned or task.state == "ORPHANED":
                    bonus += 15.0
                cands.append((tid, task.x, task.y, bonus - dist_pen_task * d))

        # 2. Vectorized local frontier cells from this robot's OWN LocalBeliefMap
        if h > 2 and w > 2:
            free = g[1 : h - 1, 1 : w - 1] == 0
            unk_n = (
                (g[0 : h - 2, 1 : w - 1] == -1)
                | (g[2:h, 1 : w - 1] == -1)
                | (g[1 : h - 1, 0 : w - 2] == -1)
                | (g[1 : h - 1, 2:w] == -1)
            )
            # 8-neighbor belief-only wall clearance check (keeps frontiers off concrete corners)
            no_wall_adj = (
                (g[0 : h - 2, 1 : w - 1] != 1)
                & (g[2:h, 1 : w - 1] != 1)
                & (g[1 : h - 1, 0 : w - 2] != 1)
                & (g[1 : h - 1, 2:w] != 1)
                & (g[0 : h - 2, 0 : w - 2] != 1)
                & (g[0 : h - 2, 2:w] != 1)
                & (g[2:h, 0 : w - 2] != 1)
                & (g[2:h, 2:w] != 1)
            )
            fys, fxs = np.where(free & unk_n & no_wall_adj)
            if fys.size == 0:
                fys, fxs = np.where(free & unk_n)
            if fys.size > 0:
                fys = fys + 1
                fxs = fxs + 1
                step = max(1, fys.size // 24)
                near_cands: list[tuple[str, float, float, float]] = []
                for gy, gx in zip(fys[::step], fxs[::step]):
                    wx = (int(gx) + 0.5) * res
                    wy = (int(gy) + 0.5) * res
                    sk = sector_key(wx, wy, self.sector_m)
                    if sk in blocked_sectors:
                        continue
                    d = math.hypot(wx - robot.x, wy - robot.y)
                    score = 10.0 - dist_pen_front * d + 0.06 * wx
                    if d < 2.0:
                        near_cands.append((sk, wx, wy, score - 5.0))
                    else:
                        cands.append((sk, wx, wy, score))
                if not cands and near_cands:
                    cands.extend(near_cands)

        # 3. Fallback: sample unknown cells strictly inside belief-map bounds (no ground-truth check)
        if not cands:
            w_m = w * res
            h_m = h * res
            margin_x = min(4.0, 0.1 * w_m)
            margin_y = min(2.5, 0.1 * h_m)
            for _ in range(24):
                cx = float(self._rng.uniform(margin_x, max(margin_x + 0.5, w_m - margin_x)))
                cy = float(self._rng.uniform(margin_y, max(margin_y + 0.5, h_m - margin_y)))
                gx, gy = bmap.world_to_grid(cx, cy)
                if not bmap.in_bounds_grid(gx, gy) or g[gy, gx] != -1:
                    continue
                sk = sector_key(cx, cy, self.sector_m)
                if sk in blocked_sectors:
                    continue
                d = math.hypot(cx - robot.x, cy - robot.y)
                cands.append((sk, cx, cy, -dist_pen_front * d + 0.02 * cx))

        if not cands:
            # Ultimate belief-only fallback: nearest known-free cell or portal launch point
            px, py = sim.get_portal_xy()
            fx, fy = bmap.nearest_passable_world(robot.x + 2.0, robot.y, known_free_only=True)
            if math.hypot(fx - robot.x, fy - robot.y) < 0.2:
                fx, fy = px, py
            cands.append((sector_key(fx, fy, self.sector_m), fx, fy, -10.0))

        cands.sort(key=lambda item: item[3], reverse=True)
        if snn_model is not None and fr_i is not None:
            map_diag = math.hypot(w * res, h * res)
            top = cands[: min(16, len(cands))]
            top = self._score_with_task_head(
                snn_model, fr_i, top, robot.x, robot.y, float(robot.soc), map_diag, known_tasks
            )
            cands = top + cands[len(top) :]
        return cands

    def _compute_relay_goal(
        self,
        sim: SimBackend,
        rid: str,
        mesh: MeshNetwork,
    ) -> tuple[float, float]:
        """Bridge between lowest-hop portal-facing neighbor and farthest/weakest peer."""
        robot = sim.robots[rid]
        bmap = sim.controllers[rid].belief_map
        nbrs = mesh.get_neighbors(rid)
        portal_xy = sim.get_portal_xy()

        if not nbrs:
            mx = 0.5 * (robot.x + portal_xy[0])
            my = 0.5 * (robot.y + portal_xy[1])
            return bmap.nearest_passable_world(mx, my, known_free_only=False)

        best_nid, best_edge = min(
            nbrs,
            key=lambda ne: (sim.robots[ne[0]].hop_dist_to_portal, ne[1].distance_m),
        )
        p_best = sim.robots[best_nid]

        others = [(nid, edge) for nid, edge in nbrs if nid != best_nid]
        if not others:
            if p_best.hop_dist_to_portal < robot.hop_dist_to_portal:
                return (robot.x, robot.y)
            mx = 0.5 * (robot.x + portal_xy[0])
            my = 0.5 * (robot.y + portal_xy[1])
            return bmap.nearest_passable_world(mx, my, known_free_only=False)

        far_nid, far_edge = max(
            others,
            key=lambda ne: (
                sim.robots[ne[0]].hop_dist_to_portal >= robot.hop_dist_to_portal,
                (1.0 - ne[1].liveness) * 10.0 + ne[1].distance_m,
            ),
        )
        p_far = sim.robots[far_nid]
        if best_edge.liveness > 0.7 and far_edge.liveness > 0.7:
            return (robot.x, robot.y)
        mx = 0.5 * (p_best.x + p_far.x)
        my = 0.5 * (p_best.y + p_far.y)
        return bmap.nearest_passable_world(mx, my, known_free_only=False)

    def _release_if_holding_scout_task(
        self,
        sim: SimBackend,
        mesh: MeshNetwork,
        rid: str,
        broadcast: bool = True,
    ) -> int:
        """If robot holds an active task/sector lease, release locally and optionally broadcast TASK_RELEASE."""
        prev_tid = self._last_task_id.get(rid)
        if prev_tid is None or prev_tid in ("RETREAT", "MULE", "RELAY"):
            return 0
        prev_goal = self._last_goal_xy.get(rid)
        gx, gy = prev_goal if prev_goal is not None else (sim.robots[rid].x, sim.robots[rid].y)
        mesh.release_task_lease(
            rid,
            prev_tid,
            timestamp_s=sim.time_s,
            broadcast=broadcast,
            x=gx,
            y=gy,
        )
        if broadcast:
            self.total_tasks_released += 1
            return 1
        return 0

    def _check_fault_reclamations(self, sim: SimBackend, rid: str, gx: float, gy: float, sk: str) -> int:
        reclaimed = 0
        for rec in self._pending_faults:
            if rec["reclaimed"]:
                continue
            if rec["robot_id"] == rid:
                continue
            if rec["sector"] == sk or math.hypot(gx - float(rec["x"]), gy - float(rec["y"])) <= self.sector_m:
                dt_rec = sim.time_s - float(rec["t_fault"])
                if dt_rec > 0.0:
                    rec["reclaimed"] = True
                    self.fault_recovery_latencies_s.append(dt_rec)
                    reclaimed += 1
        return reclaimed

    def apply_roles(
        self,
        sim: SimBackend,
        mesh: MeshNetwork,
        predicted_roles: dict[str, RobotRole],
        snn_model: Any = None,
        firing_rates: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Apply policy roles strictly locally with deterministic 1-hop lateral inhibition."""
        t_safe = sim.hazard_field.temp_safe_c
        t_distress = sim.hazard_field.temp_distress_c
        portal_xy = sim.get_portal_xy()

        scout_proposals: dict[str, tuple[str, float, float, float]] = {}
        assigned_non_scout: set[str] = set()
        step_stats: dict[str, Any] = {
            "t": float(sim.time_s),
            "SCOUT": 0,
            "RELAY": 0,
            "MULE": 0,
            "RETREAT": 0,
            "CHARGING": 0,
            "IMMOBILIZED_RELAY": 0,
            "DEAD": 0,
            "inhibited": 0,
            "released": 0,
            "reclaimed": 0,
        }

        for rid, robot in sim.robots.items():
            if robot.is_portal:
                continue
            if robot.health == RobotHealthState.DEAD:
                step_stats["DEAD"] += 1
                continue
            if robot.health == RobotHealthState.IMMOBILIZED_RELAY:
                step_stats["IMMOBILIZED_RELAY"] += 1
                continue
            if not robot.is_mobile:
                continue

            ctrl = sim.controllers[rid]
            bmap = ctrl.belief_map
            role = predicted_roles.get(rid, RobotRole.SCOUT)

            # 1a. Low-SoC hysteresis latch (triggers <=0.25 or <return_cost+0.10; clears >=0.85 at dock)
            est_ret = self._estimate_return_soc_cost(sim, robot.x, robot.y)
            if robot.soc <= self.soc_low_threshold or robot.soc < est_ret + 0.10:
                self._low_soc_retreating.add(rid)
            elif (
                rid in self._low_soc_retreating
                and robot.soc >= self.soc_high_threshold
                and sim.is_charging_zone(robot.x, robot.y)
            ):
                self._low_soc_retreating.discard(rid)

            # 1b. Thermal rotation hysteresis latch (>=80C -> retreat until <65C)
            if not self.disable_thermal_rotation:
                if robot.temp_c >= t_distress:
                    self._thermal_retreating.add(rid)
                elif rid in self._thermal_retreating and robot.temp_c < t_safe:
                    self._thermal_retreating.discard(rid)

            force_retreat = (rid in self._low_soc_retreating) or (
                not self.disable_thermal_rotation and (rid in self._thermal_retreating or role == RobotRole.RETREAT)
            )
            if force_retreat:
                step_stats["released"] += self._release_if_holding_scout_task(sim, mesh, rid)
                spot = self._safe_staging_spot(sim, rid, robot.node_idx)
                sim.send_waypoint_goal(rid, spot[0], spot[1], RobotRole.RETREAT.value)
                robot.assigned_task_id = "CHARGE" if rid in self._low_soc_retreating else "RETREAT"
                assigned_non_scout.add(rid)
                self._last_task_id[rid] = "RETREAT"
                self._last_goal_xy[rid] = spot
                step_stats["RETREAT"] += 1
                if robot.is_charging or (rid in self._low_soc_retreating and sim.is_charging_zone(robot.x, robot.y)):
                    step_stats["CHARGING"] += 1
                continue

            # 2. MULE: carry unexfiltrated confirmed sightings toward lowest-hop peer / portal
            if role == RobotRole.MULE and len(ctrl.unexfiltrated_ids) > 0:
                self._release_if_holding_scout_task(sim, mesh, rid, broadcast=False)
                nbrs = mesh.get_neighbors(rid)
                better_nbrs = [
                    sim.robots[nid]
                    for nid, _ in nbrs
                    if sim.robots[nid].hop_dist_to_portal < robot.hop_dist_to_portal
                ]
                if better_nbrs:
                    target_r = min(better_nbrs, key=lambda nr: nr.hop_dist_to_portal)
                    gx, gy = target_r.x, target_r.y
                else:
                    gx, gy = portal_xy
                sim.send_waypoint_goal(rid, gx, gy, RobotRole.MULE.value)
                robot.assigned_task_id = "MULE"
                assigned_non_scout.add(rid)
                self._last_task_id[rid] = "MULE"
                self._last_goal_xy[rid] = (gx, gy)
                step_stats["MULE"] += 1
                continue

            # Also auto-mule if completely disconnected and holding confirmed casualties
            if len(ctrl.unexfiltrated_ids) > 0 and robot.hop_dist_to_portal >= 999:
                self._release_if_holding_scout_task(sim, mesh, rid, broadcast=False)
                sim.send_waypoint_goal(rid, portal_xy[0], portal_xy[1], RobotRole.MULE.value)
                robot.assigned_task_id = "MULE"
                assigned_non_scout.add(rid)
                self._last_task_id[rid] = "MULE"
                self._last_goal_xy[rid] = portal_xy
                step_stats["MULE"] += 1
                continue

            # 3. RELAY: bridge between lowest-hop peer and farthest/weakest peer
            if role == RobotRole.RELAY:
                self._release_if_holding_scout_task(sim, mesh, rid, broadcast=False)
                gx, gy = self._compute_relay_goal(sim, rid, mesh)
                sim.send_waypoint_goal(rid, gx, gy, RobotRole.RELAY.value)
                robot.assigned_task_id = "RELAY"
                assigned_non_scout.add(rid)
                self._last_task_id[rid] = "RELAY"
                self._last_goal_xy[rid] = (gx, gy)
                step_stats["RELAY"] += 1
                continue

            # 4. SCOUT (or MULE with no unexfiltrated casualties): local frontier selection
            need_replan = not ctrl.path or ctrl.goal_xy is None
            if not need_replan and ctrl.goal_xy is not None:
                gx, gy = ctrl.goal_xy
                cx, cy = bmap.world_to_grid(gx, gy)
                if bmap.in_bounds_grid(cx, cy):
                    g = bmap.grid
                    gh, gw = g.shape
                    cell_val = int(g[cy, cx])
                    still_frontier = (cell_val == -1) or (
                        cell_val == 0
                        and 1 <= cx < gw - 1
                        and 1 <= cy < gh - 1
                        and (
                            g[cy - 1, cx] == -1
                            or g[cy + 1, cx] == -1
                            or g[cy, cx - 1] == -1
                            or g[cy, cx + 1] == -1
                        )
                    )
                    if not still_frontier:
                        prev_tid = self._last_task_id.get(rid, "")
                        if not prev_tid.startswith("HOTSPOT_"):
                            need_replan = True

            if need_replan:
                fr_i = firing_rates.get(rid) if firing_rates is not None else None
                cands = self._pick_frontier_candidates(
                    sim, rid, mesh, blocked_sectors=set(), snn_model=snn_model, fr_i=fr_i
                )
                scout_proposals[rid] = cands[0]
            else:
                assert ctrl.goal_xy is not None
                prev_tid = self._last_task_id.get(rid, sector_key(*ctrl.goal_xy, self.sector_m))
                gx, gy = ctrl.goal_xy
                # Keep current goal with hysteresis bonus; tied 100.0 bids resolve via strict total order
                scout_proposals[rid] = (prev_tid, gx, gy, 100.0)

        # Resolve 1-hop lateral inhibition strictly among live connected SCOUT peers
        if scout_proposals:
            inhibited: set[str] = set()
            if not self.disable_lateral_inhibition:
                adj = mesh.get_adjacency()
                scout_ids = sorted(scout_proposals.keys())
                for rid in scout_ids:
                    r_tid, r_gx, r_gy, r_bid = scout_proposals[rid]
                    r_dist = math.hypot(r_gx - sim.robots[rid].x, r_gy - sim.robots[rid].y)
                    local_claims: list[tuple[str, str, float, float]] = [(rid, r_tid, r_bid, r_dist)]
                    for nbr_id, _ in adj.get(rid, ()):
                        if nbr_id in scout_proposals:
                            n_tid, n_gx, n_gy, n_bid = scout_proposals[nbr_id]
                            if n_tid == r_tid:
                                n_dist = math.hypot(n_gx - sim.robots[nbr_id].x, n_gy - sim.robots[nbr_id].y)
                                local_claims.append((nbr_id, n_tid, n_bid, n_dist))
                    if len(local_claims) > 1:
                        _, local_inh = resolve_lateral_inhibition(local_claims)
                        if rid in local_inh:
                            inhibited.add(rid)

            for rid, (tid, gx, gy, _) in scout_proposals.items():
                if rid in inhibited:
                    step_stats["inhibited"] += 1
                    self.total_tasks_inhibited += 1
                    blocked = {
                        scout_proposals[nid][0]
                        for nid, _ in mesh.get_neighbors(rid)
                        if nid in scout_proposals
                    }
                    blocked.add(tid)
                    fr_i = firing_rates.get(rid) if firing_rates is not None else None
                    alts = self._pick_frontier_candidates(
                        sim, rid, mesh, blocked_sectors=blocked, snn_model=snn_model, fr_i=fr_i
                    )
                    tid, gx, gy, _ = alts[0]
                sim.send_waypoint_goal(rid, gx, gy, RobotRole.SCOUT.value)
                sim.robots[rid].assigned_task_id = tid
                mesh.record_task_lease(rid, tid, x=gx, y=gy)
                self._last_task_id[rid] = tid
                self._last_goal_xy[rid] = (gx, gy)
                step_stats["reclaimed"] += self._check_fault_reclamations(sim, rid, gx, gy, tid)
                step_stats["SCOUT"] += 1

        # Allow non-scout, non-retreat passing robots to reclaim orphaned fault sectors if nearby
        for rid in assigned_non_scout:
            if self._last_task_id.get(rid) == "RETREAT":
                continue
            if rid in self._last_goal_xy:
                gx, gy = self._last_goal_xy[rid]
                step_stats["reclaimed"] += self._check_fault_reclamations(
                    sim, rid, gx, gy, sector_key(gx, gy, self.sector_m)
                )

        self.role_history.append(step_stats)
        return step_stats

    def mean_fault_recovery_latency_s(self) -> float:
        """Mean true fault-reclamation latency in seconds, or NaN if no fault was reclaimed."""
        if not self.fault_recovery_latencies_s:
            return float("nan")
        return float(np.mean(self.fault_recovery_latencies_s))
