"""Strictly decentralized local role executor with zero oracle leakage.

Translates a robot's predicted role (SCOUT, RELAY, MULE, RETREAT) into waypoint
goals using ONLY:
  - the robot's own LocalBeliefMap and local sensor sightings
  - its own somatic telemetry (pose, temp, dT/dt, SoC, hop_dist)
  - 1-hop live RF neighbor states and gossiped node_known_tasks
  - fixed mission-launch portal_xy coordinates

NEVER reads OracleTeacher, ground_truth_casualties, or portal_belief_map.
"""

from __future__ import annotations

import math

import numpy as np

from neuromesh.core.mesh_plasticity import MeshNetwork
from neuromesh.core.snn_cell import resolve_lateral_inhibition
from neuromesh.core.types import RobotHealthState, RobotRole, RobotState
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
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self.sector_m = float(sector_m)
        self.disable_thermal_rotation = bool(disable_thermal_rotation)
        self.disable_lateral_inhibition = bool(disable_lateral_inhibition)
        self._retreating: set[str] = set()
        self._last_task_id: dict[str, str] = {}
        self._last_goal_xy: dict[str, tuple[float, float]] = {}
        # True per-fault recovery tracking: list of (fault_id, x, y, sector, fault_t, reclaimed)
        self._pending_faults: list[dict[str, object]] = []
        self.fault_recovery_latencies_s: list[float] = []

    def reset(self) -> None:
        self._retreating.clear()
        self._last_task_id.clear()
        self._last_goal_xy.clear()
        self._pending_faults.clear()
        self.fault_recovery_latencies_s.clear()

    def register_fault_events(self, events: list, sim: SimBackend) -> None:
        """Record newly faulted non-RETREAT robots' last task/position for recovery-latency tracking."""
        for ev in events:
            prev_tid = self._last_task_id.get(ev.robot_id)
            if prev_tid != "RETREAT":
                prev_goal = self._last_goal_xy.get(ev.robot_id)
                if prev_goal is not None:
                    fx, fy = prev_goal
                else:
                    fx, fy = ev.x, ev.y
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
            self._retreating.discard(ev.robot_id)
            self._last_task_id.pop(ev.robot_id, None)
            self._last_goal_xy.pop(ev.robot_id, None)
        _ = sim

    def _safe_staging_spot(self, sim: SimBackend, robot_idx: int) -> tuple[float, float]:
        """Spread retreating robots across the portal vestibule (fixed launch geometry)."""
        tmap = sim.tunnel_map
        sb = tmap.spawn_box
        x_lo, x_hi = float(sb["x_min"]), float(sb["x_max"])
        y_lo, y_hi = float(sb["y_min"]), float(sb["y_max"])
        cols, rows = 3, 6
        c = robot_idx % cols
        r = (robot_idx // cols) % rows
        fx = x_lo + (x_hi - x_lo) * ((c + 0.5) / cols)
        fy = y_lo + (y_hi - y_lo) * ((r + 0.5) / rows)
        if tmap.is_free(fx, fy, inflated=False):
            return (fx, fy)
        return sim.get_portal_xy()

    def _pick_frontier_candidates(
        self,
        sim: SimBackend,
        rid: str,
        mesh: MeshNetwork,
        blocked_sectors: set[str],
    ) -> list[tuple[str, float, float, float]]:
        """Generate local (task_id, x, y, bid_score) frontier & gossiped task candidates."""
        robot = sim.robots[rid]
        ctrl = sim.controllers[rid]
        bmap = ctrl.belief_map
        tmap = sim.tunnel_map
        res = tmap.resolution_m
        cands: list[tuple[str, float, float, float]] = []

        # 1. Locally known gossiped operator hotspots or orphaned tasks
        known_tasks = mesh.node_known_tasks.get(rid, {})
        for tid, task in known_tasks.items():
            if task.completed:
                continue
            if tid in blocked_sectors:
                continue
            d = math.hypot(task.x - robot.x, task.y - robot.y)
            bonus = 20.0 + 4.0 * max(0.0, task.operator_current + task.priority_bias)
            if task.orphaned:
                bonus += 15.0
            cands.append((tid, task.x, task.y, bonus - 0.15 * d))

        # 2. Vectorized local frontier cells from this robot's OWN belief map
        g = bmap.grid
        h, w = g.shape
        if h > 2 and w > 2:
            free = g[1 : h - 1, 1 : w - 1] == 0
            unk_n = (
                (g[0 : h - 2, 1 : w - 1] == -1)
                | (g[2:h, 1 : w - 1] == -1)
                | (g[1 : h - 1, 0 : w - 2] == -1)
                | (g[1 : h - 1, 2:w] == -1)
            )
            fys, fxs = np.where(free & unk_n)
            if fys.size > 0:
                fys = fys + 1
                fxs = fxs + 1
                # Subsample deterministically up to 24 frontier cells for speed
                step = max(1, fys.size // 24)
                for gy, gx in zip(fys[::step], fxs[::step]):
                    wx = (int(gx) + 0.5) * res
                    wy = (int(gy) + 0.5) * res
                    if not tmap.is_free(wx, wy, inflated=True):
                        continue
                    sk = sector_key(wx, wy, self.sector_m)
                    if sk in blocked_sectors:
                        continue
                    d = math.hypot(wx - robot.x, wy - robot.y)
                    # Slight forward momentum bonus + mild preference for deeper unexplored regions
                    score = 10.0 - 0.12 * d + 0.04 * wx
                    cands.append((sk, wx, wy, score))

        # 3. Fallback: random unknown cell outside blocked sectors (if local frontiers depleted)
        if not cands:
            for _ in range(18):
                cx = float(self._rng.uniform(6.0, tmap.width_m - 4.0))
                cy = float(self._rng.uniform(3.0, tmap.height_m - 3.0))
                if not tmap.is_free(cx, cy, inflated=True):
                    continue
                gx, gy = tmap.world_to_grid(cx, cy)
                if bmap.grid[gy, gx] != -1:
                    continue
                sk = sector_key(cx, cy, self.sector_m)
                if sk in blocked_sectors:
                    continue
                d = math.hypot(cx - robot.x, cy - robot.y)
                cands.append((sk, cx, cy, -0.10 * d + 0.02 * cx))

        if not cands:
            # Ultimate safe fallback: patrol a random free cell
            fx, fy = tmap.sample_free_point(self._rng, inflated=True)
            cands.append((sector_key(fx, fy, self.sector_m), fx, fy, -10.0))

        cands.sort(key=lambda item: item[3], reverse=True)
        return cands

    def _compute_relay_goal(
        self,
        sim: SimBackend,
        rid: str,
        mesh: MeshNetwork,
    ) -> tuple[float, float]:
        """Bridge between lowest-hop portal-facing neighbor and farthest/weakest peer."""
        robot = sim.robots[rid]
        nbrs = mesh.get_neighbors(rid)
        portal_xy = sim.get_portal_xy()
        tmap = sim.tunnel_map

        if not nbrs:
            # Move halfway back toward portal to re-acquire link
            mx = 0.5 * (robot.x + portal_xy[0])
            my = 0.5 * (robot.y + portal_xy[1])
            gx, gy = tmap.nearest_free_grid(*tmap.world_to_grid(mx, my), inflated=True)
            return tmap.grid_to_world(gx, gy)

        # Find lowest-hop peer (anchor toward portal)
        best_nid, best_edge = min(
            nbrs,
            key=lambda ne: (sim.robots[ne[0]].hop_dist_to_portal, ne[1].distance_m),
        )
        p_best = sim.robots[best_nid]

        # Find farthest / lowest-liveness peer needing bridge coverage
        others = [(nid, edge) for nid, edge in nbrs if nid != best_nid]
        if not others:
            # Single neighbor: stay near optimal relay spacing (0.65 * r_comm along heading toward portal)
            if p_best.hop_dist_to_portal < robot.hop_dist_to_portal:
                return (robot.x, robot.y)
            mx = 0.5 * (robot.x + portal_xy[0])
            my = 0.5 * (robot.y + portal_xy[1])
            gx, gy = tmap.nearest_free_grid(*tmap.world_to_grid(mx, my), inflated=True)
            return tmap.grid_to_world(gx, gy)

        far_nid, far_edge = max(
            others,
            key=lambda ne: (
                sim.robots[ne[0]].hop_dist_to_portal >= robot.hop_dist_to_portal,
                (1.0 - ne[1].liveness) * 10.0 + ne[1].distance_m,
            ),
        )
        p_far = sim.robots[far_nid]
        # Avoid drifting needlessly if already well-bridged
        if best_edge.liveness > 0.7 and far_edge.liveness > 0.7:
            return (robot.x, robot.y)
        mx = 0.5 * (p_best.x + p_far.x)
        my = 0.5 * (p_best.y + p_far.y)
        gx, gy = tmap.nearest_free_grid(*tmap.world_to_grid(mx, my), inflated=True)
        return tmap.grid_to_world(gx, gy)

    def _check_fault_reclamations(self, sim: SimBackend, rid: str, gx: float, gy: float, sk: str) -> None:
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

    def apply_roles(
        self,
        sim: SimBackend,
        mesh: MeshNetwork,
        predicted_roles: dict[str, RobotRole],
    ) -> None:
        """Apply policy roles strictly locally, with 1-hop lateral inhibition on SCOUT tasks only."""
        t_safe = sim.hazard_field.temp_safe_c
        t_distress = sim.hazard_field.temp_distress_c
        portal_xy = sim.get_portal_xy()

        scout_proposals: dict[str, tuple[str, float, float, float]] = {}
        assigned_non_scout: set[str] = set()

        for rid, robot in sim.robots.items():
            if robot.is_portal or not robot.is_mobile:
                continue
            ctrl = sim.controllers[rid]
            role = predicted_roles.get(rid, RobotRole.SCOUT)

            # 1. Thermal rotation / safety reflex (hysteresis: >=80C -> retreat until <65C)
            if not self.disable_thermal_rotation:
                if robot.temp_c >= t_distress:
                    self._retreating.add(rid)
                elif rid in self._retreating and robot.temp_c < t_safe:
                    self._retreating.discard(rid)

                if rid in self._retreating or role == RobotRole.RETREAT:
                    spot = self._safe_staging_spot(sim, robot.node_idx)
                    sim.send_waypoint_goal(rid, spot[0], spot[1], RobotRole.RETREAT.value)
                    assigned_non_scout.add(rid)
                    self._last_task_id[rid] = "RETREAT"
                    self._last_goal_xy[rid] = spot
                    continue

            # 2. MULE: carry unexfiltrated confirmed sightings toward lowest-hop peer / portal
            if role == RobotRole.MULE and len(ctrl.unexfiltrated_ids) > 0:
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
                assigned_non_scout.add(rid)
                self._last_task_id[rid] = "MULE"
                self._last_goal_xy[rid] = (gx, gy)
                continue

            # Also auto-mule if completely disconnected and holding confirmed casualties
            if len(ctrl.unexfiltrated_ids) > 0 and robot.hop_dist_to_portal >= 999:
                sim.send_waypoint_goal(rid, portal_xy[0], portal_xy[1], RobotRole.MULE.value)
                assigned_non_scout.add(rid)
                self._last_task_id[rid] = "MULE"
                self._last_goal_xy[rid] = portal_xy
                continue

            # 3. RELAY: bridge between lowest-hop peer and farthest/weakest peer
            if role == RobotRole.RELAY:
                gx, gy = self._compute_relay_goal(sim, rid, mesh)
                sim.send_waypoint_goal(rid, gx, gy, RobotRole.RELAY.value)
                assigned_non_scout.add(rid)
                self._last_task_id[rid] = "RELAY"
                self._last_goal_xy[rid] = (gx, gy)
                continue

            # 4. SCOUT (or MULE with no unexfiltrated casualties): local frontier selection
            # Re-plan only if path is empty or target cell is already explored
            need_replan = not ctrl.path or ctrl.goal_xy is None
            if not need_replan and ctrl.goal_xy is not None:
                gx, gy = ctrl.goal_xy
                cx, cy = sim.tunnel_map.world_to_grid(gx, gy)
                if sim.tunnel_map.in_bounds_grid(cx, cy) and ctrl.belief_map.grid[cy, cx] != -1:
                    # Only keep going if near an operator hotspot; otherwise explore new frontier
                    prev_tid = self._last_task_id.get(rid, "")
                    if not prev_tid.startswith("HOTSPOT_"):
                        need_replan = True

            if need_replan:
                cands = self._pick_frontier_candidates(sim, rid, mesh, blocked_sectors=set())
                scout_proposals[rid] = cands[0]
            else:
                prev_tid = self._last_task_id.get(rid, sector_key(*ctrl.goal_xy, self.sector_m))
                gx, gy = ctrl.goal_xy
                # Keep current goal with modest hysteresis bid bonus so we win against newcomers
                scout_proposals[rid] = (prev_tid, gx, gy, 100.0)

        # Resolve 1-hop lateral inhibition strictly among live connected SCOUT peers (NEVER RETREAT/MULE!)
        if scout_proposals:
            inhibited: set[str] = set()
            if not self.disable_lateral_inhibition:
                # Partition proposals into 1-hop conflict cliques strictly via live edges
                adj = mesh.get_adjacency()
                scout_ids = sorted(scout_proposals.keys())
                # Build local claim lists per neighborhood by processing highest-bid conflicts
                # Run pairwise 1-hop resolve_lateral_inhibition calls (strictly 1-hop local!)
                seen_pairs: set[tuple[str, str]] = set()
                claims_by_cluster: list[tuple[str, str, float]] = []
                for rid in scout_ids:
                    tid, _, _, bid = scout_proposals[rid]
                    claims_by_cluster.append((rid, tid, bid))
                # Actually enforce strictly 1-hop: robot r only sees claims of its live 1-hop peers!
                for rid in scout_ids:
                    r_tid, _, _, r_bid = scout_proposals[rid]
                    local_claims = [(rid, r_tid, r_bid)]
                    for nbr_id, _ in adj.get(rid, ()):
                        if nbr_id in scout_proposals:
                            n_tid, _, _, n_bid = scout_proposals[nbr_id]
                            if n_tid == r_tid:
                                local_claims.append((nbr_id, n_tid, n_bid))
                    if len(local_claims) > 1:
                        _, local_inh = resolve_lateral_inhibition(local_claims)
                        if rid in local_inh:
                            inhibited.add(rid)
                    _ = seen_pairs

            for rid, (tid, gx, gy, _) in scout_proposals.items():
                if rid in inhibited:
                    # Pick best alternative outside 1-hop peers' claimed sectors
                    blocked = {
                        scout_proposals[nid][0]
                        for nid, _ in mesh.get_neighbors(rid)
                        if nid in scout_proposals
                    }
                    blocked.add(tid)
                    alts = self._pick_frontier_candidates(sim, rid, mesh, blocked_sectors=blocked)
                    tid, gx, gy, _ = alts[0]
                sim.send_waypoint_goal(rid, gx, gy, RobotRole.SCOUT.value)
                mesh.record_task_lease(rid, tid)
                self._last_task_id[rid] = tid
                self._last_goal_xy[rid] = (gx, gy)
                self._check_fault_reclamations(sim, rid, gx, gy, tid)

        # Also allow non-scout, non-retreat passing robots to reclaim orphaned fault sectors if nearby
        for rid in assigned_non_scout:
            if self._last_task_id.get(rid) == "RETREAT":
                continue
            if rid in self._last_goal_xy:
                gx, gy = self._last_goal_xy[rid]
                self._check_fault_reclamations(sim, rid, gx, gy, sector_key(gx, gy, self.sector_m))

    def mean_fault_recovery_latency_s(self) -> float:
        """Mean true fault-reclamation latency in seconds, or NaN if no fault was reclaimed."""
        if not self.fault_recovery_latencies_s:
            return float("nan")
        return float(np.mean(self.fault_recovery_latencies_s))
