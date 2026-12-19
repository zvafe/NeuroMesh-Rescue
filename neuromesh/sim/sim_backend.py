"""Simplified cooperative exploration simulator with retreat-or-link-and-help."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from neuromesh.core.hooks import BaseLinkHook, ConservatismConfig
from neuromesh.core.mesh_plasticity import MeshConfig, MeshNetwork
from neuromesh.core.snn_cell import MAX_FRONTIERS
from neuromesh.core.types import FrontierCandidate, RobotMode, RobotState
from neuromesh.sim.local_controller import LocalController
from neuromesh.sim.procedural_maps import default_explore_config, generate_procedural_map
from neuromesh.sim.tunnel_map import TunnelMap


class ExploreSimBackend:
    """Hazard-free decentralized exploration simulator for studying emergent cooperation."""

    def __init__(
        self,
        tunnel_map: TunnelMap,
        config: dict[str, Any] | None = None,
        num_robots: int = 6,
        seed: int = 1000,
        map_share: bool = True,
        use_peer_intent: bool = True,
        conservatism: ConservatismConfig | None = None,
        base_link_hook: BaseLinkHook | None = None,
        max_frontiers: int = MAX_FRONTIERS,
    ) -> None:
        self.tunnel_map = tunnel_map
        self.config = config if config is not None else default_explore_config()
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.num_robots = int(num_robots)
        self.map_share = bool(map_share)
        self.use_peer_intent = bool(use_peer_intent)
        self.max_frontiers = int(max_frontiers)

        comm_cfg = self.config.get("comm", {})
        self.r_comm_m = float(comm_cfg.get("r_comm_m", 16.0))
        self.require_los = bool(comm_cfg.get("require_los", True))
        self.mesh = MeshNetwork(
            config=MeshConfig(
                tau_hb_s=float(comm_cfg.get("tau_hb_s", 1.5)),
                theta_dead=float(comm_cfg.get("theta_dead", 0.25)),
            )
        )

        sensor_cfg = self.config.get("sensor", {})
        self.fov_range_m = float(sensor_cfg.get("fov_range_m", 7.0))
        self.fov_deg = float(sensor_cfg.get("fov_deg", 140.0))
        self.num_rays = int(sensor_cfg.get("num_rays", 23))

        robot_cfg = self.config.get("robot", {})
        self.max_speed_mps = float(robot_cfg.get("max_speed_mps", 2.5))
        self.waypoint_reach_m = float(robot_cfg.get("waypoint_reach_m", 0.85))
        self.home_reach_m = float(robot_cfg.get("home_reach_m", 2.2))

        mission_cfg = self.config.get("mission", {})
        self.horizon_s = float(mission_cfg.get("horizon_s", 90.0))
        self.default_dt_s = float(mission_cfg.get("dt_s", 0.2))
        self.decision_interval_s = float(mission_cfg.get("decision_interval_s", 0.8))

        self.conservatism = conservatism if conservatism is not None else ConservatismConfig(0.0)
        self.base_link_hook = base_link_hook if base_link_hook is not None else BaseLinkHook()
        self.base_link_hook.reset()

        self.time_s = 0.0
        self.step_count = 0
        self.arena_scale_m = float(math.hypot(self.tunnel_map.width_m, self.tunnel_map.height_m))

        # True union explored grid (ONLY for reward / evaluation / visualization — never given to robots!)
        self.union_explored = np.full(
            (self.tunnel_map.height_cells, self.tunnel_map.width_cells), -1, dtype=np.int8
        )
        self.union_known_free = 0

        self.robots: dict[str, RobotState] = {}
        self.controllers: dict[str, LocalController] = {}
        self.frontiers_by_robot: dict[str, list[FrontierCandidate]] = {}

        # Metrics tracking
        self.t50_s: float | None = None
        self.t80_s: float | None = None
        self.t95_s: float | None = None
        self.t_complete_s: float | None = None
        self.retreat_rejoin_count = 0
        self.decision_events = 0
        self.conflict_events = 0
        self.dispersion_samples: list[float] = []
        self._trail_sample_t = 0.0
        self._last_edges: list[tuple[str, str, float]] = []

        self._init_robots()
        # Initial 360-ish scan so robots immediately discover starting area & frontiers
        for rid, robot in self.robots.items():
            ctrl = self.controllers[rid]
            old_fov = ctrl.fov_deg
            ctrl.fov_deg = 360.0
            ctrl.num_rays = max(ctrl.num_rays, 36)
            ctrl.update_sensors(robot)
            ctrl.fov_deg = old_fov
            ctrl.num_rays = self.num_rays
            self._merge_into_union(ctrl.belief_map.grid)
        self._update_mesh_and_sharing(dt=self.default_dt_s)
        self.refresh_frontiers()

    @classmethod
    def from_yaml(
        cls,
        config_path: str | Path,
        num_robots: int = 6,
        seed: int = 1000,
        map_share: bool = True,
        use_peer_intent: bool = True,
        conservatism: ConservatismConfig | None = None,
        base_link_hook: BaseLinkHook | None = None,
        horizon_s: float | None = None,
    ) -> ExploreSimBackend:
        """Load geometry/comm/sensor/robot sections from YAML, ignoring any legacy hazards."""
        with Path(config_path).open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        tmap = TunnelMap.from_config(cfg)
        clean_cfg = {
            "comm": cfg.get("comm", {}),
            "sensor": {
                "fov_range_m": max(7.0, float(cfg.get("sensor", {}).get("fov_range_m", 6.0))),
                "fov_deg": max(140.0, float(cfg.get("sensor", {}).get("fov_deg", 110.0))),
                "num_rays": max(21, int(cfg.get("sensor", {}).get("num_rays", 19))),
            },
            "robot": {
                "max_speed_mps": float(cfg.get("robot", {}).get("max_speed_mps", 2.5)),
                "waypoint_reach_m": float(cfg.get("robot", {}).get("waypoint_reach_m", 0.85)),
                "home_reach_m": 2.5,
            },
            "mission": {
                "dt_s": 0.2,
                "decision_interval_s": 0.8,
                "horizon_s": float(
                    horizon_s if horizon_s is not None else cfg.get("mission", {}).get("horizon_s", 160.0)
                ),
            },
        }
        return cls(
            tunnel_map=tmap,
            config=clean_cfg,
            num_robots=num_robots,
            seed=seed,
            map_share=map_share,
            use_peer_intent=use_peer_intent,
            conservatism=conservatism,
            base_link_hook=base_link_hook,
        )

    @classmethod
    def from_procedural(
        cls,
        num_robots: int = 6,
        seed: int = 1000,
        kind: str | None = None,
        width_m: float = 48.0,
        height_m: float = 36.0,
        r_comm_m: float = 16.0,
        map_share: bool = True,
        use_peer_intent: bool = True,
        horizon_s: float = 75.0,
        conservatism: ConservatismConfig | None = None,
        base_link_hook: BaseLinkHook | None = None,
    ) -> ExploreSimBackend:
        rng = np.random.default_rng(seed)
        tmap = generate_procedural_map(rng, kind=kind, width_m=width_m, height_m=height_m)
        cfg = default_explore_config(r_comm_m=r_comm_m)
        cfg["mission"]["horizon_s"] = float(horizon_s)
        return cls(
            tunnel_map=tmap,
            config=cfg,
            num_robots=num_robots,
            seed=seed,
            map_share=map_share,
            use_peer_intent=use_peer_intent,
            conservatism=conservatism,
            base_link_hook=base_link_hook,
        )

    def _init_robots(self) -> None:
        sb = self.tunnel_map.spawn_box
        x_range = (float(sb["x_min"]), float(sb["x_max"]))
        y_range = (float(sb["y_min"]), float(sb["y_max"]))
        px, py = self.tunnel_map.portal_xy

        for i in range(self.num_robots):
            rid = f"R{i + 1:02d}"
            sx, sy = self.tunnel_map.sample_free_point(
                self.rng, x_range=x_range, y_range=y_range, inflated=False
            )
            self.robots[rid] = RobotState(
                robot_id=rid,
                node_idx=i,
                x=sx,
                y=sy,
                start_x=px,
                start_y=py,
                theta=float(self.rng.uniform(-0.8, 0.8)),
                mode=RobotMode.EXPLORING,
                trail=[(sx, sy)],
            )
            self.controllers[rid] = LocalController(
                robot_id=rid,
                tunnel_map=self.tunnel_map,
                max_speed_mps=self.max_speed_mps,
                waypoint_reach_m=self.waypoint_reach_m,
                fov_range_m=self.fov_range_m,
                fov_deg=self.fov_deg,
                num_rays=self.num_rays,
            )

    def _merge_into_union(self, belief_grid: np.ndarray) -> None:
        new_free = (self.union_explored == -1) & (belief_grid == 0)
        if np.any(new_free):
            self.union_known_free += int(new_free.sum())
            self.union_explored[new_free] = 0
        new_wall = (self.union_explored != 1) & (belief_grid == 1)
        if np.any(new_wall):
            self.union_explored[new_wall] = 1

    def get_active_edges(self) -> list[tuple[str, str, float]]:
        nodes = list(self.robots.values())
        r_comm_sq = self.r_comm_m * self.r_comm_m
        edges: list[tuple[str, str, float]] = []
        has_los = self.tunnel_map.has_line_of_sight
        req_los = self.require_los
        n = len(nodes)
        for i in range(n):
            a = nodes[i]
            for j in range(i + 1, n):
                b = nodes[j]
                dx = b.x - a.x
                dy = b.y - a.y
                dsq = dx * dx + dy * dy
                if dsq <= r_comm_sq and ((not req_los) or has_los(a.x, a.y, b.x, b.y)):
                    edges.append((a.robot_id, b.robot_id, math.sqrt(dsq)))
        self._last_edges = edges
        return edges

    def _update_mesh_and_sharing(self, dt: float) -> None:
        phys_edges = self.get_active_edges()
        self.mesh.update(phys_edges, self.robots, self.time_s, dt)

        # Share local belief maps bidirectionally over active 1-hop RF edges
        if self.map_share:
            for edge in self.mesh.edges.values():
                ca = self.controllers[edge.src_id]
                cb = self.controllers[edge.dst_id]
                added_a = ca.belief_map.merge_from(cb.belief_map)
                added_b = cb.belief_map.merge_from(ca.belief_map)
                if added_a or added_b:
                    self.mesh.total_patches_shared += 1
                    # Clear blacklisted frontiers if newly merged info opened a route
                    ca.unreachable_frontiers.clear()
                    cb.unreachable_frontiers.clear()

    def refresh_frontiers(self) -> dict[str, list[FrontierCandidate]]:
        """Extract local belief-map frontiers for each robot and annotate 1-hop peer info."""
        total_free = self.tunnel_map.total_free_cells
        frontiers: dict[str, list[FrontierCandidate]] = {}

        for rid, robot in self.robots.items():
            ctrl = self.controllers[rid]
            robot.local_coverage = ctrl.belief_map.coverage_fraction(total_free)
            cands = ctrl.belief_map.extract_frontiers(
                robot.x,
                robot.y,
                max_candidates=self.max_frontiers,
                min_cluster_cells=3,
                blacklisted_cells=ctrl.unreachable_frontiers,
            )
            nbr_ids = self.mesh.neighbors.get(rid, ())
            for c in cands:
                min_pg = 1e6
                min_pp = 1e6
                for nid in nbr_ids:
                    nr = self.robots[nid]
                    pd = math.hypot(c.x - nr.x, c.y - nr.y)
                    if pd < min_pp:
                        min_pp = pd
                    if nr.goal_xy is not None and nr.is_exploring:
                        gd = math.hypot(c.x - nr.goal_xy[0], c.y - nr.goal_xy[1])
                        if gd < min_pg:
                            min_pg = gd
                c.min_peer_goal_dist_m = min_pg
                c.min_peer_pos_dist_m = min_pp
            robot.local_frontier_count = len(cands)
            frontiers[rid] = cands

        self.frontiers_by_robot = frontiers
        return frontiers

    def apply_frontier_actions(self, chosen_indices: dict[str, int]) -> None:
        """Apply per-robot frontier choices and handle retreat-or-link-and-help transitions."""
        exploring_goals: list[tuple[float, float]] = []

        for rid, robot in self.robots.items():
            ctrl = self.controllers[rid]
            cands = self.frontiers_by_robot.get(rid, [])
            nbr_ids = self.mesh.neighbors.get(rid, ())

            if robot.mode == RobotMode.EXPLORING:
                if not cands:
                    # Per-robot local frontier exhaustion -> retreat to start (or link & help!)
                    robot.mode = RobotMode.REPORTING
                    self.base_link_hook.on_explore_complete(robot, self.time_s)
                    ctrl.set_goal((robot.x, robot.y), (robot.start_x, robot.start_y))
                    robot.goal_xy = (robot.start_x, robot.start_y)
                    continue

                k = int(chosen_indices.get(rid, 0))
                k = max(0, min(len(cands) - 1, k))
                fc = cands[k]
                ok = ctrl.set_goal((robot.x, robot.y), (fc.x, fc.y))
                if not ok:
                    # Try fallback nearest reachable candidate
                    for alt in cands:
                        if ctrl.set_goal((robot.x, robot.y), (alt.x, alt.y)):
                            fc = alt
                            ok = True
                            break
                if ok:
                    robot.goal_xy = (fc.x, fc.y)
                    exploring_goals.append((fc.x, fc.y))
                else:
                    robot.mode = RobotMode.REPORTING
                    self.base_link_hook.on_explore_complete(robot, self.time_s)
                    ctrl.set_goal((robot.x, robot.y), (robot.start_x, robot.start_y))
                    robot.goal_xy = (robot.start_x, robot.start_y)

            elif robot.mode == RobotMode.REPORTING:
                # Retreat-or-link-and-help rule:
                # If linked with a peer and new frontiers appear (from merged belief)
                # OR (in no-map-share ablation) a peer is actively exploring nearby, rejoin!
                rejoin = False
                if cands:
                    rejoin = True
                elif (not self.map_share) and any(
                    self.robots[nid].is_exploring for nid in nbr_ids
                ):
                    rejoin = True
                if rejoin:
                    robot.mode = RobotMode.EXPLORING
                    robot.rejoin_count += 1
                    self.retreat_rejoin_count += 1
                    if cands:
                        k = max(0, min(len(cands) - 1, int(chosen_indices.get(rid, 0))))
                        fc = cands[k]
                        if ctrl.set_goal((robot.x, robot.y), (fc.x, fc.y)):
                            robot.goal_xy = (fc.x, fc.y)
                            exploring_goals.append((fc.x, fc.y))
                    else:
                        # Follow closest actively exploring peer when map sharing is disabled
                        active_peers = [self.robots[nid] for nid in nbr_ids if self.robots[nid].is_exploring]
                        if active_peers:
                            peer = min(
                                active_peers,
                                key=lambda p: math.hypot(p.x - robot.x, p.y - robot.y),
                            )
                            target = peer.goal_xy if peer.goal_xy is not None else (peer.x, peer.y)
                            ctrl.set_goal((robot.x, robot.y), target)
                            robot.goal_xy = target
                else:
                    ctrl.set_goal((robot.x, robot.y), (robot.start_x, robot.start_y))
                    robot.goal_xy = (robot.start_x, robot.start_y)

        # Measure frontier-selection conflict rate (fraction of exploring robots picking a goal within 4m of a peer's goal)
        if len(exploring_goals) >= 2:
            self.decision_events += len(exploring_goals)
            for i in range(len(exploring_goals)):
                gx1, gy1 = exploring_goals[i]
                for j in range(len(exploring_goals)):
                    if i == j:
                        continue
                    gx2, gy2 = exploring_goals[j]
                    if math.hypot(gx1 - gx2, gy1 - gy2) < 4.0:
                        self.conflict_events += 1
                        break

    def step_physics(self, duration_s: float, dt: float | None = None) -> float:
        """Advance robot motion, FOV sensing, mesh sharing, and reporting checks.

        Returns delta team coverage fraction gained during this interval.
        """
        sub_dt = float(self.default_dt_s if dt is None else dt)
        n_sub = max(1, int(round(duration_s / max(sub_dt, 1e-6))))
        prev_cov = self.team_coverage()

        for _ in range(n_sub):
            self.time_s += sub_dt
            self.step_count += 1

            for rid, robot in self.robots.items():
                if robot.mode == RobotMode.RETURNED:
                    robot.vx = 0.0
                    robot.vy = 0.0
                    continue
                ctrl = self.controllers[rid]
                ctrl.step_motion(robot, sub_dt)
                ctrl.update_sensors(robot)
                self._merge_into_union(ctrl.belief_map.grid)

                if robot.mode == RobotMode.REPORTING:
                    dist_home = math.hypot(robot.x - robot.start_x, robot.y - robot.start_y)
                    if dist_home <= self.home_reach_m:
                        robot.mode = RobotMode.RETURNED
                        robot.reported = True
                        ctrl.clear_goal()
                        robot.goal_xy = None
                        self.base_link_hook.try_establish_base_link(robot, self.time_s)
                        alive_ids = [r.robot_id for r in self.robots.values() if not r.is_returned]
                        if alive_ids:
                            self.base_link_hook.recall_all_alive(alive_ids, self.time_s)

            self._update_mesh_and_sharing(dt=sub_dt)

            self._trail_sample_t += sub_dt
            if self._trail_sample_t >= 0.6:
                self._trail_sample_t = 0.0
                for robot in self.robots.values():
                    robot.trail.append((robot.x, robot.y))
                self._record_dispersion()

            cov = self.team_coverage()
            if self.t50_s is None and cov >= 0.50:
                self.t50_s = self.time_s
            if self.t80_s is None and cov >= 0.80:
                self.t80_s = self.time_s
            if self.t95_s is None and cov >= 0.95:
                self.t95_s = self.time_s
            if self.t_complete_s is None and (cov >= 0.98 or self.all_returned()):
                self.t_complete_s = self.time_s

            if self.all_returned():
                break

        self.refresh_frontiers()
        return self.team_coverage() - prev_cov

    def _record_dispersion(self) -> None:
        exp_robots = [r for r in self.robots.values() if r.is_exploring]
        if len(exp_robots) < 2:
            return
        dists: list[float] = []
        for i in range(len(exp_robots)):
            for j in range(i + 1, len(exp_robots)):
                dists.append(
                    math.hypot(
                        exp_robots[i].x - exp_robots[j].x,
                        exp_robots[i].y - exp_robots[j].y,
                    )
                )
        self.dispersion_samples.append(float(np.mean(dists)))

    def team_coverage(self) -> float:
        denom = max(1, self.tunnel_map.total_free_cells)
        return float(min(1.0, self.union_known_free / denom))

    def all_returned(self) -> bool:
        return all(r.is_returned for r in self.robots.values())

    def is_done(self) -> bool:
        return self.time_s >= self.horizon_s or self.all_returned()

    def global_stats_vector(self) -> np.ndarray:
        """Global team summary vector for the CentralizedCritic ONLY during training."""
        n = max(1, len(self.robots))
        frac_exp = sum(1 for r in self.robots.values() if r.is_exploring) / n
        frac_rep = sum(1 for r in self.robots.values() if r.is_reporting) / n
        disp = (
            float(np.mean(self.dispersion_samples[-5:])) / self.arena_scale_m
            if self.dispersion_samples
            else 0.0
        )
        return np.array(
            [
                self.team_coverage(),
                frac_exp,
                frac_rep,
                min(1.0, len(self.robots) / 20.0),
                min(1.0, self.time_s / max(self.horizon_s, 1.0)),
                min(1.0, disp),
            ],
            dtype=np.float32,
        )

    def conservatism_penalty(self, dt_s: float) -> float:
        """Evaluate conservatism dial hook across robots (strictly 0.0 when conservatism == 0)."""
        if self.conservatism.conservatism <= 0.0:
            return 0.0
        total = 0.0
        for rid, r in self.robots.items():
            d = math.hypot(r.x - r.start_x, r.y - r.start_y)
            connected = len(self.mesh.neighbors.get(rid, ())) > 0
            total += self.conservatism.compute_penalty(d, connected, dt_s)
        return total / max(1, len(self.robots))

    def summary_metrics(self, mean_firing_rate: float = 0.0) -> dict[str, Any]:
        """Compute full suite of exploration & emergent-cooperation metrics."""
        # Trajectory overlap: fraction of visited 2m cells touched by >= 2 robots
        cell_counts: dict[tuple[int, int], int] = {}
        for ctrl in self.controllers.values():
            for cell in ctrl.visited_cells:
                cell_counts[cell] = cell_counts.get(cell, 0) + 1
        total_cells = max(1, len(cell_counts))
        overlap_cells = sum(1 for c in cell_counts.values() if c >= 2)
        traj_overlap = overlap_cells / total_cells

        total_scanned = sum(r.cells_scanned_total for r in self.robots.values())
        redundant_scan_ratio = total_scanned / max(1, self.union_known_free)
        total_dist = sum(r.distance_traveled_m for r in self.robots.values())
        cov_efficiency = (self.union_known_free * (self.tunnel_map.resolution_m ** 2)) / max(
            1.0, total_dist
        )

        return {
            "map": self.tunnel_map.name,
            "seed": self.seed,
            "num_robots": self.num_robots,
            "map_share": self.map_share,
            "use_peer_intent": self.use_peer_intent,
            "team_coverage": self.team_coverage(),
            "t50_s": self.t50_s if self.t50_s is not None else self.horizon_s,
            "t80_s": self.t80_s if self.t80_s is not None else self.horizon_s,
            "t95_s": self.t95_s if self.t95_s is not None else self.horizon_s,
            "t_complete_s": self.t_complete_s if self.t_complete_s is not None else self.horizon_s,
            "trajectory_overlap": float(traj_overlap),
            "redundant_scan_ratio": float(redundant_scan_ratio),
            "mean_pairwise_dist_m": float(np.mean(self.dispersion_samples))
            if self.dispersion_samples
            else 0.0,
            "frontier_conflict_rate": float(self.conflict_events / max(1, self.decision_events)),
            "retreat_rejoin_count": int(self.retreat_rejoin_count),
            "returned_count": sum(1 for r in self.robots.values() if r.is_returned),
            "total_distance_m": float(total_dist),
            "coverage_efficiency_m2_per_m": float(cov_efficiency),
            "mean_firing_rate": float(mean_firing_rate),
        }
