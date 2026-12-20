"""v0.2 Cooperative exploration simulator with multi-hop relays & transitive mesh gossip."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from neuromesh.core.hooks import BaseLinkHook, ConservatismConfig
from neuromesh.core.mesh_plasticity import BASE_ANCHOR_ID, MeshConfig, MeshNetwork
from neuromesh.core.snn_cell import MAX_FRONTIERS
from neuromesh.core.types import FrontierCandidate, RobotMode, RobotState
from neuromesh.sim.local_controller import LocalController
from neuromesh.sim.procedural_maps import default_explore_config, generate_procedural_map
from neuromesh.sim.tunnel_map import TunnelMap


class ExploreSimBackend:
    """Hazard-free decentralized exploration simulator with dynamic multi-hop relay chains.

    Robots connected through ANY number of relays form a single transitive connected
    component and can communicate across arbitrarily many hops.
    """

    def __init__(
        self,
        tunnel_map: TunnelMap,
        config: dict[str, Any] | None = None,
        num_robots: int = 8,
        seed: int = 1000,
        map_share: bool = True,
        use_peer_intent: bool = True,
        enable_relays: bool = True,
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
        self.enable_relays = bool(enable_relays)
        self.max_frontiers = int(max_frontiers)

        comm_cfg = self.config.get("comm", {})
        self.r_comm_m = float(comm_cfg.get("r_comm_m", 18.0))
        self.require_los = bool(comm_cfg.get("require_los", True))
        self.mesh = MeshNetwork(
            config=MeshConfig(
                tau_hb_s=float(comm_cfg.get("tau_hb_s", 1.5)),
                theta_dead=float(comm_cfg.get("theta_dead", 0.25)),
            )
        )

        sensor_cfg = self.config.get("sensor", {})
        self.fov_range_m = float(sensor_cfg.get("fov_range_m", 8.5))
        self.fov_deg = float(sensor_cfg.get("fov_deg", 150.0))
        self.num_rays = int(sensor_cfg.get("num_rays", 23))

        robot_cfg = self.config.get("robot", {})
        self.max_speed_mps = float(robot_cfg.get("max_speed_mps", 2.8))
        self.waypoint_reach_m = float(robot_cfg.get("waypoint_reach_m", 0.9))
        self.home_reach_m = float(robot_cfg.get("home_reach_m", 2.6))

        mission_cfg = self.config.get("mission", {})
        self.horizon_s = float(mission_cfg.get("horizon_s", 115.0))
        self.default_dt_s = float(mission_cfg.get("dt_s", 0.25))
        self.decision_interval_s = float(mission_cfg.get("decision_interval_s", 1.0))

        self.conservatism = conservatism if conservatism is not None else ConservatismConfig(0.0)
        self.base_link_hook = base_link_hook if base_link_hook is not None else BaseLinkHook()
        self.base_link_hook.reset()

        self.time_s = 0.0
        self.step_count = 0
        self.arena_scale_m = float(math.hypot(self.tunnel_map.width_m, self.tunnel_map.height_m))

        # Evaluation grids (NEVER exposed to robots!)
        self.union_explored = np.full(
            (self.tunnel_map.height_cells, self.tunnel_map.width_cells), -1, dtype=np.int8
        )
        self.union_known_free = 0
        # Exact map received by BASE_N0 transitively through any number of relays
        self.base_synced_grid = np.full(
            (self.tunnel_map.height_cells, self.tunnel_map.width_cells), -1, dtype=np.int8
        )
        self.base_synced_free = 0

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
        self.component_count_samples: list[int] = []
        self.relay_active_samples: list[int] = []
        self.max_hop_observed = 0
        self._trail_sample_t = 0.0
        self._last_edges: list[tuple[str, str, float]] = []

        self._init_robots()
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
        num_robots: int = 8,
        seed: int = 1000,
        map_share: bool = True,
        use_peer_intent: bool = True,
        enable_relays: bool = True,
        conservatism: ConservatismConfig | None = None,
        base_link_hook: BaseLinkHook | None = None,
        horizon_s: float | None = None,
    ) -> ExploreSimBackend:
        with Path(config_path).open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        tmap = TunnelMap.from_config(cfg)
        clean_cfg = {
            "comm": cfg.get("comm", {}),
            "sensor": {
                "fov_range_m": max(8.0, float(cfg.get("sensor", {}).get("fov_range_m", 6.0))),
                "fov_deg": max(145.0, float(cfg.get("sensor", {}).get("fov_deg", 110.0))),
                "num_rays": max(21, int(cfg.get("sensor", {}).get("num_rays", 19))),
            },
            "robot": {
                "max_speed_mps": float(cfg.get("robot", {}).get("max_speed_mps", 2.8)),
                "waypoint_reach_m": float(cfg.get("robot", {}).get("waypoint_reach_m", 0.9)),
                "home_reach_m": 2.6,
            },
            "mission": {
                "dt_s": 0.25,
                "decision_interval_s": 1.0,
                "horizon_s": float(
                    horizon_s if horizon_s is not None else cfg.get("mission", {}).get("horizon_s", 180.0)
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
            enable_relays=enable_relays,
            conservatism=conservatism,
            base_link_hook=base_link_hook,
        )

    @classmethod
    def from_procedural(
        cls,
        num_robots: int = 8,
        seed: int = 1000,
        kind: str | None = None,
        width_m: float = 84.0,
        height_m: float = 60.0,
        r_comm_m: float = 18.0,
        map_share: bool = True,
        use_peer_intent: bool = True,
        enable_relays: bool = True,
        horizon_s: float = 115.0,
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
            enable_relays=enable_relays,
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

    def _merge_into_base_synced(self, belief_grid: np.ndarray) -> bool:
        new_free = (self.base_synced_grid == -1) & (belief_grid == 0)
        changed = False
        if np.any(new_free):
            self.base_synced_free += int(new_free.sum())
            self.base_synced_grid[new_free] = 0
            changed = True
        new_wall = (self.base_synced_grid != 1) & (belief_grid == 1)
        if np.any(new_wall):
            self.base_synced_grid[new_wall] = 1
            changed = True
        return changed

    def get_active_edges(self) -> list[tuple[str, str, float]]:
        """Compute active 1-hop RF links between robots AND from robots to BASE_N0."""
        nodes = list(self.robots.values())
        px, py = self.tunnel_map.portal_xy
        r_comm_sq = self.r_comm_m * self.r_comm_m
        edges: list[tuple[str, str, float]] = []
        has_los = self.tunnel_map.has_line_of_sight
        req_los = self.require_los
        n = len(nodes)
        for i in range(n):
            a = nodes[i]
            # Link to fixed base anchor N0
            bdx = a.x - px
            bdy = a.y - py
            bdsq = bdx * bdx + bdy * bdy
            if bdsq <= r_comm_sq and ((not req_los) or has_los(a.x, a.y, px, py)):
                edges.append((BASE_ANCHOR_ID, a.robot_id, math.sqrt(bdsq)))
            # Links between robots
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
        self.mesh.update(phys_edges, self.robots, self.time_s, dt, base_id=BASE_ANCHOR_ID)
        if self.mesh.max_hop_to_base > self.max_hop_observed:
            self.max_hop_observed = self.mesh.max_hop_to_base

        # Transitive multi-hop belief-map sharing across EVERY connected component!
        # If robot A is linked to robot Z through 5 relays, A and Z talk directly.
        if self.map_share:
            for comp in self.mesh.components:
                if len(comp) < 2:
                    continue
                # Fast skip if every robot in this component already matches the same version
                first_bm = self.controllers[comp[0]].belief_map
                if not hasattr(self, "_comp_sig_cache"):
                    self._comp_sig_cache: dict[tuple[str, ...], tuple[int, ...]] = {}
                ckey = tuple(comp)
                sig = (self.mesh.total_links_formed,) + tuple(self.controllers[r].belief_map.version for r in comp)
                if self._comp_sig_cache.get(ckey) == sig:
                    continue

                acc = first_bm.grid.copy()
                changed_any = False
                contributors: list[str] = []
                for rid in comp[1:]:
                    g = self.controllers[rid].belief_map.grid
                    nf = (acc == -1) & (g != -1)
                    nw = (acc == 0) & (g == 1)
                    upd = nf | nw
                    if np.any(upd):
                        acc[upd] = g[upd]
                        changed_any = True
                        contributors.append(rid)
                if not changed_any:
                    self._comp_sig_cache[ckey] = sig
                    continue
                src_rep = contributors[0] if contributors else comp[0]
                for rid in comp:
                    ctrl = self.controllers[rid]
                    bm = ctrl.belief_map
                    new_mask = (bm.grid == -1) & (acc != -1)
                    wall_fix = (bm.grid == 0) & (acc == 1)
                    upd = new_mask | wall_fix
                    if np.any(upd):
                        was_free = new_mask & (acc == 0)
                        bm.grid[upd] = acc[upd]
                        bm.known_count += int(new_mask.sum())
                        bm.known_free_count += int(was_free.sum())
                        bm.version += 1
                        ctrl.unreachable_frontiers.clear()
                        self.mesh.total_patches_shared += 1
                        if len(comp) >= 3 and rid != src_rep:
                            self.mesh.record_multihop_delivery(src_rep, rid, self.robots)
                self._comp_sig_cache[ckey] = (self.mesh.total_links_formed,) + tuple(self.controllers[r].belief_map.version for r in comp)

        # Sync any robot in the BASE_N0 connected component into base_synced_grid (skip unchanged)
        if not hasattr(self, "_last_base_ver"):
            self._last_base_ver: dict[str, int] = {}
        for rid in self.mesh.base_component_robots:
            bm = self.controllers[rid].belief_map
            if self._last_base_ver.get(rid, -1) == bm.version:
                continue
            self._last_base_ver[rid] = bm.version
            synced = self._merge_into_base_synced(bm.grid)
            if synced and self.robots[rid].hop_to_base >= 2:
                self.mesh.record_multihop_delivery(rid, BASE_ANCHOR_ID, self.robots)

    def _build_relay_candidates(
        self, rid: str, robot: RobotState, ctrl: LocalController
    ) -> list[FrontierCandidate]:
        """Propose up to 2 dynamic relay-bridge waypoints strictly from local mesh & belief."""
        if not self.enable_relays or self.num_robots < 3:
            return []
        peers = self.mesh.component_peers(rid) if self.map_share else self.mesh.robot_neighbors(rid)
        if not peers:
            return []

        relays: list[FrontierCandidate] = []
        res = ctrl.belief_map.resolution_m
        bm = ctrl.belief_map

        def _snap_free(wx: float, wy: float) -> tuple[float, float]:
            gx = max(0, min(bm.width_cells - 1, int(math.floor(wx / res))))
            gy = max(0, min(bm.height_cells - 1, int(math.floor(wy / res))))
            if bm.grid[gy, gx] == 0:
                return ((gx + 0.5) * res, (gy + 0.5) * res)
            ngx, ngy = bm._nearest_passable(gx, gy, known_free_only=True)
            if bm.grid[ngy, ngx] == 0:
                return ((ngx + 0.5) * res, (ngy + 0.5) * res)
            ngx, ngy = bm._nearest_passable(gx, gy, known_free_only=False)
            return ((ngx + 0.5) * res, (ngy + 0.5) * res)

        explorers = [self.robots[p] for p in peers if self.robots[p].is_exploring]
        if explorers:
            px, py = robot.start_x, robot.start_y
            farthest = max(explorers, key=lambda r: math.hypot(r.x - px, r.y - py))
            f_dist = math.hypot(farthest.x - px, farthest.y - py)
            if f_dist > 0.85 * self.r_comm_m:
                anchors = [self.robots[p] for p in peers if self.robots[p].hop_to_base < robot.hop_to_base]
                if robot.is_connected_to_base and anchors:
                    anc = min(anchors, key=lambda r: math.hypot(r.x - farthest.x, r.y - farthest.y))
                    ax, ay = anc.x, anc.y
                else:
                    ax, ay = px, py
                dx, dy = farthest.x - ax, farthest.y - ay
                d_af = math.hypot(dx, dy)
                if d_af > 0.65 * self.r_comm_m:
                    step = min(0.72 * self.r_comm_m, 0.55 * d_af)
                    tx, ty = _snap_free(ax + (dx / d_af) * step, ay + (dy / d_af) * step)
                    dist_r = math.hypot(tx - robot.x, ty - robot.y)
                    gain = min(1.0, (f_dist - self.r_comm_m) / max(self.arena_scale_m * 0.5, 1.0))
                    relays.append(
                        FrontierCandidate(
                            x=tx, y=ty, size=10, dist_m=dist_r, is_relay=True, relay_gain=max(0.1, gain)
                        )
                    )

        nbrs = [self.robots[n] for n in self.mesh.robot_neighbors(rid)]
        stretched = [
            nr for nr in nbrs if 0.65 * self.r_comm_m <= math.hypot(nr.x - robot.x, nr.y - robot.y) <= self.r_comm_m
        ]
        if stretched:
            nr = max(stretched, key=lambda r: math.hypot(r.x - robot.x, r.y - robot.y))
            mx, my = _snap_free(0.5 * (robot.x + nr.x), 0.5 * (robot.y + nr.y))
            d_pair = math.hypot(nr.x - robot.x, nr.y - robot.y)
            relays.append(
                FrontierCandidate(
                    x=mx,
                    y=my,
                    size=8,
                    dist_m=math.hypot(mx - robot.x, my - robot.y),
                    is_relay=True,
                    relay_gain=float(np.clip(d_pair / max(self.r_comm_m, 1.0), 0.2, 1.0)),
                )
            )
        return relays[:2]

    def refresh_frontiers(self) -> dict[str, list[FrontierCandidate]]:
        """Extract local belief-map frontiers (cached per component!) + relay-bridge candidates."""
        total_free = self.tunnel_map.total_free_cells
        frontiers: dict[str, list[FrontierCandidate]] = {}
        max_f = self.max_frontiers - 2 if (self.enable_relays and self.num_robots >= 3) else self.max_frontiers

        # When map_share=True, all robots in a component share the exact same belief map!
        # Cluster once per component instead of N times.
        comp_clusters: dict[int, list[tuple[int, int, float, float, int]]] = {}
        for rid, robot in self.robots.items():
            ctrl = self.controllers[rid]
            robot.local_coverage = ctrl.belief_map.coverage_fraction(total_free)
            if self.map_share and robot.component_id >= 0:
                clusters = comp_clusters.get(robot.component_id)
                if clusters is None:
                    clusters = ctrl.belief_map.extract_frontier_clusters(min_cluster_cells=3)
                    comp_clusters[robot.component_id] = clusters
            else:
                clusters = ctrl.belief_map.extract_frontier_clusters(min_cluster_cells=3)

            cands = ctrl.belief_map.select_frontiers_from_clusters(
                clusters,
                robot.x,
                robot.y,
                max_candidates=max_f,
                blacklisted_cells=ctrl.unreachable_frontiers,
            )
            robot.local_frontier_count = len(cands)
            if cands:
                cands.extend(self._build_relay_candidates(rid, robot, ctrl))

            peer_ids = (
                self.mesh.component_peers(rid) if self.map_share else self.mesh.robot_neighbors(rid)
            )
            for c in cands:
                min_pg = 1e6
                min_pp = 1e6
                for nid in peer_ids:
                    nr = self.robots[nid]
                    pd = math.hypot(c.x - nr.x, c.y - nr.y)
                    if pd < min_pp:
                        min_pp = pd
                    if nr.goal_xy is not None and (nr.is_exploring or nr.is_relay):
                        gd = math.hypot(c.x - nr.goal_xy[0], c.y - nr.goal_xy[1])
                        if gd < min_pg:
                            min_pg = gd
                c.min_peer_goal_dist_m = min_pg
                c.min_peer_pos_dist_m = min_pp
            frontiers[rid] = cands

        self.frontiers_by_robot = frontiers
        return frontiers

    def apply_frontier_actions(self, chosen_indices: dict[str, int]) -> None:
        """Apply per-robot frontier/relay choices and retreat-or-link-and-help transitions."""
        exploring_goals: list[tuple[float, float]] = []

        for rid, robot in self.robots.items():
            ctrl = self.controllers[rid]
            cands = self.frontiers_by_robot.get(rid, [])
            has_frontier_cand = any(not c.is_relay for c in cands)
            nbr_ids = self.mesh.robot_neighbors(rid)

            if robot.mode in (RobotMode.EXPLORING, RobotMode.RELAY):
                if not has_frontier_cand:
                    # 0 reachable frontiers locally -> retreat to start (or link & help!)
                    robot.mode = RobotMode.REPORTING
                    self.base_link_hook.on_explore_complete(robot, self.time_s)
                    ctrl.set_goal((robot.x, robot.y), (robot.start_x, robot.start_y), is_home=True)
                    robot.goal_xy = (robot.start_x, robot.start_y)
                    continue

                k = max(0, min(len(cands) - 1, int(chosen_indices.get(rid, 0))))
                fc = cands[k]
                ok = ctrl.set_goal((robot.x, robot.y), (fc.x, fc.y), is_home=False)
                if not ok:
                    for alt in cands:
                        if ctrl.set_goal((robot.x, robot.y), (alt.x, alt.y), is_home=False):
                            fc = alt
                            ok = True
                            break
                if ok:
                    robot.goal_xy = (fc.x, fc.y)
                    if fc.is_relay:
                        robot.mode = RobotMode.RELAY
                    else:
                        robot.mode = RobotMode.EXPLORING
                        exploring_goals.append((fc.x, fc.y))
                else:
                    robot.mode = RobotMode.REPORTING
                    self.base_link_hook.on_explore_complete(robot, self.time_s)
                    ctrl.set_goal((robot.x, robot.y), (robot.start_x, robot.start_y), is_home=True)
                    robot.goal_xy = (robot.start_x, robot.start_y)

            elif robot.mode == RobotMode.REPORTING:
                rejoin = has_frontier_cand or (
                    (not self.map_share) and any(self.robots[nid].is_exploring for nid in nbr_ids)
                )
                if rejoin:
                    robot.mode = RobotMode.EXPLORING
                    robot.rejoin_count += 1
                    self.retreat_rejoin_count += 1
                    if has_frontier_cand:
                        k = max(0, min(len(cands) - 1, int(chosen_indices.get(rid, 0))))
                        fc = cands[k]
                        if ctrl.set_goal((robot.x, robot.y), (fc.x, fc.y), is_home=False):
                            robot.goal_xy = (fc.x, fc.y)
                            robot.mode = RobotMode.RELAY if fc.is_relay else RobotMode.EXPLORING
                            if not fc.is_relay:
                                exploring_goals.append((fc.x, fc.y))
                    else:
                        active_peers = [self.robots[nid] for nid in nbr_ids if self.robots[nid].is_exploring]
                        if active_peers:
                            peer = min(active_peers, key=lambda p: math.hypot(p.x - robot.x, p.y - robot.y))
                            target = peer.goal_xy if peer.goal_xy is not None else (peer.x, peer.y)
                            ctrl.set_goal((robot.x, robot.y), target, is_home=False)
                            robot.goal_xy = target
                else:
                    ctrl.set_goal((robot.x, robot.y), (robot.start_x, robot.start_y), is_home=True)
                    robot.goal_xy = (robot.start_x, robot.start_y)

        # Bounded frontier conflict rate in [0, 1]
        if len(exploring_goals) >= 2:
            self.decision_events += len(exploring_goals)
            for i in range(len(exploring_goals)):
                gx1, gy1 = exploring_goals[i]
                for j in range(len(exploring_goals)):
                    if i == j:
                        continue
                    gx2, gy2 = exploring_goals[j]
                    if math.hypot(gx1 - gx2, gy1 - gy2) < 4.5:
                        self.conflict_events += 1
                        break

    def step_physics(self, duration_s: float, dt: float | None = None) -> tuple[float, float]:
        """Advance physics, sensors, and multi-hop mesh sharing.

        Returns:
            (delta_union_coverage, delta_base_synced_coverage)
        """
        sub_dt = float(self.default_dt_s if dt is None else dt)
        n_sub = max(1, int(round(duration_s / max(sub_dt, 1e-6))))
        prev_cov = self.team_coverage()
        prev_base_cov = self.base_synced_coverage()

        for _ in range(n_sub):
            self.time_s += sub_dt
            self.step_count += 1

            if not hasattr(self, "_last_union_ver"):
                self._last_union_ver: dict[str, int] = {}
            for rid, robot in self.robots.items():
                if robot.mode == RobotMode.RETURNED:
                    robot.vx = 0.0
                    robot.vy = 0.0
                    continue
                if robot.mode == RobotMode.RELAY:
                    robot.relay_time_s += sub_dt
                ctrl = self.controllers[rid]
                ctrl.step_motion(robot, sub_dt)
                newly_known = ctrl.update_sensors(robot)
                bm_ver = ctrl.belief_map.version
                if newly_known > 0 or self._last_union_ver.get(rid, -1) != bm_ver:
                    self._merge_into_union(ctrl.belief_map.grid)
                    self._last_union_ver[rid] = bm_ver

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
            if self._trail_sample_t >= 0.8:
                self._trail_sample_t = 0.0
                for robot in self.robots.values():
                    robot.trail.append((robot.x, robot.y))
                self._record_dispersion()
                self.component_count_samples.append(len(self.mesh.components))
                self.relay_active_samples.append(sum(1 for r in self.robots.values() if r.is_relay))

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
        return self.team_coverage() - prev_cov, self.base_synced_coverage() - prev_base_cov

    def _record_dispersion(self) -> None:
        active = [r for r in self.robots.values() if r.mode in (RobotMode.EXPLORING, RobotMode.RELAY)]
        if len(active) < 2:
            return
        dists: list[float] = []
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                dists.append(math.hypot(active[i].x - active[j].x, active[i].y - active[j].y))
        self.dispersion_samples.append(float(np.mean(dists)))

    def team_coverage(self) -> float:
        denom = max(1, self.tunnel_map.total_free_cells)
        return float(min(1.0, self.union_known_free / denom))

    def base_synced_coverage(self) -> float:
        denom = max(1, self.tunnel_map.total_free_cells)
        return float(min(1.0, self.base_synced_free / denom))

    def all_returned(self) -> bool:
        return all(r.is_returned for r in self.robots.values())

    def is_done(self) -> bool:
        return self.time_s >= self.horizon_s or self.all_returned()

    def global_stats_vector(self) -> np.ndarray:
        """Global team summary vector for the CentralizedCritic ONLY during training."""
        n = max(1, len(self.robots))
        frac_exp = sum(1 for r in self.robots.values() if r.is_exploring) / n
        frac_rel = sum(1 for r in self.robots.values() if r.is_relay) / n
        frac_rep = sum(1 for r in self.robots.values() if r.is_reporting) / n
        disp = (
            float(np.mean(self.dispersion_samples[-5:])) / self.arena_scale_m
            if self.dispersion_samples
            else 0.0
        )
        return np.array(
            [
                self.team_coverage(),
                self.base_synced_coverage(),
                frac_exp,
                frac_rel,
                frac_rep,
                min(1.0, len(self.robots) / 20.0),
                min(1.0, self.time_s / max(self.horizon_s, 1.0)),
                min(1.0, disp),
                min(1.0, self.mesh.max_hop_to_base / 8.0),
            ],
            dtype=np.float32,
        )

    def conservatism_penalty(self, dt_s: float) -> float:
        if self.conservatism.conservatism <= 0.0:
            return 0.0
        total = 0.0
        for rid, r in self.robots.items():
            d = math.hypot(r.x - r.start_x, r.y - r.start_y)
            connected = len(self.mesh.robot_neighbors(rid)) > 0
            total += self.conservatism.compute_penalty(d, connected, dt_s)
        return total / max(1, len(self.robots))

    def summary_metrics(self, mean_firing_rate: float = 0.0) -> dict[str, Any]:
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
            "base_synced_coverage": self.base_synced_coverage(),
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
            "max_hops_observed": int(self.max_hop_observed),
            "mean_active_relays": float(np.mean(self.relay_active_samples))
            if self.relay_active_samples
            else 0.0,
            "mean_components": float(np.mean(self.component_count_samples))
            if self.component_count_samples
            else 1.0,
            "total_messages_relayed": int(self.mesh.total_messages_relayed),
            "wall_bumps": sum(c.wall_bump_count for c in self.controllers.values()),
            "stuck_escapes": sum(c.stuck_escape_count for c in self.controllers.values()),
            "total_distance_m": float(total_dist),
            "coverage_efficiency_m2_per_m": float(cov_efficiency),
            "mean_firing_rate": float(mean_firing_rate),
        }
