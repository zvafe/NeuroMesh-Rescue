"""Per-robot deterministic local control, A* tracking, obstacle reflex, and local belief map."""

from __future__ import annotations

import math

import numpy as np

from neuromesh.core.types import (
    OccupancyPatch,
    RobotHealthState,
    RobotState,
    TargetSighting,
)
from neuromesh.sim.tunnel_map import TunnelMap


class LocalBeliefMap:
    """Per-robot occupancy belief grid (-1=unknown, 0=free, 1=wall) with sparse delta export."""

    def __init__(self, height_cells: int, width_cells: int, resolution_m: float) -> None:
        self.height_cells = height_cells
        self.width_cells = width_cells
        self.resolution_m = resolution_m
        self.grid = np.full((height_cells, width_cells), -1, dtype=np.int8)
        self.known_count = 0
        self.known_free_count = 0
        self._dirty_ys: list[np.ndarray] = []
        self._dirty_xs: list[np.ndarray] = []
        self._dirty_vals: list[np.ndarray] = []

    def update_cells(
        self,
        free_ys: np.ndarray,
        free_xs: np.ndarray,
        wall_ys: np.ndarray,
        wall_xs: np.ndarray,
    ) -> int:
        """Record newly scanned free and wall cells; returns number of newly discovered cells."""
        newly_known = 0
        if free_ys.size > 0:
            prev = self.grid[free_ys, free_xs]
            new_mask = prev == -1
            if np.any(new_mask):
                ny = free_ys[new_mask]
                nx = free_xs[new_mask]
                # Deduplicate within the same raycast batch
                flat = ny.astype(np.int64) * self.width_cells + nx.astype(np.int64)
                _, uniq_idx = np.unique(flat, return_index=True)
                ny = ny[uniq_idx]
                nx = nx[uniq_idx]
                self.grid[ny, nx] = 0
                cnt = int(ny.size)
                newly_known += cnt
                self.known_count += cnt
                self.known_free_count += cnt
                self._dirty_ys.append(ny.astype(np.int16))
                self._dirty_xs.append(nx.astype(np.int16))
                self._dirty_vals.append(np.zeros(cnt, dtype=np.int8))

        if wall_ys.size > 0:
            prev = self.grid[wall_ys, wall_xs]
            new_mask = prev != 1
            if np.any(new_mask):
                ny = wall_ys[new_mask]
                nx = wall_xs[new_mask]
                flat = ny.astype(np.int64) * self.width_cells + nx.astype(np.int64)
                _, uniq_idx = np.unique(flat, return_index=True)
                ny = ny[uniq_idx]
                nx = nx[uniq_idx]
                was_unknown = self.grid[ny, nx] == -1
                self.grid[ny, nx] = 1
                cnt_new = int(was_unknown.sum())
                newly_known += cnt_new
                self.known_count += cnt_new
                self._dirty_ys.append(ny.astype(np.int16))
                self._dirty_xs.append(nx.astype(np.int16))
                self._dirty_vals.append(np.ones(int(ny.size), dtype=np.int8))

        return newly_known

    def merge_patch(self, patch: OccupancyPatch) -> int:
        """Merge a neighbor's sparse occupancy patch into this belief map."""
        if len(patch) == 0:
            return 0
        ys = patch.indices_y
        xs = patch.indices_x
        vals = patch.values
        prev = self.grid[ys, xs]
        update_mask = (prev == -1) | ((prev == 0) & (vals == 1))
        if not np.any(update_mask):
            return 0
        uy = ys[update_mask]
        ux = xs[update_mask]
        uv = vals[update_mask]
        was_unknown = prev[update_mask] == -1
        was_unknown_free = was_unknown & (uv == 0)
        self.grid[uy, ux] = uv
        added = int(was_unknown.sum())
        self.known_count += added
        self.known_free_count += int(was_unknown_free.sum())
        return added

    def flush_patch(self, robot_id: str, timestamp_s: float) -> OccupancyPatch | None:
        """Return accumulated sparse delta patch since last flush, then clear buffer."""
        if not self._dirty_ys:
            return None
        ys = np.concatenate(self._dirty_ys)
        xs = np.concatenate(self._dirty_xs)
        vals = np.concatenate(self._dirty_vals)
        self._dirty_ys.clear()
        self._dirty_xs.clear()
        self._dirty_vals.clear()
        return OccupancyPatch(
            robot_id=robot_id,
            resolution_m=self.resolution_m,
            grid_shape=(self.height_cells, self.width_cells),
            indices_y=ys,
            indices_x=xs,
            values=vals,
            timestamp_s=timestamp_s,
        )

    def coverage_fraction(self, total_free_cells: int) -> float:
        if total_free_cells <= 0:
            return 0.0
        return float(min(1.0, self.known_free_count / total_free_cells))

    def count_frontiers_near(self, x: float, y: float, radius_m: float = 12.0) -> int:
        """Count known-free cells bordering unknown cells within a local window."""
        cx = int(math.floor(x / self.resolution_m))
        cy = int(math.floor(y / self.resolution_m))
        r = max(1, int(math.ceil(radius_m / self.resolution_m)))
        x0 = max(1, cx - r)
        x1 = min(self.width_cells - 1, cx + r + 1)
        y0 = max(1, cy - r)
        y1 = min(self.height_cells - 1, cy + r + 1)
        if x1 <= x0 or y1 <= y0:
            return 0
        sub = self.grid[y0:y1, x0:x1]
        free = sub == 0
        if not np.any(free):
            return 0
        unknown_n = (
            (self.grid[y0 - 1 : y1 - 1, x0:x1] == -1)
            | (self.grid[y0 + 1 : y1 + 1, x0:x1] == -1)
            | (self.grid[y0:y1, x0 - 1 : x1 - 1] == -1)
            | (self.grid[y0:y1, x0 + 1 : x1 + 1] == -1)
        )
        return int((free & unknown_n).sum())


class LocalController:
    """Strictly local deterministic navigator, safety reflex, and sensor belief tracker."""

    def __init__(
        self,
        robot_id: str,
        tunnel_map: TunnelMap,
        max_speed_mps: float = 2.0,
        waypoint_reach_m: float = 0.75,
        fov_range_m: float = 6.0,
        fov_deg: float = 110.0,
        num_rays: int = 19,
        casualty_detect_dwell_s: float = 1.0,
    ) -> None:
        self.robot_id = robot_id
        self.tunnel_map = tunnel_map
        self.max_speed_mps = float(max_speed_mps)
        self.waypoint_reach_m = float(waypoint_reach_m)
        self.fov_range_m = float(fov_range_m)
        self.fov_deg = float(fov_deg)
        self.num_rays = int(num_rays)
        self.casualty_detect_dwell_s = float(casualty_detect_dwell_s)

        self.belief_map = LocalBeliefMap(
            height_cells=tunnel_map.height_cells,
            width_cells=tunnel_map.width_cells,
            resolution_m=tunnel_map.resolution_m,
        )
        self.goal_xy: tuple[float, float] | None = None
        self.path: list[tuple[float, float]] = []
        self.last_hit_xs: np.ndarray = np.empty(0, dtype=np.float32)
        self.last_hit_ys: np.ndarray = np.empty(0, dtype=np.float32)

        # Strictly local sensor state
        self._dwell_timers: dict[str, float] = {}
        self.local_casualties: dict[str, TargetSighting] = {}
        self.unexfiltrated_ids: set[str] = set()

    def set_goal(self, start_xy: tuple[float, float], goal_xy: tuple[float, float]) -> None:
        """Assign a new waypoint goal and compute/cache an A* path if goal changed."""
        if (
            self.goal_xy is not None
            and math.hypot(goal_xy[0] - self.goal_xy[0], goal_xy[1] - self.goal_xy[1]) < 0.35
            and self.path
        ):
            return
        self.goal_xy = (float(goal_xy[0]), float(goal_xy[1]))
        self.path = self.tunnel_map.find_path(start_xy, self.goal_xy, smooth=True)

    def clear_goal(self) -> None:
        self.goal_xy = None
        self.path.clear()

    def step_motion(self, robot: RobotState, dt: float) -> float:
        """Advance robot along its cached A* path with wall-sliding obstacle reflex.

        Returns distance traveled in meters this step.
        """
        if not robot.is_mobile or not self.path or dt <= 0.0:
            robot.vx = 0.0
            robot.vy = 0.0
            return 0.0

        # Pop reached waypoints
        while self.path:
            wx, wy = self.path[0]
            if math.hypot(wx - robot.x, wy - robot.y) <= self.waypoint_reach_m:
                self.path.pop(0)
            else:
                break

        if not self.path:
            robot.vx = 0.0
            robot.vy = 0.0
            return 0.0

        tx, ty = self.path[0]
        dx = tx - robot.x
        dy = ty - robot.y
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            robot.vx = 0.0
            robot.vy = 0.0
            return 0.0

        speed = min(self.max_speed_mps, dist / dt)
        vx = (dx / dist) * speed
        vy = (dy / dist) * speed
        robot.theta = math.atan2(vy, vx)

        nx = robot.x + vx * dt
        ny = robot.y + vy * dt

        # Hard obstacle / wall safety reflex with axis sliding
        if self.tunnel_map.is_free(nx, ny):
            moved = math.hypot(nx - robot.x, ny - robot.y)
            robot.x = nx
            robot.y = ny
            robot.vx = vx
            robot.vy = vy
        elif self.tunnel_map.is_free(nx, robot.y):
            moved = abs(nx - robot.x)
            robot.x = nx
            robot.vx = vx
            robot.vy = 0.0
        elif self.tunnel_map.is_free(robot.x, ny):
            moved = abs(ny - robot.y)
            robot.y = ny
            robot.vx = 0.0
            robot.vy = vy
        else:
            # Hard safety stop if completely blocked
            robot.vx = 0.0
            robot.vy = 0.0
            moved = 0.0

        robot.distance_traveled_m += moved
        return moved

    def update_sensors(
        self,
        robot: RobotState,
        t: float,
        dt: float,
        nearby_targets: list[tuple[str, float, float]],
    ) -> list[TargetSighting]:
        """Update local occupancy belief via wall-occluded FOV cone and detect casualties.

        Args:
            nearby_targets: Only targets within sensor range passed by the backend sensor model.
                Each element is (casualty_id, x, y). Visibility & dwell time are verified here.
        Returns:
            Newly confirmed TargetSighting records emitted this step.
        """
        if robot.health == RobotHealthState.DEAD or robot.is_portal:
            return []

        hit_xs, hit_ys, free_ys, free_xs, wall_ys, wall_xs = self.tunnel_map.raycast_fov(
            robot.x,
            robot.y,
            robot.theta,
            self.fov_range_m,
            self.fov_deg,
            num_rays=self.num_rays,
        )
        self.last_hit_xs = hit_xs
        self.last_hit_ys = hit_ys
        self.belief_map.update_cells(free_ys, free_xs, wall_ys, wall_xs)

        newly_confirmed: list[TargetSighting] = []
        seen_now: set[str] = set()
        for cid, tx, ty in nearby_targets:
            if self.tunnel_map.is_visible_in_fov(
                robot.x, robot.y, robot.theta, tx, ty, self.fov_range_m, self.fov_deg
            ):
                seen_now.add(cid)
                dwell = self._dwell_timers.get(cid, 0.0) + dt
                self._dwell_timers[cid] = dwell
                if dwell >= self.casualty_detect_dwell_s and cid not in self.local_casualties:
                    sighting = TargetSighting(
                        casualty_id=cid,
                        x=tx,
                        y=ty,
                        confidence=1.0,
                        dwell_s=dwell,
                        detected_by=self.robot_id,
                        timestamp_s=t,
                    )
                    self.local_casualties[cid] = sighting
                    self.unexfiltrated_ids.add(cid)
                    newly_confirmed.append(sighting)

        # Slowly decay dwell timers for targets no longer in view
        for cid in list(self._dwell_timers.keys()):
            if cid not in seen_now and cid not in self.local_casualties:
                new_d = self._dwell_timers[cid] - dt * 0.5
                if new_d <= 0.0:
                    del self._dwell_timers[cid]
                else:
                    self._dwell_timers[cid] = new_d

        robot.unexfil_casualties = len(self.unexfiltrated_ids)
        return newly_confirmed

    def merge_casualty(self, sighting: TargetSighting) -> bool:
        """Merge a gossiped casualty sighting into local memory. Returns True if new."""
        if sighting.casualty_id in self.local_casualties:
            return False
        self.local_casualties[sighting.casualty_id] = sighting
        self.unexfiltrated_ids.add(sighting.casualty_id)
        return True

    def mark_casualty_exfiltrated(self, casualty_id: str) -> None:
        self.unexfiltrated_ids.discard(casualty_id)
