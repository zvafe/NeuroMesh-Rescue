"""Per-robot deterministic local control, A* tracking, obstacle reflex, and local belief map."""

from __future__ import annotations

import heapq
import math

import numpy as np

from neuromesh.core.types import (
    OccupancyPatch,
    RobotHealthState,
    RobotState,
    TargetSighting,
)
from neuromesh.sim.tunnel_map import TunnelMap

_SQRT2 = math.sqrt(2.0)
_NEIGHBORS_8: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, _SQRT2),
    (1, -1, _SQRT2),
    (-1, 1, _SQRT2),
    (-1, -1, _SQRT2),
)


class LocalBeliefMap:
    """Per-robot occupancy belief grid (-1=unknown, 0=free, 1=wall) with sparse delta export."""

    def __init__(self, height_cells: int, width_cells: int, resolution_m: float) -> None:
        self.height_cells = height_cells
        self.width_cells = width_cells
        self.resolution_m = resolution_m
        self.grid = np.full((height_cells, width_cells), -1, dtype=np.int8)
        self.known_count = 0
        self.known_free_count = 0
        self.wall_version = 0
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
                self.wall_version += 1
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
        if np.any(uv == 1):
            self.wall_version += 1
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

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        return int(math.floor(x / self.resolution_m)), int(math.floor(y / self.resolution_m))

    def grid_to_world(self, gx: int, gy: int) -> tuple[float, float]:
        return (gx + 0.5) * self.resolution_m, (gy + 0.5) * self.resolution_m

    def in_bounds_grid(self, gx: int, gy: int) -> bool:
        return 0 <= gx < self.width_cells and 0 <= gy < self.height_cells

    def is_wall_world(self, x: float, y: float) -> bool:
        gx, gy = self.world_to_grid(x, y)
        if not self.in_bounds_grid(gx, gy):
            return True
        return bool(self.grid[gy, gx] == 1)

    def segment_blocked_by_wall(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        require_known_free: bool = False,
    ) -> bool:
        """Check straight segment strictly against LocalBeliefMap (never ground truth)."""
        dx = x1 - x0
        dy = y1 - y0
        dist = math.hypot(dx, dy)
        step = max(self.resolution_m * 0.45, 0.1)
        steps = max(1, int(math.ceil(dist / step)))
        inv = 1.0 / steps
        res = self.resolution_m
        w = self.width_cells
        h = self.height_cells
        g = self.grid
        for i in range(steps + 1):
            t = i * inv
            gx = int(math.floor((x0 + dx * t) / res))
            gy = int(math.floor((y0 + dy * t) / res))
            if gx < 0 or gx >= w or gy < 0 or gy >= h:
                return True
            cell = int(g[gy, gx])
            if cell == 1:
                return True
            if require_known_free and cell != 0:
                return True
        return False

    def is_path_blocked(
        self, start_xy: tuple[float, float], path: list[tuple[float, float]]
    ) -> bool:
        """Return True if any segment along start_xy -> path hits a known wall."""
        if not path:
            return False
        prev = start_xy
        for pt in path:
            if self.segment_blocked_by_wall(prev[0], prev[1], pt[0], pt[1], require_known_free=False):
                return True
            prev = pt
        return False

    def find_path_optimistic(
        self,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        max_expansions: int = 25000,
        prefer_known_free: bool = False,
    ) -> list[tuple[float, float]]:
        """8-connected A* strictly on LocalBeliefMap (unknown cells treated as traversable)."""
        res = self.resolution_m
        w = self.width_cells
        h = self.height_cells
        g = self.grid

        # Fast path only when straight line is strictly KNOWN-FREE (== 0)
        if not self.segment_blocked_by_wall(
            start_xy[0], start_xy[1], goal_xy[0], goal_xy[1], require_known_free=True
        ):
            return [(float(goal_xy[0]), float(goal_xy[1]))]

        sgx = max(0, min(w - 1, int(math.floor(start_xy[0] / res))))
        sgy = max(0, min(h - 1, int(math.floor(start_xy[1] / res))))
        ggx = max(0, min(w - 1, int(math.floor(goal_xy[0] / res))))
        ggy = max(0, min(h - 1, int(math.floor(goal_xy[1] / res))))

        if prefer_known_free:
            ksgx, ksgy = (sgx, sgy) if g[sgy, sgx] == 0 else self._nearest_passable(sgx, sgy, known_free_only=True)
            kggx, kggy = (ggx, ggy) if g[ggy, ggx] == 0 else self._nearest_passable(ggx, ggy, known_free_only=True)
            if g[ksgy, ksgx] == 0 and g[kggy, kggx] == 0:
                if ksgx == kggx and ksgy == kggy:
                    return [((kggx + 0.5) * res, (kggy + 0.5) * res)]
                path = self._astar_belief(
                    ksgx, ksgy, kggx, kggy, max_expansions=max_expansions,
                    allow_unknown=False, unknown_pen=0.0,
                )
                if path:
                    return self._smooth_path(start_xy, path, require_known_free=True)

        if g[sgy, sgx] == 1:
            sgx, sgy = self._nearest_passable(sgx, sgy, known_free_only=False)
        if g[ggy, ggx] == 1:
            ggx, ggy = self._nearest_passable(ggx, ggy, known_free_only=False)

        if sgx == ggx and sgy == ggy:
            return [((ggx + 0.5) * res, (ggy + 0.5) * res)]

        unk_pen = 5.0 if prefer_known_free else 0.35
        path = self._astar_belief(
            sgx, sgy, ggx, ggy, max_expansions=max_expansions,
            allow_unknown=True, unknown_pen=unk_pen,
        )
        if not path:
            return []
        return self._smooth_path(start_xy, path, require_known_free=False)

    def _astar_belief(
        self,
        sgx: int,
        sgy: int,
        ggx: int,
        ggy: int,
        max_expansions: int,
        allow_unknown: bool,
        unknown_pen: float,
    ) -> list[tuple[float, float]]:
        """Fast flat-bytes 8-connected A* with anti-corner-cutting and known-wall inflation penalty."""
        res = self.resolution_m
        w = self.width_cells
        h = self.height_cells
        raw = self.grid.tobytes()  # -1 -> 255, 0 -> 0, 1 -> 1

        start_key = sgy * w + sgx
        goal_key = ggy * w + ggx
        g_score: dict[int, float] = {start_key: 0.0}
        came_from: dict[int, int] = {}

        dx0 = abs(sgx - ggx)
        dy0 = abs(sgy - ggy)
        h0 = (dx0 + dy0) - 0.58578644 * min(dx0, dy0)

        open_heap: list[tuple[float, float, int]] = [(h0, 0.0, start_key)]
        closed: set[int] = set()
        heappop = heapq.heappop
        heappush = heapq.heappush
        expansions = 0
        wm1 = w - 1
        hm1 = h - 1
        oct_c = 0.58578644

        while open_heap and expansions < max_expansions:
            _, cur_g, ckey = heappop(open_heap)
            if ckey in closed:
                continue
            if ckey == goal_key:
                path: list[tuple[float, float]] = []
                k = ckey
                while k != start_key:
                    path.append((((k % w) + 0.5) * res, ((k // w) + 0.5) * res))
                    k = came_from[k]
                path.reverse()
                return path
            closed.add(ckey)
            expansions += 1
            cx = ckey % w
            cy = ckey // w

            for dx, dy, step_cost in _NEIGHBORS_8:
                nx = cx + dx
                ny = cy + dy
                if nx < 0 or nx > wm1 or ny < 0 or ny > hm1:
                    continue
                nkey = ny * w + nx
                if nkey in closed:
                    continue
                cell = raw[nkey]
                if cell == 1 or ((not allow_unknown) and cell != 0):
                    continue
                if dx and dy:
                    c1 = raw[cy * w + nx]
                    c2 = raw[ny * w + cx]
                    if c1 == 1 or c2 == 1:
                        continue
                    if (not allow_unknown) and (c1 != 0 or c2 != 0):
                        continue

                # Belief-only wall inflation clearance penalty (keeps robots centered in tunnels/passages)
                wall_pen = 0.0
                if (
                    (nx > 0 and raw[nkey - 1] == 1)
                    or (nx < wm1 and raw[nkey + 1] == 1)
                    or (ny > 0 and raw[nkey - w] == 1)
                    or (ny < hm1 and raw[nkey + w] == 1)
                ):
                    wall_pen = 4.0
                elif (
                    (nx > 0 and ny > 0 and raw[nkey - w - 1] == 1)
                    or (nx < wm1 and ny > 0 and raw[nkey - w + 1] == 1)
                    or (nx > 0 and ny < hm1 and raw[nkey + w - 1] == 1)
                    or (nx < wm1 and ny < hm1 and raw[nkey + w + 1] == 1)
                ):
                    wall_pen = 1.5

                ng = cur_g + step_cost + wall_pen + (unknown_pen if cell == 255 else 0.0)
                if ng < g_score.get(nkey, 1e18):
                    g_score[nkey] = ng
                    came_from[nkey] = ckey
                    adx = abs(nx - ggx)
                    ady = abs(ny - ggy)
                    heappush(open_heap, (ng + (adx + ady) - oct_c * min(adx, ady), ng, nkey))

        return []

    def _nearest_passable(
        self, gx: int, gy: int, known_free_only: bool = False
    ) -> tuple[int, int]:
        w, h, g = self.width_cells, self.height_cells, self.grid
        for r in range(1, 14):
            for dx in range(-r, r + 1):
                for dy in (-r, r):
                    nx, ny = gx + dx, gy + dy
                    if 0 <= nx < w and 0 <= ny < h:
                        c = int(g[ny, nx])
                        if c == 0 or ((not known_free_only) and c != 1):
                            return nx, ny
            for dy in range(-r + 1, r):
                for dx in (-r, r):
                    nx, ny = gx + dx, gy + dy
                    if 0 <= nx < w and 0 <= ny < h:
                        c = int(g[ny, nx])
                        if c == 0 or ((not known_free_only) and c != 1):
                            return nx, ny
        return gx, gy

    def nearest_passable_world(
        self, x: float, y: float, known_free_only: bool = False
    ) -> tuple[float, float]:
        """Return world coordinates of nearest passable cell strictly in LocalBeliefMap."""
        gx, gy = self.world_to_grid(x, y)
        gx = max(0, min(self.width_cells - 1, gx))
        gy = max(0, min(self.height_cells - 1, gy))
        c = int(self.grid[gy, gx])
        if c == 0 or ((not known_free_only) and c != 1):
            return self.grid_to_world(gx, gy)
        nx, ny = self._nearest_passable(gx, gy, known_free_only=known_free_only)
        return self.grid_to_world(nx, ny)

    def _smooth_path(
        self,
        start_xy: tuple[float, float],
        path: list[tuple[float, float]],
        require_known_free: bool = False,
    ) -> list[tuple[float, float]]:
        """Belief-safe shortcut smoothing: never skips across known walls."""
        n = len(path)
        if n <= 2:
            return path
        smoothed: list[tuple[float, float]] = []
        anchor = start_xy
        idx = 0
        while idx < n:
            far = min(n - 1, idx + 8)
            chosen = idx
            for cand in range(far, idx, -1):
                if not self.segment_blocked_by_wall(
                    anchor[0], anchor[1], path[cand][0], path[cand][1],
                    require_known_free=require_known_free,
                ):
                    chosen = cand
                    break
            smoothed.append(path[chosen])
            anchor = path[chosen]
            idx = chosen + 1
        return smoothed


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
        # Used ONLY for physics collision reflex and FOV raycasting simulation,
        # NEVER for pathfinding or frontier detection.
        self._physics_map = tunnel_map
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
        self._last_checked_wall_ver: int = -1
        self.replan_count: int = 0
        self.last_hit_xs: np.ndarray = np.empty(0, dtype=np.float32)
        self.last_hit_ys: np.ndarray = np.empty(0, dtype=np.float32)

        # Strictly local sensor state
        self._dwell_timers: dict[str, float] = {}
        self.local_casualties: dict[str, TargetSighting] = {}
        self.unexfiltrated_ids: set[str] = set()

    def set_goal(self, start_xy: tuple[float, float], goal_xy: tuple[float, float]) -> None:
        """Assign a new waypoint goal and plan optimistically on LocalBeliefMap only."""
        if (
            self.goal_xy is not None
            and math.hypot(goal_xy[0] - self.goal_xy[0], goal_xy[1] - self.goal_xy[1]) < 0.35
            and self.path
            and self._last_checked_wall_ver == self.belief_map.wall_version
        ):
            return
        self.goal_xy = (float(goal_xy[0]), float(goal_xy[1]))
        self.path = self.belief_map.find_path_optimistic(start_xy, self.goal_xy)
        self._last_checked_wall_ver = self.belief_map.wall_version

    def replan_if_blocked(self, start_xy: tuple[float, float]) -> bool:
        """Automatically replan on LocalBeliefMap whenever new walls block the cached path."""
        if self.goal_xy is None or not self.path:
            return False
        if self._last_checked_wall_ver == self.belief_map.wall_version:
            return False
        self._last_checked_wall_ver = self.belief_map.wall_version
        if self.belief_map.is_path_blocked(start_xy, self.path):
            self.path = self.belief_map.find_path_optimistic(start_xy, self.goal_xy)
            self.replan_count += 1
            return True
        return False

    def clear_goal(self) -> None:
        self.goal_xy = None
        self.path.clear()

    def step_motion(self, robot: RobotState, dt: float) -> float:
        """Advance robot along its belief-map A* path with wall-sliding obstacle reflex.

        Returns distance traveled in meters this step.
        """
        if not robot.is_mobile or dt <= 0.0:
            robot.vx = 0.0
            robot.vy = 0.0
            return 0.0

        self.replan_if_blocked((robot.x, robot.y))
        if not self.path:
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

        # Hard physical wall collision reflex with axis sliding (physics engine only)
        if self._physics_map.is_free(nx, ny):
            moved = math.hypot(nx - robot.x, ny - robot.y)
            robot.x = nx
            robot.y = ny
            robot.vx = vx
            robot.vy = vy
        elif self._physics_map.is_free(nx, robot.y):
            moved = abs(nx - robot.x)
            robot.x = nx
            robot.vx = vx
            robot.vy = 0.0
        elif self._physics_map.is_free(robot.x, ny):
            moved = abs(ny - robot.y)
            robot.y = ny
            robot.vx = 0.0
            robot.vy = vy
        else:
            # Record bumped cell as wall in belief map and trigger replan on next tick
            bx, by = self.belief_map.world_to_grid(nx, ny)
            if self.belief_map.in_bounds_grid(bx, by):
                self.belief_map.update_cells(
                    np.empty(0, dtype=np.int16),
                    np.empty(0, dtype=np.int16),
                    np.array([by], dtype=np.int16),
                    np.array([bx], dtype=np.int16),
                )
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

        hit_xs, hit_ys, free_ys, free_xs, wall_ys, wall_xs = self._physics_map.raycast_fov(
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
        self.replan_if_blocked((robot.x, robot.y))

        newly_confirmed: list[TargetSighting] = []
        seen_now: set[str] = set()
        for cid, tx, ty in nearby_targets:
            if self._physics_map.is_visible_in_fov(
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
