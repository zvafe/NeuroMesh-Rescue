"""Per-robot local belief map, frontier extraction, optimistic A*, and motion reflex."""

from __future__ import annotations

import heapq
import math

import numpy as np
from scipy.ndimage import label

from neuromesh.core.types import FrontierCandidate, OccupancyPatch, RobotState
from neuromesh.sim.tunnel_map import TunnelMap

_NEIGHBORS_8 = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, 1.41421356),
    (1, -1, 1.41421356),
    (-1, 1, 1.41421356),
    (1, 1, 1.41421356),
)


class LocalBeliefMap:
    """Per-robot occupancy belief grid (-1=unknown, 0=free, 1=wall) with delta patches."""

    def __init__(self, height_cells: int, width_cells: int, resolution_m: float) -> None:
        self.height_cells = int(height_cells)
        self.width_cells = int(width_cells)
        self.resolution_m = float(resolution_m)
        self.grid = np.full((self.height_cells, self.width_cells), -1, dtype=np.int8)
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

    def merge_from(self, other: LocalBeliefMap) -> int:
        """Merge another robot's belief map directly (used when 1-hop peers link up)."""
        g_self = self.grid
        g_other = other.grid
        new_mask = (g_self == -1) & (g_other != -1)
        wall_fix = (g_self == 0) & (g_other == 1)
        upd_mask = new_mask | wall_fix
        if not np.any(upd_mask):
            return 0
        was_unknown_free = new_mask & (g_other == 0)
        added = int(new_mask.sum())
        added_free = int(was_unknown_free.sum())
        g_self[upd_mask] = g_other[upd_mask]
        self.known_count += added
        self.known_free_count += added_free
        return added

    def merge_patch(self, patch: OccupancyPatch) -> int:
        """Merge a sparse occupancy patch into this belief map."""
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

    def is_known_wall(self, x: float, y: float) -> bool:
        gx = int(math.floor(x / self.resolution_m))
        gy = int(math.floor(y / self.resolution_m))
        if gx < 0 or gx >= self.width_cells or gy < 0 or gy >= self.height_cells:
            return True
        return bool(self.grid[gy, gx] == 1)

    def frontier_mask(self) -> np.ndarray:
        """Boolean mask of known-free cells bordering at least one unknown cell."""
        g = self.grid
        free = g == 0
        if not np.any(free):
            return free
        unknown_adj = np.zeros_like(free)
        unknown_adj[1:, :] |= g[:-1, :] == -1
        unknown_adj[:-1, :] |= g[1:, :] == -1
        unknown_adj[:, 1:] |= g[:, :-1] == -1
        unknown_adj[:, :-1] |= g[:, 1:] == -1
        return free & unknown_adj

    def extract_frontiers(
        self,
        rx: float,
        ry: float,
        max_candidates: int = 12,
        min_cluster_cells: int = 3,
        exclude_near: tuple[float, float] | None = None,
        exclude_radius_m: float = 0.0,
        blacklisted_cells: set[tuple[int, int]] | None = None,
    ) -> list[FrontierCandidate]:
        """Cluster local belief-map frontiers and select a diverse set of candidate goals.

        Keeps up to max_candidates mixing nearest frontiers with largest clusters so
        robots can choose to split branches rather than seeing only immediate walls.
        """
        fmask = self.frontier_mask()
        if not np.any(fmask):
            return []

        labeled, n_comp = label(fmask)
        if n_comp == 0:
            return []

        res = self.resolution_m
        cands: list[FrontierCandidate] = []
        ys, xs = np.where(fmask)
        comp_ids = labeled[ys, xs]

        order = np.argsort(comp_ids)
        comp_ids = comp_ids[order]
        ys = ys[order]
        xs = xs[order]
        splits = np.flatnonzero(np.diff(comp_ids)) + 1
        y_groups = np.split(ys, splits)
        x_groups = np.split(xs, splits)

        for gy_arr, gx_arr in zip(y_groups, x_groups):
            size = int(gy_arr.size)
            if size < min_cluster_cells:
                continue
            # Snap centroid to the closest actual frontier cell inside the cluster
            my = float(gy_arr.mean())
            mx = float(gx_arr.mean())
            d2 = (gy_arr - my) ** 2 + (gx_arr - mx) ** 2
            best_i = int(np.argmin(d2))
            cgx = int(gx_arr[best_i])
            cgy = int(gy_arr[best_i])
            if blacklisted_cells and (cgx, cgy) in blacklisted_cells:
                continue
            wx = (cgx + 0.5) * res
            wy = (cgy + 0.5) * res
            if exclude_near is not None and exclude_radius_m > 0.0:
                if math.hypot(wx - exclude_near[0], wy - exclude_near[1]) < exclude_radius_m:
                    continue
            dist_m = math.hypot(wx - rx, wy - ry)
            # Ignore frontier right under the robot itself (already in view)
            if dist_m < 1.2:
                continue
            cands.append(FrontierCandidate(x=wx, y=wy, size=size, dist_m=dist_m))

        if not cands:
            return []
        if len(cands) <= max_candidates:
            cands.sort(key=lambda c: c.dist_m)
            return cands

        # Mix nearest candidates + largest distant clusters for strategic choice
        by_dist = sorted(cands, key=lambda c: c.dist_m)
        by_size = sorted(cands, key=lambda c: c.size, reverse=True)
        picked: list[FrontierCandidate] = []
        seen: set[tuple[int, int]] = set()
        n_near = max_candidates // 2 + 1
        for c in by_dist[:n_near]:
            key = (int(c.x / res), int(c.y / res))
            if key not in seen:
                seen.add(key)
                picked.append(c)
        for c in by_size:
            if len(picked) >= max_candidates:
                break
            key = (int(c.x / res), int(c.y / res))
            if key not in seen:
                seen.add(key)
                picked.append(c)
        for c in by_dist:
            if len(picked) >= max_candidates:
                break
            key = (int(c.x / res), int(c.y / res))
            if key not in seen:
                seen.add(key)
                picked.append(c)
        picked.sort(key=lambda c: c.dist_m)
        return picked

    def find_path_optimistic(
        self,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        max_expansions: int = 6500,
    ) -> list[tuple[float, float]]:
        """Optimistic 8-connected A* on local belief map (unknown=free, known-wall=blocked).

        Does NOT access the ground-truth map — strictly decentralized navigation.
        """
        res = self.resolution_m
        w = self.width_cells
        h = self.height_cells
        g = self.grid

        sgx = max(0, min(w - 1, int(math.floor(start_xy[0] / res))))
        sgy = max(0, min(h - 1, int(math.floor(start_xy[1] / res))))
        ggx = max(0, min(w - 1, int(math.floor(goal_xy[0] / res))))
        ggy = max(0, min(h - 1, int(math.floor(goal_xy[1] / res))))

        if g[sgy, sgx] == 1:
            sgx, sgy = self._nearest_passable(sgx, sgy)
        if g[ggy, ggx] == 1:
            ggx, ggy = self._nearest_passable(ggx, ggy)

        if sgx == ggx and sgy == ggy:
            return [((ggx + 0.5) * res, (ggy + 0.5) * res)]

        start_key = sgy * w + sgx
        goal_key = ggy * w + ggx
        g_score: dict[int, float] = {start_key: 0.0}
        came_from: dict[int, int] = {}

        def h_octile(x: int, y: int) -> float:
            dx = abs(x - ggx)
            dy = abs(y - ggy)
            return (dx + dy) + (1.41421356 - 2.0) * min(dx, dy)

        open_heap: list[tuple[float, float, int, int]] = [(h_octile(sgx, sgy), 0.0, sgx, sgy)]
        closed: set[int] = set()
        heappop = heapq.heappop
        heappush = heapq.heappush
        expansions = 0

        while open_heap and expansions < max_expansions:
            _, cur_g, cx, cy = heappop(open_heap)
            ckey = cy * w + cx
            if ckey in closed:
                continue
            if ckey == goal_key:
                path: list[tuple[float, float]] = []
                k = ckey
                while k != start_key:
                    px = k % w
                    py = k // w
                    path.append(((px + 0.5) * res, (py + 0.5) * res))
                    k = came_from[k]
                path.reverse()
                return self._thin_path(path, stride=2)
            closed.add(ckey)
            expansions += 1

            for dx, dy, cost in _NEIGHBORS_8:
                nx = cx + dx
                ny = cy + dy
                if 0 <= nx < w and 0 <= ny < h and g[ny, nx] != 1:
                    nkey = ny * w + nx
                    if nkey in closed:
                        continue
                    # Gentle wall-hugging penalty to keep robots centered in corridors
                    wall_pen = 0.0
                    if (
                        (nx > 0 and g[ny, nx - 1] == 1)
                        or (nx + 1 < w and g[ny, nx + 1] == 1)
                        or (ny > 0 and g[ny - 1, nx] == 1)
                        or (ny + 1 < h and g[ny + 1, nx] == 1)
                    ):
                        wall_pen = 0.65
                    ng = cur_g + cost + wall_pen
                    if ng < g_score.get(nkey, 1e18):
                        g_score[nkey] = ng
                        came_from[nkey] = ckey
                        heappush(open_heap, (ng + h_octile(nx, ny), ng, nx, ny))

        return []

    def _nearest_passable(self, gx: int, gy: int) -> tuple[int, int]:
        w, h, g = self.width_cells, self.height_cells, self.grid
        for r in range(1, 10):
            for dx in range(-r, r + 1):
                for dy in (-r, r):
                    nx, ny = gx + dx, gy + dy
                    if 0 <= nx < w and 0 <= ny < h and g[ny, nx] != 1:
                        return nx, ny
            for dy in range(-r + 1, r):
                for dx in (-r, r):
                    nx, ny = gx + dx, gy + dy
                    if 0 <= nx < w and 0 <= ny < h and g[ny, nx] != 1:
                        return nx, ny
        return gx, gy

    @staticmethod
    def _thin_path(path: list[tuple[float, float]], stride: int = 2) -> list[tuple[float, float]]:
        if len(path) <= 2:
            return path
        thinned = path[::stride]
        if thinned[-1] != path[-1]:
            thinned.append(path[-1])
        return thinned


class LocalController:
    """Strictly local deterministic navigator, optimistic planner, and FOV sensor."""

    def __init__(
        self,
        robot_id: str,
        tunnel_map: TunnelMap,
        max_speed_mps: float = 2.5,
        waypoint_reach_m: float = 0.85,
        fov_range_m: float = 7.0,
        fov_deg: float = 140.0,
        num_rays: int = 23,
    ) -> None:
        self.robot_id = robot_id
        # Used ONLY for physics collision reflex & FOV raycasting (sensor simulation),
        # NEVER for pathfinding or frontier detection.
        self._physics_map = tunnel_map
        self.max_speed_mps = float(max_speed_mps)
        self.waypoint_reach_m = float(waypoint_reach_m)
        self.fov_range_m = float(fov_range_m)
        self.fov_deg = float(fov_deg)
        self.num_rays = int(num_rays)

        self.belief_map = LocalBeliefMap(
            height_cells=tunnel_map.height_cells,
            width_cells=tunnel_map.width_cells,
            resolution_m=tunnel_map.resolution_m,
        )
        self.goal_xy: tuple[float, float] | None = None
        self.path: list[tuple[float, float]] = []
        self.last_hit_xs: np.ndarray = np.empty(0, dtype=np.float32)
        self.last_hit_ys: np.ndarray = np.empty(0, dtype=np.float32)
        self.visited_cells: set[tuple[int, int]] = set()
        self.unreachable_frontiers: set[tuple[int, int]] = set()
        self.stuck_timer_s: float = 0.0
        self.last_progress_xy: tuple[float, float] | None = None

    def set_goal(self, start_xy: tuple[float, float], goal_xy: tuple[float, float]) -> bool:
        """Plan an optimistic path on the robot's local belief map. Returns True if reachable."""
        if (
            self.goal_xy is not None
            and math.hypot(goal_xy[0] - self.goal_xy[0], goal_xy[1] - self.goal_xy[1]) < 0.6
            and self.path
            and not self._path_blocked_by_belief()
        ):
            return True

        path = self.belief_map.find_path_optimistic(start_xy, goal_xy)
        if not path:
            res = self.belief_map.resolution_m
            self.unreachable_frontiers.add(
                (int(math.floor(goal_xy[0] / res)), int(math.floor(goal_xy[1] / res)))
            )
            return False

        self.goal_xy = (float(goal_xy[0]), float(goal_xy[1]))
        self.path = path
        self.stuck_timer_s = 0.0
        return True

    def clear_goal(self) -> None:
        self.goal_xy = None
        self.path.clear()
        self.stuck_timer_s = 0.0

    def _path_blocked_by_belief(self) -> bool:
        """Check if any upcoming waypoint along cached path is now a known wall."""
        for wx, wy in self.path[:8]:
            if self.belief_map.is_known_wall(wx, wy):
                return True
        return False

    def step_motion(self, robot: RobotState, dt: float) -> float:
        """Move robot along its optimistic A* path with wall-sliding safety reflex."""
        if dt <= 0.0 or not self.path:
            robot.vx = 0.0
            robot.vy = 0.0
            return 0.0

        # Replan if newly scanned walls block the cached optimistic path
        if self.goal_xy is not None and self._path_blocked_by_belief():
            new_path = self.belief_map.find_path_optimistic((robot.x, robot.y), self.goal_xy)
            if new_path:
                self.path = new_path
            else:
                res = self.belief_map.resolution_m
                self.unreachable_frontiers.add(
                    (int(math.floor(self.goal_xy[0] / res)), int(math.floor(self.goal_xy[1] / res)))
                )
                self.clear_goal()
                robot.vx = 0.0
                robot.vy = 0.0
                return 0.0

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
            moved = 0.0
            robot.vx = 0.0
            robot.vy = 0.0

        robot.distance_traveled_m += moved
        if moved < 0.02:
            self.stuck_timer_s += dt
            if self.stuck_timer_s > 1.2:
                # Clear stuck goal so next decision picks a fresh reachable frontier
                if self.goal_xy is not None:
                    res = self.belief_map.resolution_m
                    self.unreachable_frontiers.add(
                        (
                            int(math.floor(self.goal_xy[0] / res)),
                            int(math.floor(self.goal_xy[1] / res)),
                        )
                    )
                self.clear_goal()
        else:
            self.stuck_timer_s = 0.0

        # Track coarse 2m cell visits for trajectory-overlap emergence metric
        cx = int(math.floor(robot.x / 2.0))
        cy = int(math.floor(robot.y / 2.0))
        self.visited_cells.add((cx, cy))
        return moved

    def update_sensors(self, robot: RobotState) -> int:
        """Raycast local FOV against simulator physics and update local belief map."""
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
        newly_known = self.belief_map.update_cells(free_ys, free_xs, wall_ys, wall_xs)
        robot.cells_scanned_total += newly_known
        return newly_known
