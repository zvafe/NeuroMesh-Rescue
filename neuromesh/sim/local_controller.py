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
        self.version = 0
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
        changed = False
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
                changed = True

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
                changed = True

        if changed:
            self.version += 1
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
        self.version += 1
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
        self.version += 1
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

    def mark_wall(self, x: float, y: float) -> bool:
        """Record a tactile/bumper wall collision in the local belief map. Returns True if newly marked."""
        gx = int(math.floor(x / self.resolution_m))
        gy = int(math.floor(y / self.resolution_m))
        if gx < 0 or gx >= self.width_cells or gy < 0 or gy >= self.height_cells:
            return False
        prev = int(self.grid[gy, gx])
        if prev == 1:
            return False
        self.grid[gy, gx] = 1
        if prev == -1:
            self.known_count += 1
        elif prev == 0:
            self.known_free_count = max(0, self.known_free_count - 1)
        self._dirty_ys.append(np.array([gy], dtype=np.int16))
        self._dirty_xs.append(np.array([gx], dtype=np.int16))
        self._dirty_vals.append(np.array([1], dtype=np.int8))
        self.version += 1
        return True

    def segment_blocked_by_wall(
        self, x0: float, y0: float, x1: float, y1: float, require_known_free: bool = False
    ) -> bool:
        """Bresenham segment check strictly on this robot's local belief map."""
        inv_res = 1.0 / self.resolution_m
        gx0 = int(math.floor(x0 * inv_res))
        gy0 = int(math.floor(y0 * inv_res))
        gx1 = int(math.floor(x1 * inv_res))
        gy1 = int(math.floor(y1 * inv_res))
        w, h, g = self.width_cells, self.height_cells, self.grid

        if gx0 < 0 or gx0 >= w or gy0 < 0 or gy0 >= h:
            return True
        if gx1 < 0 or gx1 >= w or gy1 < 0 or gy1 >= h:
            return True

        dx = abs(gx1 - gx0)
        dy = abs(gy1 - gy0)
        sx = 1 if gx0 < gx1 else -1
        sy = 1 if gy0 < gy1 else -1
        err = dx - dy
        cx, cy = gx0, gy0
        while True:
            cell = int(g[cy, cx])
            if cell == 1 or (require_known_free and cell != 0):
                return True
            if cx == gx1 and cy == gy1:
                return False
            e2 = 2 * err
            step_x = e2 > -dy
            step_y = e2 < dx
            if step_x and step_y:
                # Prevent diagonal corner clipping through adjacent wall cells
                c1 = int(g[cy, cx + sx]) if 0 <= cx + sx < w else 1
                c2 = int(g[cy + sy, cx]) if 0 <= cy + sy < h else 1
                if c1 == 1 or c2 == 1:
                    return True
                if require_known_free and (c1 != 0 or c2 != 0):
                    return True
            if step_x:
                err -= dy
                cx += sx
            if step_y:
                err += dx
                cy += sy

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

    def extract_frontier_clusters(
        self, min_cluster_cells: int = 3
    ) -> list[tuple[int, int, float, float, int]]:
        """Extract reusable frontier cluster centroids (cgx, cgy, wx, wy, size) from this map."""
        fmask = self.frontier_mask()
        if not np.any(fmask):
            return []
        labeled, n_comp = label(fmask)
        if n_comp == 0:
            return []
        res = self.resolution_m
        ys, xs = np.where(fmask)
        comp_ids = labeled[ys, xs]
        order = np.argsort(comp_ids)
        comp_ids = comp_ids[order]
        ys = ys[order]
        xs = xs[order]
        splits = np.flatnonzero(np.diff(comp_ids)) + 1
        clusters: list[tuple[int, int, float, float, int]] = []
        for gy_arr, gx_arr in zip(np.split(ys, splits), np.split(xs, splits)):
            size = int(gy_arr.size)
            if size < min_cluster_cells:
                continue
            my = float(gy_arr.mean())
            mx = float(gx_arr.mean())
            best_i = int(np.argmin((gy_arr - my) ** 2 + (gx_arr - mx) ** 2))
            cgx = int(gx_arr[best_i])
            cgy = int(gy_arr[best_i])
            clusters.append((cgx, cgy, (cgx + 0.5) * res, (cgy + 0.5) * res, size))
        return clusters

    def select_frontiers_from_clusters(
        self,
        clusters: list[tuple[int, int, float, float, int]],
        rx: float,
        ry: float,
        max_candidates: int = 12,
        exclude_near: tuple[float, float] | None = None,
        exclude_radius_m: float = 0.0,
        blacklisted_cells: set[tuple[int, int]] | None = None,
    ) -> list[FrontierCandidate]:
        """Select up to max_candidates diverse frontiers for robot (rx, ry) from cached clusters."""
        if not clusters:
            return []
        res = self.resolution_m
        cands: list[FrontierCandidate] = []
        for cgx, cgy, wx, wy, size in clusters:
            if blacklisted_cells and (cgx, cgy) in blacklisted_cells:
                continue
            if exclude_near is not None and exclude_radius_m > 0.0:
                if math.hypot(wx - exclude_near[0], wy - exclude_near[1]) < exclude_radius_m:
                    continue
            dist_m = math.hypot(wx - rx, wy - ry)
            if dist_m < 1.2:
                continue
            cands.append(FrontierCandidate(x=wx, y=wy, size=size, dist_m=dist_m))

        if not cands:
            return []
        if len(cands) <= max_candidates:
            cands.sort(key=lambda c: c.dist_m)
            return cands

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
        """Cluster local belief-map frontiers and select a diverse set of candidate goals."""
        clusters = self.extract_frontier_clusters(min_cluster_cells=min_cluster_cells)
        return self.select_frontiers_from_clusters(
            clusters, rx, ry,
            max_candidates=max_candidates,
            exclude_near=exclude_near,
            exclude_radius_m=exclude_radius_m,
            blacklisted_cells=blacklisted_cells,
        )

    def find_path_optimistic(
        self,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        max_expansions: int = 25000,
        prefer_known_free: bool = False,
    ) -> list[tuple[float, float]]:
        """8-connected A* strictly on local belief map with LOS fast-path & anti-corner-cutting."""
        res = self.resolution_m
        w = self.width_cells
        h = self.height_cells
        g = self.grid

        # Fast path: only shortcut when the straight segment is strictly KNOWN-FREE (== 0),
        # so robots never clip corners or skip wall-clearance penalties across unknown space.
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
        """Fast flat-bytes 8-connected A* (avoids 2D numpy scalar indexing overhead)."""
        res = self.resolution_m
        w = self.width_cells
        h = self.height_cells
        # Convert int8 grid (-1->255, 0->0, 1->1) to raw C bytes for ~4x faster Python lookup
        raw = self.grid.tobytes()

        start_key = sgy * w + sgx
        goal_key = ggy * w + ggx
        g_score: dict[int, float] = {start_key: 0.0}
        came_from: dict[int, int] = {}

        dx0 = sgx - ggx
        dy0 = sgy - ggy
        if dx0 < 0:
            dx0 = -dx0
        if dy0 < 0:
            dy0 = -dy0
        h0 = (dx0 + dy0) - 0.58578644 * (dx0 if dx0 < dy0 else dy0)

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

                wall_pen = 0.0
                if (
                    (nx > 0 and raw[nkey - 1] == 1)
                    or (nx < wm1 and raw[nkey + 1] == 1)
                    or (ny > 0 and raw[nkey - w] == 1)
                    or (ny < hm1 and raw[nkey + w] == 1)
                ):
                    wall_pen = 1.25
                elif (
                    (nx > 0 and ny > 0 and raw[nkey - w - 1] == 1)
                    or (nx < wm1 and ny > 0 and raw[nkey - w + 1] == 1)
                    or (nx > 0 and ny < hm1 and raw[nkey + w - 1] == 1)
                    or (nx < wm1 and ny < hm1 and raw[nkey + w + 1] == 1)
                ):
                    wall_pen = 0.45

                ng = cur_g + step_cost + wall_pen + (unknown_pen if cell == 255 else 0.0)
                if ng < g_score.get(nkey, 1e18):
                    g_score[nkey] = ng
                    came_from[nkey] = ckey
                    adx = nx - ggx
                    if adx < 0:
                        adx = -adx
                    ady = ny - ggy
                    if ady < 0:
                        ady = -ady
                    heappush(open_heap, (ng + (adx + ady) - oct_c * (adx if adx < ady else ady), ng, nkey))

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

    def _smooth_path(
        self,
        start_xy: tuple[float, float],
        path: list[tuple[float, float]],
        require_known_free: bool = False,
    ) -> list[tuple[float, float]]:
        """Belief-safe shortcut smoothing: never skips across known walls or corners."""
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
        self.goal_is_home: bool = False
        self.path: list[tuple[float, float]] = []
        self.last_hit_xs: np.ndarray = np.empty(0, dtype=np.float32)
        self.last_hit_ys: np.ndarray = np.empty(0, dtype=np.float32)
        self.visited_cells: set[tuple[int, int]] = set()
        self.unreachable_frontiers: set[tuple[int, int]] = set()
        self.stuck_timer_s: float = 0.0
        self.last_progress_xy: tuple[float, float] | None = None
        self._progress_timer_s: float = 0.0
        self._last_checked_ver: int = -1
        self.wall_bump_count: int = 0
        self.stuck_escape_count: int = 0

    def set_goal(
        self,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        is_home: bool = False,
    ) -> bool:
        """Plan a path strictly on the robot's local belief map. Returns True if reachable."""
        tol = 0.6 if is_home else 0.9
        if (
            self.goal_xy is not None
            and self.goal_is_home == is_home
            and math.hypot(goal_xy[0] - self.goal_xy[0], goal_xy[1] - self.goal_xy[1]) < tol
            and self.path
            and not self._path_blocked_by_belief(start_xy)
        ):
            return True

        path = self.belief_map.find_path_optimistic(
            start_xy, goal_xy, prefer_known_free=is_home
        )
        if not path:
            if not is_home:
                res = self.belief_map.resolution_m
                self.unreachable_frontiers.add(
                    (int(math.floor(goal_xy[0] / res)), int(math.floor(goal_xy[1] / res)))
                )
            else:
                self.goal_xy = (float(goal_xy[0]), float(goal_xy[1]))
                self.goal_is_home = True
                self.path = []
            return False

        self.goal_xy = (float(goal_xy[0]), float(goal_xy[1]))
        self.goal_is_home = bool(is_home)
        self.path = path
        self.stuck_timer_s = 0.0
        return True

    def clear_goal(self) -> None:
        self.goal_xy = None
        self.goal_is_home = False
        self.path.clear()
        self.stuck_timer_s = 0.0
        self._progress_timer_s = 0.0
        self.last_progress_xy = None

    def _path_blocked_by_belief(self, robot_xy: tuple[float, float] | None = None) -> bool:
        """Check whether any upcoming segment (including robot->path[0]) hits a known wall."""
        if not self.path:
            return False
        if robot_xy is not None:
            if self.belief_map.segment_blocked_by_wall(
                robot_xy[0], robot_xy[1], self.path[0][0], self.path[0][1]
            ):
                return True
        max_seg = min(len(self.path) - 1, 10)
        for i in range(max_seg):
            if self.belief_map.segment_blocked_by_wall(
                self.path[i][0], self.path[i][1], self.path[i + 1][0], self.path[i + 1][1]
            ):
                return True
        return self.belief_map.is_known_wall(self.path[0][0], self.path[0][1])

    def _replan_current_goal(self, robot: RobotState) -> bool:
        if self.goal_xy is None:
            return False
        new_path = self.belief_map.find_path_optimistic(
            (robot.x, robot.y), self.goal_xy, prefer_known_free=self.goal_is_home
        )
        if new_path:
            self.path = new_path
            return True
        if not self.goal_is_home:
            res = self.belief_map.resolution_m
            self.unreachable_frontiers.add(
                (int(math.floor(self.goal_xy[0] / res)), int(math.floor(self.goal_xy[1] / res)))
            )
            self.clear_goal()
        else:
            self.path = []
        return False

    def _local_proximity_bump_scan(self, robot: RobotState) -> None:
        """Short-range 360° tactile/proximity scan (1.6m) triggered on wall bump or stall."""
        res = self.belief_map.resolution_m
        r_cells = max(2, int(math.ceil(1.6 / res)))
        cx = int(math.floor(robot.x / res))
        cy = int(math.floor(robot.y / res))
        w, h = self.belief_map.width_cells, self.belief_map.height_cells
        occ = self._physics_map.occupancy
        for dy in range(-r_cells, r_cells + 1):
            ny = cy + dy
            if not (0 <= ny < h):
                continue
            for dx in range(-r_cells, r_cells + 1):
                if dx * dx + dy * dy > r_cells * r_cells:
                    continue
                nx = cx + dx
                if not (0 <= nx < w):
                    continue
                wx = (nx + 0.5) * res
                wy = (ny + 0.5) * res
                if occ[ny, nx] != 0:
                    self.belief_map.mark_wall(wx, wy)

    def _escape_from_wall(self, robot: RobotState) -> float:
        """Step away from a wall/corner into the safest neighboring free cell and rotate FOV."""
        self.stuck_escape_count += 1
        self._local_proximity_bump_scan(robot)
        res = self.belief_map.resolution_m
        step = max(res * 1.1, 0.55)
        best_xy: tuple[float, float] | None = None
        best_score = -1e9
        best_ang = robot.theta + math.pi * 0.5
        for k in range(12):
            ang = (2.0 * math.pi * k) / 12.0
            cx = robot.x + math.cos(ang) * step
            cy = robot.y + math.sin(ang) * step
            if not self._physics_map.is_free(cx, cy):
                continue
            # Prefer stepping into cells with no adjacent known wall
            score = 0.0
            if self._physics_map.is_free(cx, cy, inflated=True):
                score += 3.0
            if self.goal_xy is not None:
                d_before = math.hypot(self.goal_xy[0] - robot.x, self.goal_xy[1] - robot.y)
                d_after = math.hypot(self.goal_xy[0] - cx, self.goal_xy[1] - cy)
                score += 0.3 * (d_before - d_after)
            # Mild preference for unvisited/known-free cells
            gx = int(math.floor(cx / res))
            gy = int(math.floor(cy / res))
            if 0 <= gx < self.belief_map.width_cells and 0 <= gy < self.belief_map.height_cells:
                if self.belief_map.grid[gy, gx] == 0:
                    score += 0.5
            if score > best_score:
                best_score = score
                best_xy = (cx, cy)
                best_ang = ang

        robot.theta = best_ang
        moved = 0.0
        if best_xy is not None:
            moved = math.hypot(best_xy[0] - robot.x, best_xy[1] - robot.y)
            robot.x, robot.y = best_xy
            robot.distance_traveled_m += moved
        self.stuck_timer_s = 0.0
        self._progress_timer_s = 0.0
        self.last_progress_xy = (robot.x, robot.y)
        self._replan_current_goal(robot)
        return moved

    def step_motion(self, robot: RobotState, dt: float) -> float:
        """Move robot along its belief-map A* path with sub-step collision & wall-bump learning."""
        if dt <= 0.0:
            robot.vx = 0.0
            robot.vy = 0.0
            return 0.0

        # If returning home and path was cleared, immediately attempt replanning
        if not self.path:
            if self.goal_is_home and self.goal_xy is not None:
                self._local_proximity_bump_scan(robot)
                if not self._replan_current_goal(robot):
                    robot.vx = 0.0
                    robot.vy = 0.0
                    return 0.0
            else:
                robot.vx = 0.0
                robot.vy = 0.0
                return 0.0

        # Replan immediately only if belief map actually changed since last check
        bm_ver = self.belief_map.version
        if self.goal_xy is not None and bm_ver != self._last_checked_ver:
            self._last_checked_ver = bm_ver
            if self._path_blocked_by_belief((robot.x, robot.y)):
                if not self._replan_current_goal(robot):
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

        # Sub-step movement so robots can never jump across a thin corner or wall edge
        total_step = speed * dt
        max_sub = max(0.15, self.belief_map.resolution_m * 0.4)
        n_sub = max(1, int(math.ceil(total_step / max_sub)))
        sdx = (vx * dt) / n_sub
        sdy = (vy * dt) / n_sub

        moved = 0.0
        bumped = False
        start_x_s, start_y_s = robot.x, robot.y
        cur_x, cur_y = robot.x, robot.y
        for _ in range(n_sub):
            nx = cur_x + sdx
            ny = cur_y + sdy
            if self._physics_map.is_free(nx, ny):
                moved += math.hypot(sdx, sdy)
                cur_x, cur_y = nx, ny
            else:
                bumped = True
                # Tactile bumper reflex: record the collided wall cell in local belief!
                self.belief_map.mark_wall(nx, ny)
                if not self._physics_map.is_free(nx, cur_y):
                    self.belief_map.mark_wall(nx, cur_y)
                if not self._physics_map.is_free(cur_x, ny):
                    self.belief_map.mark_wall(cur_x, ny)
                # Try gentle axis slide along unblocked axis
                if abs(sdx) > 1e-6 and self._physics_map.is_free(nx, cur_y):
                    moved += abs(sdx)
                    cur_x = nx
                elif abs(sdy) > 1e-6 and self._physics_map.is_free(cur_x, ny):
                    moved += abs(sdy)
                    cur_y = ny
                else:
                    break

        robot.x = cur_x
        robot.y = cur_y
        if moved > 1e-4:
            robot.vx = (cur_x - start_x_s) / dt
            robot.vy = (cur_y - start_y_s) / dt
        else:
            robot.vx = 0.0
            robot.vy = 0.0
        if bumped:
            self.wall_bump_count += 1
            self._local_proximity_bump_scan(robot)
            self._replan_current_goal(robot)

        robot.distance_traveled_m += moved

        # Rolling low-progress & stall detector (catches corner oscillation AND full stops!)
        if self.last_progress_xy is None:
            self.last_progress_xy = (robot.x, robot.y)
            self._progress_timer_s = 0.0
        else:
            self._progress_timer_s += dt
            net_disp = math.hypot(
                robot.x - self.last_progress_xy[0], robot.y - self.last_progress_xy[1]
            )
            if net_disp >= 0.65:
                self.last_progress_xy = (robot.x, robot.y)
                self._progress_timer_s = 0.0
            elif self._progress_timer_s >= 1.5:
                moved += self._escape_from_wall(robot)

        if moved < 0.02:
            self.stuck_timer_s += dt
            if self.stuck_timer_s >= 0.75:
                if self.goal_is_home:
                    moved += self._escape_from_wall(robot)
                else:
                    self._local_proximity_bump_scan(robot)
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
