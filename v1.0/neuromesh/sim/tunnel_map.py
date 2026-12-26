"""Occupancy grid, wall-occluded LOS raycasting, FOV sensor casting, and A* roadmap."""

from __future__ import annotations

import heapq
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.ndimage import binary_dilation


class TunnelMap:
    """2D occupancy grid representing confined-space tunnel or mine topologies."""

    def __init__(
        self,
        name: str,
        width_m: float,
        height_m: float,
        resolution_m: float,
        portal_xy: tuple[float, float],
        walls: list[tuple[float, float, float, float]],
        cross_passages: list[dict[str, Any]] | None = None,
        spawn_box: dict[str, float] | None = None,
        inflate_m: float = 0.5,
    ) -> None:
        self.name = name
        self.width_m = float(width_m)
        self.height_m = float(height_m)
        self.resolution_m = float(resolution_m)
        self.width_cells = int(round(self.width_m / self.resolution_m))
        self.height_cells = int(round(self.height_m / self.resolution_m))
        self.portal_xy = (float(portal_xy[0]), float(portal_xy[1]))
        self.walls = [tuple(float(v) for v in w) for w in walls]
        self.cross_passages = cross_passages or []
        self.spawn_box = spawn_box or {
            "x_min": max(0.5, self.portal_xy[0] - 1.0),
            "x_max": min(self.width_m - 0.5, self.portal_xy[0] + 3.0),
            "y_min": max(0.5, self.portal_xy[1] - 4.0),
            "y_max": min(self.height_m - 0.5, self.portal_xy[1] + 4.0),
        }

        # occupancy[gy, gx] == 1 means wall/concrete obstacle; 0 means free space.
        self.occupancy = np.zeros((self.height_cells, self.width_cells), dtype=np.uint8)
        for x_min, y_min, x_max, y_max in self.walls:
            gx0 = max(0, int(math.floor(x_min / self.resolution_m)))
            gx1 = min(self.width_cells, int(math.ceil(x_max / self.resolution_m)))
            gy0 = max(0, int(math.floor(y_min / self.resolution_m)))
            gy1 = min(self.height_cells, int(math.ceil(y_max / self.resolution_m)))
            self.occupancy[gy0:gy1, gx0:gx1] = 1

        inflate_cells = max(0, int(round(inflate_m / self.resolution_m)))
        if inflate_cells > 0:
            yy, xx = np.ogrid[
                -inflate_cells : inflate_cells + 1,
                -inflate_cells : inflate_cells + 1,
            ]
            struct = (xx * xx + yy * yy) <= inflate_cells * inflate_cells
            self.inflated_occupancy = binary_dilation(self.occupancy > 0, structure=struct).astype(
                np.uint8
            )
        else:
            self.inflated_occupancy = self.occupancy.copy()

        self.free_mask = self.occupancy == 0
        self.total_free_cells = int(self.free_mask.sum())

        # Precompute coarse 2m grid? Keep direct A* on inflated grid with path smoothing.
        # Cache of nearest-free checks isn't needed; A* on 240x52 is fast when cached per goal.
        self._ray_cache: dict[tuple[float, float, int], tuple[np.ndarray, np.ndarray]] = {}

    @classmethod
    def from_config(cls, cfg: dict[str, Any], rng: np.random.Generator | None = None) -> TunnelMap:
        m = cfg["map"]
        r = cfg.get("robot", {})
        proc_kind = m.get("procedural_kind")
        if proc_kind is not None:
            from neuromesh.sim.procedural_maps import ALL_MAP_KINDS, generate_procedural_map

            gen_rng = rng if rng is not None else np.random.default_rng(int(m.get("procedural_seed", 0)))
            kind_arg = None if str(proc_kind).lower() in ("auto", "any", "all") else str(proc_kind)
            if kind_arg is not None and kind_arg not in ALL_MAP_KINDS:
                raise ValueError(f"Unknown procedural_kind: {kind_arg!r}")
            tmap = generate_procedural_map(
                rng=gen_rng,
                kind=kind_arg,
                width_m=float(m.get("width_m", 84.0)),
                height_m=float(m.get("height_m", 60.0)),
                resolution_m=float(m.get("resolution_m", 0.5)),
            )
            tmap.procedural_subtype = tmap.name
            tmap.name = str(cfg.get("name", "procedural"))
            return tmap
        return cls(
            name=cfg.get("name", "unnamed_map"),
            width_m=m["width_m"],
            height_m=m["height_m"],
            resolution_m=m["resolution_m"],
            portal_xy=tuple(m["portal_xy"]),
            walls=m["walls"],
            cross_passages=m.get("cross_passages"),
            spawn_box=m.get("spawn_box"),
            inflate_m=r.get("path_inflate_m", 0.5),
        )

    @classmethod
    def from_occupancy(
        cls,
        name: str,
        occupancy: np.ndarray,
        resolution_m: float,
        portal_xy: tuple[float, float],
        spawn_box: dict[str, float] | None = None,
        inflate_m: float = 0.5,
    ) -> TunnelMap:
        """Build a TunnelMap directly from a binary 2D occupancy grid (1=wall, 0=free)."""
        occ = (occupancy > 0).astype(np.uint8)
        h, w = occ.shape
        width_m = w * float(resolution_m)
        height_m = h * float(resolution_m)
        obj = cls.__new__(cls)
        obj.name = name
        obj.width_m = float(width_m)
        obj.height_m = float(height_m)
        obj.resolution_m = float(resolution_m)
        obj.width_cells = int(w)
        obj.height_cells = int(h)
        obj.portal_xy = (float(portal_xy[0]), float(portal_xy[1]))
        obj.walls = []
        obj.cross_passages = []
        obj.spawn_box = spawn_box or {
            "x_min": max(1.0, obj.portal_xy[0] - 2.5),
            "x_max": min(width_m - 1.0, obj.portal_xy[0] + 3.5),
            "y_min": max(1.0, obj.portal_xy[1] - 3.5),
            "y_max": min(height_m - 1.0, obj.portal_xy[1] + 3.5),
        }
        obj.occupancy = occ
        inflate_cells = max(0, int(round(inflate_m / float(resolution_m))))
        if inflate_cells > 0:
            yy, xx = np.ogrid[
                -inflate_cells : inflate_cells + 1,
                -inflate_cells : inflate_cells + 1,
            ]
            struct = (xx * xx + yy * yy) <= inflate_cells * inflate_cells
            obj.inflated_occupancy = binary_dilation(obj.occupancy > 0, structure=struct).astype(
                np.uint8
            )
        else:
            obj.inflated_occupancy = obj.occupancy.copy()
        obj.free_mask = obj.occupancy == 0
        obj.total_free_cells = int(obj.free_mask.sum())
        obj._ray_cache = {}
        return obj

    @classmethod
    def from_yaml(cls, path: str | Path) -> TunnelMap:
        with Path(path).open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return cls.from_config(cfg)

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        gx = int(math.floor(x / self.resolution_m))
        gy = int(math.floor(y / self.resolution_m))
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> tuple[float, float]:
        x = (gx + 0.5) * self.resolution_m
        y = (gy + 0.5) * self.resolution_m
        return x, y

    def in_bounds_grid(self, gx: int, gy: int) -> bool:
        return 0 <= gx < self.width_cells and 0 <= gy < self.height_cells

    def in_bounds(self, x: float, y: float) -> bool:
        return 0.0 <= x < self.width_m and 0.0 <= y < self.height_m

    def is_free_grid(self, gx: int, gy: int, inflated: bool = False) -> bool:
        if not self.in_bounds_grid(gx, gy):
            return False
        grid = self.inflated_occupancy if inflated else self.occupancy
        return bool(grid[gy, gx] == 0)

    def is_free(self, x: float, y: float, inflated: bool = False) -> bool:
        gx, gy = self.world_to_grid(x, y)
        return self.is_free_grid(gx, gy, inflated=inflated)

    def has_line_of_sight(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        """Wall-occluded line-of-sight check using integer Bresenham traversal."""
        gx0, gy0 = self.world_to_grid(x0, y0)
        gx1, gy1 = self.world_to_grid(x1, y1)

        if not self.in_bounds_grid(gx0, gy0) or not self.in_bounds_grid(gx1, gy1):
            return False

        occ = self.occupancy
        dx = abs(gx1 - gx0)
        dy = abs(gy1 - gy0)
        sx = 1 if gx0 < gx1 else -1
        sy = 1 if gy0 < gy1 else -1
        err = dx - dy

        x, y = gx0, gy0
        while True:
            if occ[y, x] != 0:
                return False
            if x == gx1 and y == gy1:
                return True
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy

    def is_visible_in_fov(
        self,
        rx: float,
        ry: float,
        rtheta: float,
        tx: float,
        ty: float,
        fov_range_m: float,
        fov_deg: float,
    ) -> bool:
        """Check whether target (tx, ty) lies inside robot FOV cone and is unoccluded."""
        dx = tx - rx
        dy = ty - ry
        dist_sq = dx * dx + dy * dy
        if dist_sq > fov_range_m * fov_range_m:
            return False
        if dist_sq < 1e-9:
            return True
        angle_to = math.atan2(dy, dx)
        diff = abs(math.atan2(math.sin(angle_to - rtheta), math.cos(angle_to - rtheta)))
        if diff > math.radians(fov_deg) * 0.5:
            return False
        return self.has_line_of_sight(rx, ry, tx, ty)

    def _get_ray_template(
        self, fov_range_m: float, fov_deg: float, num_rays: int
    ) -> tuple[np.ndarray, np.ndarray]:
        key = (round(fov_range_m, 3), round(fov_deg, 3), num_rays)
        cached = self._ray_cache.get(key)
        if cached is not None:
            return cached
        half_rad = math.radians(fov_deg) * 0.5
        angles = np.linspace(-half_rad, half_rad, num_rays, dtype=np.float32)
        step = self.resolution_m * 0.85
        ranges = np.arange(0.0, fov_range_m + step * 0.5, step, dtype=np.float32)
        ranges = np.minimum(ranges, fov_range_m)
        self._ray_cache[key] = (angles, ranges)
        return angles, ranges

    def raycast_fov(
        self,
        x: float,
        y: float,
        theta: float,
        fov_range_m: float,
        fov_deg: float,
        num_rays: int = 19,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized wall-occluded FOV raycast.

        Returns:
            hit_xs: (num_rays,) world X endpoints
            hit_ys: (num_rays,) world Y endpoints
            free_ys, free_xs: 1D int arrays of visible free cell indices
            wall_ys, wall_xs: 1D int arrays of visible wall cell indices
        """
        rel_angles, ranges = self._get_ray_template(fov_range_m, fov_deg, num_rays)
        angles = rel_angles + theta
        cos_a = np.cos(angles)[:, None]
        sin_a = np.sin(angles)[:, None]

        sample_x = x + cos_a * ranges[None, :]
        sample_y = y + sin_a * ranges[None, :]

        inv_res = 1.0 / self.resolution_m
        gx = np.floor(sample_x * inv_res).astype(np.int32)
        gy = np.floor(sample_y * inv_res).astype(np.int32)

        in_bounds = (
            (gx >= 0) & (gx < self.width_cells) & (gy >= 0) & (gy < self.height_cells)
        )
        gx_clamped = np.clip(gx, 0, self.width_cells - 1)
        gy_clamped = np.clip(gy, 0, self.height_cells - 1)

        occ_hit = (~in_bounds) | (self.occupancy[gy_clamped, gx_clamped] != 0)
        any_hit = occ_hit.any(axis=1)
        first_hit_idx = np.where(any_hit, occ_hit.argmax(axis=1), ranges.shape[0] - 1)

        ray_idx = np.arange(num_rays)
        hit_xs = sample_x[ray_idx, first_hit_idx]
        hit_ys = sample_y[ray_idx, first_hit_idx]

        step_indices = np.arange(ranges.shape[0])[None, :]
        free_mask = (step_indices < first_hit_idx[:, None]) & in_bounds
        wall_mask = (step_indices == first_hit_idx[:, None]) & any_hit[:, None] & in_bounds

        free_ys = gy_clamped[free_mask]
        free_xs = gx_clamped[free_mask]
        wall_ys = gy_clamped[wall_mask]
        wall_xs = gx_clamped[wall_mask]
        return hit_xs, hit_ys, free_ys, free_xs, wall_ys, wall_xs

    def nearest_free_grid(self, gx: int, gy: int, inflated: bool = False) -> tuple[int, int]:
        """Find nearest free cell to (gx, gy) by expanding square rings."""
        gx = max(0, min(self.width_cells - 1, gx))
        gy = max(0, min(self.height_cells - 1, gy))
        if self.is_free_grid(gx, gy, inflated=inflated):
            return gx, gy

        max_r = max(self.width_cells, self.height_cells)
        for r in range(1, max_r):
            for dx in range(-r, r + 1):
                for dy in (-r, r):
                    nx, ny = gx + dx, gy + dy
                    if self.is_free_grid(nx, ny, inflated=inflated):
                        return nx, ny
            for dy in range(-r + 1, r):
                for dx in (-r, r):
                    nx, ny = gx + dx, gy + dy
                    if self.is_free_grid(nx, ny, inflated=inflated):
                        return nx, ny
        return gx, gy

    def find_path(
        self,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        smooth: bool = True,
    ) -> list[tuple[float, float]]:
        """8-connected A* pathfinder with optional line-of-sight shortcut smoothing."""
        sx, sy = start_xy
        gx_w, gy_w = goal_xy

        # Fast path: direct line of sight with inflated clearance isn't strictly needed
        # if straight line is free and we prefer speed; still run A* if blocked.
        if self.is_free(sx, sy) and self.is_free(gx_w, gy_w) and self.has_line_of_sight(sx, sy, gx_w, gy_w):
            # Also check that midpoint stays reasonably clear of walls.
            mx, my = 0.5 * (sx + gx_w), 0.5 * (sy + gy_w)
            if self.is_free(mx, my, inflated=True):
                return [(gx_w, gy_w)]

        use_inflated = True
        sgx, sgy = self.nearest_free_grid(*self.world_to_grid(sx, sy), inflated=use_inflated)
        ggx, ggy = self.nearest_free_grid(*self.world_to_grid(gx_w, gy_w), inflated=use_inflated)
        grid = self.inflated_occupancy

        path_cells = self._astar(sgx, sgy, ggx, ggy, grid)
        if not path_cells:
            # Fallback to uninflated grid for tight rubble/cross-passages.
            sgx, sgy = self.nearest_free_grid(*self.world_to_grid(sx, sy), inflated=False)
            ggx, ggy = self.nearest_free_grid(*self.world_to_grid(gx_w, gy_w), inflated=False)
            path_cells = self._astar(sgx, sgy, ggx, ggy, self.occupancy)
            if not path_cells:
                return [(gx_w, gy_w)]

        pts = [self.grid_to_world(cx, cy) for cx, cy in path_cells]
        pts[-1] = (gx_w, gy_w) if self.is_free(gx_w, gy_w) else pts[-1]

        if smooth and len(pts) > 2:
            smoothed: list[tuple[float, float]] = [start_xy]
            idx = 0
            n = len(pts)
            while idx < n:
                # Greedily jump to the farthest visible waypoint.
                next_idx = idx
                for cand in range(n - 1, idx, -1):
                    if self.has_line_of_sight(
                        smoothed[-1][0], smoothed[-1][1], pts[cand][0], pts[cand][1]
                    ):
                        next_idx = cand
                        break
                if next_idx == idx:
                    next_idx = idx + 1
                    if next_idx >= n:
                        break
                smoothed.append(pts[next_idx])
                idx = next_idx
                if idx == n - 1:
                    break
            return smoothed[1:] if len(smoothed) > 1 else [pts[-1]]

        return pts[1:] if len(pts) > 1 else pts

    def _astar(
        self,
        sgx: int,
        sgy: int,
        ggx: int,
        ggy: int,
        grid: np.ndarray,
    ) -> list[tuple[int, int]]:
        if sgx == ggx and sgy == ggy:
            return [(sgx, sgy)]

        w = self.width_cells
        h = self.height_cells
        g_score: dict[int, float] = {sgy * w + sgx: 0.0}
        came_from: dict[int, int] = {}

        def h_octile(x: int, y: int) -> float:
            dx = abs(x - ggx)
            dy = abs(y - ggy)
            return (dx + dy) + (1.41421356 - 2.0) * min(dx, dy)

        start_key = sgy * w + sgx
        goal_key = ggy * w + ggx
        open_heap: list[tuple[float, int, int, int]] = [(h_octile(sgx, sgy), 0.0, sgx, sgy)]
        closed: set[int] = set()

        neighbors = (
            (-1, 0, 1.0),
            (1, 0, 1.0),
            (0, -1, 1.0),
            (0, 1, 1.0),
            (-1, -1, 1.41421356),
            (1, -1, 1.41421356),
            (-1, 1, 1.41421356),
            (1, 1, 1.41421356),
        )

        heappop = heapq.heappop
        heappush = heapq.heappush

        while open_heap:
            _, cur_g, cx, cy = heappop(open_heap)
            ckey = cy * w + cx
            if ckey in closed:
                continue
            if ckey == goal_key:
                path: list[tuple[int, int]] = []
                k = ckey
                while k != start_key:
                    path.append((k % w, k // w))
                    k = came_from[k]
                path.append((sgx, sgy))
                path.reverse()
                return path
            closed.add(ckey)

            for dx, dy, step_cost in neighbors:
                nx = cx + dx
                ny = cy + dy
                if 0 <= nx < w and 0 <= ny < h and grid[ny, nx] == 0:
                    nkey = ny * w + nx
                    if nkey in closed:
                        continue
                    ng = cur_g + step_cost
                    if ng < g_score.get(nkey, 1e18):
                        g_score[nkey] = ng
                        came_from[nkey] = ckey
                        heappush(open_heap, (ng + h_octile(nx, ny), ng, nx, ny))

        return []

    def sample_free_point(
        self,
        rng: np.random.Generator,
        x_range: tuple[float, float] | None = None,
        y_range: tuple[float, float] | None = None,
        inflated: bool = True,
        max_tries: int = 500,
    ) -> tuple[float, float]:
        x_min, x_max = x_range if x_range is not None else (0.0, self.width_m)
        y_min, y_max = y_range if y_range is not None else (0.0, self.height_m)
        for _ in range(max_tries):
            x = float(rng.uniform(x_min, x_max))
            y = float(rng.uniform(y_min, y_max))
            if self.is_free(x, y, inflated=inflated):
                return x, y
        # Fallback: sample any free cell in bounds
        grid = self.inflated_occupancy if inflated else self.occupancy
        ys, xs = np.where(grid == 0)
        idx = int(rng.integers(0, len(xs)))
        return self.grid_to_world(int(xs[idx]), int(ys[idx]))
