"""Bigger regular & organic procedural 2D maps for v0.2 multi-hop relay exploration."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter

from neuromesh.sim.tunnel_map import TunnelMap

REGULAR_KINDS = ("rooms", "corridors", "pillars", "cross_wings", "l_shape")
ORGANIC_KINDS = ("caverns", "organic_blobs")
ALL_MAP_KINDS = REGULAR_KINDS + ORGANIC_KINDS


def _verify_and_prune_connectivity(tmap: TunnelMap) -> tuple[bool, TunnelMap]:
    """Ensure portal is open and keep only the main reachable component for clean 100% goals."""
    pgx, pgy = tmap.nearest_free_grid(*tmap.world_to_grid(*tmap.portal_xy), inflated=False)
    occ = tmap.occupancy
    h, w = occ.shape
    if occ[pgy, pgx] != 0:
        return False, tmap
    seen = np.zeros((h, w), dtype=bool)
    seen[pgy, pgx] = True
    q: deque[tuple[int, int]] = deque([(pgx, pgy)])
    count = 1
    while q:
        cx, cy = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and not seen[ny, nx] and occ[ny, nx] == 0:
                seen[ny, nx] = True
                count += 1
                q.append((nx, ny))
    if count < int(0.28 * h * w):
        return False, tmap
    # Fill tiny disconnected pockets as solid wall so 100% exploration is physically achievable
    if count < tmap.total_free_cells:
        pruned = np.where(seen, 0, 1).astype(np.uint8)
        tmap = TunnelMap.from_occupancy(
            name=tmap.name,
            occupancy=pruned,
            resolution_m=tmap.resolution_m,
            portal_xy=tmap.portal_xy,
            spawn_box=tmap.spawn_box,
            inflate_m=0.5,
        )
    return True, tmap


def _carve_circle(occ: np.ndarray, cx: float, cy: float, r_cells: float, val: int = 0) -> None:
    h, w = occ.shape
    y0 = max(1, int(np.floor(cy - r_cells)))
    y1 = min(h - 1, int(np.ceil(cy + r_cells + 1)))
    x0 = max(1, int(np.floor(cx - r_cells)))
    x1 = min(w - 1, int(np.ceil(cx + r_cells + 1)))
    if y1 <= y0 or x1 <= x0:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r_cells * r_cells
    occ[y0:y1, x0:x1][mask] = val


def generate_procedural_map(
    rng: np.random.Generator,
    kind: str | None = None,
    width_m: float = 84.0,
    height_m: float = 60.0,
    resolution_m: float = 0.5,
) -> TunnelMap:
    """Generate a large connected regular or organic procedural map."""
    for _ in range(10):
        chosen = kind if kind is not None else str(rng.choice(ALL_MAP_KINDS))
        tmap = _build_candidate(rng, chosen, width_m, height_m, resolution_m)
        ok, cleaned = _verify_and_prune_connectivity(tmap)
        if ok and cleaned.is_free(*cleaned.portal_xy, inflated=False):
            return cleaned
    # Reliable fallback
    return _build_candidate(rng, "pillars", width_m, height_m, resolution_m)


def _build_candidate(
    rng: np.random.Generator,
    kind: str,
    width_m: float,
    height_m: float,
    resolution_m: float,
) -> TunnelMap:
    wt = 1.5
    portal_xy = (5.5, height_m * 0.5)
    spawn_box = {
        "x_min": 3.0,
        "x_max": 8.5,
        "y_min": max(wt + 1.5, height_m * 0.5 - 4.5),
        "y_max": min(height_m - wt - 1.5, height_m * 0.5 + 4.5),
    }

    if kind in ORGANIC_KINDS:
        return _build_organic(rng, kind, width_m, height_m, resolution_m, portal_xy, spawn_box)

    walls: list[tuple[float, float, float, float]] = [
        (0.0, 0.0, width_m, wt),
        (0.0, height_m - wt, width_m, height_m),
        (0.0, wt, wt, height_m - wt),
        (width_m - wt, wt, width_m, height_m - wt),
    ]

    if kind == "rooms":
        nx = int(rng.choice([3, 4]))
        ny = int(rng.choice([2, 3]))
        door_w = float(rng.uniform(4.5, 6.5))
        wall_t = 1.5
        for ix in range(1, nx):
            wx = wt + (width_m - 2 * wt) * (ix / nx)
            for iy in range(ny):
                y0 = wt + (height_m - 2 * wt) * (iy / ny)
                y1 = wt + (height_m - 2 * wt) * ((iy + 1) / ny)
                lo, hi = y0 + door_w * 0.7, y1 - door_w * 0.7
                if hi <= lo:
                    continue
                cy = float(rng.uniform(lo, hi))
                if cy - door_w * 0.5 > y0:
                    walls.append((wx - wall_t * 0.5, y0, wx + wall_t * 0.5, cy - door_w * 0.5))
                if cy + door_w * 0.5 < y1:
                    walls.append((wx - wall_t * 0.5, cy + door_w * 0.5, wx + wall_t * 0.5, y1))
        for iy in range(1, ny):
            wy = wt + (height_m - 2 * wt) * (iy / ny)
            for ix in range(nx):
                x0 = wt + (width_m - 2 * wt) * (ix / nx)
                x1 = wt + (width_m - 2 * wt) * ((ix + 1) / nx)
                x0_eff = max(x0, 11.0) if abs(wy - portal_xy[1]) < 5.0 else x0
                lo, hi = x0_eff + door_w * 0.7, x1 - door_w * 0.7
                if hi <= lo:
                    continue
                cx = float(rng.uniform(lo, hi))
                if cx - door_w * 0.5 > x0_eff:
                    walls.append((x0_eff, wy - wall_t * 0.5, cx - door_w * 0.5, wy + wall_t * 0.5))
                if cx + door_w * 0.5 < x1:
                    walls.append((cx + door_w * 0.5, wy - wall_t * 0.5, x1, wy + wall_t * 0.5))
        # Scattered small interior columns for visual realism
        for _ in range(int(rng.integers(3, 7))):
            ow = float(rng.uniform(1.8, 3.2))
            oh = float(rng.uniform(1.8, 3.2))
            ox = float(rng.uniform(13.0, width_m - ow - 5.0))
            oy = float(rng.uniform(wt + 3.0, height_m - wt - oh - 3.0))
            walls.append((ox, oy, ox + ow, oy + oh))

    elif kind == "corridors":
        n_div = int(rng.choice([2, 3]))
        div_t = float(rng.uniform(2.5, 4.5))
        gap_w = float(rng.uniform(5.0, 7.5))
        for d in range(1, n_div + 1):
            yc = wt + (height_m - 2 * wt) * (d / (n_div + 1))
            y0, y1 = yc - div_t * 0.5, yc + div_t * 0.5
            x_cur = 11.0
            n_gaps = int(rng.choice([2, 3, 4]))
            gap_xs = sorted(rng.uniform(15.0, width_m - 10.0, size=n_gaps).tolist())
            cleaned: list[float] = []
            for gx in gap_xs:
                if not cleaned or gx - cleaned[-1] > gap_w + 6.0:
                    cleaned.append(gx)
            for gx in cleaned:
                seg_end = gx - gap_w * 0.5
                if seg_end > x_cur + 1.5:
                    walls.append((x_cur, y0, seg_end, y1))
                x_cur = gx + gap_w * 0.5
            if width_m - wt - 4.0 > x_cur + 1.5:
                walls.append((x_cur, y0, width_m - wt - 4.0, y1))

    elif kind == "cross_wings":
        # H- / +-shaped regular compound by blocking outer corners with wide interior wings
        cw = float(rng.uniform(width_m * 0.20, width_m * 0.30))
        ch = float(rng.uniform(height_m * 0.20, height_m * 0.28))
        # Block top-middle and bottom-middle or corner quadrants
        mid_x0 = width_m * 0.36
        mid_x1 = mid_x0 + cw
        walls.append((mid_x0, wt, mid_x1, ch + wt))
        walls.append((mid_x0, height_m - wt - ch, mid_x1, height_m - wt))
        # Add vertical wing dividers with doors
        for ox in (mid_x0 - 8.0, mid_x1 + 10.0):
            if 13.0 < ox < width_m - 10.0:
                gap_y = float(rng.uniform(height_m * 0.35, height_m * 0.65))
                if gap_y - 4.0 > wt + 1.0:
                    walls.append((ox, wt + 5.0, ox + 1.5, gap_y - 4.0))
                if gap_y + 4.0 < height_m - wt - 5.0:
                    walls.append((ox, gap_y + 4.0, ox + 1.5, height_m - wt - 5.0))
        for _ in range(int(rng.integers(5, 10))):
            ow = float(rng.uniform(2.5, 5.5))
            oh = float(rng.uniform(2.5, 5.5))
            ox = float(rng.uniform(12.0, width_m - ow - 4.0))
            oy = float(rng.uniform(wt + 2.5, height_m - wt - oh - 2.5))
            walls.append((ox, oy, ox + ow, oy + oh))

    elif kind == "l_shape":
        # Regular L-shaped hall (cut out one large far quadrant + interior baffles)
        cut_x = float(rng.uniform(width_m * 0.42, width_m * 0.58))
        cut_y = float(rng.uniform(height_m * 0.42, height_m * 0.58))
        if rng.random() < 0.5:
            walls.append((cut_x, height_m - cut_y, width_m - wt, height_m - wt))
        else:
            walls.append((cut_x, wt, width_m - wt, cut_y))
        for _ in range(int(rng.integers(6, 12))):
            ow = float(rng.uniform(2.5, 6.0))
            oh = float(rng.uniform(2.5, 6.0))
            ox = float(rng.uniform(12.0, width_m - ow - 4.0))
            oy = float(rng.uniform(wt + 2.0, height_m - wt - oh - 2.0))
            walls.append((ox, oy, ox + ow, oy + oh))

    else:  # "pillars"
        n_obs = int(rng.integers(10, 18))
        for _ in range(n_obs):
            ow = float(rng.uniform(2.5, 7.0))
            oh = float(rng.uniform(2.5, 6.5))
            ox = float(rng.uniform(11.0, width_m - ow - 4.0))
            oy = float(rng.uniform(wt + 2.0, height_m - wt - oh - 2.0))
            walls.append((ox, oy, ox + ow, oy + oh))

    return TunnelMap(
        name=f"proc_{kind}",
        width_m=width_m,
        height_m=height_m,
        resolution_m=resolution_m,
        portal_xy=portal_xy,
        walls=walls,
        spawn_box=spawn_box,
        inflate_m=0.5,
    )


def _build_organic(
    rng: np.random.Generator,
    kind: str,
    width_m: float,
    height_m: float,
    resolution_m: float,
    portal_xy: tuple[float, float],
    spawn_box: dict[str, float],
) -> TunnelMap:
    """Generate smooth organic cavern or irregular-boundary blob environments with obstacles."""
    w = int(round(width_m / resolution_m))
    h = int(round(height_m / resolution_m))
    occ = np.ones((h, w), dtype=np.uint8)
    inv_res = 1.0 / resolution_m

    px_c = portal_xy[0] * inv_res
    py_c = portal_xy[1] * inv_res

    if kind == "caverns":
        # Carve overlapping irregular chambers connected by meandering tunnels
        n_chambers = int(rng.integers(6, 10))
        centers: list[tuple[float, float]] = [(px_c + 4.0, py_c)]
        _carve_circle(occ, px_c, py_c, r_cells=7.5 * inv_res, val=0)
        for _ in range(n_chambers):
            cx = float(rng.uniform(0.16 * w, 0.88 * w))
            cy = float(rng.uniform(0.16 * h, 0.84 * h))
            r_c = float(rng.uniform(6.0, 11.5)) * inv_res
            _carve_circle(occ, cx, cy, r_c, val=0)
            # Carve meandering tunnel to nearest existing chamber
            prev_x, prev_y = min(centers, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
            steps = 26
            t_r = float(rng.uniform(3.2, 5.2)) * inv_res
            for s in range(steps + 1):
                t = s / steps
                mx = prev_x + (cx - prev_x) * t + float(rng.normal(0.0, 0.6))
                my = prev_y + (cy - prev_y) * t + float(rng.normal(0.0, 0.6))
                _carve_circle(occ, mx, my, t_r, val=0)
            centers.append((cx, cy))

        # Scatter organic rock boulders inside caverns
        n_rocks = int(rng.integers(5, 11))
        for _ in range(n_rocks):
            rx = float(rng.uniform(0.2 * w, 0.86 * w))
            ry = float(rng.uniform(0.16 * h, 0.84 * h))
            if (rx - px_c) ** 2 + (ry - py_c) ** 2 < (10.0 * inv_res) ** 2:
                continue
            rr = float(rng.uniform(2.0, 4.2)) * inv_res
            _carve_circle(occ, rx, ry, rr, val=1)

    else:  # "organic_blobs"
        # Smooth Gaussian noise field with radial envelope creating organic cave shoreline
        noise = rng.standard_normal((h, w))
        smooth = gaussian_filter(noise, sigma=float(rng.uniform(8.0, 12.0)))
        smooth = (smooth - smooth.mean()) / max(smooth.std(), 1e-6)
        yy, xx = np.ogrid[0:h, 0:w]
        nx = (xx / max(1, w - 1)) * 2.0 - 1.0
        ny = (yy / max(1, h - 1)) * 2.0 - 1.0
        radial = np.sqrt(nx * nx + ny * ny)
        field = smooth - 1.15 * np.clip(radial - 0.52, 0.0, 2.0) ** 1.6
        occ = np.where(field > -0.35, 0, 1).astype(np.uint8)
        # Add a few organic obstacle islands
        for _ in range(int(rng.integers(4, 9))):
            bx = float(rng.uniform(0.22 * w, 0.82 * w))
            by = float(rng.uniform(0.18 * h, 0.82 * h))
            if (bx - px_c) ** 2 + (by - py_c) ** 2 < (9.0 * inv_res) ** 2:
                continue
            br = float(rng.uniform(2.2, 4.5)) * inv_res
            _carve_circle(occ, bx, by, br, val=1)
        # Ensure solid outer border
        occ[:2, :] = 1
        occ[-2:, :] = 1
        occ[:, :2] = 1
        occ[:, -2:] = 1
        # Carve wide entry corridor around portal_xy to guarantee connected spawn
        _carve_circle(occ, px_c, py_c, r_cells=7.0 * inv_res, val=0)
        _carve_circle(occ, px_c + 10.0 * inv_res, py_c, r_cells=6.0 * inv_res, val=0)
        _carve_circle(occ, px_c + 20.0 * inv_res, py_c, r_cells=5.0 * inv_res, val=0)

    # Guarantee spawn box stays clear enough to place robots cleanly
    occ[:2, :] = 1
    occ[-2:, :] = 1
    occ[:, :2] = 1
    occ[:, -2:] = 1
    # Small smoothing dilation-free cleanup: keep as binary mask
    _ = binary_dilation  # kept import available for future shaping
    return TunnelMap.from_occupancy(
        name=f"proc_{kind}",
        occupancy=occ,
        resolution_m=resolution_m,
        portal_xy=portal_xy,
        spawn_box=spawn_box,
        inflate_m=0.5,
    )


def default_explore_config(
    r_comm_m: float = 18.0,
    fov_range_m: float = 8.5,
    fov_deg: float = 150.0,
    num_rays: int = 31,
    max_speed_mps: float = 2.8,
) -> dict[str, Any]:
    """Default v0.2 config tuned for larger multi-hop arenas (80x60m..100x72m)."""
    return {
        "comm": {"r_comm_m": r_comm_m, "require_los": True, "tau_hb_s": 1.5, "theta_dead": 0.25},
        "sensor": {"fov_range_m": fov_range_m, "fov_deg": fov_deg, "num_rays": num_rays},
        "robot": {"max_speed_mps": max_speed_mps, "waypoint_reach_m": 0.9, "home_reach_m": 2.6},
        "mission": {"dt_s": 0.25, "decision_interval_s": 1.0, "horizon_s": 115.0},
    }
