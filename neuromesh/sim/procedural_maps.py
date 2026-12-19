"""Procedural 2D arena generators for training & evaluating cooperative exploration."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from neuromesh.sim.tunnel_map import TunnelMap


def _verify_connectivity(tmap: TunnelMap) -> bool:
    """Quick BFS check ensuring ≥85% of free space is reachable from portal."""
    pgx, pgy = tmap.nearest_free_grid(*tmap.world_to_grid(*tmap.portal_xy), inflated=False)
    occ = tmap.occupancy
    h, w = occ.shape
    if occ[pgy, pgx] != 0:
        return False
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
    return count >= int(0.9 * max(1, tmap.total_free_cells))


def generate_procedural_map(
    rng: np.random.Generator,
    kind: str | None = None,
    width_m: float = 48.0,
    height_m: float = 36.0,
    resolution_m: float = 0.5,
) -> TunnelMap:
    """Generate a connected procedural map (rooms, corridors, or pillars).

    Falls back to a guaranteed-open pillar layout if a random sample disconnects.
    """
    choices = ("rooms", "corridors", "pillars")
    for _ in range(8):
        chosen = kind if kind is not None else str(rng.choice(choices))
        tmap = _build_candidate(rng, chosen, width_m, height_m, resolution_m)
        if _verify_connectivity(tmap):
            return tmap
    return _build_candidate(rng, "pillars", width_m, height_m, resolution_m)


def _build_candidate(
    rng: np.random.Generator,
    kind: str,
    width_m: float,
    height_m: float,
    resolution_m: float,
) -> TunnelMap:
    wt = 1.5  # outer wall thickness
    walls: list[tuple[float, float, float, float]] = [
        (0.0, 0.0, width_m, wt),
        (0.0, height_m - wt, width_m, height_m),
        (0.0, wt, wt, height_m - wt),
        (width_m - wt, wt, width_m, height_m - wt),
    ]
    portal_xy = (4.0, height_m * 0.5)
    spawn_box = {
        "x_min": 2.5,
        "x_max": 6.5,
        "y_min": max(wt + 1.0, height_m * 0.5 - 4.0),
        "y_max": min(height_m - wt - 1.0, height_m * 0.5 + 4.0),
    }

    if kind == "rooms":
        # 2x2 or 3x2 grid of rooms with generous doorway gaps
        nx = int(rng.choice([2, 3]))
        ny = 2
        door_w = float(rng.uniform(3.5, 5.0))
        wall_t = 1.5
        for ix in range(1, nx):
            wx = wt + (width_m - 2 * wt) * (ix / nx)
            # Carve one doorway per row segment
            for iy in range(ny):
                y0 = wt + (height_m - 2 * wt) * (iy / ny)
                y1 = wt + (height_m - 2 * wt) * ((iy + 1) / ny)
                cy = float(rng.uniform(y0 + door_w * 0.65, y1 - door_w * 0.65))
                if cy - door_w * 0.5 > y0:
                    walls.append((wx - wall_t * 0.5, y0, wx + wall_t * 0.5, cy - door_w * 0.5))
                if cy + door_w * 0.5 < y1:
                    walls.append((wx - wall_t * 0.5, cy + door_w * 0.5, wx + wall_t * 0.5, y1))
        for iy in range(1, ny):
            wy = wt + (height_m - 2 * wt) * (iy / ny)
            for ix in range(nx):
                x0 = wt + (width_m - 2 * wt) * (ix / nx)
                x1 = wt + (width_m - 2 * wt) * ((ix + 1) / nx)
                # Keep portal vestibule open on the west side
                x0_eff = max(x0, 9.0) if abs(wy - portal_xy[1]) < 4.0 else x0
                if x1 <= x0_eff + 1.0:
                    continue
                lo = x0_eff + door_w * 0.65
                hi = x1 - door_w * 0.65
                if hi <= lo:
                    continue
                cx = float(rng.uniform(lo, hi))
                if cx - door_w * 0.5 > x0_eff:
                    walls.append((x0_eff, wy - wall_t * 0.5, cx - door_w * 0.5, wy + wall_t * 0.5))
                if cx + door_w * 0.5 < x1:
                    walls.append((cx + door_w * 0.5, wy - wall_t * 0.5, x1, wy + wall_t * 0.5))

    elif kind == "corridors":
        # Twin/triple branching corridors inspired by tunnels/mines
        n_div = int(rng.choice([1, 2]))
        div_t = float(rng.uniform(2.5, 4.0))
        gap_w = float(rng.uniform(4.0, 6.0))
        for d in range(1, n_div + 1):
            yc = wt + (height_m - 2 * wt) * (d / (n_div + 1))
            y0, y1 = yc - div_t * 0.5, yc + div_t * 0.5
            x_cur = 9.0
            n_gaps = int(rng.choice([2, 3]))
            gap_xs = sorted(
                rng.uniform(12.0, width_m - 8.0, size=n_gaps).tolist()
            )
            # Enforce minimum spacing between gaps
            cleaned: list[float] = []
            for gx in gap_xs:
                if not cleaned or gx - cleaned[-1] > gap_w + 5.0:
                    cleaned.append(gx)
            for gx in cleaned:
                seg_end = gx - gap_w * 0.5
                if seg_end > x_cur + 1.0:
                    walls.append((x_cur, y0, seg_end, y1))
                x_cur = gx + gap_w * 0.5
            if width_m - wt - 3.0 > x_cur + 1.0:
                walls.append((x_cur, y0, width_m - wt - 3.0, y1))

    else:  # "pillars"
        n_obs = int(rng.integers(5, 11))
        for _ in range(n_obs):
            ow = float(rng.uniform(2.0, 5.5))
            oh = float(rng.uniform(2.0, 5.5))
            ox = float(rng.uniform(9.0, width_m - ow - 3.0))
            oy = float(rng.uniform(wt + 1.5, height_m - wt - oh - 1.5))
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


def default_explore_config(
    r_comm_m: float = 16.0,
    fov_range_m: float = 7.0,
    fov_deg: float = 140.0,
    num_rays: int = 23,
    max_speed_mps: float = 2.5,
) -> dict[str, Any]:
    """Default lightweight config dict for procedural exploration environments."""
    return {
        "comm": {"r_comm_m": r_comm_m, "require_los": True, "tau_hb_s": 1.5, "theta_dead": 0.25},
        "sensor": {"fov_range_m": fov_range_m, "fov_deg": fov_deg, "num_rays": num_rays},
        "robot": {"max_speed_mps": max_speed_mps, "waypoint_reach_m": 0.85, "home_reach_m": 2.2},
        "mission": {"dt_s": 0.2, "decision_interval_s": 0.8, "horizon_s": 90.0},
    }
