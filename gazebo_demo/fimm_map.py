"""1:10 Scale 2D Floorplan of FIMM (Facultatea de Inginerie Mecanică și Mecatronică, UPB).

Faithfully models the multi-wing FIMM campus footprint from the reference map at 1:10 scale
(24.0 m x 20.0 m arena representing ~240 m x 200 m real-world, 0.10 m/cell resolution):
  1. Main E-W FIMM Wing ("Facultatea de Inginerie Mecanică și Mecatronică")
  2. South-West Protruding Lab Bay & South-East Connector Wing (toward AutoVortex)
  3. Central-North "Cantina F.I.I.R." Hall & Atrium
  4. Northeast 4-Rib Comb Wing (toward Dept. Limbi / Rezistența Materialelor)
  5. West Wing ("Corp CH / Organizația Studenților")

Also classifies cells into:
  - 0: walkable interior floor
  - 1: exterior solid / structural wall (high RF attenuation)
  - 2: interior partition wall (moderate RF attenuation -> enables 1-hop through-wall links!)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from neuromesh.sim.tunnel_map import TunnelMap


@dataclass
class FIMMFloorplan:
    """2D FIMM building occupancy + wall-type metadata for both CUDA sim & Gazebo SDF."""

    tunnel_map: TunnelMap
    wall_type: np.ndarray  # [H, W] uint8: 0=free, 1=exterior/void, 2=interior partition
    exterior_outline: np.ndarray  # [H, W] bool: visible exterior building walls
    interior_walls: np.ndarray  # [H, W] bool: visible interior room partitions
    floor_mask: np.ndarray  # [H, W] bool: walkable building interior
    portal_xy: tuple[float, float]
    zone_labels: list[tuple[str, float, float]]


def _fill_rect(
    grid: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    res: float,
    val: int,
) -> None:
    h, w = grid.shape
    gx0 = max(0, int(round(x0 / res)))
    gx1 = min(w, int(round(x1 / res)))
    gy0 = max(0, int(round(y0 / res)))
    gy1 = min(h, int(round(y1 / res)))
    if gx1 > gx0 and gy1 > gy0:
        grid[gy0:gy1, gx0:gx1] = val


def _add_wall_with_door(
    wall_type: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    res: float,
    door_center: tuple[float, float] | None = None,
    door_width: float = 0.80,
) -> None:
    """Draw an interior partition wall (value=2) with an optional doorway opening."""
    _fill_rect(wall_type, x0, y0, x1, y1, res, 2)
    if door_center is not None:
        dx, dy = door_center
        hw = 0.5 * door_width
        if (x1 - x0) >= (y1 - y0):
            # Horizontal wall -> cut horizontally
            _fill_rect(wall_type, dx - hw, y0 - 0.12, dx + hw, y1 + 0.12, res, 0)
        else:
            # Vertical wall -> cut vertically
            _fill_rect(wall_type, x0 - 0.12, dy - hw, x1 + 0.12, dy + hw, res, 0)


def build_fimm_floorplan(resolution_m: float = 0.10) -> FIMMFloorplan:
    """Construct the 1:10 scale 2D FIMM building floorplan (24.0 m x 20.0 m)."""
    width_m = 24.0
    height_m = 20.0
    res = float(resolution_m)
    w_cells = int(round(width_m / res))
    h_cells = int(round(height_m / res))

    # Start with entire arena as exterior void (1)
    wall_type = np.ones((h_cells, w_cells), dtype=np.uint8)

    # =========================================================================
    # 1. Carve the exact FIMM building exterior footprint (0 = interior floor)
    # =========================================================================

    # (A) Main E-W FIMM Wing ("Facultatea de Inginerie Mecanică și Mecatronică")
    _fill_rect(wall_type, 4.4, 5.2, 17.6, 8.2, res, 0)

    # (B) South-West Protruding Lab Bay (visible below main E-W wing)
    _fill_rect(wall_type, 7.0, 2.4, 10.4, 5.4, res, 0)

    # (C) South-East Connector Wing (narrow extension toward AutoVortex hall)
    _fill_rect(wall_type, 12.6, 1.4, 14.4, 5.4, res, 0)
    # Small AutoVortex / Mechanical Lab annex at the bottom of SE connector
    _fill_rect(wall_type, 11.4, 0.8, 15.6, 2.4, res, 0)

    # (D) Central-North Block ("Cantina F.I.I.R.")
    _fill_rect(wall_type, 10.2, 8.0, 15.2, 13.8, res, 0)
    # East connector passage between Cantina F.I.I.R. and Northeast Comb Wing
    _fill_rect(wall_type, 15.0, 9.6, 17.6, 11.2, res, 0)

    # (E) Northeast Iconic 4-Rib Comb Wing (toward Dept. Limbi / Rezistența Materialelor)
    # Main N-S central spine
    _fill_rect(wall_type, 17.2, 8.0, 19.6, 19.0, res, 0)
    # 4 pairs of symmetric lateral lab/classroom ribs protruding West & East
    rib_ys = [
        (9.2, 10.7),   # Rib 1 (South-most)
        (12.0, 13.5),  # Rib 2
        (14.8, 16.3),  # Rib 3
        (17.4, 18.9),  # Rib 4 (North-most, near Dept. Limbi)
    ]
    for ry0, ry1 in rib_ys:
        # West rib
        _fill_rect(wall_type, 15.6, ry0, 17.4, ry1, res, 0)
        # East rib
        _fill_rect(wall_type, 19.4, ry0, 21.8, ry1, res, 0)
    # Top-east Rezistența Materialelor annex connected to Rib 4
    _fill_rect(wall_type, 19.4, 17.2, 23.0, 19.2, res, 0)

    # (F) West Wing ("Corp CH / Organizația Studenților" attached on the left)
    # Long N-S Corp CH spine
    _fill_rect(wall_type, 2.2, 1.6, 4.6, 12.2, res, 0)
    # Corp CH North-West wing (Stație Apă / Corp CH upper bar)
    _fill_rect(wall_type, 0.8, 9.8, 4.6, 11.8, res, 0)
    # Corp CH South-West student labs (Organizația Studenților)
    _fill_rect(wall_type, 0.8, 1.6, 5.2, 3.6, res, 0)
    # Upper-west connector to Main E-W wing
    _fill_rect(wall_type, 4.2, 5.6, 5.2, 7.8, res, 0)

    # =========================================================================
    # 2. Add interior partition walls (value=2) with wide doorways
    #    These create realistic rooms, corridors, and 1-hop through-wall RF!
    # =========================================================================
    wt = 0.20  # 20 cm interior partition wall (2 cells)

    # --- Main E-W FIMM Wing: central corridor (y in [6.1, 7.3]) + north/south rooms ---
    # South row of labs along Main E-W wing
    _add_wall_with_door(wall_type, 5.2, 6.1, 10.6, 6.1 + wt, res, door_center=(6.4, 6.2), door_width=0.9)
    _add_wall_with_door(wall_type, 10.6, 6.1, 15.2, 6.1 + wt, res, door_center=(11.8, 6.2), door_width=0.9)
    # Extra doorways into SW bay & SE connector
    _fill_rect(wall_type, 8.2, 5.9, 9.3, 6.5, res, 0)
    _fill_rect(wall_type, 13.0, 5.9, 14.0, 6.5, res, 0)
    # Vertical room dividers in South row
    _add_wall_with_door(wall_type, 7.4, 5.2, 7.4 + wt, 6.1, res, door_center=None)
    _add_wall_with_door(wall_type, 10.6, 5.2, 10.6 + wt, 6.1, res, door_center=None)
    # North row of labs along West part of Main E-W wing
    _add_wall_with_door(wall_type, 5.2, 7.3, 10.2, 7.3 + wt, res, door_center=(7.8, 7.4), door_width=0.9)
    _add_wall_with_door(wall_type, 7.2, 7.3, 7.2 + wt, 8.2, res, door_center=None)

    # --- South-West Protruding Lab Bay: 2 lab rooms + central hall ---
    _add_wall_with_door(wall_type, 7.0, 3.8, 10.4, 3.8 + wt, res, door_center=(8.7, 3.9), door_width=0.95)
    _add_wall_with_door(wall_type, 8.7, 2.4, 8.7 + wt, 3.8, res, door_center=(8.8, 3.1), door_width=0.80)

    # --- South-East Connector + AutoVortex Hall ---
    _add_wall_with_door(wall_type, 12.6, 3.4, 14.4, 3.4 + wt, res, door_center=(13.5, 3.5), door_width=0.95)
    _add_wall_with_door(wall_type, 13.4, 0.8, 13.4 + wt, 2.4, res, door_center=(13.5, 1.6), door_width=0.85)

    # --- Cantina F.I.I.R. Block: Atrium + Dining Hall + Service Rooms + Pillars ---
    _add_wall_with_door(wall_type, 10.2, 10.8, 15.2, 10.8 + wt, res, door_center=(12.7, 10.9), door_width=1.2)
    _add_wall_with_door(wall_type, 12.6, 10.8, 12.6 + wt, 13.8, res, door_center=(12.7, 12.4), door_width=0.95)
    # Two structural columns inside Cantina lower hall
    _fill_rect(wall_type, 11.4, 9.1, 11.9, 9.6, res, 2)
    _fill_rect(wall_type, 13.6, 9.1, 14.1, 9.6, res, 2)

    # --- Northeast 4-Rib Comb Wing: Spine corridor + rib doorways ---
    # Each rib has a partial partition wall at the spine junction with a doorway
    for ry0, ry1 in rib_ys:
        ymid = 0.5 * (ry0 + ry1)
        # West rib partition + doorway
        _add_wall_with_door(wall_type, 17.2, ry0, 17.2 + wt, ry1, res, door_center=(17.3, ymid), door_width=0.80)
        # East rib partition + doorway
        _add_wall_with_door(wall_type, 19.4, ry0, 19.4 + wt, ry1, res, door_center=(19.5, ymid), door_width=0.80)
    # Extra room divider in North-East annex
    _add_wall_with_door(wall_type, 21.2, 17.2, 21.2 + wt, 19.2, res, door_center=(21.3, 18.2), door_width=0.90)

    # --- West Wing (Corp CH / Organizația Studenților) ---
    _add_wall_with_door(wall_type, 2.2, 5.2, 4.6, 5.2 + wt, res, door_center=(3.4, 5.3), door_width=1.0)
    _add_wall_with_door(wall_type, 2.2, 8.6, 4.6, 8.6 + wt, res, door_center=(3.4, 8.7), door_width=1.0)
    _add_wall_with_door(wall_type, 2.2, 9.8, 2.2 + wt, 11.8, res, door_center=(2.3, 10.8), door_width=0.90)
    _add_wall_with_door(wall_type, 2.2, 1.6, 2.2 + wt, 3.6, res, door_center=(2.3, 2.6), door_width=0.90)

    # =========================================================================
    # 3. Guarantee 100% single-component connectivity via BFS from BASE_N0
    # =========================================================================
    # Main FIMM Entrance ("School/University" pin, east-central lobby)
    portal_xy = (15.8, 6.7)
    px_c = int(round(portal_xy[0] / res))
    py_c = int(round(portal_xy[1] / res))
    # Clear a generous 1.4 m x 1.4 m lobby around BASE_N0 for deploying up to 100 robots
    _fill_rect(wall_type, 14.8, 5.6, 17.2, 7.9, res, 0)

    reachable = np.zeros((h_cells, w_cells), dtype=bool)
    if wall_type[py_c, px_c] == 0:
        q: deque[tuple[int, int]] = deque([(py_c, px_c)])
        reachable[py_c, px_c] = True
        while q:
            cy, cx = q.popleft()
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h_cells and 0 <= nx < w_cells and not reachable[ny, nx]:
                    if wall_type[ny, nx] == 0:
                        reachable[ny, nx] = True
                        q.append((ny, nx))

    # Any unreachable free cell becomes exterior solid
    wall_type[(wall_type == 0) & (~reachable)] = 1

    floor_mask = wall_type == 0

    # Compute thin visible exterior outline (exterior cells within 2 cells of walkable floor)
    from scipy.ndimage import binary_dilation

    near_floor = binary_dilation(floor_mask, iterations=2)
    exterior_outline = (wall_type == 1) & near_floor
    interior_walls = wall_type == 2

    occ = (wall_type > 0).astype(np.uint8)
    spawn_box = {
        "x_min": 14.9,
        "x_max": 17.1,
        "y_min": 5.7,
        "y_max": 7.8,
    }
    tmap = TunnelMap.from_occupancy(
        name="FIMM_1to10",
        occupancy=occ,
        resolution_m=res,
        portal_xy=portal_xy,
        spawn_box=spawn_box,
        inflate_m=0.14,  # 14 cm inflation (Khepera IV radius=0.07m + safety margin)
    )

    zone_labels = [
        ("BASE_N0 (Main Entrance)", 15.8, 6.7),
        ("FIMM Main Wing", 10.5, 6.7),
        ("Cantina F.I.I.R.", 12.7, 11.8),
        ("NE Comb Wing", 18.4, 14.2),
        ("SW Lab Bay", 8.7, 3.6),
        ("AutoVortex Annex", 13.5, 1.6),
        ("Corp CH West", 3.4, 7.0),
    ]

    return FIMMFloorplan(
        tunnel_map=tmap,
        wall_type=wall_type,
        exterior_outline=exterior_outline,
        interior_walls=interior_walls,
        floor_mask=floor_mask,
        portal_xy=portal_xy,
        zone_labels=zone_labels,
    )


def merge_binary_rects(mask: np.ndarray, res: float) -> list[tuple[float, float, float, float]]:
    """Greedy maximal-rectangle merger to compress a 2D boolean wall mask into minimal SDF boxes."""
    work = mask.copy()
    h, w = work.shape
    rects: list[tuple[float, float, float, float]] = []

    for y in range(h):
        x = 0
        while x < w:
            if not work[y, x]:
                x += 1
                continue
            # Expand horizontally as far as possible
            x1 = x + 1
            while x1 < w and work[y, x1]:
                x1 += 1
            # Expand vertically while the full row segment [x:x1] is True
            y1 = y + 1
            while y1 < h and np.all(work[y1, x:x1]):
                y1 += 1
            work[y:y1, x:x1] = False
            rects.append((x * res, y * res, x1 * res, y1 * res))
            x = x1
    return rects


def generate_fimm_wall_sdf_snippets(
    fp: FIMMFloorplan,
    ext_height: float = 0.34,
    int_height: float = 0.24,
) -> tuple[str, int]:
    """Generate minimal Gazebo SDF <model> XML for FIMM exterior + interior 2D landscape walls."""
    res = fp.tunnel_map.resolution_m
    ext_rects = merge_binary_rects(fp.exterior_outline, res)
    int_rects = merge_binary_rects(fp.interior_walls, res)
    floor_rects = merge_binary_rects(fp.floor_mask, res)

    parts: list[str] = []

    # 1. Cream-tinted FIMM building floor slab (matches the architectural map!)
    parts.append('    <model name="fimm_floor_slab">')
    parts.append('      <static>true</static>')
    parts.append('      <link name="floor_link">')
    for idx, (x0, y0, x1, y1) in enumerate(floor_rects):
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        sx = x1 - x0
        sy = y1 - y0
        parts.append(
            f'        <visual name="fl_{idx}">'
            f'<pose>{cx:.3f} {cy:.3f} 0.002 0 0 0</pose>'
            f'<geometry><box><size>{sx:.3f} {sy:.3f} 0.004</size></box></geometry>'
            f'<material>'
            f'<ambient>0.22 0.24 0.27 1</ambient>'
            f'<diffuse>0.25 0.27 0.31 1</diffuse>'
            f'<specular>0.05 0.05 0.05 1</specular>'
            f'</material></visual>'
        )
    parts.append('      </link>')
    parts.append('    </model>')

    # 2. Exterior walls (crisp architectural slate-blue) + Interior walls (warm sandstone/cream)
    parts.append('    <model name="fimm_walls">')
    parts.append('      <static>true</static>')
    parts.append('      <link name="walls_link">')

    total_boxes = 0
    for idx, (x0, y0, x1, y1) in enumerate(ext_rects):
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        sx = x1 - x0
        sy = y1 - y0
        cz = 0.5 * ext_height
        parts.append(
            f'        <collision name="ext_c_{idx}">'
            f'<pose>{cx:.3f} {cy:.3f} {cz:.3f} 0 0 0</pose>'
            f'<geometry><box><size>{sx:.3f} {sy:.3f} {ext_height:.3f}</size></box></geometry>'
            f'</collision>'
        )
        parts.append(
            f'        <visual name="ext_v_{idx}">'
            f'<pose>{cx:.3f} {cy:.3f} {cz:.3f} 0 0 0</pose>'
            f'<geometry><box><size>{sx:.3f} {sy:.3f} {ext_height:.3f}</size></box></geometry>'
            f'<material>'
            f'<ambient>0.38 0.45 0.54 1</ambient>'
            f'<diffuse>0.46 0.54 0.64 1</diffuse>'
            f'<specular>0.15 0.15 0.15 1</specular>'
            f'</material></visual>'
        )
        total_boxes += 1

    for idx, (x0, y0, x1, y1) in enumerate(int_rects):
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        sx = x1 - x0
        sy = y1 - y0
        cz = 0.5 * int_height
        parts.append(
            f'        <collision name="int_c_{idx}">'
            f'<pose>{cx:.3f} {cy:.3f} {cz:.3f} 0 0 0</pose>'
            f'<geometry><box><size>{sx:.3f} {sy:.3f} {int_height:.3f}</size></box></geometry>'
            f'</collision>'
        )
        parts.append(
            f'        <visual name="int_v_{idx}">'
            f'<pose>{cx:.3f} {cy:.3f} {cz:.3f} 0 0 0</pose>'
            f'<geometry><box><size>{sx:.3f} {sy:.3f} {int_height:.3f}</size></box></geometry>'
            f'<material>'
            f'<ambient>0.72 0.66 0.52 1</ambient>'
            f'<diffuse>0.82 0.76 0.60 1</diffuse>'
            f'<specular>0.10 0.10 0.10 1</specular>'
            f'</material></visual>'
        )
        total_boxes += 1

    parts.append('      </link>')
    parts.append('    </model>')

    # 3. Golden BASE_N0 beacon pillar at FIMM Main Entrance
    bx, by = fp.portal_xy
    parts.append('    <model name="base_n0_beacon">')
    parts.append('      <static>true</static>')
    parts.append(f'      <pose>{bx:.3f} {by:.3f} 0.0 0 0 0</pose>')
    parts.append('      <link name="beacon_link">')
    parts.append(
        '        <visual name="base_pad">'
        '<pose>0 0 0.015 0 0 0</pose>'
        '<geometry><cylinder><radius>0.26</radius><length>0.03</length></cylinder></geometry>'
        '<material><ambient>0.95 0.75 0.10 1</ambient><diffuse>0.98 0.80 0.15 1</diffuse>'
        '<emissive>0.55 0.42 0.05 1</emissive></material></visual>'
    )
    parts.append(
        '        <visual name="base_mast">'
        '<pose>0 0 0.30 0 0 0</pose>'
        '<geometry><cylinder><radius>0.035</radius><length>0.60</length></cylinder></geometry>'
        '<material><ambient>0.95 0.80 0.15 1</ambient><diffuse>1.0 0.85 0.20 1</diffuse>'
        '<emissive>0.70 0.55 0.10 1</emissive></material></visual>'
    )
    parts.append(
        '        <visual name="base_orb">'
        '<pose>0 0 0.64 0 0 0</pose>'
        '<geometry><sphere><radius>0.09</radius></sphere></geometry>'
        '<material><ambient>1.0 0.88 0.25 1</ambient><diffuse>1.0 0.90 0.30 1</diffuse>'
        '<emissive>0.95 0.75 0.15 1</emissive></material></visual>'
    )
    parts.append('      </link>')
    parts.append('    </model>')

    return "\n".join(parts), total_boxes


if __name__ == "__main__":
    fp = build_fimm_floorplan()
    sdf_xml, n_boxes = generate_fimm_wall_sdf_snippets(fp)
    print(
        f"FIMM 1:10 Map: {fp.tunnel_map.width_m}m x {fp.tunnel_map.height_m}m "
        f"({fp.tunnel_map.width_cells}x{fp.tunnel_map.height_cells} cells), "
        f"free={fp.tunnel_map.total_free_cells} cells, "
        f"merged_wall_boxes={n_boxes}, portal={fp.portal_xy}"
    )
