"""Real-time Gazebo Harmonic 3D visualizer & batched pose updater via gz.transport13.

Renders directly inside the Gazebo Harmonic viewport at 30+ FPS (even for N=100):
  - Batched Pose_V updates for up to 100 Khepera IVs in 1 single IPC call
  - 1-hop LOS RF links (hop-colored LINE_LISTs)
  - 1-hop Through-Wall RF links (elevated amber/orange arcs + wall-crossing markers)
  - Live SNN LIF spike-rate halos around robots
  - Discovered 2D floor coverage (single batched TRIANGLE_LIST: emerald=team, bright teal=base-synced)
  - BASE_N0 1-hop R_comm golden range ring
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from gazebo_demo.gpu_swarm_engine import GPUSwarmEngine, RFLinkInfo

try:
    import gz.msgs10.boolean_pb2 as gz_bool
    import gz.msgs10.marker_pb2 as gz_marker
    import gz.msgs10.pose_v_pb2 as gz_pose_v
    import gz.transport13 as gz_transport

    HAS_GZ_TRANSPORT = True
except ImportError:
    HAS_GZ_TRANSPORT = False


# Hop-rank RGB colors for 1-hop LOS links
HOP_RGB: dict[int, tuple[float, float, float]] = {
    0: (0.45, 0.65, 0.92),  # Disconnected local mesh (soft blue)
    1: (0.00, 0.86, 1.00),  # 1-hop from BASE_N0 (cyan)
    2: (0.18, 0.94, 0.48),  # 2-hop (emerald)
    3: (0.70, 0.36, 1.00),  # 3-hop (violet)
    4: (1.00, 0.32, 0.60),  # 4+ hops (magenta)
}


def _set_material(m: "gz_marker.Marker", r: float, g: float, b: float, a: float = 1.0) -> None:
    m.material.ambient.r = r
    m.material.ambient.g = g
    m.material.ambient.b = b
    m.material.ambient.a = a
    m.material.diffuse.r = r
    m.material.diffuse.g = g
    m.material.diffuse.b = b
    m.material.diffuse.a = a
    m.material.emissive.r = r * 0.85
    m.material.emissive.g = g * 0.85
    m.material.emissive.b = b * 0.85
    m.material.emissive.a = a


def _add_pt(m: "gz_marker.Marker", x: float, y: float, z: float) -> None:
    p = m.point.add()
    p.x = float(x)
    p.y = float(y)
    p.z = float(z)


class GazeboHarmonicBridge:
    """Native gz.transport13 bridge for batched poses & 3D RF/SNN/coverage markers."""

    def __init__(self, world_name: str = "fimm_world") -> None:
        self.world_name = world_name
        self.enabled = HAS_GZ_TRANSPORT
        self._node = gz_transport.Node() if HAS_GZ_TRANSPORT else None
        self._pose_service = f"/world/{world_name}/set_pose_vector"
        self._marker_topic = "/marker"
        self._marker_pub = (
            self._node.advertise(self._marker_topic, gz_marker.Marker)
            if (HAS_GZ_TRANSPORT and self._node is not None)
            else None
        )
        self._world_poses: dict[str, tuple[float, float, float]] = {}
        self._static_drawn = False
        self._frame_count = 0

    def subscribe_world_poses(self) -> None:
        """Subscribe to exact world-frame Gazebo poses (eliminates wheel-odom drift in physics mode)."""
        if not self.enabled or self._node is None:
            return

        def _on_pose_v(msg: "gz_pose_v.Pose_V") -> None:
            for p in msg.pose:
                if p.name.startswith("khepera_"):
                    q = p.orientation
                    yaw = math.atan2(
                        2.0 * (q.w * q.z + q.x * q.y),
                        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
                    )
                    self._world_poses[p.name] = (float(p.position.x), float(p.position.y), float(yaw))

        self._node.subscribe(gz_pose_v.Pose_V, f"/world/{self.world_name}/dynamic_pose/info", _on_pose_v)

    def sync_world_poses_to_engine(self, engine: GPUSwarmEngine, dt: float) -> None:
        """Apply latest ground-truth Gazebo world poses into GPUSwarmEngine (physics mode)."""
        if not self._world_poses:
            return
        inv_dt = 1.0 / max(dt, 1e-3)
        for rid, (wx, wy, wyaw) in list(self._world_poses.items()):
            r = engine.robots.get(rid)
            if r is not None:
                vx = (wx - r.x) * inv_dt
                vy = (wy - r.y) * inv_dt
                engine.set_robot_pose_from_gazebo(rid, wx, wy, wyaw, vx, vy)

    def push_robot_poses(self, engine: GPUSwarmEngine) -> bool:
        """Update all N robot poses in Gazebo Harmonic in ONE batched protobuf call."""
        if not self.enabled or self._node is None:
            return False
        req = gz_pose_v.Pose_V()
        for rid in engine.robot_ids:
            r = engine.robots[rid]
            p = req.pose.add()
            p.name = rid
            p.position.x = float(r.x)
            p.position.y = float(r.y)
            p.position.z = 0.005
            half_yaw = 0.5 * float(r.theta)
            p.orientation.w = math.cos(half_yaw)
            p.orientation.x = 0.0
            p.orientation.y = 0.0
            p.orientation.z = math.sin(half_yaw)

        ok, _rep = self._node.request(
            self._pose_service, req, gz_pose_v.Pose_V, gz_bool.Boolean, 40
        )
        return bool(ok)

    def _send_marker(self, m: "gz_marker.Marker") -> None:
        if not self.enabled or self._marker_pub is None:
            return
        self._marker_pub.publish(m)

    def _delete_marker(self, ns: str, mid: int) -> None:
        if not self.enabled or self._marker_pub is None:
            return
        m = gz_marker.Marker()
        m.ns = ns
        m.id = mid
        m.action = gz_marker.Marker.DELETE_MARKER
        self._marker_pub.publish(m)

    def draw_static_base_ring(self, engine: GPUSwarmEngine) -> None:
        """Draw golden 1-hop R_comm ring around BASE_N0 at FIMM Main Entrance."""
        if not self.enabled:
            return
        px, py = engine.tmap.portal_xy
        rc = engine.r_comm_m
        m = gz_marker.Marker()
        m.ns = "fimm_base"
        m.id = 1
        m.action = gz_marker.Marker.ADD_MODIFY
        m.type = gz_marker.Marker.LINE_STRIP
        _set_material(m, 0.98, 0.80, 0.12, 0.85)
        segs = 64
        for i in range(segs + 1):
            ang = 2.0 * math.pi * i / segs
            _add_pt(m, px + rc * math.cos(ang), py + rc * math.sin(ang), 0.03)
        self._send_marker(m)
        self._static_drawn = True

    def update_rf_and_snn_markers(self, engine: GPUSwarmEngine) -> None:
        """Render 1-hop LOS links, 1-hop Through-Wall arcs, SNN spike halos, and floor coverage."""
        if not self.enabled:
            return
        self._frame_count += 1
        if not self._static_drawn:
            self.draw_static_base_ring(engine)

        # 1) Partition active 1-hop links into LOS (by hop rank) and Through-Wall
        los_by_hop: dict[int, list[RFLinkInfo]] = {0: [], 1: [], 2: [], 3: [], 4: []}
        tw_links: list[RFLinkInfo] = []

        # Cap visual clutter at high N (keep shortest/strongest links so topology stays crystal clear)
        links = engine.active_rf_links
        if len(links) > 650:
            links = sorted(links, key=lambda e: (-int(e.is_through_wall), e.dist_m))[:650]

        for lk in links:
            if lk.is_through_wall:
                tw_links.append(lk)
            else:
                bucket = min(4, max(0, lk.hop_rank))
                los_by_hop[bucket].append(lk)

        # Draw LOS links grouped by hop rank (only 5 markers total!)
        for hop, group in los_by_hop.items():
            if not group:
                self._delete_marker("rf_los", hop)
                continue
            m = gz_marker.Marker()
            m.ns = "rf_los"
            m.id = hop
            m.action = gz_marker.Marker.ADD_MODIFY
            m.type = gz_marker.Marker.LINE_LIST
            r, g, b = HOP_RGB[hop]
            _set_material(m, r, g, b, 0.90)
            z_line = 0.14 + 0.015 * hop
            for lk in group:
                _add_pt(m, lk.src_xy[0], lk.src_xy[1], z_line)
                _add_pt(m, lk.dst_xy[0], lk.dst_xy[1], z_line)
            self._send_marker(m)

        # 2) Draw 1-hop Through-Wall RF links as elevated glowing Amber/Orange arcs over walls!
        if tw_links:
            m_tw = gz_marker.Marker()
            m_tw.ns = "rf_through_wall"
            m_tw.id = 1
            m_tw.action = gz_marker.Marker.ADD_MODIFY
            m_tw.type = gz_marker.Marker.LINE_LIST
            _set_material(m_tw, 1.0, 0.52, 0.04, 0.95)

            m_pts = gz_marker.Marker()
            m_pts.ns = "rf_through_wall"
            m_pts.id = 2
            m_pts.action = gz_marker.Marker.ADD_MODIFY
            m_pts.type = gz_marker.Marker.POINTS
            _set_material(m_pts, 1.0, 0.78, 0.10, 1.0)

            for lk in tw_links[:250]:
                x0, y0 = lk.src_xy
                x1, y1 = lk.dst_xy
                xm = 0.5 * (x0 + x1)
                ym = 0.5 * (y0 + y1)
                # 2-segment elevated arch clearing interior walls (z=0.34m at apex)
                _add_pt(m_tw, x0, y0, 0.12)
                _add_pt(m_tw, xm, ym, 0.34)
                _add_pt(m_tw, xm, ym, 0.34)
                _add_pt(m_tw, x1, y1, 0.12)
                _add_pt(m_pts, xm, ym, 0.35)
            self._send_marker(m_tw)
            self._send_marker(m_pts)
        else:
            self._delete_marker("rf_through_wall", 1)
            self._delete_marker("rf_through_wall", 2)

        # 3) Mode-colored SNN spike rings: Teal=Exploring, Gold=Retreating, Green=Returned Home
        from neuromesh.core.types import RobotMode

        segs = 10
        pulse = 1.0 + 0.15 * math.sin(engine.time_s * 7.0)
        mode_groups: dict[int, tuple[tuple[float, float, float], list[tuple[float, float, float]]]] = {
            1: ((0.10, 0.96, 0.82), []),  # EXPLORING / RELAY -> Teal
            2: ((1.00, 0.82, 0.12), []),  # REPORTING (retreating to start) -> Gold
            3: ((0.22, 0.92, 0.36), []),  # RETURNED (parked at start) -> Green
        }
        for i, rid in enumerate(engine.robot_ids):
            r = engine.robots[rid]
            fr = float(engine.last_firing_rates[i])
            if r.mode == RobotMode.REPORTING:
                rad = (0.12 + 0.08 * fr) * pulse
                mode_groups[2][1].append((r.x, r.y, rad))
            elif r.mode == RobotMode.RETURNED:
                mode_groups[3][1].append((r.x, r.y, 0.10))
            else:
                rad = (0.09 + 0.14 * fr) * pulse
                mode_groups[1][1].append((r.x, r.y, rad))

        for mid, (rgb, items) in mode_groups.items():
            if not items:
                self._delete_marker("snn_spikes", mid)
                continue
            m_spk = gz_marker.Marker()
            m_spk.ns = "snn_spikes"
            m_spk.id = mid
            m_spk.action = gz_marker.Marker.ADD_MODIFY
            m_spk.type = gz_marker.Marker.LINE_LIST
            _set_material(m_spk, rgb[0], rgb[1], rgb[2], 0.90)
            for rx, ry, rad in items:
                for s in range(segs):
                    a0 = 2.0 * math.pi * s / segs
                    a1 = 2.0 * math.pi * (s + 1) / segs
                    _add_pt(m_spk, rx + rad * math.cos(a0), ry + rad * math.sin(a0), 0.04)
                    _add_pt(m_spk, rx + rad * math.cos(a1), ry + rad * math.sin(a1), 0.04)
            self._send_marker(m_spk)

        # 4) Active "Retreat Ping -> Help" flash beams & expanding rings
        if engine.active_help_pings:
            m_ping = gz_marker.Marker()
            m_ping.ns = "help_pings"
            m_ping.id = 1
            m_ping.action = gz_marker.Marker.ADD_MODIFY
            m_ping.type = gz_marker.Marker.LINE_LIST
            _set_material(m_ping, 1.0, 0.25, 0.95, 1.0)
            for ev in engine.active_help_pings:
                age = max(0.0, engine.time_s - ev.created_t)
                hx, hy = ev.helper_xy
                px, py = ev.peer_xy
                # Elevated ping beam between helper and peer
                _add_pt(m_ping, hx, hy, 0.18)
                _add_pt(m_ping, 0.5 * (hx + px), 0.5 * (hy + py), 0.42)
                _add_pt(m_ping, 0.5 * (hx + px), 0.5 * (hy + py), 0.42)
                _add_pt(m_ping, px, py, 0.18)
                # Expanding sonar ring around helper
                ring_r = 0.16 + 0.55 * min(1.0, age / 1.5)
                for s in range(12):
                    a0 = 2.0 * math.pi * s / 12
                    a1 = 2.0 * math.pi * (s + 1) / 12
                    _add_pt(m_ping, hx + ring_r * math.cos(a0), hy + ring_r * math.sin(a0), 0.12)
                    _add_pt(m_ping, hx + ring_r * math.cos(a1), hy + ring_r * math.sin(a1), 0.12)
            self._send_marker(m_ping)
        else:
            self._delete_marker("help_pings", 1)

        # 5) Discovered 2D floor coverage (update every 3 frames for max efficiency)
        if self._frame_count % 3 == 1:
            self._update_coverage_floor(engine)

    def _update_coverage_floor(self, engine: GPUSwarmEngine) -> None:
        """Render discovered FIMM floor cells in 2 batched TRIANGLE_LIST markers."""
        # Downsample 2x2 (0.20 m tiles) for ultra-fast GPU rendering
        res2 = engine.res * 2.0
        uf = engine.union_free_np[::2, ::2] > 0
        bf = engine.base_free_np[::2, ::2] > 0

        team_only = uf & (~bf)
        base_synced = bf

        for mid, mask, rgb, z_h in (
            (1, team_only, (0.14, 0.42, 0.34), 0.008),
            (2, base_synced, (0.12, 0.62, 0.54), 0.010),
        ):
            ys, xs = np.where(mask)
            if ys.size == 0:
                self._delete_marker("fimm_cov", mid)
                continue
            m = gz_marker.Marker()
            m.ns = "fimm_cov"
            m.id = mid
            m.action = gz_marker.Marker.ADD_MODIFY
            m.type = gz_marker.Marker.TRIANGLE_LIST
            _set_material(m, rgb[0], rgb[1], rgb[2], 0.85)
            # Emit 2 triangles per discovered 0.20m tile
            for gy, gx in zip(ys, xs):
                x0 = float(gx) * res2
                y0 = float(gy) * res2
                x1 = x0 + res2
                y1 = y0 + res2
                _add_pt(m, x0, y0, z_h)
                _add_pt(m, x1, y0, z_h)
                _add_pt(m, x1, y1, z_h)
                _add_pt(m, x0, y0, z_h)
                _add_pt(m, x1, y1, z_h)
                _add_pt(m, x0, y1, z_h)
            self._send_marker(m)
