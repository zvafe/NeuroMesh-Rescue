"""FIMM 1:10 Scale Gazebo Harmonic + ROS 2 Jazzy + CUDA SNN Swarm Display Demo.

Usage:
  ./gazebo_demo/launch_fimm_demo.sh --robots 12
  ./gazebo_demo/launch_fimm_demo.sh --robots 3 --mode physics
  ./gazebo_demo/launch_fimm_demo.sh --robots 100 --mode swarm
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure workspace root is importable
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gazebo_demo.fimm_map import build_fimm_floorplan
from gazebo_demo.gazebo_visualizer import GazeboHarmonicBridge, HOP_RGB
from gazebo_demo.gpu_swarm_engine import GPUSwarmEngine
from gazebo_demo.khepera_sdf import build_fimm_world_sdf

try:
    import rclpy
    from geometry_msgs.msg import Point, Twist
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy.node import Node
    from std_msgs.msg import ColorRGBA, String
    from visualization_msgs.msg import Marker, MarkerArray

    HAS_ROS2 = True
except ImportError:
    HAS_ROS2 = False


def _quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny, cosy)


class FIMMSwarmROS2Node(Node):  # type: ignore[misc]
    """ROS 2 Jazzy node bridging CUDA SNN swarm state, Gazebo DiffDrive, and RViz2 topics."""

    def __init__(self, engine: GPUSwarmEngine, physics_mode: bool) -> None:
        super().__init__("fimm_neuromesh_snn_demo")
        self.engine = engine
        self.physics_mode = physics_mode

        self.pub_cov = self.create_publisher(OccupancyGrid, "/fimm/coverage_map", 1)
        self.pub_synced = self.create_publisher(OccupancyGrid, "/fimm/base_synced_map", 1)
        self.pub_markers = self.create_publisher(MarkerArray, "/fimm/rf_mesh_markers", 1)
        self.pub_stats = self.create_publisher(String, "/fimm/swarm_stats", 10)

        self.cmd_pubs: dict[str, Any] = {}
        self._odom_subs: list[Any] = []
        self._spawn_poses: dict[str, tuple[float, float, float]] = {
            rid: (engine.robots[rid].x, engine.robots[rid].y, engine.robots[rid].theta)
            for rid in engine.robot_ids
        }
        if self.physics_mode:
            for rid in engine.robot_ids:
                self.cmd_pubs[rid] = self.create_publisher(Twist, f"/{rid}/cmd_vel", 10)
                sub = self.create_subscription(
                    Odometry,
                    f"/{rid}/odom",
                    lambda msg, r=rid: self._on_odom(r, msg),
                    10,
                )
                self._odom_subs.append(sub)

    def _on_odom(self, rid: str, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        local_yaw = _quat_to_yaw(q.x, q.y, q.z, q.w)
        sx, sy, syaw = self._spawn_poses[rid]
        c = math.cos(syaw)
        s = math.sin(syaw)
        wx = sx + c * p.x - s * p.y
        wy = sy + s * p.x + c * p.y
        wyaw = math.atan2(math.sin(syaw + local_yaw), math.cos(syaw + local_yaw))
        self.engine.set_robot_pose_from_gazebo(
            rid,
            wx,
            wy,
            wyaw,
            v.x * math.cos(wyaw),
            v.x * math.sin(wyaw),
        )

    def publish_cmd_vels(self, cmds: dict[str, tuple[float, float]]) -> None:
        if not self.physics_mode:
            return
        for rid, (v, w) in cmds.items():
            t = Twist()
            t.linear.x = float(v)
            t.angular.z = float(w)
            self.cmd_pubs[rid].publish(t)

    def publish_telemetry(self, hz: float) -> None:
        m = self.engine.metrics
        payload = {
            "time_s": round(m.sim_time_s, 2),
            "num_robots": m.num_robots,
            "team_coverage_pct": round(m.team_coverage * 100.0, 2),
            "base_synced_pct": round(m.base_synced_coverage * 100.0, 2),
            "los_links": m.n_los_links,
            "through_wall_links": m.n_through_wall_links,
            "max_hop_to_base": m.max_hop_to_base,
            "peak_hop_observed": m.peak_hop_observed,
            "components": m.num_components,
            "n_exploring": m.n_exploring,
            "n_reporting": m.n_reporting,
            "n_returned": m.n_returned,
            "retreat_rejoin_count": m.retreat_rejoin_count,
            "mean_firing_rate": round(m.mean_firing_rate, 4),
            "gpu_step_ms": round(m.gpu_step_ms, 2),
            "total_step_ms": round(m.total_step_ms, 2),
            "loop_hz": round(hz, 1),
            "through_wall_rf": self.engine.through_wall_rf,
            "map_share": self.engine.map_share,
            "peer_intent": self.engine.use_peer_intent,
        }
        msg = String()
        msg.data = json.dumps(payload)
        self.pub_stats.publish(msg)

    def publish_occupancy_maps(self) -> None:
        now = self.get_clock().now().to_msg()
        H, W = self.engine.H, self.engine.W
        res = self.engine.res
        walls = self.engine.tmap.occupancy > 0

        for pub, free_grid in (
            (self.pub_cov, self.engine.union_free_np > 0),
            (self.pub_synced, self.engine.base_free_np > 0),
        ):
            grid = np.full((H, W), -1, dtype=np.int8)
            grid[free_grid] = 0
            grid[walls] = 100
            og = OccupancyGrid()
            og.header.stamp = now
            og.header.frame_id = "world"
            og.info.resolution = float(res)
            og.info.width = int(W)
            og.info.height = int(H)
            og.data = grid.ravel().tolist()
            pub.publish(og)

    def publish_rviz_markers(self) -> None:
        now = self.get_clock().now().to_msg()
        ma = MarkerArray()

        # LOS links marker
        m_los = Marker()
        m_los.header.stamp = now
        m_los.header.frame_id = "world"
        m_los.ns = "rf_los"
        m_los.id = 0
        m_los.type = Marker.LINE_LIST
        m_los.action = Marker.ADD
        m_los.scale.x = 0.03
        m_los.color = ColorRGBA(r=0.0, g=0.86, b=1.0, a=0.85)

        # Through-Wall links marker
        m_tw = Marker()
        m_tw.header.stamp = now
        m_tw.header.frame_id = "world"
        m_tw.ns = "rf_through_wall"
        m_tw.id = 1
        m_tw.type = Marker.LINE_LIST
        m_tw.action = Marker.ADD
        m_tw.scale.x = 0.045
        m_tw.color = ColorRGBA(r=1.0, g=0.52, b=0.04, a=0.95)

        for lk in self.engine.active_rf_links[:600]:
            p0 = Point(x=float(lk.src_xy[0]), y=float(lk.src_xy[1]), z=0.14)
            p1 = Point(x=float(lk.dst_xy[0]), y=float(lk.dst_xy[1]), z=0.14)
            if lk.is_through_wall:
                pm = Point(x=0.5 * (p0.x + p1.x), y=0.5 * (p0.y + p1.y), z=0.34)
                m_tw.points.extend([p0, pm, pm, p1])
            else:
                m_los.points.extend([p0, p1])

        ma.markers.append(m_los)
        ma.markers.append(m_tw)
        self.pub_markers.publish(ma)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FIMM 1:10 Gazebo Harmonic + ROS 2 + CUDA SNN Swarm Demo")
    p.add_argument("--robots", "-n", type=int, default=12, help="Number of Khepera IV robots (3 to 100)")
    p.add_argument(
        "--mode",
        choices=["auto", "swarm", "physics"],
        default="auto",
        help="'physics' uses Gazebo DiffDrive + ros_gz_bridge (best for N<=12); 'swarm' uses batched GPU kinematics (up to N=100)",
    )
    p.add_argument("--detailed-meshes", action="store_true", help="Force OBJ chassis meshes even in swarm mode")
    p.add_argument("--checkpoint", type=str, default="checkpoints/explore_snn_v03_hybrid.pt")
    p.add_argument("--r-comm", type=float, default=4.2, help="1-hop RF range in 1:10 meters (4.2m = 42m real)")
    p.add_argument("--speed", type=float, default=1.35, help="Max Khepera IV linear speed (m/s)")
    p.add_argument("--sim-rate", type=float, default=30.0, help="Control & Gazebo visualization update rate (Hz)")
    p.add_argument("--sim-speed", type=float, default=1.0, help="Time multiplier in swarm mode (e.g. 1.5x or 2.0x)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-through-wall", action="store_true", help="Disable through-wall RF (strict LOS only)")
    p.add_argument("--no-map-share", action="store_true", help="Ablation: disable map belief sharing")
    p.add_argument("--no-peer-intent", action="store_true", help="Ablation: disable explicit peer goal beacons")
    p.add_argument("--headless", action="store_true", help="Run Gazebo server headless (no GUI)")
    p.add_argument("--max-seconds", type=float, default=0.0, help="Auto-exit after N sim seconds (0 = run forever)")
    p.add_argument("--no-gazebo", action="store_true", help="Run engine + ROS 2 only without launching gz sim")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    n_robots = max(3, min(100, int(args.robots)))
    mode = "swarm" if args.mode == "auto" else args.mode
    detailed = args.detailed_meshes or (mode == "physics") or (n_robots <= 16)

    print("=" * 78)
    print(f"  NeuroMesh FIMM 1:10 Gazebo Harmonic + ROS 2 Jazzy + CUDA SNN Swarm Demo")
    print(f"  Robots: {n_robots} | Mode: {mode.upper()} | Detailed OBJ: {detailed}")
    print(f"  Through-Wall RF: {not args.no_through_wall} | Map Share: {not args.no_map_share} | Peer Intent: {not args.no_peer_intent}")
    print("=" * 78)

    # 1. Build 1:10 FIMM 2D floorplan & CUDA SNN Swarm Engine
    fp = build_fimm_floorplan(resolution_m=0.10)
    engine = GPUSwarmEngine(
        floorplan=fp,
        num_robots=n_robots,
        checkpoint_path=args.checkpoint,
        seed=args.seed,
        r_comm_m=args.r_comm,
        max_speed_mps=args.speed,
        through_wall_rf=not args.no_through_wall,
        map_share=not args.no_map_share,
        use_peer_intent=not args.no_peer_intent,
    )
    print(f"[Engine] Device: {engine.device} | FIMM: {fp.tunnel_map.width_m}m x {fp.tunnel_map.height_m}m | Free cells: {fp.tunnel_map.total_free_cells}")

    # 2. Generate Gazebo Harmonic SDF world file
    world_sdf = build_fimm_world_sdf(
        fp,
        engine.get_spawn_poses(),
        mode=mode,
        detailed_meshes=detailed,
    )
    world_path = Path(tempfile.gettempdir()) / f"fimm_1to10_n{n_robots}_{mode}.sdf"
    world_path.write_text(world_sdf, encoding="utf-8")
    print(f"[World]  Generated SDF: {world_path} ({len(world_sdf)//1024} KB)")

    procs: list[subprocess.Popen[Any]] = []
    stop_flag = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        # 3. Launch Gazebo Harmonic
        if not args.no_gazebo:
            gz_cmd = ["gz", "sim", "-r"]
            if args.headless:
                gz_cmd.append("-s")
            gz_cmd.append(str(world_path))
            env = os.environ.copy()
            env["GZ_SIM_RESOURCE_PATH"] = f"{ROOT / 'gazebo_demo' / 'assets'}:{env.get('GZ_SIM_RESOURCE_PATH', '')}"
            print(f"[Gazebo] Launching: {' '.join(gz_cmd)}")
            procs.append(subprocess.Popen(gz_cmd, env=env))

            # 4. Launch ros_gz_bridge (only bridge what we need!)
            if mode == "physics" and HAS_ROS2:
                bridge_args = ["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"]
                for rid in engine.robot_ids:
                    bridge_args.append(f"/{rid}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist")
                bridge_cmd = ["ros2", "run", "ros_gz_bridge", "parameter_bridge"] + bridge_args
                print(f"[ROS2]   Launching ros_gz_bridge for {n_robots} DiffDrive robots")
                procs.append(subprocess.Popen(bridge_cmd, env=env))

            # Give Gazebo Harmonic a moment to initialize the scene & services
            time.sleep(2.5 if not args.headless else 1.5)

        # 5. Initialize ROS 2 Jazzy node & native Gazebo Harmonic marker/pose bridge
        ros_node: FIMMSwarmROS2Node | None = None
        if HAS_ROS2:
            rclpy.init()
            ros_node = FIMMSwarmROS2Node(engine, physics_mode=(mode == "physics"))
            print("[ROS2]   Node '/fimm_neuromesh_snn_demo' active -> /fimm/{coverage_map,base_synced_map,rf_mesh_markers,swarm_stats}")

        gz_bridge = GazeboHarmonicBridge(world_name="fimm_world")
        if gz_bridge.enabled and not args.no_gazebo:
            if mode == "physics":
                gz_bridge.subscribe_world_poses()
            gz_bridge.draw_static_base_ring(engine)
            print("[Gazebo] Native gz.transport13 3D overlay active (LOS + Through-Wall + Spikes + Coverage)")

        # 6. Real-Time Main Loop
        dt_wall = 1.0 / max(5.0, float(args.sim_rate))
        last_print_t = time.perf_counter()
        last_map_pub_t = time.perf_counter()
        frame_idx = 0
        fps_ema = float(args.sim_rate)

        print("\n[Legend in Gazebo 3D Viewport]")
        print("  - Golden Pillar + Ring : BASE_N0 (FIMM Main Entrance) & 1-hop R_comm")
        print("  - Cyan/Green/Violet    : 1-hop Line-of-Sight RF links (color = hop count from BASE_N0)")
        print("  - Elevated Orange Arcs : 1-hop THROUGH-WALL RF links penetrating FIMM walls!")
        print("  - Teal / Gold / Green  : Exploring / Retreating to Start / Returned Home rings")
        print("  - Magenta Sonar Pings  : Retreating robot pinging a peer & rejoining to help!")
        print("  - Emerald / Teal Floor : Discovered 2D FIMM area (bright teal = synced back to BASE_N0)\n")

        while not stop_flag:
            t_loop = time.perf_counter()

            # Spin ROS 2 callbacks & sync ground-truth Gazebo world poses in physics mode
            if ros_node is not None:
                rclpy.spin_once(ros_node, timeout_sec=0.0)
            if mode == "physics" and not args.no_gazebo:
                gz_bridge.sync_world_poses_to_engine(engine, dt_wall)

            dt_sim = dt_wall * (float(args.sim_speed) if mode == "swarm" else 1.0)
            cmds = engine.tick(dt_sim, kinematic_move=(mode == "swarm"))

            # Push motion to Gazebo
            if mode == "physics" and ros_node is not None:
                ros_node.publish_cmd_vels(cmds)
            elif mode == "swarm" and not args.no_gazebo:
                gz_bridge.push_robot_poses(engine)

            # Update 3D RF/Through-Wall/SNN/Coverage markers directly in Gazebo
            if not args.no_gazebo and not args.headless:
                gz_bridge.update_rf_and_snn_markers(engine)

            # Publish ROS 2 telemetry & occupancy maps
            now = time.perf_counter()
            if ros_node is not None:
                ros_node.publish_telemetry(fps_ema)
                if now - last_map_pub_t >= 0.5:
                    ros_node.publish_occupancy_maps()
                    ros_node.publish_rviz_markers()
                    last_map_pub_t = now

            frame_idx += 1
            elapsed = time.perf_counter() - t_loop
            inst_hz = 1.0 / max(elapsed, dt_wall)
            fps_ema = 0.9 * fps_ema + 0.1 * inst_hz

            if now - last_print_t >= 1.0:
                m = engine.metrics
                print(
                    f"[t={m.sim_time_s:5.1f}s] N={m.num_robots:3d} "
                    f"(Exp={m.n_exploring:2d} Ret={m.n_reporting:2d} Home={m.n_returned:2d} Ping->Help={m.retreat_rejoin_count:2d}) | "
                    f"Cov={m.team_coverage*100:5.1f}% (Sync={m.base_synced_coverage*100:5.1f}%) | "
                    f"LOS={m.n_los_links:3d} TW={m.n_through_wall_links:2d} Hops={m.max_hop_to_base}(pk {m.peak_hop_observed}) | "
                    f"GPU={m.gpu_step_ms:4.2f}ms {fps_ema:4.1f}Hz"
                )
                last_print_t = now

            if args.max_seconds > 0.0 and engine.time_s >= args.max_seconds:
                print(f"[Done] Reached --max-seconds={args.max_seconds:.1f}s")
                break

            # Exit if Gazebo window was closed by user
            if procs and procs[0].poll() is not None:
                print("[Gazebo] Window closed by user — shutting down.")
                break

            sleep_s = dt_wall - (time.perf_counter() - t_loop)
            if sleep_s > 0.0:
                time.sleep(sleep_s)

    finally:
        engine.shutdown()
        if HAS_ROS2 and rclpy.ok():
            rclpy.shutdown()
        for p in procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    p.kill()


if __name__ == "__main__":
    main()
