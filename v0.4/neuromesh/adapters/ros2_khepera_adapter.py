"""ROS 2 Jazzy adapter for 3x K-Team Khepera IV robots with per-robot local SNN thinking runtime.

IMPORTANT: `rclpy` is strictly lazy-imported inside `ROS2KheperaAdapter.__init__` when `mock=False`
so the entire research simulator, trainer, evaluator, and dashboard run without ROS 2 installed.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from neuromesh.core.backend_interface import SwarmBackend
from neuromesh.core.snn_cell import (
    EDGE_FEAT_DIM,
    NODE_FEAT_DIM,
    ROLE_ORDER,
)
from neuromesh.core.types import (
    FaultType,
    OccupancyPatch,
    RobotHealthState,
    RobotRole,
    RobotTelemetry,
    TargetSighting,
)


class KheperaLocalBrain:
    """Autonomous per-robot 'thinking program' deployed independently on each Khepera IV.

    Maintains ONLY that robot's own persistent membranes (u1, u2) and runs ONNX Runtime
    (preferred for lightweight edge CPU execution) or pure PyTorch fallback strictly on
    local somatic telemetry + 1-hop neighbors inside the virtual RF gate (R_comm = 1.2 m).
    """

    def __init__(
        self,
        robot_id: str,
        onnx_path: str | Path | None = None,
        hidden_dim: int = 64,
    ) -> None:
        self.robot_id = robot_id
        self.hidden_dim = int(hidden_dim)
        self.u1 = np.zeros((1, self.hidden_dim), dtype=np.float32)
        self.u2 = np.zeros((1, self.hidden_dim), dtype=np.float32)
        self._ort_sess = None
        self._pt_model = None

        if onnx_path is not None and Path(onnx_path).exists():
            import onnxruntime as ort

            self._ort_sess = ort.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )
        else:
            import torch

            from neuromesh.core.snn_cell import NeuroMeshSNNCell

            self._pt_model = NeuroMeshSNNCell(hidden_dim=self.hidden_dim)
            self._pt_model.eval()
            self._torch = torch

    def think_step(
        self,
        self_telemetry: RobotTelemetry,
        neighbor_telemetry: list[tuple[RobotTelemetry, float, float, float]],
        arena_width_m: float = 5.0,
        arena_height_m: float = 5.0,
        r_comm_m: float = 1.2,
        dt: float = 0.1,
    ) -> tuple[RobotRole, np.ndarray, float]:
        """Run one decentralized thinking step for THIS Khepera IV robot alone.

        Args:
            self_telemetry: Own pose, battery, temperature, role, hop distance.
            neighbor_telemetry: List of (nbr_tel, dist_m, w_ij, L_ij) strictly inside R_comm.
        Returns:
            (selected_role, logits_4, mean_firing_rate)
        """
        # Safety reflex override for immobilized / overheating physical Khepera
        if self_telemetry.health == RobotHealthState.IMMOBILIZED_RELAY:
            return RobotRole.IMMOBILIZED_RELAY, np.zeros(4, dtype=np.float32), 0.0
        if self_telemetry.temp_c >= 80.0:
            return RobotRole.RETREAT, np.array([-1.0, -1.0, -1.0, 5.0], dtype=np.float32), 0.0

        n_nodes = 1 + len(neighbor_telemetry)
        x = np.zeros((n_nodes, NODE_FEAT_DIM), dtype=np.float32)
        u1_in = np.zeros((n_nodes, self.hidden_dim), dtype=np.float32)
        u2_in = np.zeros((n_nodes, self.hidden_dim), dtype=np.float32)
        u1_in[0] = self.u1[0]
        u2_in[0] = self.u2[0]

        def _encode(t: RobotTelemetry) -> np.ndarray:
            hop_norm = 1.0 if t.hop_dist_to_portal >= 999 else min(1.0, t.hop_dist_to_portal / 10.0)
            return np.array(
                [
                    t.x / max(arena_width_m, 1e-6),
                    t.y / max(arena_height_m, 1e-6),
                    math.sin(t.theta),
                    math.cos(t.theta),
                    (t.temp_c - 24.0) / 71.0,
                    float(np.clip(t.dT_dt / 10.0, -1.0, 1.0)),
                    t.soc,
                    1.0 if t.is_mobile else 0.0,
                    min(1.0, t.unexfil_casualties / 5.0),
                    hop_norm,
                    0.5,
                    0.0,
                ],
                dtype=np.float32,
            )

        x[0] = _encode(self_telemetry)
        src_list: list[int] = []
        dst_list: list[int] = []
        e_list: list[tuple[float, float, float, float, float, float]] = []

        for idx, (nbr, dist_m, w_ij, l_ij) in enumerate(neighbor_telemetry, start=1):
            x[idx] = _encode(nbr)
            hop_n = 1.0 if nbr.hop_dist_to_portal >= 999 else min(1.0, nbr.hop_dist_to_portal / 10.0)
            # Neighbor idx -> self (node 0)
            src_list.append(idx)
            dst_list.append(0)
            e_list.append((dist_m / max(r_comm_m, 1e-6), w_ij / 3.0, l_ij, nbr.distress_rate, hop_n, 1.0 if nbr.is_mobile else 0.0))

        if not src_list:
            src_list, dst_list = [0], [0]
            e_list = [(0.0, 1.0 / 3.0, 1.0, 0.0, 0.0, 0.0)]

        edge_index = np.array([src_list, dst_list], dtype=np.int64)
        edge_attr = np.array(e_list, dtype=np.float32)
        dt_arr = np.array(dt, dtype=np.float32)

        if self._ort_sess is not None:
            logits, u1_out, u2_out, fr = self._ort_sess.run(
                None,
                {
                    "x": x,
                    "edge_index": edge_index,
                    "edge_attr": edge_attr,
                    "u1_in": u1_in,
                    "u2_in": u2_in,
                    "dt": dt_arr,
                },
            )
        else:
            t = self._torch
            with t.no_grad():
                l_t, u1_t, u2_t, fr_t = self._pt_model(
                    t.from_numpy(x),
                    t.from_numpy(edge_index),
                    t.from_numpy(edge_attr),
                    t.from_numpy(u1_in),
                    t.from_numpy(u2_in),
                    t.from_numpy(dt_arr),
                )
            logits = l_t.numpy()
            u1_out = u1_t.numpy()
            u2_out = u2_t.numpy()
            fr = fr_t.numpy()

        # Persist ONLY this robot's own membrane state
        self.u1[0] = u1_out[0]
        self.u2[0] = u2_out[0]
        self_logits = logits[0]
        role = ROLE_ORDER[int(np.argmax(self_logits))]
        return role, self_logits, float(np.mean(fr[0]))


class ROS2KheperaAdapter(SwarmBackend):
    """SwarmBackend bridging NeuroMesh to 3x physical Khepera IVs via ROS 2 Jazzy topics."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        mock: bool = True,
        onnx_path: str | Path | None = None,
    ) -> None:
        self.mock = bool(mock)
        if config_path is None:
            config_path = Path(__file__).resolve().parent.parent.parent / "configs" / "lab_khepera_3robot.yaml"
        with Path(config_path).open("r", encoding="utf-8") as f:
            self.config: dict[str, Any] = yaml.safe_load(f)

        self.r_comm_m = float(self.config.get("comm", {}).get("r_comm_m", 1.2))
        self.portal_xy = tuple(self.config.get("map", {}).get("portal_xy", [0.5, 2.5]))
        self.robot_names: list[str] = list(
            self.config.get("robot", {}).get("names", ["khepera_1", "khepera_2", "khepera_3"])
        )
        self.topic_templates: dict[str, str] = dict(self.config.get("ros2", {}).get("topics", {}))

        self._telemetry: dict[str, RobotTelemetry] = {}
        self._detections: dict[str, list[TargetSighting]] = {name: [] for name in self.robot_names}
        self._last_cmd: dict[str, dict[str, Any]] = {}
        self._node = None

        # Instantiate independent onboard thinking programs per Khepera IV
        self.brains: dict[str, KheperaLocalBrain] = {
            name: KheperaLocalBrain(name, onnx_path=onnx_path) for name in self.robot_names
        }

        if self.mock:
            self._init_mock_robots()
        else:
            self._init_ros2_node()

    def _init_mock_robots(self) -> None:
        """Seed 3 virtual Khepera IV robots forming a 1.2m multi-hop chain inside 5x5m lab."""
        positions = [(0.8, 2.5), (1.8, 2.5), (2.8, 2.5)]
        for idx, (name, (x, y)) in enumerate(zip(self.robot_names, positions), start=1):
            self._telemetry[name] = RobotTelemetry(
                robot_id=name,
                node_idx=idx,
                x=x,
                y=y,
                theta=0.0,
                vx=0.0,
                vy=0.0,
                temp_c=24.0,
                dT_dt=0.0,
                soc=0.95,
                health=RobotHealthState.ALIVE,
                role=RobotRole.SCOUT if idx == 3 else RobotRole.RELAY,
                assigned_task_id=None,
                hop_dist_to_portal=idx,
                is_portal=False,
                is_mobile=True,
                distress_rate=0.0,
                unexfil_casualties=0,
                timestamp_s=0.0,
            )

    def _init_ros2_node(self) -> None:
        """Lazy-import rclpy and bind to exact khepera4-ros2-stack ROS 2 Jazzy topics."""
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.node import Node
        from sensor_msgs.msg import BatteryState
        from std_msgs.msg import Bool

        if not rclpy.ok():
            rclpy.init()

        node = Node("neuromesh_khepera_adapter")
        self._node = node
        self._goal_pubs = {}

        for name in self.robot_names:
            odom_topic = self.topic_templates.get("odom", "/{robot}/odom").format(robot=name)
            bat_topic = self.topic_templates.get("battery", "/{robot}/battery_state").format(robot=name)
            node.create_subscription(Odometry, odom_topic, lambda msg, r=name: self._on_odom(r, msg), 10)
            node.create_subscription(BatteryState, bat_topic, lambda msg, r=name: self._on_battery(r, msg), 10)
        node.create_subscription(
            Bool,
            self.topic_templates.get("turned_over", "/khepera4/turned_over"),
            lambda msg: self._on_turned_over(self.robot_names[0], msg),
            10,
        )

    def _on_odom(self, robot_id: str, msg: Any) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        theta = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        old = self._telemetry.get(robot_id)
        if old is not None:
            self._telemetry[robot_id] = replace(old, x=float(p.x), y=float(p.y), theta=theta)

    def _on_battery(self, robot_id: str, msg: Any) -> None:
        old = self._telemetry.get(robot_id)
        if old is not None:
            soc = float(getattr(msg, "percentage", old.soc))
            self._telemetry[robot_id] = replace(old, soc=soc)

    def _on_turned_over(self, robot_id: str, msg: Any) -> None:
        if getattr(msg, "data", False):
            self.inject_fault(robot_id, FaultType.RUBBLE_ROLLOVER)

    # ------------------------------------------------------------------
    # SwarmBackend interface
    # ------------------------------------------------------------------

    def get_robot_telemetry(self) -> dict[str, RobotTelemetry]:
        return dict(self._telemetry)

    def get_local_detections(self) -> dict[str, list[TargetSighting]]:
        return {k: list(v) for k, v in self._detections.items()}

    def get_local_occupancy_patch(self, robot_id: str) -> OccupancyPatch | None:
        _ = robot_id
        return None

    def send_waypoint_goal(self, robot_id: str, x: float, y: float, role: str) -> None:
        self._last_cmd[robot_id] = {"type": "goal", "x": float(x), "y": float(y), "role": role}

    def stop_robot(self, robot_id: str) -> None:
        self._last_cmd[robot_id] = {"type": "stop"}

    def get_comm_range(self) -> float:
        return self.r_comm_m

    def get_portal_xy(self) -> tuple[float, float]:
        return (float(self.portal_xy[0]), float(self.portal_xy[1]))

    def get_active_edges(self) -> list[tuple[str, str, float]]:
        """Apply virtual RF range gate (R_comm = 1.2 m) across the 3 physical Kheperas."""
        names = list(self._telemetry.keys())
        edges: list[tuple[str, str, float]] = []
        for i in range(len(names)):
            a = self._telemetry[names[i]]
            if a.health == RobotHealthState.DEAD:
                continue
            for j in range(i + 1, len(names)):
                b = self._telemetry[names[j]]
                if b.health == RobotHealthState.DEAD:
                    continue
                d = math.hypot(b.x - a.x, b.y - a.y)
                if d <= self.r_comm_m:
                    edges.append((a.robot_id, b.robot_id, d))
        return edges

    def inject_fault(
        self,
        robot_id: str,
        fault_type: FaultType,
        temp_delta_c: float = 40.0,
    ) -> None:
        _ = temp_delta_c
        old = self._telemetry.get(robot_id)
        if old is None:
            return
        if fault_type == FaultType.RUBBLE_ROLLOVER:
            new_health = RobotHealthState.IMMOBILIZED_RELAY
            new_role = RobotRole.IMMOBILIZED_RELAY
            mobile = False
        else:
            new_health = RobotHealthState.DEAD
            new_role = old.role
            mobile = False
        self._telemetry[robot_id] = replace(
            old, health=new_health, role=new_role, is_mobile=mobile
        )

    def run_local_brain_cycle(self, dt: float = 0.1) -> dict[str, tuple[RobotRole, float]]:
        """Execute each Khepera IV's independent local thinking program over 1-hop RF edges."""
        edges = self.get_active_edges()
        nbr_map: dict[str, list[tuple[RobotTelemetry, float, float, float]]] = {
            r: [] for r in self._telemetry
        }
        for a, b, d in edges:
            nbr_map[a].append((self._telemetry[b], d, 1.0, 1.0))
            nbr_map[b].append((self._telemetry[a], d, 1.0, 1.0))

        outputs: dict[str, tuple[RobotRole, float]] = {}
        for rid, brain in self.brains.items():
            tel = self._telemetry[rid]
            if tel.health == RobotHealthState.DEAD:
                continue
            role, _logits, fr = brain.think_step(
                tel,
                nbr_map[rid],
                arena_width_m=float(self.config["map"]["width_m"]),
                arena_height_m=float(self.config["map"]["height_m"]),
                r_comm_m=self.r_comm_m,
                dt=dt,
            )
            outputs[rid] = (role, fr)
        return outputs

    def topic_manifest(self) -> dict[str, str]:
        """Return concrete resolved ROS 2 topic names for verification."""
        resolved: dict[str, str] = {}
        for name in self.robot_names:
            for key in ("odom", "battery", "goal_pose", "cmd_vel"):
                tmpl = self.topic_templates.get(key, f"/{{robot}}/{key}")
                resolved[f"{name}.{key}"] = tmpl.format(robot=name)
        resolved["turned_over"] = self.topic_templates.get("turned_over", "/khepera4/turned_over")
        resolved["target_detection"] = self.topic_templates.get("target_detection", "/target/detection")
        return resolved
