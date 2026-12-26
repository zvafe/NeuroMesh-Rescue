"""ROS 2 Jazzy adapter for 3x K-Team Khepera IV robots with true distributed multi-hop SNN.

Each robot runs ONLY its own local CT-LIF node update using persistent local membranes
(u1, u2) and 83-byte bit-packed binary spike packets (s1, s2) exchanged with 1-hop RF
neighbors over `/neuromesh/spikes`.

Wire format (exact 83 B):
  - Header (6 B): 2B magic ("NM") + 2B seq (uint16) + 2B CRC16 (uint16)
  - Neighbor ID (1 B): uint8 node index
  - Edge metadata (12 B): 6 x float16 (d_norm, w_norm, liveness, distress_rate, hop_norm, is_mobile)
  - L1 bit-packed spikes (32 B): 4 substeps x 64 ch x 1 bit
  - L2 bit-packed spikes (32 B): 4 substeps x 64 ch x 1 bit

IMPORTANT: `rclpy` is strictly lazy-imported inside `ROS2KheperaAdapter.__init__` when `mock=False`
so the entire research simulator, trainer, evaluator, and dashboard run without ROS 2 installed.
"""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from neuromesh.core.backend_interface import SwarmBackend
from neuromesh.core.mesh_plasticity import MeshNetwork, PlasticityConfig
from neuromesh.core.snn_cell import (
    EDGE_FEAT_DIM,
    NODE_FEAT_DIM,
    ROLE_ORDER,
    NeuroMeshSNNCell,
)
from neuromesh.core.types import (
    FaultType,
    OccupancyPatch,
    RobotHealthState,
    RobotRole,
    RobotState,
    RobotTelemetry,
    TargetSighting,
)
from neuromesh.sim.local_controller import LocalBeliefMap

SPIKE_PACKET_MAGIC = b"NM"
SPIKE_HEADER_FMT = "<2sHHB"  # 2B magic + 2B seq + 2B crc16 + 1B nbr_id = 7B
SPIKE_EDGE_FMT = "<6e"       # 6 x float16 = 12B  (7 + 12 = 19B framing)
SPIKE_PAYLOAD_BYTES = 64     # 2 layers * 4 substeps * 64 ch / 8 bits = 64B
SPIKE_PACKET_BYTES = 19 + SPIKE_PAYLOAD_BYTES  # exact 83 B


def _crc16(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFF


def pack_spikes_bits(spikes: np.ndarray) -> bytes:
    """Bit-pack [K_sub=4, H=64] binary spikes into exactly 32 bytes."""
    arr = (np.asarray(spikes) >= 0.5).astype(np.uint8).reshape(4, 64)
    return np.packbits(arr, axis=1).tobytes()


def unpack_spikes_bits(buf: bytes) -> np.ndarray:
    """Unpack 32 bytes back into [K_sub=4, H=64] float32 binary spikes."""
    if len(buf) != 32:
        raise ValueError(f"Expected 32 bytes of bit-packed spikes, got {len(buf)}")
    raw = np.frombuffer(buf, dtype=np.uint8)
    bits = np.unpackbits(raw).reshape(4, 64).astype(np.float32)
    return bits


def encode_spike_packet(
    neighbor_id_byte: int,
    seq: int,
    edge_attr: tuple[float, float, float, float, float, float] | np.ndarray,
    s1_trace: np.ndarray,
    s2_trace: np.ndarray,
) -> bytes:
    """Encode 1-hop spike exchange payload into an exact 83-byte framed packet."""
    nid_b = int(neighbor_id_byte) & 0xFF
    seq_u16 = int(seq) & 0xFFFF
    e_vals = [float(v) for v in edge_attr]
    if len(e_vals) != EDGE_FEAT_DIM:
        raise ValueError(f"Expected {EDGE_FEAT_DIM} edge_attr floats, got {len(e_vals)}")
    edge_bytes = struct.pack(SPIKE_EDGE_FMT, *e_vals)
    s1_bytes = pack_spikes_bits(s1_trace)
    s2_bytes = pack_spikes_bits(s2_trace)
    body = struct.pack("<B", nid_b) + edge_bytes + s1_bytes + s2_bytes
    crc_input = SPIKE_PACKET_MAGIC + struct.pack("<H", seq_u16) + body
    crc = _crc16(crc_input)
    header = struct.pack(SPIKE_HEADER_FMT, SPIKE_PACKET_MAGIC, seq_u16, crc, nid_b)
    pkt = header + edge_bytes + s1_bytes + s2_bytes
    assert len(pkt) == SPIKE_PACKET_BYTES, f"Spike packet must be 83 B, got {len(pkt)}"
    return pkt


def decode_spike_packet(raw: bytes) -> dict[str, Any]:
    """Decode and CRC-verify an 83-byte spike exchange packet."""
    if len(raw) != SPIKE_PACKET_BYTES:
        raise ValueError(f"Expected {SPIKE_PACKET_BYTES}-byte spike packet, got {len(raw)}")
    magic, seq, crc, nid_b = struct.unpack(SPIKE_HEADER_FMT, raw[:7])
    if magic != SPIKE_PACKET_MAGIC:
        raise ValueError(f"Invalid spike packet magic: {magic!r}")
    body = raw[6:]
    crc_input = magic + struct.pack("<H", seq) + body
    if _crc16(crc_input) != crc:
        raise ValueError("Spike packet CRC16 mismatch")
    edge_attr = np.array(struct.unpack(SPIKE_EDGE_FMT, raw[7:19]), dtype=np.float32)
    s1_trace = unpack_spikes_bits(raw[19:51])
    s2_trace = unpack_spikes_bits(raw[51:83])
    return {
        "neighbor_id_byte": int(nid_b),
        "seq": int(seq),
        "edge_attr": edge_attr,
        "s1_trace": s1_trace,
        "s2_trace": s2_trace,
    }


def _load_snn_weights_from_onnx(model: NeuroMeshSNNCell, onnx_path: Path) -> bool:
    """Populate a local NeuroMeshSNNCell directly from ONNX graph initializers."""
    try:
        import onnx
        from onnx import numpy_helper
    except ImportError:
        return False
    m = onnx.load(str(onnx_path))
    sd = model.state_dict()
    loaded = 0
    for init in m.graph.initializer:
        if init.name in sd:
            arr = numpy_helper.to_array(init).astype(np.float32)
            t = torch.from_numpy(arr.copy())
            if t.shape == sd[init.name].shape:
                sd[init.name] = t
                loaded += 1
    if loaded > 0:
        model.load_state_dict(sd, strict=False)
        return True
    return False


class KheperaLocalBrain:
    """Autonomous per-robot distributed SNN node runtime for a Khepera IV.

    Executes ONLY this robot's own local CT-LIF update (`u1_self`, `u2_self`) using
    persistent local membranes and bit-packed 83-byte binary spike traces received from
    1-hop RF neighbors — achieving exact mathematical equivalence with the centralized
    multi-hop community SNN (up to 1-tick pipeline delay across hops).
    """

    def __init__(
        self,
        robot_id: str,
        onnx_path: str | Path | None = None,
        ckpt_path: str | Path | None = None,
        hidden_dim: int = 64,
        node_id_byte: int = 0,
    ) -> None:
        self.robot_id = robot_id
        self.hidden_dim = int(hidden_dim)
        self.node_id_byte = int(node_id_byte) & 0xFF
        self.u1 = np.zeros((1, self.hidden_dim), dtype=np.float32)
        self.u2 = np.zeros((1, self.hidden_dim), dtype=np.float32)
        self.last_s1 = np.zeros((4, self.hidden_dim), dtype=np.float32)
        self.last_s2 = np.zeros((4, self.hidden_dim), dtype=np.float32)
        self._seq = 0
        self._ort_sess = None

        self._pt_model = NeuroMeshSNNCell(hidden_dim=self.hidden_dim)
        if ckpt_path is not None and Path(ckpt_path).exists():
            self._pt_model.load_state_dict(
                torch.load(ckpt_path, map_location="cpu", weights_only=True)
            )
        elif onnx_path is not None and Path(onnx_path).exists():
            _load_snn_weights_from_onnx(self._pt_model, Path(onnx_path))
            import onnxruntime as ort

            self._ort_sess = ort.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )
        self._pt_model.eval()

    def reset_state(self) -> None:
        self.u1.fill(0.0)
        self.u2.fill(0.0)
        self.last_s1.fill(0.0)
        self.last_s2.fill(0.0)
        self._seq = 0

    def _encode_self(
        self,
        t: RobotTelemetry,
        arena_width_m: float,
        arena_height_m: float,
        frontiers_count: float = 0.0,
        op_bias: float = 0.0,
        temp_ambient_c: float = 24.0,
        temp_lethal_c: float = 95.0,
    ) -> np.ndarray:
        hop_norm = 1.0 if t.hop_dist_to_portal >= 999 else min(1.0, t.hop_dist_to_portal / 10.0)
        t_denom = max(temp_lethal_c - temp_ambient_c, 1e-6)
        return np.array(
            [
                t.x / max(arena_width_m, 1e-6),
                t.y / max(arena_height_m, 1e-6),
                math.sin(t.theta),
                math.cos(t.theta),
                (t.temp_c - temp_ambient_c) / t_denom,
                float(np.clip(t.dT_dt / 10.0, -1.0, 1.0)),
                t.soc,
                1.0 if t.is_mobile else 0.0,
                min(1.0, t.unexfil_casualties / 5.0),
                hop_norm,
                min(1.0, max(0.0, float(frontiers_count)) / 80.0),
                float(np.clip(float(op_bias) / 5.0, -1.0, 1.0)),
            ],
            dtype=np.float32,
        )

    def _local_gine_agg(
        self,
        conv: Any,
        s_self: torch.Tensor,
        nbr_spikes: list[torch.Tensor],
        nbr_edges: list[torch.Tensor],
    ) -> torch.Tensor:
        """Exact single-node PureGINEConv update using only local self + 1-hop neighbor spikes."""
        if nbr_spikes:
            src_stack = torch.stack(nbr_spikes, dim=0)      # [deg, H]
            edge_stack = torch.stack(nbr_edges, dim=0)      # [deg, edge_dim]
            edge_emb = conv.edge_proj(edge_stack)           # [deg, H]
            agg = F.relu(src_stack + edge_emb).sum(dim=0)   # [H]
        else:
            # Isolated node keeps the same dummy self-loop convention as build_local_graph_tensors
            dummy_e = torch.tensor([[0.0, 1.0, 1.0, 0.0, 0.0, 0.0]], dtype=s_self.dtype)
            edge_emb = conv.edge_proj(dummy_e)
            agg = F.relu(s_self.unsqueeze(0) + edge_emb).sum(dim=0)
        return conv.mlp((1.0 + conv.eps) * s_self + agg)

    def pack_outgoing_spike_packet(
        self,
        edge_attr: tuple[float, float, float, float, float, float] | np.ndarray,
    ) -> bytes:
        """Pack this node's latest 4-substep binary (s1, s2) spikes into an 83 B wire frame."""
        self._seq = (self._seq + 1) & 0xFFFF
        return encode_spike_packet(
            neighbor_id_byte=self.node_id_byte,
            seq=self._seq,
            edge_attr=edge_attr,
            s1_trace=self.last_s1,
            s2_trace=self.last_s2,
        )

    def think_step_distributed(
        self,
        self_telemetry: RobotTelemetry,
        neighbor_packets: list[bytes],
        arena_width_m: float = 5.0,
        arena_height_m: float = 5.0,
        dt: float = 0.1,
        frontiers_count: float = 0.0,
        op_bias: float = 0.0,
        temp_ambient_c: float = 24.0,
        temp_lethal_c: float = 95.0,
    ) -> tuple[RobotRole, np.ndarray, float, np.ndarray, np.ndarray]:
        """Run one exact local-node CT-LIF step using decoded 83 B neighbor spike packets."""
        if self_telemetry.health == RobotHealthState.IMMOBILIZED_RELAY:
            z_s = np.zeros((4, self.hidden_dim), dtype=np.float32)
            self.last_s1 = z_s
            self.last_s2 = z_s.copy()
            return RobotRole.IMMOBILIZED_RELAY, np.zeros(4, dtype=np.float32), 0.0, z_s, z_s.copy()
        if self_telemetry.temp_c >= 80.0:
            z_s = np.zeros((4, self.hidden_dim), dtype=np.float32)
            return (
                RobotRole.RETREAT,
                np.array([-1.0, -1.0, -1.0, 5.0], dtype=np.float32),
                0.0,
                z_s,
                z_s.copy(),
            )

        decoded = [decode_spike_packet(p) for p in neighbor_packets]
        x_np = self._encode_self(
            self_telemetry,
            arena_width_m=arena_width_m,
            arena_height_m=arena_height_m,
            frontiers_count=frontiers_count,
            op_bias=op_bias,
            temp_ambient_c=temp_ambient_c,
            temp_lethal_c=temp_lethal_c,
        )

        m = self._pt_model
        with torch.no_grad():
            decay = math.exp(-float(dt) / m.tau_m)
            u1 = torch.from_numpy(self.u1[0].copy()) * decay
            u2 = torch.from_numpy(self.u2[0].copy()) * decay
            x_enc = m.encoder(torch.from_numpy(x_np))
            nbr_edges = [torch.from_numpy(d["edge_attr"]) for d in decoded]

            s1_list: list[torch.Tensor] = []
            s2_list: list[torch.Tensor] = []
            s2_prev = torch.zeros_like(u2)

            for k in range(m.num_substeps):
                # Layer 1 integrates previous-substep L2 feedback from self + 1-hop neighbors
                if k == 0:
                    nbr_s2_k = [torch.zeros_like(u2) for _ in decoded]
                else:
                    nbr_s2_k = [torch.from_numpy(d["s2_trace"][k - 1]) for d in decoded]
                h1 = self._local_gine_agg(m.gine1, s2_prev, nbr_s2_k, nbr_edges)
                u1 = m.beta * u1 + x_enc + h1
                s1 = (u1 >= m.threshold).to(u1.dtype)
                u1 = u1 - m.threshold * s1

                # Layer 2 integrates current-substep L1 spikes from self + 1-hop neighbors
                nbr_s1_k = [torch.from_numpy(d["s1_trace"][k]) for d in decoded]
                h2 = self._local_gine_agg(m.gine2, s1, nbr_s1_k, nbr_edges)
                u2 = m.beta * u2 + x_enc + h2
                s2 = (u2 >= m.threshold).to(u2.dtype)
                u2 = u2 - m.threshold * s2

                s2_prev = s2
                s1_list.append(s1)
                s2_list.append(s2)

            s1_stack = torch.stack(s1_list, dim=0)
            s2_stack = torch.stack(s2_list, dim=0)
            fr_l1 = s1_stack.mean(dim=0)
            fr_l2 = s2_stack.mean(dim=0)
            logits = m.role_head(fr_l2)

            self.u1[0] = u1.numpy()
            self.u2[0] = u2.numpy()
            self.last_s1 = s1_stack.numpy()
            self.last_s2 = s2_stack.numpy()
            logits_np = logits.numpy()
            fr_tot = float(0.5 * (fr_l1.mean().item() + fr_l2.mean().item()))

        role = ROLE_ORDER[int(np.argmax(logits_np))]
        return role, logits_np, fr_tot, self.last_s1.copy(), self.last_s2.copy()

    def think_step(
        self,
        self_telemetry: RobotTelemetry,
        neighbor_telemetry: list[tuple[RobotTelemetry, float, float, float]],
        arena_width_m: float = 5.0,
        arena_height_m: float = 5.0,
        r_comm_m: float = 1.2,
        dt: float = 0.1,
        neighbor_packets: list[bytes] | None = None,
        frontiers_count: float = 0.0,
        op_bias: float = 0.0,
    ) -> tuple[RobotRole, np.ndarray, float]:
        """Run one distributed thinking step for this Khepera IV alone.

        If `neighbor_packets` (83 B frames) are supplied, uses them directly.
        Otherwise encodes zero-spike fallback frames with the supplied edge metadata
        so legacy single-node callers still run the exact single-node update.
        """
        if neighbor_packets is None:
            neighbor_packets = []
            z = np.zeros((4, self.hidden_dim), dtype=np.float32)
            for idx, (nbr, dist_m, w_ij, l_ij) in enumerate(neighbor_telemetry, start=1):
                hop_n = 1.0 if nbr.hop_dist_to_portal >= 999 else min(1.0, nbr.hop_dist_to_portal / 10.0)
                e = (
                    dist_m / max(r_comm_m, 1e-6),
                    w_ij / 3.0,
                    l_ij,
                    nbr.distress_rate,
                    hop_n,
                    1.0 if nbr.is_mobile else 0.0,
                )
                neighbor_packets.append(encode_spike_packet(idx, 0, e, z, z))
        role, logits_np, fr_tot, _s1, _s2 = self.think_step_distributed(
            self_telemetry=self_telemetry,
            neighbor_packets=neighbor_packets,
            arena_width_m=arena_width_m,
            arena_height_m=arena_height_m,
            dt=dt,
            frontiers_count=frontiers_count,
            op_bias=op_bias,
        )
        return role, logits_np, fr_tot


class ROS2KheperaAdapter(SwarmBackend):
    """SwarmBackend bridging NeuroMesh to 3x physical Khepera IVs via ROS 2 Jazzy topics."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        mock: bool = True,
        onnx_path: str | Path | None = None,
        ckpt_path: str | Path | None = None,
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
        self.arena_w = float(self.config["map"]["width_m"])
        self.arena_h = float(self.config["map"]["height_m"])
        self.resolution_m = float(self.config["map"].get("resolution_m", 0.25))

        self._telemetry: dict[str, RobotTelemetry] = {}
        self._detections: dict[str, list[TargetSighting]] = {name: [] for name in self.robot_names}
        self._last_cmd: dict[str, dict[str, Any]] = {}
        self._node = None
        self._goal_pubs: dict[str, Any] = {}
        self._cmd_vel_pubs: dict[str, Any] = {}
        self._spike_pub: Any = None
        self._time_s = 0.0
        self._rx_spike_packets: dict[str, dict[str, bytes]] = {n: {} for n in self.robot_names}

        # Live MeshNetwork for real w_ij, l_ij, hop distances, and gossiped op_bias
        pcfg = PlasticityConfig.from_config(self.config)
        self.mesh = MeshNetwork(config=pcfg, portal_id="portal")

        # Per-robot local occupancy belief maps (for real frontier counts instead of hardcoded 0.5)
        gh = int(round(self.arena_h / self.resolution_m))
        gw = int(round(self.arena_w / self.resolution_m))
        self._belief_maps: dict[str, LocalBeliefMap] = {
            name: LocalBeliefMap(gh, gw, self.resolution_m) for name in self.robot_names
        }

        # Independent distributed onboard SNN node runtimes per Khepera IV
        self.brains: dict[str, KheperaLocalBrain] = {
            name: KheperaLocalBrain(
                name, onnx_path=onnx_path, ckpt_path=ckpt_path, node_id_byte=idx
            )
            for idx, name in enumerate(self.robot_names, start=1)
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
            # Mark a small local free patch around spawn so initial frontier count is non-degenerate
            bmap = self._belief_maps[name]
            cx = int(math.floor(x / self.resolution_m))
            cy = int(math.floor(y / self.resolution_m))
            ys, xs = np.meshgrid(
                np.arange(max(1, cy - 1), min(bmap.height_cells - 1, cy + 2)),
                np.arange(max(1, cx - 1), min(bmap.width_cells - 1, cx + 2)),
                indexing="ij",
            )
            bmap.update_cells(
                ys.ravel().astype(np.int16),
                xs.ravel().astype(np.int16),
                np.empty(0, dtype=np.int16),
                np.empty(0, dtype=np.int16),
            )

    def _init_ros2_node(self) -> None:
        """Lazy-import rclpy and bind to khepera4-ros2-stack + /neuromesh/spikes ROS 2 Jazzy topics."""
        import rclpy
        from geometry_msgs.msg import PoseStamped, Twist
        from nav_msgs.msg import Odometry
        from rclpy.node import Node
        from sensor_msgs.msg import BatteryState
        from std_msgs.msg import Bool, UInt8MultiArray

        if not rclpy.ok():
            rclpy.init()

        node = Node("neuromesh_khepera_adapter")
        self._node = node
        self._goal_pubs = {}
        self._cmd_vel_pubs = {}

        for name in self.robot_names:
            odom_topic = self.topic_templates.get("odom", "/{robot}/odom").format(robot=name)
            bat_topic = self.topic_templates.get("battery", "/{robot}/battery_state").format(robot=name)
            goal_topic = self.topic_templates.get("goal_pose", "/{robot}/goal_pose").format(robot=name)
            cmd_topic = self.topic_templates.get("cmd_vel", "/{robot}/cmd_vel").format(robot=name)
            flip_topic = self.topic_templates.get("turned_over_ns", "/{robot}/turned_over").format(robot=name)

            node.create_subscription(Odometry, odom_topic, lambda msg, r=name: self._on_odom(r, msg), 10)
            node.create_subscription(BatteryState, bat_topic, lambda msg, r=name: self._on_battery(r, msg), 10)
            node.create_subscription(Bool, flip_topic, lambda msg, r=name: self._on_turned_over(r, msg), 10)
            self._goal_pubs[name] = node.create_publisher(PoseStamped, goal_topic, 10)
            self._cmd_vel_pubs[name] = node.create_publisher(Twist, cmd_topic, 10)

        spike_topic = self.topic_templates.get("spikes", "/neuromesh/spikes")
        self._spike_pub = node.create_publisher(UInt8MultiArray, spike_topic, 10)
        node.create_subscription(UInt8MultiArray, spike_topic, self._on_spike_packet, 50)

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

    def _on_spike_packet(self, msg: Any) -> None:
        raw = bytes(msg.data)
        if len(raw) != SPIKE_PACKET_BYTES:
            return
        try:
            decoded = decode_spike_packet(raw)
        except ValueError:
            return
        src_byte = decoded["neighbor_id_byte"]
        src_name = next((n for n, b in self.brains.items() if b.node_id_byte == src_byte), None)
        if src_name is None:
            return
        for dst_name in self.robot_names:
            if dst_name != src_name:
                self._rx_spike_packets.setdefault(dst_name, {})[src_name] = raw

    def _to_robot_states(self) -> dict[str, RobotState]:
        states: dict[str, RobotState] = {
            "portal": RobotState(
                robot_id="portal",
                node_idx=0,
                x=float(self.portal_xy[0]),
                y=float(self.portal_xy[1]),
                is_portal=True,
                health=RobotHealthState.ALIVE,
                role=RobotRole.PORTAL,
            )
        }
        for rid, t in self._telemetry.items():
            states[rid] = RobotState(
                robot_id=rid,
                node_idx=t.node_idx,
                x=t.x,
                y=t.y,
                theta=t.theta,
                vx=t.vx,
                vy=t.vy,
                temp_c=t.temp_c,
                dT_dt=t.dT_dt,
                soc=t.soc,
                health=t.health,
                role=t.role,
                hop_dist_to_portal=t.hop_dist_to_portal,
                is_portal=False,
                distress_rate=t.distress_rate,
                unexfil_casualties=t.unexfil_casualties,
            )
        return states

    # ------------------------------------------------------------------
    # SwarmBackend interface
    # ------------------------------------------------------------------

    def get_robot_telemetry(self) -> dict[str, RobotTelemetry]:
        return dict(self._telemetry)

    def get_local_detections(self) -> dict[str, list[TargetSighting]]:
        return {k: list(v) for k, v in self._detections.items()}

    def get_local_occupancy_patch(self, robot_id: str) -> OccupancyPatch | None:
        bmap = self._belief_maps.get(robot_id)
        if bmap is None:
            return None
        return bmap.flush_patch(robot_id, self._time_s)

    def send_waypoint_goal(self, robot_id: str, x: float, y: float, role: str) -> None:
        self._last_cmd[robot_id] = {"type": "goal", "x": float(x), "y": float(y), "role": role}
        if not self.mock and robot_id in self._goal_pubs:
            from geometry_msgs.msg import PoseStamped

            msg = PoseStamped()
            msg.header.frame_id = "map"
            msg.pose.position.x = float(x)
            msg.pose.position.y = float(y)
            msg.pose.orientation.w = 1.0
            self._goal_pubs[robot_id].publish(msg)

    def stop_robot(self, robot_id: str) -> None:
        self._last_cmd[robot_id] = {"type": "stop"}
        if not self.mock and robot_id in self._cmd_vel_pubs:
            from geometry_msgs.msg import Twist

            self._cmd_vel_pubs[robot_id].publish(Twist())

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
            self.mesh.handle_rollover_fault(robot_id, self._time_s)
        else:
            new_health = RobotHealthState.DEAD
            new_role = old.role
            mobile = False
            self.mesh.release_all_task_leases(robot_id, timestamp_s=self._time_s, broadcast=False)
        self._telemetry[robot_id] = replace(
            old, health=new_health, role=new_role, is_mobile=mobile
        )

    def run_local_brain_cycle(self, dt: float = 0.1) -> dict[str, tuple[RobotRole, float]]:
        """Execute each Khepera IV's distributed local SNN using live w_ij/l_ij & 83 B spike frames."""
        self._time_s += float(dt)
        phys_edges = self.get_active_edges()
        states = self._to_robot_states()
        self.mesh.update_topology_and_heartbeats(phys_edges, states, timestamp_s=self._time_s, dt=dt)
        self.mesh.update_stigmergic_weights(states, dt)

        # Build live 1-hop 83-byte spike packets using REAL MeshNetwork edge weights & liveness
        nbr_packets: dict[str, list[bytes]] = {r: [] for r in self._telemetry}
        for edge in self.mesh.edges.values():
            if edge.liveness < self.mesh.config.theta_dead:
                continue
            a, b = edge.src_id, edge.dst_id
            if a not in self.brains or b not in self.brains:
                continue
            d_norm = edge.distance_m / max(self.r_comm_m, 1e-6)
            w_norm = edge.weight / max(self.mesh.config.w_max, 1e-6)
            ta, tb = self._telemetry[a], self._telemetry[b]
            hop_a = 1.0 if ta.hop_dist_to_portal >= 999 else min(1.0, ta.hop_dist_to_portal / 10.0)
            hop_b = 1.0 if tb.hop_dist_to_portal >= 999 else min(1.0, tb.hop_dist_to_portal / 10.0)
            e_a2b = (d_norm, w_norm, edge.liveness, ta.distress_rate, hop_a, 1.0 if ta.is_mobile else 0.0)
            e_b2a = (d_norm, w_norm, edge.liveness, tb.distress_rate, hop_b, 1.0 if tb.is_mobile else 0.0)
            pkt_a2b = self.brains[a].pack_outgoing_spike_packet(e_a2b)
            pkt_b2a = self.brains[b].pack_outgoing_spike_packet(e_b2a)
            nbr_packets[b].append(pkt_a2b)
            nbr_packets[a].append(pkt_b2a)
            if not self.mock and self._spike_pub is not None:
                from std_msgs.msg import UInt8MultiArray

                for raw in (pkt_a2b, pkt_b2a):
                    m = UInt8MultiArray()
                    m.data = list(raw)
                    self._spike_pub.publish(m)

        outputs: dict[str, tuple[RobotRole, float]] = {}
        for rid, brain in self.brains.items():
            tel = self._telemetry[rid]
            if tel.health == RobotHealthState.DEAD:
                continue
            frontiers = float(self._belief_maps[rid].count_frontiers_near(tel.x, tel.y, radius_m=2.0))
            known_tasks = self.mesh.node_known_tasks.get(rid, {})
            op_bias = max(
                (t.operator_current + t.priority_bias for t in known_tasks.values()),
                default=0.0,
            )
            role, _logits, fr, _s1, _s2 = brain.think_step_distributed(
                tel,
                nbr_packets[rid],
                arena_width_m=self.arena_w,
                arena_height_m=self.arena_h,
                dt=dt,
                frontiers_count=frontiers,
                op_bias=op_bias,
            )
            self._telemetry[rid] = replace(tel, role=role)
            outputs[rid] = (role, fr)
        return outputs

    def topic_manifest(self) -> dict[str, str]:
        """Return concrete resolved ROS 2 topic names for verification."""
        resolved: dict[str, str] = {}
        for name in self.robot_names:
            for key in ("odom", "battery", "goal_pose", "cmd_vel"):
                tmpl = self.topic_templates.get(key, f"/{{robot}}/{key}")
                resolved[f"{name}.{key}"] = tmpl.format(robot=name)
            flip_tmpl = self.topic_templates.get("turned_over_ns", "/{robot}/turned_over")
            resolved[f"{name}.turned_over"] = flip_tmpl.format(robot=name)
        resolved["spikes"] = self.topic_templates.get("spikes", "/neuromesh/spikes")
        resolved["turned_over"] = self.topic_templates.get("turned_over", "/khepera4/turned_over")
        resolved["target_detection"] = self.topic_templates.get("target_detection", "/target/detection")
        return resolved
