"""Core dataclasses and enums shared across simulation, SNN policy, UI, and ROS 2 adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class RobotHealthState(str, Enum):
    """Operational health state of a swarm node."""

    ALIVE = "ALIVE"
    IMMOBILIZED_RELAY = "IMMOBILIZED_RELAY"
    DEAD = "DEAD"


class RobotRole(str, Enum):
    """High-level role intent selected by the collective SNN or operator."""

    PORTAL = "PORTAL"
    SCOUT = "SCOUT"
    RELAY = "RELAY"
    MULE = "MULE"
    RETREAT = "RETREAT"
    IMMOBILIZED_RELAY = "IMMOBILIZED_RELAY"


class TaskType(str, Enum):
    """Types of swarm mission tasks."""

    EXPLORE_ZONE = "EXPLORE_ZONE"
    VERIFY_CASUALTY = "VERIFY_CASUALTY"
    RELAY_BRIDGE = "RELAY_BRIDGE"
    OPERATOR_HOTSPOT = "OPERATOR_HOTSPOT"


class FaultType(str, Enum):
    """Three-mode confined-space fault taxonomy."""

    THERMAL_BURNOUT = "THERMAL_BURNOUT"
    DEBRIS_IMPACT = "DEBRIS_IMPACT"
    RUBBLE_ROLLOVER = "RUBBLE_ROLLOVER"
    BATTERY_DEPLETED = "BATTERY_DEPLETED"


class PacketType(str, Enum):
    """Sparse spike/packet types exchanged over active RF edges."""

    HEARTBEAT = "HEARTBEAT"
    MAP_PATCH = "MAP_PATCH"
    CASUALTY_REPORT = "CASUALTY_REPORT"
    CASUALTY_ACK = "CASUALTY_ACK"
    THERMAL_DISTRESS = "THERMAL_DISTRESS"
    PEER_LOST = "PEER_LOST"
    SOS_STATIC_RELAY = "SOS_STATIC_RELAY"
    CLAIM = "CLAIM"
    OPERATOR_HOTSPOT = "OPERATOR_HOTSPOT"
    TASK_PRIORITY = "TASK_PRIORITY"
    TASK_RELEASE = "TASK_RELEASE"


@dataclass(slots=True)
class Pose2D:
    """Planar robot pose in world coordinates (meters, radians)."""

    x: float
    y: float
    theta: float = 0.0


@dataclass
class RobotState:
    """Full per-robot runtime state used internally by the simulator backend."""

    robot_id: str
    node_idx: int
    x: float
    y: float
    theta: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    temp_c: float = 25.0
    dT_dt: float = 0.0
    soc: float = 1.0
    health: RobotHealthState = RobotHealthState.ALIVE
    role: RobotRole = RobotRole.SCOUT
    assigned_task_id: str | None = None
    goal_xy: tuple[float, float] | None = None
    hop_dist_to_portal: int = 0
    is_portal: bool = False
    fault_type: FaultType | None = None
    fault_time_s: float | None = None
    distress_rate: float = 0.0
    unexfil_casualties: int = 0
    local_frontier_count: int = 0
    operator_bias: float = 0.0
    last_heartbeat_t: float = 0.0
    distance_traveled_m: float = 0.0
    packets_forwarded: int = 0
    is_charging: bool = False

    @property
    def is_mobile(self) -> bool:
        return not self.is_portal and self.health == RobotHealthState.ALIVE

    @property
    def is_radio_active(self) -> bool:
        return self.is_portal or self.health in (
            RobotHealthState.ALIVE,
            RobotHealthState.IMMOBILIZED_RELAY,
        )

    @property
    def speed(self) -> float:
        return float(np.hypot(self.vx, self.vy))

    def to_telemetry(self, timestamp_s: float) -> RobotTelemetry:
        """Project internal state onto the strict local telemetry contract."""
        return RobotTelemetry(
            robot_id=self.robot_id,
            node_idx=self.node_idx,
            x=self.x,
            y=self.y,
            theta=self.theta,
            vx=self.vx,
            vy=self.vy,
            temp_c=self.temp_c,
            dT_dt=self.dT_dt,
            soc=self.soc,
            health=self.health,
            role=self.role,
            assigned_task_id=self.assigned_task_id,
            hop_dist_to_portal=self.hop_dist_to_portal,
            is_portal=self.is_portal,
            is_mobile=self.is_mobile,
            distress_rate=self.distress_rate,
            unexfil_casualties=self.unexfil_casualties,
            timestamp_s=timestamp_s,
        )


@dataclass(slots=True)
class RobotTelemetry:
    """Strictly local telemetry exposed by SwarmBackend (Sim <-> ROS 2 boundary)."""

    robot_id: str
    node_idx: int
    x: float
    y: float
    theta: float
    vx: float
    vy: float
    temp_c: float
    dT_dt: float
    soc: float
    health: RobotHealthState
    role: RobotRole
    assigned_task_id: str | None
    hop_dist_to_portal: int
    is_portal: bool
    is_mobile: bool
    distress_rate: float
    unexfil_casualties: int
    timestamp_s: float


@dataclass(slots=True)
class TargetSighting:
    """A casualty/target detected by a robot's local sensor FOV."""

    casualty_id: str
    x: float
    y: float
    confidence: float
    dwell_s: float
    detected_by: str
    timestamp_s: float


@dataclass
class OccupancyPatch:
    """Sparse occupancy grid delta emitted by a robot's local sensor."""

    robot_id: str
    resolution_m: float
    grid_shape: tuple[int, int]
    indices_y: np.ndarray
    indices_x: np.ndarray
    values: np.ndarray
    timestamp_s: float

    def __len__(self) -> int:
        return int(self.values.shape[0])


@dataclass
class Task:
    """A swarm task node known locally or injected by the portal operator."""

    task_id: str
    task_type: TaskType
    x: float
    y: float
    priority_bias: float = 0.0
    operator_current: float = 0.0
    created_at: float = 0.0
    source: str = "swarm"
    assigned_to: str | None = None
    completed: bool = False
    orphaned: bool = False
    lease_seq: int = 0
    lease_ttl_s: float = 0.0
    state: str = "UNASSIGNED"  # UNASSIGNED | CLAIMED | COMPLETED | ORPHANED


@dataclass(slots=True)
class SpikePacket:
    """Lightweight spike/control message routed hop-by-hop across RF edges."""

    packet_id: int
    packet_type: PacketType
    src_id: str
    hop_from_id: str
    dst_id: str | None
    timestamp_s: float
    ttl: int = 12
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SynapseEdge:
    """Dynamic plastic synaptic link between two neighbor neurons."""

    src_id: str
    dst_id: str
    weight: float = 1.0
    liveness: float = 1.0
    distance_m: float = 0.0
    last_active_t: float = 0.0
    delivered_count: int = 0


@dataclass(slots=True)
class FaultEvent:
    """Recorded fault transition event for evaluation and X-Ray logs."""

    timestamp_s: float
    robot_id: str
    fault_type: FaultType
    new_health: RobotHealthState
    x: float
    y: float
    temp_c: float


@dataclass(slots=True)
class GroundTruthCasualty:
    """Ground-truth casualty used ONLY by simulator physics, oracle teacher, and evaluator."""

    casualty_id: str
    x: float
    y: float
    discovered_by: str | None = None
    discovered_at: float | None = None
    exfiltrated: bool = False
    exfiltrated_at: float | None = None
