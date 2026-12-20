"""Core dataclasses and enums for v0.2 multi-hop relay & cooperative exploration."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class RobotMode(str, Enum):
    """High-level decentralized exploration and relay lifecycle state."""

    EXPLORING = "EXPLORING"
    RELAY = "RELAY"
    REPORTING = "REPORTING"
    RETURNED = "RETURNED"


@dataclass(slots=True)
class FrontierCandidate:
    """A candidate action extracted strictly from a robot's local belief map & mesh view.

    Represents either an exploration frontier cluster (is_relay=False) or a dynamic
    multi-hop relay-bridge waypoint (is_relay=True).
    """

    x: float
    y: float
    size: int
    dist_m: float
    min_peer_goal_dist_m: float = 1e6
    min_peer_pos_dist_m: float = 1e6
    is_relay: bool = False
    relay_gain: float = 0.0


@dataclass
class RobotState:
    """Runtime state for a single autonomous robot in the exploration simulator."""

    robot_id: str
    node_idx: int
    x: float
    y: float
    start_x: float
    start_y: float
    theta: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    mode: RobotMode = RobotMode.EXPLORING
    goal_xy: tuple[float, float] | None = None
    distance_traveled_m: float = 0.0
    reported: bool = False
    rejoin_count: int = 0
    local_frontier_count: int = 0
    local_coverage: float = 0.0
    cells_scanned_total: int = 0
    hop_to_base: int = 999
    is_bridge_node: bool = False
    component_id: int = -1
    messages_relayed: int = 0
    relay_time_s: float = 0.0
    trail: list[tuple[float, float]] = field(default_factory=list)

    @property
    def speed(self) -> float:
        return float(np.hypot(self.vx, self.vy))

    @property
    def is_exploring(self) -> bool:
        return self.mode == RobotMode.EXPLORING

    @property
    def is_relay(self) -> bool:
        return self.mode == RobotMode.RELAY

    @property
    def is_reporting(self) -> bool:
        return self.mode == RobotMode.REPORTING

    @property
    def is_returned(self) -> bool:
        return self.mode == RobotMode.RETURNED

    @property
    def is_connected_to_base(self) -> bool:
        return self.hop_to_base < 999


@dataclass
class OccupancyPatch:
    """Sparse occupancy grid delta exchanged over multi-hop RF connected components."""

    robot_id: str
    resolution_m: float
    grid_shape: tuple[int, int]
    indices_y: np.ndarray
    indices_x: np.ndarray
    values: np.ndarray
    timestamp_s: float

    def __len__(self) -> int:
        return int(self.values.shape[0])


@dataclass(slots=True)
class SynapseEdge:
    """Active 1-hop RF communication link between two nodes (robot or base anchor)."""

    src_id: str
    dst_id: str
    liveness: float = 1.0
    distance_m: float = 0.0
    last_active_t: float = 0.0
    hop_rank: int = 1


@dataclass(slots=True)
class BaseLinkEvent:
    """Event emitted by BaseLinkHook placeholders when a robot completes/reports."""

    event_type: str
    robot_id: str
    timestamp_s: float
    x: float
    y: float
    note: str = ""
