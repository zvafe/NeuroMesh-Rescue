"""Abstract SwarmBackend contract decoupling SNN/UI from Sim and ROS 2 hardware."""

from __future__ import annotations

from abc import ABC, abstractmethod

from neuromesh.core.types import (
    FaultType,
    OccupancyPatch,
    RobotTelemetry,
    TargetSighting,
)


class SwarmBackend(ABC):
    """Abstract interface implemented by SimBackend and ROS2KheperaAdapter."""

    @abstractmethod
    def get_robot_telemetry(self) -> dict[str, RobotTelemetry]:
        """Return latest local telemetry keyed by robot_id (including portal if present)."""

    @abstractmethod
    def get_local_detections(self) -> dict[str, list[TargetSighting]]:
        """Return confirmed local target sightings keyed by robot_id."""

    @abstractmethod
    def get_local_occupancy_patch(self, robot_id: str) -> OccupancyPatch | None:
        """Return and clear the latest local occupancy delta for robot_id, if any."""

    @abstractmethod
    def send_waypoint_goal(self, robot_id: str, x: float, y: float, role: str) -> None:
        """Assign a high-level waypoint goal and role intent to robot_id."""

    @abstractmethod
    def stop_robot(self, robot_id: str) -> None:
        """Immediately halt robot motion (used by safety reflexes and operator stop)."""

    def step(self, dt: float) -> None:
        """Advance simulation time by dt seconds (no-op for real-time hardware backends)."""
        _ = dt

    def get_active_edges(self) -> list[tuple[str, str, float]]:
        """Return active physical/virtual RF edges as (src_id, dst_id, distance_m)."""
        return []

    def get_comm_range(self) -> float:
        """Return effective RF communication range in meters."""
        return 18.0

    def get_portal_xy(self) -> tuple[float, float]:
        """Return portal (Neuron 0) world coordinates (x, y)."""
        return (0.0, 0.0)

    def inject_fault(
        self,
        robot_id: str,
        fault_type: FaultType,
        temp_delta_c: float = 40.0,
    ) -> None:
        """Inject a fault for interactive testing or evaluation (optional)."""
        _ = (robot_id, fault_type, temp_delta_c)
