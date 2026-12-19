"""Pluggable hooks for future conservatism dial, base-link formation, and swarm recall."""

from __future__ import annotations

from dataclasses import dataclass, field

from neuromesh.core.types import BaseLinkEvent, RobotState


@dataclass(slots=True)
class ConservatismConfig:
    """Hook for future risk/conservatism dial (no SNN input channel yet).

    conservatism = 0.0 -> maximally courageous pure exploration (zero caution penalty).
    conservatism -> 1.0 -> reserved for future base-distance, comms-drop, and battery penalties.
    """

    conservatism: float = 0.0
    max_base_dist_m: float = 120.0
    base_dist_weight: float = 0.05
    disconnected_weight: float = 0.05

    def compute_penalty(
        self,
        dist_from_base_m: float,
        is_connected_to_peer: bool,
        dt_s: float,
    ) -> float:
        """Return non-positive penalty scaled by conservatism; strictly 0.0 when conservatism == 0."""
        c = max(0.0, min(1.0, float(self.conservatism)))
        if c <= 0.0:
            return 0.0
        dist_term = (dist_from_base_m / max(self.max_base_dist_m, 1e-6)) * self.base_dist_weight
        disc_term = 0.0 if is_connected_to_peer else self.disconnected_weight
        return -c * (dist_term + disc_term) * max(0.0, dt_s)


@dataclass
class BaseLinkHook:
    """Placeholder interface for creating a link with base and recalling alive robots home.

    Override these methods when multi-hop base exfiltration and fleet recall are reintroduced.
    """

    events: list[BaseLinkEvent] = field(default_factory=list)
    base_link_established: bool = False
    recall_triggered: bool = False

    def reset(self) -> None:
        self.events.clear()
        self.base_link_established = False
        self.recall_triggered = False

    def on_explore_complete(self, robot: RobotState, timestamp_s: float) -> None:
        """Called when a robot exhausts all reachable frontiers on its local belief map."""
        self.events.append(
            BaseLinkEvent(
                event_type="EXPLORE_COMPLETE",
                robot_id=robot.robot_id,
                timestamp_s=timestamp_s,
                x=robot.x,
                y=robot.y,
                note="0 reachable frontiers left locally; starting retreat/link search",
            )
        )

    def try_establish_base_link(self, robot: RobotState, timestamp_s: float) -> bool:
        """Placeholder hook: attempt to establish a reporting link with base upon return."""
        self.base_link_established = True
        self.events.append(
            BaseLinkEvent(
                event_type="BASE_LINK_HOOK",
                robot_id=robot.robot_id,
                timestamp_s=timestamp_s,
                x=robot.x,
                y=robot.y,
                note="placeholder base-link established on return to start",
            )
        )
        return True

    def recall_all_alive(self, robot_ids: list[str], timestamp_s: float) -> None:
        """Placeholder hook: future broadcast to bring all alive robots back home."""
        if not robot_ids:
            return
        self.recall_triggered = True
        self.events.append(
            BaseLinkEvent(
                event_type="RECALL_ALL_HOOK",
                robot_id=robot_ids[0],
                timestamp_s=timestamp_s,
                x=0.0,
                y=0.0,
                note=f"placeholder recall hook for {len(robot_ids)} alive robots",
            )
        )
