"""Pure-Python SwarmBackend simulator for N=3..40 micro-UGVs in confined-space topologies."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from neuromesh.core.backend_interface import SwarmBackend
from neuromesh.core.types import (
    FaultEvent,
    FaultType,
    GroundTruthCasualty,
    OccupancyPatch,
    RobotHealthState,
    RobotRole,
    RobotState,
    RobotTelemetry,
    TargetSighting,
)
from neuromesh.sim.hazards import HazardField
from neuromesh.sim.local_controller import LocalBeliefMap, LocalController
from neuromesh.sim.tunnel_map import TunnelMap


class SimBackend(SwarmBackend):
    """Pure-Python tunnel swarm simulator implementing the SwarmBackend contract."""

    def __init__(
        self,
        config: dict[str, Any],
        num_robots: int | None = None,
        seed: int = 1000,
        mesh: Any = None,
    ) -> None:
        self.config = config
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.mesh = mesh

        self.tunnel_map = TunnelMap.from_config(config, rng=self.rng)
        self.hazard_field = HazardField.from_config(config, self.tunnel_map, self.rng)

        comm_cfg = config.get("comm", {})
        self.r_comm_m = float(comm_cfg.get("r_comm_m", 18.0))
        self.require_los = bool(comm_cfg.get("require_los", True))

        sensor_cfg = config.get("sensor", {})
        self.fov_range_m = float(sensor_cfg.get("fov_range_m", 6.0))
        self.fov_deg = float(sensor_cfg.get("fov_deg", 110.0))
        self.num_rays = int(sensor_cfg.get("num_rays", 19))
        self.casualty_detect_dwell_s = float(sensor_cfg.get("casualty_detect_dwell_s", 1.0))

        robot_cfg = config.get("robot", {})
        self.num_robots = int(num_robots if num_robots is not None else robot_cfg.get("default_count", 20))
        self.max_speed_mps = float(robot_cfg.get("max_speed_mps", 2.0))
        self.battery_drain_per_s = float(robot_cfg.get("battery_drain_per_s", 0.0005))
        self.battery_drain_per_m = float(robot_cfg.get("battery_drain_per_m", 0.0008))
        self.battery_drain_scale = float(robot_cfg.get("battery_drain_scale", 1.0))
        self.charging_rate_per_s = float(robot_cfg.get("charging_rate_per_s", 0.025))
        self.charging_radius_m = float(robot_cfg.get("charging_radius_m", 6.0))
        self.waypoint_reach_m = float(robot_cfg.get("waypoint_reach_m", 0.75))

        mission_cfg = config.get("mission", {})
        self.horizon_s = float(mission_cfg.get("horizon_s", 240.0))
        self.default_dt_s = float(mission_cfg.get("dt_s", 0.1))

        self.time_s = 0.0
        self.step_count = 0
        self.portal_id = "portal"

        # Internal state (strictly isolated from decentralized policy reads)
        self.robots: dict[str, RobotState] = {}
        self.controllers: dict[str, LocalController] = {}
        self.fault_events: list[FaultEvent] = []
        self._ground_truth_casualties: dict[str, GroundTruthCasualty] = {}

        # Portal Neuron 0 belief map (updated ONLY via multi-hop packets in M1+)
        self.portal_belief_map = LocalBeliefMap(
            height_cells=self.tunnel_map.height_cells,
            width_cells=self.tunnel_map.width_cells,
            resolution_m=self.tunnel_map.resolution_m,
        )
        self.portal_casualties: dict[str, TargetSighting] = {}

        self._init_portal_and_robots()
        self._init_ground_truth_casualties()

        # Sensor update throttle (optional optimization: update FOV every step or N steps)
        self._last_edges: list[tuple[str, str, float]] = []
        self._edges_dirty = True

    @classmethod
    def from_yaml(
        cls,
        config_path: str | Path,
        num_robots: int | None = None,
        seed: int = 1000,
        mesh: Any = None,
    ) -> SimBackend:
        with Path(config_path).open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return cls(cfg, num_robots=num_robots, seed=seed, mesh=mesh)

    def _init_portal_and_robots(self) -> None:
        px, py = self.tunnel_map.portal_xy
        self.robots[self.portal_id] = RobotState(
            robot_id=self.portal_id,
            node_idx=0,
            x=px,
            y=py,
            theta=0.0,
            temp_c=self.hazard_field.ambient_temp_c,
            soc=1.0,
            health=RobotHealthState.ALIVE,
            role=RobotRole.PORTAL,
            hop_dist_to_portal=0,
            is_portal=True,
        )

        sb = self.tunnel_map.spawn_box
        x_range = (float(sb["x_min"]), float(sb["x_max"]))
        y_range = (float(sb["y_min"]), float(sb["y_max"]))

        for i in range(1, self.num_robots + 1):
            rid = f"R{i:02d}"
            sx, sy = self.tunnel_map.sample_free_point(
                self.rng, x_range=x_range, y_range=y_range, inflated=False
            )
            self.robots[rid] = RobotState(
                robot_id=rid,
                node_idx=i,
                x=sx,
                y=sy,
                theta=float(self.rng.uniform(-0.3, 0.3)),
                temp_c=self.hazard_field.ambient_temp_c,
                soc=1.0,
                health=RobotHealthState.ALIVE,
                role=RobotRole.SCOUT,
                hop_dist_to_portal=999,
                is_portal=False,
            )
            self.controllers[rid] = LocalController(
                robot_id=rid,
                tunnel_map=self.tunnel_map,
                max_speed_mps=self.max_speed_mps,
                waypoint_reach_m=self.waypoint_reach_m,
                fov_range_m=self.fov_range_m,
                fov_deg=self.fov_deg,
                num_rays=self.num_rays,
                casualty_detect_dwell_s=self.casualty_detect_dwell_s,
            )

    def _init_ground_truth_casualties(self) -> None:
        h = self.config.get("hazards", {})
        c_lo, c_hi = h.get("num_casualties_range", [6, 12])
        n_cas = int(self.rng.integers(c_lo, c_hi + 1))
        cx_lo, cx_hi = h.get("casualty_x_range", [16.0, self.tunnel_map.width_m - 6.0])
        for i in range(1, n_cas + 1):
            cid = f"C{i:02d}"
            cx, cy = self.tunnel_map.sample_free_point(
                self.rng, x_range=(float(cx_lo), float(cx_hi)), inflated=True
            )
            self._ground_truth_casualties[cid] = GroundTruthCasualty(
                casualty_id=cid, x=cx, y=cy
            )

    # ------------------------------------------------------------------
    # SwarmBackend interface
    # ------------------------------------------------------------------

    def get_robot_telemetry(self) -> dict[str, RobotTelemetry]:
        return {rid: r.to_telemetry(self.time_s) for rid, r in self.robots.items()}

    def get_local_detections(self) -> dict[str, list[TargetSighting]]:
        return {
            rid: list(ctrl.local_casualties.values())
            for rid, ctrl in self.controllers.items()
        }

    def get_local_occupancy_patch(self, robot_id: str) -> OccupancyPatch | None:
        ctrl = self.controllers.get(robot_id)
        if ctrl is None:
            return None
        return ctrl.belief_map.flush_patch(robot_id, self.time_s)

    def send_waypoint_goal(self, robot_id: str, x: float, y: float, role: str) -> None:
        robot = self.robots.get(robot_id)
        ctrl = self.controllers.get(robot_id)
        if robot is None or ctrl is None or not robot.is_mobile:
            return
        try:
            robot.role = RobotRole(role)
        except ValueError:
            pass
        robot.goal_xy = (float(x), float(y))
        ctrl.set_goal((robot.x, robot.y), robot.goal_xy)

    def stop_robot(self, robot_id: str) -> None:
        robot = self.robots.get(robot_id)
        ctrl = self.controllers.get(robot_id)
        if robot is not None:
            robot.vx = 0.0
            robot.vy = 0.0
            robot.goal_xy = None
        if ctrl is not None:
            ctrl.clear_goal()

    def get_comm_range(self) -> float:
        return self.r_comm_m

    def is_charging_zone(self, x: float, y: float) -> bool:
        """Return True if (x, y) is inside the Portal Neuron 0 vestibule charging dock."""
        sb = self.tunnel_map.spawn_box
        pad = 0.75
        if (
            float(sb["x_min"]) - pad <= x <= float(sb["x_max"]) + pad
            and float(sb["y_min"]) - pad <= y <= float(sb["y_max"]) + pad
        ):
            return True
        px, py = self.tunnel_map.portal_xy
        return math.hypot(x - px, y - py) <= self.charging_radius_m

    def get_portal_xy(self) -> tuple[float, float]:
        return self.tunnel_map.portal_xy

    def get_active_edges(self) -> list[tuple[str, str, float]]:
        """Compute active undirected RF edges satisfying dist <= R_comm and wall LOS."""
        if not self._edges_dirty:
            return self._last_edges

        active_nodes = [r for r in self.robots.values() if r.is_radio_active]
        r_comm_sq = self.r_comm_m * self.r_comm_m
        edges: list[tuple[str, str, float]] = []
        n = len(active_nodes)
        has_los = self.tunnel_map.has_line_of_sight
        req_los = self.require_los

        for i in range(n):
            a = active_nodes[i]
            ax, ay = a.x, a.y
            for j in range(i + 1, n):
                b = active_nodes[j]
                dx = b.x - ax
                dy = b.y - ay
                dsq = dx * dx + dy * dy
                if dsq <= r_comm_sq:
                    if (not req_los) or has_los(ax, ay, b.x, b.y):
                        edges.append((a.robot_id, b.robot_id, math.sqrt(dsq)))

        self._last_edges = edges
        self._edges_dirty = False
        return edges

    # ------------------------------------------------------------------
    # Simulation step & fault management
    # ------------------------------------------------------------------

    def step(self, dt: float | None = None, enable_random_faults: bool = True) -> list[FaultEvent]:
        """Advance simulation physics, sensors, thermal ODE, and faults by dt seconds."""
        step_dt = float(self.default_dt_s if dt is None else dt)
        self.time_s += step_dt
        self.step_count += 1
        new_faults: list[FaultEvent] = []

        # Collect ground-truth casualty coordinates once for local sensor range filtering
        cas_list = list(self._ground_truth_casualties.values())
        fov_r2 = self.fov_range_m * self.fov_range_m

        for rid, robot in self.robots.items():
            if robot.is_portal:
                robot.last_heartbeat_t = self.time_s
                continue
            if robot.health == RobotHealthState.DEAD:
                robot.vx = 0.0
                robot.vy = 0.0
                robot.is_charging = False
                continue

            ctrl = self.controllers[rid]

            # 1. Deterministic local navigation & wall-sliding motion
            moved = ctrl.step_motion(robot, step_dt)

            # 2. Portal charging dock OR scaled battery drain
            if (
                robot.is_mobile
                and self.is_charging_zone(robot.x, robot.y)
                and robot.speed < 0.25
                and robot.soc < 1.0
                and robot.role == RobotRole.RETREAT
            ):
                robot.is_charging = True
                robot.soc = min(1.0, robot.soc + self.charging_rate_per_s * step_dt)
            else:
                robot.is_charging = False
                drain = self.battery_drain_scale * (
                    self.battery_drain_per_s * step_dt + self.battery_drain_per_m * moved
                )
                robot.soc = max(0.0, robot.soc - drain)
                if robot.soc <= 0.0:
                    ev = self._apply_fault(robot, FaultType.BATTERY_DEPLETED)
                    new_faults.append(ev)
                    continue

            # 3. Thermal ODE (1st-order heating/cooling + drive self-heating)
            new_temp, dT_dt = self.hazard_field.step_robot_temperature(
                robot.temp_c, robot.x, robot.y, robot.speed, self.time_s, step_dt
            )
            robot.temp_c = new_temp
            robot.dT_dt = dT_dt
            robot.distress_rate = self.hazard_field.compute_distress_rate(new_temp)

            # 4. Stochastic/thermal fault evaluation (3-mode taxonomy)
            if enable_random_faults:
                fault = self.hazard_field.roll_faults(robot, self.time_s, step_dt, self.rng)
                if fault is not None:
                    ev = self._apply_fault(robot, fault)
                    new_faults.append(ev)
                    if robot.health == RobotHealthState.DEAD:
                        continue

            # 5. Update local sensor FOV occupancy & casualty sightings
            # Filter strictly to targets within sensor range before passing to LocalController
            nearby: list[tuple[str, float, float]] = []
            rx, ry = robot.x, robot.y
            for c in cas_list:
                dx = c.x - rx
                dy = c.y - ry
                if dx * dx + dy * dy <= fov_r2:
                    nearby.append((c.casualty_id, c.x, c.y))

            confirmed = ctrl.update_sensors(robot, self.time_s, step_dt, nearby)
            for sighting in confirmed:
                gt = self._ground_truth_casualties[sighting.casualty_id]
                if gt.discovered_by is None:
                    gt.discovered_by = rid
                    gt.discovered_at = self.time_s

            robot.last_heartbeat_t = self.time_s

        self._edges_dirty = True
        return new_faults

    def _apply_fault(self, robot: RobotState, fault_type: FaultType) -> FaultEvent:
        robot.fault_type = fault_type
        robot.fault_time_s = self.time_s
        robot.vx = 0.0
        robot.vy = 0.0
        robot.goal_xy = None
        robot.assigned_task_id = None
        robot.is_charging = False
        ctrl = self.controllers.get(robot.robot_id)
        if ctrl is not None:
            ctrl.clear_goal()

        if fault_type == FaultType.RUBBLE_ROLLOVER:
            robot.health = RobotHealthState.IMMOBILIZED_RELAY
            robot.role = RobotRole.IMMOBILIZED_RELAY
            if self.mesh is not None and hasattr(self.mesh, "handle_rollover_fault"):
                self.mesh.handle_rollover_fault(robot.robot_id, self.time_s)
        else:
            robot.health = RobotHealthState.DEAD
            robot.distress_rate = 0.0
            if self.mesh is not None and hasattr(self.mesh, "release_all_task_leases"):
                self.mesh.release_all_task_leases(
                    robot.robot_id, timestamp_s=self.time_s, broadcast=False
                )

        ev = FaultEvent(
            timestamp_s=self.time_s,
            robot_id=robot.robot_id,
            fault_type=fault_type,
            new_health=robot.health,
            x=robot.x,
            y=robot.y,
            temp_c=robot.temp_c,
        )
        self.fault_events.append(ev)
        self._edges_dirty = True
        return ev

    def inject_fault(
        self,
        robot_id: str,
        fault_type: FaultType,
        temp_delta_c: float = 40.0,
    ) -> None:
        """Manually inject one of the 3 fault modes or spike robot temperature."""
        robot = self.robots.get(robot_id)
        if robot is None or robot.is_portal or robot.health == RobotHealthState.DEAD:
            return
        if fault_type == FaultType.THERMAL_BURNOUT and temp_delta_c < 90.0:
            robot.temp_c = max(robot.temp_c + temp_delta_c, self.hazard_field.temp_lethal_c)
        self._apply_fault(robot, fault_type)

    def spike_temperature(self, robot_id: str, delta_c: float = 40.0) -> None:
        """Spike chassis temperature for interactive UI testing without instant kill."""
        robot = self.robots.get(robot_id)
        if robot is None or robot.is_portal or robot.health == RobotHealthState.DEAD:
            return
        robot.temp_c += float(delta_c)
        robot.distress_rate = self.hazard_field.compute_distress_rate(robot.temp_c)

    # ------------------------------------------------------------------
    # Evaluator / Oracle-only readouts (NEVER called by decentralized policy)
    # ------------------------------------------------------------------

    @property
    def ground_truth_casualties(self) -> dict[str, GroundTruthCasualty]:
        return self._ground_truth_casualties

    def record_portal_casualty(self, sighting: TargetSighting) -> bool:
        """Record a casualty that physically arrived at Portal Neuron 0 via RF hops.

        Strictly updates the portal map only; robots learn a casualty is exfiltrated
        exclusively when a CASUALTY_ACK packet is routed back from Neuron 0 over RF.
        """
        cid = sighting.casualty_id
        is_new = cid not in self.portal_casualties
        if is_new:
            self.portal_casualties[cid] = sighting
            gt = self._ground_truth_casualties.get(cid)
            if gt is not None and not gt.exfiltrated:
                gt.exfiltrated = True
                gt.exfiltrated_at = self.time_s
        return is_new

    def exfiltrated_recall(self) -> float:
        total = len(self._ground_truth_casualties)
        if total == 0:
            return 1.0
        return sum(1 for c in self._ground_truth_casualties.values() if c.exfiltrated) / total

    def portal_map_coverage(self) -> float:
        return self.portal_belief_map.coverage_fraction(self.tunnel_map.total_free_cells)

    def health_counts(self) -> dict[RobotHealthState, int]:
        counts = {
            RobotHealthState.ALIVE: 0,
            RobotHealthState.IMMOBILIZED_RELAY: 0,
            RobotHealthState.DEAD: 0,
        }
        for r in self.robots.values():
            if not r.is_portal:
                counts[r.health] += 1
        return counts
