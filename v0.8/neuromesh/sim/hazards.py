"""Stochastic hazard fields: fire thermal ODE, rubble entrapment, and ceiling spalling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from neuromesh.core.types import FaultType, RobotHealthState, RobotState
from neuromesh.sim.tunnel_map import TunnelMap


@dataclass(slots=True)
class FireSource:
    """Gaussian heat plume centered at a fire epicenter that grows over time."""

    x: float
    y: float
    base_temp_c: float
    max_temp_c: float
    sigma_x: float
    sigma_y: float
    growth_rate_per_s: float = 0.0025

    def contribution(self, x: float, y: float, t: float) -> float:
        growth = 1.0 + self.growth_rate_per_s * max(0.0, t)
        peak = min(self.max_temp_c, self.base_temp_c * growth)
        dx = x - self.x
        dy = y - self.y
        sx = self.sigma_x * math.sqrt(growth)
        sy = self.sigma_y * math.sqrt(growth)
        return float(peak * math.exp(-0.5 * ((dx * dx) / (sx * sx) + (dy * dy) / (sy * sy))))


@dataclass(slots=True)
class RubbleZone:
    """Elliptical debris patch with per-second rollover/entrapment hazard rate."""

    x: float
    y: float
    rx: float
    ry: float
    rollover_rate_per_s: float = 0.015

    def contains(self, x: float, y: float) -> bool:
        dx = (x - self.x) / max(self.rx, 1e-6)
        dy = (y - self.y) / max(self.ry, 1e-6)
        return (dx * dx + dy * dy) <= 1.0


class HazardField:
    """Manages thermal field ODE, rubble entrapment, and spalling impact faults."""

    def __init__(
        self,
        ambient_temp_c: float = 25.0,
        core_temp_max_c: float = 180.0,
        tau_heat_s: float = 12.0,
        p_drive: float = 0.5,
        temp_safe_c: float = 65.0,
        temp_distress_c: float = 80.0,
        temp_lethal_c: float = 95.0,
        fires: list[FireSource] | None = None,
        rubble_zones: list[RubbleZone] | None = None,
        spalling_ambient_rate_per_s: float = 0.0001,
        spalling_thermal_coeff: float = 0.00004,
        wall_thermal_attenuation: float = 0.2,
        tunnel_map: TunnelMap | None = None,
    ) -> None:
        self.ambient_temp_c = float(ambient_temp_c)
        self.core_temp_max_c = float(core_temp_max_c)
        self.tau_heat_s = float(tau_heat_s)
        self.p_drive = float(p_drive)  # [°C/m]
        self.temp_safe_c = float(temp_safe_c)
        self.temp_distress_c = float(temp_distress_c)
        self.temp_lethal_c = float(temp_lethal_c)
        self.fires = fires if fires is not None else []
        self.rubble_zones = rubble_zones if rubble_zones is not None else []
        self.spalling_ambient_rate_per_s = float(spalling_ambient_rate_per_s)  # [s^-1]
        self.spalling_thermal_coeff = float(spalling_thermal_coeff)  # [s^-1 / °C]
        self.wall_thermal_attenuation = float(np.clip(wall_thermal_attenuation, 0.0, 1.0))
        self.tunnel_map = tunnel_map

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        tunnel_map: TunnelMap,
        rng: np.random.Generator,
    ) -> HazardField:
        h = cfg.get("hazards", {})
        ambient = float(h.get("ambient_temp_c", 25.0))
        core_max = float(h.get("core_temp_max_c", 180.0))

        f_lo, f_hi = h.get("num_fires_range", [2, 3])
        num_fires = int(rng.integers(f_lo, f_hi + 1))
        fx_lo, fx_hi = h.get("fire_x_range", [20.0, tunnel_map.width_m - 15.0])
        py_lo, py_hi = h.get("fire_primary_y_range", [3.5, 8.5])
        sy_lo, sy_hi = h.get("fire_secondary_y_range", [17.5, 22.5])
        sec_prob = float(h.get("fire_secondary_prob", 0.25))
        sx_lo, sx_hi = h.get("fire_sigma_x_range", [7.0, 12.0])
        sigy_lo, sigy_hi = h.get("fire_sigma_y_range", [3.5, 5.5])
        growth = float(h.get("fire_growth_rate_per_s", 0.0025))

        fires: list[FireSource] = []
        for idx in range(num_fires):
            y_range = (sy_lo, sy_hi) if (idx > 0 and rng.random() < sec_prob) else (py_lo, py_hi)
            fx, fy = tunnel_map.sample_free_point(rng, x_range=(fx_lo, fx_hi), y_range=y_range)
            base_delta = float(rng.uniform(0.65, 0.90) * (core_max - ambient))
            fires.append(
                FireSource(
                    x=fx,
                    y=fy,
                    base_temp_c=base_delta,
                    max_temp_c=core_max - ambient,
                    sigma_x=float(rng.uniform(sx_lo, sx_hi)),
                    sigma_y=float(rng.uniform(sigy_lo, sigy_hi)),
                    growth_rate_per_s=growth,
                )
            )

        r_lo, r_hi = h.get("num_rubble_zones_range", [3, 5])
        num_rubble = int(rng.integers(r_lo, r_hi + 1))
        rx_lo, rx_hi = h.get("rubble_x_range", [18.0, tunnel_map.width_m - 10.0])
        rrx_lo, rrx_hi = h.get("rubble_radius_x_range", [2.5, 5.0])
        rry_lo, rry_hi = h.get("rubble_radius_y_range", [1.8, 3.2])
        roll_rate = float(h.get("rubble_rollover_rate_per_s", 0.015))

        rubble_zones: list[RubbleZone] = []
        for _ in range(num_rubble):
            rx_pos, ry_pos = tunnel_map.sample_free_point(rng, x_range=(rx_lo, rx_hi))
            rubble_zones.append(
                RubbleZone(
                    x=rx_pos,
                    y=ry_pos,
                    rx=float(rng.uniform(rrx_lo, rrx_hi)),
                    ry=float(rng.uniform(rry_lo, rry_hi)),
                    rollover_rate_per_s=roll_rate,
                )
            )

        return cls(
            ambient_temp_c=ambient,
            core_temp_max_c=core_max,
            tau_heat_s=float(h.get("tau_heat_s", 12.0)),
            p_drive=float(h.get("p_drive", 0.5)),
            temp_safe_c=float(h.get("temp_safe_c", 65.0)),
            temp_distress_c=float(h.get("temp_distress_c", 80.0)),
            temp_lethal_c=float(h.get("temp_lethal_c", 95.0)),
            fires=fires,
            rubble_zones=rubble_zones,
            spalling_ambient_rate_per_s=float(h.get("spalling_ambient_rate_per_s", 0.0001)),
            spalling_thermal_coeff=float(h.get("spalling_thermal_coeff", 0.00004)),
            wall_thermal_attenuation=float(h.get("wall_thermal_attenuation", 0.2)),
            tunnel_map=tunnel_map,
        )

    def _los_attenuation_batch(self, fx: float, fy: float, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Vectorized wall-crossing thermal attenuation factor in {1.0, wall_thermal_attenuation}."""
        if self.tunnel_map is None or self.wall_thermal_attenuation >= 1.0:
            return np.ones_like(xs, dtype=np.float64)
        tmap = self.tunnel_map
        inv_res = 1.0 / tmap.resolution_m
        occ = tmap.occupancy
        h_cells, w_cells = tmap.height_cells, tmap.width_cells
        # Sample 24 evenly spaced points along segment (fire -> query); fast & conservative for >=2m concrete walls
        ts = np.linspace(0.0, 1.0, 24, dtype=np.float64)
        # Broadcast: (24, *xs.shape)
        sx = fx + (xs[None, ...] - fx) * ts.reshape((-1,) + (1,) * xs.ndim)
        sy = fy + (ys[None, ...] - fy) * ts.reshape((-1,) + (1,) * ys.ndim)
        gx = np.clip(np.floor(sx * inv_res).astype(np.int32), 0, w_cells - 1)
        gy = np.clip(np.floor(sy * inv_res).astype(np.int32), 0, h_cells - 1)
        blocked = (occ[gy, gx] != 0).any(axis=0)
        return np.where(blocked, self.wall_thermal_attenuation, 1.0)

    def ambient_temp(self, x: float, y: float, t: float) -> float:
        """Compute environmental temperature T_env(x, y, t) in Celsius with wall attenuation."""
        delta = 0.0
        tmap = self.tunnel_map
        atten = self.wall_thermal_attenuation
        for fire in self.fires:
            contrib = fire.contribution(x, y, t)
            if tmap is not None and atten < 1.0 and contrib > 1e-6:
                if not tmap.has_line_of_sight(fire.x, fire.y, x, y):
                    contrib *= atten
            delta += contrib
        return min(self.core_temp_max_c, self.ambient_temp_c + delta)

    def ambient_temp_batch(self, xs: np.ndarray, ys: np.ndarray, t: float) -> np.ndarray:
        """Vectorized T_env(x, y, t) evaluation with wall thermal attenuation."""
        delta = np.zeros_like(xs, dtype=np.float64)
        if not self.fires:
            return np.full_like(xs, self.ambient_temp_c, dtype=np.float64)
        for fire in self.fires:
            growth = 1.0 + fire.growth_rate_per_s * max(0.0, t)
            peak = min(fire.max_temp_c, fire.base_temp_c * growth)
            dx = xs - fire.x
            dy = ys - fire.y
            sx2 = (fire.sigma_x * fire.sigma_x) * growth
            sy2 = (fire.sigma_y * fire.sigma_y) * growth
            contrib = peak * np.exp(-0.5 * ((dx * dx) / sx2 + (dy * dy) / sy2))
            if self.tunnel_map is not None and self.wall_thermal_attenuation < 1.0:
                contrib *= self._los_attenuation_batch(fire.x, fire.y, xs, ys)
            delta += contrib
        return np.minimum(self.core_temp_max_c, self.ambient_temp_c + delta)

    def temperature_grid(self, tunnel_map: TunnelMap, t: float) -> np.ndarray:
        """Compute full (H, W) temperature grid for UI heatmap and figure visualization."""
        xs = (np.arange(tunnel_map.width_cells, dtype=np.float64) + 0.5) * tunnel_map.resolution_m
        ys = (np.arange(tunnel_map.height_cells, dtype=np.float64) + 0.5) * tunnel_map.resolution_m
        grid_x, grid_y = np.meshgrid(xs, ys)
        return self.ambient_temp_batch(grid_x, grid_y, t)

    def step_robot_temperature(
        self,
        temp_c: float,
        x: float,
        y: float,
        speed_mps: float,
        t: float,
        dt: float,
    ) -> tuple[float, float]:
        """Advance 1st-order thermal ODE: dT/dt = (T_env - T)/tau_heat + P_drive * ||v|| [°C/s]."""
        t_env = self.ambient_temp(x, y, t)
        dT_dt = (t_env - temp_c) / self.tau_heat_s + self.p_drive * speed_mps
        # Exact exponential integration for constant (t_env, speed) over dt:
        t_eq = t_env + self.tau_heat_s * self.p_drive * speed_mps
        decay = math.exp(-dt / self.tau_heat_s)
        new_temp = t_eq + (temp_c - t_eq) * decay
        return float(new_temp), float(dT_dt)

    def rollover_rate(self, x: float, y: float) -> float:
        rate = 0.0
        for zone in self.rubble_zones:
            if zone.contains(x, y):
                rate += zone.rollover_rate_per_s
        return rate

    def spalling_rate(self, x: float, y: float, t: float) -> float:
        t_env = self.ambient_temp(x, y, t)
        excess = max(0.0, t_env - self.ambient_temp_c)
        return self.spalling_ambient_rate_per_s + self.spalling_thermal_coeff * excess

    def compute_distress_rate(self, temp_c: float) -> float:
        """Normalized thermal distress spike rate in [0, 1]."""
        if temp_c <= self.temp_safe_c:
            return 0.0
        denom = max(self.temp_lethal_c - self.temp_safe_c, 1e-6)
        return float(min(1.0, (temp_c - self.temp_safe_c) / denom))

    def roll_faults(
        self,
        robot: RobotState,
        t: float,
        dt: float,
        rng: np.random.Generator,
    ) -> FaultType | None:
        """Evaluate all three fault modes for a single robot step."""
        if robot.is_portal or robot.health == RobotHealthState.DEAD:
            return None

        # Mode 1: Thermal Overheating Burnout (deterministic threshold)
        if robot.temp_c >= self.temp_lethal_c:
            return FaultType.THERMAL_BURNOUT

        # Mode 2: Ceiling Spalling / Concrete Impact (instant DEAD, applies even if immobilized)
        lam_hit = self.spalling_rate(robot.x, robot.y, t)
        if lam_hit > 0.0 and rng.random() < (1.0 - math.exp(-lam_hit * dt)):
            return FaultType.DEBRIS_IMPACT

        # Mode 3: Rubble Rollover / Entrapment (only if currently mobile -> IMMOBILIZED_RELAY)
        if robot.health == RobotHealthState.ALIVE:
            lam_stuck = self.rollover_rate(robot.x, robot.y)
            if lam_stuck > 0.0 and rng.random() < (1.0 - math.exp(-lam_stuck * dt)):
                return FaultType.RUBBLE_ROLLOVER

        return None
