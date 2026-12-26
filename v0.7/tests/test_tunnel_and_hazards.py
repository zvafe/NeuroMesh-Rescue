"""M0 acceptance tests: maps, LOS occlusion, A*, thermal ODE, 3-mode faults, and 100 FPS gate."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from neuromesh.core.backend_interface import SwarmBackend
from neuromesh.core.types import FaultType, RobotHealthState, RobotRole
from neuromesh.sim.hazards import FireSource, HazardField, RubbleZone
from neuromesh.sim.sim_backend import SimBackend
from neuromesh.sim.tunnel_map import TunnelMap

ROOT = Path(__file__).resolve().parent.parent
MOMAIA_YAML = ROOT / "configs" / "momaia_tunnel.yaml"
MINE_YAML = ROOT / "configs" / "branching_mine.yaml"


def test_headless_safe_imports() -> None:
    """Core and sim modules must never import PyQt5 or rclpy (checked in clean subprocess)."""
    import subprocess

    code = (
        "import sys; "
        "import neuromesh.core.types, neuromesh.core.backend_interface, "
        "neuromesh.core.mesh_plasticity, neuromesh.core.neuromodulator, "
        "neuromesh.sim.tunnel_map, neuromesh.sim.hazards, "
        "neuromesh.sim.local_controller, neuromesh.sim.sim_backend; "
        "assert 'PyQt5' not in sys.modules, 'PyQt5 leaked!'; "
        "assert 'rclpy' not in sys.modules, 'rclpy leaked!'"
    )
    subprocess.check_call([sys.executable, "-c", code])


def test_config_seed_splits_disjoint() -> None:
    """Hard Invariant #3: train, val, and test seed ranges must be strictly disjoint."""
    for cfg_path in (MOMAIA_YAML, MINE_YAML):
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        train_lo, train_hi = cfg["seeds"]["train"]
        val_lo, val_hi = cfg["seeds"]["val"]
        test_lo, test_hi = cfg["seeds"]["test"]

        train = set(range(train_lo, train_hi + 1))
        val = set(range(val_lo, val_hi + 1))
        test = set(range(test_lo, test_hi + 1))

        assert train.isdisjoint(val), f"{cfg_path.name}: train overlaps val"
        assert train.isdisjoint(test), f"{cfg_path.name}: train overlaps test"
        assert val.isdisjoint(test), f"{cfg_path.name}: val overlaps test"


def test_momaia_tunnel_geometry_and_los() -> None:
    """Verify 240x52 grid, divider wall LOS occlusion, and cross-passage visibility."""
    tmap = TunnelMap.from_yaml(MOMAIA_YAML)
    assert tmap.width_cells == 240
    assert tmap.height_cells == 52
    assert tmap.is_free(*tmap.portal_xy)

    # Across solid divider wall segments: LOS must be blocked
    for x in (15.0, 45.0, 75.0, 105.0):
        assert tmap.is_free(x, 6.0)
        assert tmap.is_free(x, 20.0)
        assert not tmap.has_line_of_sight(x, 6.0, x, 20.0), f"LOS leaked through wall at x={x}"

    # Through the 3 transverse cross-passages (x=30, 60, 90): LOS must be clear
    for x in (30.0, 60.0, 90.0):
        assert tmap.has_line_of_sight(x, 6.0, x, 20.0), f"Cross-passage blocked at x={x}"

    # Along each bore horizontally: LOS must be clear
    assert tmap.has_line_of_sight(10.0, 6.0, 110.0, 6.0)
    assert tmap.has_line_of_sight(10.0, 20.0, 110.0, 20.0)


def test_branching_mine_loads_and_blocks_pillars() -> None:
    """Verify unseen branching mine config loads identically and pillars occlude LOS."""
    tmap = TunnelMap.from_yaml(MINE_YAML)
    assert tmap.width_cells == 200
    assert tmap.height_cells == 100
    assert tmap.is_free(*tmap.portal_xy)

    # Main drift to south adit blocked by rock pillar at x=12, clear through branch_s1 at x=25
    assert not tmap.has_line_of_sight(12.0, 25.0, 12.0, 8.0)
    assert tmap.has_line_of_sight(25.0, 25.0, 25.0, 8.0)

    # Main drift to north adit blocked by rock pillar at x=10, clear through branch_n1 at x=21
    assert not tmap.has_line_of_sight(10.0, 25.0, 10.0, 42.0)
    assert tmap.has_line_of_sight(21.0, 25.0, 21.0, 42.0)


def test_astar_routes_through_cross_passage() -> None:
    """A* must navigate from Tube A to Tube B through an opening without hitting walls."""
    tmap = TunnelMap.from_yaml(MOMAIA_YAML)
    start = (45.0, 6.0)
    goal = (45.0, 20.0)
    path = tmap.find_path(start, goal)
    assert len(path) >= 2
    assert np.hypot(path[-1][0] - goal[0], path[-1][1] - goal[1]) < 1.0

    # Every consecutive segment must be collision-free
    pts = [start] + path
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        assert tmap.has_line_of_sight(x0, y0, x1, y1), f"Path cut wall: {(x0,y0)}->{(x1,y1)}"


def test_fov_raycast_occluded_by_divider() -> None:
    """Robot in Tube A looking north toward divider wall must not reveal Tube B."""
    tmap = TunnelMap.from_yaml(MOMAIA_YAML)
    _, _, free_ys, free_xs, wall_ys, wall_xs = tmap.raycast_fov(
        x=45.0, y=9.0, theta=np.pi / 2.0, fov_range_m=10.0, fov_deg=90.0, num_rays=19
    )
    assert wall_ys.size > 0
    # Every revealed free cell must be south of y=10m (gy < 20)
    assert np.all(free_ys < 20)
    assert np.all(tmap.occupancy[free_ys, free_xs] == 0)
    assert np.all(tmap.occupancy[wall_ys, wall_xs] == 1)


def test_thermal_ode_heating_and_cooling() -> None:
    """1st-order thermal ODE must heat near fire, cool in ambient air, and reflect drive load."""
    fire = FireSource(
        x=50.0, y=6.0, base_temp_c=130.0, max_temp_c=155.0, sigma_x=8.0, sigma_y=4.0
    )
    hf = HazardField(ambient_temp_c=25.0, tau_heat_s=10.0, p_drive=2.0, fires=[fire])

    # Heating near fire epicenter
    t_hot, dT_pos = hf.step_robot_temperature(25.0, 50.0, 6.0, speed_mps=0.0, t=0.0, dt=5.0)
    assert dT_pos > 0.0
    assert t_hot > 60.0

    # Cooling far away from fire in ambient air
    t_cool, dT_neg = hf.step_robot_temperature(t_hot, 10.0, 20.0, speed_mps=0.0, t=0.0, dt=5.0)
    assert dT_neg < 0.0
    assert 25.0 < t_cool < t_hot

    # Driving adds self-heating compared to stationary at same spot
    t_still, _ = hf.step_robot_temperature(25.0, 10.0, 20.0, speed_mps=0.0, t=0.0, dt=2.0)
    t_move, _ = hf.step_robot_temperature(25.0, 10.0, 20.0, speed_mps=2.0, t=0.0, dt=2.0)
    assert t_move > t_still


def test_three_mode_fault_transitions() -> None:
    """Verify THERMAL_BURNOUT, DEBRIS_IMPACT, and RUBBLE_ROLLOVER state transitions."""
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=5, seed=1001)

    # 1. Thermal burnout -> DEAD, radio inactive
    r1 = sim.robots["R01"]
    sim.spike_temperature("R01", delta_c=80.0)
    assert r1.temp_c >= sim.hazard_field.temp_lethal_c
    sim.step(dt=0.1, enable_random_faults=True)
    assert r1.health == RobotHealthState.DEAD
    assert r1.fault_type == FaultType.THERMAL_BURNOUT
    assert not r1.is_radio_active
    assert not r1.is_mobile

    # 2. Debris impact -> DEAD, radio inactive
    r2 = sim.robots["R02"]
    sim.inject_fault("R02", FaultType.DEBRIS_IMPACT)
    assert r2.health == RobotHealthState.DEAD
    assert r2.fault_type == FaultType.DEBRIS_IMPACT
    assert not r2.is_radio_active
    assert not r2.is_mobile

    # 3. Rubble rollover -> IMMOBILIZED_RELAY, radio STILL active, velocity zeroed
    r3 = sim.robots["R03"]
    sim.send_waypoint_goal("R03", 40.0, 6.0, "SCOUT")
    sim.step(dt=0.1, enable_random_faults=False)
    r3.assigned_task_id = "T_01"
    sim.inject_fault("R03", FaultType.RUBBLE_ROLLOVER)
    assert r3.health == RobotHealthState.IMMOBILIZED_RELAY
    assert r3.role == RobotRole.IMMOBILIZED_RELAY
    assert r3.fault_type == FaultType.RUBBLE_ROLLOVER
    assert r3.is_radio_active
    assert not r3.is_mobile
    assert r3.assigned_task_id is None
    assert r3.vx == 0.0 and r3.vy == 0.0

    # Verify rubble rollover can also trigger stochastically inside a RubbleZone
    r4 = sim.robots["R04"]
    r4.x, r4.y = 30.0, 6.0
    sim.hazard_field.rubble_zones = [
        RubbleZone(x=30.0, y=6.0, rx=5.0, ry=5.0, rollover_rate_per_s=50.0)
    ]
    rng = np.random.default_rng(42)
    fault = sim.hazard_field.roll_faults(r4, t=1.0, dt=1.0, rng=rng)
    assert fault == FaultType.RUBBLE_ROLLOVER

    # Verify SwarmBackend counts reflect health accurately
    counts = sim.health_counts()
    assert counts[RobotHealthState.DEAD] == 2
    assert counts[RobotHealthState.IMMOBILIZED_RELAY] == 1
    assert counts[RobotHealthState.ALIVE] == 2


def test_casualty_dwell_detection_and_wall_occlusion() -> None:
    """Casualty must be unoccluded in FOV for >= 1.0 s before local detection confirms."""
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=2, seed=1002)
    assert isinstance(sim, SwarmBackend)

    r1 = sim.robots["R01"]
    r1.x, r1.y, r1.theta = 40.0, 6.0, 0.0
    # Clear random casualties and place one directly ahead at (44, 6)
    from neuromesh.core.types import GroundTruthCasualty

    sim._ground_truth_casualties = {
        "C_TEST": GroundTruthCasualty(casualty_id="C_TEST", x=44.0, y=6.0),
        "C_WALL": GroundTruthCasualty(casualty_id="C_WALL", x=40.0, y=18.0),
    }

    # After 0.5 s (< 1.0 s dwell): not yet confirmed
    for _ in range(5):
        sim.step(dt=0.1, enable_random_faults=False)
    assert "C_TEST" not in sim.controllers["R01"].local_casualties

    # After 1.1 s total (>= 1.0 s dwell): confirmed locally
    for _ in range(6):
        sim.step(dt=0.1, enable_random_faults=False)
    detections = sim.get_local_detections()["R01"]
    ids = {d.casualty_id for d in detections}
    assert "C_TEST" in ids
    assert "C_WALL" not in ids

    # Check sparse occupancy patch export works
    patch = sim.get_local_occupancy_patch("R01")
    assert patch is not None
    assert len(patch) > 0
    assert sim.get_local_occupancy_patch("R01") is None


def test_rf_edges_respect_los_and_range() -> None:
    """RF edges must respect both R_comm and concrete wall LOS occlusion."""
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=2, seed=1003)
    r1, r2 = sim.robots["R01"], sim.robots["R02"]
    r1.x, r1.y = 45.0, 6.0
    r2.x, r2.y = 45.0, 20.0
    sim._edges_dirty = True

    edges = {(a, b) for a, b, _ in sim.get_active_edges()}
    assert ("R01", "R02") not in edges and ("R02", "R01") not in edges

    # Move both to cross-passage at x=60m (within R_comm=18m and clear LOS)
    r1.x, r2.x = 60.0, 60.0
    sim._edges_dirty = True
    edges = {(a, b) for a, b, _ in sim.get_active_edges()}
    assert ("R01", "R02") in edges or ("R02", "R01") in edges


def test_headless_stepping_performance_n20() -> None:
    """M0 gate: pure-Python simulation must exceed 100 FPS headless for N=20 robots."""
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=20, seed=1004)
    # Assign goals across both tubes so A* + local controllers + sensors actively run
    for idx in range(1, 21):
        rid = f"R{idx:02d}"
        goal_y = 6.0 if idx % 2 == 0 else 20.0
        goal_x = 25.0 + (idx * 4.0)
        sim.send_waypoint_goal(rid, goal_x, goal_y, "SCOUT")

    # Warm-up
    for _ in range(10):
        sim.step(dt=0.1, enable_random_faults=True)

    n_steps = 200
    t0 = time.perf_counter()
    for _ in range(n_steps):
        sim.step(dt=0.1, enable_random_faults=True)
        _ = sim.get_active_edges()
    elapsed = time.perf_counter() - t0
    fps = n_steps / elapsed
    print(f"\n[M0 Bench] N=20 headless stepping: {fps:.1f} FPS ({elapsed * 1000 / n_steps:.2f} ms/step)")
    assert fps >= 100.0, f"Expected >= 100 FPS for N=20, got {fps:.1f} FPS"
