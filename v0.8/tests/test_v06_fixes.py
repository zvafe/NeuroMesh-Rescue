"""v0.6 Critique Iter 2 verification tests:
  - B-06(1): exact 80C->65C retreat hysteresis in AODVGreedyBaseline & TEAntHocNetBaseline
  - M-02: ac_msg_l1 uses 3 active L2->L1 feedback substeps + symmetric ONNX export for DenseGNN & GRU-GINE
  - M-04: UniformFaultRecoveryTracker excludes RETREAT faults and uses unified 6.0 m anchor
  - M-09: integrator_invariance satisfies max_abs_err >= final_abs_err on every row
"""

from __future__ import annotations

import math
from pathlib import Path

from neuromesh.baselines.aodv_greedy import AODVGreedyBaseline
from neuromesh.baselines.dense_gnn import DenseGNNBaseline
from neuromesh.baselines.gru_gnn import GRUGNNBaseline
from neuromesh.baselines.te_anthocnet import TEAntHocNetBaseline
from neuromesh.core.types import FaultEvent, FaultType, RobotHealthState, RobotRole
from neuromesh.eval.run_benchmarks import UniformFaultRecoveryTracker, compute_op_breakdown
from neuromesh.sim.sim_backend import SimBackend
from neuromesh.training.export_onnx import (
    export_dense_gnn_to_onnx,
    export_gru_gnn_to_onnx,
    verify_dense_onnx_parity,
    verify_gru_onnx_parity,
)
from scripts.run_v05_diagnostics import run_integrator_invariance

ROOT = Path(__file__).resolve().parent.parent
MOMAIA_YAML = ROOT / "configs" / "momaia_tunnel.yaml"


def _assert_hysteresis_80_to_65(baseline_cls: type) -> None:
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=2, seed=2601)
    runner = baseline_cls(sim)
    r = sim.robots["R01"]
    # Keep R01 away from fires so temperature does not jump above 80C on its own
    r.x, r.y = 10.0, 6.0
    sim.hazard_field.fires.clear()

    # 1. At 80.5C, robot enters RETREAT
    r.temp_c = 80.5
    runner.step(dt=0.05, enable_random_faults=False)
    assert "R01" in runner._retreating
    assert r.role == RobotRole.RETREAT

    # 2. Cool to 79.9C: MUST hold RETREAT!
    r.temp_c = 79.9
    runner.step(dt=0.05, enable_random_faults=False)
    assert "R01" in runner._retreating
    assert r.role == RobotRole.RETREAT

    # 3. Cool to 65.5C (remains > 65.0C after 0.05s cooling): STILL MUST hold RETREAT!
    r.temp_c = 65.5
    runner.step(dt=0.05, enable_random_faults=False)
    assert r.temp_c >= 65.0
    assert "R01" in runner._retreating
    assert r.role == RobotRole.RETREAT

    # 4. Cool below 65.0C: MUST exit RETREAT!
    r.temp_c = 64.5
    runner.step(dt=0.05, enable_random_faults=False)
    assert r.temp_c < 65.0
    assert "R01" not in runner._retreating
    assert r.role != RobotRole.RETREAT

    # 5. Re-enter retreat, then immobilize -> must be evicted from _retreating
    r.temp_c = 82.0
    runner.step(dt=0.05, enable_random_faults=False)
    assert "R01" in runner._retreating
    sim.inject_fault("R01", FaultType.RUBBLE_ROLLOVER)
    runner.step(dt=0.05, enable_random_faults=False)
    assert "R01" not in runner._retreating


def test_aodv_greedy_retreat_hysteresis_80_to_65() -> None:
    _assert_hysteresis_80_to_65(AODVGreedyBaseline)


def test_te_anthocnet_retreat_hysteresis_80_to_65() -> None:
    _assert_hysteresis_80_to_65(TEAntHocNetBaseline)


def test_op_breakdown_uses_three_l1_feedback_substeps() -> None:
    ops = compute_op_breakdown(hidden_dim=64, num_substeps=4, avg_degree=4.0, fr_l1=0.15, fr_l2=0.20)
    assert ops["active_l1_feedback_substeps"] == 3
    assert ops["assumed_avg_degree"] == 4.0
    assert math.isclose(ops["binary_ac_l1_per_node"], 3 * 4.0 * 64 * 0.20, rel_tol=1e-9)
    assert math.isclose(ops["binary_ac_l2_per_node"], 4 * 4.0 * 64 * 0.15, rel_tol=1e-9)
    assert math.isclose(ops["total_binary_acs_per_node"], ops["binary_ac_l1_per_node"] + ops["binary_ac_l2_per_node"], rel_tol=1e-9)


def test_uniform_fault_recovery_tracker_excludes_retreat_and_anchors_goal() -> None:
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=3, seed=2602)
    r1, r2, r3 = sim.robots["R01"], sim.robots["R02"], sim.robots["R03"]
    r1.role, r1.goal_xy = RobotRole.RETREAT, (5.0, 5.0)
    r2.role, r2.goal_xy = RobotRole.SCOUT, (50.0, 6.0)
    r3.role, r3.goal_xy = RobotRole.SCOUT, (15.0, 6.0)

    tr = UniformFaultRecoveryTracker(reclaim_radius_m=6.0)
    tr.snapshot_before_step(sim)

    # Fault 1: RETREAT robot dies -> excluded!
    r1.health = RobotHealthState.DEAD
    ev1 = FaultEvent(
        timestamp_s=1.0, robot_id="R01", fault_type=FaultType.THERMAL_BURNOUT,
        new_health=RobotHealthState.DEAD, x=10.0, y=6.0, temp_c=95.0,
    )
    # Fault 2: SCOUT robot dies -> eligible, anchored at (50.0, 6.0)
    r2.health = RobotHealthState.DEAD
    ev2 = FaultEvent(
        timestamp_s=1.0, robot_id="R02", fault_type=FaultType.DEBRIS_IMPACT,
        new_health=RobotHealthState.DEAD, x=35.0, y=6.0, temp_c=35.0,
    )
    tr.register_faults([ev1, ev2])
    assert tr.n_eligible_faults == 1
    assert tr.n_reclaimed == 0

    # Retreating R3 passing near anchor must NOT trigger reclamation
    sim.time_s = 2.0
    r3.role, r3.goal_xy = RobotRole.RETREAT, (50.0, 6.0)
    tr.update_after_dispatch(sim)
    assert tr.n_reclaimed == 0

    # Non-retreat R3 taking goal within 6.0 m of (50.0, 6.0) MUST trigger reclamation at dt=3.0 s
    sim.time_s = 4.0
    r3.role, r3.goal_xy = RobotRole.SCOUT, (54.0, 6.0)
    tr.update_after_dispatch(sim)
    assert tr.n_reclaimed == 1
    assert math.isclose(tr.mean_latency_s(), 3.0, rel_tol=1e-9)


def test_integrator_invariance_max_geq_final(tmp_path: Path) -> None:
    df = run_integrator_invariance(tmp_path / "integrator_invariance.csv")
    assert len(df) == 15
    assert (df["max_abs_err_exact"] >= df["final_abs_err_exact"]).all()
    assert (df["max_abs_err_euler"] >= df["final_abs_err_euler"]).all()


def test_dense_and_gru_onnx_export_parity(tmp_path: Path) -> None:
    dense = DenseGNNBaseline()
    d_path = export_dense_gnn_to_onnx(dense, tmp_path / "dense_gnn.onnx")
    assert verify_dense_onnx_parity(dense, d_path) < 1e-5

    gru = GRUGNNBaseline()
    g_path = export_gru_gnn_to_onnx(gru, tmp_path / "gru_gine.onnx")
    assert verify_gru_onnx_parity(gru, g_path) < 1e-5
