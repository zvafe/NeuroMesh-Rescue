"""M4 & M5 acceptance tests: benchmarks/figures/LaTeX + ROS 2 Khepera IV mock & local brain."""

from __future__ import annotations

import sys
from pathlib import Path

from neuromesh.adapters.ros2_khepera_adapter import ROS2KheperaAdapter
from neuromesh.core.backend_interface import SwarmBackend
from neuromesh.core.snn_cell import NeuroMeshSNNCell
from neuromesh.core.types import FaultType, RobotHealthState, RobotRole
from neuromesh.eval.generate_paper_figs import generate_figures_and_latex
from neuromesh.eval.run_benchmarks import run_benchmark_suite
from neuromesh.training.export_onnx import export_snn_to_onnx

ROOT = Path(__file__).resolve().parent.parent
MOMAIA_YAML = ROOT / "configs" / "momaia_tunnel.yaml"
MINE_YAML = ROOT / "configs" / "branching_mine.yaml"
LAB_YAML = ROOT / "configs" / "lab_khepera_3robot.yaml"


def test_m4_benchmark_and_paper_figs_smoke(tmp_path: Path) -> None:
    """Verify multi-seed benchmark CSV, Wilcoxon p-values, PDF/PNG figs, and LaTeX table."""
    raw_df, summary_df = run_benchmark_suite(
        map_yamls=[MOMAIA_YAML, MINE_YAML],
        test_seeds=[9001, 9002],
        out_dir=tmp_path / "results",
        num_robots=8,
        horizon_s=4.0,
        allow_untrained=True,
    )
    from neuromesh.eval.run_benchmarks import VARIANTS

    assert len(raw_df) == 2 * len(VARIANTS) * 2  # 2 maps x 10 variants x 2 seeds
    assert (tmp_path / "results" / "benchmark_raw.csv").exists()
    assert (tmp_path / "results" / "benchmark_summary.csv").exists()
    assert "wilcoxon_p_holm" in summary_df.columns

    generated = generate_figures_and_latex(
        tmp_path / "results" / "benchmark_summary.csv",
        tmp_path / "figs",
    )
    names = {p.name for p in generated}
    assert "fig_exfil_recall.pdf" in names
    assert "fig_exfil_recall.png" in names
    assert "fig_coverage_gini.pdf" in names
    assert "table_benchmarks.tex" in names


def test_m5_khepera_adapter_mock_and_onboard_onnx_brains(tmp_path: Path) -> None:
    """Verify mock ROS 2 adapter topics, 1.2m RF gate, rollover, and per-robot ONNX brains."""
    model = NeuroMeshSNNCell()
    onnx_path = export_snn_to_onnx(model, tmp_path / "khepera_brain.onnx")

    adapter = ROS2KheperaAdapter(config_path=LAB_YAML, mock=True, onnx_path=onnx_path)
    assert isinstance(adapter, SwarmBackend)
    assert "rclpy" not in sys.modules

    # Exact topic signature verification
    manifest = adapter.topic_manifest()
    assert manifest["khepera_1.odom"] == "/khepera_1/odom"
    assert manifest["khepera_2.battery"] == "/khepera_2/battery_state"
    assert manifest["khepera_3.cmd_vel"] == "/khepera_3/cmd_vel"
    assert manifest["turned_over"] == "/khepera4/turned_over"
    assert manifest["target_detection"] == "/target/detection"

    # Virtual RF range gate R_comm=1.2m enforces chain: K1 -- K2 -- K3 (no direct K1-K3 edge)
    edges = {(a, b) for a, b, _ in adapter.get_active_edges()}
    assert ("khepera_1", "khepera_2") in edges or ("khepera_2", "khepera_1") in edges
    assert ("khepera_2", "khepera_3") in edges or ("khepera_3", "khepera_2") in edges
    assert ("khepera_1", "khepera_3") not in edges and ("khepera_3", "khepera_1") not in edges

    # Run independent per-robot ONNX thinking programs
    decisions = adapter.run_local_brain_cycle(dt=0.1)
    assert set(decisions.keys()) == {"khepera_1", "khepera_2", "khepera_3"}
    for rid, (role, fr) in decisions.items():
        assert isinstance(role, RobotRole)
        assert 0.0 <= fr <= 1.0
        # Verify persistent per-robot membrane state updated locally
        assert adapter.brains[rid].u1.shape == (1, 64)

    # Flip khepera_2 -> IMMOBILIZED_RELAY (stays in RF chain as static bridge!)
    adapter.inject_fault("khepera_2", FaultType.RUBBLE_ROLLOVER)
    assert adapter.get_robot_telemetry()["khepera_2"].health == RobotHealthState.IMMOBILIZED_RELAY
    decisions_after = adapter.run_local_brain_cycle(dt=0.1)
    assert decisions_after["khepera_2"][0] == RobotRole.IMMOBILIZED_RELAY
    edges_after = {(a, b) for a, b, _ in adapter.get_active_edges()}
    assert ("khepera_2", "khepera_3") in edges_after or ("khepera_3", "khepera_2") in edges_after
