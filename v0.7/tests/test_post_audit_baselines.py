"""Post-audit verification tests: GRU-GINE, T-E-AntHocNet, headless imports, and benchmark dry-run."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch

from neuromesh.baselines.gru_gnn import GRUGNNBaseline
from neuromesh.baselines.te_anthocnet import TEAntHocNetBaseline, TEAntHocNetMesh
from neuromesh.core.mesh_plasticity import PlasticityConfig
from neuromesh.core.snn_cell import EDGE_FEAT_DIM, NODE_FEAT_DIM, NeuroMeshSNNCell
from neuromesh.core.types import FaultType
from neuromesh.eval.generate_paper_figs import generate_figures_and_latex
from neuromesh.eval.run_benchmarks import BREAK_EVEN_SPIKE_RATE, DENSE_BITPACKED_BYTES, run_benchmark_suite
from neuromesh.sim.sim_backend import SimBackend

ROOT = Path(__file__).resolve().parent.parent
MOMAIA_YAML = ROOT / "configs" / "momaia_tunnel.yaml"


def test_gru_gnn_forward_parity_and_detach() -> None:
    """GRU-GINE must match NeuroMeshSNNCell role-policy param count within 2% and support CT decay."""
    snn = NeuroMeshSNNCell()
    gru = GRUGNNBaseline(hidden_dim=44)
    snn_params = sum(p.numel() for n, p in snn.named_parameters() if not n.startswith("task_head"))
    gru_params = sum(p.numel() for p in gru.parameters())
    rel_diff = abs(gru_params - snn_params) / snn_params
    assert rel_diff < 0.02, f"Param count mismatch: SNN={snn_params}, GRU-GINE={gru_params}"

    n, e = 10, 18
    x = torch.randn(n, NODE_FEAT_DIM)
    src = torch.arange(e) % n
    dst = (src + 1) % n
    edge_index = torch.stack([src, dst], dim=0)
    edge_attr = torch.rand(e, EDGE_FEAT_DIM)
    h0 = gru.init_hidden(n)
    dt = torch.tensor(0.5, dtype=torch.float32)

    logits, h1 = gru(x, edge_index, edge_attr, h0, dt)
    assert logits.shape == (n, 4)
    assert h1.shape == (n, 44)

    # Detached membrane/hidden carry supports truncated BPTT gradients
    h1_det = h1.detach()
    logits2, _ = gru(x, edge_index, edge_attr, h1_det, dt)
    logits2.pow(2).mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in gru.parameters())


def test_te_anthocnet_diverts_from_hot_and_low_soc_relay() -> None:
    """T-E-AntHocNet must divert traffic away from an overheated/low-SoC relay and recover after fault."""
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=3, seed=1030)
    sim.robots["portal"].x, sim.robots["portal"].y = 2.0, 13.0
    sim.robots["R01"].x, sim.robots["R01"].y = 12.0, 8.0   # Hot/low-SoC relay
    sim.robots["R02"].x, sim.robots["R02"].y = 12.0, 18.0  # Cool/healthy relay
    sim.robots["R03"].x, sim.robots["R03"].y = 22.0, 13.0
    sim.r_comm_m = 15.0
    sim.require_los = False
    sim._edges_dirty = True

    mesh = TEAntHocNetMesh(config=PlasticityConfig(), portal_id="portal")
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, timestamp_s=0.0, dt=0.1, dv_rounds=3)

    sim.robots["R01"].temp_c = 90.0
    sim.robots["R01"].soc = 0.15
    sim.robots["R02"].temp_c = 25.0
    sim.robots["R02"].soc = 0.95
    mesh.update_distance_vectors(sim.robots, rounds=3)
    nxt = mesh.select_next_hop("R03", "portal", sim.robots)
    assert nxt == "R02", f"Expected T-E-AntHocNet to choose cool relay R02, got {nxt}"

    # Kill R02 -> mesh must prune edge and fall back to R01
    sim.inject_fault("R02", FaultType.DEBRIS_IMPACT)
    sim._edges_dirty = True
    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, timestamp_s=3.0, dt=3.0, dv_rounds=3)
    nxt_fallback = mesh.select_next_hop("R03", "portal", sim.robots)
    assert nxt_fallback == "R01"

    # End-to-end baseline wrapper smoke test
    sim2 = SimBackend.from_yaml(MOMAIA_YAML, num_robots=6, seed=1031)
    runner = TEAntHocNetBaseline(sim2, link_drop_prob=0.1)
    for _ in range(10):
        runner.step(dt=0.2, enable_random_faults=False)
    assert sim2.portal_map_coverage() >= 0.0


def test_post_audit_headless_imports_all_packages() -> None:
    """core/, sim/, baselines/, training/, and eval/ must import cleanly without PyQt5 or rclpy."""
    code = (
        "import sys; "
        "import neuromesh.core.mesh_plasticity, neuromesh.core.snn_cell, "
        "neuromesh.core.neuromodulator, neuromesh.sim.sim_backend, "
        "neuromesh.baselines.gru_gnn, neuromesh.baselines.te_anthocnet, "
        "neuromesh.baselines.aodv_greedy, neuromesh.baselines.dense_gnn, "
        "neuromesh.training.train_bc_dagger, neuromesh.training.export_onnx, "
        "neuromesh.eval.run_benchmarks, neuromesh.eval.generate_paper_figs; "
        "assert 'PyQt5' not in sys.modules, 'PyQt5 leaked!'; "
        "assert 'rclpy' not in sys.modules, 'rclpy leaked!'"
    )
    subprocess.check_call([sys.executable, "-c", code])


def test_benchmark_dry_run_pdrop_and_holm_bonferroni(tmp_path: Path) -> None:
    """Verify p_drop sweep, factorial toggles, framed wire bytes, S_bar break-even, and Holm p-values."""
    raw_df, summary_df = run_benchmark_suite(
        map_yamls=[MOMAIA_YAML],
        test_seeds=[9001, 9002],
        out_dir=tmp_path / "results",
        num_robots=6,
        horizon_s=2.0,
        p_drops=[0.0, 0.25],
        variants=["NeuroMesh_Full", "Baseline_GRU_GINE", "Baseline_TE_AntHocNet", "Ablation_NoLateralInhibition"],
        allow_untrained=True,
    )
    assert set(raw_df["p_drop"].unique()) == {0.0, 0.25}
    assert "dense_bitpacked_bytes" in raw_df.columns
    assert float(raw_df["dense_bitpacked_bytes"].iloc[0]) == float(DENSE_BITPACKED_BYTES)
    assert float(raw_df["break_even_spike_rate"].iloc[0]) == BREAK_EVEN_SPIKE_RATE
    assert "wilcoxon_p_holm" in summary_df.columns
    assert "exfil_recall_median" in summary_df.columns
    assert "exfil_recall_iqr" in summary_df.columns

    figs = generate_figures_and_latex(
        tmp_path / "results" / "benchmark_summary.csv",
        tmp_path / "figs",
    )
    assert (tmp_path / "figs" / "fig_exfil_recall.pdf").exists()
    assert (tmp_path / "figs" / "table_benchmarks.tex").exists()
    assert len(figs) >= 5
