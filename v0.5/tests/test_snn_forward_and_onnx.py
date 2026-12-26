"""M2 acceptance tests: CT-LIF forward/backward, homeostatic firing rate, ONNX parity & latency."""

from __future__ import annotations

from pathlib import Path

import torch

from neuromesh.baselines.dense_gnn import DenseGNNBaseline
from neuromesh.core.critic import CentralizedCritic
from neuromesh.core.snn_cell import (
    EDGE_FEAT_DIM,
    NODE_FEAT_DIM,
    NeuroMeshSNNCell,
    resolve_lateral_inhibition,
)
from neuromesh.training.collect_demos import collect_demos
from neuromesh.training.export_onnx import (
    export_snn_to_onnx,
    verify_onnx_parity_and_latency,
)
from neuromesh.training.train_bc_dagger import train_dense_gnn_bc, train_snn_bc
from neuromesh.training.train_ctde_ppo import (
    compute_team_reward,
    compute_time_aware_gae,
    should_save_gated_checkpoint,
)

ROOT = Path(__file__).resolve().parent.parent
MOMAIA_YAML = ROOT / "configs" / "momaia_tunnel.yaml"


def test_snn_forward_backward_and_traces() -> None:
    """Pure-PyTorch CT-LIF GINE cell must propagate gradients via ATan surrogate."""
    model = NeuroMeshSNNCell()
    n, e = 10, 18
    x = torch.randn(n, NODE_FEAT_DIM)
    src = torch.arange(e) % n
    dst = (src + 1) % n
    edge_index = torch.stack([src, dst], dim=0)
    edge_attr = torch.rand(e, EDGE_FEAT_DIM)
    u1, u2 = model.init_membranes(n)
    dt = torch.tensor(0.5, dtype=torch.float32)

    out = model.forward_with_traces(x, edge_index, edge_attr, u1, u2, dt)
    assert out["logits"].shape == (n, 4)
    assert out["u1_out"].shape == (n, 64)
    assert out["u2_out"].shape == (n, 64)
    assert out["s2_trace"].shape == (4, n, 64)

    loss = out["logits"].pow(2).mean()
    loss.backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad, "Expected non-zero surrogate gradients through CT-LIF layers"


def test_bc_training_homeostatic_firing_rate_gate() -> None:
    """M2 gate: after Stage 1 BC with homeostatic loss, mean firing rate must lie in [0.10, 0.22]."""
    torch.manual_seed(42)
    episodes = collect_demos(
        MOMAIA_YAML,
        train_seeds=[1000, 1001, 1002],
        fleet_size_range=(10, 14),
        episode_steps=16,
    )
    model = NeuroMeshSNNCell()
    hist = train_snn_bc(
        model,
        episodes,
        epochs=18,
        lr=1e-3,
        chunk_len=8,
        target_firing_rate=0.15,
        lambda_homeo=8.0,
    )
    final_fr = hist["firing_rate"][-1]
    print(f"\n[M2 Gate] BC final acc={hist['acc'][-1]:.3f}, firing_rate={final_fr:.3f}")
    assert 0.10 <= final_fr <= 0.22, f"Firing rate {final_fr:.3f} outside [0.10, 0.22]!"

    # Also verify equal-capacity Dense-GNN ablation trains cleanly on same demos
    dense = DenseGNNBaseline()
    d_hist = train_dense_gnn_bc(dense, episodes, epochs=3, lr=1e-3)
    assert d_hist["loss"][-1] < 10.0


def test_onnx_export_parity_and_cpu_latency(tmp_path: Path) -> None:
    """M2 gate: ONNX opset 17 matches PyTorch within 1e-5 and runs < 1.5 ms on CPU."""
    torch.manual_seed(7)
    model = NeuroMeshSNNCell()
    onnx_path = export_snn_to_onnx(model, tmp_path / "neuromesh_snn.onnx", opset_version=17)
    assert onnx_path.exists()

    max_err, mean_ms = verify_onnx_parity_and_latency(
        model, onnx_path, num_nodes=20, num_edges=44, iters=150
    )
    print(f"\n[M2 Gate] ONNX max_abs_err={max_err:.2e}, CPU latency={mean_ms:.3f} ms/step")
    assert max_err < 1e-5, f"ONNX parity error {max_err:.2e} >= 1e-5"
    assert mean_ms < 1.5, f"ONNX CPU latency {mean_ms:.3f} ms >= 1.5 ms"


def test_critic_gae_and_reward_no_spike_penalty() -> None:
    """Verify centralized critic, time-aware GAE, validation gating, and reward signature."""
    critic = CentralizedCritic()
    x = torch.randn(10, NODE_FEAT_DIM)
    ei = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
    ea = torch.rand(3, EDGE_FEAT_DIM)
    gs = torch.rand(4)
    val = critic(x, ei, ea, gs)
    assert val.ndim == 0

    adv, ret = compute_time_aware_gae(
        rewards=[10.0, 0.0, 50.0],
        values=[5.0, 8.0, 12.0],
        dts=[0.5, 1.0, 0.5],
        dones=[False, False, True],
    )
    assert adv.shape == (3,)
    assert ret.shape == (3,)

    # Invariant #2: reward function has NO spike_count argument
    r = compute_team_reward(
        delta_exfil=1,
        delta_discovered=1,
        delta_portal_area_m2=10.0,
        n_proactive_handoff=1,
        n_thermal_death=0,
        n_partitioned_casualties=0,
        deadhead_dist_m=2.0,
        dt_s=0.5,
    )
    assert r > 60.0

    # Monotone validation gating
    assert should_save_gated_checkpoint(0.8, 1, 0.7, 0)
    assert should_save_gated_checkpoint(0.8, 0, 0.8, 1)
    assert not should_save_gated_checkpoint(0.75, 0, 0.8, 2)


def test_lateral_inhibition_deconfliction() -> None:
    """Higher bid must win contested task claim; lower bid must be inhibited."""
    assigned, inhibited = resolve_lateral_inhibition(
        [("R01", "T_1", 0.4), ("R02", "T_1", 0.85), ("R03", "T_2", 0.6)]
    )
    assert assigned == {"T_1": "R02", "T_2": "R03"}
    assert inhibited == {"R01"}
