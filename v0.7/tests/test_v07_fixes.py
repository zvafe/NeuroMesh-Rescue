"""v0.7 regression tests:
  - B-08: train_ctde_ppo.py uses sub_dt=0.1 so sub_steps * sub_dt == epoch_dt (5 * 0.1 == 0.5),
          and rejects non-divisible sub_dt (e.g., 0.2 where round(0.5 / 0.2) == 2 != 2.5).
  - M-15(1): te_anthocnet.py emits MAP_PATCH and CASUALTY_REPORT packets with ttl=16.
  - M-13: 2-layer GRU-GINE (h=44) framed wire bytes report FP16=195 B, INT8=107 B, 1-layer FP16=107 B.
  - M-14: integrator_invariance uses synthetic_stiff_1p2 label (no stiff_hot_90C).
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import pytest
import yaml

from neuromesh.baselines.gru_gnn import GRUGNNBaseline
from neuromesh.baselines.te_anthocnet import TEAntHocNetBaseline
from neuromesh.core.critic import CentralizedCritic
from neuromesh.core.snn_cell import NeuroMeshSNNCell
from neuromesh.core.types import PacketType, TargetSighting
from neuromesh.eval.run_benchmarks import WIRE_FRAMING_BYTES
from neuromesh.sim.sim_backend import SimBackend
from neuromesh.training.train_ctde_ppo import _eval_actor_on_seeds, run_ppo_training
from scripts.run_v05_diagnostics import run_efficiency_benchmark, run_integrator_invariance

ROOT = Path(__file__).resolve().parent.parent
MOMAIA_YAML = ROOT / "configs" / "momaia_tunnel.yaml"
TRAIN_YAML = ROOT / "configs" / "train_default.yaml"


def test_ppo_sub_dt_default_and_exact_timebase() -> None:
    sig_eval = inspect.signature(_eval_actor_on_seeds)
    sig_run = inspect.signature(run_ppo_training)
    assert math.isclose(sig_eval.parameters["epoch_dt"].default, 0.5, abs_tol=1e-12)
    assert math.isclose(sig_eval.parameters["sub_dt"].default, 0.1, abs_tol=1e-12)
    assert math.isclose(sig_run.parameters["epoch_dt"].default, 0.5, abs_tol=1e-12)
    assert math.isclose(sig_run.parameters["sub_dt"].default, 0.1, abs_tol=1e-12)

    sub_steps = max(1, int(round(sig_run.parameters["epoch_dt"].default / sig_run.parameters["sub_dt"].default)))
    assert sub_steps == 5
    assert math.isclose(sub_steps * sig_run.parameters["sub_dt"].default, sig_run.parameters["epoch_dt"].default, abs_tol=1e-9)

    with MOMAIA_YAML.open("r", encoding="utf-8") as f:
        sim_cfg = yaml.safe_load(f)
    with TRAIN_YAML.open("r", encoding="utf-8") as f:
        tcfg = yaml.safe_load(f)

    actor = NeuroMeshSNNCell()
    critic = CentralizedCritic()
    # sub_dt=0.2 with epoch_dt=0.5 triggers the exact divisibility assertion (no silent round(2.5)==2!)
    with pytest.raises(AssertionError, match="sub_steps \\* sub_dt"):
        _eval_actor_on_seeds(actor, sim_cfg, val_seeds=[2000], num_robots=2, horizon_s=1.0, epoch_dt=0.5, sub_dt=0.2)
    with pytest.raises(AssertionError, match="sub_steps \\* sub_dt"):
        run_ppo_training(actor, critic, sim_cfg, tcfg, iters=1, episodes_per_iter=1, val_seeds=[2000], num_robots=2, horizon_s=1.0, epoch_dt=0.5, sub_dt=0.2)


def test_te_anthocnet_emits_packets_with_ttl_16() -> None:
    sim = SimBackend.from_yaml(MOMAIA_YAML, num_robots=3, seed=2701)
    runner = TEAntHocNetBaseline(sim)
    r = sim.robots["R01"]
    ctrl = sim.controllers["R01"]

    # Record every packet created via mesh.new_packet
    captured_ttls: dict[PacketType, list[int]] = {}
    orig_new_packet = runner.mesh.new_packet

    def _spy_new_packet(packet_type: PacketType, *args, **kwargs):
        pkt = orig_new_packet(packet_type, *args, **kwargs)
        captured_ttls.setdefault(packet_type, []).append(pkt.ttl)
        return pkt

    runner.mesh.new_packet = _spy_new_packet  # type: ignore[method-assign]

    # Seed an unexfiltrated casualty sighting on R01 so CASUALTY_REPORT is emitted
    sighting = TargetSighting(
        casualty_id="C_TEST",
        x=r.x,
        y=r.y,
        confidence=0.95,
        dwell_s=1.0,
        detected_by="R01",
        timestamp_s=0.0,
    )
    ctrl.local_casualties["C_TEST"] = sighting
    ctrl.unexfiltrated_ids.add("C_TEST")

    runner.step(dt=0.2, enable_random_faults=False)

    assert PacketType.MAP_PATCH in captured_ttls, "Expected MAP_PATCH emission"
    assert all(ttl == 16 for ttl in captured_ttls[PacketType.MAP_PATCH]), captured_ttls[PacketType.MAP_PATCH]
    assert PacketType.CASUALTY_REPORT in captured_ttls, "Expected CASUALTY_REPORT emission"
    assert all(ttl == 16 for ttl in captured_ttls[PacketType.CASUALTY_REPORT]), captured_ttls[PacketType.CASUALTY_REPORT]


def test_gru_gine_wire_bytes_and_integrator_label(tmp_path: Path) -> None:
    gru = GRUGNNBaseline()
    h = int(gru.hidden_dim)
    assert h == 44
    assert WIRE_FRAMING_BYTES + 2 * h * 2 == 195
    assert WIRE_FRAMING_BYTES + 2 * h * 1 == 107
    assert WIRE_FRAMING_BYTES + 1 * h * 2 == 107

    # Check integrator label rename (M-14)
    idf = run_integrator_invariance(tmp_path / "integrator_invariance.csv")
    assert "synthetic_stiff_1p2" in set(idf["regime"])
    assert "stiff_hot_90C" not in set(idf["regime"])

    # Check efficiency_benchmark.json wire_bytes fields via actual function (M-13)
    eff_path = ROOT / "results" / "efficiency_benchmark.json"
    snn_ckpt = ROOT / "checkpoints" / "neuromesh_snn_ppo.pt"
    dense_ckpt = ROOT / "checkpoints" / "dense_gnn_bc.pt"
    gru_ckpt = ROOT / "checkpoints" / "gru_gine_bc.pt"
    if eff_path.exists():
        eff = json.loads(eff_path.read_text(encoding="utf-8"))
        wb = eff["wire_bytes"]
        if "gru_2layer_fp16_framed_bytes" in wb:
            assert wb["gru_2layer_fp16_framed_bytes"] == 195
            assert wb["gru_2layer_int8_framed_bytes"] == 107
            assert wb["gru_1layer_fp16_framed_bytes"] == 107
            assert wb["naive_sparse_index_bytes_per_spike"] == 1
            return
    # Fallback: run minimal 1-iter benchmark into tmp_path
    rep = run_efficiency_benchmark(
        snn_ckpt, dense_ckpt, gru_ckpt,
        tmp_path / "missing.onnx", tmp_path / "missing.onnx", tmp_path / "missing.onnx",
        None, None, tmp_path / "eff.json", iters=2,
    )
    wb = rep["wire_bytes"]
    assert wb["gru_2layer_fp16_framed_bytes"] == 195
    assert wb["gru_2layer_int8_framed_bytes"] == 107
    assert wb["gru_1layer_fp16_framed_bytes"] == 107
    assert wb["naive_sparse_index_bytes_per_spike"] == 1
