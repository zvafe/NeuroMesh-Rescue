"""v0.5 diagnostic experiments:
  1. Exact-vs-Euler integrator dt-invariance (M-09) -> results/integrator_invariance.csv
  2. Efficiency, params, MAC/AC ops, framed wire bytes, PyTorch + ONNX latency (M-02) -> results/efficiency_benchmark.json
  3. Rollover RF attenuation sensitivity sweep (M-06) -> results/rollover_sensitivity.csv
  4. Edge-decay mode ablation symmetric_max vs downstream_to (M-07) -> results/decay_mode_ablation.csv
  5. Seed 9001 real rollout trace for topology visualization -> results/seed9001_traces.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import yaml

from neuromesh.baselines.dense_gnn import DenseGNNBaseline
from neuromesh.baselines.gru_gnn import GRUGNNBaseline
from neuromesh.core.mesh_plasticity import MeshNetwork, PlasticityConfig
from neuromesh.core.snn_cell import (
    EDGE_FEAT_DIM,
    NODE_FEAT_DIM,
    ROLE_ORDER,
    NeuroMeshSNNCell,
    build_local_graph_tensors,
)
from neuromesh.core.types import RobotHealthState
from neuromesh.eval.run_benchmarks import (
    BREAK_EVEN_SPIKE_RATE,
    DENSE_BITPACKED_BYTES,
    FP16_WIRE_BYTES,
    INT8_WIRE_BYTES,
    SPIKE_PAYLOAD_BITPACKED_BYTES,
    WIRE_FRAMING_BYTES,
    _emit_local_packets,
    _run_episode,
    _worker_init,
    _worker_run_job,
    bootstrap_ci95,
    compute_op_breakdown,
    holm_bonferroni,
    rank_biserial_effect_size,
)
from neuromesh.sim.decentralized_executor import DecentralizedExecutor
from neuromesh.sim.sim_backend import SimBackend
from neuromesh.training.export_onnx import (
    verify_dense_onnx_parity,
    verify_gru_onnx_parity,
    verify_onnx_parity_and_latency,
)


def run_integrator_invariance(out_path: Path) -> pd.DataFrame:
    """Compare exact exponential vs. forward Euler for dw/dt = eta*phi - lam_eff*w across dt and jittered dt_k."""
    t_total = 10.0
    w0 = 0.5
    phi_rate = 2.0
    eta = 0.45
    # Test moderate ambient decay and a synthetic stiff rate (lambda=1.2 s^-1,
    # ~4.8-7.2x Eq. 4 at 90 C; eta=0.45, phi_rate=2.0, unclipped [0, 10]) where lam*dt > 1 for large dt.
    regimes = [
        ("nominal_cool", 0.2),
        ("moderate_warm", 0.6),
        ("synthetic_stiff_1p2", 1.2),
    ]
    dts = [0.1, 0.2, 0.5, 1.0]
    rows: list[dict[str, Any]] = []

    def exact_analytic(t: float, lam: float) -> float:
        return w0 * math.exp(-lam * t) + (eta * phi_rate / lam) * (-math.expm1(-lam * t))

    for regime_name, lam_eff in regimes:
        w_true = exact_analytic(t_total, lam_eff)
        for dt in dts:
            n_steps = int(round(t_total / dt))
            w_ex = w0
            w_eu = w0
            max_err_ex = 0.0
            max_err_eu = 0.0
            for step_i in range(n_steps):
                w_ex = MeshNetwork.integrate_stigmergic_weight(w_ex, phi_rate, lam_eff, eta, dt, w_min=0.0, w_max=10.0)
                w_eu = float(np.clip(w_eu + dt * (eta * phi_rate - lam_eff * w_eu), 0.0, 10.0))
                # Use exact integer multiple (no repeated-addition float drift) and pin final endpoint to t_total
                t_cur = t_total if step_i == n_steps - 1 else (step_i + 1) * dt
                wt = exact_analytic(t_cur, lam_eff)
                max_err_ex = max(max_err_ex, abs(w_ex - wt))
                max_err_eu = max(max_err_eu, abs(w_eu - wt))
            final_err_ex = abs(w_ex - w_true)
            final_err_eu = abs(w_eu - w_true)
            max_err_ex = max(max_err_ex, final_err_ex)
            max_err_eu = max(max_err_eu, final_err_eu)
            assert max_err_ex >= final_err_ex, f"max_err_ex {max_err_ex} < final_err_ex {final_err_ex}"
            assert max_err_eu >= final_err_eu, f"max_err_eu {max_err_eu} < final_err_eu {final_err_eu}"
            rows.append(
                {
                    "regime": regime_name,
                    "lam_eff": lam_eff,
                    "dt_label": f"{dt:.1f}",
                    "dt_s": dt,
                    "is_jittered": False,
                    "lam_dt": lam_eff * dt,
                    "w_true_T": w_true,
                    "w_exact_T": w_ex,
                    "w_euler_T": w_eu,
                    "final_abs_err_exact": final_err_ex,
                    "final_abs_err_euler": final_err_eu,
                    "max_abs_err_exact": max_err_ex,
                    "max_abs_err_euler": max_err_eu,
                }
            )

        # Jittered irregular dt_k drawn uniformly in [0.05, 1.0] summing to t_total=10.0
        rng = np.random.default_rng(12345)
        jitter_dts: list[float] = []
        t_acc = 0.0
        while t_acc < t_total - 1e-9:
            step = float(rng.uniform(0.05, 1.0))
            if t_acc + step > t_total:
                step = t_total - t_acc
            jitter_dts.append(step)
            t_acc += step

        w_ex = w0
        w_eu = w0
        max_err_ex = 0.0
        max_err_eu = 0.0
        for step_i, dt_k in enumerate(jitter_dts):
            w_ex = MeshNetwork.integrate_stigmergic_weight(w_ex, phi_rate, lam_eff, eta, dt_k, w_min=0.0, w_max=10.0)
            w_eu = float(np.clip(w_eu + dt_k * (eta * phi_rate - lam_eff * w_eu), 0.0, 10.0))
            t_cur = t_total if step_i == len(jitter_dts) - 1 else math.fsum(jitter_dts[: step_i + 1])
            wt = exact_analytic(t_cur, lam_eff)
            max_err_ex = max(max_err_ex, abs(w_ex - wt))
            max_err_eu = max(max_err_eu, abs(w_eu - wt))
        final_err_ex = abs(w_ex - w_true)
        final_err_eu = abs(w_eu - w_true)
        max_err_ex = max(max_err_ex, final_err_ex)
        max_err_eu = max(max_err_eu, final_err_eu)
        assert max_err_ex >= final_err_ex, f"jitter max_err_ex {max_err_ex} < final_err_ex {final_err_ex}"
        assert max_err_eu >= final_err_eu, f"jitter max_err_eu {max_err_eu} < final_err_eu {final_err_eu}"
        rows.append(
            {
                "regime": regime_name,
                "lam_eff": lam_eff,
                "dt_label": "jittered",
                "dt_s": float(np.mean(jitter_dts)),
                "is_jittered": True,
                "lam_dt": lam_eff * float(np.max(jitter_dts)),
                "w_true_T": w_true,
                "w_exact_T": w_ex,
                "w_euler_T": w_eu,
                "final_abs_err_exact": final_err_ex,
                "final_abs_err_euler": final_err_eu,
                "max_abs_err_exact": max_err_ex,
                "max_abs_err_euler": max_err_eu,
            }
        )

    df = pd.DataFrame(rows)
    assert (df["max_abs_err_exact"] >= df["final_abs_err_exact"]).all()
    assert (df["max_abs_err_euler"] >= df["final_abs_err_euler"]).all()
    df.to_csv(out_path, index=False)
    print(f"[Integrator Invariance] Saved -> {out_path}")
    return df


def _make_1t_ort_session(onnx_path: Path) -> ort.InferenceSession | None:
    if not onnx_path.exists():
        return None
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def run_efficiency_benchmark(
    snn_ckpt: Path,
    dense_ckpt: Path,
    gru_ckpt: Path,
    snn_onnx_path: Path,
    dense_onnx_path: Path,
    gru_onnx_path: Path,
    bench_raw_csv: Path | None,
    traces_json: Path | None,
    out_path: Path,
    iters: int = 1000,
) -> dict[str, Any]:
    """Measure exact params, fixed MAC/AC ops, observed degree, framed wire bytes, and symmetric CPU-PT/CPU-ONNX/CUDA-PT latency."""
    torch.set_num_threads(1)
    snn = NeuroMeshSNNCell()
    snn.load_state_dict(torch.load(snn_ckpt, map_location="cpu", weights_only=True))
    snn.eval()

    dense = DenseGNNBaseline()
    dense.load_state_dict(torch.load(dense_ckpt, map_location="cpu", weights_only=True))
    dense.eval()

    gru = GRUGNNBaseline()
    gru.load_state_dict(torch.load(gru_ckpt, map_location="cpu", weights_only=True))
    gru.eval()

    has_cuda = torch.cuda.is_available()
    cuda_name = torch.cuda.get_device_name(0) if has_cuda else None
    if has_cuda:
        snn_cuda = NeuroMeshSNNCell()
        snn_cuda.load_state_dict(torch.load(snn_ckpt, map_location="cpu", weights_only=True))
        snn_cuda.to("cuda").eval()
        dense_cuda = DenseGNNBaseline()
        dense_cuda.load_state_dict(torch.load(dense_ckpt, map_location="cpu", weights_only=True))
        dense_cuda.to("cuda").eval()
        gru_cuda = GRUGNNBaseline()
        gru_cuda.load_state_dict(torch.load(gru_ckpt, map_location="cpu", weights_only=True))
        gru_cuda.to("cuda").eval()

    # Measured firing rates from benchmark_raw.csv if available
    fr_l1, fr_l2, fr_tot = 0.15, 0.15, 0.15
    if bench_raw_csv is not None and bench_raw_csv.exists():
        bdf = pd.read_csv(bench_raw_csv)
        s_sub = bdf[bdf["variant"] == "NeuroMesh_Full"]
        if not s_sub.empty and "fr_l1" in s_sub.columns:
            fr_l1 = float(s_sub["fr_l1"].mean())
            fr_l2 = float(s_sub["fr_l2"].mean())
            fr_tot = float(s_sub["mean_firing_rate"].mean())

    # Actual observed mean directed node degree from seed 9001 traces
    observed_deg_info: dict[str, Any] = {}
    mean_obs_deg = 4.0
    if traces_json is not None and traces_json.exists():
        tdata = json.loads(traces_json.read_text(encoding="utf-8"))
        degs: list[float] = []
        for mname, tr in tdata.items():
            d_val = tr.get("mean_directed_degree")
            d_snap = tr.get("snapshot_directed_degree")
            observed_deg_info[mname] = {
                "mean_directed_degree_over_horizon": float(d_val) if d_val is not None else None,
                "snapshot_directed_degree_at_t": float(d_snap) if d_snap is not None else None,
            }
            if d_val is not None:
                degs.append(float(d_val))
        if degs:
            mean_obs_deg = float(np.mean(degs))
    observed_deg_info["mean_across_maps"] = mean_obs_deg

    snn_params_total = sum(p.numel() for p in snn.parameters())
    snn_params_role = sum(p.numel() for n, p in snn.named_parameters() if not n.startswith("task_head"))
    dense_params = sum(p.numel() for p in dense.parameters())
    gru_params = sum(p.numel() for p in gru.parameters())

    sess_snn = _make_1t_ort_session(snn_onnx_path)
    sess_dense = _make_1t_ort_session(dense_onnx_path)
    sess_gru = _make_1t_ort_session(gru_onnx_path)

    onnx_parity: dict[str, float | None] = {
        "snn_max_abs_err": verify_onnx_parity_and_latency(snn, snn_onnx_path, iters=20)[0] if snn_onnx_path.exists() else None,
        "dense_gnn_max_abs_err": verify_dense_onnx_parity(dense, dense_onnx_path) if dense_onnx_path.exists() else None,
        "gru_gine_max_abs_err": verify_gru_onnx_parity(gru, gru_onnx_path) if gru_onnx_path.exists() else None,
    }

    sizes = [1, 8, 16, 20, 40]
    lat_results: dict[str, Any] = {}
    lat_cuda_results: dict[str, Any] = {}
    rng = np.random.default_rng(7)

    for n in sizes:
        e = max(1, n * 3 if n > 1 else 1)
        x = torch.from_numpy(rng.standard_normal((n, NODE_FEAT_DIM)).astype(np.float32))
        src = torch.arange(e, dtype=torch.long) % n
        dst = (src + 1) % n if n > 1 else torch.zeros_like(src)
        ei = torch.stack([src, dst], dim=0)
        ea = torch.from_numpy(rng.random((e, EDGE_FEAT_DIM)).astype(np.float32))
        u1, u2 = snn.init_membranes(n)
        h0 = gru.init_hidden(n)
        dt = torch.tensor(0.2, dtype=torch.float32)

        def _time_fn(fn: Any, n_it: int = iters, sync_cuda: bool = False) -> dict[str, float]:
            for _ in range(30):
                fn()
            if sync_cuda:
                torch.cuda.synchronize()
            times_ms = np.empty(n_it, dtype=np.float64)
            for k in range(n_it):
                t0 = time.perf_counter()
                fn()
                if sync_cuda:
                    torch.cuda.synchronize()
                times_ms[k] = (time.perf_counter() - t0) * 1000.0
            q25, med, q75, p95 = np.percentile(times_ms, [25, 50, 75, 95])
            return {
                "median_ms": float(med),
                "iqr_ms": float(q75 - q25),
                "p95_ms": float(p95),
                "mean_ms": float(times_ms.mean()),
            }

        with torch.no_grad():
            pt_snn = _time_fn(lambda: snn(x, ei, ea, u1, u2, dt))
            pt_dense = _time_fn(lambda: dense(x, ei, ea))
            pt_gru = _time_fn(lambda: gru(x, ei, ea, h0, dt))

        entry: dict[str, Any] = {
            "num_nodes": n,
            "num_edges": e,
            "pytorch_snn": pt_snn,
            "pytorch_dense_gnn": pt_dense,
            "pytorch_gru_gine": pt_gru,
        }
        if sess_snn is not None:
            feed_snn = {
                "x": x.numpy(), "edge_index": ei.numpy(), "edge_attr": ea.numpy(),
                "u1_in": u1.numpy(), "u2_in": u2.numpy(), "dt": dt.numpy(),
            }
            entry["onnx_snn"] = _time_fn(lambda: sess_snn.run(None, feed_snn))
        if sess_dense is not None:
            feed_dense = {"x": x.numpy(), "edge_index": ei.numpy(), "edge_attr": ea.numpy()}
            entry["onnx_dense_gnn"] = _time_fn(lambda: sess_dense.run(None, feed_dense))
        if sess_gru is not None:
            feed_gru = {
                "x": x.numpy(), "edge_index": ei.numpy(), "edge_attr": ea.numpy(),
                "h_in": h0.numpy(), "dt": dt.numpy(),
            }
            entry["onnx_gru_gine"] = _time_fn(lambda: sess_gru.run(None, feed_gru))
        lat_results[str(n)] = entry

        cuda_str = "n/a"
        if has_cuda:
            xc, eic, eac = x.cuda(), ei.cuda(), ea.cuda()
            u1c, u2c, h0c, dtc = u1.cuda(), u2.cuda(), h0.cuda(), dt.cuda()
            with torch.no_grad():
                cu_snn = _time_fn(lambda: snn_cuda(xc, eic, eac, u1c, u2c, dtc), sync_cuda=True)
                cu_dense = _time_fn(lambda: dense_cuda(xc, eic, eac), sync_cuda=True)
                cu_gru = _time_fn(lambda: gru_cuda(xc, eic, eac, h0c, dtc), sync_cuda=True)
            lat_cuda_results[str(n)] = {
                "num_nodes": n,
                "num_edges": e,
                "cuda_snn": cu_snn,
                "cuda_dense_gnn": cu_dense,
                "cuda_gru_gine": cu_gru,
            }
            cuda_str = f"SNN={cu_snn['median_ms']:.3f}/D={cu_dense['median_ms']:.3f}/G={cu_gru['median_ms']:.3f}ms"

        s_o = f"{entry['onnx_snn']['median_ms']:.3f}" if "onnx_snn" in entry else "n/a"
        d_o = f"{entry['onnx_dense_gnn']['median_ms']:.3f}" if "onnx_dense_gnn" in entry else "n/a"
        g_o = f"{entry['onnx_gru_gine']['median_ms']:.3f}" if "onnx_gru_gine" in entry else "n/a"
        print(
            f"[Latency N={n:2d}] PT(S/D/G)={pt_snn['median_ms']:.3f}/{pt_dense['median_ms']:.3f}/{pt_gru['median_ms']:.3f}ms | "
            f"ONNX-1T(S/D/G)={s_o}/{d_o}/{g_o}ms | CUDA({cuda_str})"
        )

    # Wire byte sweep across firing rate grid [0.0..0.5]
    gru_h = int(gru.hidden_dim)
    gru_2l_fp16_bytes = int(WIRE_FRAMING_BYTES + 2 * gru_h * 2)   # 19 + 176 = 195 B
    gru_2l_int8_bytes = int(WIRE_FRAMING_BYTES + 2 * gru_h * 1)   # 19 + 88 = 107 B
    gru_1l_fp16_bytes = int(WIRE_FRAMING_BYTES + 1 * gru_h * 2)   # 19 + 88 = 107 B
    fr_grid = np.linspace(0.0, 0.5, 51)
    wire_curve = {
        "fr_grid": [float(v) for v in fr_grid],
        "bitpacked_framed_bytes": [float(DENSE_BITPACKED_BYTES) for _ in fr_grid],
        "int8_framed_bytes": [float(INT8_WIRE_BYTES) for _ in fr_grid],
        "fp16_framed_bytes": [float(FP16_WIRE_BYTES) for _ in fr_grid],
        "gru_2layer_fp16_framed_bytes": [float(gru_2l_fp16_bytes) for _ in fr_grid],
        "gru_2layer_int8_framed_bytes": [float(gru_2l_int8_bytes) for _ in fr_grid],
        "naive_sparse_framed_bytes": [float(WIRE_FRAMING_BYTES + 512.0 * v) for v in fr_grid],
    }

    report = {
        "params": {
            "snn_total": snn_params_total,
            "snn_role_policy": snn_params_role,
            "snn_task_head": snn_params_total - snn_params_role,
            "dense_gnn": dense_params,
            "gru_gine_h44": gru_params,
            "gru_vs_snn_role_rel_diff_pct": 100.0 * abs(gru_params - snn_params_role) / snn_params_role,
        },
        "firing_rates_measured": {
            "fr_l1": fr_l1,
            "fr_l2": fr_l2,
            "fr_total": fr_tot,
            "break_even_spike_rate": BREAK_EVEN_SPIKE_RATE,
            "break_even_derivation": "4 * S_bar * (1 AC / 1 EMAC = 0.667) < 1.0 => S_bar < 0.375",
            "energy_ratio_note": "E_AC/E_MAC = 2/3 (0.667) is a conservative illustrative assumption; Horowitz 2014 reports FP32 add/FMA ~0.20 (0.9 vs 4.6 pJ).",
        },
        "observed_directed_node_degree_seed9001": observed_deg_info,
        "ops_per_node_per_step": compute_op_breakdown(
            hidden_dim=64, num_substeps=4, avg_degree=4.0, fr_l1=fr_l1, fr_l2=fr_l2
        ),
        "ops_per_node_per_step_observed_degree": compute_op_breakdown(
            hidden_dim=64, num_substeps=4, avg_degree=mean_obs_deg, fr_l1=fr_l1, fr_l2=fr_l2
        ),
        "onnx_parity_max_abs_err": onnx_parity,
        "wire_bytes": {
            "header_bytes": 6,
            "neighbor_id_bytes": 1,
            "metadata_edge_attr_fp16_bytes": 12,
            "framing_total_bytes": WIRE_FRAMING_BYTES,
            "bitpacked_l1_l2_4sub_payload_bytes": SPIKE_PAYLOAD_BITPACKED_BYTES,
            "bitpacked_framed_total_bytes": DENSE_BITPACKED_BYTES,
            "int8_single_step_framed_total_bytes": INT8_WIRE_BYTES,
            "fp16_single_step_framed_total_bytes": FP16_WIRE_BYTES,
            "gru_hidden_dim": gru_h,
            "gru_2layer_fp16_framed_bytes": gru_2l_fp16_bytes,
            "gru_2layer_int8_framed_bytes": gru_2l_int8_bytes,
            "gru_1layer_fp16_framed_bytes": gru_1l_fp16_bytes,
            "naive_sparse_index_bytes_per_spike": 1,
            "naive_sparse_index_note": "1 byte per spike event across 512 slots (2 layers x 64 ch x 4 substeps) + 19 B framing; excludes 2-byte/event timestamping.",
            "naive_sparse_at_measured_fr_bytes": float(WIRE_FRAMING_BYTES + 512.0 * fr_tot),
            "sparse_vs_bitpacked_crossover_fr": 64.0 / 512.0,
            "curve": wire_curve,
        },
        "latency_iters": iters,
        "latency_cpu_1thread": lat_results,
        "cuda_device": cuda_name,
        "latency_cuda_pytorch": lat_cuda_results,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[Efficiency] Saved -> {out_path}")
    return report


def run_rollover_sensitivity(
    map_yaml: Path,
    seeds: list[int],
    snn_ckpt: Path,
    dense_ckpt: Path,
    gru_ckpt: Path,
    workers: int,
    out_path: Path,
) -> pd.DataFrame:
    """M-06: Rollover RF attenuation sensitivity sweep on momaia_tunnel (30 seeds)."""
    with map_yaml.open("r", encoding="utf-8") as f:
        sim_cfg = yaml.safe_load(f)

    drop_penalties = [0.0, 0.15, 0.30]
    range_scales = [1.0, 0.7, 0.5]
    jobs: list[dict[str, Any]] = []
    for pen in drop_penalties:
        for rsc in range_scales:
            for variant in ("NeuroMesh_Full", "Ablation_NoRelayReuse"):
                for s in seeds:
                    jobs.append(
                        {
                            "variant": variant,
                            "sim_cfg": sim_cfg,
                            "seed": s,
                            "num_robots": 16,
                            "horizon_s": None,
                            "dt": 0.2,
                            "p_drop": 0.10,
                            "relay_drop_penalty": pen,
                            "relay_range_scale": rsc,
                        }
                    )

    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        initializer=_worker_init,
        initargs=(str(snn_ckpt), None, str(dense_ckpt), str(gru_ckpt), False),
    ) as ex:
        recs = list(ex.map(_worker_run_job, jobs))
    raw = pd.DataFrame(recs)

    # Summarize per (relay_drop_penalty, relay_range_scale, variant)
    from scipy.stats import wilcoxon

    sum_rows: list[dict[str, Any]] = []
    for (pen, rsc), gdf in raw.groupby(["relay_drop_penalty", "relay_range_scale"]):
        f_df = gdf[gdf["variant"] == "NeuroMesh_Full"].sort_values("seed")
        n_df = gdf[gdf["variant"] == "Ablation_NoRelayReuse"].sort_values("seed")
        for var, vdf in (("NeuroMesh_Full", f_df), ("Ablation_NoRelayReuse", n_df)):
            vals = vdf["exfil_recall"].to_numpy(dtype=np.float64)
            covs = vdf["portal_coverage"].to_numpy(dtype=np.float64)
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            ci_lo, ci_hi = bootstrap_ci95(vals, n_boot=10000, seed=42)
            p_raw = float("nan")
            r_eff = float("nan")
            if var == "Ablation_NoRelayReuse":
                fx = f_df["exfil_recall"].to_numpy(dtype=np.float64)
                r_eff = rank_biserial_effect_size(fx, vals)
                p_raw = 1.0 if np.allclose(fx - vals, 0.0) else float(wilcoxon(fx, vals).pvalue)
            sum_rows.append(
                {
                    "relay_drop_penalty": float(pen),
                    "relay_range_scale": float(rsc),
                    "variant": var,
                    "n_seeds": int(len(vals)),
                    "exfil_recall_median": float(med),
                    "exfil_recall_iqr": float(q75 - q25),
                    "exfil_recall_ci95_lo": ci_lo,
                    "exfil_recall_ci95_hi": ci_hi,
                    "exfil_recall_mean": float(vals.mean()),
                    "portal_coverage_median": float(np.median(covs)),
                    "thermal_deaths_median": float(vdf["thermal_deaths"].median()),
                    "rollover_sos_mean": float(vdf["rollover_sos"].mean()),
                    "wilcoxon_p_vs_full": p_raw,
                    "r_biserial_vs_full": r_eff,
                }
            )
    sdf = pd.DataFrame(sum_rows)
    # Apply Holm across the 9 NoRelayReuse tests
    mask = sdf["variant"] == "Ablation_NoRelayReuse"
    sdf["wilcoxon_p_holm"] = float("nan")
    sdf.loc[mask, "wilcoxon_p_holm"] = holm_bonferroni(sdf.loc[mask, "wilcoxon_p_vs_full"].tolist())
    sdf.to_csv(out_path, index=False)
    raw.to_csv(out_path.with_name("rollover_sensitivity_raw.csv"), index=False)
    print(f"[Rollover Sensitivity] {len(jobs)} runs in {time.perf_counter() - t0:.1f}s -> {out_path}")
    return sdf


def run_decay_mode_ablation(
    map_yaml: Path,
    seeds: list[int],
    snn_ckpt: Path,
    dense_ckpt: Path,
    gru_ckpt: Path,
    workers: int,
    out_path: Path,
) -> pd.DataFrame:
    """M-07: Edge-decay mode ablation symmetric_max vs. downstream_to on momaia_tunnel (30 seeds)."""
    with map_yaml.open("r", encoding="utf-8") as f:
        sim_cfg = yaml.safe_load(f)

    jobs: list[dict[str, Any]] = []
    for p_drop in (0.0, 0.10):
        for mode in ("symmetric_max", "downstream_to"):
            for s in seeds:
                jobs.append(
                    {
                        "variant": "NeuroMesh_Full",
                        "sim_cfg": sim_cfg,
                        "seed": s,
                        "num_robots": 16,
                        "horizon_s": None,
                        "dt": 0.2,
                        "p_drop": p_drop,
                        "decay_mode": mode,
                    }
                )

    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        initializer=_worker_init,
        initargs=(str(snn_ckpt), None, str(dense_ckpt), str(gru_ckpt), False),
    ) as ex:
        recs = list(ex.map(_worker_run_job, jobs))
    raw = pd.DataFrame(recs)

    from scipy.stats import wilcoxon

    sum_rows: list[dict[str, Any]] = []
    for p_drop, gdf in raw.groupby("p_drop"):
        s_df = gdf[gdf["decay_mode"] == "symmetric_max"].sort_values("seed")
        d_df = gdf[gdf["decay_mode"] == "downstream_to"].sort_values("seed")
        for mode, mdf in (("symmetric_max", s_df), ("downstream_to", d_df)):
            vals = mdf["exfil_recall"].to_numpy(dtype=np.float64)
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            ci_lo, ci_hi = bootstrap_ci95(vals, n_boot=10000, seed=42)
            p_val = float("nan")
            r_eff = float("nan")
            if mode == "downstream_to":
                sx = s_df["exfil_recall"].to_numpy(dtype=np.float64)
                r_eff = rank_biserial_effect_size(sx, vals)
                p_val = 1.0 if np.allclose(sx - vals, 0.0) else float(wilcoxon(sx, vals).pvalue)
            sum_rows.append(
                {
                    "p_drop": float(p_drop),
                    "decay_mode": mode,
                    "n_seeds": int(len(vals)),
                    "exfil_recall_median": float(med),
                    "exfil_recall_iqr": float(q75 - q25),
                    "exfil_recall_ci95_lo": ci_lo,
                    "exfil_recall_ci95_hi": ci_hi,
                    "portal_coverage_median": float(mdf["portal_coverage"].median()),
                    "relay_load_gini_median": float(mdf["relay_load_gini"].median()),
                    "thermal_deaths_median": float(mdf["thermal_deaths"].median()),
                    "wilcoxon_p_vs_sym": p_val,
                    "r_biserial_vs_sym": r_eff,
                }
            )
    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(out_path, index=False)
    raw.to_csv(out_path.with_name("decay_mode_ablation_raw.csv"), index=False)
    print(f"[Decay Mode Ablation] {len(jobs)} runs in {time.perf_counter() - t0:.1f}s -> {out_path}")
    return sdf


def capture_seed9001_traces(
    map_yamls: list[Path],
    snn_ckpt: Path,
    out_path: Path,
    horizon_s: float = 120.0,
    dt: float = 0.2,
) -> dict[str, Any]:
    """Capture real robot, relay, fire, rubble, edge, and casualty positions at seed 9001."""
    torch.set_num_threads(1)
    snn = NeuroMeshSNNCell()
    snn.load_state_dict(torch.load(snn_ckpt, map_location="cpu", weights_only=True))
    snn.eval()

    traces: dict[str, Any] = {}
    for myaml in map_yamls:
        with myaml.open("r", encoding="utf-8") as f:
            sim_cfg = yaml.safe_load(f)
        pcfg = PlasticityConfig.from_config(sim_cfg)
        mesh = MeshNetwork(config=pcfg, portal_id="portal")
        sim = SimBackend(sim_cfg, num_robots=16, seed=9001, mesh=mesh)
        rng = np.random.default_rng(9001 + 505)
        executor = DecentralizedExecutor(seed=9001 + 613)
        mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, 0.0, dt, rng=rng, dv_rounds=2)

        def _on_ack(rid: str, cid: str) -> None:
            ctrl = sim.controllers.get(rid)
            if ctrl is not None:
                ctrl.mark_casualty_exfiltrated(cid)

        prev_ids: list[str] = []
        u1_mem = torch.empty((0, snn.hidden_dim))
        u2_mem = torch.empty((0, snn.hidden_dim))
        n_steps = int(round(horizon_s / dt))
        trajs: dict[str, list[list[float]]] = {rid: [] for rid in sim.robots if not sim.robots[rid].is_portal}
        sum_dir_edges = 0
        sum_radio_nodes = 0

        for k in range(n_steps):
            evs = sim.step(dt=dt, enable_random_faults=True)
            if evs:
                executor.register_fault_events(evs, sim)
            mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, sim.time_s, dt, rng=rng)
            _emit_local_packets(sim, mesh)
            mesh.route_packets(
                sim.robots,
                portal_belief_merge_cb=sim.portal_belief_map.merge_patch,
                portal_casualty_cb=sim.record_portal_casualty,
                casualty_ack_cb=_on_ack,
                rng=rng,
            )
            mesh.update_stigmergic_weights(sim.robots, dt)
            node_ids, x, ei, ea = build_local_graph_tensors(
                sim.robots, mesh, sim.tunnel_map.width_m, sim.tunnel_map.height_m,
                sim.r_comm_m, sim.hazard_field.ambient_temp_c, sim.hazard_field.temp_lethal_c,
                controllers=sim.controllers,
            )
            # Count real directed edges (exclude single self-loop placeholder when disconnected)
            live_dir = sum(
                2 for e in mesh.edges.values()
                if e.liveness >= mesh.config.theta_dead and e.src_id in node_ids and e.dst_id in node_ids
            )
            sum_dir_edges += live_dir
            sum_radio_nodes += len(node_ids)
            with torch.no_grad():
                u1_in = torch.zeros((len(node_ids), snn.hidden_dim))
                u2_in = torch.zeros((len(node_ids), snn.hidden_dim))
                pm = {r: i for i, r in enumerate(prev_ids)}
                for i, r in enumerate(node_ids):
                    if r in pm:
                        u1_in[i] = u1_mem[pm[r]]
                        u2_in[i] = u2_mem[pm[r]]
                logits, u1_out, u2_out, _ = snn(x, ei, ea, u1_in, u2_in, torch.tensor(dt))
                prev_ids, u1_mem, u2_mem = node_ids, u1_out, u2_out
            pred_roles = {
                rid: ROLE_ORDER[int(logits[idx].argmax().item())]
                for idx, rid in enumerate(node_ids)
                if sim.robots[rid].is_mobile
            }
            executor.apply_roles(sim, mesh, pred_roles)
            if k % 10 == 0:
                for rid in trajs:
                    r = sim.robots[rid]
                    trajs[rid].append([round(r.x, 2), round(r.y, 2)])

        # Snapshot at t = horizon_s
        robots_snap = [
            {
                "id": rid,
                "x": round(r.x, 2),
                "y": round(r.y, 2),
                "health": r.health.value,
                "role": r.role.value,
                "is_portal": r.is_portal,
                "temp_c": round(r.temp_c, 1),
            }
            for rid, r in sim.robots.items()
        ]
        edges_snap = [
            {"a": e.src_id, "b": e.dst_id, "w": round(e.weight, 3), "L": round(e.liveness, 3)}
            for e in mesh.edges.values()
        ]
        fires_snap = [
            {
                "x": f.x, "y": f.y, "base_temp_c": f.base_temp_c, "max_temp_c": f.max_temp_c,
                "sigma_x": f.sigma_x, "sigma_y": f.sigma_y, "growth_rate_per_s": f.growth_rate_per_s,
            }
            for f in sim.hazard_field.fires
        ]
        rubble_snap = [{"x": z.x, "y": z.y, "rx": z.rx, "ry": z.ry} for z in sim.hazard_field.rubble_zones]
        cas_snap = [
            {"id": c.casualty_id, "x": round(c.x, 2), "y": round(c.y, 2), "exfiltrated": c.exfiltrated}
            for c in sim.ground_truth_casualties.values()
        ]
        live_radio_snap = sum(1 for r in sim.robots.values() if r.is_radio_active)
        mean_dir_deg = float(sum_dir_edges / max(1, sum_radio_nodes))
        snap_dir_deg = float((2 * len(edges_snap)) / max(1, live_radio_snap))
        traces[sim.tunnel_map.name] = {
            "map_yaml": str(myaml),
            "seed": 9001,
            "t_s": sim.time_s,
            "portal_xy": list(sim.tunnel_map.portal_xy),
            "mean_directed_degree": mean_dir_deg,
            "snapshot_directed_degree": snap_dir_deg,
            "robots": robots_snap,
            "edges": edges_snap,
            "fires": fires_snap,
            "rubble": rubble_snap,
            "casualties": cas_snap,
            "trajectories": trajs,
        }
        print(
            f"[Seed 9001 Trace] {sim.tunnel_map.name}: mean_directed_degree={mean_dir_deg:.3f}, "
            f"snapshot_directed_degree={snap_dir_deg:.3f}"
        )

    out_path.write_text(json.dumps(traces, indent=2) + "\n", encoding="utf-8")
    print(f"[Seed 9001 Traces] Saved -> {out_path}")
    return traces


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v0.7 diagnostic experiments")
    parser.add_argument("--snn-ckpt", required=True)
    parser.add_argument("--dense-ckpt", required=True)
    parser.add_argument("--gru-ckpt", required=True)
    parser.add_argument("--onnx", default="checkpoints/neuromesh_snn.onnx")
    parser.add_argument("--dense-onnx", default="checkpoints/dense_gnn.onnx")
    parser.add_argument("--gru-onnx", default="checkpoints/gru_gine.onnx")
    parser.add_argument("--bench-raw", default="results/benchmark_raw.csv")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--skip-rollover", action="store_true")
    parser.add_argument("--skip-decay", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    momaia = Path("configs/momaia_tunnel.yaml")
    mine = Path("configs/branching_mine.yaml")
    seeds = list(range(9001, 9031))

    run_integrator_invariance(out_dir / "integrator_invariance.csv")
    traces_path = out_dir / "seed9001_traces.json"
    capture_seed9001_traces([momaia, mine], Path(args.snn_ckpt), traces_path)
    run_efficiency_benchmark(
        Path(args.snn_ckpt),
        Path(args.dense_ckpt),
        Path(args.gru_ckpt),
        Path(args.onnx),
        Path(args.dense_onnx),
        Path(args.gru_onnx),
        Path(args.bench_raw) if args.bench_raw else None,
        traces_path,
        out_dir / "efficiency_benchmark.json",
        iters=args.iters,
    )
    if not args.skip_rollover:
        run_rollover_sensitivity(
            momaia, seeds, Path(args.snn_ckpt), Path(args.dense_ckpt), Path(args.gru_ckpt),
            args.workers, out_dir / "rollover_sensitivity.csv",
        )
    if not args.skip_decay:
        run_decay_mode_ablation(
            momaia, seeds, Path(args.snn_ckpt), Path(args.dense_ckpt), Path(args.gru_ckpt),
            args.workers, out_dir / "decay_mode_ablation.csv",
        )


if __name__ == "__main__":
    main()
