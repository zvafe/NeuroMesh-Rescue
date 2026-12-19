"""Multi-seed benchmark runner with post-audit baselines, p_drop sweep, ablations, and Holm-Bonferroni stats."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import wilcoxon

from neuromesh.baselines.aodv_greedy import AODVGreedyBaseline
from neuromesh.baselines.dense_gnn import DenseGNNBaseline
from neuromesh.baselines.gru_gnn import GRUGNNBaseline
from neuromesh.baselines.te_anthocnet import TEAntHocNetBaseline
from neuromesh.core.mesh_plasticity import MeshNetwork, PlasticityConfig
from neuromesh.core.snn_cell import (
    ROLE_ORDER,
    NeuroMeshSNNCell,
    build_local_graph_tensors,
)
from neuromesh.core.types import PacketType, RobotHealthState, RobotRole
from neuromesh.sim.oracle_teacher import OracleTeacher
from neuromesh.sim.sim_backend import SimBackend

# Conservative operand-dominated break-even threshold for T_sub=4, 1 AC = 0.667 EMAC:
BREAK_EVEN_SPIKE_RATE = 0.375
DENSE_BITPACKED_BYTES = 32   # 64 ch x 1 bit x 4 substeps
FP16_WIRE_BYTES = 128        # 64 ch x 16 bits
INT8_WIRE_BYTES = 64         # 64 ch x 8 bits

VARIANTS = (
    "NeuroMesh_Full",
    "Ablation_FixedWeight",
    "Ablation_NoRelayReuse",
    "Ablation_NoThermalRotation",
    "Ablation_NoLateralInhibition",
    "Ablation_DenseGNN",
    "Baseline_GRU_GINE",
    "Baseline_TE_AntHocNet",
    "Baseline_AODV_Greedy",
    "Baseline_Global_Oracle",
)


def bootstrap_ci95(
    values: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Non-parametric bootstrapped 95% CI around the median."""
    if values.size == 0:
        return (0.0, 0.0)
    if values.size == 1:
        v = float(values[0])
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    medians = np.median(values[idx], axis=1)
    lo, hi = np.percentile(medians, [2.5, 97.5])
    return (float(lo), float(hi))


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down correction to a list of raw p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = [(i, p) for i, p in enumerate(p_values) if np.isfinite(p)]
    if not indexed:
        return list(p_values)
    indexed.sort(key=lambda pair: pair[1])
    k = len(indexed)
    corrected = list(p_values)
    running_max = 0.0
    for rank, (orig_i, p_raw) in enumerate(indexed):
        adj = min(1.0, p_raw * (k - rank))
        running_max = max(running_max, adj)
        corrected[orig_i] = running_max
    return corrected


def _payload_accounting(mean_fr: float) -> dict[str, float]:
    naive_sparse_bytes = 64.0 * 4.0 * mean_fr  # 1-byte index per spike across 64ch x 4 substeps
    ac_mac_upper_bound = (BREAK_EVEN_SPIKE_RATE / mean_fr) if mean_fr > 1e-6 else 0.0
    return {
        "break_even_spike_rate": BREAK_EVEN_SPIKE_RATE,
        "analytical_ac_emac_gain_ub": float(ac_mac_upper_bound),
        "dense_bitpacked_bytes": float(DENSE_BITPACKED_BYTES),
        "fp16_wire_bytes": float(FP16_WIRE_BYTES),
        "int8_wire_bytes": float(INT8_WIRE_BYTES),
        "naive_sparse_index_bytes": float(naive_sparse_bytes),
    }


def _run_episode(
    variant: str,
    sim_cfg: dict[str, Any],
    seed: int,
    num_robots: int = 16,
    horizon_s: float = 90.0,
    dt: float = 0.2,
    p_drop: float = 0.0,
    disable_plasticity: bool = False,
    disable_thermal_rotation: bool = False,
    disable_relay_reuse: bool = False,
    disable_lateral_inhibition: bool = False,
    snn_model: NeuroMeshSNNCell | None = None,
    dense_model: DenseGNNBaseline | None = None,
    gru_model: GRUGNNBaseline | None = None,
) -> dict[str, Any]:
    sim = SimBackend(sim_cfg, num_robots=num_robots, seed=seed)
    n_steps = max(1, int(round(horizon_s / dt)))
    rng = np.random.default_rng(seed + 505)

    eff_no_plasticity = disable_plasticity or (variant == "Ablation_FixedWeight")
    eff_no_relay = disable_relay_reuse or (variant == "Ablation_NoRelayReuse")
    eff_no_thermal = disable_thermal_rotation or (variant == "Ablation_NoThermalRotation")
    eff_no_lat = disable_lateral_inhibition or (variant == "Ablation_NoLateralInhibition")

    if variant in ("Baseline_AODV_Greedy", "Baseline_TE_AntHocNet"):
        if variant == "Baseline_AODV_Greedy":
            runner: Any = AODVGreedyBaseline(sim, relay_reuse_enabled=not eff_no_relay)
            runner.mesh.config.link_drop_prob = float(p_drop)
        else:
            runner = TEAntHocNetBaseline(
                sim,
                relay_reuse_enabled=not eff_no_relay,
                link_drop_prob=float(p_drop),
                proactive_thermal_rotation=not eff_no_thermal,
            )
        t80: float | None = None
        t100: float | None = None
        for _ in range(n_steps):
            runner.step(dt=dt, enable_random_faults=True)
            rec = sim.exfiltrated_recall()
            if t80 is None and rec >= 0.8:
                t80 = sim.time_s
            if t100 is None and rec >= 1.0:
                t100 = sim.time_s
        exfil = len(sim.portal_casualties)
        robot_ids = [rid for rid, r in sim.robots.items() if not r.is_portal]
        thermal_deaths = sum(
            1 for ev in sim.fault_events if ev.fault_type.value == "THERMAL_BURNOUT"
        )
        return {
            "variant": variant,
            "map": sim.tunnel_map.name,
            "seed": seed,
            "p_drop": float(p_drop),
            "exfil_recall": sim.exfiltrated_recall(),
            "portal_coverage": sim.portal_map_coverage(),
            "t80_s": t80 if t80 is not None else horizon_s,
            "t100_s": t100 if t100 is not None else horizon_s,
            "fault_recovery_latency_s": 0.0,
            "thermal_deaths": thermal_deaths,
            "relay_load_gini": runner.mesh.relay_load_gini(robot_ids, sim.robots),
            "mean_firing_rate": 0.0,
            "inference_latency_ms": 0.0,
            "packets_per_exfil_cas": runner.mesh.total_packets_routed / max(1, exfil),
            **_payload_accounting(0.0),
        }

    pcfg = PlasticityConfig.from_config(sim_cfg)
    pcfg.link_drop_prob = float(p_drop)
    if eff_no_plasticity:
        pcfg.plasticity_enabled = False
    if eff_no_relay:
        pcfg.relay_reuse_enabled = False

    mesh = MeshNetwork(config=pcfg, portal_id=sim.portal_id)
    oracle = OracleTeacher(thermal_rotate_frac=2.0 if eff_no_thermal else 0.72)
    is_oracle = variant == "Baseline_Global_Oracle"
    is_dense = variant == "Ablation_DenseGNN"
    is_gru = variant == "Baseline_GRU_GINE"

    snn = snn_model if snn_model is not None else NeuroMeshSNNCell()
    dense = dense_model if dense_model is not None else DenseGNNBaseline()
    gru = gru_model if gru_model is not None else GRUGNNBaseline()
    snn.eval()
    dense.eval()
    gru.eval()

    prev_ids: list[str] = []
    u1_mem = torch.empty((0, snn.hidden_dim))
    u2_mem = torch.empty((0, snn.hidden_dim))
    h_mem = torch.empty((0, gru.hidden_dim))
    fr_samples: list[float] = []
    inf_ms_samples: list[float] = []
    t80 = None
    t100 = None
    fault_rec_latencies: list[float] = []
    pending_fault_t: float | None = None

    for _ in range(n_steps):
        new_faults = sim.step(dt=dt, enable_random_faults=True)
        if new_faults and pending_fault_t is None:
            pending_fault_t = sim.time_s

        mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, sim.time_s, dt)

        for rid, robot in sim.robots.items():
            if robot.is_portal or robot.health == RobotHealthState.DEAD:
                continue
            ctrl = sim.controllers[rid]
            patch = sim.get_local_occupancy_patch(rid)
            if patch is not None and len(patch) > 0:
                if is_oracle:
                    sim.portal_belief_map.merge_patch(patch)
                else:
                    mesh.enqueue_packet(
                        mesh.new_packet(
                            PacketType.MAP_PATCH, rid, sim.portal_id, sim.time_s, payload={"patch": patch}
                        )
                    )
            for cid in list(ctrl.unexfiltrated_ids):
                sighting = ctrl.local_casualties.get(cid)
                if sighting is not None:
                    if is_oracle:
                        sim.record_portal_casualty(sighting)
                    else:
                        mesh.enqueue_packet(
                            mesh.new_packet(
                                PacketType.CASUALTY_REPORT,
                                rid,
                                sim.portal_id,
                                sim.time_s,
                                payload={"sighting": sighting},
                            )
                        )

        if not is_oracle:
            mesh.route_packets(
                sim.robots,
                portal_belief_merge_cb=sim.portal_belief_map.merge_patch,
                portal_casualty_cb=sim.record_portal_casualty,
                rng=rng,
            )
            mesh.update_stigmergic_weights(sim.robots, dt)

        decisions = oracle.plan(sim)
        portal_xy = sim.get_portal_xy()

        if is_oracle:
            for rid, dec in decisions.items():
                if sim.robots[rid].is_mobile:
                    sim.send_waypoint_goal(rid, dec.goal_xy[0], dec.goal_xy[1], dec.role.value)
        else:
            node_ids, x, edge_index, edge_attr = build_local_graph_tensors(
                sim.robots,
                mesh,
                sim.tunnel_map.width_m,
                sim.tunnel_map.height_m,
                sim.r_comm_m,
                sim.hazard_field.ambient_temp_c,
                sim.hazard_field.temp_lethal_c,
                controllers=sim.controllers,
            )
            t_inf0 = time.perf_counter()
            with torch.no_grad():
                if is_dense:
                    logits = dense(x, edge_index, edge_attr)
                elif is_gru:
                    h_in = torch.zeros((len(node_ids), gru.hidden_dim))
                    prev_map = {rid: i for i, rid in enumerate(prev_ids)}
                    for i, rid in enumerate(node_ids):
                        if rid in prev_map:
                            h_in[i] = h_mem[prev_map[rid]]
                    logits, h_out = gru(
                        x, edge_index, edge_attr, h_in, torch.tensor(dt, dtype=torch.float32)
                    )
                    prev_ids, h_mem = node_ids, h_out
                else:
                    u1_in = torch.zeros((len(node_ids), snn.hidden_dim))
                    u2_in = torch.zeros((len(node_ids), snn.hidden_dim))
                    prev_map = {rid: i for i, rid in enumerate(prev_ids)}
                    for i, rid in enumerate(node_ids):
                        if rid in prev_map:
                            u1_in[i] = u1_mem[prev_map[rid]]
                            u2_in[i] = u2_mem[prev_map[rid]]
                    logits, u1_out, u2_out, fr = snn(
                        x, edge_index, edge_attr, u1_in, u2_in, torch.tensor(dt, dtype=torch.float32)
                    )
                    prev_ids, u1_mem, u2_mem = node_ids, u1_out, u2_out
                    fr_samples.append(float(fr.mean().item()))
            inf_ms_samples.append((time.perf_counter() - t_inf0) * 1000.0)

            claimed_tasks: set[str] = set()
            for idx, rid in enumerate(node_ids):
                r = sim.robots[rid]
                if not r.is_mobile:
                    continue
                if not eff_no_thermal and r.temp_c >= sim.hazard_field.temp_distress_c:
                    sim.send_waypoint_goal(rid, portal_xy[0], portal_xy[1], RobotRole.RETREAT.value)
                    continue
                pred_role = ROLE_ORDER[int(logits[idx].argmax().item())]
                dec = decisions.get(rid)
                if dec is not None:
                    # Respect lateral inhibition ablation toggle
                    if (not eff_no_lat) and dec.task_id in claimed_tasks:
                        gx, gy = sim.tunnel_map.sample_free_point(rng)
                        sim.send_waypoint_goal(rid, gx, gy, pred_role.value)
                    else:
                        if dec.task_id:
                            claimed_tasks.add(dec.task_id)
                        sim.send_waypoint_goal(rid, dec.goal_xy[0], dec.goal_xy[1], pred_role.value)
                        if pending_fault_t is not None and (sim.time_s - pending_fault_t) > 0.0:
                            fault_rec_latencies.append(sim.time_s - pending_fault_t)
                            pending_fault_t = None
                elif not sim.controllers[rid].path:
                    gx, gy = sim.tunnel_map.sample_free_point(rng)
                    sim.send_waypoint_goal(rid, gx, gy, RobotRole.SCOUT.value)

        rec = sim.exfiltrated_recall()
        if t80 is None and rec >= 0.8:
            t80 = sim.time_s
        if t100 is None and rec >= 1.0:
            t100 = sim.time_s

    exfil = len(sim.portal_casualties)
    robot_ids = [rid for rid, r in sim.robots.items() if not r.is_portal]
    thermal_deaths = sum(
        1 for ev in sim.fault_events if ev.fault_type.value == "THERMAL_BURNOUT"
    )
    mean_fr = float(np.mean(fr_samples)) if fr_samples else 0.0
    mean_inf_ms = float(np.mean(inf_ms_samples)) if inf_ms_samples else 0.0
    rec_lat = float(np.mean(fault_rec_latencies)) if fault_rec_latencies else 0.0
    return {
        "variant": variant,
        "map": sim.tunnel_map.name,
        "seed": seed,
        "p_drop": float(p_drop),
        "exfil_recall": sim.exfiltrated_recall(),
        "portal_coverage": sim.portal_map_coverage(),
        "t80_s": t80 if t80 is not None else horizon_s,
        "t100_s": t100 if t100 is not None else horizon_s,
        "fault_recovery_latency_s": rec_lat,
        "thermal_deaths": thermal_deaths,
        "relay_load_gini": mesh.relay_load_gini(robot_ids, sim.robots),
        "mean_firing_rate": mean_fr,
        "inference_latency_ms": mean_inf_ms,
        "packets_per_exfil_cas": mesh.total_packets_routed / max(1, exfil),
        **_payload_accounting(mean_fr),
    }


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    """Compute medians, IQRs, bootstrapped 95% CIs, and Holm-Bonferroni Wilcoxon tests."""
    rows: list[dict[str, Any]] = []
    group_cols = ["map", "p_drop"] if "p_drop" in df.columns else ["map"]

    for keys, mdf in df.groupby(group_cols):
        map_name, p_drop = keys if isinstance(keys, tuple) else (keys, 0.0)
        ref_df = mdf[mdf["variant"] == "NeuroMesh_Full"].sort_values("seed")
        ref = ref_df["exfil_recall"].to_numpy()
        group_rows: list[dict[str, Any]] = []
        raw_ps: list[float] = []

        for variant, vdf in mdf.groupby("variant"):
            vdf = vdf.sort_values("seed")
            rec = vdf["exfil_recall"].to_numpy()
            n = len(rec)
            med = float(np.median(rec))
            q25, q75 = np.percentile(rec, [25, 75])
            ci_lo, ci_hi = bootstrap_ci95(rec)

            p_val = float("nan")
            if variant != "NeuroMesh_Full" and len(ref) == n and n >= 2:
                diff = ref - rec
                if not np.allclose(diff, 0.0):
                    p_val = float(wilcoxon(ref, rec).pvalue)
                else:
                    p_val = 1.0
            raw_ps.append(p_val)

            group_rows.append(
                {
                    "map": map_name,
                    "p_drop": float(p_drop),
                    "variant": variant,
                    "n_seeds": n,
                    "exfil_recall_median": med,
                    "exfil_recall_iqr": float(q75 - q25),
                    "exfil_recall_ci95_lo": ci_lo,
                    "exfil_recall_ci95_hi": ci_hi,
                    "exfil_recall_mean": float(np.mean(rec)),
                    "portal_coverage_median": float(vdf["portal_coverage"].median()),
                    "t80_s_median": float(vdf["t80_s"].median()),
                    "thermal_deaths_median": float(vdf["thermal_deaths"].median()),
                    "relay_load_gini_median": float(vdf["relay_load_gini"].median()),
                    "mean_firing_rate": float(vdf["mean_firing_rate"].mean()),
                    "break_even_spike_rate": BREAK_EVEN_SPIKE_RATE,
                    "inference_latency_ms": float(vdf["inference_latency_ms"].mean()),
                    "dense_bitpacked_bytes": float(DENSE_BITPACKED_BYTES),
                    "wilcoxon_p_raw": p_val,
                }
            )

        adj_ps = holm_bonferroni(raw_ps)
        for row, adj_p in zip(group_rows, adj_ps):
            row["wilcoxon_p_holm"] = adj_p
        rows.extend(group_rows)

    return pd.DataFrame(rows)


def run_benchmark_suite(
    map_yamls: list[Path],
    test_seeds: list[int],
    out_dir: Path,
    num_robots: int = 16,
    horizon_s: float = 90.0,
    p_drops: list[float] | None = None,
    variants: tuple[str, ...] | list[str] | None = None,
    disable_plasticity: bool = False,
    disable_thermal_rotation: bool = False,
    disable_relay_reuse: bool = False,
    disable_lateral_inhibition: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    snn = NeuroMeshSNNCell()
    dense = DenseGNNBaseline()
    gru = GRUGNNBaseline()
    drop_list = p_drops if p_drops is not None else [0.0]
    var_list = tuple(variants) if variants is not None else VARIANTS

    records: list[dict[str, Any]] = []
    for myaml in map_yamls:
        with myaml.open("r", encoding="utf-8") as f:
            sim_cfg = yaml.safe_load(f)
        for p_drop in drop_list:
            for variant in var_list:
                for seed in test_seeds:
                    records.append(
                        _run_episode(
                            variant=variant,
                            sim_cfg=sim_cfg,
                            seed=seed,
                            num_robots=num_robots,
                            horizon_s=horizon_s,
                            p_drop=p_drop,
                            disable_plasticity=disable_plasticity,
                            disable_thermal_rotation=disable_thermal_rotation,
                            disable_relay_reuse=disable_relay_reuse,
                            disable_lateral_inhibition=disable_lateral_inhibition,
                            snn_model=snn,
                            dense_model=dense,
                            gru_model=gru,
                        )
                    )

    raw_df = pd.DataFrame(records)
    summary_df = summarize_results(raw_df)
    raw_df.to_csv(out_dir / "benchmark_raw.csv", index=False)
    summary_df.to_csv(out_dir / "benchmark_summary.csv", index=False)
    return raw_df, summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NeuroMesh 30-seed paper benchmarks")
    parser.add_argument("--maps", nargs="+", default=["configs/momaia_tunnel.yaml", "configs/branching_mine.yaml"])
    parser.add_argument("--seed-start", type=int, default=9001)
    parser.add_argument("--num-seeds", type=int, default=30)
    parser.add_argument("--robots", type=int, default=16)
    parser.add_argument("--horizon", type=float, default=90.0)
    parser.add_argument("--p-drops", nargs="+", type=float, default=[0.0, 0.10, 0.25])
    parser.add_argument("--variants", nargs="+", default=None)
    parser.add_argument("--disable-plasticity", action="store_true")
    parser.add_argument("--disable-thermal-rotation", action="store_true")
    parser.add_argument("--disable-relay-reuse", action="store_true")
    parser.add_argument("--disable-lateral-inhibition", action="store_true")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    seeds = list(range(args.seed_start, args.seed_start + args.num_seeds))
    _, summary = run_benchmark_suite(
        [Path(p) for p in args.maps],
        test_seeds=seeds,
        out_dir=Path(args.out_dir),
        num_robots=args.robots,
        horizon_s=args.horizon,
        p_drops=args.p_drops,
        variants=args.variants,
        disable_plasticity=args.disable_plasticity,
        disable_thermal_rotation=args.disable_thermal_rotation,
        disable_relay_reuse=args.disable_relay_reuse,
        disable_lateral_inhibition=args.disable_lateral_inhibition,
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
