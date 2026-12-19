"""Multi-seed benchmark runner comparing NeuroMesh against all 5 ablations & baselines."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import wilcoxon

from neuromesh.baselines.aodv_greedy import AODVGreedyBaseline
from neuromesh.baselines.dense_gnn import DenseGNNBaseline
from neuromesh.core.mesh_plasticity import MeshNetwork, PlasticityConfig
from neuromesh.core.snn_cell import (
    ROLE_ORDER,
    NeuroMeshSNNCell,
    build_local_graph_tensors,
)
from neuromesh.core.types import PacketType, RobotHealthState, RobotRole
from neuromesh.sim.oracle_teacher import OracleTeacher
from neuromesh.sim.sim_backend import SimBackend

VARIANTS = (
    "NeuroMesh_Full",
    "Ablation_FixedWeight",
    "Ablation_NoRelayReuse",
    "Ablation_DenseGNN",
    "Baseline_AODV_Greedy",
    "Baseline_Global_Oracle",
)


def _run_episode(
    variant: str,
    sim_cfg: dict[str, Any],
    seed: int,
    num_robots: int = 16,
    horizon_s: float = 90.0,
    dt: float = 0.2,
    snn_model: NeuroMeshSNNCell | None = None,
    dense_model: DenseGNNBaseline | None = None,
) -> dict[str, Any]:
    sim = SimBackend(sim_cfg, num_robots=num_robots, seed=seed)
    n_steps = max(1, int(round(horizon_s / dt)))
    total_cas = max(1, len(sim.ground_truth_casualties))

    if variant == "Baseline_AODV_Greedy":
        runner = AODVGreedyBaseline(sim, relay_reuse_enabled=True)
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
            "exfil_recall": sim.exfiltrated_recall(),
            "portal_coverage": sim.portal_map_coverage(),
            "t80_s": t80 if t80 is not None else horizon_s,
            "t100_s": t100 if t100 is not None else horizon_s,
            "thermal_deaths": thermal_deaths,
            "relay_load_gini": runner.mesh.relay_load_gini(robot_ids, sim.robots),
            "mean_firing_rate": 0.0,
            "packets_per_exfil_cas": runner.mesh.total_packets_routed / max(1, exfil),
            "analytical_ac_mac_ratio": 1.0,
        }

    pcfg = PlasticityConfig.from_config(sim_cfg)
    if variant == "Ablation_FixedWeight":
        pcfg.plasticity_enabled = False
    elif variant == "Ablation_NoRelayReuse":
        pcfg.relay_reuse_enabled = False

    mesh = MeshNetwork(config=pcfg, portal_id=sim.portal_id)
    oracle = OracleTeacher()
    is_oracle = variant == "Baseline_Global_Oracle"
    is_dense = variant == "Ablation_DenseGNN"

    snn = snn_model if snn_model is not None else NeuroMeshSNNCell()
    dense = dense_model if dense_model is not None else DenseGNNBaseline()
    snn.eval()
    dense.eval()

    prev_ids: list[str] = []
    u1_mem = torch.empty((0, snn.hidden_dim))
    u2_mem = torch.empty((0, snn.hidden_dim))
    fr_samples: list[float] = []
    t80 = None
    t100 = None
    rng = np.random.default_rng(seed + 505)

    for _ in range(n_steps):
        sim.step(dt=dt, enable_random_faults=True)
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
            )
            mesh.update_hebbian_weights(sim.robots, dt)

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
            with torch.no_grad():
                if is_dense:
                    logits = dense(x, edge_index, edge_attr)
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

            for idx, rid in enumerate(node_ids):
                r = sim.robots[rid]
                if not r.is_mobile:
                    continue
                if r.temp_c >= sim.hazard_field.temp_distress_c:
                    sim.send_waypoint_goal(rid, portal_xy[0], portal_xy[1], RobotRole.RETREAT.value)
                    continue
                pred_role = ROLE_ORDER[int(logits[idx].argmax().item())]
                dec = decisions.get(rid)
                if dec is not None:
                    sim.send_waypoint_goal(rid, dec.goal_xy[0], dec.goal_xy[1], pred_role.value)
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
    # Analytical upper-bound AC vs MAC energy proxy (explicitly annotated per spec):
    # Assuming 4.6 pJ MAC vs 0.9 pJ AC (Horowitz 45nm CMOS reference):
    ac_mac_ratio = float(mean_fr * (0.9 / 4.6)) if mean_fr > 0 else 1.0
    return {
        "variant": variant,
        "map": sim.tunnel_map.name,
        "seed": seed,
        "exfil_recall": sim.exfiltrated_recall(),
        "portal_coverage": sim.portal_map_coverage(),
        "t80_s": t80 if t80 is not None else horizon_s,
        "t100_s": t100 if t100 is not None else horizon_s,
        "thermal_deaths": thermal_deaths,
        "relay_load_gini": mesh.relay_load_gini(robot_ids, sim.robots),
        "mean_firing_rate": mean_fr,
        "packets_per_exfil_cas": mesh.total_packets_routed / max(1, exfil),
        "analytical_ac_mac_ratio": ac_mac_ratio,
    }


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean, 95% CI, and Wilcoxon signed-rank p-value vs NeuroMesh_Full."""
    rows: list[dict[str, Any]] = []
    for map_name, mdf in df.groupby("map"):
        ref = mdf[mdf["variant"] == "NeuroMesh_Full"].sort_values("seed")["exfil_recall"].to_numpy()
        for variant, vdf in mdf.groupby("variant"):
            vdf = vdf.sort_values("seed")
            rec = vdf["exfil_recall"].to_numpy()
            n = len(rec)
            mean_rec = float(np.mean(rec))
            ci95 = float(1.96 * np.std(rec, ddof=1) / math.sqrt(n)) if n > 1 else 0.0

            p_val = float("nan")
            if variant != "NeuroMesh_Full" and len(ref) == n and n >= 2:
                diff = ref - rec
                if not np.allclose(diff, 0.0):
                    p_val = float(wilcoxon(ref, rec).pvalue)
                else:
                    p_val = 1.0

            rows.append(
                {
                    "map": map_name,
                    "variant": variant,
                    "n_seeds": n,
                    "exfil_recall_mean": mean_rec,
                    "exfil_recall_ci95": ci95,
                    "portal_coverage_mean": float(vdf["portal_coverage"].mean()),
                    "t80_s_mean": float(vdf["t80_s"].mean()),
                    "thermal_deaths_mean": float(vdf["thermal_deaths"].mean()),
                    "relay_load_gini_mean": float(vdf["relay_load_gini"].mean()),
                    "mean_firing_rate": float(vdf["mean_firing_rate"].mean()),
                    "wilcoxon_p_vs_full": p_val,
                }
            )
    return pd.DataFrame(rows)


def run_benchmark_suite(
    map_yamls: list[Path],
    test_seeds: list[int],
    out_dir: Path,
    num_robots: int = 16,
    horizon_s: float = 90.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    snn = NeuroMeshSNNCell()
    dense = DenseGNNBaseline()
    records: list[dict[str, Any]] = []

    for myaml in map_yamls:
        with myaml.open("r", encoding="utf-8") as f:
            sim_cfg = yaml.safe_load(f)
        for variant in VARIANTS:
            for seed in test_seeds:
                records.append(
                    _run_episode(
                        variant=variant,
                        sim_cfg=sim_cfg,
                        seed=seed,
                        num_robots=num_robots,
                        horizon_s=horizon_s,
                        snn_model=snn,
                        dense_model=dense,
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
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    seeds = list(range(args.seed_start, args.seed_start + args.num_seeds))
    _, summary = run_benchmark_suite(
        [Path(p) for p in args.maps],
        test_seeds=seeds,
        out_dir=Path(args.out_dir),
        num_robots=args.robots,
        horizon_s=args.horizon,
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
