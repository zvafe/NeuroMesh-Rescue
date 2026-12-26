"""Multi-seed benchmark runner with strictly decentralized execution, checkpoint loading,
framed wire-byte accounting, separate MAC/AC ops, ProcessPoolExecutor parallelism, and
paired Wilcoxon + Holm-Bonferroni + rank-biserial r + 10,000-resample bootstrapped 95% CIs.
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
    EDGE_FEAT_DIM,
    NODE_FEAT_DIM,
    ROLE_ORDER,
    NeuroMeshSNNCell,
    build_local_graph_tensors,
)
from neuromesh.core.types import FaultType, PacketType, RobotHealthState, RobotRole
from neuromesh.sim.decentralized_executor import DecentralizedExecutor, sector_key
from neuromesh.sim.oracle_teacher import OracleTeacher
from neuromesh.sim.sim_backend import SimBackend

# Conservative operand-dominated break-even threshold for K_sub=4, 1 AC = 0.667 EMAC:
#   4 * S_bar * 0.667 < 1.0  =>  S_bar < 0.375
BREAK_EVEN_SPIKE_RATE = 0.375

# Framed wire-byte accounting per neighbor broadcast (per control epoch, K_sub=4, H=64, 2 layers):
#   Header: 6 B (2B magic/type + 2B seq + 2B CRC)
#   Neighbor ID: 1 B
#   Edge metadata: 12 B (6 x float16 edge_attr features)
WIRE_HEADER_BYTES = 6
WIRE_NEIGHBOR_ID_BYTES = 1
WIRE_METADATA_BYTES = 12
WIRE_FRAMING_BYTES = WIRE_HEADER_BYTES + WIRE_NEIGHBOR_ID_BYTES + WIRE_METADATA_BYTES  # 19 B
# L1 + L2 bit-packed spikes: 2 layers * 64 ch * 4 substeps * 1 bit / 8 = 64 B (32 B per layer)
SPIKE_PAYLOAD_BITPACKED_BYTES = 64
DENSE_BITPACKED_BYTES = WIRE_FRAMING_BYTES + SPIKE_PAYLOAD_BITPACKED_BYTES             # 83 B
INT8_WIRE_BYTES = WIRE_FRAMING_BYTES + (2 * 64)                                        # 147 B (single-step 2-layer INT8)
FP16_WIRE_BYTES = WIRE_FRAMING_BYTES + (2 * 64 * 2)                                    # 275 B (single-step 2-layer FP16)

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

STAT_METRICS = (
    "exfil_recall",
    "portal_coverage",
    "t80_s",
    "thermal_deaths",
    "relay_load_gini",
    "fault_recovery_latency_s",
)


def compute_op_breakdown(
    hidden_dim: int = 64,
    node_dim: int = NODE_FEAT_DIM,
    edge_dim: int = EDGE_FEAT_DIM,
    num_roles: int = 4,
    num_substeps: int = 4,
    avg_degree: float = 4.0,
    fr_l1: float = 0.15,
    fr_l2: float = 0.15,
) -> dict[str, float]:
    """Separate binary synaptic AC ops from non-spiking float32 MACs per node per step."""
    h = hidden_dim
    # Non-spiking float32 MACs (executed once per step except GINE edge_proj & MLP per substep):
    mac_encoder = node_dim * h + h * h
    mac_role_head = h * (h // 2) + (h // 2) * num_roles
    # Per-substep GINE dense float32 ops (2 layers):
    #   edge_proj: edge_dim * h per incident edge
    #   mlp: 2 * h * h per node
    mac_gine_dense_per_sub = 2.0 * (avg_degree * edge_dim * h + 2.0 * h * h)
    # Binary-input synaptic additions (ACs) in PureGINEConv: x[src] is binary spike!
    # For each incident edge, summing binary s_j into hidden accumulator uses S_bar * h additions.
    # NOTE (M-02): On substep k=0, s2_{-1} = 0 so gine1(s2) receives ZERO nonzero spikes on k=0;
    # only (num_substeps - 1) = 3 of 4 substeps carry nonzero L2 feedback spikes into Layer 1.
    active_l1_fb_substeps = max(0, num_substeps - 1)
    ac_msg_l1 = active_l1_fb_substeps * avg_degree * h * fr_l2  # gine1(s2_{k-1}), k=1..K_sub-1
    ac_msg_l2 = num_substeps * avg_degree * h * fr_l1           # gine2(s1_k), k=0..K_sub-1
    total_mac = mac_encoder + mac_role_head + num_substeps * mac_gine_dense_per_sub
    total_ac = ac_msg_l1 + ac_msg_l2
    return {
        "assumed_avg_degree": float(avg_degree),
        "active_l1_feedback_substeps": int(active_l1_fb_substeps),
        "mac_encoder": float(mac_encoder),
        "mac_role_head": float(mac_role_head),
        "mac_gine_dense_all_substeps": float(num_substeps * mac_gine_dense_per_sub),
        "total_fp32_macs_per_node": float(total_mac),
        "binary_ac_l1_per_node": float(ac_msg_l1),
        "binary_ac_l2_per_node": float(ac_msg_l2),
        "total_binary_acs_per_node": float(total_ac),
    }


def _payload_accounting(fr_l1: float, fr_l2: float) -> dict[str, float]:
    fr_tot = 0.5 * (fr_l1 + fr_l2)
    # Naive sparse index: 1 byte per spike event across 2 layers * 64 ch * 4 substeps = 512 slots + framing
    naive_sparse_bytes = WIRE_FRAMING_BYTES + 512.0 * fr_tot
    ac_emac_gain_ub = (BREAK_EVEN_SPIKE_RATE / fr_tot) if fr_tot > 1e-6 else 0.0
    return {
        "break_even_spike_rate": BREAK_EVEN_SPIKE_RATE,
        "analytical_ac_emac_gain_ub": float(ac_emac_gain_ub),
        "wire_framing_bytes": float(WIRE_FRAMING_BYTES),
        "spike_payload_bitpacked_bytes": float(SPIKE_PAYLOAD_BITPACKED_BYTES),
        "dense_bitpacked_bytes": float(DENSE_BITPACKED_BYTES),
        "int8_wire_bytes": float(INT8_WIRE_BYTES),
        "fp16_wire_bytes": float(FP16_WIRE_BYTES),
        "naive_sparse_index_bytes": float(naive_sparse_bytes),
    }


def bootstrap_ci95(
    values: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[float, float]:
    """Non-parametric bootstrapped 95% CI around the median (ignoring NaNs)."""
    clean = values[np.isfinite(values)]
    if clean.size == 0:
        return (float("nan"), float("nan"))
    if clean.size == 1:
        v = float(clean[0])
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, clean.size, size=(n_boot, clean.size))
    medians = np.median(clean[idx], axis=1)
    lo, hi = np.percentile(medians, [2.5, 97.5])
    return (float(lo), float(hi))


def rank_biserial_effect_size(x: np.ndarray, y: np.ndarray) -> float:
    """Paired rank-biserial correlation r in [-1, 1] (positive => x > y)."""
    diff = x - y
    nonzero = diff[np.abs(diff) > 1e-12]
    if nonzero.size == 0:
        return 0.0
    ranks = np.argsort(np.argsort(np.abs(nonzero))) + 1.0
    # Tie handling via scipy rankdata
    from scipy.stats import rankdata

    ranks = rankdata(np.abs(nonzero))
    w_pos = float(np.sum(ranks[nonzero > 0]))
    w_neg = float(np.sum(ranks[nonzero < 0]))
    denom = w_pos + w_neg
    if denom <= 0.0:
        return 0.0
    return float((w_pos - w_neg) / denom)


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


def _emit_local_packets(sim: SimBackend, mesh: MeshNetwork) -> None:
    for rid, robot in sim.robots.items():
        if robot.is_portal or robot.health == RobotHealthState.DEAD:
            continue
        ctrl = sim.controllers[rid]
        patch = sim.get_local_occupancy_patch(rid)
        if patch is not None and len(patch) > 0:
            mesh.enqueue_packet(
                mesh.new_packet(
                    PacketType.MAP_PATCH, rid, sim.portal_id, sim.time_s, ttl=16, payload={"patch": patch}
                )
            )
        for cid in list(ctrl.unexfiltrated_ids):
            if not mesh.can_emit_casualty_report(rid, cid, sim.time_s):
                continue
            sighting = ctrl.local_casualties.get(cid)
            if sighting is not None:
                mesh.mark_casualty_report_emitted(rid, cid, sim.time_s)
                mesh.enqueue_packet(
                    mesh.new_packet(
                        PacketType.CASUALTY_REPORT,
                        rid,
                        sim.portal_id,
                        sim.time_s,
                        ttl=16,
                        payload={"sighting": sighting},
                    )
                )


class UniformFaultRecoveryTracker:
    """Identical, unconfounded fault-recovery latency tracker for ALL policies (M-04).

    Rules applied identically across NeuroMesh, ablations, GRU-GINE, Dense-GNN,
    T-E-AntHocNet, AODV+Greedy, and Global Oracle:
      1. Track ONLY non-RETREAT faults (exclude robots whose pre-fault role was RETREAT
         or whose goal was the portal vestibule).
      2. Anchor each eligible fault to the faulted robot's last non-RETREAT assigned
         goal coordinate (falling back to physical (ev.x, ev.y) if none recorded).
      3. Record reclamation when a surviving mobile non-RETREAT robot holds/takes a
         goal within reclaim_radius_m (6.0 m) of that anchor strictly after t_fault.
      4. Expose n_eligible_faults and n_reclaimed so denominators are never hidden.
    """

    def __init__(self, reclaim_radius_m: float = 6.0) -> None:
        self.reclaim_radius_m = float(reclaim_radius_m)
        self.last_non_retreat_goal: dict[str, tuple[float, float]] = {}
        self.pre_role: dict[str, RobotRole] = {}
        self.pending: list[dict[str, Any]] = []
        self.latencies_s: list[float] = []
        self.n_eligible_faults: int = 0
        self.n_reclaimed: int = 0

    def snapshot_before_step(self, sim: SimBackend) -> None:
        """Capture pre-step role and last non-RETREAT goal before sim.step() mutates faults."""
        for rid, robot in sim.robots.items():
            if robot.is_portal:
                continue
            self.pre_role[rid] = robot.role
            if robot.is_mobile and robot.role != RobotRole.RETREAT and robot.goal_xy is not None:
                self.last_non_retreat_goal[rid] = (float(robot.goal_xy[0]), float(robot.goal_xy[1]))

    def register_faults(self, new_faults: list[Any]) -> None:
        """Register eligible (non-RETREAT) faults using the unified anchor rule."""
        for ev in new_faults:
            if self.pre_role.get(ev.robot_id) == RobotRole.RETREAT:
                continue
            anchor = self.last_non_retreat_goal.get(ev.robot_id, (float(ev.x), float(ev.y)))
            self.pending.append(
                {
                    "robot_id": ev.robot_id,
                    "x": anchor[0],
                    "y": anchor[1],
                    "t_fault": float(ev.timestamp_s),
                    "reclaimed": False,
                }
            )
            self.n_eligible_faults += 1

    def update_after_dispatch(self, sim: SimBackend) -> None:
        """Update non-RETREAT goal memory and check surviving mobile non-RETREAT robots."""
        for rid, robot in sim.robots.items():
            if robot.is_portal or not robot.is_mobile:
                continue
            if robot.role == RobotRole.RETREAT or robot.goal_xy is None:
                continue
            gx, gy = float(robot.goal_xy[0]), float(robot.goal_xy[1])
            self.last_non_retreat_goal[rid] = (gx, gy)
            if not self.pending:
                continue
            for rec in self.pending:
                if rec["reclaimed"] or rec["robot_id"] == rid:
                    continue
                if math.hypot(gx - rec["x"], gy - rec["y"]) <= self.reclaim_radius_m:
                    dt_rec = sim.time_s - rec["t_fault"]
                    if dt_rec > 0.0:
                        rec["reclaimed"] = True
                        self.n_reclaimed += 1
                        self.latencies_s.append(float(dt_rec))

    def mean_latency_s(self) -> float:
        return float(np.mean(self.latencies_s)) if self.latencies_s else float("nan")


def _run_episode(
    variant: str,
    sim_cfg: dict[str, Any],
    seed: int,
    num_robots: int = 16,
    horizon_s: float | None = None,
    dt: float = 0.2,
    p_drop: float = 0.0,
    relay_drop_penalty: float = 0.0,
    relay_range_scale: float = 1.0,
    decay_mode: str = "symmetric_max",
    routing_mode: str = "distance_vector",
    disable_plasticity: bool = False,
    disable_thermal_rotation: bool = False,
    disable_relay_reuse: bool = False,
    disable_lateral_inhibition: bool = False,
    battery_drain_scale: float = 1.0,
    snn_model: NeuroMeshSNNCell | None = None,
    snn_bc_model: NeuroMeshSNNCell | None = None,
    dense_model: DenseGNNBaseline | None = None,
    gru_model: GRUGNNBaseline | None = None,
) -> dict[str, Any]:
    eff_horizon = float(
        horizon_s if horizon_s is not None else sim_cfg.get("mission", {}).get("horizon_s", 240.0)
    )
    n_steps = max(1, int(round(eff_horizon / dt)))
    rng = np.random.default_rng(seed + 505)

    eff_no_plasticity = disable_plasticity or (variant == "Ablation_FixedWeight")
    eff_no_relay = disable_relay_reuse or (variant == "Ablation_NoRelayReuse")
    eff_no_thermal = disable_thermal_rotation or (variant == "Ablation_NoThermalRotation")
    eff_no_lat = disable_lateral_inhibition or (variant == "Ablation_NoLateralInhibition")

    if variant in ("Baseline_AODV_Greedy", "Baseline_TE_AntHocNet"):
        sim = SimBackend(sim_cfg, num_robots=num_robots, seed=seed)
        sim.battery_drain_scale = float(battery_drain_scale)
        if variant == "Baseline_AODV_Greedy":
            runner: Any = AODVGreedyBaseline(sim, relay_reuse_enabled=not eff_no_relay)
            runner.mesh.config.link_drop_prob = float(p_drop)
        else:
            runner = TEAntHocNetBaseline(
                sim,
                relay_reuse_enabled=not eff_no_relay,
                link_drop_prob=float(p_drop),
                proactive_thermal_rotation=False,  # Standardized 80C threshold
            )
        runner.mesh.config.relay_drop_penalty = float(relay_drop_penalty)
        runner.mesh.config.relay_range_scale = float(relay_range_scale)
        runner.mesh.config.decay_mode = str(decay_mode)
        runner.mesh.config.routing_mode = str(routing_mode)

        t80: float | None = None
        t100: float | None = None
        rec_tracker = UniformFaultRecoveryTracker(reclaim_radius_m=6.0)
        for _ in range(n_steps):
            rec_tracker.snapshot_before_step(sim)
            prev_n_faults = len(sim.fault_events)
            runner.step(dt=dt, enable_random_faults=True)
            new_faults = sim.fault_events[prev_n_faults:]
            if new_faults:
                rec_tracker.register_faults(new_faults)
            rec_tracker.update_after_dispatch(sim)
            rec = sim.exfiltrated_recall()
            if t80 is None and rec >= 0.8:
                t80 = sim.time_s
            if t100 is None and rec >= 1.0:
                t100 = sim.time_s
        exfil = len(sim.portal_casualties)
        robot_ids = [rid for rid, r in sim.robots.items() if not r.is_portal]
        thermal_deaths = sum(1 for ev in sim.fault_events if ev.fault_type == FaultType.THERMAL_BURNOUT)
        battery_deaths = sum(1 for ev in sim.fault_events if ev.fault_type == FaultType.BATTERY_DEPLETED)
        return {
            "variant": variant,
            "map": sim.tunnel_map.name,
            "seed": seed,
            "p_drop": float(p_drop),
            "relay_drop_penalty": float(relay_drop_penalty),
            "relay_range_scale": float(relay_range_scale),
            "decay_mode": str(decay_mode),
            "exfil_recall": sim.exfiltrated_recall(),
            "portal_coverage": sim.portal_map_coverage(),
            "t80_s": t80 if t80 is not None else eff_horizon,
            "t100_s": t100 if t100 is not None else eff_horizon,
            "fault_recovery_latency_s": rec_tracker.mean_latency_s(),
            "n_eligible_faults": rec_tracker.n_eligible_faults,
            "n_reclaimed": rec_tracker.n_reclaimed,
            "thermal_deaths": thermal_deaths,
            "battery_deaths": battery_deaths,
            "n_faults": len(sim.fault_events),
            "relay_load_gini": runner.mesh.relay_load_gini(robot_ids, sim.robots),
            "heartbeats_dropped": int(runner.mesh.total_heartbeats_dropped),
            "rollover_sos": int(runner.mesh.total_rollover_sos),
            "fr_l1": 0.0,
            "fr_l2": 0.0,
            "mean_firing_rate": 0.0,
            "inference_latency_ms": 0.0,
            "packets_per_exfil_cas": runner.mesh.total_packets_routed / max(1, exfil),
            **_payload_accounting(0.0, 0.0),
        }

    pcfg = PlasticityConfig.from_config(sim_cfg)
    pcfg.link_drop_prob = float(p_drop)
    pcfg.relay_drop_penalty = float(relay_drop_penalty)
    pcfg.relay_range_scale = float(relay_range_scale)
    pcfg.decay_mode = str(decay_mode)
    pcfg.routing_mode = str(routing_mode)
    if eff_no_plasticity:
        pcfg.plasticity_enabled = False
    if eff_no_relay:
        pcfg.relay_reuse_enabled = False

    mesh = MeshNetwork(config=pcfg, portal_id="portal")
    sim = SimBackend(sim_cfg, num_robots=num_robots, seed=seed, mesh=mesh)
    sim.battery_drain_scale = float(battery_drain_scale)
    mesh.update_topology_and_heartbeats(
        sim.get_active_edges(), sim.robots, sim.time_s, dt, rng=rng, dv_rounds=2
    )

    def _on_ack(robot_id: str, cid: str) -> None:
        ctrl = sim.controllers.get(robot_id)
        if ctrl is not None:
            ctrl.mark_casualty_exfiltrated(cid)

    is_oracle = variant == "Baseline_Global_Oracle"
    is_dense = variant == "Ablation_DenseGNN"
    is_gru = variant == "Baseline_GRU_GINE"
    is_bc_only = variant == "NeuroMesh_BC_Only"

    oracle = OracleTeacher(thermal_rotate_frac=2.0 if eff_no_thermal else 0.72) if is_oracle else None
    executor = DecentralizedExecutor(
        seed=seed + 613,
        disable_thermal_rotation=eff_no_thermal,
        disable_lateral_inhibition=eff_no_lat,
    )

    snn = snn_bc_model if (is_bc_only and snn_bc_model is not None) else snn_model
    dense = dense_model
    gru = gru_model
    if snn is not None:
        snn.eval()
    if dense is not None:
        dense.eval()
    if gru is not None:
        gru.eval()

    prev_ids: list[str] = []
    u1_mem = torch.empty((0, snn.hidden_dim if snn is not None else 64))
    u2_mem = torch.empty((0, snn.hidden_dim if snn is not None else 64))
    h_mem = torch.empty((0, gru.hidden_dim if gru is not None else 44))
    fr_l1_samples: list[float] = []
    fr_l2_samples: list[float] = []
    inf_ms_samples: list[float] = []
    t80 = None
    t100 = None
    rec_tracker = UniformFaultRecoveryTracker(reclaim_radius_m=6.0)

    for _ in range(n_steps):
        rec_tracker.snapshot_before_step(sim)
        new_faults = sim.step(dt=dt, enable_random_faults=True)
        if new_faults:
            rec_tracker.register_faults(new_faults)
            if not is_oracle:
                executor.register_fault_events(new_faults, sim)

        mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, sim.time_s, dt, rng=rng)

        if is_oracle:
            for rid, robot in sim.robots.items():
                if robot.is_portal or robot.health == RobotHealthState.DEAD:
                    continue
                ctrl = sim.controllers[rid]
                patch = sim.get_local_occupancy_patch(rid)
                if patch is not None and len(patch) > 0:
                    sim.portal_belief_map.merge_patch(patch)
                for cid in list(ctrl.unexfiltrated_ids):
                    sighting = ctrl.local_casualties.get(cid)
                    if sighting is not None:
                        sim.record_portal_casualty(sighting)
                        ctrl.mark_casualty_exfiltrated(cid)
            assert oracle is not None
            decisions = oracle.plan(sim)
            for rid, dec in decisions.items():
                if sim.robots[rid].is_mobile:
                    sim.send_waypoint_goal(rid, dec.goal_xy[0], dec.goal_xy[1], dec.role.value)
        else:
            _emit_local_packets(sim, mesh)
            mesh.route_packets(
                sim.robots,
                portal_belief_merge_cb=sim.portal_belief_map.merge_patch,
                portal_casualty_cb=sim.record_portal_casualty,
                casualty_ack_cb=_on_ack,
                rng=rng,
            )
            mesh.update_stigmergic_weights(sim.robots, dt)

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
            firing_rates_map = None
            snn_for_tasks = None
            t_inf0 = time.perf_counter()
            with torch.no_grad():
                if is_dense:
                    assert dense is not None
                    logits = dense(x, edge_index, edge_attr)
                elif is_gru:
                    assert gru is not None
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
                    assert snn is not None
                    u1_in = torch.zeros((len(node_ids), snn.hidden_dim))
                    u2_in = torch.zeros((len(node_ids), snn.hidden_dim))
                    prev_map = {rid: i for i, rid in enumerate(prev_ids)}
                    for i, rid in enumerate(node_ids):
                        if rid in prev_map:
                            u1_in[i] = u1_mem[prev_map[rid]]
                            u2_in[i] = u2_mem[prev_map[rid]]
                    out = snn.forward_with_traces(
                        x, edge_index, edge_attr, u1_in, u2_in, torch.tensor(dt, dtype=torch.float32)
                    )
                    logits = out["logits"]
                    prev_ids, u1_mem, u2_mem = node_ids, out["u1_out"], out["u2_out"]
                    fr_l1_samples.append(float(out["fr_l1"].mean().item()))
                    fr_l2_samples.append(float(out["fr_l2"].mean().item()))
                    firing_rates_map = {rid: out["fr_l2"][i] for i, rid in enumerate(node_ids)}
                    snn_for_tasks = snn
            inf_ms_samples.append((time.perf_counter() - t_inf0) * 1000.0)

            pred_roles = {
                rid: ROLE_ORDER[int(logits[idx].argmax().item())]
                for idx, rid in enumerate(node_ids)
                if sim.robots[rid].is_mobile
            }
            executor.apply_roles(
                sim,
                mesh,
                pred_roles,
                snn_model=snn_for_tasks,
                firing_rates=firing_rates_map,
            )

        rec_tracker.update_after_dispatch(sim)
        rec = sim.exfiltrated_recall()
        if t80 is None and rec >= 0.8:
            t80 = sim.time_s
        if t100 is None and rec >= 1.0:
            t100 = sim.time_s

    exfil = len(sim.portal_casualties)
    robot_ids = [rid for rid, r in sim.robots.items() if not r.is_portal]
    thermal_deaths = sum(1 for ev in sim.fault_events if ev.fault_type == FaultType.THERMAL_BURNOUT)
    battery_deaths = sum(1 for ev in sim.fault_events if ev.fault_type == FaultType.BATTERY_DEPLETED)
    mean_fr_l1 = float(np.mean(fr_l1_samples)) if fr_l1_samples else 0.0
    mean_fr_l2 = float(np.mean(fr_l2_samples)) if fr_l2_samples else 0.0
    mean_fr_tot = 0.5 * (mean_fr_l1 + mean_fr_l2)
    mean_inf_ms = float(np.mean(inf_ms_samples)) if inf_ms_samples else 0.0
    rec_lat = rec_tracker.mean_latency_s()
    rh = executor.role_history
    if rh:
        tot_sc = sum(r["SCOUT"] for r in rh)
        tot_rl = sum(r["RELAY"] for r in rh)
        tot_mu = sum(r["MULE"] for r in rh)
        tot_rt = sum(r["RETREAT"] for r in rh)
        tot_ch = sum(r["CHARGING"] for r in rh)
        denom_r = max(1, tot_sc + tot_rl + tot_mu + tot_rt)
        frac_scout, frac_relay, frac_mule, frac_retreat = (
            tot_sc / denom_r, tot_rl / denom_r, tot_mu / denom_r, tot_rt / denom_r
        )
        frac_charging = tot_ch / denom_r
    else:
        frac_scout = frac_relay = frac_mule = frac_retreat = frac_charging = 0.0
    return {
        "variant": variant,
        "map": sim.tunnel_map.name,
        "seed": seed,
        "p_drop": float(p_drop),
        "relay_drop_penalty": float(relay_drop_penalty),
        "relay_range_scale": float(relay_range_scale),
        "decay_mode": str(decay_mode),
        "exfil_recall": sim.exfiltrated_recall(),
        "portal_coverage": sim.portal_map_coverage(),
        "t80_s": t80 if t80 is not None else eff_horizon,
        "t100_s": t100 if t100 is not None else eff_horizon,
        "fault_recovery_latency_s": rec_lat,
        "n_eligible_faults": rec_tracker.n_eligible_faults,
        "n_reclaimed": rec_tracker.n_reclaimed,
        "thermal_deaths": thermal_deaths,
        "battery_deaths": battery_deaths,
        "n_faults": len(sim.fault_events),
        "relay_load_gini": mesh.relay_load_gini(robot_ids, sim.robots),
        "heartbeats_dropped": int(mesh.total_heartbeats_dropped),
        "rollover_sos": int(mesh.total_rollover_sos),
        "frac_scout": float(frac_scout),
        "frac_relay": float(frac_relay),
        "frac_mule": float(frac_mule),
        "frac_retreat": float(frac_retreat),
        "frac_charging": float(frac_charging),
        "tasks_released": int(executor.total_tasks_released),
        "tasks_inhibited": int(executor.total_tasks_inhibited),
        "fr_l1": mean_fr_l1,
        "fr_l2": mean_fr_l2,
        "mean_firing_rate": mean_fr_tot,
        "inference_latency_ms": mean_inf_ms,
        "packets_per_exfil_cas": mesh.total_packets_routed / max(1, exfil),
        **_payload_accounting(mean_fr_l1, mean_fr_l2),
    }


def _load_models(
    snn_ckpt: Path | None,
    dense_ckpt: Path | None,
    gru_ckpt: Path | None,
    snn_bc_ckpt: Path | None = None,
    allow_untrained: bool = False,
) -> tuple[NeuroMeshSNNCell, NeuroMeshSNNCell | None, DenseGNNBaseline, GRUGNNBaseline]:
    snn = NeuroMeshSNNCell()
    dense = DenseGNNBaseline()
    gru = GRUGNNBaseline()
    snn_bc: NeuroMeshSNNCell | None = None

    def _load(model: torch.nn.Module, ckpt: Path | None, name: str) -> None:
        if ckpt is None:
            if not allow_untrained:
                raise FileNotFoundError(f"Required checkpoint --{name}-ckpt was not provided.")
            return
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))

    _load(snn, snn_ckpt, "snn")
    _load(dense, dense_ckpt, "dense")
    _load(gru, gru_ckpt, "gru")
    if snn_bc_ckpt is not None:
        if not snn_bc_ckpt.exists():
            raise FileNotFoundError(f"BC checkpoint not found: {snn_bc_ckpt}")
        snn_bc = NeuroMeshSNNCell()
        snn_bc.load_state_dict(torch.load(snn_bc_ckpt, map_location="cpu", weights_only=True))
        snn_bc.eval()

    snn.eval()
    dense.eval()
    gru.eval()
    return snn, snn_bc, dense, gru


# Worker state cached per ProcessPoolExecutor process
_WORKER_MODELS: dict[str, Any] = {}


def _worker_init(
    snn_ckpt: str | None,
    snn_bc_ckpt: str | None,
    dense_ckpt: str | None,
    gru_ckpt: str | None,
    allow_untrained: bool,
) -> None:
    torch.set_num_threads(1)
    snn, snn_bc, dense, gru = _load_models(
        Path(snn_ckpt) if snn_ckpt else None,
        Path(dense_ckpt) if dense_ckpt else None,
        Path(gru_ckpt) if gru_ckpt else None,
        Path(snn_bc_ckpt) if snn_bc_ckpt else None,
        allow_untrained=allow_untrained,
    )
    _WORKER_MODELS["snn"] = snn
    _WORKER_MODELS["snn_bc"] = snn_bc
    _WORKER_MODELS["dense"] = dense
    _WORKER_MODELS["gru"] = gru


def _worker_run_job(job: dict[str, Any]) -> dict[str, Any]:
    return _run_episode(
        snn_model=_WORKER_MODELS["snn"],
        snn_bc_model=_WORKER_MODELS["snn_bc"],
        dense_model=_WORKER_MODELS["dense"],
        gru_model=_WORKER_MODELS["gru"],
        **job,
    )


def summarize_results(
    df: pd.DataFrame,
    ref_variant: str = "NeuroMesh_Full",
    n_boot: int = 10000,
) -> pd.DataFrame:
    """Compute medians, IQRs, 10k-resample bootstrapped 95% CIs, Holm-Bonferroni Wilcoxon p, and rank-biserial r across ALL metrics."""
    rows: list[dict[str, Any]] = []
    group_cols = ["map", "p_drop"] if "p_drop" in df.columns else ["map"]

    for keys, mdf in df.groupby(group_cols):
        map_name, p_drop = keys if isinstance(keys, tuple) else (keys, 0.0)
        ref_df = mdf[mdf["variant"] == ref_variant].sort_values("seed")
        group_rows: list[dict[str, Any]] = []
        raw_ps_by_metric: dict[str, list[float]] = {m: [] for m in STAT_METRICS if m in mdf.columns}

        for variant, vdf in mdf.groupby("variant"):
            vdf = vdf.sort_values("seed")
            row: dict[str, Any] = {
                "map": map_name,
                "p_drop": float(p_drop),
                "variant": variant,
                "n_seeds": int(len(vdf)),
            }

            for metric in STAT_METRICS:
                if metric not in vdf.columns:
                    continue
                vals = vdf[metric].to_numpy(dtype=np.float64)
                clean = vals[np.isfinite(vals)]
                if clean.size > 0:
                    med = float(np.median(clean))
                    q25, q75 = np.percentile(clean, [25, 75])
                    iqr = float(q75 - q25)
                    ci_lo, ci_hi = bootstrap_ci95(clean, n_boot=n_boot, seed=42)
                    mean_v = float(np.mean(clean))
                else:
                    med = iqr = ci_lo = ci_hi = mean_v = float("nan")

                row[f"{metric}_median"] = med
                row[f"{metric}_iqr"] = iqr
                row[f"{metric}_ci95_lo"] = ci_lo
                row[f"{metric}_ci95_hi"] = ci_hi
                row[f"{metric}_mean"] = mean_v

                p_val = float("nan")
                r_eff = float("nan")
                if variant != ref_variant and not ref_df.empty:
                    merged = pd.merge(
                        ref_df[["seed", metric]],
                        vdf[["seed", metric]],
                        on="seed",
                        suffixes=("_ref", "_var"),
                    ).dropna()
                    if len(merged) >= 2:
                        rx = merged[f"{metric}_ref"].to_numpy(dtype=np.float64)
                        vy = merged[f"{metric}_var"].to_numpy(dtype=np.float64)
                        diff = rx - vy
                        r_eff = rank_biserial_effect_size(rx, vy)
                        if not np.allclose(diff, 0.0):
                            p_val = float(wilcoxon(rx, vy).pvalue)
                        else:
                            p_val = 1.0
                row[f"{metric}_r_biserial"] = r_eff
                row[f"{metric}_rank_biserial_r"] = r_eff
                row[f"{metric}_p_raw"] = p_val
                raw_ps_by_metric[metric].append(p_val)

            # Backward-compatible summary column aliases for existing plotting tools
            row["wilcoxon_p_raw"] = row.get("exfil_recall_p_raw", float("nan"))
            n_elig = int(vdf["n_eligible_faults"].sum()) if "n_eligible_faults" in vdf.columns else 0
            n_recl = int(vdf["n_reclaimed"].sum()) if "n_reclaimed" in vdf.columns else 0
            row["n_eligible_faults_total"] = n_elig
            row["n_reclaimed_total"] = n_recl
            row["fault_recovery_reclaim_rate"] = float(n_recl / n_elig) if n_elig > 0 else float("nan")
            row["fr_l1"] = float(vdf["fr_l1"].mean()) if "fr_l1" in vdf.columns else 0.0
            row["fr_l2"] = float(vdf["fr_l2"].mean()) if "fr_l2" in vdf.columns else 0.0
            row["mean_firing_rate"] = float(vdf["mean_firing_rate"].mean()) if "mean_firing_rate" in vdf.columns else 0.0
            row["break_even_spike_rate"] = BREAK_EVEN_SPIKE_RATE
            row["inference_latency_ms"] = float(vdf["inference_latency_ms"].mean()) if "inference_latency_ms" in vdf.columns else 0.0
            row["dense_bitpacked_bytes"] = float(DENSE_BITPACKED_BYTES)
            row["packets_per_exfil_cas_median"] = (
                float(vdf["packets_per_exfil_cas"].median()) if "packets_per_exfil_cas" in vdf.columns else 0.0
            )
            group_rows.append(row)

        for metric, raw_ps in raw_ps_by_metric.items():
            adj_ps = holm_bonferroni(raw_ps)
            for row, adj_p in zip(group_rows, adj_ps):
                row[f"{metric}_p_holm"] = adj_p
                row[f"{metric}_wilcoxon_p_holm"] = adj_p
        for row in group_rows:
            row["wilcoxon_p_holm"] = row.get("exfil_recall_p_holm", float("nan"))
        rows.extend(group_rows)

    return pd.DataFrame(rows)


def run_benchmark_suite(
    map_yamls: list[Path],
    test_seeds: list[int],
    out_dir: Path,
    num_robots: int = 16,
    horizon_s: float | None = None,
    dt: float = 0.2,
    p_drops: list[float] | None = None,
    variants: tuple[str, ...] | list[str] | None = None,
    snn_ckpt: Path | None = None,
    snn_bc_ckpt: Path | None = None,
    dense_ckpt: Path | None = None,
    gru_ckpt: Path | None = None,
    allow_untrained: bool = False,
    workers: int = 1,
    disable_plasticity: bool = False,
    disable_thermal_rotation: bool = False,
    disable_relay_reuse: bool = False,
    disable_lateral_inhibition: bool = False,
    battery_drain_scale: float = 1.0,
    n_boot: int = 10000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    drop_list = p_drops if p_drops is not None else [0.0]
    var_list = list(variants) if variants is not None else list(VARIANTS)
    if snn_bc_ckpt is not None and "NeuroMesh_BC_Only" not in var_list and variants is None:
        var_list.insert(1, "NeuroMesh_BC_Only")

    jobs: list[dict[str, Any]] = []
    for myaml in map_yamls:
        with myaml.open("r", encoding="utf-8") as f:
            sim_cfg = yaml.safe_load(f)
        for p_drop in drop_list:
            for variant in var_list:
                for seed in test_seeds:
                    jobs.append(
                        {
                            "variant": variant,
                            "sim_cfg": sim_cfg,
                            "seed": seed,
                            "num_robots": num_robots,
                            "horizon_s": horizon_s,
                            "dt": dt,
                            "p_drop": p_drop,
                            "disable_plasticity": disable_plasticity,
                            "disable_thermal_rotation": disable_thermal_rotation,
                            "disable_relay_reuse": disable_relay_reuse,
                            "disable_lateral_inhibition": disable_lateral_inhibition,
                            "battery_drain_scale": float(battery_drain_scale),
                        }
                    )

    if workers > 1 and len(jobs) > 1:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            initializer=_worker_init,
            initargs=(
                str(snn_ckpt) if snn_ckpt else None,
                str(snn_bc_ckpt) if snn_bc_ckpt else None,
                str(dense_ckpt) if dense_ckpt else None,
                str(gru_ckpt) if gru_ckpt else None,
                allow_untrained,
            ),
        ) as ex:
            records = list(ex.map(_worker_run_job, jobs))
    else:
        torch.set_num_threads(1)
        snn, snn_bc, dense, gru = _load_models(
            snn_ckpt, dense_ckpt, gru_ckpt, snn_bc_ckpt, allow_untrained=allow_untrained
        )
        records = [
            _run_episode(
                snn_model=snn, snn_bc_model=snn_bc, dense_model=dense, gru_model=gru, **job
            )
            for job in jobs
        ]

    raw_df = pd.DataFrame(records)
    summary_df = summarize_results(raw_df, n_boot=n_boot)
    raw_df.to_csv(out_dir / "benchmark_raw.csv", index=False)
    summary_df.to_csv(out_dir / "benchmark_summary.csv", index=False)

    meta = {
        "maps": [str(p) for p in map_yamls],
        "seeds": [int(test_seeds[0]), int(test_seeds[-1])],
        "n_seeds": len(test_seeds),
        "num_robots": num_robots,
        "horizon_s": horizon_s,
        "dt_s": dt,
        "p_drops": drop_list,
        "battery_drain_scale": float(battery_drain_scale),
        "variants": var_list,
        "snn_ckpt": str(snn_ckpt) if snn_ckpt else None,
        "snn_bc_ckpt": str(snn_bc_ckpt) if snn_bc_ckpt else None,
        "dense_ckpt": str(dense_ckpt) if dense_ckpt else None,
        "gru_ckpt": str(gru_ckpt) if gru_ckpt else None,
        "workers": workers,
        "n_jobs": len(jobs),
        "n_boot": n_boot,
        "wall_time_s": time.perf_counter() - t0,
        "framing_bytes": WIRE_FRAMING_BYTES,
        "spike_payload_bitpacked_bytes": SPIKE_PAYLOAD_BITPACKED_BYTES,
        "dense_bitpacked_bytes": DENSE_BITPACKED_BYTES,
        "int8_wire_bytes": INT8_WIRE_BYTES,
        "fp16_wire_bytes": FP16_WIRE_BYTES,
        "break_even_spike_rate": BREAK_EVEN_SPIKE_RATE,
        "note_no_thermal_rotation": "Ablation_NoThermalRotation disables both learned RETREAT role and 80C safety reflex.",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return raw_df, summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NeuroMesh 30-seed paper benchmarks")
    parser.add_argument("--maps", nargs="+", default=["configs/momaia_tunnel.yaml", "configs/branching_mine.yaml"])
    parser.add_argument("--seed-start", type=int, default=9001)
    parser.add_argument("--num-seeds", type=int, default=30)
    parser.add_argument("--robots", type=int, default=16)
    parser.add_argument("--horizon", type=float, default=None, help="Defaults to mission.horizon_s in each map YAML")
    parser.add_argument("--dt", type=float, default=0.2)
    parser.add_argument("--p-drops", nargs="+", type=float, default=[0.0, 0.10, 0.25])
    parser.add_argument("--variants", nargs="+", default=None)
    parser.add_argument("--snn-ckpt", required=True, help="Path to trained NeuroMeshSNNCell .pt checkpoint")
    parser.add_argument("--snn-bc-ckpt", default=None, help="Optional BC-only SNN checkpoint to include NeuroMesh_BC_Only")
    parser.add_argument("--dense-ckpt", required=True, help="Path to trained DenseGNNBaseline .pt checkpoint")
    parser.add_argument("--gru-ckpt", required=True, help="Path to trained GRUGNNBaseline .pt checkpoint")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    parser.add_argument("--disable-plasticity", action="store_true")
    parser.add_argument("--disable-thermal-rotation", action="store_true")
    parser.add_argument("--disable-relay-reuse", action="store_true")
    parser.add_argument("--disable-lateral-inhibition", action="store_true")
    parser.add_argument("--battery-drain-scale", type=float, default=1.0, help="Scale factor for endurance/charging stress tests (e.g. 2.5)")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    seeds = list(range(args.seed_start, args.seed_start + args.num_seeds))
    t0 = time.perf_counter()
    _, summary = run_benchmark_suite(
        [Path(p) for p in args.maps],
        test_seeds=seeds,
        out_dir=Path(args.out_dir),
        num_robots=args.robots,
        horizon_s=args.horizon,
        dt=args.dt,
        p_drops=args.p_drops,
        variants=args.variants,
        snn_ckpt=Path(args.snn_ckpt),
        snn_bc_ckpt=Path(args.snn_bc_ckpt) if args.snn_bc_ckpt else None,
        dense_ckpt=Path(args.dense_ckpt),
        gru_ckpt=Path(args.gru_ckpt),
        allow_untrained=False,
        workers=args.workers,
        disable_plasticity=args.disable_plasticity,
        disable_thermal_rotation=args.disable_thermal_rotation,
        disable_relay_reuse=args.disable_relay_reuse,
        disable_lateral_inhibition=args.disable_lateral_inhibition,
        battery_drain_scale=args.battery_drain_scale,
    )
    print(f"[Benchmark Done] Wall time: {time.perf_counter() - t0:.1f}s")
    cols = [
        "map", "p_drop", "variant", "n_seeds",
        "exfil_recall_median", "exfil_recall_iqr", "exfil_recall_ci95_lo", "exfil_recall_ci95_hi",
        "exfil_recall_p_holm", "exfil_recall_r_biserial",
        "portal_coverage_median", "t80_s_median", "thermal_deaths_median",
        "relay_load_gini_median", "fault_recovery_latency_s_median", "mean_firing_rate",
    ]
    cols = [c for c in cols if c in summary.columns]
    print(summary[cols].to_string(index=False))


if __name__ == "__main__":
    main()
