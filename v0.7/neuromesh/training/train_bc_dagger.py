"""Stage 1: Matched-budget Truncated-BPTT Behavior Cloning + Homeostatic Loss + DAgger.

Fixes B-06(2) & m-05:
  - Identical BC + DAgger epoch budgets and IDENTICAL full aggregated dataset
    for NeuroMeshSNNCell, DenseGNNBaseline, and GRUGNNBaseline.
  - Homeostatic loss applied to combined L1+L2 firing rate fr_total = 0.5*(fr_l1 + fr_l2).
  - DAgger rollouts execute student roles via DecentralizedExecutor (no oracle waypoint leak).
  - Saves full training history JSON alongside checkpoints.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from neuromesh.baselines.dense_gnn import DenseGNNBaseline
from neuromesh.baselines.gru_gnn import GRUGNNBaseline
from neuromesh.core.mesh_plasticity import MeshNetwork, PlasticityConfig
from neuromesh.core.snn_cell import (
    ROLE_ORDER,
    NeuroMeshSNNCell,
    build_local_graph_tensors,
)
from neuromesh.core.types import RobotHealthState
from neuromesh.sim.decentralized_executor import DecentralizedExecutor
from neuromesh.sim.oracle_teacher import OracleTeacher
from neuromesh.sim.sim_backend import SimBackend
from neuromesh.training.collect_demos import (
    ROLE_TO_IDX,
    DemoStep,
    _emit_local_packets,
    collect_demos,
)


def _align_membranes(
    prev_ids: list[str],
    u1_prev: torch.Tensor,
    u2_prev: torch.Tensor,
    cur_ids: list[str],
    hidden_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Carry persistent membrane potentials across steps by matching robot_id (vectorized)."""
    n_cur = len(cur_ids)
    u1 = torch.zeros((n_cur, hidden_dim), dtype=torch.float32, device=device)
    u2 = torch.zeros((n_cur, hidden_dim), dtype=torch.float32, device=device)
    if not prev_ids or n_cur == 0:
        return u1, u2
    prev_map = {rid: idx for idx, rid in enumerate(prev_ids)}
    cur_idx_list: list[int] = []
    prev_idx_list: list[int] = []
    for cur_idx, rid in enumerate(cur_ids):
        p_idx = prev_map.get(rid)
        if p_idx is not None:
            cur_idx_list.append(cur_idx)
            prev_idx_list.append(p_idx)
    if cur_idx_list:
        ci = torch.tensor(cur_idx_list, dtype=torch.long, device=device)
        pi = torch.tensor(prev_idx_list, dtype=torch.long, device=device)
        u1 = u1.index_copy(0, ci, u1_prev.index_select(0, pi))
        u2 = u2.index_copy(0, ci, u2_prev.index_select(0, pi))
    return u1, u2


def _preload_episodes(
    episodes: list[list[DemoStep]],
    device: torch.device,
) -> list[list[dict[str, Any]]]:
    """Pre-move episode tensors to device once and precompute step-to-step alignment indices."""
    preloaded: list[list[dict[str, Any]]] = []
    for ep in episodes:
        if not ep:
            continue
        p_ep: list[dict[str, Any]] = []
        prev_map: dict[str, int] = {}
        for step in ep:
            n_cur = len(step.node_ids)
            cur_idx_list: list[int] = []
            prev_idx_list: list[int] = []
            if prev_map:
                for ci, rid in enumerate(step.node_ids):
                    pi = prev_map.get(rid)
                    if pi is not None:
                        cur_idx_list.append(ci)
                        prev_idx_list.append(pi)
            same_order = (
                len(prev_map) == n_cur
                and len(cur_idx_list) == n_cur
                and cur_idx_list == prev_idx_list
            )
            labels_d = step.labels.to(device, non_blocking=True)
            valid_d = labels_d != -100
            has_valid = bool(torch.any(valid_d).item())
            p_ep.append(
                {
                    "n_nodes": n_cur,
                    "x": step.x.to(device, non_blocking=True),
                    "edge_index": step.edge_index.to(device, non_blocking=True),
                    "edge_attr": step.edge_attr.to(device, non_blocking=True),
                    "labels_valid": labels_d[valid_d] if has_valid else None,
                    "valid_mask": valid_d if has_valid else None,
                    "n_valid": int(valid_d.sum().item()) if has_valid else 0,
                    "dt_t": torch.tensor(step.dt, dtype=torch.float32, device=device),
                    "same_order": same_order,
                    "cur_idx": torch.tensor(cur_idx_list, dtype=torch.long, device=device) if cur_idx_list else None,
                    "prev_idx": torch.tensor(prev_idx_list, dtype=torch.long, device=device) if prev_idx_list else None,
                }
            )
            prev_map = {rid: i for i, rid in enumerate(step.node_ids)}
        preloaded.append(p_ep)
    return preloaded


def train_snn_bc(
    model: NeuroMeshSNNCell,
    episodes: list[list[DemoStep]],
    epochs: int = 20,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    chunk_len: int = 16,
    target_firing_rate: float = 0.15,
    lambda_homeo: float = 4.0,
    device: str = "cpu",
    log_prefix: str | None = None,
) -> dict[str, list[float]]:
    """Train NeuroMeshSNNCell with truncated BPTT and L1+L2 homeostatic firing-rate loss.

    Membranes are detached (NEVER reset) at chunk boundaries to preserve CT dynamics.
    """
    dev = torch.device(device)
    model.to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    pre_eps = _preload_episodes(episodes, dev)

    history: dict[str, list[float]] = {
        "loss": [],
        "ce_loss": [],
        "firing_rate": [],
        "fr_l1": [],
        "fr_l2": [],
        "fr_total": [],
        "acc": [],
    }

    t_tr0 = time.perf_counter()
    for ep_i in range(epochs):
        ep_loss = 0.0
        ep_ce = 0.0
        ep_fr_l1 = 0.0
        ep_fr_l2 = 0.0
        ep_fr_tot = 0.0
        ep_correct = 0
        ep_total = 0
        n_chunks = 0

        for episode in pre_eps:
            u1_prev = torch.empty((0, model.hidden_dim), device=dev)
            u2_prev = torch.empty((0, model.hidden_dim), device=dev)

            for start in range(0, len(episode), chunk_len):
                chunk = episode[start : start + chunk_len]
                opt.zero_grad(set_to_none=True)

                # Detach (do NOT reset!) persistent membranes at chunk boundary
                u1_prev = u1_prev.detach()
                u2_prev = u2_prev.detach()

                chunk_ce = torch.zeros((), device=dev)
                chunk_fr_l1 = torch.zeros((), device=dev)
                chunk_fr_l2 = torch.zeros((), device=dev)
                chunk_fr_tot = torch.zeros((), device=dev)
                valid_steps = 0

                for st in chunk:
                    if st["same_order"]:
                        u1_in, u2_in = u1_prev, u2_prev
                    else:
                        u1_in = torch.zeros((st["n_nodes"], model.hidden_dim), dtype=torch.float32, device=dev)
                        u2_in = torch.zeros((st["n_nodes"], model.hidden_dim), dtype=torch.float32, device=dev)
                        if st["cur_idx"] is not None:
                            u1_in = u1_in.index_copy(0, st["cur_idx"], u1_prev.index_select(0, st["prev_idx"]))
                            u2_in = u2_in.index_copy(0, st["cur_idx"], u2_prev.index_select(0, st["prev_idx"]))

                    out = model.forward_with_traces(
                        st["x"], st["edge_index"], st["edge_attr"], u1_in, u2_in, st["dt_t"]
                    )
                    logits = out["logits"]
                    u1_prev = out["u1_out"]
                    u2_prev = out["u2_out"]

                    if st["n_valid"] > 0:
                        lv = logits[st["valid_mask"]]
                        chunk_ce = chunk_ce + F.cross_entropy(lv, st["labels_valid"])
                        ep_correct += int((lv.argmax(dim=-1) == st["labels_valid"]).sum().item())
                        ep_total += st["n_valid"]
                        valid_steps += 1
                    chunk_fr_l1 = chunk_fr_l1 + out["fr_l1"].mean()
                    chunk_fr_l2 = chunk_fr_l2 + out["fr_l2"].mean()
                    chunk_fr_tot = chunk_fr_tot + out["fr_total"].mean()

                if valid_steps == 0:
                    continue
                ce_mean = chunk_ce / valid_steps
                inv_len = 1.0 / len(chunk)
                fr_l1_mean = chunk_fr_l1 * inv_len
                fr_l2_mean = chunk_fr_l2 * inv_len
                fr_tot_mean = chunk_fr_tot * inv_len
                homeo_loss = lambda_homeo * (
                    (fr_tot_mean - target_firing_rate).pow(2)
                    + 0.25 * (fr_l2_mean - target_firing_rate).pow(2)
                )
                total_loss = ce_mean + homeo_loss
                total_loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()

                ep_loss += float(total_loss.item())
                ep_ce += float(ce_mean.item())
                ep_fr_l1 += float(fr_l1_mean.item())
                ep_fr_l2 += float(fr_l2_mean.item())
                ep_fr_tot += float(fr_tot_mean.item())
                n_chunks += 1

        if n_chunks > 0:
            history["loss"].append(ep_loss / n_chunks)
            history["ce_loss"].append(ep_ce / n_chunks)
            history["fr_l1"].append(ep_fr_l1 / n_chunks)
            history["fr_l2"].append(ep_fr_l2 / n_chunks)
            history["fr_total"].append(ep_fr_tot / n_chunks)
            history["firing_rate"].append(ep_fr_tot / n_chunks)
            history["acc"].append(ep_correct / max(ep_total, 1))
        if log_prefix and ((ep_i + 1) % 5 == 0 or ep_i == 0 or ep_i == epochs - 1):
            print(
                f"  [{log_prefix} ep {ep_i+1}/{epochs}] ({time.perf_counter()-t_tr0:.1f}s) "
                f"loss={history['loss'][-1]:.4f} acc={history['acc'][-1]:.3f} fr={history['fr_total'][-1]:.3f}"
            )

    return history


def run_dagger_round(
    model: nn.Module,
    sim_cfg: dict[str, Any],
    seed: int,
    model_type: str = "snn",
    num_robots: int = 14,
    num_steps: int = 120,
    epoch_dt: float = 0.5,
    sub_dt: float = 0.1,
    link_drop_prob: float = 0.0,
    device: str = "cpu",
) -> list[DemoStep]:
    """Roll out student policy via DecentralizedExecutor and relabel visited states with oracle."""
    dev = torch.device(device)
    model.to(dev)
    model.eval()
    pcfg = PlasticityConfig.from_config(sim_cfg)
    pcfg.link_drop_prob = float(link_drop_prob)
    mesh = MeshNetwork(config=pcfg, portal_id="portal")
    sim = SimBackend(sim_cfg, num_robots=num_robots, seed=seed, mesh=mesh)
    rng = np.random.default_rng(seed + 419)
    oracle = OracleTeacher()
    executor = DecentralizedExecutor(seed=seed + 911)
    steps_per_epoch = max(1, int(round(epoch_dt / sub_dt)))

    mesh.update_topology_and_heartbeats(sim.get_active_edges(), sim.robots, sim.time_s, sub_dt, rng=rng, dv_rounds=3)

    def _on_ack(robot_id: str, cid: str) -> None:
        ctrl = sim.controllers.get(robot_id)
        if ctrl is not None:
            ctrl.mark_casualty_exfiltrated(cid)

    prev_ids: list[str] = []
    hdim = getattr(model, "hidden_dim", 64)
    u1_prev = torch.empty((0, hdim), device=dev)
    u2_prev = torch.empty((0, hdim), device=dev)
    h_prev = torch.empty((0, hdim), device=dev)
    collected: list[DemoStep] = []

    with torch.no_grad():
        for _ in range(num_steps):
            node_ids, x, edge_index, edge_attr = build_local_graph_tensors(
                sim.robots,
                mesh,
                sim.tunnel_map.width_m,
                sim.tunnel_map.height_m,
                sim.r_comm_m,
                sim.hazard_field.ambient_temp_c,
                sim.hazard_field.temp_lethal_c,
                controllers=sim.controllers,
                device=dev,
            )
            dt_t = torch.tensor(epoch_dt, dtype=torch.float32, device=dev)
            if model_type == "snn":
                u1_in, u2_in = _align_membranes(prev_ids, u1_prev, u2_prev, node_ids, hdim, dev)
                logits, u1_out, u2_out, _ = model(x, edge_index, edge_attr, u1_in, u2_in, dt_t)
                prev_ids, u1_prev, u2_prev = node_ids, u1_out, u2_out
            elif model_type == "gru":
                h_in = torch.zeros((len(node_ids), hdim), device=dev)
                prev_map = {rid: i for i, rid in enumerate(prev_ids)}
                for ci, rid in enumerate(node_ids):
                    if rid in prev_map:
                        h_in[ci] = h_prev[prev_map[rid]]
                logits, h_out = model(x, edge_index, edge_attr, h_in, dt_t)
                prev_ids, h_prev = node_ids, h_out
            else:
                logits = model(x, edge_index, edge_attr)

            # Query privileged oracle strictly for supervision label_t on visited obs_t
            decisions = oracle.plan(sim)
            labels = np.full(len(node_ids), -100, dtype=np.int64)
            pred_roles = {}
            for idx, rid in enumerate(node_ids):
                r = sim.robots[rid]
                if r.is_portal or r.health != RobotHealthState.ALIVE:
                    continue
                dec = decisions.get(rid)
                if dec is not None and dec.role in ROLE_TO_IDX:
                    labels[idx] = ROLE_TO_IDX[dec.role]
                pred_roles[rid] = ROLE_ORDER[int(logits[idx].argmax().item())]

            collected.append(
                DemoStep(
                    node_ids=node_ids,
                    x=x.cpu(),
                    edge_index=edge_index.cpu(),
                    edge_attr=edge_attr.cpu(),
                    labels=torch.from_numpy(labels),
                    dt=float(epoch_dt),
                )
            )

            # Student executes its predicted roles via DecentralizedExecutor (NO oracle waypoints!)
            executor.apply_roles(sim, mesh, pred_roles)
            for _ in range(steps_per_epoch):
                new_faults = sim.step(dt=sub_dt, enable_random_faults=True)
                if new_faults:
                    executor.register_fault_events(new_faults, sim)
                mesh.update_topology_and_heartbeats(
                    sim.get_active_edges(), sim.robots, sim.time_s, sub_dt, rng=rng
                )
                _emit_local_packets(sim, mesh)
                mesh.route_packets(
                    sim.robots,
                    portal_belief_merge_cb=sim.portal_belief_map.merge_patch,
                    portal_casualty_cb=sim.record_portal_casualty,
                    casualty_ack_cb=_on_ack,
                    rng=rng,
                )
                mesh.update_stigmergic_weights(sim.robots, sub_dt)

    return collected


def train_dense_gnn_bc(
    model: DenseGNNBaseline,
    episodes: list[list[DemoStep]],
    epochs: int = 20,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    device: str = "cpu",
    log_prefix: str | None = None,
) -> dict[str, list[float]]:
    """Train equal-capacity non-spiking DenseGNNBaseline on identical BC/DAgger dataset."""
    dev = torch.device(device)
    model.to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    pre_eps = _preload_episodes(episodes, dev)
    history: dict[str, list[float]] = {"loss": [], "acc": []}

    t_tr0 = time.perf_counter()
    for ep_i in range(epochs):
        total_loss = 0.0
        correct = 0
        total = 0
        n_steps = 0
        for episode in pre_eps:
            for st in episode:
                if st["n_valid"] == 0:
                    continue
                opt.zero_grad(set_to_none=True)
                logits = model(st["x"], st["edge_index"], st["edge_attr"])
                lv = logits[st["valid_mask"]]
                loss = F.cross_entropy(lv, st["labels_valid"])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
                total_loss += float(loss.item())
                correct += int((lv.argmax(dim=-1) == st["labels_valid"]).sum().item())
                total += st["n_valid"]
                n_steps += 1
        history["loss"].append(total_loss / max(n_steps, 1))
        history["acc"].append(correct / max(total, 1))
        if log_prefix and ((ep_i + 1) % 5 == 0 or ep_i == 0 or ep_i == epochs - 1):
            print(
                f"  [{log_prefix} ep {ep_i+1}/{epochs}] ({time.perf_counter()-t_tr0:.1f}s) "
                f"loss={history['loss'][-1]:.4f} acc={history['acc'][-1]:.3f}"
            )
    return history


def train_gru_gnn_bc(
    model: nn.Module,
    episodes: list[list[DemoStep]],
    epochs: int = 20,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    chunk_len: int = 16,
    device: str = "cpu",
    log_prefix: str | None = None,
) -> dict[str, list[float]]:
    """Train equal-capacity stateful GRUGNNBaseline on identical BC/DAgger dataset (truncated BPTT)."""
    dev = torch.device(device)
    model.to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    pre_eps = _preload_episodes(episodes, dev)
    history: dict[str, list[float]] = {"loss": [], "acc": []}

    t_tr0 = time.perf_counter()
    for ep_i in range(epochs):
        ep_loss = 0.0
        correct = 0
        total = 0
        n_chunks = 0
        for episode in pre_eps:
            h_prev = torch.empty((0, model.hidden_dim), device=dev)
            for start in range(0, len(episode), chunk_len):
                chunk = episode[start : start + chunk_len]
                opt.zero_grad(set_to_none=True)
                h_prev = h_prev.detach()  # Detach (never reset) across chunks
                chunk_ce = torch.zeros((), device=dev)
                valid_steps = 0
                for st in chunk:
                    if st["same_order"]:
                        h_in = h_prev
                    else:
                        h_in = torch.zeros((st["n_nodes"], model.hidden_dim), device=dev)
                        if st["cur_idx"] is not None:
                            h_in = h_in.index_copy(0, st["cur_idx"], h_prev.index_select(0, st["prev_idx"]))
                    logits, h_out = model(
                        st["x"], st["edge_index"], st["edge_attr"], h_in, st["dt_t"]
                    )
                    h_prev = h_out
                    if st["n_valid"] > 0:
                        lv = logits[st["valid_mask"]]
                        chunk_ce = chunk_ce + F.cross_entropy(lv, st["labels_valid"])
                        correct += int((lv.argmax(dim=-1) == st["labels_valid"]).sum().item())
                        total += st["n_valid"]
                        valid_steps += 1
                if valid_steps == 0:
                    continue
                loss = chunk_ce / valid_steps
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
                ep_loss += float(loss.item())
                n_chunks += 1
        history["loss"].append(ep_loss / max(n_chunks, 1))
        history["acc"].append(correct / max(total, 1))
        if log_prefix and ((ep_i + 1) % 5 == 0 or ep_i == 0 or ep_i == epochs - 1):
            print(
                f"  [{log_prefix} ep {ep_i+1}/{epochs}] ({time.perf_counter()-t_tr0:.1f}s) "
                f"loss={history['loss'][-1]:.4f} acc={history['acc'][-1]:.3f}"
            )
    return history


def _merge_history(dst: dict[str, list[float]], src: dict[str, list[float]]) -> None:
    for k, vals in src.items():
        dst.setdefault(k, []).extend(vals)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 matched-budget BC + DAgger trainer")
    parser.add_argument("--map", default="configs/momaia_tunnel.yaml")
    parser.add_argument("--config", default="configs/train_default.yaml")
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--history-out", default="results/training_history_stage1.json")
    parser.add_argument("--num-episodes", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--dagger-rounds", type=int, default=None)
    parser.add_argument("--dagger-epochs", type=int, default=None)
    parser.add_argument("--target-spike-rate", type=float, default=None)
    parser.add_argument("--train-drop-prob", type=float, default=0.05)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    with Path(args.config).open("r", encoding="utf-8") as f:
        tcfg = yaml.safe_load(f)
    with Path(args.map).open("r", encoding="utf-8") as f:
        sim_cfg = yaml.safe_load(f)

    bc = tcfg["bc"]
    mcfg = tcfg["model"]
    seed_lo, seed_hi = tcfg["seeds"]["train"]
    n_eps = args.num_episodes or int(bc["num_demo_episodes"])
    n_epochs = args.epochs or int(bc["epochs"])
    n_dagger = args.dagger_rounds if args.dagger_rounds is not None else int(bc["dagger_rounds"])
    d_epochs = args.dagger_epochs if args.dagger_epochs is not None else max(3, n_epochs // 4)
    target_fr = (
        float(args.target_spike_rate)
        if args.target_spike_rate is not None
        else float(bc["target_firing_rate"])
    )
    train_seeds = list(range(seed_lo, min(seed_lo + n_eps, seed_hi + 1)))
    suffix = f"_{args.tag}" if args.tag else ""

    print(
        f"[BC] Collecting {len(train_seeds)} teacher episodes "
        f"(seeds {train_seeds[0]}..{train_seeds[-1]}, S*={target_fr:.3f}, "
        f"p_drop={args.train_drop_prob:.2f}, device={args.device})..."
    )
    t_col = time.perf_counter()
    base_episodes = collect_demos(
        args.map,
        train_seeds=train_seeds,
        fleet_size_range=tuple(bc["fleet_size_range"]),
        episode_steps=int(bc["episode_steps"]),
        link_drop_prob=float(args.train_drop_prob),
    )
    print(f"[BC] Collected {len(base_episodes)} episodes in {time.perf_counter() - t_col:.1f}s")

    t_collect_s = time.perf_counter() - t_col
    t_bc_start = time.perf_counter()

    # Initialize all three models with matched parameter capacity
    snn = NeuroMeshSNNCell(
        node_dim=mcfg["node_dim"],
        edge_dim=mcfg["edge_dim"],
        hidden_dim=mcfg["hidden_dim"],
        num_substeps=mcfg["num_substeps"],
        beta=mcfg["beta"],
        threshold=mcfg["threshold"],
        tau_m=mcfg["tau_m"],
        alpha_atan=mcfg["alpha_atan"],
        num_roles=mcfg["num_roles"],
    )
    dense = DenseGNNBaseline(
        node_dim=mcfg["node_dim"],
        edge_dim=mcfg["edge_dim"],
        hidden_dim=mcfg["hidden_dim"],
        num_roles=mcfg["num_roles"],
    )
    gru = GRUGNNBaseline(
        node_dim=mcfg["node_dim"],
        edge_dim=mcfg["edge_dim"],
        hidden_dim=44,
        num_roles=mcfg["num_roles"],
        tau_m=mcfg["tau_m"],
    )

    snn_params = sum(p.numel() for n, p in snn.named_parameters() if not n.startswith("task_head"))
    dense_params = sum(p.numel() for p in dense.parameters())
    gru_params = sum(p.numel() for p in gru.parameters())
    print(f"[Params] SNN(role)={snn_params} | DenseGNN={dense_params} | GRU-GINE={gru_params}")

    # Phase 1: IDENTICAL BC epoch budget on IDENTICAL 30 base teacher episodes
    lr = float(bc["lr"])
    wd = float(bc["weight_decay"])
    clip = float(bc["grad_clip"])
    chunk_len = int(bc["chunk_len"])
    lam_h = float(bc["lambda_homeo"])
    ep_steps = int(bc["episode_steps"])
    dagger_lr_factor = 0.5
    dagger_lr = lr * dagger_lr_factor
    dagger_eps_per_round = 3
    dagger_num_robots = 14

    snn_full_hist: dict[str, list[float]] = {}
    dense_full_hist: dict[str, list[float]] = {}
    gru_full_hist: dict[str, list[float]] = {}

    t0 = time.perf_counter()
    h_s = train_snn_bc(
        snn, base_episodes, epochs=n_epochs, lr=lr, weight_decay=wd,
        grad_clip=clip, chunk_len=chunk_len, target_firing_rate=target_fr,
        lambda_homeo=lam_h, device=args.device, log_prefix="SNN-BC",
    )
    _merge_history(snn_full_hist, h_s)
    snn_bc_s = time.perf_counter() - t0
    print(
        f"[SNN BC] ({snn_bc_s:.1f}s) loss={h_s['loss'][-1]:.4f}, acc={h_s['acc'][-1]:.3f}, "
        f"fr_l1={h_s['fr_l1'][-1]:.3f}, fr_l2={h_s['fr_l2'][-1]:.3f}, fr_tot={h_s['fr_total'][-1]:.3f}"
    )

    t0 = time.perf_counter()
    h_d = train_dense_gnn_bc(
        dense, base_episodes, epochs=n_epochs, lr=lr, weight_decay=wd,
        grad_clip=clip, device=args.device, log_prefix="Dense-BC",
    )
    _merge_history(dense_full_hist, h_d)
    dense_bc_s = time.perf_counter() - t0
    print(f"[DenseGNN BC] ({dense_bc_s:.1f}s) loss={h_d['loss'][-1]:.4f}, acc={h_d['acc'][-1]:.3f}")

    t0 = time.perf_counter()
    h_g = train_gru_gnn_bc(
        gru, base_episodes, epochs=n_epochs, lr=lr, weight_decay=wd,
        grad_clip=clip, chunk_len=chunk_len, device=args.device, log_prefix="GRU-BC",
    )
    _merge_history(gru_full_hist, h_g)
    gru_bc_s = time.perf_counter() - t0
    print(f"[GRU-GINE BC] ({gru_bc_s:.1f}s) loss={h_g['loss'][-1]:.4f}, acc={h_g['acc'][-1]:.3f}")
    bc_wall_s = time.perf_counter() - t_bc_start

    # Phase 2: Independent ON-POLICY DAgger rollouts per model on identical seed IDs!
    # Each model keeps its own aggregated dataset (30 -> 33 -> 36 episodes) and retrains for
    # d_epochs (6) on the FULL aggregated pool at lr * 0.5.
    t_dag_start = time.perf_counter()
    snn_agg = list(base_episodes)
    dense_agg = list(base_episodes)
    gru_agg = list(base_episodes)
    dagger_seeds_used: list[list[int]] = []
    for r in range(n_dagger):
        t_r = time.perf_counter()
        d_seeds = [min(seed_hi, seed_lo + len(train_seeds) + r * dagger_eps_per_round + j) for j in range(dagger_eps_per_round)]
        dagger_seeds_used.append(d_seeds)
        for ds in d_seeds:
            snn_agg.append(
                run_dagger_round(
                    snn, sim_cfg, seed=ds, model_type="snn",
                    num_robots=dagger_num_robots,
                    num_steps=ep_steps,
                    link_drop_prob=float(args.train_drop_prob),
                    device=args.device,
                )
            )
            dense_agg.append(
                run_dagger_round(
                    dense, sim_cfg, seed=ds, model_type="dense",
                    num_robots=dagger_num_robots,
                    num_steps=ep_steps,
                    link_drop_prob=float(args.train_drop_prob),
                    device=args.device,
                )
            )
            gru_agg.append(
                run_dagger_round(
                    gru, sim_cfg, seed=ds, model_type="gru",
                    num_robots=dagger_num_robots,
                    num_steps=ep_steps,
                    link_drop_prob=float(args.train_drop_prob),
                    device=args.device,
                )
            )
        t_rs = time.perf_counter()
        h_s = train_snn_bc(
            snn, snn_agg, epochs=d_epochs, lr=dagger_lr, weight_decay=wd,
            grad_clip=clip, chunk_len=chunk_len, target_firing_rate=target_fr,
            lambda_homeo=lam_h, device=args.device, log_prefix=f"SNN-D{r+1}",
        )
        t_rd = time.perf_counter()
        h_d = train_dense_gnn_bc(
            dense, dense_agg, epochs=d_epochs, lr=dagger_lr, weight_decay=wd,
            grad_clip=clip, device=args.device, log_prefix=f"Dense-D{r+1}",
        )
        t_rg = time.perf_counter()
        h_g = train_gru_gnn_bc(
            gru, gru_agg, epochs=d_epochs, lr=dagger_lr, weight_decay=wd,
            grad_clip=clip, chunk_len=chunk_len, device=args.device, log_prefix=f"GRU-D{r+1}",
        )
        t_rend = time.perf_counter()
        _merge_history(snn_full_hist, h_s)
        _merge_history(dense_full_hist, h_d)
        _merge_history(gru_full_hist, h_g)
        print(
            f"[DAgger {r + 1}/{n_dagger}] ({t_rend - t_r:.1f}s; roll={t_rs - t_r:.1f}s, "
            f"SNN={t_rd - t_rs:.1f}s, Dense={t_rg - t_rd:.1f}s, GRU={t_rend - t_rg:.1f}s) "
            f"n_eps={len(snn_agg)} | "
            f"SNN acc={h_s['acc'][-1]:.3f} (fr_tot={h_s['fr_total'][-1]:.3f}) | "
            f"Dense acc={h_d['acc'][-1]:.3f} | GRU acc={h_g['acc'][-1]:.3f}"
        )
    dagger_wall_s = time.perf_counter() - t_dag_start

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(snn.cpu().state_dict(), out_dir / f"neuromesh_snn_bc{suffix}.pt")
    torch.save(dense.cpu().state_dict(), out_dir / f"dense_gnn_bc{suffix}.pt")
    torch.save(gru.cpu().state_dict(), out_dir / f"gru_gine_bc{suffix}.pt")

    total_epochs = n_epochs + n_dagger * d_epochs
    snapshot = {
        "map": args.map,
        "config": args.config,
        "tag": args.tag,
        "seed": args.seed,
        "device": args.device,
        "train_seeds": [train_seeds[0], train_seeds[-1]],
        "dagger_mode": "independent_on_policy",
        "dagger_seeds": dagger_seeds_used,
        "dagger_episodes_per_round": dagger_eps_per_round,
        "dagger_num_robots": dagger_num_robots,
        "dagger_lr_factor": dagger_lr_factor,
        "bc_lr": lr,
        "dagger_lr": dagger_lr,
        "episode_steps": ep_steps,
        "epoch_dt_s": 0.5,
        "episode_horizon_s": float(ep_steps) * 0.5,
        "num_base_episodes": len(base_episodes),
        "num_total_episodes": len(snn_agg),
        "bc_epochs": n_epochs,
        "dagger_rounds": n_dagger,
        "dagger_epochs_per_round": d_epochs,
        "total_epochs_each_model": total_epochs,
        "target_spike_rate": target_fr,
        "train_drop_prob": float(args.train_drop_prob),
        "lambda_homeo": lam_h,
        "snn_role_params": snn_params,
        "dense_params": dense_params,
        "gru_params": gru_params,
        "final_snn_acc": snn_full_hist["acc"][-1],
        "final_snn_fr_l1": snn_full_hist["fr_l1"][-1],
        "final_snn_fr_l2": snn_full_hist["fr_l2"][-1],
        "final_snn_fr_total": snn_full_hist["fr_total"][-1],
        "final_dense_acc": dense_full_hist["acc"][-1],
        "final_gru_acc": gru_full_hist["acc"][-1],
        "collect_wall_s": t_collect_s,
        "bc_wall_s": bc_wall_s,
        "snn_bc_wall_s": snn_bc_s,
        "dense_bc_wall_s": dense_bc_s,
        "gru_bc_wall_s": gru_bc_s,
        "dagger_wall_s": dagger_wall_s,
        "wall_time_s": time.perf_counter() - t_start,
        "histories": {
            "snn": snn_full_hist,
            "dense_gnn": dense_full_hist,
            "gru_gine": gru_full_hist,
        },
    }
    hist_path = Path(args.history_out)
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    (out_dir / f"run_config_stage1{suffix}.json").write_text(
        json.dumps({k: v for k, v in snapshot.items() if k != "histories"}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[Saved] Checkpoints -> {out_dir} | History -> {hist_path} | Time: {snapshot['wall_time_s']:.1f}s")


if __name__ == "__main__":
    main()
