"""Stage 1: Truncated-BPTT Behavior Cloning + Homeostatic Loss + DAgger relabeling."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from neuromesh.baselines.dense_gnn import DenseGNNBaseline
from neuromesh.core.mesh_plasticity import MeshNetwork, PlasticityConfig
from neuromesh.core.snn_cell import (
    ROLE_ORDER,
    NeuroMeshSNNCell,
    build_local_graph_tensors,
)
from neuromesh.core.types import RobotHealthState
from neuromesh.sim.oracle_teacher import OracleTeacher
from neuromesh.sim.sim_backend import SimBackend
from neuromesh.training.collect_demos import ROLE_TO_IDX, DemoStep, collect_demos


def _align_membranes(
    prev_ids: list[str],
    u1_prev: torch.Tensor,
    u2_prev: torch.Tensor,
    cur_ids: list[str],
    hidden_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Carry persistent membrane potentials across steps by matching robot_id."""
    u1 = torch.zeros((len(cur_ids), hidden_dim), dtype=torch.float32, device=device)
    u2 = torch.zeros((len(cur_ids), hidden_dim), dtype=torch.float32, device=device)
    if not prev_ids:
        return u1, u2
    prev_map = {rid: idx for idx, rid in enumerate(prev_ids)}
    for cur_idx, rid in enumerate(cur_ids):
        p_idx = prev_map.get(rid)
        if p_idx is not None:
            u1[cur_idx] = u1_prev[p_idx]
            u2[cur_idx] = u2_prev[p_idx]
    return u1, u2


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
) -> dict[str, list[float]]:
    """Train NeuroMeshSNNCell with truncated BPTT and homeostatic firing-rate loss.

    Membranes are detached (NEVER reset) at chunk boundaries to preserve CT dynamics.
    """
    dev = torch.device(device)
    model.to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: dict[str, list[float]] = {"loss": [], "ce_loss": [], "firing_rate": [], "acc": []}

    for _ in range(epochs):
        ep_loss = 0.0
        ep_ce = 0.0
        ep_fr = 0.0
        ep_correct = 0
        ep_total = 0
        n_chunks = 0

        for episode in episodes:
            if not episode:
                continue
            prev_ids: list[str] = []
            u1_prev = torch.empty((0, model.hidden_dim), device=dev)
            u2_prev = torch.empty((0, model.hidden_dim), device=dev)

            for start in range(0, len(episode), chunk_len):
                chunk = episode[start : start + chunk_len]
                opt.zero_grad()

                # Detach (do NOT reset!) persistent membranes at chunk boundary
                u1_prev = u1_prev.detach()
                u2_prev = u2_prev.detach()

                chunk_ce = torch.zeros((), device=dev)
                chunk_fr = torch.zeros((), device=dev)
                valid_steps = 0

                for step in chunk:
                    u1_in, u2_in = _align_membranes(
                        prev_ids, u1_prev, u2_prev, step.node_ids, model.hidden_dim, dev
                    )
                    dt_t = torch.tensor(step.dt, dtype=torch.float32, device=dev)
                    logits, u1_out, u2_out, firing_rate = model(
                        step.x.to(dev),
                        step.edge_index.to(dev),
                        step.edge_attr.to(dev),
                        u1_in,
                        u2_in,
                        dt_t,
                    )
                    prev_ids = step.node_ids
                    u1_prev = u1_out
                    u2_prev = u2_out

                    labels = step.labels.to(dev)
                    valid = labels != -100
                    if torch.any(valid):
                        chunk_ce = chunk_ce + F.cross_entropy(logits[valid], labels[valid])
                        preds = logits[valid].argmax(dim=-1)
                        ep_correct += int((preds == labels[valid]).sum().item())
                        ep_total += int(valid.sum().item())
                        valid_steps += 1
                    chunk_fr = chunk_fr + firing_rate.mean()

                if valid_steps == 0:
                    continue
                ce_mean = chunk_ce / valid_steps
                fr_mean = chunk_fr / len(chunk)
                homeo_loss = lambda_homeo * (fr_mean - target_firing_rate).pow(2)
                total_loss = ce_mean + homeo_loss
                total_loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()

                ep_loss += float(total_loss.item())
                ep_ce += float(ce_mean.item())
                ep_fr += float(fr_mean.item())
                n_chunks += 1

        if n_chunks > 0:
            history["loss"].append(ep_loss / n_chunks)
            history["ce_loss"].append(ep_ce / n_chunks)
            history["firing_rate"].append(ep_fr / n_chunks)
            history["acc"].append(ep_correct / max(ep_total, 1))

    return history


def run_dagger_round(
    model: NeuroMeshSNNCell,
    sim_cfg: dict[str, Any],
    seed: int,
    num_robots: int = 12,
    num_steps: int = 30,
    epoch_dt: float = 0.5,
    sub_dt: float = 0.1,
    device: str = "cpu",
) -> list[DemoStep]:
    """Roll out the student policy and relabel visited states with the privileged oracle."""
    dev = torch.device(device)
    model.eval()
    sim = SimBackend(sim_cfg, num_robots=num_robots, seed=seed)
    mesh = MeshNetwork(config=PlasticityConfig.from_config(sim_cfg), portal_id=sim.portal_id)
    oracle = OracleTeacher()
    steps_per_epoch = max(1, int(round(epoch_dt / sub_dt)))

    prev_ids: list[str] = []
    u1_prev = torch.empty((0, model.hidden_dim), device=dev)
    u2_prev = torch.empty((0, model.hidden_dim), device=dev)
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
            u1_in, u2_in = _align_membranes(
                prev_ids, u1_prev, u2_prev, node_ids, model.hidden_dim, dev
            )
            dt_t = torch.tensor(epoch_dt, dtype=torch.float32, device=dev)
            logits, u1_out, u2_out, _ = model(x, edge_index, edge_attr, u1_in, u2_in, dt_t)
            prev_ids, u1_prev, u2_prev = node_ids, u1_out, u2_out

            # Query privileged oracle on visited state for DAgger label
            decisions = oracle.plan(sim)
            labels = np.full(len(node_ids), -100, dtype=np.int64)
            portal_xy = sim.get_portal_xy()
            for idx, rid in enumerate(node_ids):
                r = sim.robots[rid]
                if r.is_portal or r.health != RobotHealthState.ALIVE:
                    continue
                dec = decisions.get(rid)
                if dec is not None and dec.role in ROLE_TO_IDX:
                    labels[idx] = ROLE_TO_IDX[dec.role]

                # Student executes its predicted role (with safe fallback goal)
                pred_role = ROLE_ORDER[int(logits[idx].argmax().item())]
                if pred_role.value == "RETREAT" or pred_role.value == "MULE":
                    sim.send_waypoint_goal(rid, portal_xy[0], portal_xy[1], pred_role.value)
                elif dec is not None:
                    sim.send_waypoint_goal(rid, dec.goal_xy[0], dec.goal_xy[1], pred_role.value)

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
            for _ in range(steps_per_epoch):
                sim.step(dt=sub_dt, enable_random_faults=True)
                mesh.update_topology_and_heartbeats(
                    sim.get_active_edges(), sim.robots, sim.time_s, sub_dt
                )

    return collected


def train_dense_gnn_bc(
    model: DenseGNNBaseline,
    episodes: list[list[DemoStep]],
    epochs: int = 20,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    device: str = "cpu",
) -> dict[str, list[float]]:
    """Train equal-capacity non-spiking DenseGNNBaseline on identical BC dataset."""
    dev = torch.device(device)
    model.to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history: dict[str, list[float]] = {"loss": [], "acc": []}

    for _ in range(epochs):
        total_loss = 0.0
        correct = 0
        total = 0
        n_steps = 0
        for episode in episodes:
            for step in episode:
                labels = step.labels.to(dev)
                valid = labels != -100
                if not torch.any(valid):
                    continue
                opt.zero_grad()
                logits = model(step.x.to(dev), step.edge_index.to(dev), step.edge_attr.to(dev))
                loss = F.cross_entropy(logits[valid], labels[valid])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
                total_loss += float(loss.item())
                correct += int((logits[valid].argmax(dim=-1) == labels[valid]).sum().item())
                total += int(valid.sum().item())
                n_steps += 1
        history["loss"].append(total_loss / max(n_steps, 1))
        history["acc"].append(correct / max(total, 1))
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
) -> dict[str, list[float]]:
    """Train equal-capacity stateful GRUGNNBaseline on identical BC dataset (truncated BPTT)."""
    dev = torch.device(device)
    model.to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history: dict[str, list[float]] = {"loss": [], "acc": []}

    for _ in range(epochs):
        ep_loss = 0.0
        correct = 0
        total = 0
        n_chunks = 0
        for episode in episodes:
            if not episode:
                continue
            prev_ids: list[str] = []
            h_prev = torch.empty((0, model.hidden_dim), device=dev)
            for start in range(0, len(episode), chunk_len):
                chunk = episode[start : start + chunk_len]
                opt.zero_grad()
                h_prev = h_prev.detach()  # Detach (never reset) across chunks
                chunk_ce = torch.zeros((), device=dev)
                valid_steps = 0
                for step in chunk:
                    h_in = torch.zeros((len(step.node_ids), model.hidden_dim), device=dev)
                    prev_map = {rid: idx for idx, rid in enumerate(prev_ids)}
                    for ci, rid in enumerate(step.node_ids):
                        pi = prev_map.get(rid)
                        if pi is not None:
                            h_in[ci] = h_prev[pi]
                    dt_t = torch.tensor(step.dt, dtype=torch.float32, device=dev)
                    logits, h_out = model(
                        step.x.to(dev),
                        step.edge_index.to(dev),
                        step.edge_attr.to(dev),
                        h_in,
                        dt_t,
                    )
                    prev_ids = step.node_ids
                    h_prev = h_out
                    labels = step.labels.to(dev)
                    valid = labels != -100
                    if torch.any(valid):
                        chunk_ce = chunk_ce + F.cross_entropy(logits[valid], labels[valid])
                        correct += int((logits[valid].argmax(dim=-1) == labels[valid]).sum().item())
                        total += int(valid.sum().item())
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
    return history


def main() -> None:
    import json

    from neuromesh.baselines.gru_gnn import GRUGNNBaseline

    parser = argparse.ArgumentParser(description="Stage 1 BC + DAgger trainer for NeuroMesh SNN")
    parser.add_argument("--map", default="configs/momaia_tunnel.yaml")
    parser.add_argument("--config", default="configs/train_default.yaml")
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--num-episodes", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--target-spike-rate",
        type=float,
        default=None,
        help="Override homeostatic target S* (e.g. 0.05, 0.10, 0.15)",
    )
    parser.add_argument(
        "--train-drop-prob",
        type=float,
        default=0.0,
        help="Bernoulli link drop probability during demo collection (e.g. 0.0, 0.05, 0.10)",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Optional suffix tag for non-destructive sweep checkpoint outputs",
    )
    parser.add_argument(
        "--skip-gru",
        action="store_true",
        help="Skip training the equal-capacity GRU-GINE baseline",
    )
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as f:
        tcfg = yaml.safe_load(f)
    with Path(args.map).open("r", encoding="utf-8") as f:
        sim_cfg = yaml.safe_load(f)

    bc = tcfg["bc"]
    mcfg = tcfg["model"]
    seed_lo, seed_hi = tcfg["seeds"]["train"]
    n_eps = args.num_episodes or int(bc["num_demo_episodes"])
    n_epochs = args.epochs or int(bc["epochs"])
    target_fr = (
        float(args.target_spike_rate)
        if args.target_spike_rate is not None
        else float(bc["target_firing_rate"])
    )
    train_seeds = list(range(seed_lo, min(seed_lo + n_eps, seed_hi + 1)))
    suffix = f"_{args.tag}" if args.tag else ""

    print(
        f"[BC] Collecting {len(train_seeds)} teacher episodes "
        f"(seeds {train_seeds[0]}..{train_seeds[-1]}, S*={target_fr:.3f}, p_drop={args.train_drop_prob:.2f})..."
    )
    episodes = collect_demos(
        args.map,
        train_seeds=train_seeds,
        fleet_size_range=tuple(bc["fleet_size_range"]),
        episode_steps=int(bc["episode_steps"]),
        link_drop_prob=float(args.train_drop_prob),
    )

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
    hist = train_snn_bc(
        snn,
        episodes,
        epochs=n_epochs,
        lr=float(bc["lr"]),
        weight_decay=float(bc["weight_decay"]),
        grad_clip=float(bc["grad_clip"]),
        chunk_len=int(bc["chunk_len"]),
        target_firing_rate=target_fr,
        lambda_homeo=float(bc["lambda_homeo"]),
    )
    print(f"[BC] Final loss={hist['loss'][-1]:.4f}, acc={hist['acc'][-1]:.3f}, firing_rate={hist['firing_rate'][-1]:.3f}")

    for r in range(int(bc["dagger_rounds"])):
        d_seed = min(seed_hi, seed_lo + len(train_seeds) + r)
        episodes.append(run_dagger_round(snn, sim_cfg, seed=d_seed))
        hist = train_snn_bc(
            snn,
            episodes[-4:],
            epochs=max(3, n_epochs // 4),
            lr=float(bc["lr"]) * 0.5,
            chunk_len=int(bc["chunk_len"]),
            target_firing_rate=target_fr,
            lambda_homeo=float(bc["lambda_homeo"]),
        )
        print(f"[DAgger {r + 1}] acc={hist['acc'][-1]:.3f}, firing_rate={hist['firing_rate'][-1]:.3f}")

    dense = DenseGNNBaseline(
        node_dim=mcfg["node_dim"],
        edge_dim=mcfg["edge_dim"],
        hidden_dim=mcfg["hidden_dim"],
        num_roles=mcfg["num_roles"],
    )
    d_hist = train_dense_gnn_bc(dense, episodes, epochs=max(5, n_epochs // 2), lr=float(bc["lr"]))
    print(f"[DenseGNN BC] Final loss={d_hist['loss'][-1]:.4f}, acc={d_hist['acc'][-1]:.3f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(snn.state_dict(), out_dir / f"neuromesh_snn_bc{suffix}.pt")
    torch.save(dense.state_dict(), out_dir / f"dense_gnn_bc{suffix}.pt")

    gru_params = 0
    gru_acc = None
    if not args.skip_gru:
        gru = GRUGNNBaseline(
            node_dim=mcfg["node_dim"],
            edge_dim=mcfg["edge_dim"],
            hidden_dim=44,
            num_roles=mcfg["num_roles"],
            tau_m=mcfg["tau_m"],
        )
        g_hist = train_gru_gnn_bc(
            gru,
            episodes,
            epochs=max(5, n_epochs // 2),
            lr=float(bc["lr"]),
            chunk_len=int(bc["chunk_len"]),
        )
        gru_params = sum(p.numel() for p in gru.parameters())
        gru_acc = g_hist["acc"][-1]
        print(f"[GRU-GINE BC] Final loss={g_hist['loss'][-1]:.4f}, acc={gru_acc:.3f}, params={gru_params}")
        torch.save(gru.state_dict(), out_dir / f"gru_gnn_bc{suffix}.pt")

    # Record active configuration snapshot alongside saved checkpoints
    snapshot = {
        "map": args.map,
        "config": args.config,
        "tag": args.tag,
        "train_seeds": [train_seeds[0], train_seeds[-1]],
        "num_episodes": len(train_seeds),
        "epochs": n_epochs,
        "target_spike_rate": target_fr,
        "train_drop_prob": float(args.train_drop_prob),
        "lambda_homeo": float(bc["lambda_homeo"]),
        "snn_role_params": sum(
            p.numel() for n, p in snn.named_parameters() if not n.startswith("task_head")
        ),
        "dense_params": sum(p.numel() for p in dense.parameters()),
        "gru_params": gru_params,
        "final_snn_acc": hist["acc"][-1],
        "final_snn_firing_rate": hist["firing_rate"][-1],
        "final_dense_acc": d_hist["acc"][-1],
        "final_gru_acc": gru_acc,
    }
    (out_dir / f"run_config{suffix}.json").write_text(
        json.dumps(snapshot, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[Saved] Checkpoints + config snapshot written to {out_dir}")


if __name__ == "__main__":
    main()
