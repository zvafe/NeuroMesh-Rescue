"""GPU-accelerated CTDE PPO trainer with parallel multi-core rollout workers."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neuromesh.core.critic import CentralizedCritic
from neuromesh.core.hooks import ConservatismConfig
from neuromesh.core.snn_cell import (
    EDGE_FEAT_DIM,
    FRONTIER_FEAT_DIM,
    MAX_FRONTIERS,
    NODE_FEAT_DIM,
    NeuroMeshSNNCell,
    build_local_graph_np,
)
from neuromesh.core.types import RobotMode
from neuromesh.sim.sim_backend import ExploreSimBackend


@dataclass(slots=True)
class RewardConfig:
    """Pure courageous exploration + multi-hop connected sync reward (NO spike-count penalty)."""

    w_coverage: float = 70.0
    w_base_synced_cov: float = 40.0
    w_step_s: float = 0.08
    w_complete_bonus: float = 15.0
    complete_threshold: float = 0.95
    conservatism: float = 0.0


@dataclass(slots=True)
class StepRecord:
    """One decision-epoch transition for a single episode (stored in compact numpy)."""

    x: np.ndarray              # [N, NODE_FEAT_DIM]
    edge_index: np.ndarray     # [2, E]
    edge_attr: np.ndarray      # [E, EDGE_FEAT_DIM]
    frontier_feats: np.ndarray # [N, K, FRONTIER_FEAT_DIM]
    frontier_mask: np.ndarray  # [N, K] bool
    action_mask: np.ndarray    # [N] bool (True where robot actually sampled an exploring action)
    actions: np.ndarray        # [N] int64
    old_log_probs: np.ndarray  # [N] float32
    global_stats: np.ndarray   # [GLOBAL_STATS_DIM]
    old_value: float
    reward: float
    dt: float
    done: bool
    firing_rate: float


def _align_membranes(
    prev_n: int,
    u1_prev: torch.Tensor,
    u2_prev: torch.Tensor,
    cur_n: int,
    hidden_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if prev_n == cur_n:
        return u1_prev, u2_prev
    u1 = torch.zeros((cur_n, hidden_dim), dtype=torch.float32, device=device)
    u2 = torch.zeros((cur_n, hidden_dim), dtype=torch.float32, device=device)
    m = min(prev_n, cur_n)
    if m > 0:
        u1[:m] = u1_prev[:m]
        u2[:m] = u2_prev[:m]
    return u1, u2


def compute_gae(
    rewards: list[float],
    values: list[float],
    dts: list[float],
    dones: list[bool],
    last_value: float = 0.0,
    gamma_per_step: float = 0.99,
    eta_time: float = 0.0,
    gae_lambda: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    t_len = len(rewards)
    adv = np.zeros(t_len, dtype=np.float32)
    ret = np.zeros(t_len, dtype=np.float32)
    gae = 0.0
    for k in reversed(range(t_len)):
        next_val = last_value if k == t_len - 1 else values[k + 1]
        non_term = 0.0 if dones[k] else 1.0
        gamma_k = math.exp(-eta_time * dts[k]) if eta_time > 0.0 else gamma_per_step
        delta = rewards[k] + gamma_k * next_val * non_term - values[k]
        gae = delta + gamma_k * gae_lambda * non_term * gae
        adv[k] = gae
        ret[k] = gae + values[k]
    return adv, ret


# Worker globals (initialized per worker process to avoid reloading overhead)
_WORKER_ACTOR: NeuroMeshSNNCell | None = None
_WORKER_CRITIC: CentralizedCritic | None = None


def _init_worker(hidden_dim: int, num_substeps: int) -> None:
    global _WORKER_ACTOR, _WORKER_CRITIC
    torch.set_num_threads(1)
    _WORKER_ACTOR = NeuroMeshSNNCell(hidden_dim=hidden_dim, num_substeps=num_substeps)
    _WORKER_CRITIC = CentralizedCritic(hidden_dim=hidden_dim)
    _WORKER_ACTOR.eval()
    _WORKER_CRITIC.eval()


def _rollout_episode_worker(args: dict[str, Any]) -> dict[str, Any]:
    """Run one complete exploration episode inside a CPU worker process."""
    global _WORKER_ACTOR, _WORKER_CRITIC
    if _WORKER_ACTOR is None or _WORKER_CRITIC is None:
        _init_worker(args["hidden_dim"], args["num_substeps"])
    assert _WORKER_ACTOR is not None and _WORKER_CRITIC is not None

    _WORKER_ACTOR.load_state_dict(args["actor_state"])
    _WORKER_CRITIC.load_state_dict(args["critic_state"])

    seed = int(args["seed"])
    num_robots = int(args["num_robots"])
    rew_cfg = RewardConfig(**args["reward_cfg"])
    conservatism_cfg = ConservatismConfig(conservatism=rew_cfg.conservatism)

    sim = ExploreSimBackend.from_procedural(
        num_robots=num_robots,
        seed=seed,
        kind=None,
        width_m=float(args["width_m"]),
        height_m=float(args["height_m"]),
        r_comm_m=float(args["r_comm_m"]),
        map_share=bool(args["map_share"]),
        use_peer_intent=bool(args["use_peer_intent"]),
        enable_relays=bool(args["enable_relays"]),
        horizon_s=float(args["horizon_s"]),
        conservatism=conservatism_cfg,
    )

    dt_dec = sim.decision_interval_s
    u1, u2 = _WORKER_ACTOR.init_membranes(num_robots, device="cpu")
    records: list[StepRecord] = []
    completed_bonus_given = False
    ep_return = 0.0

    with torch.no_grad():
        while not sim.is_done():
            node_ids, x_np, ei_np, ea_np, ff_np, fm_np = build_local_graph_np(
                robots=sim.robots,
                mesh=sim.mesh,
                frontiers_by_robot=sim.frontiers_by_robot,
                arena_scale_m=sim.arena_scale_m,
                r_comm_m=sim.r_comm_m,
                max_speed_mps=sim.max_speed_mps,
                max_frontiers=MAX_FRONTIERS,
                use_peer_intent=sim.use_peer_intent,
            )
            gs_np = sim.global_stats_vector()

            x_t = torch.from_numpy(x_np)
            ei_t = torch.from_numpy(ei_np)
            ea_t = torch.from_numpy(ea_np)
            ff_t = torch.from_numpy(ff_np)
            fm_t = torch.from_numpy(fm_np)
            gs_t = torch.from_numpy(gs_np)
            dt_t = torch.tensor(dt_dec, dtype=torch.float32)

            node_embed, u1, u2, fr, _ = _WORKER_ACTOR(x_t, ei_t, ea_t, u1, u2, dt_t)
            logits = _WORKER_ACTOR.score_frontiers(node_embed, ff_t, fm_t)
            value = float(_WORKER_CRITIC(x_t, ei_t, ea_t, gs_t).item())

            n = len(node_ids)
            actions_np = np.zeros(n, dtype=np.int64)
            action_mask_np = np.zeros(n, dtype=bool)
            old_lp_np = np.zeros(n, dtype=np.float32)
            chosen_dict: dict[str, int] = {}

            for i, rid in enumerate(node_ids):
                r = sim.robots[rid]
                has_cands = bool(fm_np[i].any())
                if has_cands and r.mode in (RobotMode.EXPLORING, RobotMode.RELAY, RobotMode.REPORTING):
                    dist = torch.distributions.Categorical(logits=logits[i])
                    act = int(dist.sample().item())
                    if int(fm_np[i].sum()) >= 2:
                        action_mask_np[i] = True
                        old_lp_np[i] = float(dist.log_prob(torch.tensor(act)).item())
                    actions_np[i] = act
                    chosen_dict[rid] = act

            sim.apply_frontier_actions(chosen_dict)
            delta_cov, delta_base_cov = sim.step_physics(dt_dec)

            reward = (
                rew_cfg.w_coverage * delta_cov
                + rew_cfg.w_base_synced_cov * delta_base_cov
                - rew_cfg.w_step_s * dt_dec
            )
            if (not completed_bonus_given) and (
                sim.team_coverage() >= rew_cfg.complete_threshold or sim.all_returned()
            ):
                reward += rew_cfg.w_complete_bonus
                completed_bonus_given = True
            reward += sim.conservatism_penalty(dt_dec)

            done = sim.is_done()
            # Slightly faster horizon end once ≥98% explored and no need to wait forever
            if sim.team_coverage() >= 0.985 and sim.all_returned():
                done = True

            ep_return += reward
            records.append(
                StepRecord(
                    x=x_np,
                    edge_index=ei_np,
                    edge_attr=ea_np,
                    frontier_feats=ff_np,
                    frontier_mask=fm_np,
                    action_mask=action_mask_np,
                    actions=actions_np,
                    old_log_probs=old_lp_np,
                    global_stats=gs_np,
                    old_value=value,
                    reward=float(reward),
                    dt=dt_dec,
                    done=done,
                    firing_rate=float(fr.mean().item()),
                )
            )
            if done:
                break

    metrics = sim.summary_metrics(
        mean_firing_rate=float(np.mean([r.firing_rate for r in records])) if records else 0.0
    )
    metrics["episode_return"] = float(ep_return)
    return {"records": records, "metrics": metrics}


def _collate_step_batch(
    episodes: list[list[StepRecord]],
    t_idx: int,
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[int],
    list[int],
]:
    """Pack active episodes at timestep t_idx into one block-diagonal graph on GPU."""
    active_ep_idxs: list[int] = []
    node_counts: list[int] = []
    xs: list[np.ndarray] = []
    eis: list[np.ndarray] = []
    eas: list[np.ndarray] = []
    ffs: list[np.ndarray] = []
    fms: list[np.ndarray] = []
    ams: list[np.ndarray] = []
    acts: list[np.ndarray] = []
    olps: list[np.ndarray] = []
    gss: list[np.ndarray] = []

    offset = 0
    for ep_i, ep in enumerate(episodes):
        if t_idx >= len(ep):
            continue
        st = ep[t_idx]
        n = st.x.shape[0]
        active_ep_idxs.append(ep_i)
        node_counts.append(n)
        xs.append(st.x)
        if st.edge_index.size > 0:
            eis.append(st.edge_index + offset)
            eas.append(st.edge_attr)
        ffs.append(st.frontier_feats)
        fms.append(st.frontier_mask)
        ams.append(st.action_mask)
        acts.append(st.actions)
        olps.append(st.old_log_probs)
        gss.append(st.global_stats)
        offset += n

    x_t = torch.from_numpy(np.concatenate(xs, axis=0)).to(device, non_blocking=True)
    if eis:
        ei_t = torch.from_numpy(np.concatenate(eis, axis=1)).to(device, non_blocking=True)
        ea_t = torch.from_numpy(np.concatenate(eas, axis=0)).to(device, non_blocking=True)
    else:
        ei_t = torch.empty((2, 0), dtype=torch.long, device=device)
        ea_t = torch.empty((0, EDGE_FEAT_DIM), dtype=torch.float32, device=device)
    ff_t = torch.from_numpy(np.concatenate(ffs, axis=0)).to(device, non_blocking=True)
    fm_t = torch.from_numpy(np.concatenate(fms, axis=0)).to(device, non_blocking=True)
    am_t = torch.from_numpy(np.concatenate(ams, axis=0)).to(device, non_blocking=True)
    act_t = torch.from_numpy(np.concatenate(acts, axis=0)).to(device, non_blocking=True)
    olp_t = torch.from_numpy(np.concatenate(olps, axis=0)).to(device, non_blocking=True)
    gs_t = torch.from_numpy(np.stack(gss, axis=0)).to(device, non_blocking=True)
    return x_t, ei_t, ea_t, ff_t, fm_t, am_t, act_t, olp_t, gs_t, active_ep_idxs, node_counts


def ppo_update_on_device(
    actor: NeuroMeshSNNCell,
    critic: CentralizedCritic,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    episodes: list[list[StepRecord]],
    device: torch.device,
    ppo_epochs: int = 4,
    chunk_len: int = 16,
    clip_eps: float = 0.2,
    entropy_coef: float = 0.02,
    value_coef: float = 0.5,
    kl_target: float = 0.03,
    grad_clip: float = 0.5,
    use_bf16: bool = False,
) -> dict[str, float]:
    """Zero-sync batched GPU truncated-BPTT PPO update across all episodes simultaneously."""
    actor.train()
    critic.train()
    amp_enabled = bool(use_bf16 and device.type == "cuda")

    ep_advs: list[np.ndarray] = []
    ep_rets: list[np.ndarray] = []
    all_adv_list: list[np.ndarray] = []
    for ep in episodes:
        adv, ret = compute_gae(
            [s.reward for s in ep],
            [s.old_value for s in ep],
            [s.dt for s in ep],
            [s.done for s in ep],
        )
        ep_advs.append(adv)
        ep_rets.append(ret)
        all_adv_list.append(adv)

    flat_adv = np.concatenate(all_adv_list, axis=0)
    adv_mean = float(flat_adv.mean())
    adv_std = float(flat_adv.std() + 1e-8)
    ep_advs = [(a - adv_mean) / adv_std for a in ep_advs]

    # Contiguous persistent membrane table [total_nodes, H] keyed by (ep_i) offset
    ep_offsets: list[int] = []
    total_nodes = 0
    for ep in episodes:
        ep_offsets.append(total_nodes)
        total_nodes += ep[0].x.shape[0]
    hidden_dim = actor.hidden_dim

    max_len = max(len(ep) for ep in episodes)
    # Pre-collate ALL timesteps onto GPU ONCE (including batch_idx & active_node_idx)
    gpu_batches: list[tuple[Any, ...]] = []
    for t_idx in range(max_len):
        batch = _collate_step_batch(episodes, t_idx, device)
        active_eps = batch[9]
        node_counts = batch[10]
        adv_rows: list[float] = []
        ret_rows: list[float] = []
        batch_rows: list[int] = []
        mem_rows: list[int] = []
        has_any_action = bool(batch[5].any().item())
        for local_i, (e_i, cnt) in enumerate(zip(active_eps, node_counts)):
            adv_rows.extend([float(ep_advs[e_i][t_idx])] * cnt)
            ret_rows.append(float(ep_rets[e_i][t_idx]))
            batch_rows.extend([local_i] * cnt)
            off = ep_offsets[e_i]
            mem_rows.extend(range(off, off + cnt))
        adv_t = torch.tensor(adv_rows, dtype=torch.float32, device=device)
        ret_t = torch.tensor(ret_rows, dtype=torch.float32, device=device)
        batch_idx_t = torch.tensor(batch_rows, dtype=torch.long, device=device)
        mem_idx_t = torch.tensor(mem_rows, dtype=torch.long, device=device)
        dt_val = float(episodes[active_eps[0]][t_idx].dt)
        gpu_batches.append((
            batch[0], batch[1], batch[2], batch[3], batch[4],
            batch[5], batch[6], batch[7], batch[8],
            node_counts, adv_t, ret_t, batch_idx_t, mem_idx_t,
            torch.tensor(dt_val, dtype=torch.float32, device=device),
            has_any_action,
        ))

    policy_losses: list[float] = []
    value_losses: list[float] = []
    entropies: list[float] = []
    kls: list[float] = []
    early_stop = False

    for _ in range(ppo_epochs):
        if early_stop:
            break
        u1_buf = torch.zeros((total_nodes, hidden_dim), dtype=torch.float32, device=device)
        u2_buf = torch.zeros((total_nodes, hidden_dim), dtype=torch.float32, device=device)

        for chunk_start in range(0, max_len, chunk_len):
            chunk_end = min(max_len, chunk_start + chunk_len)
            u1_buf = u1_buf.detach()
            u2_buf = u2_buf.detach()

            actor_opt.zero_grad(set_to_none=True)
            critic_opt.zero_grad(set_to_none=True)

            chunk_pg = torch.zeros((), dtype=torch.float32, device=device)
            chunk_vf = torch.zeros((), dtype=torch.float32, device=device)
            chunk_ent = torch.zeros((), dtype=torch.float32, device=device)
            chunk_kl = torch.zeros((), dtype=torch.float32, device=device)
            pg_steps = 0
            vf_steps = 0

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                for t_idx in range(chunk_start, chunk_end):
                    (
                        x_t, ei_t, ea_t, ff_t, fm_t,
                        am_t, act_t, olp_t, gs_t,
                        node_counts, adv_all, ret_all, batch_idx_t, mem_idx_t, dt_t,
                        has_any_action,
                    ) = gpu_batches[t_idx]

                    u1_in = u1_buf.index_select(0, mem_idx_t)
                    u2_in = u2_buf.index_select(0, mem_idx_t)

                    node_embed, u1_out, u2_out, _, _ = actor(x_t, ei_t, ea_t, u1_in, u2_in, dt_t)
                    logits = actor.score_frontiers(node_embed, ff_t, fm_t)

                    u1_buf = u1_buf.index_copy(0, mem_idx_t, u1_out.to(u1_buf.dtype))
                    u2_buf = u2_buf.index_copy(0, mem_idx_t, u2_out.to(u2_buf.dtype))

                    if has_any_action:
                        valid_logits = logits[am_t].float()
                        valid_acts = act_t[am_t]
                        valid_olp = olp_t[am_t]
                        valid_adv = adv_all[am_t]
                        valid_mask = fm_t[am_t]

                        # Fused masked log_softmax + gather + entropy (zero Categorical object overhead)
                        log_probs = F.log_softmax(valid_logits, dim=-1)
                        new_lp = log_probs.gather(1, valid_acts.unsqueeze(1)).squeeze(1)
                        probs = log_probs.exp()
                        safe_lp = torch.where(valid_mask, log_probs, torch.zeros_like(log_probs))
                        entropy = -(probs * safe_lp).sum(dim=-1).mean()

                        log_ratio = new_lp - valid_olp
                        ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))
                        approx_kl = ((ratio - 1.0) - log_ratio).mean()

                        surr1 = ratio * valid_adv
                        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * valid_adv
                        chunk_pg = chunk_pg - torch.min(surr1, surr2).mean()
                        chunk_ent = chunk_ent + entropy
                        chunk_kl = chunk_kl + approx_kl.detach()
                        pg_steps += 1

                    v_pred = critic.forward_batch(
                        x_t, ei_t, ea_t, gs_t, node_counts, batch_idx=batch_idx_t
                    ).float()
                    chunk_vf = chunk_vf + F.mse_loss(v_pred, ret_all)
                    vf_steps += 1

            if pg_steps == 0 and vf_steps == 0:
                continue

            loss = torch.zeros((), dtype=torch.float32, device=device)
            if pg_steps > 0:
                mean_pg = chunk_pg / pg_steps
                mean_ent = chunk_ent / pg_steps
                loss = loss + mean_pg - entropy_coef * mean_ent
                policy_losses.append(float(mean_pg.detach().item()))
                entropies.append(float(mean_ent.detach().item()))
                mean_kl = float((chunk_kl / pg_steps).item())
                kls.append(mean_kl)
                if mean_kl > 1.5 * kl_target and len(kls) > 2:
                    early_stop = True

            if vf_steps > 0:
                mean_vf = chunk_vf / vf_steps
                loss = loss + value_coef * mean_vf
                value_losses.append(float(mean_vf.detach().item()))

            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), grad_clip)
            nn.utils.clip_grad_norm_(critic.parameters(), grad_clip)
            actor_opt.step()
            critic_opt.step()

            if early_stop:
                break

    return {
        "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
        "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
        "entropy": float(np.mean(entropies)) if entropies else 0.0,
        "approx_kl": float(np.mean(kls)) if kls else 0.0,
    }


def _save_training_curves(history: list[dict[str, Any]], out_path: Path) -> None:
    if not history:
        return
    its = [h["iteration"] for h in history]
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.2), dpi=130)
    fig.suptitle("NeuroMesh v0.2 CTDE PPO — Multi-Hop Relay & Cooperative Exploration", fontsize=13)

    series = [
        ("mean_return", "Episode Return", "#2ecc71"),
        ("mean_coverage", "Team Coverage", "#3498db"),
        ("mean_base_synced_cov", "Base-Synced Coverage (multi-hop)", "#1abc9c"),
        ("mean_t80_s", "Time to 80% Coverage (s)", "#e67e22"),
        ("mean_max_hops", "Max Active Hops to Base", "#f1c40f"),
        ("mean_active_relays", "Mean Active Relay Robots", "#e74c3c"),
        ("mean_firing_rate", "Mean SNN Firing Rate", "#9b59b6"),
        ("mean_msgs_relayed", "Messages Relayed / Episode", "#00d2ff"),
    ]
    for ax, (key, title, color) in zip(axes.flat, series):
        vals = [h[key] for h in history]
        ax.plot(its, vals, color=color, linewidth=1.8, alpha=0.88)
        ax.set_title(title, fontsize=9.8)
        ax.set_xlabel("PPO Iteration")
        ax.grid(True, alpha=0.25)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def train(args: argparse.Namespace) -> None:
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        dev_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[GPU] Using {dev_name} ({vram_gb:.1f} GiB VRAM), TF32 enabled")
    else:
        print(f"[CPU] Using {device}")

    n_workers = args.workers if args.workers > 0 else max(1, (os.cpu_count() or 4) - 2)
    print(
        f"[v0.2] Workers: {n_workers} | eps/iter: {args.episodes_per_iter} | "
        f"map: {args.width_m:.0f}x{args.height_m:.0f}m | R_comm: {args.r_comm_m:.0f}m | "
        f"N: {args.robot_counts} | relays={not args.no_relays}"
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    actor = NeuroMeshSNNCell(hidden_dim=args.hidden_dim, num_substeps=args.num_substeps).to(device)
    critic = CentralizedCritic(hidden_dim=args.hidden_dim).to(device)
    if args.init_actor:
        actor.load_state_dict(torch.load(args.init_actor, map_location=device, weights_only=True))
        print(f"[Init] Warm-started actor from {args.init_actor}")
    if args.init_critic:
        critic.load_state_dict(torch.load(args.init_critic, map_location=device, weights_only=True))
        print(f"[Init] Warm-started critic from {args.init_critic}")
    use_fused = device.type == "cuda"
    actor_opt = torch.optim.AdamW(actor.parameters(), lr=args.lr_actor, weight_decay=1e-4, fused=use_fused)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=args.lr_critic, weight_decay=1e-4, fused=use_fused)

    rew_cfg = RewardConfig(
        w_coverage=args.w_coverage,
        w_base_synced_cov=args.w_base_synced_cov,
        w_step_s=args.w_step_s,
        w_complete_bonus=args.w_complete_bonus,
        conservatism=args.conservatism,
    )

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    best_path = ckpt_dir / f"{args.run_name}.pt"
    best_critic_path = ckpt_dir / f"{args.run_name}_critic.pt"
    last_path = ckpt_dir / f"{args.run_name}_last.pt"

    best_score = -1e9
    history: list[dict[str, Any]] = []
    t_train_start = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(args.hidden_dim, args.num_substeps),
    ) as pool:
        for it in range(1, args.iterations + 1):
            t_it0 = time.perf_counter()
            actor_cpu_sd = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
            critic_cpu_sd = {k: v.detach().cpu() for k, v in critic.state_dict().items()}

            tasks: list[dict[str, Any]] = []
            for _ in range(args.episodes_per_iter):
                n_rob = int(rng.choice(args.robot_counts))
                tasks.append(
                    {
                        "seed": int(rng.integers(10_000, 9_999_999)),
                        "num_robots": n_rob,
                        "width_m": args.width_m,
                        "height_m": args.height_m,
                        "r_comm_m": args.r_comm_m,
                        "horizon_s": args.horizon_s,
                        "map_share": not args.no_map_share,
                        "use_peer_intent": not args.no_peer_intent,
                        "enable_relays": not args.no_relays,
                        "hidden_dim": args.hidden_dim,
                        "num_substeps": args.num_substeps,
                        "actor_state": actor_cpu_sd,
                        "critic_state": critic_cpu_sd,
                        "reward_cfg": asdict(rew_cfg),
                    }
                )

            t_roll0 = time.perf_counter()
            outputs = list(pool.map(_rollout_episode_worker, tasks))
            roll_s = time.perf_counter() - t_roll0

            episodes = [o["records"] for o in outputs if o["records"]]
            metrics_list = [o["metrics"] for o in outputs]
            total_steps = sum(len(ep) for ep in episodes)

            t_ppo0 = time.perf_counter()
            ppo_stats = ppo_update_on_device(
                actor=actor,
                critic=critic,
                actor_opt=actor_opt,
                critic_opt=critic_opt,
                episodes=episodes,
                device=device,
                ppo_epochs=args.ppo_epochs,
                chunk_len=args.chunk_len,
                entropy_coef=args.entropy_coef,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            ppo_s = time.perf_counter() - t_ppo0

            mean_ret = float(np.mean([m["episode_return"] for m in metrics_list]))
            mean_cov = float(np.mean([m["team_coverage"] for m in metrics_list]))
            mean_bcov = float(np.mean([m["base_synced_coverage"] for m in metrics_list]))
            mean_t80 = float(np.mean([m["t80_s"] for m in metrics_list]))
            mean_red = float(np.mean([m["redundant_scan_ratio"] for m in metrics_list]))
            mean_fr = float(np.mean([m["mean_firing_rate"] for m in metrics_list]))
            mean_rej = float(np.mean([m["retreat_rejoin_count"] for m in metrics_list]))
            mean_ov = float(np.mean([m["trajectory_overlap"] for m in metrics_list]))
            mean_conf = float(np.mean([m["frontier_conflict_rate"] for m in metrics_list]))
            mean_hops = float(np.mean([m["max_hops_observed"] for m in metrics_list]))
            mean_rel = float(np.mean([m["mean_active_relays"] for m in metrics_list]))
            mean_msg = float(np.mean([m["total_messages_relayed"] for m in metrics_list]))

            rec = {
                "iteration": it,
                "mean_return": mean_ret,
                "mean_coverage": mean_cov,
                "mean_base_synced_cov": mean_bcov,
                "mean_t80_s": mean_t80,
                "mean_redundant_scan": mean_red,
                "mean_overlap": mean_ov,
                "mean_conflict_rate": mean_conf,
                "mean_firing_rate": mean_fr,
                "mean_rejoins": mean_rej,
                "mean_max_hops": mean_hops,
                "mean_active_relays": mean_rel,
                "mean_msgs_relayed": mean_msg,
                "rollout_s": roll_s,
                "ppo_gpu_s": ppo_s,
                "total_steps": total_steps,
                **ppo_stats,
            }
            history.append(rec)

            if mean_ret > best_score:
                best_score = mean_ret
                torch.save(actor.state_dict(), best_path)
                torch.save(critic.state_dict(), best_critic_path)

            if it == 1 or it % args.log_every == 0 or it == args.iterations:
                elapsed = time.perf_counter() - t_train_start
                print(
                    f"[Iter {it:03d}/{args.iterations}] "
                    f"ret={mean_ret:6.2f} cov={mean_cov*100:5.1f}% bcov={mean_bcov*100:5.1f}% "
                    f"t80={mean_t80:5.1f}s hops={mean_hops:.1f} rel={mean_rel:.2f} msg={mean_msg:4.0f} "
                    f"ov={mean_ov:.2f} fr={mean_fr:.3f} kl={ppo_stats['approx_kl']:.4f} "
                    f"roll={roll_s:.2f}s gpu={ppo_s:.2f}s ({time.perf_counter()-t_it0:.2f}s/it, {elapsed:.0f}s)"
                )

    torch.save(actor.state_dict(), last_path)
    with (results_dir / "training_history_v02.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    _save_training_curves(history, results_dir / "training_curves_v02.png")
    print(f"Done. Saved best checkpoint to {best_path} and plots to {results_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train NeuroMesh v0.2 SNN with GPU CTDE PPO.")
    p.add_argument("--run-name", type=str, default="explore_snn_v02_ppo")
    p.add_argument("--iterations", type=int, default=60)
    p.add_argument("--episodes-per-iter", type=int, default=20)
    p.add_argument("--workers", type=int, default=0, help="0 = cpu_count - 2")
    p.add_argument("--robot-counts", type=int, nargs="+", default=[3, 4, 6, 8, 12, 16])
    p.add_argument("--width-m", type=float, default=84.0)
    p.add_argument("--height-m", type=float, default=60.0)
    p.add_argument("--r-comm-m", type=float, default=18.0)
    p.add_argument("--horizon-s", type=float, default=115.0)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--num-substeps", type=int, default=4)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--chunk-len", type=int, default=16)
    p.add_argument("--lr-actor", type=float, default=8e-4)
    p.add_argument("--lr-critic", type=float, default=1.5e-3)
    p.add_argument("--entropy-coef", type=float, default=0.02)
    p.add_argument("--w-coverage", type=float, default=70.0)
    p.add_argument("--w-base-synced-cov", type=float, default=40.0)
    p.add_argument("--w-step-s", type=float, default=0.08)
    p.add_argument("--w-complete-bonus", type=float, default=15.0)
    p.add_argument("--conservatism", type=float, default=0.0, help="Hook dial [0,1]; 0=courageous")
    p.add_argument("--no-map-share", action="store_true")
    p.add_argument("--no-peer-intent", action="store_true")
    p.add_argument("--no-relays", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--init-actor", type=str, default="", help="Optional actor checkpoint to fine-tune from.")
    p.add_argument("--init-critic", type=str, default="", help="Optional critic checkpoint to fine-tune from.")
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    p.add_argument("--results-dir", type=str, default="results/explore_v02")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
