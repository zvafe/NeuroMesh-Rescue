"""100% GPU-resident CTDE PPO trainer (Triton + torch.compile + fused AdamW)."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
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
from neuromesh.core.snn_cell import (
    FRONTIER_FEAT_DIM,
    MAX_FRONTIERS,
    NODE_FEAT_DIM,
    NeuroMeshSNNCell,
    atan_spike,
)
from neuromesh.sim.gpu_vec_env import GPUVecEnvConfig, GPUVecExploreEnv


def _batched_snn_forward(
    actor: NeuroMeshSNNCell,
    x: torch.Tensor,         # [B, N, D_n]
    adj: torch.Tensor,       # [B, N, N] bool
    ea: torch.Tensor,        # [B, N, N, D_e]
    u1_in: torch.Tensor,     # [B, N, H]
    u2_in: torch.Tensor,     # [B, N, H]
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dense batched CT-LIF GINE forward pass on GPU (zero sparse gather/scatter overhead)."""
    decay = math.exp(-dt / actor.tau_m)
    u1 = u1_in * decay
    u2 = u2_in * decay
    x_enc = actor.encoder(x)
    s1 = torch.zeros_like(u1)
    s2 = torch.zeros_like(u2)
    s2_sum = torch.zeros_like(u2)
    adj_f = adj.unsqueeze(-1).to(x.dtype)

    e1 = actor.gine1.edge_proj(ea)
    e2 = actor.gine2.edge_proj(ea)
    eps1 = 1.0 + actor.gine1.eps
    eps2 = 1.0 + actor.gine2.eps

    for _ in range(actor.num_substeps):
        m1 = F.relu(s2.unsqueeze(1) + e1) * adj_f
        h1 = actor.gine1.mlp(eps1 * s2 + m1.sum(dim=2))
        u1 = actor.beta * u1 + x_enc + h1 - actor.threshold * s1
        s1 = atan_spike(u1 - actor.threshold, actor.alpha_atan)

        m2 = F.relu(s1.unsqueeze(1) + e2) * adj_f
        h2 = actor.gine2.mlp(eps2 * s1 + m2.sum(dim=2))
        u2 = actor.beta * u2 + x_enc + h2 - actor.threshold * s2
        s2 = atan_spike(u2 - actor.threshold, actor.alpha_atan)
        s2_sum = s2_sum + s2

    fr = s2_sum / float(actor.num_substeps)
    emb = torch.cat([fr, x_enc], dim=-1)
    return emb, u1, u2, fr


def _batched_critic_forward(
    critic: CentralizedCritic,
    x: torch.Tensor,
    adj: torch.Tensor,
    ea: torch.Tensor,
    gs: torch.Tensor,
    alive_mask: torch.Tensor,
) -> torch.Tensor:
    """Dense batched CentralizedCritic forward pass on GPU."""
    h = critic.encoder(x)
    adj_f = adj.unsqueeze(-1).to(x.dtype)
    e1 = critic.gine1.edge_proj(ea)
    m1 = F.relu(h.unsqueeze(1) + e1) * adj_f
    h = torch.relu(h + critic.gine1.mlp((1.0 + critic.gine1.eps) * h + m1.sum(dim=2)))

    e2 = critic.gine2.edge_proj(ea)
    m2 = F.relu(h.unsqueeze(1) + e2) * adj_f
    h = torch.relu(h + critic.gine2.mlp((1.0 + critic.gine2.eps) * h + m2.sum(dim=2)))

    am_f = alive_mask.unsqueeze(-1).to(h.dtype)
    mean_pool = (h * am_f).sum(dim=1) / am_f.sum(dim=1).clamp(min=1.0)
    max_pool = h.masked_fill(~alive_mask.unsqueeze(-1), -1e9).amax(dim=1)
    return critic.value_head(torch.cat([mean_pool, max_pool, gs], dim=-1)).squeeze(-1)


def _save_curves(history: list[dict[str, Any]], out_path: Path, title_tag: str = "") -> None:
    if not history:
        return
    its = [h["iteration"] for h in history]
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.2), dpi=130)
    fig.suptitle(f"NeuroMesh v0.3 Triton+Compile Pure-GPU CTDE PPO {title_tag}", fontsize=13)
    series = [
        ("mean_return", "Episode Return", "#2ecc71"),
        ("mean_coverage", "Team Coverage", "#3498db"),
        ("mean_base_cov", "Base-Synced Coverage", "#1abc9c"),
        ("mean_t80_s", "Time to 80% Coverage (s)", "#e67e22"),
        ("mean_max_hops", "Max Active Hops", "#f1c40f"),
        ("mean_active_relays", "Mean Active Relays", "#e74c3c"),
        ("mean_firing_rate", "Mean SNN Firing Rate", "#9b59b6"),
        ("steps_per_s", "Throughput (env-steps/s)", "#00d2ff"),
    ]
    for ax, (key, title, col) in zip(axes.flat, series):
        ax.plot(its, [h[key] for h in history], color=col, linewidth=1.8)
        ax.set_title(title, fontsize=9.8)
        ax.set_xlabel("PPO Iteration")
        ax.grid(True, alpha=0.25)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    use_bf16 = bool(args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(
            f"[GPU] {p.name} ({p.total_memory / 1024**3:.1f} GiB VRAM) | TF32=ON | "
            f"BF16={use_bf16} | Triton={not args.no_triton} | Compile={not args.no_compile} | B={args.num_envs}"
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = GPUVecEnvConfig(
        num_envs=args.num_envs,
        max_robots=max(args.robot_counts),
        width_m=args.width_m,
        height_m=args.height_m,
        resolution_m=args.resolution_m,
        r_comm_m=args.r_comm_m,
        horizon_s=args.horizon_s,
        map_pool_size=args.map_pool_size,
        robot_counts=tuple(args.robot_counts),
        enable_relays=not args.no_relays,
        map_share=not args.no_map_share,
        use_peer_intent=not args.no_peer_intent,
        use_triton=not args.no_triton,
        use_compile=not args.no_compile,
        seed=args.seed,
    )
    t_pool = time.perf_counter()
    env = GPUVecExploreEnv(cfg, device=device)
    print(f"[Init] Built {cfg.map_pool_size} diverse maps (res={cfg.resolution_m}m, {env.W}x{env.H}) in {time.perf_counter() - t_pool:.2f}s")

    actor = NeuroMeshSNNCell(hidden_dim=args.hidden_dim, num_substeps=args.num_substeps).to(device)
    critic = CentralizedCritic(hidden_dim=args.hidden_dim).to(device)
    use_fused = device.type == "cuda"
    actor_opt = torch.optim.AdamW(actor.parameters(), lr=args.lr_actor, weight_decay=1e-4, fused=use_fused)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=args.lr_critic, weight_decay=1e-4, fused=use_fused)

    if (not args.no_compile) and device.type == "cuda":
        snn_fn = torch.compile(_batched_snn_forward)
        critic_fn = torch.compile(_batched_critic_forward)
    else:
        snn_fn = _batched_snn_forward
        critic_fn = _batched_critic_forward

    B, N, H = env.B, env.N, actor.hidden_dim
    T = args.rollout_len
    dt_dec = cfg.decision_interval_s
    gamma = args.gamma
    lam = args.gae_lambda

    # Pre-allocated GPU rollout buffers (ZERO CPU transfers!)
    buf_x = torch.empty((T, B, N, NODE_FEAT_DIM), dtype=torch.float32, device=device)
    buf_adj = torch.empty((T, B, N, N), dtype=torch.bool, device=device)
    buf_ea = torch.empty((T, B, N, N, 8), dtype=torch.float32, device=device)
    buf_ff = torch.empty((T, B, N, MAX_FRONTIERS, FRONTIER_FEAT_DIM), dtype=torch.float32, device=device)
    buf_fm = torch.empty((T, B, N, MAX_FRONTIERS), dtype=torch.bool, device=device)
    buf_gs = torch.empty((T, B, 9), dtype=torch.float32, device=device)
    buf_alive = torch.empty((T, B, N), dtype=torch.bool, device=device)
    buf_act = torch.empty((T, B, N), dtype=torch.long, device=device)
    buf_olp = torch.empty((T, B, N), dtype=torch.float32, device=device)
    buf_am = torch.empty((T, B, N), dtype=torch.bool, device=device)
    buf_val = torch.empty((T, B), dtype=torch.float32, device=device)
    buf_rew = torch.empty((T, B), dtype=torch.float32, device=device)
    buf_done = torch.empty((T, B), dtype=torch.bool, device=device)

    u1_roll = torch.zeros((B, N, H), dtype=torch.float32, device=device)
    u2_roll = torch.zeros((B, N, H), dtype=torch.float32, device=device)
    uniform_p = torch.full((B, N, MAX_FRONTIERS), 1.0 / MAX_FRONTIERS, dtype=torch.float32, device=device)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / f"{args.run_name}.pt"
    best_critic_path = ckpt_dir / f"{args.run_name}_critic.pt"

    best_score = -1e9
    history: list[dict[str, Any]] = []
    roll_rets: deque[float] = deque(maxlen=256)
    roll_covs: deque[float] = deque(maxlen=256)
    roll_bcovs: deque[float] = deque(maxlen=256)
    roll_t80s: deque[float] = deque(maxlen=256)
    roll_hops: deque[float] = deque(maxlen=256)
    roll_rels: deque[float] = deque(maxlen=256)
    t_start = time.perf_counter()

    for it in range(1, args.iterations + 1):
        t_it0 = time.perf_counter()
        # Smooth linear entropy annealing
        frac_done = (it - 1) / max(1, args.iterations - 1)
        ent_coef = args.entropy_coef + frac_done * (args.entropy_end - args.entropy_coef)

        actor.eval()
        critic.eval()

        # ---------- 1) Pure-GPU Triton Rollout ----------
        t_roll0 = time.perf_counter()
        fr_sum = torch.zeros((), device=device)
        fin_rets: list[float] = []
        fin_covs: list[float] = []
        fin_bcovs: list[float] = []
        fin_t80s: list[float] = []
        fin_hops: list[float] = []
        fin_rels: list[float] = []

        with torch.no_grad():
            for t in range(T):
                x, adj, ea, ff, fm, gs = env.build_observations()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    emb, u1_roll, u2_roll, fr = snn_fn(actor, x, adj, ea, u1_roll, u2_roll, dt_dec)
                    vals = critic_fn(critic, x, adj, ea, gs, env.alive_mask)
                emb = emb.float()
                u1_roll = u1_roll.float()
                u2_roll = u2_roll.float()
                fr = fr.float()
                vals = vals.float()
                emb_exp = emb.unsqueeze(2).expand(B, N, MAX_FRONTIERS, -1)
                logits = actor.frontier_head(torch.cat([emb_exp, ff], dim=-1)).squeeze(-1).masked_fill(~fm, -1e9)

                log_probs = F.log_softmax(logits, dim=-1)
                probs = log_probs.exp()
                has_any = fm.any(dim=-1, keepdim=True)
                safe_p = torch.where(has_any, probs, uniform_p)
                acts = torch.multinomial(safe_p.view(B * N, MAX_FRONTIERS), 1).view(B, N)
                lps = log_probs.gather(-1, acts.unsqueeze(-1)).squeeze(-1)

                active_decision = env.alive_mask & (env.mode != 3) & (fm.sum(dim=-1) >= 2)
                buf_x[t].copy_(x)
                buf_adj[t].copy_(adj)
                buf_ea[t].copy_(ea)
                buf_ff[t].copy_(ff)
                buf_fm[t].copy_(fm)
                buf_gs[t].copy_(gs)
                buf_alive[t].copy_(env.alive_mask)
                buf_act[t].copy_(acts)
                buf_olp[t].copy_(lps)
                buf_am[t].copy_(active_decision)
                buf_val[t].copy_(vals)

                rew, done, info = env.step(acts)
                buf_rew[t].copy_(rew)
                buf_done[t].copy_(done)
                fr_sum += fr.mean()

                if bool(done.any()):
                    d_idx = torch.nonzero(done, as_tuple=False).squeeze(-1)
                    fin_rets.extend(info["ep_return"][d_idx].cpu().tolist())
                    fin_covs.extend(info["coverage"][d_idx].cpu().tolist())
                    fin_bcovs.extend(info["base_cov"][d_idx].cpu().tolist())
                    fin_t80s.extend(info["t80_s"][d_idx].cpu().tolist())
                    fin_hops.extend(info["max_hops"][d_idx].cpu().tolist())
                    fin_rels.extend(info["mean_relays"][d_idx].cpu().tolist())
                    u1_roll[d_idx] = 0.0
                    u2_roll[d_idx] = 0.0
                    env.reset_envs(d_idx)

            lx, ladj, lea, _, _, lgs = env.build_observations()
            last_val = critic_fn(critic, lx, ladj, lea, lgs, env.alive_mask)

            adv = torch.zeros((T, B), dtype=torch.float32, device=device)
            gae = torch.zeros(B, dtype=torch.float32, device=device)
            for t in reversed(range(T)):
                nxt_v = last_val if t == T - 1 else buf_val[t + 1]
                non_t = (~buf_done[t]).float()
                delta = buf_rew[t] + gamma * nxt_v * non_t - buf_val[t]
                gae = delta + gamma * lam * non_t * gae
                adv[t] = gae
            ret = adv + buf_val
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        if device.type == "cuda":
            torch.cuda.synchronize()
        roll_s = time.perf_counter() - t_roll0

        # ---------- 2) Pure-GPU Compiled Truncated-BPTT PPO (zero inner syncs!) ----------
        t_ppo0 = time.perf_counter()
        actor.train()
        critic.train()
        pg_l_acc = torch.zeros((), device=device)
        vf_l_acc = torch.zeros((), device=device)
        ent_acc = torch.zeros((), device=device)
        kl_acc = torch.zeros((), device=device)
        upd_cnt = 0

        for _ in range(args.ppo_epochs):
            u1_p = torch.zeros((B, N, H), dtype=torch.float32, device=device)
            u2_p = torch.zeros((B, N, H), dtype=torch.float32, device=device)
            for cs in range(0, T, args.chunk_len):
                ce = min(T, cs + args.chunk_len)
                u1_p = u1_p.detach()
                u2_p = u2_p.detach()
                actor_opt.zero_grad(set_to_none=True)
                critic_opt.zero_grad(set_to_none=True)

                c_pg = torch.zeros((), device=device)
                c_vf = torch.zeros((), device=device)
                c_ent = torch.zeros((), device=device)
                c_kl = torch.zeros((), device=device)
                n_s = ce - cs

                for t in range(cs, ce):
                    if t > 0:
                        not_d = (~buf_done[t - 1]).view(B, 1, 1).float()
                        u1_p = u1_p * not_d
                        u2_p = u2_p * not_d
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        emb, u1_p, u2_p, _ = snn_fn(
                            actor, buf_x[t], buf_adj[t], buf_ea[t], u1_p, u2_p, dt_dec
                        )
                        vp = critic_fn(critic, buf_x[t], buf_adj[t], buf_ea[t], buf_gs[t], buf_alive[t])
                    emb = emb.float()
                    u1_p = u1_p.float()
                    u2_p = u2_p.float()
                    vp = vp.float()
                    emb_exp = emb.unsqueeze(2).expand(B, N, MAX_FRONTIERS, -1)
                    logits = actor.frontier_head(torch.cat([emb_exp, buf_ff[t]], dim=-1)).squeeze(-1)
                    logits = logits.masked_fill(~buf_fm[t], -1e9)

                    # Branchless masked PPO loss (zero CPU sync!)
                    am_f = buf_am[t].float()
                    am_denom = am_f.sum().clamp(min=1.0)
                    lp = F.log_softmax(logits, dim=-1)
                    new_lp = lp.gather(-1, buf_act[t].unsqueeze(-1)).squeeze(-1)
                    probs = lp.exp()
                    safe_lp = torch.where(buf_fm[t], lp, torch.zeros_like(lp))
                    ent_bn = -(probs * safe_lp).sum(dim=-1)
                    lr = new_lp - buf_olp[t]
                    ratio = torch.exp(lr.clamp(-10.0, 10.0))
                    va = adv[t].unsqueeze(1).expand(B, N)
                    s1 = ratio * va
                    s2 = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps) * va
                    c_pg = c_pg - (torch.min(s1, s2) * am_f).sum() / am_denom
                    c_ent = c_ent + (ent_bn * am_f).sum() / am_denom
                    c_kl = c_kl + (((ratio - 1.0) - lr) * am_f).sum().detach() / am_denom

                    c_vf = c_vf + F.mse_loss(vp, ret[t])

                loss = (c_pg - ent_coef * c_ent + 0.5 * c_vf) / n_s
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                actor_opt.step()
                critic_opt.step()

                pg_l_acc += (c_pg / n_s).detach()
                vf_l_acc += (c_vf / n_s).detach()
                ent_acc += (c_ent / n_s).detach()
                kl_acc += (c_kl / n_s).detach()
                upd_cnt += 1

        if device.type == "cuda":
            torch.cuda.synchronize()
        ppo_s = time.perf_counter() - t_ppo0
        it_s = time.perf_counter() - t_it0
        env_steps_s = (B * T) / max(it_s, 1e-6)

        roll_rets.extend(fin_rets)
        roll_covs.extend(fin_covs)
        roll_bcovs.extend(fin_bcovs)
        roll_t80s.extend(fin_t80s)
        roll_hops.extend(fin_hops)
        roll_rels.extend(fin_rels)

        mean_ret = float(np.mean(roll_rets)) if roll_rets else float(env.ep_return.mean().item())
        mean_cov = float(np.mean(roll_covs)) if roll_covs else float(env._cur_cov.mean().item())
        mean_bcov = float(np.mean(roll_bcovs)) if roll_bcovs else float(env._cur_bcov.mean().item())
        mean_t80 = float(np.mean(roll_t80s)) if roll_t80s else float(env.t80_s.mean().item())
        mean_hops = float(np.mean(roll_hops)) if roll_hops else float(env.max_hops.float().mean().item())
        mean_rel = float(np.mean(roll_rels)) if roll_rels else float((env.relay_ticks / env.active_ticks.clamp(min=1.0)).mean().item())
        mean_fr = float((fr_sum / T).item())

        rec = {
            "iteration": it,
            "mean_return": mean_ret,
            "mean_coverage": mean_cov,
            "mean_base_cov": mean_bcov,
            "mean_t80_s": mean_t80,
            "mean_max_hops": mean_hops,
            "mean_active_relays": mean_rel,
            "mean_firing_rate": mean_fr,
            "finished_eps": len(fin_rets),
            "rollout_s": roll_s,
            "ppo_s": ppo_s,
            "steps_per_s": env_steps_s,
            "entropy": float(ent_acc.item()) / max(1, upd_cnt),
            "approx_kl": float(kl_acc.item()) / max(1, upd_cnt),
            "policy_loss": float(pg_l_acc.item()) / max(1, upd_cnt),
            "value_loss": float(vf_l_acc.item()) / max(1, upd_cnt),
        }
        history.append(rec)
        if mean_ret > best_score and len(roll_rets) >= 64:
            best_score = mean_ret
            torch.save(actor.state_dict(), best_path)
            torch.save(critic.state_dict(), best_critic_path)

        if it == 1 or it % args.log_every == 0 or it == args.iterations:
            vram_mb = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0
            print(
                f"[Iter {it:03d}/{args.iterations}] "
                f"ret={mean_ret:6.2f} cov={mean_cov*100:5.1f}% bcov={mean_bcov*100:5.1f}% "
                f"t80={mean_t80:5.1f}s hops={mean_hops:.1f} rel={mean_rel:.2f} fr={mean_fr:.3f} "
                f"kl={rec['approx_kl']:.4f} ent={rec['entropy']:.2f} "
                f"roll={roll_s:.2f}s ppo={ppo_s:.2f}s ({env_steps_s:,.0f} st/s, {vram_mb:.0f}MB, {time.perf_counter()-t_start:.0f}s)"
            )

    if not best_path.exists():
        torch.save(actor.state_dict(), best_path)
        torch.save(critic.state_dict(), best_critic_path)
    torch.save(actor.state_dict(), ckpt_dir / f"{args.run_name}_last.pt")
    with (res_dir / "training_history_gpu.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    _save_curves(history, res_dir / "training_curves_gpu.png", title_tag=f"(B={B}, res={cfg.resolution_m}m)")
    print(f"Done. Saved {best_path} & plots to {res_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="100% GPU-resident Triton+Compile CTDE PPO trainer.")
    p.add_argument("--run-name", type=str, default="explore_snn_v03_fast")
    p.add_argument("--iterations", type=int, default=160)
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--rollout-len", type=int, default=64)
    p.add_argument("--map-pool-size", type=int, default=512)
    p.add_argument("--robot-counts", type=int, nargs="+", default=[2, 4, 6, 8, 10, 12])
    p.add_argument("--width-m", type=float, default=84.0)
    p.add_argument("--height-m", type=float, default=60.0)
    p.add_argument("--resolution-m", type=float, default=1.0)
    p.add_argument("--r-comm-m", type=float, default=18.0)
    p.add_argument("--horizon-s", type=float, default=130.0)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--num-substeps", type=int, default=4)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--chunk-len", type=int, default=16)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--lr-actor", type=float, default=8e-4)
    p.add_argument("--lr-critic", type=float, default=1.5e-3)
    p.add_argument("--entropy-coef", type=float, default=0.015)
    p.add_argument("--entropy-end", type=float, default=0.004)
    p.add_argument("--no-relays", action="store_true")
    p.add_argument("--no-map-share", action="store_true")
    p.add_argument("--no-peer-intent", action="store_true")
    p.add_argument("--no-triton", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--bf16", action="store_true", help="Experimental opt-in BF16 AMP for wider networks.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    p.add_argument("--results-dir", type=str, default="results/explore_v03_fast")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
