"""Stage 2: Runnable CTDE Semi-MDP PPO trainer (time-aware GAE, team reward WITHOUT spike penalty).

Fixes B-04:
  - Preserves all standalone utilities (compute_team_reward, compute_time_aware_gae,
    should_save_gated_checkpoint, ppo_kl_step).
  - Adds a full runnable Stage 2 CTDE Semi-MDP PPO CLI loop using CentralizedCritic,
    DecentralizedExecutor (zero oracle!), KL early stopping, and monotone validation
    gating on held-out validation seeds (2000-2009).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.distributions import Categorical

from neuromesh.core.critic import CentralizedCritic
from neuromesh.core.mesh_plasticity import MeshNetwork, PlasticityConfig
from neuromesh.core.snn_cell import ROLE_ORDER, NeuroMeshSNNCell, build_local_graph_tensors
from neuromesh.core.types import FaultType, RobotHealthState
from neuromesh.sim.decentralized_executor import DecentralizedExecutor
from neuromesh.sim.sim_backend import SimBackend
from neuromesh.training.collect_demos import _emit_local_packets


@dataclass(slots=True)
class TeamRewardConfig:
    """Team reward weights from Spec Section 2.3 (NO spike-count penalty!)."""

    w_exfil: float = 50.0
    w_discovered: float = 10.0
    w_portal_area: float = 0.2
    w_proactive_handoff: float = 5.0
    w_thermal_death: float = -30.0
    w_partitioned_cas_s: float = -1.5
    w_deadhead_m: float = -0.05


def compute_team_reward(
    delta_exfil: int,
    delta_discovered: int,
    delta_portal_area_m2: float,
    n_proactive_handoff: int,
    n_thermal_death: int,
    n_partitioned_casualties: int,
    deadhead_dist_m: float,
    dt_s: float,
    cfg: TeamRewardConfig | None = None,
) -> float:
    """Compute CTDE team reward strictly WITHOUT any spike-count penalty (Invariant #2)."""
    w = cfg if cfg is not None else TeamRewardConfig()
    return float(
        w.w_exfil * delta_exfil
        + w.w_discovered * delta_discovered
        + w.w_portal_area * delta_portal_area_m2
        + w.w_proactive_handoff * n_proactive_handoff
        + w.w_thermal_death * n_thermal_death
        + w.w_partitioned_cas_s * n_partitioned_casualties * dt_s
        + w.w_deadhead_m * deadhead_dist_m
    )


def compute_time_aware_gae(
    rewards: list[float],
    values: list[float],
    dts: list[float],
    dones: list[bool],
    last_value: float = 0.0,
    eta: float = 0.015,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute time-aware Generalized Advantage Estimation with gamma_k = exp(-eta * dt_k)."""
    t_len = len(rewards)
    advantages = [0.0] * t_len
    returns = [0.0] * t_len
    gae = 0.0

    for k in reversed(range(t_len)):
        next_val = last_value if k == t_len - 1 else values[k + 1]
        non_terminal = 0.0 if dones[k] else 1.0
        gamma_k = math.exp(-eta * max(0.0, dts[k]))
        delta = rewards[k] + gamma_k * next_val * non_terminal - values[k]
        gae = delta + gamma_k * gae_lambda * non_terminal * gae
        advantages[k] = gae
        returns[k] = gae + values[k]

    adv_t = torch.tensor(advantages, dtype=torch.float32)
    ret_t = torch.tensor(returns, dtype=torch.float32)
    if adv_t.numel() > 1:
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)
    return adv_t, ret_t


def should_save_gated_checkpoint(
    cand_exfil_recall: float,
    cand_thermal_deaths: float,
    best_exfil_recall: float,
    best_thermal_deaths: float,
) -> bool:
    """Monotone validation gating on held-out validation seeds (2000-2009)."""
    if cand_exfil_recall > best_exfil_recall + 1e-6:
        return True
    if abs(cand_exfil_recall - best_exfil_recall) <= 1e-6 and cand_thermal_deaths < best_thermal_deaths:
        return True
    return False


def ppo_kl_step(
    actor: NeuroMeshSNNCell,
    critic: CentralizedCritic,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    old_log_probs: torch.Tensor,
    new_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    predicted_values: torch.Tensor,
    returns: torch.Tensor,
    clip_eps: float = 0.2,
    kl_target: float = 0.02,
    grad_clip: float = 0.5,
) -> tuple[float, float, bool]:
    """Single clipped PPO update step with KL early stopping."""
    log_ratio = new_log_probs - old_log_probs
    ratio = torch.exp(log_ratio)
    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
    if approx_kl > 1.5 * kl_target:
        return 0.0, approx_kl, True

    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    actor_loss = -torch.min(surr1, surr2).mean()
    critic_loss = nn.functional.mse_loss(predicted_values, returns)

    actor_opt.zero_grad()
    actor_loss.backward()
    nn.utils.clip_grad_norm_(actor.parameters(), grad_clip)
    actor_opt.step()

    critic_opt.zero_grad()
    critic_loss.backward()
    nn.utils.clip_grad_norm_(critic.parameters(), grad_clip)
    critic_opt.step()

    return float((actor_loss + critic_loss).item()), approx_kl, False


def _align_mem(
    prev_ids: list[str],
    u1_prev: torch.Tensor,
    u2_prev: torch.Tensor,
    cur_ids: list[str],
    hidden_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    u1 = torch.zeros((len(cur_ids), hidden_dim), dtype=torch.float32, device=device)
    u2 = torch.zeros((len(cur_ids), hidden_dim), dtype=torch.float32, device=device)
    if prev_ids:
        pm = {rid: idx for idx, rid in enumerate(prev_ids)}
        for ci, rid in enumerate(cur_ids):
            pi = pm.get(rid)
            if pi is not None:
                u1[ci] = u1_prev[pi]
                u2[ci] = u2_prev[pi]
    return u1, u2


def _global_critic_stats(sim: SimBackend, device: torch.device) -> torch.Tensor:
    """Privileged global summary vector fed ONLY to CentralizedCritic during training."""
    n_cas = max(1, len(sim.ground_truth_casualties))
    exfil_frac = sum(1 for c in sim.ground_truth_casualties.values() if c.exfiltrated) / n_cas
    disc_frac = sum(1 for c in sim.ground_truth_casualties.values() if c.discovered_by is not None) / n_cas
    cov_frac = sim.portal_map_coverage()
    t_frac = min(1.0, sim.time_s / max(sim.horizon_s, 1e-6))
    return torch.tensor([exfil_frac, disc_frac, cov_frac, t_frac], dtype=torch.float32, device=device)


def _eval_actor_on_seeds(
    actor: NeuroMeshSNNCell,
    sim_cfg: dict[str, Any],
    val_seeds: list[int],
    num_robots: int = 16,
    horizon_s: float = 120.0,
    epoch_dt: float = 0.5,
    sub_dt: float = 0.1,
    p_drop: float = 0.05,
    device: torch.device = torch.device("cpu"),
) -> tuple[float, float, float]:
    """Evaluate decentralized actor deterministically on held-out validation seeds."""
    actor.eval()
    recalls: list[float] = []
    covs: list[float] = []
    deaths: list[int] = []
    steps = max(1, int(round(horizon_s / epoch_dt)))
    sub_steps = max(1, int(round(epoch_dt / sub_dt)))
    assert math.isclose(sub_steps * sub_dt, epoch_dt, abs_tol=1e-9), (
        f"sub_steps * sub_dt ({sub_steps * sub_dt}) != epoch_dt ({epoch_dt})"
    )
    cell_area = float(sim_cfg["map"]["resolution_m"]) ** 2
    _ = cell_area

    with torch.no_grad():
        for seed in val_seeds:
            pcfg = PlasticityConfig.from_config(sim_cfg)
            pcfg.link_drop_prob = float(p_drop)
            mesh = MeshNetwork(config=pcfg, portal_id="portal")
            sim = SimBackend(sim_cfg, num_robots=num_robots, seed=seed, mesh=mesh)
            rng = np.random.default_rng(seed + 701)
            executor = DecentralizedExecutor(seed=seed + 709)
            mesh.update_topology_and_heartbeats(
                sim.get_active_edges(), sim.robots, sim.time_s, sub_dt, rng=rng, dv_rounds=2
            )

            def _on_ack(rid: str, cid: str) -> None:
                ctrl = sim.controllers.get(rid)
                if ctrl is not None:
                    ctrl.mark_casualty_exfiltrated(cid)

            prev_ids: list[str] = []
            u1_prev = torch.empty((0, actor.hidden_dim), device=device)
            u2_prev = torch.empty((0, actor.hidden_dim), device=device)
            dt_t = torch.tensor(epoch_dt, dtype=torch.float32, device=device)

            for _ in range(steps):
                node_ids, x, edge_index, edge_attr = build_local_graph_tensors(
                    sim.robots, mesh, sim.tunnel_map.width_m, sim.tunnel_map.height_m,
                    sim.r_comm_m, sim.hazard_field.ambient_temp_c, sim.hazard_field.temp_lethal_c,
                    controllers=sim.controllers, device=device,
                )
                u1_in, u2_in = _align_mem(prev_ids, u1_prev, u2_prev, node_ids, actor.hidden_dim, device)
                logits, u1_out, u2_out, _ = actor(x, edge_index, edge_attr, u1_in, u2_in, dt_t)
                prev_ids, u1_prev, u2_prev = node_ids, u1_out, u2_out
                pred_roles = {
                    rid: ROLE_ORDER[int(logits[idx].argmax().item())]
                    for idx, rid in enumerate(node_ids)
                    if sim.robots[rid].is_mobile
                }
                executor.apply_roles(sim, mesh, pred_roles)
                for _ in range(sub_steps):
                    evs = sim.step(dt=sub_dt, enable_random_faults=True)
                    if evs:
                        executor.register_fault_events(evs, sim)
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

            recalls.append(sim.exfiltrated_recall())
            covs.append(sim.portal_map_coverage())
            deaths.append(sum(1 for ev in sim.fault_events if ev.fault_type == FaultType.THERMAL_BURNOUT))

    return float(np.mean(recalls)), float(np.mean(deaths)), float(np.mean(covs))


def run_ppo_training(
    actor: NeuroMeshSNNCell,
    critic: CentralizedCritic,
    sim_cfg: dict[str, Any],
    tcfg: dict[str, Any],
    iters: int = 10,
    episodes_per_iter: int = 3,
    val_seeds: list[int] | None = None,
    num_robots: int = 16,
    horizon_s: float = 120.0,
    epoch_dt: float = 0.5,
    sub_dt: float = 0.1,
    p_drop: float = 0.05,
    device: str = "cpu",
    seed: int = 123,
    procedural_shapes: list[str] | None = None,
    robots_choices: list[int] | None = None,
    p_drop_choices: list[float] | None = None,
    extra_val_cfg: dict[str, Any] | None = None,
    extra_val_seeds: list[int] | None = None,
    reward_overrides: dict[str, float] | None = None,
    actor_lr_override: float | None = None,
    max_val_deaths: float | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Run Stage 2 CTDE Semi-MDP PPO with monotone validation gating."""
    dev = torch.device(device)
    roll_dev = torch.device("cpu")
    actor.to(dev)
    critic.to(dev)

    ppo_cfg = tcfg.get("ppo", {})
    r_cfg = dict(ppo_cfg.get("reward", {}))
    if reward_overrides:
        for k, v in reward_overrides.items():
            if v is not None:
                r_cfg[k] = float(v)
    rew_w = TeamRewardConfig(
        w_exfil=float(r_cfg.get("w_exfil", 50.0)),
        w_discovered=float(r_cfg.get("w_discovered", 10.0)),
        w_portal_area=float(r_cfg.get("w_portal_area", 0.2)),
        w_proactive_handoff=float(r_cfg.get("w_proactive_handoff", 5.0)),
        w_thermal_death=float(r_cfg.get("w_thermal_death", -30.0)),
        w_partitioned_cas_s=float(r_cfg.get("w_partitioned_cas_s", -1.5)),
        w_deadhead_m=float(r_cfg.get("w_deadhead_m", -0.05)),
    )
    eta = float(ppo_cfg.get("eta_time_discount", 0.015))
    gae_lam = float(ppo_cfg.get("gae_lambda", 0.95))
    clip_eps = float(ppo_cfg.get("clip_eps", 0.2))
    kl_target = float(ppo_cfg.get("kl_target", 0.02))
    epochs_per_iter = int(ppo_cfg.get("epochs_per_iter", 4))
    grad_clip = float(ppo_cfg.get("grad_clip", 0.5))

    a_lr = float(actor_lr_override) if actor_lr_override is not None else float(ppo_cfg.get("actor_lr", 1e-4))
    actor_opt = torch.optim.AdamW(actor.parameters(), lr=a_lr)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=float(ppo_cfg.get("critic_lr", 3e-4)))

    v_seeds = val_seeds if val_seeds is not None else list(range(2000, 2010))
    train_lo, train_hi = tcfg.get("seeds", {}).get("train", [1000, 1299])
    rng_ep = np.random.default_rng(seed)

    def _run_val() -> tuple[float, float, float, float]:
        actor.to(roll_dev)
        rec1, dth1, cov1 = _eval_actor_on_seeds(
            actor, sim_cfg, v_seeds, num_robots=num_robots, horizon_s=horizon_s,
            epoch_dt=epoch_dt, sub_dt=sub_dt, p_drop=0.0, device=roll_dev,
        )
        fr_val = float(getattr(actor, "_last_fr_total", 0.15))
        if extra_val_cfg is not None and extra_val_seeds:
            rec2, dth2, cov2 = _eval_actor_on_seeds(
                actor, extra_val_cfg, extra_val_seeds, num_robots=num_robots, horizon_s=horizon_s,
                epoch_dt=epoch_dt, sub_dt=sub_dt, p_drop=0.0, device=roll_dev,
            )
            w1, w2 = len(v_seeds), len(extra_val_seeds)
            rec = (w1 * rec1 + w2 * rec2) / (w1 + w2)
            dth = (w1 * dth1 + w2 * dth2) / (w1 + w2)
            cov = (w1 * cov1 + w2 * cov2) / (w1 + w2)
            return rec, dth, cov, fr_val
        return rec1, dth1, cov1, fr_val

    # Initial baseline validation score
    t0 = time.perf_counter()
    init_rec, init_dth, init_cov, init_fr = _run_val()
    best_state = copy.deepcopy(actor.cpu().state_dict())
    actor.to(dev)
    best_rec, best_dth = init_rec, init_dth
    print(
        f"[PPO Init Val] seeds={v_seeds[0]}..{v_seeds[-1]} | "
        f"exfil_recall={init_rec:.3f} | thermal_deaths={init_dth:.2f} | cov={init_cov:.3f} | fr={init_fr:.3f} "
        f"({time.perf_counter() - t0:.1f}s)"
    )

    history: dict[str, Any] = {
        "init_val": {"exfil_recall": init_rec, "thermal_deaths": init_dth, "portal_coverage": init_cov, "fr": init_fr},
        "iters": [],
        "val_seeds": v_seeds,
        "accepted_updates": 0,
    }
    steps_per_ep = max(1, int(round(horizon_s / epoch_dt)))
    sub_steps = max(1, int(round(epoch_dt / sub_dt)))
    assert math.isclose(sub_steps * sub_dt, epoch_dt, abs_tol=1e-9), (
        f"sub_steps * sub_dt ({sub_steps * sub_dt}) != epoch_dt ({epoch_dt})"
    )
    history["epoch_dt"] = float(epoch_dt)
    history["sub_dt"] = float(sub_dt)
    history["sub_steps"] = int(sub_steps)
    history["steps_per_ep"] = int(steps_per_ep)
    history["horizon_s"] = float(horizon_s)
    history["actual_physics_s"] = float(steps_per_ep * sub_steps * sub_dt)
    cell_area_m2 = float(sim_cfg["map"]["resolution_m"]) ** 2

    for it in range(1, iters + 1):
        t_it = time.perf_counter()
        trajectories: list[dict[str, Any]] = []
        ep_rewards: list[float] = []

        # Collect on-policy rollouts on CPU strictly via DecentralizedExecutor (no oracle!)
        actor.to(roll_dev).eval()
        critic.to(roll_dev).eval()
        for ep_idx in range(episodes_per_iter):
            ep_seed = int(rng_ep.integers(train_lo, train_hi + 1))
            ep_cfg = copy.deepcopy(sim_cfg)
            if procedural_shapes:
                ep_cfg["map"]["procedural_kind"] = procedural_shapes[(it * episodes_per_iter + ep_idx) % len(procedural_shapes)]
            ep_robots = int(rng_ep.choice(robots_choices)) if robots_choices else num_robots
            ep_p_drop = float(rng_ep.choice(p_drop_choices)) if p_drop_choices else float(p_drop)

            pcfg = PlasticityConfig.from_config(ep_cfg)
            pcfg.link_drop_prob = ep_p_drop
            mesh = MeshNetwork(config=pcfg, portal_id="portal")
            sim = SimBackend(ep_cfg, num_robots=ep_robots, seed=ep_seed, mesh=mesh)
            rng = np.random.default_rng(ep_seed + 811 + it)
            executor = DecentralizedExecutor(seed=ep_seed + 823 + it)
            mesh.update_topology_and_heartbeats(
                sim.get_active_edges(), sim.robots, sim.time_s, sub_dt, rng=rng, dv_rounds=2
            )

            def _on_ack(rid: str, cid: str) -> None:
                ctrl = sim.controllers.get(rid)
                if ctrl is not None:
                    ctrl.mark_casualty_exfiltrated(cid)

            prev_ids: list[str] = []
            u1_prev = torch.empty((0, actor.hidden_dim), device=roll_dev)
            u2_prev = torch.empty((0, actor.hidden_dim), device=roll_dev)
            dt_t = torch.tensor(epoch_dt, dtype=torch.float32, device=roll_dev)

            traj_steps: list[dict[str, Any]] = []
            rewards: list[float] = []
            values: list[float] = []
            dts: list[float] = []
            dones: list[bool] = []

            prev_exfil = 0
            prev_disc = 0
            prev_cov_cells = 0
            prev_dist = 0.0

            with torch.no_grad():
                for step_i in range(steps_per_ep):
                    node_ids, x, edge_index, edge_attr = build_local_graph_tensors(
                        sim.robots, mesh, sim.tunnel_map.width_m, sim.tunnel_map.height_m,
                        sim.r_comm_m, sim.hazard_field.ambient_temp_c, sim.hazard_field.temp_lethal_c,
                        controllers=sim.controllers, device=roll_dev,
                    )
                    u1_in, u2_in = _align_mem(prev_ids, u1_prev, u2_prev, node_ids, actor.hidden_dim, roll_dev)
                    logits, u1_out, u2_out, fr = actor(x, edge_index, edge_attr, u1_in, u2_in, dt_t)
                    gstats = _global_critic_stats(sim, roll_dev)
                    val = float(critic(x, edge_index, edge_attr, gstats).item())

                    mobile_mask = torch.tensor(
                        [sim.robots[rid].is_mobile for rid in node_ids], dtype=torch.bool, device=roll_dev
                    )
                    if torch.any(mobile_mask):
                        dist = Categorical(logits=logits[mobile_mask])
                        acts = dist.sample()
                        old_lp = dist.log_prob(acts).mean()
                    else:
                        acts = torch.empty(0, dtype=torch.long, device=roll_dev)
                        old_lp = torch.zeros((), device=roll_dev)

                    pred_roles = {}
                    m_ptr = 0
                    for idx, rid in enumerate(node_ids):
                        if sim.robots[rid].is_mobile:
                            pred_roles[rid] = ROLE_ORDER[int(acts[m_ptr].item())]
                            m_ptr += 1

                    # Record snapshot before stepping
                    traj_steps.append(
                        {
                            "x": x.cpu(),
                            "edge_index": edge_index.cpu(),
                            "edge_attr": edge_attr.cpu(),
                            "u1_in": u1_in.cpu(),
                            "u2_in": u2_in.cpu(),
                            "gstats": gstats.cpu(),
                            "mobile_mask": mobile_mask.cpu(),
                            "actions": acts.cpu(),
                            "old_lp": float(old_lp.item()),
                        }
                    )
                    prev_ids, u1_prev, u2_prev = node_ids, u1_out, u2_out

                    executor.apply_roles(
                        sim, mesh, pred_roles,
                        snn_model=actor,
                        firing_rates={rid: fr[i].detach() for i, rid in enumerate(node_ids)},
                    )
                    n_th_death = 0
                    n_handoff = 0
                    for _ in range(sub_steps):
                        evs = sim.step(dt=sub_dt, enable_random_faults=True)
                        if evs:
                            executor.register_fault_events(evs, sim)
                            n_th_death += sum(1 for e in evs if e.fault_type == FaultType.THERMAL_BURNOUT)
                            n_handoff += sum(1 for e in evs if e.fault_type == FaultType.RUBBLE_ROLLOVER)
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

                    cur_exfil = sum(1 for c in sim.ground_truth_casualties.values() if c.exfiltrated)
                    cur_disc = sum(1 for c in sim.ground_truth_casualties.values() if c.discovered_by is not None)
                    cur_cov_cells = sim.portal_belief_map.known_free_count
                    cur_dist = sum(r.distance_traveled_m for r in sim.robots.values() if not r.is_portal)
                    n_part_cas = sum(
                        1 for c in sim.ground_truth_casualties.values()
                        if c.discovered_by is not None and not c.exfiltrated
                    )
                    rew = compute_team_reward(
                        delta_exfil=cur_exfil - prev_exfil,
                        delta_discovered=cur_disc - prev_disc,
                        delta_portal_area_m2=(cur_cov_cells - prev_cov_cells) * cell_area_m2,
                        n_proactive_handoff=n_handoff,
                        n_thermal_death=n_th_death,
                        n_partitioned_casualties=n_part_cas,
                        deadhead_dist_m=max(0.0, cur_dist - prev_dist),
                        dt_s=epoch_dt,
                        cfg=rew_w,
                    )
                    prev_exfil, prev_disc, prev_cov_cells, prev_dist = cur_exfil, cur_disc, cur_cov_cells, cur_dist

                    rewards.append(rew)
                    values.append(val)
                    dts.append(epoch_dt)
                    dones.append(step_i == steps_per_ep - 1)

            adv, ret = compute_time_aware_gae(
                rewards, values, dts, dones, last_value=0.0, eta=eta, gae_lambda=gae_lam
            )
            ep_rewards.append(float(sum(rewards)))
            trajectories.append({"steps": traj_steps, "adv": adv, "ret": ret})

        # PPO epochs with KL early stopping on target device
        actor.to(dev).train()
        critic.to(dev).train()
        mean_kl = 0.0
        mean_loss = 0.0
        n_upd = 0
        early_stopped = False
        dt_t = torch.tensor(epoch_dt, dtype=torch.float32, device=dev)

        for _ in range(epochs_per_iter):
            if early_stopped:
                break
            for traj in trajectories:
                steps_list = traj["steps"]
                adv_t = traj["adv"].to(dev)
                ret_t = traj["ret"].to(dev)
                for start in range(0, len(steps_list), 16):
                    end = min(len(steps_list), start + 16)
                    new_lps: list[torch.Tensor] = []
                    old_lps: list[float] = []
                    pred_vals: list[torch.Tensor] = []
                    idx_valid: list[int] = []
                    for k in range(start, end):
                        st = steps_list[k]
                        mm = st["mobile_mask"].to(dev)
                        if not torch.any(mm):
                            continue
                        x = st["x"].to(dev)
                        ei = st["edge_index"].to(dev)
                        ea = st["edge_attr"].to(dev)
                        u1_i = st["u1_in"].to(dev)
                        u2_i = st["u2_in"].to(dev)
                        gs = st["gstats"].to(dev)
                        acts = st["actions"].to(dev)
                        logits, _, _, _ = actor(x, ei, ea, u1_i, u2_i, dt_t)
                        dist = Categorical(logits=logits[mm])
                        new_lps.append(dist.log_prob(acts).mean())
                        old_lps.append(st["old_lp"])
                        pred_vals.append(critic(x, ei, ea, gs))
                        idx_valid.append(k)
                    if not new_lps:
                        continue
                    loss_val, kl_val, stopped = ppo_kl_step(
                        actor, critic, actor_opt, critic_opt,
                        old_log_probs=torch.tensor(old_lps, dtype=torch.float32, device=dev),
                        new_log_probs=torch.stack(new_lps),
                        advantages=adv_t[idx_valid],
                        predicted_values=torch.stack(pred_vals),
                        returns=ret_t[idx_valid],
                        clip_eps=clip_eps,
                        kl_target=kl_target,
                        grad_clip=grad_clip,
                    )
                    mean_kl += kl_val
                    mean_loss += loss_val
                    n_upd += 1
                    if stopped:
                        early_stopped = True
                        break

        val_rec, val_dth, val_cov, val_fr = _run_val()
        healthy_fr = 0.09 <= val_fr <= 0.28
        safe_dth = (max_val_deaths is None) or (val_dth <= max_val_deaths)
        accepted = healthy_fr and safe_dth and should_save_gated_checkpoint(val_rec, val_dth, best_rec, best_dth)
        if accepted:
            best_rec, best_dth = val_rec, val_dth
            best_state = copy.deepcopy(actor.cpu().state_dict())
            actor.to(dev)
            history["accepted_updates"] += 1
        elif val_rec < best_rec - 0.05 or not healthy_fr or (max_val_deaths is not None and val_dth > max_val_deaths + 1.5):
            # Prevent runaway drift into timid, thermally reckless, or collapsed policies
            actor.load_state_dict(copy.deepcopy(best_state))
            actor.to(dev)

        rec_entry = {
            "iter": it,
            "mean_ep_reward": float(np.mean(ep_rewards)),
            "mean_loss": mean_loss / max(1, n_upd),
            "mean_kl": mean_kl / max(1, n_upd),
            "early_stopped": early_stopped,
            "val_exfil_recall": val_rec,
            "val_thermal_deaths": val_dth,
            "val_portal_coverage": val_cov,
            "val_firing_rate": val_fr,
            "accepted": accepted,
            "best_val_exfil_recall": best_rec,
            "best_val_thermal_deaths": best_dth,
            "wall_s": time.perf_counter() - t_it,
        }
        history["iters"].append(rec_entry)
        print(
            f"[PPO Iter {it}/{iters}] rew={rec_entry['mean_ep_reward']:.1f} | kl={rec_entry['mean_kl']:.4f} "
            f"| val_rec={val_rec:.3f} | val_dth={val_dth:.2f} | val_cov={val_cov:.3f} | fr={val_fr:.3f} "
            f"| accepted={accepted} ({rec_entry['wall_s']:.1f}s)"
        )

    history["best_val"] = {"exfil_recall": best_rec, "thermal_deaths": best_dth}
    return best_state, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 CTDE Semi-MDP PPO fine-tuning")
    parser.add_argument("--map", default="configs/momaia_tunnel.yaml")
    parser.add_argument("--config", default="configs/train_default.yaml")
    parser.add_argument("--init-ckpt", required=True)
    parser.add_argument("--save-ckpt", default="checkpoints/neuromesh_snn_ppo.pt")
    parser.add_argument("--history-out", default="results/training_history_ppo.json")
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--episodes-per-iter", type=int, default=3)
    parser.add_argument("--val-seeds", nargs="+", type=int, default=list(range(2000, 2010)))
    parser.add_argument("--robots", type=int, default=16)
    parser.add_argument("--horizon", type=float, default=120.0)
    parser.add_argument("--epoch-dt", type=float, default=0.5)
    parser.add_argument("--sub-dt", type=float, default=0.1)
    parser.add_argument("--p-drop", type=float, default=0.05)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--procedural-shapes", nargs="+", default=None)
    parser.add_argument("--robots-choices", nargs="+", type=int, default=None)
    parser.add_argument("--p-drop-choices", nargs="+", type=float, default=None)
    parser.add_argument("--extra-val-map", default=None)
    parser.add_argument("--extra-val-seeds", nargs="+", type=int, default=None)
    parser.add_argument("--w-exfil", type=float, default=None)
    parser.add_argument("--w-discovered", type=float, default=None)
    parser.add_argument("--w-portal-area", type=float, default=None)
    parser.add_argument("--w-thermal-death", type=float, default=None)
    parser.add_argument("--w-partitioned-cas-s", type=float, default=None)
    parser.add_argument("--w-deadhead-m", type=float, default=None)
    parser.add_argument("--actor-lr", type=float, default=None)
    parser.add_argument("--max-val-deaths", type=float, default=None)
    args = parser.parse_args()

    init_path = Path(args.init_ckpt)
    if not init_path.exists():
        raise FileNotFoundError(f"Initial checkpoint not found: {init_path}")

    with Path(args.config).open("r", encoding="utf-8") as f:
        tcfg = yaml.safe_load(f)
    with Path(args.map).open("r", encoding="utf-8") as f:
        sim_cfg = yaml.safe_load(f)
    extra_val_cfg = None
    if args.extra_val_map:
        with Path(args.extra_val_map).open("r", encoding="utf-8") as f:
            extra_val_cfg = yaml.safe_load(f)

    mcfg = tcfg["model"]
    actor = NeuroMeshSNNCell(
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
    actor.load_state_dict(torch.load(init_path, map_location="cpu", weights_only=True))
    critic = CentralizedCritic(
        node_dim=mcfg["node_dim"], edge_dim=mcfg["edge_dim"], hidden_dim=mcfg["hidden_dim"]
    )

    reward_overrides = {
        "w_exfil": args.w_exfil,
        "w_discovered": args.w_discovered,
        "w_portal_area": args.w_portal_area,
        "w_thermal_death": args.w_thermal_death,
        "w_partitioned_cas_s": args.w_partitioned_cas_s,
        "w_deadhead_m": args.w_deadhead_m,
    }
    t_start = time.perf_counter()
    best_state, history = run_ppo_training(
        actor=actor,
        critic=critic,
        sim_cfg=sim_cfg,
        tcfg=tcfg,
        iters=args.iters,
        episodes_per_iter=args.episodes_per_iter,
        val_seeds=args.val_seeds,
        num_robots=args.robots,
        horizon_s=args.horizon,
        epoch_dt=args.epoch_dt,
        sub_dt=args.sub_dt,
        p_drop=args.p_drop,
        device=args.device,
        seed=args.seed,
        procedural_shapes=args.procedural_shapes,
        robots_choices=args.robots_choices,
        p_drop_choices=args.p_drop_choices,
        extra_val_cfg=extra_val_cfg,
        extra_val_seeds=args.extra_val_seeds,
        reward_overrides=reward_overrides,
        actor_lr_override=args.actor_lr,
        max_val_deaths=args.max_val_deaths,
    )
    history["wall_time_s"] = time.perf_counter() - t_start
    history["init_ckpt"] = str(init_path)
    history["save_ckpt"] = str(args.save_ckpt)

    save_path = Path(args.save_ckpt)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, save_path)

    hist_path = Path(args.history_out)
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(f"[Saved] Gated PPO checkpoint -> {save_path} | History -> {hist_path} | Time: {history['wall_time_s']:.1f}s")


if __name__ == "__main__":
    main()
