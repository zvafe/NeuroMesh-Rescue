"""Stage 2: CTDE Semi-MDP PPO utilities (time-aware GAE, team reward WITHOUT spike penalty)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from neuromesh.core.critic import CentralizedCritic
from neuromesh.core.snn_cell import NeuroMeshSNNCell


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
