"""Parameter-shared decentralized CT-LIF spiking GNN cell (pure PyTorch scatter/index_add)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuromesh.core.mesh_plasticity import MeshNetwork
from neuromesh.core.types import RobotHealthState, RobotRole, RobotState

NODE_FEAT_DIM = 12
EDGE_FEAT_DIM = 6
TASK_FEAT_DIM = 6
ROLE_ORDER = (RobotRole.SCOUT, RobotRole.RELAY, RobotRole.MULE, RobotRole.RETREAT)


class ATanSpike(torch.autograd.Function):
    """Heaviside forward spike with smooth ATan surrogate gradient (alpha=2.0)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.alpha = float(alpha)
        return (x >= 0.0).to(x.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        (x,) = ctx.saved_tensors
        alpha = ctx.alpha
        denom = 1.0 + (0.5 * math.pi * alpha * x).pow(2)
        grad_x = grad_output * (alpha / (2.0 * denom))
        return grad_x, None


def atan_spike(x: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
    return ATanSpike.apply(x, alpha)


class PureGINEConv(nn.Module):
    """Edge-conditioned GINE message passing using native PyTorch index_add_ (ONNX-friendly)."""

    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.edge_proj = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.eps = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        src = edge_index[0]
        dst = edge_index[1]
        edge_emb = self.edge_proj(edge_attr)
        msg = F.relu(x[src] + edge_emb)
        # Incidence matrix MatMul gives exact duplicate-index summation in ONNX opset 17
        # (unlike legacy ScatterElements/index_add which drops duplicate dst indices).
        node_idx = torch.arange(x.shape[0], device=x.device, dtype=dst.dtype)
        inc = (node_idx.unsqueeze(1) == dst.unsqueeze(0)).to(msg.dtype)
        agg = torch.matmul(inc, msg)
        return self.mlp((1.0 + self.eps) * x + agg)


class NeuroMeshSNNCell(nn.Module):
    """2-layer CT-LIF spiking message-passing policy with explicit membrane I/O for ONNX."""

    def __init__(
        self,
        node_dim: int = NODE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        hidden_dim: int = 64,
        num_substeps: int = 4,
        beta: float = 0.85,
        threshold: float = 1.0,
        tau_m: float = 5.0,
        alpha_atan: float = 2.0,
        num_roles: int = 4,
        task_dim: int = TASK_FEAT_DIM,
    ) -> None:
        super().__init__()
        self.node_dim = int(node_dim)
        self.edge_dim = int(edge_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_substeps = int(num_substeps)
        self.beta = float(beta)
        self.threshold = float(threshold)
        self.tau_m = float(tau_m)
        self.alpha_atan = float(alpha_atan)
        self.num_roles = int(num_roles)

        self.encoder = nn.Sequential(
            nn.Linear(self.node_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.gine1 = PureGINEConv(self.hidden_dim, self.edge_dim)
        self.gine2 = PureGINEConv(self.hidden_dim, self.edge_dim)
        self.role_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim // 2, self.num_roles),
        )
        self.task_head = nn.Sequential(
            nn.Linear(self.hidden_dim + task_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim // 2, 1),
        )

    def init_membranes(
        self, num_nodes: int, device: torch.device | str = "cpu"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.zeros((num_nodes, self.hidden_dim), dtype=torch.float32, device=device)
        return z, z.clone()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        u1_in: torch.Tensor,
        u2_in: torch.Tensor,
        dt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run K_sub LIF substeps with inter-epoch CT membrane decay.

        Dynamics per substep k in {0, ..., K_sub - 1}:
            h1_k = GINE1(s2_{k-1}, E)          (inter-layer feedback; s2_{-1} = 0)
            u1_k = beta * u1_{k-1} + x_enc + h1_k
            s1_k = H(u1_k - theta)
            u1_k <- u1_k - theta * s1_k        (immediate soft-reset carries across epochs)

            h2_k = GINE2(s1_k, E)
            u2_k = beta * u2_{k-1} + x_enc + h2_k
            s2_k = H(u2_k - theta)
            u2_k <- u2_k - theta * s2_k

        Note on feedback: on substep 0, s2_{-1}=0 so layer 1 integrates the local
        encoding x_enc before receiving layer-2 recurrent message feedback on
        substeps 1..K_sub-1. PureGINEConv uses dense incidence-matrix MatMul for
        exact duplicate-destination summation in ONNX opset 17.

        Returns:
            logits: [N, num_roles] role action logits
            u1_out: [N, H] updated layer-1 membrane potential (post soft-reset)
            u2_out: [N, H] updated layer-2 membrane potential (post soft-reset)
            firing_rate: [N, H] mean layer-2 firing rate over K_sub substeps
        """
        decay = torch.exp(-dt / self.tau_m)
        u1 = u1_in * decay
        u2 = u2_in * decay

        x_enc = self.encoder(x)
        s2 = torch.zeros_like(u2)
        s1_sum = torch.zeros_like(u1)
        s2_sum = torch.zeros_like(u2)

        for _ in range(self.num_substeps):
            h1 = self.gine1(s2, edge_index, edge_attr)
            u1 = self.beta * u1 + x_enc + h1
            s1 = atan_spike(u1 - self.threshold, self.alpha_atan)
            u1 = u1 - self.threshold * s1
            s1_sum = s1_sum + s1

            h2 = self.gine2(s1, edge_index, edge_attr)
            u2 = self.beta * u2 + x_enc + h2
            s2 = atan_spike(u2 - self.threshold, self.alpha_atan)
            u2 = u2 - self.threshold * s2
            s2_sum = s2_sum + s2

        inv_k = 1.0 / float(self.num_substeps)
        fr_l1 = s1_sum * inv_k
        fr_l2 = s2_sum * inv_k
        if not torch.jit.is_tracing():
            self._last_fr_l1 = float(fr_l1.detach().mean().item())
            self._last_fr_l2 = float(fr_l2.detach().mean().item())
            self._last_fr_total = 0.5 * (self._last_fr_l1 + self._last_fr_l2)
        logits = self.role_head(fr_l2)
        return logits, u1, u2, fr_l2

    def forward_with_traces(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        u1_in: torch.Tensor,
        u2_in: torch.Tensor,
        dt: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Extended forward returning L1/L2 spikes, membranes, and firing rates."""
        decay = torch.exp(-dt / self.tau_m)
        u1 = u1_in * decay
        u2 = u2_in * decay

        x_enc = self.encoder(x)
        s2 = torch.zeros_like(u2)
        s1_list: list[torch.Tensor] = []
        s2_list: list[torch.Tensor] = []
        u1_list: list[torch.Tensor] = []
        u2_list: list[torch.Tensor] = []

        for _ in range(self.num_substeps):
            h1 = self.gine1(s2, edge_index, edge_attr)
            u1 = self.beta * u1 + x_enc + h1
            s1 = atan_spike(u1 - self.threshold, self.alpha_atan)
            u1 = u1 - self.threshold * s1

            h2 = self.gine2(s1, edge_index, edge_attr)
            u2 = self.beta * u2 + x_enc + h2
            s2 = atan_spike(u2 - self.threshold, self.alpha_atan)
            u2 = u2 - self.threshold * s2

            s1_list.append(s1)
            s2_list.append(s2)
            u1_list.append(u1)
            u2_list.append(u2)

        s1_stack = torch.stack(s1_list, dim=0)  # [K_sub, N, H]
        s2_stack = torch.stack(s2_list, dim=0)  # [K_sub, N, H]
        fr_l1 = s1_stack.mean(dim=0)
        fr_l2 = s2_stack.mean(dim=0)
        fr_total = 0.5 * (fr_l1 + fr_l2)
        self._last_fr_l1 = float(fr_l1.detach().mean().item())
        self._last_fr_l2 = float(fr_l2.detach().mean().item())
        self._last_fr_total = float(fr_total.detach().mean().item())
        logits = self.role_head(fr_l2)
        return {
            "logits": logits,
            "u1_out": u1,
            "u2_out": u2,
            "firing_rate": fr_l2,
            "fr_l1": fr_l1,
            "fr_l2": fr_l2,
            "fr_total": fr_total,
            "s1_trace": s1_stack,
            "s2_trace": s2_stack,
            "u1_trace": torch.stack(u1_list, dim=0),
            "u2_trace": torch.stack(u2_list, dim=0),
        }

    def score_tasks(self, firing_rate_i: torch.Tensor, task_feats: torch.Tensor) -> torch.Tensor:
        """Score locally known candidate tasks [M, task_dim] for a single robot i."""
        m = task_feats.shape[0]
        q_rep = firing_rate_i.unsqueeze(0).expand(m, -1)
        return self.task_head(torch.cat([q_rep, task_feats], dim=-1)).squeeze(-1)


def build_local_graph_tensors(
    robots: dict[str, RobotState],
    mesh: MeshNetwork,
    width_m: float,
    height_m: float,
    r_comm_m: float,
    temp_ambient_c: float = 25.0,
    temp_lethal_c: float = 95.0,
    controllers: dict[str, Any] | None = None,
    device: torch.device | str = "cpu",
) -> tuple[list[str], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build strictly local somatic & 1-hop edge tensors (ZERO global-state leakage).

    Returns:
        node_ids: ordered list of active radio/portal node IDs
        x: [N, 12] local somatic features
        edge_index: [2, E] directed edges (j -> i) strictly from active 1-hop links
        edge_attr: [E, 6] edge features
    """
    node_ids = [
        rid
        for rid, r in sorted(robots.items(), key=lambda kv: kv[1].node_idx)
        if r.is_portal or r.health in (RobotHealthState.ALIVE, RobotHealthState.IMMOBILIZED_RELAY)
    ]
    id_to_idx = {rid: idx for idx, rid in enumerate(node_ids)}
    n = len(node_ids)
    x_np = np.zeros((n, NODE_FEAT_DIM), dtype=np.float32)

    t_denom = max(temp_lethal_c - temp_ambient_c, 1e-6)
    for idx, rid in enumerate(node_ids):
        r = robots[rid]
        frontiers = 0.0
        if controllers is not None and rid in controllers:
            frontiers = float(controllers[rid].belief_map.count_frontiers_near(r.x, r.y))
        op_bias = 0.0
        known_tasks = mesh.node_known_tasks.get(rid, {})
        if known_tasks:
            op_bias = max(t.operator_current + t.priority_bias for t in known_tasks.values())

        hop_norm = 1.0 if r.hop_dist_to_portal >= 999 else min(1.0, r.hop_dist_to_portal / 10.0)
        x_np[idx] = (
            r.x / max(width_m, 1e-6),
            r.y / max(height_m, 1e-6),
            math.sin(r.theta),
            math.cos(r.theta),
            (r.temp_c - temp_ambient_c) / t_denom,
            float(np.clip(r.dT_dt / 10.0, -1.0, 1.0)),
            r.soc,
            1.0 if r.is_mobile else 0.0,
            min(1.0, r.unexfil_casualties / 5.0),
            hop_norm,
            min(1.0, frontiers / 80.0),
            float(np.clip(op_bias / 5.0, -1.0, 1.0)),
        )

    src_list: list[int] = []
    dst_list: list[int] = []
    e_list: list[tuple[float, float, float, float, float, float]] = []

    for edge in mesh.edges.values():
        if edge.liveness < mesh.config.theta_dead:
            continue
        if edge.src_id not in id_to_idx or edge.dst_id not in id_to_idx:
            continue
        ia = id_to_idx[edge.src_id]
        ib = id_to_idx[edge.dst_id]
        ra = robots[edge.src_id]
        rb = robots[edge.dst_id]
        d_norm = edge.distance_m / max(r_comm_m, 1e-6)
        w_norm = edge.weight / max(mesh.config.w_max, 1e-6)

        # Edge ib -> ia (neighbor b sends spike to robot a)
        hop_b = 1.0 if rb.hop_dist_to_portal >= 999 else min(1.0, rb.hop_dist_to_portal / 10.0)
        src_list.append(ib)
        dst_list.append(ia)
        e_list.append((d_norm, w_norm, edge.liveness, rb.distress_rate, hop_b, 1.0 if rb.is_mobile else 0.0))

        # Edge ia -> ib (neighbor a sends spike to robot b)
        hop_a = 1.0 if ra.hop_dist_to_portal >= 999 else min(1.0, ra.hop_dist_to_portal / 10.0)
        src_list.append(ia)
        dst_list.append(ib)
        e_list.append((d_norm, w_norm, edge.liveness, ra.distress_rate, hop_a, 1.0 if ra.is_mobile else 0.0))

    if not src_list:
        # Keep self-loop edge tensor non-empty for stable ONNX/scatter shapes
        src_list = [0]
        dst_list = [0]
        e_list = [(0.0, 1.0, 1.0, 0.0, 0.0, 0.0)]

    x_t = torch.from_numpy(x_np).to(device)
    edge_index_t = torch.tensor([src_list, dst_list], dtype=torch.long, device=device)
    edge_attr_t = torch.tensor(e_list, dtype=torch.float32, device=device)
    return node_ids, x_t, edge_index_t, edge_attr_t


def resolve_lateral_inhibition(
    claims: list[tuple[str, str, float] | tuple[str, str, float, float]],
) -> tuple[dict[str, str], set[str]]:
    """Deconflict simultaneous task claims with strict total order: (bid, -dist, -rid).

    Accepts 3-tuples (robot_id, task_id, bid) or 4-tuples (robot_id, task_id, bid, dist_to_target).
    Every 1-hop neighbor evaluating the same claim set is guaranteed to agree on the exact same
    winner per task_id regardless of input list ordering.
    """
    winners: dict[str, tuple[str, float, float]] = {}
    inhibited_robots: set[str] = set()
    for claim in claims:
        if len(claim) == 4:
            robot_id, task_id, bid, dist_to_target = claim
            dist_val = float(dist_to_target)
        else:
            robot_id, task_id, bid = claim
            dist_val = 0.0
        bid_val = float(bid)
        prev = winners.get(task_id)
        if prev is None:
            winners[task_id] = (robot_id, bid_val, dist_val)
            continue
        prev_rid, prev_bid, prev_dist = prev
        # Strict total order: higher bid > shorter distance > lexicographically smaller robot_id
        beats_prev = (
            bid_val > prev_bid
            or (bid_val == prev_bid and dist_val < prev_dist)
            or (bid_val == prev_bid and dist_val == prev_dist and robot_id < prev_rid)
        )
        if beats_prev:
            inhibited_robots.add(prev_rid)
            winners[task_id] = (robot_id, bid_val, dist_val)
        else:
            inhibited_robots.add(robot_id)
    assigned = {tid: rid for tid, (rid, _, _) in winners.items()}
    return assigned, inhibited_robots
