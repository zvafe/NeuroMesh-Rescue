"""Parameter-shared decentralized CT-LIF spiking GNN cell (v0.2: multi-hop relay & frontier scoring)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuromesh.core.mesh_plasticity import BASE_ANCHOR_ID, MeshNetwork
from neuromesh.core.types import FrontierCandidate, RobotMode, RobotState

NODE_FEAT_DIM = 14
EDGE_FEAT_DIM = 8
FRONTIER_FEAT_DIM = 10
MAX_FRONTIERS = 14  # up to 12 exploration frontiers + up to 2 dynamic relay-bridge candidates


class ATanSpike(torch.autograd.Function):
    """Heaviside forward spike with smooth ATan surrogate gradient."""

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
    """Edge-conditioned GINE message passing using incidence matrix multiplication."""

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
        use_incidence: bool = False,
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.mlp((1.0 + self.eps) * x)
        src = edge_index[0]
        dst = edge_index[1]
        edge_emb = self.edge_proj(edge_attr)
        msg = F.relu(x[src] + edge_emb)
        if use_incidence:
            node_idx = torch.arange(x.shape[0], device=x.device, dtype=dst.dtype)
            inc = (node_idx.unsqueeze(1) == dst.unsqueeze(0)).to(msg.dtype)
            agg = torch.matmul(inc, msg)
        else:
            agg = torch.zeros_like(x, dtype=msg.dtype)
            agg.index_add_(0, dst, msg)
        return self.mlp((1.0 + self.eps) * x + agg)


class NeuroMeshSNNCell(nn.Module):
    """2-layer CT-LIF spiking message-passing policy where each robot is a neuron node.

    With T_sub=4 substeps x 2 GINE layers, spiking messages propagate up to 8 hops
    across relay chains within a single decision epoch.
    """

    def __init__(
        self,
        node_dim: int = NODE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        frontier_dim: int = FRONTIER_FEAT_DIM,
        hidden_dim: int = 64,
        num_substeps: int = 4,
        beta: float = 0.85,
        threshold: float = 1.0,
        tau_m: float = 5.0,
        alpha_atan: float = 2.0,
    ) -> None:
        super().__init__()
        self.node_dim = int(node_dim)
        self.edge_dim = int(edge_dim)
        self.frontier_dim = int(frontier_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_substeps = int(num_substeps)
        self.beta = float(beta)
        self.threshold = float(threshold)
        self.tau_m = float(tau_m)
        self.alpha_atan = float(alpha_atan)

        self.encoder = nn.Sequential(
            nn.Linear(self.node_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.gine1 = PureGINEConv(self.hidden_dim, self.edge_dim)
        self.gine2 = PureGINEConv(self.hidden_dim, self.edge_dim)
        self.frontier_head = nn.Sequential(
            nn.Linear(self.hidden_dim * 2 + self.frontier_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.SiLU(),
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run T_sub LIF substeps with continuous-time membrane decay."""
        decay = torch.exp(-dt / self.tau_m)
        if decay.ndim == 0:
            u1 = u1_in * decay
            u2 = u2_in * decay
        else:
            u1 = u1_in * decay.unsqueeze(-1)
            u2 = u2_in * decay.unsqueeze(-1)

        x_enc = self.encoder(x)
        s1 = torch.zeros_like(u1)
        s2 = torch.zeros_like(u2)
        s2_sum = torch.zeros_like(u2)

        for _ in range(self.num_substeps):
            h1 = self.gine1(s2, edge_index, edge_attr)
            u1 = self.beta * u1 + x_enc + h1 - self.threshold * s1
            s1 = atan_spike(u1 - self.threshold, self.alpha_atan)

            h2 = self.gine2(s1, edge_index, edge_attr)
            u2 = self.beta * u2 + x_enc + h2 - self.threshold * s2
            s2 = atan_spike(u2 - self.threshold, self.alpha_atan)
            s2_sum = s2_sum + s2

        firing_rate = s2_sum / float(self.num_substeps)
        node_embed = torch.cat([firing_rate, x_enc], dim=-1)
        return node_embed, u1, u2, firing_rate, s2

    def score_frontiers(
        self,
        node_embed: torch.Tensor,
        frontier_feats: torch.Tensor,
        frontier_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Score [N, K, frontier_dim] candidates (frontiers + relay bridges) per robot."""
        n, k, _ = frontier_feats.shape
        emb_exp = node_embed.unsqueeze(1).expand(n, k, -1)
        inp = torch.cat([emb_exp, frontier_feats], dim=-1)
        logits = self.frontier_head(inp).squeeze(-1)
        return logits.masked_fill(~frontier_mask, -1e9)


def build_local_graph_np(
    robots: dict[str, RobotState],
    mesh: MeshNetwork,
    frontiers_by_robot: dict[str, list[FrontierCandidate]],
    arena_scale_m: float,
    r_comm_m: float,
    max_speed_mps: float,
    max_frontiers: int = MAX_FRONTIERS,
    use_peer_intent: bool = True,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build local somatic, 1-hop RF edge, and candidate action (frontier + relay) tensors."""
    node_ids = [rid for rid, _ in sorted(robots.items(), key=lambda kv: kv[1].node_idx)]
    id_to_idx = {rid: idx for idx, rid in enumerate(node_ids)}
    n = len(node_ids)
    norm_s = max(float(arena_scale_m), 1.0)
    r_comm = max(float(r_comm_m), 1.0)
    v_max = max(float(max_speed_mps), 0.1)

    x_np = np.zeros((n, NODE_FEAT_DIM), dtype=np.float32)
    f_feats = np.zeros((n, max_frontiers, FRONTIER_FEAT_DIM), dtype=np.float32)
    f_mask = np.zeros((n, max_frontiers), dtype=bool)

    for idx, rid in enumerate(node_ids):
        r = robots[rid]
        cands = frontiers_by_robot.get(rid, [])
        n_nbrs = len(mesh.robot_neighbors(rid))
        hop_norm = 1.0 if r.hop_to_base >= 999 else min(1.0, r.hop_to_base / 10.0)
        x_np[idx] = (
            (r.x - r.start_x) / norm_s,
            (r.y - r.start_y) / norm_s,
            math.sin(r.theta),
            math.cos(r.theta),
            r.vx / v_max,
            r.vy / v_max,
            float(np.clip(r.local_coverage, 0.0, 1.0)),
            float(min(1.0, math.log1p(r.local_frontier_count) / 4.0)),
            float(min(1.0, n_nbrs / 8.0)),
            1.0 if r.mode == RobotMode.REPORTING else 0.0,
            hop_norm,
            1.0 if r.is_connected_to_base else 0.0,
            1.0 if r.is_bridge_node else 0.0,
            1.0 if r.mode == RobotMode.RELAY else 0.0,
        )

        for k, fc in enumerate(cands[:max_frontiers]):
            dx = fc.x - r.x
            dy = fc.y - r.y
            ang = math.atan2(dy, dx) - r.theta
            peer_goal_prox = (
                math.exp(-fc.min_peer_goal_dist_m / 10.0)
                if (use_peer_intent and fc.min_peer_goal_dist_m < 1e5)
                else 0.0
            )
            peer_pos_prox = (
                math.exp(-fc.min_peer_pos_dist_m / 10.0)
                if fc.min_peer_pos_dist_m < 1e5
                else 0.0
            )
            f_feats[idx, k] = (
                dx / norm_s,
                dy / norm_s,
                fc.dist_m / norm_s,
                math.cos(ang),
                math.sin(ang),
                float(min(1.0, math.log1p(fc.size) / 5.0)),
                float(peer_goal_prox),
                float(peer_pos_prox),
                1.0 if fc.is_relay else 0.0,
                float(np.clip(fc.relay_gain, 0.0, 1.0)),
            )
            f_mask[idx, k] = True

    src_list: list[int] = []
    dst_list: list[int] = []
    e_list: list[tuple[float, float, float, float, float, float, float, float]] = []

    for edge in mesh.edges.values():
        if edge.src_id == BASE_ANCHOR_ID or edge.dst_id == BASE_ANCHOR_ID:
            continue
        if edge.src_id not in id_to_idx or edge.dst_id not in id_to_idx:
            continue
        ia = id_to_idx[edge.src_id]
        ib = id_to_idx[edge.dst_id]
        ra = robots[edge.src_id]
        rb = robots[edge.dst_id]
        d_norm = edge.distance_m / r_comm
        hop_a = 1.0 if ra.hop_to_base >= 999 else min(1.0, ra.hop_to_base / 10.0)
        hop_b = 1.0 if rb.hop_to_base >= 999 else min(1.0, rb.hop_to_base / 10.0)

        # Edge ib -> ia
        src_list.append(ib)
        dst_list.append(ia)
        e_list.append(
            (
                d_norm,
                (rb.x - ra.x) / r_comm,
                (rb.y - ra.y) / r_comm,
                math.sin(rb.theta),
                math.cos(rb.theta),
                1.0 if rb.is_exploring else 0.0,
                1.0 if rb.is_relay else 0.0,
                hop_b,
            )
        )
        # Edge ia -> ib
        src_list.append(ia)
        dst_list.append(ib)
        e_list.append(
            (
                d_norm,
                (ra.x - rb.x) / r_comm,
                (ra.y - rb.y) / r_comm,
                math.sin(ra.theta),
                math.cos(ra.theta),
                1.0 if ra.is_exploring else 0.0,
                1.0 if ra.is_relay else 0.0,
                hop_a,
            )
        )

    if src_list:
        edge_index_np = np.array([src_list, dst_list], dtype=np.int64)
        edge_attr_np = np.array(e_list, dtype=np.float32)
    else:
        edge_index_np = np.empty((2, 0), dtype=np.int64)
        edge_attr_np = np.empty((0, EDGE_FEAT_DIM), dtype=np.float32)

    return node_ids, x_np, edge_index_np, edge_attr_np, f_feats, f_mask


def build_local_graph_tensors(
    robots: dict[str, RobotState],
    mesh: MeshNetwork,
    frontiers_by_robot: dict[str, list[FrontierCandidate]],
    arena_scale_m: float,
    r_comm_m: float,
    max_speed_mps: float,
    max_frontiers: int = MAX_FRONTIERS,
    use_peer_intent: bool = True,
    device: torch.device | str = "cpu",
) -> tuple[
    list[str],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Torch wrapper around build_local_graph_np placing tensors directly on target device."""
    node_ids, x_np, ei_np, ea_np, ff_np, fm_np = build_local_graph_np(
        robots=robots,
        mesh=mesh,
        frontiers_by_robot=frontiers_by_robot,
        arena_scale_m=arena_scale_m,
        r_comm_m=r_comm_m,
        max_speed_mps=max_speed_mps,
        max_frontiers=max_frontiers,
        use_peer_intent=use_peer_intent,
    )
    return (
        node_ids,
        torch.from_numpy(x_np).to(device),
        torch.from_numpy(ei_np).to(device),
        torch.from_numpy(ea_np).to(device),
        torch.from_numpy(ff_np).to(device),
        torch.from_numpy(fm_np).to(device),
    )


def infer_snn_dims_from_state(state: dict[str, torch.Tensor]) -> dict[str, int]:
    """Infer architecture dimensions from a checkpoint state_dict (supports v0.1 & v0.2)."""
    return {
        "node_dim": int(state["encoder.0.weight"].shape[1]),
        "hidden_dim": int(state["encoder.0.weight"].shape[0]),
        "edge_dim": int(state["gine1.edge_proj.0.weight"].shape[1]),
        "frontier_dim": int(state["frontier_head.0.weight"].shape[1])
        - 2 * int(state["encoder.0.weight"].shape[0]),
    }
