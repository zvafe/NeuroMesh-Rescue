"""Centralized non-spiking critic V_phi(G_global) used ONLY during CTDE PPO training."""

from __future__ import annotations

import torch
import torch.nn as nn

from neuromesh.core.snn_cell import EDGE_FEAT_DIM, NODE_FEAT_DIM, PureGINEConv

GLOBAL_STATS_DIM = 9


class CentralizedCritic(nn.Module):
    """Global graph value estimator discarded completely at decentralized execution."""

    def __init__(
        self,
        node_dim: int = NODE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        global_extra_dim: int = GLOBAL_STATS_DIM,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.SiLU(),
        )
        self.gine1 = PureGINEConv(hidden_dim, edge_dim)
        self.gine2 = PureGINEConv(hidden_dim, edge_dim)
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + global_extra_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        x_global: torch.Tensor,
        edge_index_global: torch.Tensor,
        edge_attr_global: torch.Tensor,
        global_stats: torch.Tensor,
    ) -> torch.Tensor:
        """Return scalar team state value V(s_global) for a single graph."""
        h = self.encoder(x_global)
        h = torch.relu(h + self.gine1(h, edge_index_global, edge_attr_global))
        h = torch.relu(h + self.gine2(h, edge_index_global, edge_attr_global))
        mean_pool = h.mean(dim=0)
        max_pool = h.max(dim=0).values
        feat = torch.cat([mean_pool, max_pool, global_stats], dim=-1)
        return self.value_head(feat).squeeze(-1)

    def forward_batch(
        self,
        x_global: torch.Tensor,
        edge_index_global: torch.Tensor,
        edge_attr_global: torch.Tensor,
        global_stats: torch.Tensor,
        node_counts: list[int],
        batch_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return [B] team state values for a block-diagonal batch of B graphs on GPU."""
        h = self.encoder(x_global)
        h = torch.relu(h + self.gine1(h, edge_index_global, edge_attr_global))
        h = torch.relu(h + self.gine2(h, edge_index_global, edge_attr_global))
        num_graphs = global_stats.shape[0]
        if batch_idx is None:
            counts_t = torch.tensor(node_counts, dtype=torch.long, device=h.device)
            batch_idx = torch.repeat_interleave(
                torch.arange(num_graphs, dtype=torch.long, device=h.device), counts_t
            )
            inv_counts = (1.0 / counts_t.to(h.dtype)).unsqueeze(-1)
        else:
            counts_t = torch.zeros(num_graphs, dtype=h.dtype, device=h.device)
            counts_t.index_add_(0, batch_idx, torch.ones(h.shape[0], dtype=h.dtype, device=h.device))
            inv_counts = (1.0 / counts_t.clamp(min=1.0)).unsqueeze(-1)

        idx_exp = batch_idx.unsqueeze(-1).expand(-1, h.shape[1])
        sum_pool = torch.zeros((num_graphs, h.shape[1]), dtype=h.dtype, device=h.device)
        sum_pool.index_add_(0, batch_idx, h)
        mean_pool = sum_pool * inv_counts

        max_pool = torch.full((num_graphs, h.shape[1]), float("-inf"), dtype=h.dtype, device=h.device)
        max_pool.scatter_reduce_(0, idx_exp, h, reduce="amax", include_self=True)
        feat = torch.cat([mean_pool, max_pool, global_stats.to(h.dtype)], dim=-1)
        return self.value_head(feat).squeeze(-1)
