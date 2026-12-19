"""Centralized non-spiking critic V_phi(G_global) used ONLY during CTDE PPO training."""

from __future__ import annotations

import torch
import torch.nn as nn

from neuromesh.core.snn_cell import EDGE_FEAT_DIM, NODE_FEAT_DIM, PureGINEConv

GLOBAL_STATS_DIM = 6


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
    ) -> torch.Tensor:
        """Return [B] team state values for a block-diagonal batch of B graphs on GPU."""
        h = self.encoder(x_global)
        h = torch.relu(h + self.gine1(h, edge_index_global, edge_attr_global))
        h = torch.relu(h + self.gine2(h, edge_index_global, edge_attr_global))
        splits = torch.split(h, node_counts, dim=0)
        mean_pool = torch.stack([s.mean(dim=0) for s in splits], dim=0)
        max_pool = torch.stack([s.max(dim=0).values for s in splits], dim=0)
        feat = torch.cat([mean_pool, max_pool, global_stats], dim=-1)
        return self.value_head(feat).squeeze(-1)
