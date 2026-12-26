"""Ablation C: Equal-capacity non-spiking Dense-GNN (SiLU activations, no LIF state)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuromesh.core.snn_cell import EDGE_FEAT_DIM, NODE_FEAT_DIM, PureGINEConv


class DenseGNNBaseline(nn.Module):
    """Identical local graph capacity to NeuroMeshSNNCell without spiking dynamics or membranes."""

    def __init__(
        self,
        node_dim: int = NODE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        hidden_dim: int = 64,
        num_roles: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.encoder = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gine1 = PureGINEConv(hidden_dim, edge_dim)
        self.gine2 = PureGINEConv(hidden_dim, edge_dim)
        self.role_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, num_roles),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        h = self.encoder(x)
        h = F.silu(h + self.gine1(h, edge_index, edge_attr))
        h = F.silu(h + self.gine2(h, edge_index, edge_attr))
        return self.role_head(h)
