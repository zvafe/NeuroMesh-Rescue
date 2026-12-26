"""Post-audit baseline: Equal-capacity stateful GRU-GINE recurrent GNN.

Directly answers the IROS 2025 'Graph GRU Policy Network' and IEEE TNSE 2026 'GRU-NPPO'
critique by isolating binary 4-substep CT-LIF spiking vs. continuous recurrent memory.

Parameter count at hidden_dim=44: ~24,542 params (within <1% of NeuroMeshSNNCell's
24,742 role-policy params at hidden_dim=64).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuromesh.core.snn_cell import EDGE_FEAT_DIM, NODE_FEAT_DIM, PureGINEConv


class GRUGNNBaseline(nn.Module):
    """Stateful recurrent GINE baseline swapping 4-substep CT-LIF for a single GRUCell."""

    def __init__(
        self,
        node_dim: int = NODE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        hidden_dim: int = 44,
        num_roles: int = 4,
        tau_m: float = 5.0,
        use_ct_decay: bool = True,
    ) -> None:
        super().__init__()
        self.node_dim = int(node_dim)
        self.edge_dim = int(edge_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_roles = int(num_roles)
        self.tau_m = float(tau_m)
        self.use_ct_decay = bool(use_ct_decay)

        self.encoder = nn.Sequential(
            nn.Linear(self.node_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.gine1 = PureGINEConv(self.hidden_dim, self.edge_dim)
        self.gine2 = PureGINEConv(self.hidden_dim, self.edge_dim)
        self.gru = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        self.role_head = nn.Sequential(
            nn.Linear(self.hidden_dim, 32),
            nn.SiLU(),
            nn.Linear(32, self.num_roles),
        )

    def init_hidden(
        self, num_nodes: int, device: torch.device | str = "cpu"
    ) -> torch.Tensor:
        return torch.zeros((num_nodes, self.hidden_dim), dtype=torch.float32, device=device)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        h_in: torch.Tensor | None = None,
        dt: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one stateful GRU-GINE step.

        Returns:
            logits: [N, num_roles]
            h_out: [N, hidden_dim] updated continuous hidden state
        """
        if h_in is None:
            h_prev = self.init_hidden(x.shape[0], device=x.device)
        else:
            h_prev = h_in

        if self.use_ct_decay and dt is not None:
            decay = torch.exp(-dt / self.tau_m)
            h_prev = h_prev * decay

        x_enc = self.encoder(x)
        g = F.silu(x_enc + self.gine1(h_prev, edge_index, edge_attr))
        g = F.silu(g + self.gine2(g, edge_index, edge_attr))
        h_out = self.gru(g, h_prev)
        logits = self.role_head(h_out)
        return logits, h_out
