"""
Static Bipartite GCN Model: Topological Control Baseline.

Features:
- Fixed topological graph convolution over observed interactions (no temporal decay or time encodings)
- Serves as the control baseline to evaluate whether dynamic/temporal modeling provides genuine predictive lift
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class StaticGCNModel(nn.Module):
    """Static 2-Layer Bipartite Graph Convolutional Network."""

    def __init__(
        self,
        n_nodes: int,
        node_dim: int = 64,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim

        self.node_emb = nn.Embedding(n_nodes, node_dim)
        self.w1 = nn.Linear(node_dim, hidden_dim)
        self.w2 = nn.Linear(hidden_dim, hidden_dim)

        self.predictor = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        self.register_buffer("cached_embeddings", torch.zeros(n_nodes, hidden_dim))

    def reset_memory(self) -> None:
        self.cached_embeddings.zero_()

    def fit_static_graph(
        self,
        u_edges: torch.Tensor,
        v_edges: torch.Tensor,
        weights: torch.Tensor,
    ) -> None:
        """Computes and caches static 2-layer GCN representations over cumulative training edges."""
        X = self.node_emb.weight
        H1 = F.relu(self.w1(X))

        # Propagate layer 1
        msg_u1 = H1[v_edges] * weights.unsqueeze(-1)
        msg_v1 = H1[u_edges] * weights.unsqueeze(-1)
        H1_agg = H1.clone()
        H1_agg.index_add_(0, u_edges, msg_u1)
        H1_agg.index_add_(0, v_edges, msg_v1)

        # Layer 2
        H2 = F.relu(self.w2(H1_agg))
        self.cached_embeddings = H2.detach()

    def score(self, u: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Scores candidate links (u, v) using static embeddings (ignoring t)."""
        if self.cached_embeddings.abs().sum() == 0:
            H = F.relu(self.w2(F.relu(self.w1(self.node_emb.weight))))
        else:
            H = self.cached_embeddings

        h_u = H[u]
        h_v = H[v]
        z = torch.cat([h_u, h_v], dim=-1)
        return self.predictor(z).squeeze(-1)

    def update(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        t: torch.Tensor,
        c: torch.Tensor,
    ) -> None:
        """For static model, update accumulates edges into static graph cache."""
        self.fit_static_graph(u, v, c)
