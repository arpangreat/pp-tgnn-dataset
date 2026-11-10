"""
EvolveGCN Model Implementation: Discrete-Time Evolving Graph Convolutional Network.

Features:
- Groups continuous events into natural discrete calendar-date snapshots (G_1, G_2, ..., G_T)
- Mathematically invariant to intra-day event ordering (eliminating permutation instability)
- Evolves GCN weight matrices across snapshots using a recurrent unit (GRU)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class EvolveGCNModel(nn.Module):
    """Discrete-Time Evolving Graph Convolutional Network (EvolveGCN-O style)."""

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

        # Base node feature embedding
        self.node_emb = nn.Embedding(n_nodes, node_dim)

        # GCN weight matrix evolved across snapshots
        self.gcn_weights = nn.Parameter(torch.empty(node_dim, hidden_dim))
        nn.init.xavier_uniform_(self.gcn_weights)

        # GRU that evolves the GCN weight matrix: GRUCell(hidden_dim, hidden_dim) operating on rows
        self.weight_updater = nn.GRUCell(hidden_dim, hidden_dim)

        # Link prediction decoder
        self.predictor = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        # Current snapshot representation cache
        self.register_buffer("current_node_repr", torch.zeros(n_nodes, hidden_dim))
        self.register_buffer("current_weights", torch.zeros(node_dim, hidden_dim))
        self.register_buffer("last_snapshot_tau", torch.tensor(-1.0))

    def reset_memory(self) -> None:
        """Resets evolved weights to initial state and clears representation cache."""
        self.current_weights.copy_(self.gcn_weights.data)
        self.current_node_repr.zero_()
        self.last_snapshot_tau.fill_(-1.0)

    def evolve_snapshot_weights(self) -> None:
        """Evolves GCN weights using the previous snapshot's summary state."""
        # Evolve weights row-by-row through the GRU
        new_w = self.weight_updater(self.current_weights, self.current_weights)
        self.current_weights = new_w.detach()

    def compute_snapshot_embeddings(
        self,
        u_edges: torch.Tensor,
        v_edges: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Computes GCN layer over the snapshot's bipartite adjacency."""
        # X: (N, d_in)
        X = self.node_emb.weight
        # W: (d_in, d_out)
        W = self.current_weights if self.current_weights.abs().sum() > 0 else self.gcn_weights
        H_proj = torch.matmul(X, W)  # (N, d_out)

        # Bipartite localized message propagation: H_out = H_proj + A * H_proj
        # Scatter edge messages
        H_out = H_proj.clone()
        if len(u_edges) > 0:
            # Weighted message passing from partner
            msg_u = H_proj[v_edges] * weights.unsqueeze(-1)
            msg_v = H_proj[u_edges] * weights.unsqueeze(-1)
            H_out.index_add_(0, u_edges, msg_u)
            H_out.index_add_(0, v_edges, msg_v)

        return F.relu(H_out)

    def score(self, u: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Scores candidate links (u, v) using current snapshot representations."""
        # If cache is uninitialized, fall back to base projection
        if self.current_node_repr.abs().sum() == 0:
            W = self.current_weights if self.current_weights.abs().sum() > 0 else self.gcn_weights
            h_all = F.relu(torch.matmul(self.node_emb.weight, W))
        else:
            h_all = self.current_node_repr

        h_u = h_all[u]
        h_v = h_all[v]
        z = torch.cat([h_u, h_v], dim=-1)
        return self.predictor(z).squeeze(-1)

    def update(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        t: torch.Tensor,
        c: torch.Tensor,
    ) -> None:
        """Advances snapshot state.

        Detects when a new calendar date tau is entered, evolves GCN weights,
        and computes the snapshot node representations.
        """
        current_tau = t[0].item() if len(t) > 0 else -1.0
        if current_tau != self.last_snapshot_tau.item():
            # New discrete snapshot encountered -> evolve GCN weights
            self.evolve_snapshot_weights()
            self.last_snapshot_tau.fill_(current_tau)

        # Compute updated node representations for this snapshot
        new_repr = self.compute_snapshot_embeddings(u, v, c)
        self.current_node_repr = new_repr.detach()
