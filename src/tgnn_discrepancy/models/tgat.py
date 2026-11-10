"""
TGAT Model Implementation: Continuous-Time Memoryless Temporal Graph Attention.

Features:
- Purely attention-based (no persistent recurrent GRU memory across years)
- Temporal neighborhood sampling backwards in time (t_k < t)
- Multi-Head Temporal Self-Attention with harmonic TimeEncode (Time2Vec)
- Inherently avoids multi-year memory staleness
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pp_tgnn.model import TimeEncode


class TemporalAttentionLayer(nn.Module):
    """Multi-Head Temporal Attention layer over backwards-sampled temporal neighbors."""

    def __init__(self, node_dim: int, time_dim: int, num_heads: int = 2):
        super().__init__()
        self.node_dim = node_dim
        self.time_dim = time_dim
        self.num_heads = num_heads
        self.head_dim = (node_dim + time_dim) // num_heads

        self.w_q = nn.Linear(node_dim + time_dim, node_dim + time_dim)
        self.w_k = nn.Linear(node_dim + time_dim + 1, node_dim + time_dim)  # +1 for edge weight c
        self.w_v = nn.Linear(node_dim + time_dim + 1, node_dim + time_dim)
        self.w_out = nn.Linear(node_dim + time_dim, node_dim)

    def forward(
        self,
        q_feat: torch.Tensor,       # (B, node_dim + time_dim)
        nbr_feat: torch.Tensor,     # (B, K, node_dim + time_dim + 1)
        mask: Optional[torch.Tensor] = None,  # (B, K) boolean mask (True = valid)
    ) -> torch.Tensor:
        B, K, _ = nbr_feat.shape

        q = self.w_q(q_feat).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, 1, d_h)
        k = self.w_k(nbr_feat).view(B, K, self.num_heads, self.head_dim).transpose(1, 2) # (B, H, K, d_h)
        v = self.w_v(nbr_feat).view(B, K, self.num_heads, self.head_dim).transpose(1, 2) # (B, H, K, d_h)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)  # (B, H, 1, K)

        if mask is not None:
            mask_expanded = mask.view(B, 1, 1, K)
            scores = scores.masked_fill(~mask_expanded, -1e9)

        attn = F.softmax(scores, dim=-1)
        # Handle all-masked cases gracefully (fallback to uniform zero)
        attn = torch.nan_to_num(attn, nan=0.0)

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, self.node_dim + self.time_dim)
        return self.w_out(out)


class TGATModel(nn.Module):
    """Memoryless Continuous-Time Graph Attention Model (TGAT)."""

    def __init__(
        self,
        n_nodes: int,
        node_dim: int = 64,
        time_dim: int = 16,
        num_neighbors: int = 5,
        num_heads: int = 2,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.node_dim = node_dim
        self.time_dim = time_dim
        self.num_neighbors = num_neighbors

        self.node_emb = nn.Embedding(n_nodes, node_dim)
        self.time_enc = TimeEncode(time_dim)
        self.attn = TemporalAttentionLayer(node_dim, time_dim, num_heads=num_heads)

        # Merge node embedding with temporal neighborhood aggregation
        self.merger = nn.Sequential(
            nn.Linear(2 * node_dim, node_dim),
            nn.ReLU(),
        )

        # Link prediction decoder
        self.predictor = nn.Sequential(
            nn.Linear(2 * node_dim + time_dim, node_dim),
            nn.ReLU(),
            nn.Linear(node_dim, 1),
        )

        # Neighbor history buffers (stores up to num_neighbors recent past interactions per node)
        self.register_buffer("nbr_nodes", torch.full((n_nodes, num_neighbors), -1, dtype=torch.long))
        self.register_buffer("nbr_times", torch.zeros((n_nodes, num_neighbors), dtype=torch.float))
        self.register_buffer("nbr_weights", torch.zeros((n_nodes, num_neighbors), dtype=torch.float))
        self.register_buffer("nbr_counts", torch.zeros(n_nodes, dtype=torch.long))

    def reset_memory(self) -> None:
        """Clears temporal neighborhood buffers."""
        self.nbr_nodes.fill_(-1)
        self.nbr_times.zero_()
        self.nbr_weights.zero_()
        self.nbr_counts.zero_()

    def aggregate_temporal_neighborhood(self, nodes: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Samples recent temporal neighbors and applies multi-head temporal attention."""
        B = len(nodes)
        nbr_idx = self.nbr_nodes[nodes]       # (B, K)
        nbr_t = self.nbr_times[nodes]         # (B, K)
        nbr_w = self.nbr_weights[nodes]       # (B, K)

        valid_mask = nbr_idx >= 0             # (B, K)
        safe_nbr_idx = nbr_idx.clamp(min=0)

        # Base node representations
        base_emb = self.node_emb(nodes)       # (B, node_dim)
        t_zeros = torch.zeros_like(t)
        q_time = self.time_enc(t_zeros)       # (B, time_dim)
        q_feat = torch.cat([base_emb, q_time], dim=-1)  # (B, node_dim + time_dim)

        # Neighbor representations with relative time deltas
        nbr_node_emb = self.node_emb(safe_nbr_idx)     # (B, K, node_dim)
        dt = (t.unsqueeze(-1) - nbr_t).clamp(min=0)   # (B, K)
        nbr_time_emb = self.time_enc(dt.view(-1)).view(B, self.num_neighbors, self.time_dim)
        nbr_feat = torch.cat([nbr_node_emb, nbr_time_emb, nbr_w.unsqueeze(-1)], dim=-1)

        # Multi-head attention
        agg = self.attn(q_feat, nbr_feat, mask=valid_mask)
        combined = self.merger(torch.cat([base_emb, agg], dim=-1))
        return combined

    def score(self, u: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Scores candidate dynamic links (u, v) at time t."""
        z_u = self.aggregate_temporal_neighborhood(u, t)
        z_v = self.aggregate_temporal_neighborhood(v, t)
        te = self.time_enc(torch.zeros_like(t))

        z = torch.cat([z_u, z_v, te], dim=-1)
        return self.predictor(z).squeeze(-1)

    def update(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        t: torch.Tensor,
        c: torch.Tensor,
    ) -> None:
        """Appends observed true edges to the temporal neighborhood FIFO ring buffer."""
        for i in range(len(u)):
            src, dst, ts, wt = u[i].item(), v[i].item(), t[i].item(), c[i].item()

            # Shift buffer and insert newest at position 0
            self.nbr_nodes[src] = torch.roll(self.nbr_nodes[src], 1)
            self.nbr_times[src] = torch.roll(self.nbr_times[src], 1)
            self.nbr_weights[src] = torch.roll(self.nbr_weights[src], 1)
            self.nbr_nodes[src, 0] = dst
            self.nbr_times[src, 0] = ts
            self.nbr_weights[src, 0] = wt
            self.nbr_counts[src] += 1

            self.nbr_nodes[dst] = torch.roll(self.nbr_nodes[dst], 1)
            self.nbr_times[dst] = torch.roll(self.nbr_times[dst], 1)
            self.nbr_weights[dst] = torch.roll(self.nbr_weights[dst], 1)
            self.nbr_nodes[dst, 0] = src
            self.nbr_times[dst, 0] = ts
            self.nbr_weights[dst, 0] = wt
            self.nbr_counts[dst] += 1
