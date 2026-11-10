"""
TGN / JODIE Model Implementation: Continuous-Time Memory-Based Dynamic Graph Learning.

Features:
- Per-node persistent GRU memory
- Functional harmonic time encoding (Time2Vec)
- JODIE-style dynamic trajectory projection over elapsed time
- Dynamic link prediction decoder
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from pp_tgnn.model import TimeEncode


class TGNJodieModel(nn.Module):
    """Continuous-Time Memory-based model with trajectory projection (TGN/JODIE)."""

    def __init__(
        self,
        n_nodes: int,
        mem_dim: int = 64,
        time_dim: int = 16,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.mem_dim = mem_dim
        self.time_dim = time_dim

        self.time_enc = TimeEncode(time_dim)
        # Message input: memory_dim (from interaction partner) + time_dim + 1 (for edge confidence c)
        self.gru = nn.GRUCell(mem_dim + time_dim + 1, mem_dim)

        # JODIE linear projection parameters: projecting memory forward along time trajectory
        self.proj_weights = nn.Parameter(torch.zeros(mem_dim))

        # Predictor MLP
        self.predictor = nn.Sequential(
            nn.Linear(2 * mem_dim + time_dim, mem_dim),
            nn.ReLU(),
            nn.Linear(mem_dim, 1),
        )

        self.register_buffer("memory", torch.zeros(n_nodes, mem_dim))
        self.register_buffer("last_update", torch.zeros(n_nodes))

    def reset_memory(self) -> None:
        self.memory.zero_()
        self.last_update.zero_()

    def project_memory(self, nodes: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Projects node memory along temporal trajectory: h(t) = h_0 * (1 + w * dt)."""
        dt = (t - self.last_update[nodes]).clamp(min=0).unsqueeze(-1)
        base_mem = self.memory[nodes]
        # JODIE trajectory projection
        proj = base_mem * (1.0 + self.proj_weights * dt)
        return proj

    def score(self, u: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Scores candidate links (u, v) at time t. Returns raw logits."""
        h_u = self.project_memory(u, t)
        h_v = self.project_memory(v, t)
        dt_u = (t - self.last_update[u]).clamp(min=0)
        te = self.time_enc(dt_u)

        z = torch.cat([h_u, h_v, te], dim=-1)
        return self.predictor(z).squeeze(-1)

    def update(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        t: torch.Tensor,
        c: torch.Tensor,
    ) -> None:
        """Updates persistent memory after observing true interactions (u, v, t, c)."""
        dt_u = (t - self.last_update[u]).clamp(min=0)
        dt_v = (t - self.last_update[v]).clamp(min=0)
        te_u = self.time_enc(dt_u)
        te_v = self.time_enc(dt_v)

        msg_u = torch.cat([self.memory[v], te_u, c.unsqueeze(-1)], dim=-1)
        msg_v = torch.cat([self.memory[u], te_v, c.unsqueeze(-1)], dim=-1)

        new_mem_u = self.gru(msg_u, self.memory[u])
        new_mem_v = self.gru(msg_v, self.memory[v])

        self.memory[u] = new_mem_u.detach()
        self.memory[v] = new_mem_v.detach()
        self.last_update[u] = t.detach()
        self.last_update[v] = t.detach()
