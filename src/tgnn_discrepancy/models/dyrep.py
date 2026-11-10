"""
DyRep Model Implementation: Continuous-Time Point-Process Dynamic Graph Learning.

Features:
- Point-process conditional intensity / hazard formulation for link prediction
- Continuous temporal decay integration
- Dynamic node representation updates triggered by interaction events
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from pp_tgnn.model import TimeEncode


class DyRepModel(nn.Module):
    """Dynamic Point-Process Graph Model (DyRep)."""

    def __init__(
        self,
        n_nodes: int,
        hidden_dim: int = 64,
        time_dim: int = 16,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.hidden_dim = hidden_dim
        self.time_dim = time_dim

        self.time_enc = TimeEncode(time_dim)

        # Message transform
        self.msg_linear = nn.Linear(hidden_dim + time_dim + 1, hidden_dim)

        # Recurrent state updater
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)

        # Point-process intensity hazard layer: lambda(u, v, t) = softplus(w^T [h_u || h_v || te])
        self.intensity_net = nn.Sequential(
            nn.Linear(2 * hidden_dim + time_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        self.register_buffer("node_state", torch.zeros(n_nodes, hidden_dim))
        self.register_buffer("last_event_time", torch.zeros(n_nodes))

    def reset_memory(self) -> None:
        self.node_state.zero_()
        self.last_event_time.zero_()

    def score(self, u: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Computes link intensity score (logits) between u and v at time t."""
        dt_u = (t - self.last_event_time[u]).clamp(min=0)
        dt_v = (t - self.last_event_time[v]).clamp(min=0)
        dt_pair = torch.max(dt_u, dt_v)
        te = self.time_enc(dt_pair)

        h_u = self.node_state[u]
        h_v = self.node_state[v]

        feat = torch.cat([h_u, h_v, te], dim=-1)
        # Intensity logit output
        return self.intensity_net(feat).squeeze(-1)

    def update(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        t: torch.Tensor,
        c: torch.Tensor,
    ) -> None:
        """Advances dynamic point-process node states upon interaction event (u, v, t, c)."""
        dt_u = (t - self.last_event_time[u]).clamp(min=0)
        dt_v = (t - self.last_event_time[v]).clamp(min=0)
        te_u = self.time_enc(dt_u)
        te_v = self.time_enc(dt_v)

        raw_msg_u = torch.cat([self.node_state[v], te_u, c.unsqueeze(-1)], dim=-1)
        raw_msg_v = torch.cat([self.node_state[u], te_v, c.unsqueeze(-1)], dim=-1)

        msg_u = F.relu(self.msg_linear(raw_msg_u))
        msg_v = F.relu(self.msg_linear(raw_msg_v))

        new_h_u = self.gru(msg_u, self.node_state[u])
        new_h_v = self.gru(msg_v, self.node_state[v])

        self.node_state[u] = new_h_u.detach()
        self.node_state[v] = new_h_v.detach()
        self.last_event_time[u] = t.detach()
        self.last_event_time[v] = t.detach()
