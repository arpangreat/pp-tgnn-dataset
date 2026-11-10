"""
Unit tests for all 5 TGNN benchmark architectures:
- TGNJodieModel
- TGATModel
- DyRepModel
- EvolveGCNModel
- StaticGCNModel
"""

import pytest
import torch
import torch.nn.functional as F

from tgnn_discrepancy.models import (
    DyRepModel,
    EvolveGCNModel,
    StaticGCNModel,
    TGATModel,
    TGNJodieModel,
)


@pytest.fixture
def dummy_batch():
    u = torch.tensor([0, 1, 2, 0], dtype=torch.long)
    v = torch.tensor([5, 6, 7, 6], dtype=torch.long)
    t = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float)
    c = torch.tensor([0.2, 0.5, 0.8, 0.3], dtype=torch.float)
    return u, v, t, c


@pytest.mark.parametrize(
    "model_cls",
    [TGNJodieModel, TGATModel, DyRepModel, EvolveGCNModel, StaticGCNModel],
)
def test_model_forward_and_backward(model_cls, dummy_batch):
    n_nodes = 10
    u, v, t, c = dummy_batch

    model = model_cls(n_nodes=n_nodes)
    model.train()

    scores = model.score(u, v, t)
    assert scores.shape == (len(u),)

    labels = torch.ones_like(scores)
    loss = F.binary_cross_entropy_with_logits(scores, labels)

    loss.backward()
    # Check that gradients were computed
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad

    # Test update step
    model.update(u, v, t, c)

    # Test reset memory
    model.reset_memory()


def test_tgat_attention_aggregation(dummy_batch):
    u, v, t, c = dummy_batch
    model = TGATModel(n_nodes=10, node_dim=32, time_dim=16, num_neighbors=4)

    # Initially empty buffer
    scores_initial = model.score(u, v, t)
    assert scores_initial.shape == (len(u),)

    # Insert edges into ring buffer
    model.update(u, v, t, c)
    scores_after_history = model.score(u, v, t + 10.0)
    assert scores_after_history.shape == (len(u),)


def test_evolvegcn_snapshot_evolution(dummy_batch):
    u, v, t, c = dummy_batch
    model = EvolveGCNModel(n_nodes=10, node_dim=32, hidden_dim=32)

    initial_tau = model.last_snapshot_tau.item()
    assert initial_tau == -1.0

    # Advance snapshot at t=0
    model.update(u[:2], v[:2], t[:2], c[:2])
    assert model.last_snapshot_tau.item() == 0.0

    # Advance to next snapshot at t=1
    model.update(u[2:], v[2:], t[2:], c[2:])
    assert model.last_snapshot_tau.item() == 1.0
