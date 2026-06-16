"""Tests for the unsupervised_quad_residual supervision mode (the promoted F5 loss).

Guards two properties that must hold for the core change to be safe:
  1. residual_weight=0 reproduces plain unsupervised_quad exactly (backward compatibility),
  2. the residual term is differentiable through the predicted probabilities (it actually trains
     the primal, which is the point of the F5 result).
"""
import os
import sys

import torch
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from torch_geometric.loader import DataLoader
from data.cnf_data import SATInMemoryDataset
from models.losses import (
    compute_unsupervised_loss_quad,
    compute_unsupervised_loss_quad_residual,
)
from models.model import GNN_SAT

DATA = os.path.join(os.path.dirname(__file__), "..", "experiments", "pd_supervision", "data", "sr40", "val")


@pytest.fixture(scope="module")
def batch():
    if not os.path.isdir(os.path.join(DATA, "processed")) and not os.listdir(DATA):
        pytest.skip("SR40 val data not available")
    ds = SATInMemoryDataset(DATA)
    dl = DataLoader(ds[:8], batch_size=8, follow_batch=["x_l", "x_v", "x_c"])
    return next(iter(dl))


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GNN_SAT(d_model=64, update_type="primal_dual", graph_type="var",
                   use_edge_features=True, normalize_embeddings=True)


def test_residual_weight_zero_equals_plain_quad(model, batch):
    torch.manual_seed(1)
    out = model(batch, 20)
    a = compute_unsupervised_loss_quad_residual(out, batch, "var", residual_weight=0.0)
    b = compute_unsupervised_loss_quad(out, batch, "var")
    assert abs(a.item() - b.item()) < 1e-6


def test_residual_term_adds_nonnegative_penalty(model, batch):
    torch.manual_seed(1)
    out = model(batch, 20)
    base = compute_unsupervised_loss_quad(out, batch, "var")
    withres = compute_unsupervised_loss_quad_residual(out, batch, "var", residual_weight=0.5)
    assert withres.item() >= base.item() - 1e-6      # [r]_+^2 >= 0


def test_residual_gradient_flows_to_predictions(model, batch):
    model.zero_grad()
    out = model(batch, 20)
    loss = compute_unsupervised_loss_quad_residual(out, batch, "var", residual_weight=1.0)
    loss.backward()
    total = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    assert total > 0.0


def test_residual_requires_var_graph(model, batch):
    out = model(batch, 20)
    with pytest.raises(ValueError):
        compute_unsupervised_loss_quad_residual(out, batch, "lit", residual_weight=0.5)
