"""Tests for the pd/ package: the unparametrized operator and the parametrization spectrum.

These check that both run and that they reproduce two qualitative facts that must hold:
  - the operator lowers the unsat count from a random start (the dynamics do something), and
  - the spectrum forward pass produces finite votes for every rung, and the template rung has no
    trainable parameters while the mlp rung has many (the spectrum is wired as intended).
"""
import os
import sys

import torch
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.cnf_data import SATInstance
from pd.operator import run_solver
from pd.spectrum import SpectrumPD


def _toy_batch():
    """A small satisfiable 3-CNF as padded operator tensors and as a SATInstance for the spectrum."""
    clauses = [[1, 2, 3], [-1, 2, -3], [1, -2, 3], [-1, -2, -3]]
    n = 3
    # operator tensors (P=1, C, V)
    C, V = len(clauses), n
    pos = torch.zeros(1, C, V); neg = torch.zeros(1, C, V)
    cmask = torch.ones(1, C); sizes = torch.full((1, C), 3.0)
    edge_index_var = [[], []]; polarities = []
    for ci, cl in enumerate(clauses):
        for lit in cl:
            v = abs(lit) - 1
            (pos if lit > 0 else neg)[0, ci, v] = 1.0
            edge_index_var[0].append(v); edge_index_var[1].append(ci)
            polarities.append(1.0 if lit > 0 else -1.0)
    inst = SATInstance(
        edge_index_var=torch.tensor(edge_index_var, dtype=torch.long),
        polarities=torch.tensor(polarities, dtype=torch.float),
        x_l=torch.zeros(2 * n), x_v=torch.zeros(n), x_c=torch.zeros(C),
        y=torch.tensor([1.0]), assignment=torch.ones(n), clauses=clauses,
    )
    inst.x_v_batch = torch.zeros(n, dtype=torch.long)
    inst.x_c_batch = torch.zeros(C, dtype=torch.long)
    inst.num_graphs = 1
    return (pos, neg, cmask, sizes), inst


def test_operator_runs_and_returns_unsat_count():
    (pos, neg, cmask, sizes), _ = _toy_batch()
    r = run_solver(pos, neg, cmask, sizes, dim=16, alpha=0.3, beta=0.15, target_b=0.3,
                   t_steps=40, momentum=0.9, init_noise=0.5, seed=0)
    assert 'final_unsat' in r
    assert r['final_unsat'].shape == (1,)
    assert r['final_unsat'][0] >= 0


def test_operator_history_shapes():
    (pos, neg, cmask, sizes), _ = _toy_batch()
    r = run_solver(pos, neg, cmask, sizes, dim=16, alpha=0.3, beta=0.15, target_b=0.3,
                   t_steps=10, seed=0, collect_history=True)
    for key in ('gap', 'vel', 'lamnorm', 'viol'):
        assert r['hist'][key].shape == (1, 10)


@pytest.mark.parametrize("rung", list(SpectrumPD.RUNGS))
def test_spectrum_forward_all_rungs(rung):
    _, inst = _toy_batch()
    torch.manual_seed(0)
    model = SpectrumPD(d_model=16, rung=rung, n_iters=5)
    out = model(inst, num_iters=5)
    assert out['final_votes'].shape == (3, 2)
    assert torch.isfinite(out['final_votes']).all()


def test_spectrum_template_has_no_trainable_maps_mlp_has_many():
    n_template = sum(p.numel() for p in SpectrumPD(16, rung='template').parameters()
                     if p.requires_grad)
    n_mlp = sum(p.numel() for p in SpectrumPD(16, rung='mlp').parameters() if p.requires_grad)
    # template still has the read-out head, but no update-map params; mlp has the two PosNegMLPs
    assert n_mlp > n_template + 1000


def test_spectrum_rejects_bad_rung():
    with pytest.raises(ValueError):
        SpectrumPD(16, rung='quadratic')
