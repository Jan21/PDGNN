"""Tests for models/diagnostics.py.

The central invariant (verified empirically as finding F1 and re-checked here on constructed
formulas): the decoded feasibility residual r_j is positive exactly when clause j is violated by
the rounded assignment. These tests guard that property and the basic shape/behavior of the other
diagnostics, so the promoted code cannot silently regress.
"""
import os
import sys

import torch
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.cnf_data import SATInstance
from models import diagnostics as D


def _instance(num_vars, clauses):
    """Build a single SATInstance from a CNF (list of clauses, DIMACS literal convention)."""
    edge_index_var = [[], []]
    polarities = []
    for ci, clause in enumerate(clauses):
        for lit in clause:
            edge_index_var[0].append(abs(lit) - 1)
            edge_index_var[1].append(ci)
            polarities.append(1.0 if lit > 0 else -1.0)
    return SATInstance(
        edge_index_var=torch.tensor(edge_index_var, dtype=torch.long),
        polarities=torch.tensor(polarities, dtype=torch.float),
        x_l=torch.zeros(2 * num_vars),
        x_v=torch.zeros(num_vars),
        x_c=torch.zeros(len(clauses)),
        y=torch.tensor([1.0]),
        assignment=torch.ones(num_vars),
        clauses=clauses,
    )


def _batch_single(inst):
    """Minimal single-graph batch: add the *_batch index tensors the diagnostics read."""
    inst.x_c_batch = torch.zeros(inst.x_c.size(0), dtype=torch.long)
    inst.x_v_batch = torch.zeros(inst.x_v.size(0), dtype=torch.long)
    inst.num_graphs = 1
    return inst


def _outputs_from_assignment(assignment):
    """Fake model outputs whose decoded probs equal the given +1/-1 assignment exactly.

    final_votes are 2-class logits; softmax(...)[:,1] should give p_i = 1 for x_i=+1, 0 for x_i=-1.
    Use large logits so softmax saturates.
    """
    n = assignment.numel()
    logits = torch.zeros(n, 2)
    logits[assignment > 0, 1] = 20.0       # p(TRUE) ~ 1
    logits[assignment < 0, 0] = 20.0       # p(TRUE) ~ 0
    return {'final_votes': logits}


def _clause_satisfied(clause, assignment):
    """Ground truth: is clause satisfied by the +1/-1 assignment (var i -> assignment[i-1])."""
    for lit in clause:
        val = assignment[abs(lit) - 1].item()
        if (lit > 0 and val > 0) or (lit < 0 and val < 0):
            return True
    return False


@pytest.mark.parametrize("clauses,assignment", [
    # 3-SAT-like clauses, mixed satisfied/violated
    ([[1, 2, 3], [-1, -2, -3], [1, -2, 3]], [1, 1, 1]),
    ([[1, 2, 3], [-1, -2, -3], [1, -2, 3]], [-1, -1, -1]),
    ([[1, -2], [2, 3], [-1, -3]], [1, 1, -1]),
    # unit and binary clauses, different sizes
    ([[1], [-2], [1, 2, 3, 4]], [1, -1, -1, -1]),
])
def test_residual_sign_matches_violation(clauses, assignment):
    """r_j > 0 iff clause j is violated, for every clause and every constructed assignment."""
    a = torch.tensor(assignment, dtype=torch.float)
    inst = _batch_single(_instance(len(a), clauses))
    out = _outputs_from_assignment(a)
    r = D.feasibility_residual(out, inst)
    assert r.shape == (len(clauses),)
    for j, clause in enumerate(clauses):
        violated_truth = not _clause_satisfied(clause, a)
        violated_resid = r[j].item() > 1e-6
        assert violated_resid == violated_truth, (
            f"clause {clause} assign {assignment}: residual {r[j].item():.3f} "
            f"says violated={violated_resid}, truth={violated_truth}")


def test_residual_penalty_zero_on_satisfying_assignment():
    """A fully satisfying assignment has all r_j <= 0, so the hinge penalty is exactly 0."""
    clauses = [[1, 2, 3], [-1, 2, 3], [1, -2, 3]]
    a = torch.tensor([1.0, 1.0, 1.0])      # satisfies all three
    inst = _batch_single(_instance(3, clauses))
    out = _outputs_from_assignment(a)
    assert D.residual_penalty(out, inst, power=2).item() == pytest.approx(0.0, abs=1e-6)


def test_residual_penalty_positive_when_violated():
    clauses = [[1, 2], [-1, -2]]
    a = torch.tensor([1.0, 1.0])           # clause [-1,-2] violated
    inst = _batch_single(_instance(2, clauses))
    out = _outputs_from_assignment(a)
    assert D.residual_penalty(out, inst, power=2).item() > 0.0


def test_velocity_zero_when_unchanged_and_positive_otherwise():
    vb = torch.tensor([0, 0, 0])
    x = torch.randn(3, 8)
    assert D.velocity(x, x, vb).item() == pytest.approx(0.0, abs=1e-6)
    assert D.velocity(x + 1.0, x, vb).item() > 0.0


def test_velocity_trace_first_is_zero():
    vb = torch.tensor([0, 0])
    embeds = [torch.randn(2, 4) for _ in range(5)]
    tr = D.velocity_trace(embeds, vb)
    assert tr.shape == (5,)
    assert tr[0].item() == pytest.approx(0.0, abs=1e-6)


def test_slackness_ratio_detects_multiplier_structure():
    # residual: clauses 0,1 violated; 2,3 satisfied
    residual = torch.tensor([1.0, 0.5, -1.0, -2.0])
    batch = None  # slackness_ratio does not use batch beyond the residual mask
    dual_flat = torch.tensor([1.0, 1.0, 1.0, 1.0])         # no structure -> ratio ~ 1
    dual_struct = torch.tensor([10.0, 10.0, 0.1, 0.1])     # concentrated on violated -> large
    assert D.slackness_ratio(dual_flat, residual, batch) == pytest.approx(1.0, rel=1e-6)
    assert D.slackness_ratio(dual_struct, residual, batch) > 50.0
