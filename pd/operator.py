"""The unparametrized vector primal-dual SAT operator (Operator 1).

This is the hand-designed iteration that the trainable GNN is a parametrization of. It runs with
no learned weights, so it isolates what the primal-dual template does on its own, before training.
See paper/gnn_primal_dual.pdf, Section 3 (scalar scheme) and Section 4 (the lift this implements).

Dynamics, lifted to dimension d, per iteration t, batched over P problems:

    lit_sum = A+ X - A- X                              # variable-to-clause aggregation, (P, C, d)
    Lambda  = relu(Lambda + beta * (B - lit_sum))      # dual ascent, projected to R^+
    grad    = A+^T Lambda - A- Lambda                  # clause-to-variable aggregation, (P, V, d)
    X       = normalize_row(X + alpha * grad + momentum term + noise)

Rounding to a Boolean assignment is x = sign(sum_d X). A clause is violated exactly when its
feasibility residual r_j = (2 - |c_j|) - (A+ x - A- x)_j is positive (verified, finding F1). The
unsat count uses this exact offset b_true = 2 - |c_j|, which differs from the dynamics target B
(B is a free knob that shifts the operator's fixed points; see the best-B-vs-dimension study).

The operator supports the three knobs that make the bare iteration usable: a step-size pair
(alpha, beta), momentum, and an annealed initialization noise (restarts come from re-running with
different seeds, exposed by run_operator over multiple seeds).
"""
import os
import glob

import numpy as np
import torch


def load_dimacs_batch(folder, limit=None, device='cpu'):
    """Load DIMACS files in a folder into padded (P, C, V) positive/negative incidence tensors.

    Formulas have different sizes, so we pad to the batch maximum and keep a clause mask. Returns
    (pos, neg, cmask, sizes, y): incidence (P,C,V), clause mask (P,C), clause sizes (P,C), and the
    SAT label (P,) parsed from the filename tag 'sat=1' / 'sat=0' when present.
    """
    files = sorted(glob.glob(os.path.join(folder, "*.dimacs")))
    if limit:
        files = files[:limit]
    insts = [_parse(f) for f in files]
    if not insts:
        raise FileNotFoundError(f"no .dimacs files in {folder}")
    V = max(nv for nv, _, _ in insts)
    C = max(len(cl) for _, cl, _ in insts)
    P = len(insts)
    pos = torch.zeros(P, C, V)
    neg = torch.zeros(P, C, V)
    cmask = torch.zeros(P, C)
    sizes = torch.zeros(P, C)
    y = torch.zeros(P)
    for p, (nv, clauses, is_sat) in enumerate(insts):
        y[p] = 1.0 if is_sat else 0.0
        for ci, cl in enumerate(clauses):
            cmask[p, ci] = 1.0
            sizes[p, ci] = len(cl)
            for lit in cl:
                v = abs(lit) - 1
                (pos if lit > 0 else neg)[p, ci, v] = 1.0
    return (pos.to(device), neg.to(device), cmask.to(device), sizes.to(device), y.to(device))


def _parse(filename):
    nv, clauses, is_sat = 0, [], None
    base = os.path.basename(filename)
    if "sat=1" in base:
        is_sat = True
    elif "sat=0" in base:
        is_sat = False
    with open(filename) as fh:
        for line in fh:
            t = line.strip().split()
            if not t:
                continue
            if t[0] == 'p':
                nv = int(t[2])
            elif t[0] not in ('c', 'p'):
                clauses.append([int(x) for x in t[:-1]])
    return nv, clauses, is_sat


@torch.no_grad()
def run_solver(pos, neg, cmask, sizes, dim, alpha, beta, target_b, t_steps,
               momentum=0.0, init_noise=0.0, noise_decay=0.97, seed=0,
               collect_history=False, true_offset=True):
    """Run the operator on a batch and return the final unsat count per problem.

    With collect_history=True also returns per-iteration arrays (P, T) for the gap (unsatisfied
    clauses), the velocity ||X_t - X_{t-1}|| (the fixed-point residual), the mean dual norm, and the
    soft feasibility violation. The unsat count always uses the exact offset b_true = 2 - |c_j|;
    target_b only drives the dynamics.
    """
    device = pos.device
    P, C, V = pos.shape
    g = torch.Generator(device=device).manual_seed(seed)
    pos_T, neg_T = pos.transpose(1, 2), neg.transpose(1, 2)

    X = torch.randn(P, V, dim, device=device, generator=g)
    X = X / (X.norm(dim=2, keepdim=True) + 1e-8)
    Lambda = torch.zeros(P, C, dim, device=device)
    velocity = torch.zeros_like(X)
    noise = init_noise

    b_true = (2.0 - sizes)
    hist = {'gap': [], 'vel': [], 'lamnorm': [], 'viol': []} if collect_history else None

    for _ in range(t_steps):
        lit_sum = torch.bmm(pos, X) - torch.bmm(neg, X)
        Lambda = torch.relu(Lambda + beta * (target_b - lit_sum))
        Lambda = Lambda * cmask.unsqueeze(2)
        grad = torch.bmm(pos_T, Lambda) - torch.bmm(neg_T, Lambda)
        X_prev = X
        velocity = momentum * velocity + alpha * grad
        X = X + velocity + (torch.randn(P, V, dim, device=device, generator=g) * noise)
        X = X / (X.norm(dim=2, keepdim=True) + 1e-8)
        noise *= noise_decay

        if collect_history:
            x_disc = X.sum(dim=2).sign(); x_disc[x_disc == 0] = 1.0
            val = torch.bmm(pos, x_disc.unsqueeze(2)).squeeze(2) - \
                torch.bmm(neg, x_disc.unsqueeze(2)).squeeze(2)
            offs = b_true if true_offset else target_b
            unsat = (((offs - val) > 1e-6) * cmask).sum(dim=1)
            vel = (X - X_prev).pow(2).sum(dim=(1, 2)).sqrt()
            lamn = (Lambda.norm(dim=2) * cmask).sum(dim=1) / cmask.sum(dim=1).clamp(min=1)
            soft = (((offs - val).clamp(min=0)) * cmask).sum(dim=1) / cmask.sum(dim=1).clamp(min=1)
            hist['gap'].append(unsat.cpu().numpy())
            hist['vel'].append(vel.cpu().numpy())
            hist['lamnorm'].append(lamn.cpu().numpy())
            hist['viol'].append(soft.cpu().numpy())

    x_disc = X.sum(dim=2).sign(); x_disc[x_disc == 0] = 1.0
    val = torch.bmm(pos, x_disc.unsqueeze(2)).squeeze(2) - torch.bmm(neg, x_disc.unsqueeze(2)).squeeze(2)
    unsat = (((b_true - val) > 1e-6) * cmask).sum(dim=1)
    out = {'final_unsat': unsat.cpu().numpy()}
    if collect_history:
        out['hist'] = {k: np.array(v).T for k, v in hist.items()}
    return out
