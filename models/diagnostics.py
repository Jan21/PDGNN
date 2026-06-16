"""Primal-dual diagnostics for the variable-clause SAT GNN.

These are the explainability instruments used to study how the network solves SAT, viewed
through the primal-dual template (see paper/gnn_primal_dual.pdf). They are read-only: they
measure a forward pass, they do not change training. All operate on the variable-clause graph
(graph_type='var'), which is the representation the primal-dual derivation applies to.

Three quantities, each defined on the model's own outputs:

  feasibility_residual(outputs, batch)
      Per-clause signed residual r_j = (2 - |c_j|) - (A^+ x - A^- x)_j on the DECODED scalar
      x_i = 2 p_i - 1, where p_i = P(x_i = TRUE) is read from the assignment head. r_j > 0 holds
      exactly when clause j is violated under the rounded assignment. This is the one quantity that
      connects the optimization view to the network; the residual is meaningful on the decoded
      scalar, NOT on raw embeddings (a row of A^+ X sums unit vectors, which is not a satisfaction
      measure). Used as the auxiliary supervision signal and as a per-clause violation diagnostic.

  velocity(embeds_t, embeds_prev, var_batch)
      Per-formula fixed-point residual ||X_t - X_{t-1}|| of the variable embeddings between two
      iterations. This is the rounding-independent internal convergence signal of the iteration as
      a dynamical system: the unparametrized operator holds a nonzero velocity plateau, the trained
      network contracts toward zero.

  slackness_ratio(dual, residual, batch)
      Mean dual magnitude on violated clauses divided by mean dual magnitude on satisfied clauses.
      A value near 1 means the dual carries no multiplier structure; a large value means the dual
      concentrates on violated/tight clauses, which is complementary-slackness behavior.

These functions are vectorized with index_add_ and contain no Python clause loop.
"""
import torch


def _var_probs(outputs):
    """p_i = P(x_i = TRUE) in [0, 1], per variable (var graph)."""
    return outputs['final_votes'].softmax(dim=1)[:, 1]


def _signed_incidence_sum(p, batch):
    """Per-clause S_j = sum_{i in c_j^+} x_i - sum_{i in c_j^-} x_i with x = 2p - 1, and sizes |c_j|.

    Uses edge_index_var (var->clause) and polarities (+1/-1) exactly as stored by the data module.
    Returns (S, sizes), each [m].
    """
    x = 2.0 * p - 1.0
    ei = batch.edge_index_var          # [2, E] rows: (var_idx, clause_idx)
    pol = batch.polarities             # [E] in {+1, -1}
    m = batch.x_c.size(0)
    device = p.device

    contrib = pol * x[ei[0]]           # +x for positive literal, -x for negative literal
    S = torch.zeros(m, device=device)
    S.index_add_(0, ei[1], contrib)

    sizes = torch.zeros(m, device=device)
    sizes.index_add_(0, ei[1], torch.ones_like(pol))
    return S, sizes


def feasibility_residual(outputs, batch):
    """Per-clause decoded feasibility residual r_j. r_j > 0 <=> clause j violated. Returns [m]."""
    p = _var_probs(outputs)
    S, sizes = _signed_incidence_sum(p, batch)
    return (2.0 - sizes) - S


def residual_penalty(outputs, batch, power=2):
    """Per-formula penalty sum_j [r_j]_+^power, averaged over formulas. Scalar tensor.

    This is the primal-dual feasibility penalty used as the auxiliary supervision term. The gradient
    flows through the predicted probabilities p_i. power=1 is the hinge penalty, power=2 is smoother.
    """
    r = feasibility_residual(outputs, batch).clamp(min=0.0)
    if power != 1:
        r = r ** power
    out = torch.zeros(batch.num_graphs, device=r.device)
    out.index_add_(0, batch.x_c_batch, r)
    return out.mean()


@torch.no_grad()
def velocity(embeds_t, embeds_prev, var_batch):
    """Per-formula ||X_t - X_{t-1}|| of variable embeddings. Returns [num_formulas].

    embeds_t, embeds_prev are [N_var, d]; var_batch is [N_var] formula index per variable.
    """
    num = int(var_batch.max().item()) + 1 if var_batch.numel() else 0
    dv = (embeds_t - embeds_prev).pow(2).sum(dim=1)        # [N_var]
    acc = torch.zeros(num, device=embeds_t.device); acc.index_add_(0, var_batch, dv)
    cnt = torch.zeros(num, device=embeds_t.device); cnt.index_add_(0, var_batch, torch.ones_like(dv))
    return (acc / cnt.clamp(min=1)).sqrt()


@torch.no_grad()
def velocity_trace(all_embeds, var_batch):
    """Mean-over-formulas velocity at each iteration, given the per-iteration embedding list.

    all_embeds is the list returned by GNN_SAT(..., collect_all_votes=True)['all_embeds'].
    Returns a 1-D tensor of length len(all_embeds) (the first entry is 0, no previous state).
    """
    T = len(all_embeds)
    out = torch.zeros(T)
    for t in range(1, T):
        out[t] = velocity(all_embeds[t], all_embeds[t - 1], var_batch).mean()
    return out


@torch.no_grad()
def slackness_ratio(dual, residual, batch, eps=1e-9):
    """Mean dual on violated clauses / mean dual on satisfied clauses.

    dual is a per-clause nonnegative magnitude [m] (e.g. a read-only dual head output, or the mean
    over dims of the clause embedding). residual is feasibility_residual(...) [m]. A value near 1
    means no multiplier structure; large means complementary-slackness behavior. Returns a float.
    """
    viol = residual > 1e-6
    dv = dual[viol]
    ds = dual[~viol]
    a = dv.mean().item() if dv.numel() else float('nan')
    b = ds.mean().item() if ds.numel() else float('nan')
    return a / b if (b is not None and b > eps) else float('nan')


@torch.no_grad()
def dual_from_clause_embeds(outputs, reduce='mean_relu'):
    """Reduce the model's d-dimensional clause embedding to a per-clause nonnegative scalar.

    The primal_dual clause state lives in R^+ (ReLU) and is d-dimensional. For slackness analysis we
    reduce it to a scalar. reduce='mean_relu' takes the mean of the clamped-positive entries. Returns
    [m] or None if no clause embedding was collected.
    """
    c = outputs.get('final_clause_embeds', None)
    if c is None:
        return None
    if reduce == 'mean_relu':
        return c.clamp(min=0).mean(dim=1)
    raise ValueError(f"unknown reduce '{reduce}'")
