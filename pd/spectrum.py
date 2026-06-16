"""The parametrization spectrum from the fixed primal-dual template to the full GNN.

One skeleton with a 'rung' dial, so the comparison is controlled: the dynamics are identical and
only the maps change. This is the object behind the spectrum result (paper Table 1, finding F12):
solving appears only at the nonlinear rung, the linear and diagonal rungs that preserve the
primal-dual structure never solve.

Shared dynamics per iteration t (variable-clause graph, polarity-split aggregation, matching the
trained GNN's primal_dual update):

    msg_C = aggregate_{V->C}( f_vc(X) ), signed by polarity     # to clauses (dual side)
    Lambda = relu(Lambda + beta * msg_C + b)                    # dual update, R^+, no normalization
    msg_V = aggregate_{C->V}( f_cv(Lambda) ), signed by polarity # to variables (primal side)
    X = Norm(tanh(X + alpha * msg_V))                           # primal update, unit sphere

Rungs (what f_vc, f_cv, b are):
  'template' : identity maps, fixed scalar alpha, beta, zero bias. No parameters. This is Operator 1.
  'scalar'   : alpha, beta, b are learnable scalars. Still linear. A preconditioned primal-dual step.
  'diag'     : f_vc, f_cv are learnable per-dimension diagonal gains; b learnable. Linear, no mixing.
  'mlp'      : f_vc, f_cv are 2-layer MLPs (positive/negative split); b learnable. This is the GNN.

Messages to a clause sum +f(X_i) for positive literals and -f(X_i) for negative ones (and
symmetrically clause-to-variable), matching the A+ - A- structure, via index_add_ on edges.
"""
import torch
import torch.nn as nn


class PosNegMLP(nn.Module):
    """Polarity-split 2-layer MLP: separate maps for positive and negative literal edges."""

    def __init__(self, d):
        super().__init__()
        self.pos = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.neg = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))

    def forward(self, x, pol_pos_mask):
        return torch.where(pol_pos_mask, self.pos(x), self.neg(x))


class SpectrumPD(nn.Module):
    """The primal-dual iteration at a chosen rung of the parametrization spectrum.

    rung in {'template', 'scalar', 'diag', 'mlp'}. The forward pass runs the shared dynamics for
    num_iters steps on a variable-clause batch (data.edge_index_var, data.polarities, data.x_v,
    data.x_c, data.x_v_batch) and returns assignment logits and the final embeddings.
    """

    RUNGS = ('template', 'scalar', 'diag', 'mlp')

    def __init__(self, d_model, rung='mlp', n_iters=20):
        super().__init__()
        if rung not in self.RUNGS:
            raise ValueError(f"rung must be one of {self.RUNGS}, got '{rung}'")
        self.d = d_model
        self.rung = rung
        self.n_iters = n_iters
        self.assignment_output = nn.Linear(d_model, 2)
        if rung == 'template':
            self.alpha, self.beta = 1.0, 1.0
            self.register_buffer('b', torch.zeros(d_model))
        elif rung == 'scalar':
            self.alpha = nn.Parameter(torch.tensor(1.0))
            self.beta = nn.Parameter(torch.tensor(1.0))
            self.b = nn.Parameter(torch.zeros(d_model))
        elif rung == 'diag':
            self.g_vc = nn.Parameter(torch.ones(d_model))
            self.g_cv = nn.Parameter(torch.ones(d_model))
            self.alpha, self.beta = 1.0, 1.0
            self.b = nn.Parameter(torch.zeros(d_model))
        else:  # mlp
            self.f_vc = PosNegMLP(d_model)
            self.f_cv = PosNegMLP(d_model)
            self.alpha, self.beta = 1.0, 1.0
            self.b = nn.Parameter(torch.zeros(d_model))

    def _map_vc(self, x, pol_mask):
        if self.rung in ('template', 'scalar'):
            return x
        if self.rung == 'diag':
            return x * self.g_vc
        return self.f_vc(x, pol_mask)

    def _map_cv(self, lam, pol_mask):
        if self.rung in ('template', 'scalar'):
            return lam
        if self.rung == 'diag':
            return lam * self.g_cv
        return self.f_cv(lam, pol_mask)

    def forward(self, data, num_iters=None, collect=False):
        T = num_iters or self.n_iters
        dev = data.x_v.device
        n_v, n_c = data.x_v.size(0), data.x_c.size(0)
        ei = data.edge_index_var                         # [2, E] (var_idx, clause_idx)
        pol = data.polarities                            # [E] +1/-1
        pos_mask_e = (pol > 0).unsqueeze(1)              # [E, 1]
        X = torch.rand(n_v, self.d, device=dev); X = X / X.norm(dim=1, keepdim=True).clamp(min=1e-8)
        Lam = torch.rand(n_c, self.d, device=dev)
        embeds = [] if collect else None
        votes = [] if collect else None

        for _ in range(T):
            fsrc = self._map_vc(X[ei[0]], pos_mask_e)
            msg_c = torch.zeros(n_c, self.d, device=dev)
            msg_c.index_add_(0, ei[1], pol.unsqueeze(1) * fsrc)
            Lam = torch.relu(Lam + self.beta * msg_c + self.b)
            fcsrc = self._map_cv(Lam[ei[1]], pos_mask_e)
            msg_v = torch.zeros(n_v, self.d, device=dev)
            msg_v.index_add_(0, ei[0], pol.unsqueeze(1) * fcsrc)
            X = torch.tanh(X + self.alpha * msg_v)
            X = X / X.norm(dim=1, keepdim=True).clamp(min=1e-8)
            if collect:
                embeds.append(X.clone()); votes.append(self.assignment_output(X))

        out = {'final_votes': self.assignment_output(X), 'final_embeds': X,
               'final_clause_embeds': Lam, 'var_batch': data.x_v_batch}
        if collect:
            out['all_embeds'] = embeds; out['all_votes'] = votes
        return out
