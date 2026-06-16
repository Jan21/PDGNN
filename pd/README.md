# `pd` — the primal-dual SAT operator and parametrization spectrum

This package holds the two primal-dual objects the project is built around. They are independent of
the trained GNN and need no checkpoint, so they can be run on any generated dataset. The derivation
is in `paper/gnn_primal_dual.pdf`.

## Contents

- `operator.py` — the **unparametrized vector primal-dual operator** (Operator 1). The hand-designed
  iteration with no learned weights, plus a DIMACS batch loader. This is the iteration that the
  trained GNN is a parametrization of. It exposes per-iteration diagnostics (gap, velocity, dual
  norm) so its dynamics can be studied. Its three usability knobs are the step sizes `(alpha, beta)`,
  `momentum`, and an annealed initialization `noise`; restarts come from running multiple seeds.
- `spectrum.py` — the **parametrization spectrum** `SpectrumPD`, one iteration skeleton with a `rung`
  dial: `template` (fixed, no parameters, equals Operator 1), `scalar` (learnable step sizes),
  `diag` (learnable per-dimension gains), `mlp` (the full GNN update). Only the maps change between
  rungs, the dynamics are identical, which isolates the effect of parametrization.
- `run.py` — the command-line entry point (`python -m pd.run ...`).

## Usage

Generate data first (see the top-level README), then:

```bash
# Parameter search over the unparametrized operator (no training). Reports mean unsatisfied
# clauses; lower is better. Shows that the best margin is far from the scalar theory value -1.
python -m pd.run operator --data data/cnfs/3sat100/test --dim 64 --steps 60 \
    --alpha 0.1 0.3 0.45 --beta 0.15 0.45 --margin -1 0 0.3 --seeds 3

# Train each rung of the spectrum and report gap and sat-accuracy. Reproduces the result that
# solving appears only at the nonlinear (mlp) rung.
python -m pd.run spectrum --data data/cnfs/sr40 --epochs 40 --seeds 3
```

`operator` reads DIMACS files directly from a folder. `spectrum` reads a processed
`SATInMemoryDataset` (a folder with `train/` and `val/` subfolders).

## As a library

```python
from pd import load_dimacs_batch, run_solver, SpectrumPD

pos, neg, cmask, sizes, y = load_dimacs_batch("data/cnfs/3sat100/test", device="cpu")
res = run_solver(pos, neg, cmask, sizes, dim=64, alpha=0.3, beta=0.15, target_b=0.3,
                 t_steps=60, momentum=0.9, init_noise=0.8, collect_history=True)
# res["final_unsat"] -> (P,);  res["hist"]["vel"] -> (P, T) velocity trace

model = SpectrumPD(d_model=64, rung="mlp", n_iters=20)   # rung in {template, scalar, diag, mlp}
```

Tests for this package are in `tests/test_pd.py`.
