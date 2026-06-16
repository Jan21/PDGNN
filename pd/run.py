"""Command-line entry point for the primal-dual SAT components.

Two subcommands:

  operator   Run the unparametrized operator (no training) and search over its knobs, reporting the
             mean number of unsatisfied clauses. This is how the operator is used as a hand-designed
             heuristic and how its best margin / step sizes are found.

  spectrum   Train each rung of the parametrization spectrum (template, scalar, diag, mlp) on a
             dataset and report gap and sat-accuracy, reproducing the result that solving appears
             only at the nonlinear rung.

Examples:
  python -m pd.run operator --data data/cnfs/3sat100/test --dim 64 --steps 60 \
      --alpha 0.1 0.3 0.45 --beta 0.15 0.45 --margin -1 0 0.3 --seeds 3
  python -m pd.run spectrum --data data/cnfs/sr40 --epochs 40 --seeds 3

Data: the operator reads DIMACS files directly from a folder; the spectrum reads a processed
SATInMemoryDataset (a folder with train/ and val/ subfolders). Generate data with
data/generate_datasets.sh (see the top-level README).
"""
import os
import sys
import argparse
import itertools

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pd.operator import load_dimacs_batch, run_solver
from pd.spectrum import SpectrumPD


def _device(gpu):
    return f"cuda:{gpu}" if (gpu >= 0 and torch.cuda.is_available()) else "cpu"


# --------------------------------------------------------------------------- operator
def cmd_operator(args):
    dev = _device(args.gpu)
    pos, neg, cmask, sizes, y = load_dimacs_batch(args.data, limit=args.limit, device=dev)
    n_clauses = cmask.sum(dim=1)
    is_sat = (y.cpu().numpy() == 1)
    print(f"operator search on {pos.shape[0]} formulas ({is_sat.sum()} SAT), dim={args.dim}, "
          f"{args.steps} steps, {args.seeds} seeds", flush=True)
    grid = list(itertools.product(args.alpha, args.beta, args.margin))
    print(f"{'alpha':>6} {'beta':>6} {'margin':>7} {'mean_unsat':>11} {'mean_unsat_SAT':>15}", flush=True)
    best = None
    for a, b, m in grid:
        per_seed = []
        for s in range(args.seeds):
            r = run_solver(pos, neg, cmask, sizes, dim=args.dim, alpha=a, beta=b, target_b=m,
                           t_steps=args.steps, momentum=args.momentum, init_noise=args.noise,
                           seed=s)
            per_seed.append(r['final_unsat'])
        unsat = np.mean(per_seed, axis=0)                       # (P,)
        mean_all = float(unsat.mean())
        mean_sat = float(unsat[is_sat].mean()) if is_sat.any() else float('nan')
        print(f"{a:6.3f} {b:6.3f} {m:7.2f} {mean_all:11.2f} {mean_sat:15.2f}", flush=True)
        if best is None or mean_sat < best[0]:
            best = (mean_sat, a, b, m)
    print(f"\nbest (lowest mean unsat on SAT formulas): "
          f"alpha={best[1]} beta={best[2]} margin={best[3]} -> {best[0]:.2f}", flush=True)


# --------------------------------------------------------------------------- spectrum
def cmd_spectrum(args):
    from torch_geometric.loader import DataLoader
    from data.cnf_data import SATInMemoryDataset
    from models.metrics import compute_metrics

    def clause_quad(out, batch):
        from models.losses import compute_unsupervised_loss_quad
        return compute_unsupervised_loss_quad(out, batch, 'var')

    dev = _device(args.gpu)
    fb = ['x_l', 'x_v', 'x_c']
    tr = SATInMemoryDataset(os.path.join(args.data, 'train'))
    va = SATInMemoryDataset(os.path.join(args.data, 'val'))
    tr_dl = DataLoader(tr, batch_size=args.batch, shuffle=True, follow_batch=fb)
    va_dl = DataLoader(va, batch_size=args.batch, follow_batch=fb)
    rungs = args.rungs or list(SpectrumPD.RUNGS)
    print(f"spectrum on {args.data} ({len(tr)} train), rungs={rungs}, {args.epochs}ep, "
          f"{args.seeds} seeds", flush=True)
    print(f"{'rung':10} {'params':>8} {'gap':>8} {'sat_acc':>9}", flush=True)
    for rung in rungs:
        gaps, sats, nparams = [], [], None
        for s in range(args.seeds):
            torch.manual_seed(s)
            model = SpectrumPD(args.dim, rung=rung, n_iters=args.iters).to(dev)
            nparams = sum(p.numel() for p in model.parameters() if p.requires_grad)
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=1e-3) if params else None
            for _ in range(args.epochs if opt else 1):
                if opt:
                    model.train()
                    for batch in tr_dl:
                        batch = batch.to(dev); opt.zero_grad()
                        loss = clause_quad(model(batch, args.iters), batch)
                        loss.backward(); opt.step()
            model.eval(); g, sa = [], []
            with torch.no_grad():
                for batch in va_dl:
                    batch = batch.to(dev)
                    m = compute_metrics(model(batch, args.iters), batch, 'unsupervised_quad', 'var')
                    g.append(m['avg_gap']); sa.append(m['sat_acc'])
            gaps.append(np.mean(g)); sats.append(np.mean(sa))
        print(f"{rung:10} {nparams:8d} {np.mean(gaps):8.2f} {np.mean(sats):9.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    op = sub.add_parser('operator', help='run + parameter-search the unparametrized operator')
    op.add_argument('--data', required=True, help='folder of .dimacs files')
    op.add_argument('--gpu', type=int, default=-1)
    op.add_argument('--limit', type=int, default=150)
    op.add_argument('--dim', type=int, default=64)
    op.add_argument('--steps', type=int, default=60)
    op.add_argument('--seeds', type=int, default=3)
    op.add_argument('--alpha', type=float, nargs='+', default=[0.3])
    op.add_argument('--beta', type=float, nargs='+', default=[0.15])
    op.add_argument('--margin', type=float, nargs='+', default=[0.3], help='dynamics target offset B')
    op.add_argument('--momentum', type=float, default=0.9)
    op.add_argument('--noise', type=float, default=0.8)
    op.set_defaults(func=cmd_operator)

    sp = sub.add_parser('spectrum', help='train the parametrization spectrum rungs')
    sp.add_argument('--data', required=True, help='dataset folder with train/ and val/')
    sp.add_argument('--gpu', type=int, default=0)
    sp.add_argument('--dim', type=int, default=64)
    sp.add_argument('--iters', type=int, default=20)
    sp.add_argument('--epochs', type=int, default=40)
    sp.add_argument('--batch', type=int, default=64)
    sp.add_argument('--seeds', type=int, default=3)
    sp.add_argument('--rungs', nargs='+', default=None,
                    help='subset of: template scalar diag mlp (default: all)')
    sp.set_defaults(func=cmd_spectrum)

    args = ap.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
