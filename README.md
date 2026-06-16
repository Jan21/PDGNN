# GNN for SAT Approximation — Primal-Dual edition

Graph Neural Network for Boolean Satisfiability (SAT) solving using message passing on variable-clause graphs. Supports multiple update rules (RNN, LSTM, Primal-Dual), graph representations (VCG, LCG), and supervision modes including unsupervised clause-satisfaction losses and curriculum-based SAT/UNSAT classification.

This version extends the project with a **primal-dual** view of the architecture: the network is read as a parametrized primal-dual solver on a linear-inequality encoding of SAT. It adds a feasibility-residual supervision mode, read-only explainability diagnostics, the unparametrized primal-dual operator and its parametrization spectrum as a permanent module, a small test suite, and a self-contained theory note (`paper/gnn_primal_dual.pdf`). The earlier pipeline (data generation, training, evaluation) is unchanged. See **What's new in this version** below.

---

## Based on

This repository builds on the earlier SAT-GNN codebase by David Mojžíšek, *Neural approaches to SAT solving: Design choices and interpretability* (DOI 10.5281/zenodo.18740316). It keeps that pipeline and adds the primal-dual analysis described below.

---

## What's new in this version

- **Primal-dual feasibility-residual supervision** (`train.supervision_mode=unsupervised_quad_residual`).
  Adds the SAT feasibility residual on the decoded assignment as an auxiliary term,
  `L = L_quad + residual_weight · Σ_c [r_c]_+²`, where `r_c > 0` exactly when clause `c` is violated.
  The residual is differentiated through the predicted probabilities. It raises the fraction of
  satisfiable formulas solved at a moderate weight, and reduces to plain `unsupervised_quad` when
  `residual_weight=0` (so existing runs are unaffected). Variable-clause graph only.
- **`models/diagnostics.py`** — read-only explainability instruments: the feasibility residual, the
  per-iteration velocity `‖X_t − X_{t-1}‖` (the fixed-point residual of the iteration as a dynamical
  system), and the complementary-slackness ratio of a dual readout.
- **`pd/`** — the unparametrized primal-dual operator and the parametrization spectrum (fixed template →
  scalar → diagonal → full network) as a permanent module, with a parameter search over step sizes,
  margin, dimension, restarts, and noise.
- **`tests/`** — a pytest suite checking the residual-sign property, loss shapes and gradients, and the
  backward-compatibility of the new supervision mode (`pytest tests/`).
- **`paper/gnn_primal_dual.pdf`** — a concise self-contained derivation and findings note covering the
  primal-dual reading of the architecture, the scalar-exact / vector-lift distinction, linear-probe
  evidence that the unsupervised network builds a readable representation of the solution (and its
  backbone) without ever seeing assignment labels, and how the training loss controls solution diversity
  and attractor concentration. The LaTeX source is `paper/gnn_primal_dual.tex`; rebuild it with
  `latexmk -pdf gnn_primal_dual.tex` (or two `pdflatex` passes). See `paper/README.md` for details.

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Quickstart

The fastest way to try the full workflow — data generation, training, and evaluation with plots:

```bash
bash quickstart.sh
```

This generates SR40 data (30 000 instances, 3–40 variables), trains an RNN with the unsupervised quadratic loss for 300 epochs, then evaluates on SR40 and SR100 test sets and saves test-time scaling plots to `quickstart_output/eval_plots/`.

To get results faster, reduce the epoch count:

```bash
python train.py \
  model.update_type=rnn model.graph_type=var \
  model.use_edge_features=True model.normalize_embeddings=True \
  train.supervision_mode=unsupervised_quad train.lr_schedule=cosine \
  train.num_epochs=50 train.curriculum.enabled=False \
  data.dataset_name=sr40 logging.use_wandb=False \
  hydra.run.dir=quickstart_output
```

To train with the new primal-dual residual supervision (variable-clause graph):

```bash
python train.py \
  model.update_type=primal_dual model.graph_type=var \
  model.use_edge_features=True model.normalize_embeddings=True \
  train.supervision_mode=unsupervised_quad_residual train.residual_weight=0.5 \
  train.num_epochs=100 data.dataset_name=sr40 logging.use_wandb=False
```

---

## Data generation

Three dataset types are provided:

- `sr40` — Selsam-Random SAT/UNSAT pairs, 3–40 variables (training)
- `sr100` — Selsam-Random SAT/UNSAT pairs, 12–100 variables (evaluation)
- `3sat100` — Random 3-SAT at ratio 4.26, 40–100 variables (evaluation)

```bash
# Quick datasets for trying things out (used by quickstart.sh)
bash data/generate_datasets.sh --quick

# Full datasets for complete experiments
bash data/generate_datasets.sh --full
```

Data is written to `data/cnfs/<name>/{train,val,test}/`. Setting `data.dataset_name` in the config resolves the path automatically.

---

## Training

Edit `conf/config.yaml` and run:

```bash
python train.py
```

All config values can also be overridden from the command line using Hydra syntax:

```bash
python train.py train.supervision_mode=unsupervised_quad train.num_epochs=100
```

The config file is extensively commented — it is the primary reference for all available options. Key things to set: `model.update_type`, `model.graph_type`, `train.supervision_mode`, `data.dataset_name`. Curriculum learning is only active when `train.supervision_mode=sat`.

---

## Evaluation

```bash
# Evaluate on a single dataset
python eval.py checkpoint=path/to/last.ckpt

# Evaluate on multiple datasets and produce a gap comparison bar chart
python eval.py checkpoint=path/to/last.ckpt \
  "eval.datasets=[./data/cnfs/sr40,./data/cnfs/sr100,./data/cnfs/3sat100]"

# Test-time scaling: plot how avg gap changes from 1 to 100 message-passing iterations
python eval.py checkpoint=path/to/last.ckpt \
  eval.scaling_analysis=True eval.max_test_iters=100

# Test-time resampling: run N forward passes per formula, keep best assignment
python eval.py checkpoint=path/to/last.ckpt train.num_test_samples=5
```

The model architecture is restored automatically from the checkpoint. Plots are saved to `eval.plots_dir` (default `./eval_plots`).

---

## Primal-dual operator and diagnostics

```bash
# unparametrized primal-dual operator + template→network spectrum, with a parameter search
python -m pd.run --help
```

`models/diagnostics.py` exposes the feasibility residual, velocity, and slackness ratio for use in
`eval.py` or in analysis scripts. The derivation behind these objects is in `paper/gnn_primal_dual.pdf`.

---

## Legal and ethical aspects

- License: CC BY 4.0
- Conditions of use: https://creativecommons.org/licenses/by/4.0/

---

## Acknowledgments

This work was supported by the CEDMO 2.0 NPO project.

---

*Development assisted by Claude (Anthropic).*
