"""Primal-dual SAT solver components.

The unparametrized operator that the trainable GNN is a parametrization of, and the parametrization
spectrum from that fixed template to the full network. See paper/gnn_primal_dual.pdf and pd/README.md.
"""
from pd.operator import load_dimacs_batch, run_solver
from pd.spectrum import SpectrumPD, PosNegMLP

__all__ = ["load_dimacs_batch", "run_solver", "SpectrumPD", "PosNegMLP"]
