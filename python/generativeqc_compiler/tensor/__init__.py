"""Quantum-chemistry TensorIR modules owned by GenerativeQC.

Model-agnostic TensorIR modules live in ``generative_compiler.tensor``; top-level
attribute lookup delegates there for compatibility with legacy
``from generativeqc_compiler.tensor import ...`` imports while local QC modules
(``scf``, ``scf_cuda``, ``structured_scf``, ``df_coulomb``, ``df_coulomb_metric``)
are owned directly by this package.
"""

from __future__ import annotations

import importlib


def __getattr__(name: str) -> object:
    """Resolve local submodules or forward generic TensorIR exports."""
    try:
        return importlib.import_module(f"generativeqc_compiler.tensor.{name}")
    except ModuleNotFoundError:
        pass
    mod = importlib.import_module("generative_compiler.tensor")
    try:
        return getattr(mod, name)
    except AttributeError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
