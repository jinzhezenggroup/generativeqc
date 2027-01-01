"""Quantum-chemistry Array API modules owned by GenerativeQC.

Model-agnostic Array API tracing lives in ``generative_compiler.array_api``;
top-level attribute lookup delegates there while QC-specific consumers
(``scf``) are owned directly by this package.
"""

from __future__ import annotations

import importlib


def __getattr__(name: str) -> object:
    """Resolve local submodules or forward generic Array API exports."""
    try:
        return importlib.import_module(f"generativeqc_compiler.array_api.{name}")
    except ModuleNotFoundError:
        pass
    mod = importlib.import_module("generative_compiler.array_api")
    try:
        return getattr(mod, name)
    except AttributeError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
