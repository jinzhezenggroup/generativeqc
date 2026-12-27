"""Scientific compilers independent of the user-facing GenerativeQC runtime.

The model-agnostic TensorIR, Array API, and shared compiler infrastructure now
live in the standalone ``generative-compiler`` package (``Apache-2.0 WITH
LLVM-exception``). This module installs a lightweight ``MetaPathFinder`` shim
so all existing ``generativeqc_compiler.{tensor,array_api,common}`` imports
resolve transparently to ``generative_compiler.*`` while keeping quantum-
chemistry-specific subpackages (``integral``, ``xc``, ``dft``, ``cc``, ``mp2``,
``method``, ``geometry``, ``periodic``) and QC-local ``common`` data modules
inside GenerativeQC.

Importing this package never loads a native library or probes a GPU.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import types

_DELEGATED_SUBPACKAGES = ("tensor", "array_api")
_LOCAL_COMMON_MODULES = frozenset(
    {"d3_data", "f12_spin", "nonlocal_correlation", "paths", "structure"}
)


class _AliasModuleLoader(importlib.abc.Loader):
    """Load a ``generative_compiler.*`` module and register it under its alias."""

    def __init__(self, target_name: str) -> None:
        self._target_name = target_name

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        target = importlib.import_module(self._target_name)
        sys.modules[spec.name] = target
        return target

    def exec_module(self, module: types.ModuleType) -> None:
        # Target module was already executed by importlib.import_module().
        return None


class _GenerativeCompilerAliasFinder(importlib.abc.MetaPathFinder):
    """Redirect legacy ``generativeqc_compiler.{tensor,array_api,common}`` imports."""

    def find_spec(
        self,
        fullname: str,
        path: object = None,
        target: object = None,
    ) -> importlib.machinery.ModuleSpec | None:
        prefix = "generativeqc_compiler."
        if not fullname.startswith(prefix):
            return None
        rest = fullname[len(prefix) :]
        head, _, tail = rest.partition(".")
        if head in _DELEGATED_SUBPACKAGES:
            target_name = f"generative_compiler.{rest}"
        elif head == "common" and tail:
            first_leaf = tail.split(".", 1)[0]
            if first_leaf in _LOCAL_COMMON_MODULES:
                return None
            target_name = f"generative_compiler.{rest}"
        else:
            return None

        target_spec = importlib.util.find_spec(target_name)
        if target_spec is None:
            return None
        is_pkg = target_spec.submodule_search_locations is not None
        spec = importlib.machinery.ModuleSpec(
            fullname,
            _AliasModuleLoader(target_name),
            origin=target_spec.origin,
            is_package=is_pkg,
        )
        if is_pkg and target_spec.submodule_search_locations is not None:
            spec.submodule_search_locations = list(
                target_spec.submodule_search_locations
            )
        return spec


def _install_alias_finder() -> None:
    for finder in sys.meta_path:
        if isinstance(finder, _GenerativeCompilerAliasFinder):
            return
    sys.meta_path.insert(0, _GenerativeCompilerAliasFinder())


_install_alias_finder()
