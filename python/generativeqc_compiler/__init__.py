"""Scientific compilers independent of the user-facing GenerativeQC runtime.

The model-agnostic TensorIR, Array API, and shared compiler infrastructure now
live in the standalone ``generative-compiler`` package (``Apache-2.0 WITH
LLVM-exception``). This module installs lightweight ``MetaPathFinder`` shims so:

1. Under ``python -S`` / ``python -I -S`` (no ``site-packages`` on ``sys.path``),
   only the pure-Python ``generative_compiler`` package tree is resolved from
   ``sysconfig`` without exposing runtime dependencies such as ``numpy`` or
   ``scipy`` on ``sys.path``.
2. All existing ``generativeqc_compiler.{tensor,array_api,common}`` imports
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
import os
import sys
import sysconfig
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import types
    from collections.abc import Sequence

_LOCAL_SUBPACKAGE_MODULES: dict[str, frozenset[str]] = {
    "common": frozenset(
        {"d3_data", "f12_spin", "nonlocal_correlation", "paths", "structure"}
    ),
    "tensor": frozenset(
        {"df_coulomb", "df_coulomb_metric", "scf", "scf_cuda", "structured_scf"}
    ),
    "array_api": frozenset({"scf"}),
}


def _discover_pure_compiler_roots() -> tuple[str, ...]:
    """Locate pure-Python ``generative_compiler`` roots without importing ``site``.

    Under ``python -S`` / ``python -I -S``, CPython does not execute ``site.py``
    and therefore does not apply ``pyvenv.cfg`` to ``sys.prefix``; ``sys.executable``
    still points inside the virtual environment (e.g. ``.venv/bin/python``), so we
    probe both ``sys.executable``'s prefix and ``sys.prefix`` / ``VIRTUAL_ENV``.
    """
    roots: list[str] = []
    seen: set[str] = set()
    seen_sites: set[str] = set()

    def _add(parent: Path) -> None:
        if (parent / "generative_compiler" / "__init__.py").is_file():
            s = str(parent)
            if s not in seen:
                seen.add(s)
                roots.append(s)

    def _scan_site(base: Path) -> None:
        key = str(base)
        if key in seen_sites or not base.is_dir():
            return
        seen_sites.add(key)
        _add(base)
        for pth in sorted(base.glob("*generative*compiler*.pth")):
            try:
                for raw in pth.read_text(encoding="utf-8").splitlines():
                    line = raw.strip()
                    if line and not line.startswith(("#", "import ")):
                        _add(Path(line))
            except OSError:
                continue

    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    prefixes: list[Path] = []
    if sys.executable:
        # Preserve symlink path (do NOT resolve) so `.venv/bin/python` maps to `.venv`.
        prefixes.append(Path(sys.executable).parent.parent)
    for raw_pref in (
        os.environ.get("VIRTUAL_ENV"),
        sys.prefix,
        sys.exec_prefix,
        sys.base_prefix,
    ):
        if raw_pref:
            prefixes.append(Path(raw_pref))
    prefixes.append(Path(__file__).resolve().parents[2] / ".venv")

    for pref in prefixes:
        if not pref.is_dir():
            continue
        for key in ("purelib", "platlib"):
            try:
                p_str = sysconfig.get_path(
                    key, vars={"base": str(pref), "platbase": str(pref)}
                )
            except KeyError:
                p_str = None
            if p_str:
                _scan_site(Path(p_str))
        for rel in (
            Path("lib") / py_ver / "site-packages",
            Path("lib64") / py_ver / "site-packages",
            Path("Lib") / "site-packages",
        ):
            _scan_site(pref / rel)
        # Pure-Python `generative_compiler` is Python-minor-version agnostic; also
        # probe `.venv/lib/python*/site-packages` when bare `cmake` invokes system python3.
        for libdir_name in ("lib", "lib64"):
            libdir = pref / libdir_name
            if libdir.is_dir():
                for cand in sorted(libdir.glob("python*/site-packages")):
                    _scan_site(cand)

    for key in ("purelib", "platlib"):
        base_str = sysconfig.get_path(key)
        if base_str:
            _scan_site(Path(base_str))
    return tuple(roots)


class _IsolatedGenerativeCompilerFinder(importlib.abc.MetaPathFinder):
    """Resolve ``generative_compiler`` under ``python -S`` without adding site-packages to ``sys.path``."""

    def __init__(self) -> None:
        self._roots: tuple[str, ...] | None = None

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != "generative_compiler" and not fullname.startswith(
            "generative_compiler."
        ):
            return None
        # Only step in when standard PathFinder did not find it (e.g., python -S).
        if importlib.machinery.PathFinder.find_spec(fullname, path, target) is not None:
            return None
        if self._roots is None:
            self._roots = _discover_pure_compiler_roots()
        if not self._roots:
            return None
        search_path = list(path) if path is not None else list(self._roots)
        return importlib.machinery.PathFinder.find_spec(fullname, search_path, target)


class _AliasModuleLoader(importlib.abc.Loader):
    """Load a ``generative_compiler.*`` module and register it under its alias."""

    def __init__(self, target_name: str) -> None:
        self._target_name = target_name
        self._orig_name: str | None = None
        self._orig_spec: importlib.machinery.ModuleSpec | None = None

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        target = importlib.import_module(self._target_name)
        self._orig_name = target.__name__
        self._orig_spec = target.__spec__
        sys.modules[spec.name] = target
        return target

    def exec_module(self, module: types.ModuleType) -> None:
        # Target module was already executed by importlib.import_module(); restore
        # its canonical __name__ / __spec__ after importlib's _init_module_attrs().
        if self._orig_name is not None:
            module.__name__ = self._orig_name
        if self._orig_spec is not None:
            module.__spec__ = self._orig_spec


class _GenerativeCompilerAliasFinder(importlib.abc.MetaPathFinder):
    """Redirect legacy ``generativeqc_compiler.{tensor,array_api,common}`` imports."""

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        prefix = "generativeqc_compiler."
        if not fullname.startswith(prefix):
            return None
        rest = fullname[len(prefix) :]
        head, _, tail = rest.partition(".")
        if head in _LOCAL_SUBPACKAGE_MODULES:
            if not tail:
                return None
            first_leaf = tail.split(".", 1)[0]
            if first_leaf in _LOCAL_SUBPACKAGE_MODULES[head]:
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
    if not any(isinstance(f, _IsolatedGenerativeCompilerFinder) for f in sys.meta_path):
        sys.meta_path.append(_IsolatedGenerativeCompilerFinder())
    if not any(isinstance(f, _GenerativeCompilerAliasFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _GenerativeCompilerAliasFinder())


def __getattr__(name: str) -> object:
    """Resolve compiler subpackages (`tensor`, `array_api`) lazily."""
    if name in ("tensor", "array_api"):
        return importlib.import_module(f"generativeqc_compiler.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_install_alias_finder()
