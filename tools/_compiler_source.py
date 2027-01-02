"""Resolve paths for compiler modules extracted into ``generative-compiler``.

GenerativeQC's standalone scientific compiler (``ir``, ``ad``, ``opt``,
``low_ir``, ``backends``, ``tensor``, ``array_api``, and generic ``common``
modules) now lives in the external ``generative-compiler`` package. Several
repository governance scripts, AOT source-identity hashes, and validation
ledgers still refer to those modules by their logical
``python/generativeqc_compiler/...`` paths. This helper checks the local
checkout first (preserving synthetic ``tmp_path`` test trees and QC-owned
modules such as ``python/generativeqc_compiler/tensor/scf.py``), falls back to
the installed ``generative_compiler`` package, and automatically follows thin
``tensor/*.py`` compatibility shims to their canonical defining source files.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

_EXTRACTED_PREFIX = "python/generativeqc_compiler/"
_EXTRACTED_TOPLEVEL = frozenset(
    {
        "tensor",
        "array_api",
        "common",
        "ir",
        "ad",
        "opt",
        "low_ir",
        "backends",
        "mlip",
        "torch_fx",
        "jax_jaxpr",
        "pt2_export",
        "tf_graphdef",
    }
)
# Canonical layered subpackages inside ``generative_compiler`` that hold modules
# previously located directly under ``generative_compiler/tensor/``.
_CANONICAL_TENSOR_LAYERS = ("ir", "ad", "opt", "low_ir", "backends")


def compiler_package_root() -> Path | None:
    """Locate the installed ``generative_compiler`` package directory, if any."""
    spec = importlib.util.find_spec("generative_compiler")
    if spec is None:
        py_root = str(Path(__file__).resolve().parents[1] / "python")
        if py_root not in sys.path:
            sys.path.insert(0, py_root)
        try:
            import generativeqc_compiler  # noqa: F401
        except (ImportError, OSError):
            return None
        spec = importlib.util.find_spec("generative_compiler")
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations))).resolve()


def _resolve_module_file(pkg_root: Path, dotted: str) -> Path | None:
    """Map a ``generative_compiler.*`` module name to its source file."""
    parts = dotted.split(".")
    if not parts or parts[0] != "generative_compiler":
        return None
    rel = pkg_root.joinpath(*parts[1:])
    for cand in (rel.with_suffix(".py"), rel / "__init__.py"):
        if cand.is_file() and cand.resolve().is_relative_to(pkg_root):
            return cand.resolve()
    return None


def _resolve_relative_module(
    file_path: Path, pkg_root: Path, level: int, module: str | None
) -> str | None:
    """Resolve a relative import inside ``pkg_root`` to a dotted module name."""
    try:
        rel_parts = file_path.resolve().relative_to(pkg_root).parts
    except ValueError:
        return None
    pkg_parts = ("generative_compiler", *rel_parts[:-1])
    up = level - 1
    if up < 0 or up >= len(pkg_parts):
        return None
    base = pkg_parts[: len(pkg_parts) - up]
    if module:
        return ".".join((*base, module))
    return ".".join(base)


def _follow_compiler_shim(path: Path, pkg_root: Path, max_hops: int = 4) -> Path:
    """Follow thin ``generative_compiler`` re-export / ``sys.modules`` shims.

    A file is treated as a thin compatibility shim when it defines no local
    classes or functions (other than dunder helpers like ``__getattr__`` /
    ``__dir__``) and forwards either via ``sys.modules[__name__] = ...`` or via
    a single canonical ``generative_compiler.{ir,ad,opt,low_ir,backends}.*``
    import.
    """
    cur = path.resolve()
    for _ in range(max_hops):
        if not cur.is_file() or not cur.is_relative_to(pkg_root):
            return cur
        try:
            tree = ast.parse(cur.read_text(encoding="utf-8"), filename=str(cur))
        except (OSError, SyntaxError):
            return cur
        has_real_def = any(
            isinstance(node, ast.ClassDef)
            or (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not (node.name.startswith("__") and node.name.endswith("__"))
            )
            for node in tree.body
        )
        if has_real_def:
            return cur

        target_modules: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    mod = _resolve_relative_module(
                        cur, pkg_root, node.level, node.module
                    )
                else:
                    mod = node.module
                if mod and mod.startswith("generative_compiler."):
                    # Also handle ``from ..backends.cuda import cuda_plan as _canonical``.
                    sub = mod.split(".", 2)[1]
                    if sub in _CANONICAL_TENSOR_LAYERS:
                        child_hits: list[str] = []
                        for alias in node.names:
                            if alias.name != "*":
                                child = f"{mod}.{alias.name}"
                                if _resolve_module_file(pkg_root, child) is not None:
                                    child_hits.append(child)
                        if child_hits:
                            target_modules.extend(child_hits)
                        elif _resolve_module_file(pkg_root, mod) is not None:
                            target_modules.append(mod)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("generative_compiler."):
                        sub = alias.name.split(".", 2)[1]
                        if (
                            sub in _CANONICAL_TENSOR_LAYERS
                            and _resolve_module_file(pkg_root, alias.name) is not None
                        ):
                            target_modules.append(alias.name)
            elif isinstance(node, ast.Assign):
                # Support ``importlib.import_module("generative_compiler.backends.cuda.foo")``.
                if (
                    isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Attribute)
                    and node.value.func.attr == "import_module"
                    and node.value.args
                    and isinstance(node.value.args[0], ast.Constant)
                    and isinstance(node.value.args[0].value, str)
                ):
                    mod = node.value.args[0].value
                    if mod.startswith("generative_compiler."):
                        sub = mod.split(".", 2)[1]
                        if (
                            sub in _CANONICAL_TENSOR_LAYERS
                            and _resolve_module_file(pkg_root, mod) is not None
                        ):
                            target_modules.append(mod)

        unique_targets = list(dict.fromkeys(target_modules))
        if len(unique_targets) != 1:
            return cur
        nxt = _resolve_module_file(pkg_root, unique_targets[0])
        if nxt is None or nxt == cur:
            return cur
        cur = nxt
    return cur


def resolve_compiler_source(
    root: Path,
    relative: str | Path,
    *,
    allow_installed: bool = True,
    follow_shims: bool = True,
) -> Path:
    """Resolve a repository-relative path, falling back to ``generative_compiler``.

    When ``follow_shims=True`` (default), thin compatibility shims inside the
    installed ``generative_compiler`` package (e.g., ``tensor/cuda_plan.py``)
    automatically resolve to their canonical implementation file (e.g.,
    ``backends/cuda/cuda_plan.py``).
    """
    rel_path = Path(relative)
    candidate = root / rel_path
    if candidate.is_file() or not allow_installed:
        return candidate
    if candidate.is_dir() and any(candidate.glob("*.py")):
        return candidate
    posix = rel_path.as_posix()
    if not posix.startswith(_EXTRACTED_PREFIX):
        return candidate
    rest = posix[len(_EXTRACTED_PREFIX) :]
    head = rest.split("/", 1)[0]
    if head not in _EXTRACTED_TOPLEVEL:
        return candidate
    pkg_root = compiler_package_root()
    if pkg_root is None:
        return candidate
    resolved = pkg_root / rest
    if not resolved.exists():
        return candidate
    if follow_shims and resolved.is_file():
        return _follow_compiler_shim(resolved, pkg_root)
    return resolved


def iter_compiler_sources(
    root: Path,
    folder: str,
    pattern: str = "*.py",
    *,
    allow_installed: bool = True,
) -> list[tuple[str, Path]]:
    """Return ``(logical_relative_path, resolved_path)`` pairs for a directory.

    For ``python/generativeqc_compiler/tensor``, merges both QC-owned local
    modules and all canonical layered modules in ``generative_compiler``
    (``tensor``, ``ir``, ``ad``, ``opt``, ``low_ir``, ``backends``), following
    compatibility shims and deduplicating by resolved path so provenance hashes
    always reflect real implementations.
    """
    prefix = Path(folder).as_posix().rstrip("/")
    seen_real: set[Path] = set()
    entries: list[tuple[str, Path]] = []

    def _add_tree(
        base_dir: Path, logical_prefix: str, *, pkg_root: Path | None
    ) -> None:
        if not base_dir.is_dir():
            return
        for path in sorted(base_dir.glob(pattern)):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            real = (
                _follow_compiler_shim(path, pkg_root)
                if pkg_root is not None
                else path.resolve()
            )
            if real in seen_real:
                continue
            seen_real.add(real)
            entries.append(
                (f"{logical_prefix}/{path.relative_to(base_dir).as_posix()}", real)
            )

    local_dir = root / Path(folder)
    if local_dir.is_dir():
        _add_tree(local_dir, prefix, pkg_root=None)

    if not allow_installed or not prefix.startswith(_EXTRACTED_PREFIX):
        return sorted(entries, key=lambda item: item[0])

    rest = prefix[len(_EXTRACTED_PREFIX) :]
    head = rest.split("/", 1)[0]
    if head not in _EXTRACTED_TOPLEVEL:
        return sorted(entries, key=lambda item: item[0])

    pkg_root = compiler_package_root()
    if pkg_root is None:
        return sorted(entries, key=lambda item: item[0])

    # Walk ``pkg_root / rest`` first (following shims to their real canonical
    # defining files) so established logical keys like
    # ``python/generativeqc_compiler/tensor/interpreter.py`` stay stable while
    # hashing the real implementation, then add any remaining canonical files
    # under ``ir``, ``ad``, ``opt``, ``low_ir``, and ``backends``.
    _add_tree(pkg_root / rest, prefix, pkg_root=pkg_root)

    if rest == "tensor":
        for layer in _CANONICAL_TENSOR_LAYERS:
            layer_dir = pkg_root / layer
            if not layer_dir.is_dir():
                continue
            for path in sorted(layer_dir.rglob(pattern)):
                if not path.is_file() or "__pycache__" in path.parts:
                    continue
                real = path.resolve()
                if real in seen_real:
                    continue
                seen_real.add(real)
                rel = path.relative_to(pkg_root).as_posix()
                entries.append((f"{_EXTRACTED_PREFIX}{rel}", real))

    return sorted(entries, key=lambda item: item[0])
