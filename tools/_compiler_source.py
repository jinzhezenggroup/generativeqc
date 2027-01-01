"""Resolve paths for compiler modules extracted into ``generative-compiler``.

GenerativeQC's standalone scientific compiler (``tensor``, ``array_api``, and
generic ``common`` modules) now lives in the external ``generative-compiler``
package. Several repository governance scripts, AOT source-identity hashes, and
validation ledgers still refer to those modules by their logical
``python/generativeqc_compiler/...`` paths. This helper checks the local
checkout first (preserving synthetic ``tmp_path`` test trees) and falls back to
the installed ``generative_compiler`` package when auditing the real checkout.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_EXTRACTED_PREFIX = "python/generativeqc_compiler/"
_EXTRACTED_TOPLEVEL = frozenset({"tensor", "array_api", "common"})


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


def resolve_compiler_source(
    root: Path,
    relative: str | Path,
    *,
    allow_installed: bool = True,
) -> Path:
    """Resolve a repository-relative path, falling back to ``generative_compiler``."""
    rel_path = Path(relative)
    candidate = root / rel_path
    if candidate.exists() or not allow_installed:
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
    return resolved if resolved.exists() else candidate


def iter_compiler_sources(
    root: Path,
    folder: str,
    pattern: str = "*.py",
    *,
    allow_installed: bool = True,
) -> list[tuple[str, Path]]:
    """Return ``(logical_relative_path, resolved_path)`` pairs for a directory.

    When an extracted subpackage (``tensor``, ``array_api``, ``common``) has
    both local QC-owned modules in the checkout and generic modules in the
    installed ``generative_compiler`` package, merge both trees with local
    checkout files taking precedence.
    """
    prefix = Path(folder).as_posix().rstrip("/")
    entries: dict[str, Path] = {}
    if allow_installed and prefix.startswith(_EXTRACTED_PREFIX):
        rest = prefix[len(_EXTRACTED_PREFIX) :]
        head = rest.split("/", 1)[0]
        if head in _EXTRACTED_TOPLEVEL:
            pkg_root = compiler_package_root()
            if pkg_root is not None:
                installed_dir = pkg_root / rest
                if installed_dir.is_dir():
                    for path in sorted(installed_dir.glob(pattern)):
                        rel = f"{prefix}/{path.relative_to(installed_dir).as_posix()}"
                        entries[rel] = path
    local_dir = root / Path(folder)
    if local_dir.is_dir():
        for path in sorted(local_dir.glob(pattern)):
            rel = f"{prefix}/{path.relative_to(local_dir).as_posix()}"
            entries[rel] = path
    return sorted(entries.items())
