"""Locate compiler inputs consistently in a checkout and an installed wheel.

Native templates and audited expression provenance remain owned by src/, upstream/, and
manifests/. Packaging copies those inputs into wheel assets; there is no second
editable source tree. Reference fixtures and reproduction scripts intentionally
require a checkout and are not installation-time dependencies.
"""

import os
import threading
from pathlib import Path

from generative_compiler.common.provenance import file_hash

PACKAGE = Path(__file__).resolve().parents[1]
_ORIGINAL_PACKAGE = PACKAGE
LAYOUT_VERSION = 3

_ORIGINAL_FILE_HASH = file_hash
_VALID_FAMILIES = frozenset({"common", "integral", "tensor", "xc", "dft", "method"})
_CACHE_LOCK = threading.RLock()
# Process-local stat-validated caches avoid repeating directory walks and
# SHA-256 reads for unchanged compiler files during multi-hundred-profile
# code generation, while immediately invalidating on any filesystem edit.
_FILE_HASH_CACHE: dict[Path, tuple[tuple[int, int, int, int, int], str]] = {}
_FAMILY_TREE_CACHE: dict[
    tuple[Path, str],
    tuple[
        tuple[tuple[str, int, int, int, int], ...],
        tuple[tuple[str, Path], ...],
    ],
] = {}


def _stat_signature(path: Path) -> tuple[int, int, int, int, int]:
    """Return a stat tuple that changes on writes, truncates, and replacements."""
    st = os.stat(path)
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def cached_file_hash(path: Path) -> str:
    """Hash a file, reusing the process-local digest when its stat matches.

    If ``file_hash`` has been monkeypatched in tests, bypass the cache so test
    hooks observe every call directly.
    """
    if file_hash is not _ORIGINAL_FILE_HASH:
        return file_hash(path)
    signature = _stat_signature(path)
    with _CACHE_LOCK:
        cached = _FILE_HASH_CACHE.get(path)
        if cached is not None and cached[0] == signature:
            return cached[1]
    digest = file_hash(path)
    # Only cache when the file metadata stayed stable across the read.
    if _stat_signature(path) == signature:
        with _CACHE_LOCK:
            _FILE_HASH_CACHE[path] = (signature, digest)
    return digest


def _family_entries(family: str) -> tuple[tuple[str, Path], ...]:
    """Enumerate sorted (logical_name, path) entries under one compiler family."""
    import generative_compiler

    gc_package = Path(generative_compiler.__file__).resolve().parent
    cache_key = (PACKAGE, family)
    with _CACHE_LOCK:
        cached = _FAMILY_TREE_CACHE.get(cache_key)
    if cached is not None:
        dir_signatures, entries = cached
        try:
            if all(
                (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns)
                == (dev, ino, mtime_ns, ctime_ns)
                for dir_path, dev, ino, mtime_ns, ctime_ns in dir_signatures
                for st in (os.stat(dir_path),)
            ):
                return entries
        except OSError:
            pass

    roots: list[tuple[Path, str]] = []
    if family == "tensor":
        for layer in ("tensor", "ir", "ad", "opt", "low_ir", "backends"):
            layer_dir = gc_package / layer
            if layer_dir.is_dir():
                roots.append((layer_dir, f"python/generative_compiler/{layer}"))
        if (PACKAGE / "tensor").is_dir():
            roots.append((PACKAGE / "tensor", "python/generativeqc_compiler/tensor"))
    elif family == "array_api":
        roots.append((gc_package / family, f"python/generative_compiler/{family}"))
    elif family == "common":
        if PACKAGE == _ORIGINAL_PACKAGE:
            roots.append((gc_package / "common", "python/generative_compiler/common"))
        if (PACKAGE / "common").is_dir():
            roots.append((PACKAGE / "common", "python/generativeqc_compiler/common"))
    else:
        roots.append((PACKAGE / family, f"python/generativeqc_compiler/{family}"))

    dir_signatures_list: list[tuple[str, int, int, int, int]] = []
    entries_list: list[tuple[str, Path]] = []
    stack: list[tuple[Path, str]] = list(roots)
    while stack:
        current, logical_prefix = stack.pop()
        st = os.stat(current)
        dir_signatures_list.append(
            (str(current), st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns)
        )
        with os.scandir(current) as it:
            for entry in it:
                name = entry.name
                entry_path = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    if name == "__pycache__":
                        continue
                    stack.append((entry_path, f"{logical_prefix}/{name}"))
                elif name.endswith((".py", ".json")) and entry.is_file():
                    entries_list.append((f"{logical_prefix}/{name}", entry_path))

    dir_signatures_list.sort()
    entries_list.sort(key=lambda item: item[0])
    result = (tuple(dir_signatures_list), tuple(entries_list))
    with _CACHE_LOCK:
        _FAMILY_TREE_CACHE[cache_key] = result
    return result[1]


def source_root() -> Path:
    """Return this compiler's checkout, rejecting unrelated working directories."""
    root = PACKAGE.parents[1]
    if (
        not (root / "CMakeLists.txt").is_file()
        or (root / "python/generativeqc_compiler").resolve() != PACKAGE
    ):
        raise ValueError("this operation needs a GenerativeQC source checkout")
    return root


def asset_path(relative: str) -> Path:
    """Find an owned native/provenance input using its repository-relative name."""
    name = Path(relative)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("compiler assets require a relative path without '..'")
    try:
        path = source_root() / name
    except ValueError:
        path = PACKAGE / "assets" / name
    if not path.exists():
        raise FileNotFoundError(f"missing compiler input: {relative}")
    return path


def source_hashes(*families: str, assets: tuple[str, ...] = ()) -> dict[str, str]:
    """Hash actual inputs under stable logical names in both installation modes.

    Layout version 2 deliberately invalidates pre-migration compiler caches.
    No absolute paths, bytecode, timestamps or compatibility shims enter this
    inventory. Source edits still invalidate it, including nested leaf modules.
    """
    entries: dict[str, Path] = {
        "python/generativeqc_compiler/__init__.py": PACKAGE / "__init__.py"
    }
    for family in families:
        if family not in _VALID_FAMILIES:
            raise ValueError(f"unknown compiler subsystem: {family}")
        for logical_name, path in _family_entries(family):
            entries[logical_name] = path
    return {
        **{
            logical_name: cached_file_hash(entries[logical_name])
            for logical_name in sorted(entries)
        },
        **{name: cached_file_hash(asset_path(name)) for name in sorted(assets)},
    }
