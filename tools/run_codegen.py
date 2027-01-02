"""Run a source generator and emit its repository-local Python dependencies.

When ``--cache-dir`` or ``GENERATIVEQC_AOT_SOURCE_CACHE`` is provided (and
``--no-cache`` is not set), generators whose inputs and outputs are fully
observed and build-path independent are replayed from a strict content-addressed
cache: every recorded dependency file and every cached output blob is SHA-256
verified before reuse.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import runpy
import secrets
import shutil
import sys
from pathlib import Path
from typing import Any

CACHE_SCHEMA_VERSION = 2
# Independent verification/manifest generators must always execute live rather
# than replaying from the generic run_codegen cache.
_UNCACHED_GENERATOR_NAMES = frozenset(
    {
        "write_stationary_aot_reference.py",
        "write_stationary_aot_manifest.py",
    }
)
_SYSTEM_READ_PREFIXES = (
    "/usr/lib",
    "/usr/lib64",
    "/lib",
    "/lib64",
    "/usr/share",
    "/etc",
    "/proc",
    "/dev",
    "/sys",
)


def _source_path(module: object) -> Path | None:
    """Return a module's source path when it was loaded from a file."""

    spec = getattr(module, "__spec__", None)
    origin = getattr(spec, "origin", None) or getattr(module, "__file__", None)
    if not origin or origin in {"built-in", "frozen"}:
        return None
    path = Path(origin)
    if path.suffix in {".pyc", ".pyo"}:
        try:
            path = Path(importlib.util.source_from_cache(str(path)))
        except ValueError:
            return None
    return path


def _compiler_package_root() -> Path | None:
    """Locate the installed ``generative_compiler`` package directory, if loaded."""
    mod = sys.modules.get("generative_compiler")
    if mod is not None:
        src = _source_path(mod)
        if src is not None:
            return src.resolve().parent
    spec = importlib.util.find_spec("generative_compiler")
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations))).resolve()


def _is_tracked_root(resolved: Path, roots: tuple[Path, ...]) -> bool:
    for root in roots:
        try:
            resolved.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def _local_python_dependencies(source_root: Path) -> list[Path]:
    """Collect Python modules actually loaded from the checkout or ``generative_compiler``."""

    root = source_root.resolve()
    gc_root = _compiler_package_root()
    tracked_roots: tuple[Path, ...] = (
        (root, gc_root) if gc_root is not None and gc_root != root else (root,)
    )
    dependencies: set[Path] = set()
    for module in tuple(sys.modules.values()):
        source = _source_path(module)
        if source is None:
            continue
        try:
            resolved = source.resolve()
        except OSError:
            continue
        if not _is_tracked_root(resolved, tracked_roots):
            continue
        if resolved.suffix == ".py" and resolved.is_file():
            dependencies.add(resolved)
        module_dict = getattr(module, "__dict__", None)
        extras = (
            module_dict.get("__codegen_data_dependencies__")
            if isinstance(module_dict, dict)
            else None
        )
        if isinstance(extras, (list, tuple, set, frozenset)):
            for extra in extras:
                try:
                    extra_resolved = Path(extra).resolve()
                except (OSError, TypeError):
                    continue
                if (
                    _is_tracked_root(extra_resolved, tracked_roots)
                    and extra_resolved.is_file()
                ):
                    dependencies.add(extra_resolved)
    return sorted(dependencies)


def _escape_depfile_path(path: Path) -> str:
    """Escape one Make/Ninja depfile token."""

    text_value = path.as_posix()
    return (
        text_value.replace("$", "$$")
        .replace("#", r"\#")
        .replace(" ", r"\ ")
        .replace(":", r"\:")
    )


def _write_depfile(path: Path, targets: list[Path], dependencies: list[Path]) -> None:
    """Atomically publish dependencies after successful generation."""

    path.parent.mkdir(parents=True, exist_ok=True)
    target_text = " ".join(_escape_depfile_path(item) for item in targets)
    dependency_text = " ".join(_escape_depfile_path(item) for item in dependencies)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    temporary.write_text(f"{target_text}: {dependency_text}\n", encoding="utf-8")
    temporary.replace(path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_under(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _is_bytecode_path(path: Path) -> bool:
    return path.suffix in {".pyc", ".pyo"} or "__pycache__" in path.parts


def _target_root_for(targets: list[Path]) -> Path:
    parents = [str(target.parent) for target in targets]
    return Path(os.path.commonpath(parents))


def _normalize_token(
    token: str,
    *,
    source_root: Path,
    target_root: Path,
    target_index: dict[str, int],
) -> str:
    """Normalize build- and checkout-directory prefixes for cross-build cache keys."""

    if "=" in token and token.startswith("-"):
        prefix, value = token.split("=", 1)
        normalized = _normalize_token(
            value,
            source_root=source_root,
            target_root=target_root,
            target_index=target_index,
        )
        return f"{prefix}={normalized}"
    if token in target_index:
        return f"<TARGET:{target_index[token]}>"
    try:
        candidate = Path(token)
        if candidate.is_absolute():
            resolved = candidate.resolve()
            resolved_str = str(resolved)
            if resolved_str in target_index:
                return f"<TARGET:{target_index[resolved_str]}>"
            if (
                target_root != source_root
                and str(target_root) not in {"/", "/tmp"}
                and _is_under(resolved, target_root)
            ):
                rel = resolved.relative_to(target_root).as_posix()
                return "<TARGET_ROOT>" if rel == "." else f"<TARGET_ROOT>/{rel}"
            if _is_under(resolved, source_root):
                rel = resolved.relative_to(source_root).as_posix()
                return "<SOURCE_ROOT>" if rel == "." else f"<SOURCE_ROOT>/{rel}"
    except OSError:
        pass
    return token


def _compute_slot_key(
    generator: Path,
    generator_args: list[str],
    targets: list[Path],
    source_root: Path,
) -> tuple[str, Path] | None:
    """Return a canonical slot key and target root, or None if outside source_root."""

    if not _is_under(generator, source_root):
        return None
    resolved_targets = [target.resolve() for target in targets]
    target_root = _target_root_for(resolved_targets)
    target_index: dict[str, int] = {}
    for index, (raw, resolved) in enumerate(
        zip(targets, resolved_targets, strict=True)
    ):
        target_index[str(raw)] = index
        target_index[str(resolved)] = index
    normalized_args = [
        _normalize_token(
            arg,
            source_root=source_root,
            target_root=target_root,
            target_index=target_index,
        )
        for arg in generator_args
    ]
    target_names = [
        target.relative_to(target_root).as_posix() for target in resolved_targets
    ]
    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "generator": generator.relative_to(source_root).as_posix(),
        "args": normalized_args,
        "targets": target_names,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), target_root


def _chmod_public(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def _ensure_cache_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    _chmod_public(path, 0o755)


def _write_target_atomically(
    destination: Path, source_blob: Path, expected_sha: str
) -> None:
    """Materialize a cached blob at destination without bumping mtime if unchanged."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        try:
            if _sha256_file(destination) == expected_sha:
                return
        except OSError:
            pass
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    )
    try:
        shutil.copyfile(source_blob, temporary)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _try_restore_from_cache(
    cache_root: Path,
    slot_key: str,
    targets: list[Path],
    source_root: Path,
) -> list[Path] | None:
    """Restore targets from cache only after full SHA-256 verification of all inputs."""

    manifest_path = (
        cache_root / "run_codegen_v1" / "slots" / slot_key[:2] / f"{slot_key}.json"
    )
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema_version") != CACHE_SCHEMA_VERSION
            or manifest.get("slot_key") != slot_key
            or manifest.get("target_count") != len(targets)
        ):
            return None
        repo_deps = manifest.get("repo_dependencies")
        ext_deps = manifest.get("external_dependencies")
        depfile_rel = manifest.get("depfile_dependencies")
        outputs = manifest.get("outputs")
        if not (
            isinstance(repo_deps, list)
            and isinstance(ext_deps, list)
            and isinstance(depfile_rel, list)
            and isinstance(outputs, list)
            and len(outputs) == len(targets)
        ):
            return None

        # Verify every observed repo-local dependency file by exact SHA-256.
        for entry in repo_deps:
            rel_path = entry["path"]
            expected = entry["sha256"]
            candidate = (source_root / rel_path).resolve()
            if not _is_under(candidate, source_root) or not candidate.is_file():
                return None
            if _sha256_file(candidate) != expected:
                return None

        # Verify every observed external input file by exact SHA-256.
        for entry in ext_deps:
            candidate = Path(entry["path"])
            if not candidate.is_file() or _sha256_file(candidate) != entry["sha256"]:
                return None

        # Verify all cached output blobs before touching any destination file.
        blobs_root = cache_root / "run_codegen_v1" / "blobs"
        verified_blobs: list[tuple[Path, str]] = []
        for entry in outputs:
            digest = entry["sha256"]
            if not isinstance(digest, str) or len(digest) != 64:
                return None
            blob = blobs_root / digest[:2] / digest
            if not blob.is_file() or _sha256_file(blob) != digest:
                return None
            verified_blobs.append((blob, digest))

        depfile_paths: list[Path] = []
        for rel_path in depfile_rel:
            candidate = (source_root / rel_path).resolve()
            if not _is_under(candidate, source_root) or not candidate.is_file():
                return None
            depfile_paths.append(candidate)
        ext_depfile = manifest.get("external_depfile_dependencies", [])
        if not isinstance(ext_depfile, list):
            return None
        for ext_path in ext_depfile:
            candidate = Path(ext_path)
            if not candidate.is_file():
                return None
            depfile_paths.append(candidate)

        for target, (blob, digest) in zip(targets, verified_blobs, strict=True):
            _write_target_atomically(target, blob, digest)
        return sorted(depfile_paths)
    except (OSError, KeyError, TypeError, ValueError):
        return None


def _is_system_or_runtime_path(path: Path) -> bool:
    text = str(path)
    if any(
        text == prefix or text.startswith(prefix + "/")
        for prefix in _SYSTEM_READ_PREFIXES
    ):
        return True
    for env_prefix in (sys.prefix, sys.base_prefix, sys.exec_prefix):
        if env_prefix and _is_under(path, Path(env_prefix).resolve()):
            return True
    return False


def _save_to_cache(
    *,
    cache_root: Path,
    slot_key: str,
    target_root: Path,
    targets: list[Path],
    source_root: Path,
    depfile_dependencies: list[Path],
    read_paths: set[Path],
    written_paths: set[Path],
    spawned_subprocess: bool,
    ignored_write_roots: list[Path],
) -> None:
    """Publish verified, build-path-independent outputs atomically to the cache."""

    if spawned_subprocess:
        return
    resolved_targets = [target.resolve() for target in targets]
    if any(not target.is_file() for target in resolved_targets):
        return
    target_set = set(resolved_targets)

    # Refuse to cache if the generator left behind unlisted files outside
    # known cache/bytecode locations.
    for path in written_paths:
        if path in target_set or _is_bytecode_path(path) or not path.exists():
            continue
        if any(_is_under(path, root) for root in ignored_write_roots):
            continue
        return

    # Verify generated files do not embed absolute build- or source-dir paths
    # that would break portability across build directories.
    forbidden_markers: list[bytes] = []
    if str(target_root) not in {"/", "/tmp"} and target_root != source_root:
        forbidden_markers.append(str(target_root).encode("utf-8"))
    if str(source_root) not in {"/", "/tmp"}:
        forbidden_markers.append(str(source_root).encode("utf-8"))

    output_records: list[dict[str, Any]] = []
    blobs_to_write: list[tuple[Path, str]] = []
    for target in resolved_targets:
        raw = target.read_bytes()
        if any(marker in raw for marker in forbidden_markers):
            return
        digest = hashlib.sha256(raw).hexdigest()
        output_records.append({"sha256": digest, "size": len(raw)})
        blobs_to_write.append((target, digest))

    repo_dep_paths: set[Path] = set()
    ext_dep_paths: set[Path] = set()
    repo_depfile_paths: list[Path] = []
    ext_depfile_paths: list[Path] = []
    for dep in sorted(depfile_dependencies):
        if _is_under(dep, source_root):
            repo_dep_paths.add(dep)
            repo_depfile_paths.append(dep)
        elif dep.is_file():
            ext_dep_paths.add(dep)
            ext_depfile_paths.append(dep)
    for path in read_paths:
        if _is_bytecode_path(path) or path in target_set:
            continue
        if any(_is_under(path, root) for root in ignored_write_roots):
            # Refuse to double-cache a generator that read from an external
            # semantic cache (which may skip opening full repository inputs).
            return
        if not path.is_file():
            continue
        if _is_under(path, source_root):
            repo_dep_paths.add(path)
        elif target_root != source_root and _is_under(path, target_root):
            # Refuse to cache generators consuming pre-existing build-tree
            # artifacts (e.g., compiled libraries or CMake-generated lists).
            return
        elif not _is_system_or_runtime_path(path):
            ext_dep_paths.add(path)

    repo_records = [
        {"path": dep.relative_to(source_root).as_posix(), "sha256": _sha256_file(dep)}
        for dep in sorted(repo_dep_paths)
    ]
    ext_records = [
        {"path": str(dep), "sha256": _sha256_file(dep)} for dep in sorted(ext_dep_paths)
    ]
    manifest = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "slot_key": slot_key,
        "target_count": len(targets),
        "repo_dependencies": repo_records,
        "external_dependencies": ext_records,
        "depfile_dependencies": [
            dep.relative_to(source_root).as_posix() for dep in repo_depfile_paths
        ],
        "external_depfile_dependencies": [str(dep) for dep in ext_depfile_paths],
        "outputs": output_records,
    }

    try:
        base = cache_root / "run_codegen_v1"
        blobs_root = base / "blobs"
        slots_root = base / "slots" / slot_key[:2]
        _ensure_cache_dir(cache_root)
        _ensure_cache_dir(base)
        _ensure_cache_dir(blobs_root)
        _ensure_cache_dir(base / "slots")
        _ensure_cache_dir(slots_root)

        for target, digest in blobs_to_write:
            bucket = blobs_root / digest[:2]
            _ensure_cache_dir(bucket)
            blob_path = bucket / digest
            if not blob_path.is_file():
                tmp_blob = (
                    bucket / f".{digest}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
                )
                try:
                    shutil.copyfile(target, tmp_blob)
                    _chmod_public(tmp_blob, 0o644)
                    tmp_blob.replace(blob_path)
                except OSError:
                    tmp_blob.unlink(missing_ok=True)
                    raise

        manifest_path = slots_root / f"{slot_key}.json"
        tmp_manifest = (
            slots_root / f".{slot_key}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
        )
        try:
            tmp_manifest.write_text(
                json.dumps(manifest, sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )
            _chmod_public(tmp_manifest, 0o644)
            tmp_manifest.replace(manifest_path)
        except OSError:
            tmp_manifest.unlink(missing_ok=True)
            raise
    except OSError:
        # Cache publication is strictly best-effort; never fail a build on cache I/O.
        return


def _run_generator(generator: Path, arguments: list[str]) -> None:
    """Execute a generator with normal script argv/import-path semantics."""

    old_argv = sys.argv
    old_path = sys.path.copy()
    sys.argv = [str(generator), *arguments]
    sys.path[0] = str(generator.parent.resolve())
    try:
        try:
            runpy.run_path(str(generator), run_name="__main__")
        except SystemExit as error:
            if error.code not in (None, 0):
                raise
    finally:
        sys.argv = old_argv
        sys.path[:] = old_path


def _resolve_cache_root(cli_value: Path | None) -> Path | None:
    if cli_value is not None:
        return cli_value.resolve()
    env_value = os.environ.get("GENERATIVEQC_AOT_SOURCE_CACHE", "").strip()
    if not env_value:
        return None
    return Path(env_value).resolve()


def _has_child_source_cache_arg(generator_args: list[str]) -> bool:
    return any(
        arg == "--source-cache" or arg.startswith("--source-cache=")
        for arg in generator_args
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--depfile", type=Path, required=True)
    parser.add_argument("--target", action="append", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--no-cache", action="store_true", default=False)
    parser.add_argument("generator", type=Path)
    parser.add_argument("generator_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    source_root = args.source_root.resolve()
    generator = args.generator.resolve()
    cache_disabled = (
        args.no_cache
        or generator.name in _UNCACHED_GENERATOR_NAMES
        or _has_child_source_cache_arg(args.generator_args)
    )
    cache_root = None if cache_disabled else _resolve_cache_root(args.cache_dir)
    slot_info = (
        _compute_slot_key(generator, args.generator_args, args.target, source_root)
        if cache_root is not None
        else None
    )

    if cache_root is not None and slot_info is not None:
        slot_key, _ = slot_info
        cached_deps = _try_restore_from_cache(
            cache_root, slot_key, args.target, source_root
        )
        if cached_deps is not None:
            _write_depfile(args.depfile, args.target, cached_deps)
            return

    read_paths: set[Path] = set()
    written_paths: set[Path] = set()
    audit_state = {"active": False, "spawned": False}

    if cache_root is not None and slot_info is not None:

        def _audit_hook(event: str, event_args: tuple[Any, ...]) -> None:
            if not audit_state["active"]:
                return
            if event in {
                "subprocess.Popen",
                "os.system",
                "os.posix_spawn",
                "os.fork",
            }:
                audit_state["spawned"] = True
                return
            if event != "open" or len(event_args) < 3:
                return
            raw_path, mode, flags = event_args[0], event_args[1], event_args[2]
            if isinstance(raw_path, int) or raw_path is None:
                return
            try:
                resolved = Path(os.fsdecode(raw_path)).resolve()
            except (TypeError, OSError):
                return
            is_write = (isinstance(mode, str) and any(ch in mode for ch in "wax+")) or (
                isinstance(flags, int)
                and bool(
                    flags
                    & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
                )
            )
            if is_write:
                written_paths.add(resolved)
            else:
                read_paths.add(resolved)

        sys.addaudithook(_audit_hook)
        audit_state["active"] = True

    try:
        _run_generator(generator, args.generator_args)
    finally:
        audit_state["active"] = False

    dependencies = _local_python_dependencies(source_root)
    if cache_root is not None and slot_info is not None:
        slot_key, target_root = slot_info
        ignored_write_roots = [cache_root]
        stationary_cache = os.environ.get(
            "GENERATIVEQC_STATIONARY_AOT_SOURCE_CACHE", ""
        ).strip()
        if stationary_cache:
            ignored_write_roots.append(Path(stationary_cache).resolve())
        for idx, arg in enumerate(args.generator_args):
            if arg == "--source-cache" and idx + 1 < len(args.generator_args):
                ignored_write_roots.append(Path(args.generator_args[idx + 1]).resolve())
            elif arg.startswith("--source-cache="):
                ignored_write_roots.append(Path(arg.split("=", 1)[1]).resolve())
        _save_to_cache(
            cache_root=cache_root,
            slot_key=slot_key,
            target_root=target_root,
            targets=args.target,
            source_root=source_root,
            depfile_dependencies=dependencies,
            read_paths=read_paths,
            written_paths=written_paths,
            spawned_subprocess=audit_state["spawned"],
            ignored_write_roots=ignored_write_roots,
        )
    _write_depfile(args.depfile, args.target, dependencies)


if __name__ == "__main__":
    main()
