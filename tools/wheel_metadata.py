"""Dynamic PEP 621 wheel metadata for CPU (PyPI) and CUDA (GitHub Release) builds.

GenerativeQC publishes a lightweight CPU-only wheel (``X.Y.Z``, without
``nvidia-*-cu12`` runtime dependencies) to PyPI and a multi-architecture CUDA
wheel (``X.Y.Z+cu129``, with ``nvidia-*-cu12`` runtime dependencies) to GitHub
Releases. Using a PEP 440 local version segment on CUDA wheels prevents
accidental uploads to PyPI, avoids filename collisions on GitHub Releases, and
makes the installed backend obvious in ``pip list`` and ``__version__``.
"""

from __future__ import annotations

import argparse
import os
import re
import sys

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 source builds
    import tomli as tomllib  # type: ignore[no-redef]
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

_CMAKE_VERSION_RE = re.compile(
    r"^project\(GenerativeQC VERSION ([0-9]+\.[0-9]+\.[0-9]+) LANGUAGES CXX\)$",
    re.MULTILINE,
)
_LOCAL_VERSION_RE = re.compile(r"^[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*$")
_TRUE_VALUES = frozenset({"1", "on", "true", "yes"})
_FALSE_VALUES = frozenset({"0", "off", "false", "no"})


def _repo_root(root: Path | None = None) -> Path:
    if root is not None:
        return root
    cwd = Path.cwd()
    if (cwd / "CMakeLists.txt").is_file() and (cwd / "pyproject.toml").is_file():
        return cwd
    return Path(__file__).resolve().parents[1]


def parse_cmake_version(cmake_lists: Path) -> str:
    """Read the authoritative semantic version from ``CMakeLists.txt``."""
    match = _CMAKE_VERSION_RE.search(cmake_lists.read_text(encoding="utf-8"))
    if match is None:
        msg = f"Unable to resolve GenerativeQC VERSION from {cmake_lists}"
        raise ValueError(msg)
    return match.group(1)


def parse_bool_env(
    name: str, *, default: bool, env: Mapping[str, str] | None = None
) -> bool:
    """Parse a CMake-compatible boolean environment variable."""
    source = os.environ if env is None else env
    raw = source.get(name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    msg = f"Invalid boolean value for {name}: {raw!r}"
    raise ValueError(msg)


def load_packaging_config(pyproject_path: Path) -> dict[str, Any]:
    """Load the ``[tool.generativeqc.packaging]`` section from ``pyproject.toml``."""
    with pyproject_path.open("rb") as handle:
        data = tomllib.load(handle)
    packaging = data.get("tool", {}).get("generativeqc", {}).get("packaging")
    if not isinstance(packaging, dict):
        msg = f"Missing [tool.generativeqc.packaging] table in {pyproject_path}"
        raise KeyError(msg)
    return packaging


def resolve_wheel_metadata(
    root: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    cuda: bool | None = None,
    local_version: str | None = None,
) -> dict[str, Any]:
    """Compute PEP 621 ``version`` and ``dependencies`` for the selected variant."""
    project_root = _repo_root(root)
    base_version = parse_cmake_version(project_root / "CMakeLists.txt")
    packaging = load_packaging_config(project_root / "pyproject.toml")
    base_deps = list(packaging["base-dependencies"])
    cuda_deps = list(packaging["cuda-dependencies"])
    default_cuda_local = str(packaging.get("cuda-local-version", "cu129")).strip()

    cuda_enabled = (
        parse_bool_env("GENERATIVEQC_ENABLE_CUDA", default=True, env=env)
        if cuda is None
        else cuda
    )
    source_env = os.environ if env is None else env
    if local_version is None:
        raw_local = source_env.get("GENERATIVEQC_WHEEL_LOCAL_VERSION")
    else:
        raw_local = local_version

    if cuda_enabled:
        resolved_local = default_cuda_local if raw_local is None else raw_local.strip()
        if resolved_local and not _LOCAL_VERSION_RE.fullmatch(resolved_local):
            msg = f"Invalid PEP 440 local version label: {resolved_local!r}"
            raise ValueError(msg)
        version = f"{base_version}+{resolved_local}" if resolved_local else base_version
        dependencies = [*base_deps, *cuda_deps]
    else:
        resolved_local = "" if raw_local is None else raw_local.strip()
        if resolved_local:
            msg = (
                "CPU wheel builds must not set GENERATIVEQC_WHEEL_LOCAL_VERSION "
                f"(got {resolved_local!r}); PyPI requires plain PEP 440 versions."
            )
            raise ValueError(msg)
        version = base_version
        dependencies = base_deps

    return {
        "version": version,
        "dependencies": dependencies,
    }


def dynamic_metadata(
    settings: Mapping[str, Any],
    project: Mapping[str, Any],
) -> dict[str, Any]:
    """scikit-build-core ``[[tool.dynamic-metadata]]`` entry point."""
    return resolve_wheel_metadata()


def dynamic_wheel(
    settings: Mapping[str, Any],
) -> dict[str, bool]:
    """Mark version and dependencies as wheel-dependent if an sdist is built."""
    return {"version": True, "dependencies": True}


def validate_release_tag(tag: str, root: Path | None = None) -> str:
    """Verify a release tag matches ``v<CMakeLists.txt VERSION>`` and return ``X.Y.Z``."""
    project_root = _repo_root(root)
    version = parse_cmake_version(project_root / "CMakeLists.txt")
    expected_tag = f"v{version}"
    if tag != expected_tag:
        msg = f"Tag {tag!r} must exactly match CMake project version {expected_tag!r}"
        raise ValueError(msg)
    return version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect GenerativeQC CPU/CUDA dynamic wheel metadata."
    )
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument(
        "--cpu",
        action="store_true",
        help="Resolve CPU-only PyPI metadata (GENERATIVEQC_ENABLE_CUDA=OFF).",
    )
    variant.add_argument(
        "--cuda",
        action="store_true",
        help="Resolve CUDA wheel metadata (GENERATIVEQC_ENABLE_CUDA=ON).",
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--print-version",
        action="store_true",
        help="Print the resolved PEP 440 wheel version.",
    )
    action.add_argument(
        "--print-base-version",
        action="store_true",
        help="Print the plain X.Y.Z version from CMakeLists.txt.",
    )
    action.add_argument(
        "--print-dependencies",
        action="store_true",
        help="Print one runtime dependency requirement per line.",
    )
    action.add_argument(
        "--check-tag",
        metavar="TAG",
        help="Verify TAG matches v<CMakeLists.txt VERSION> and print X.Y.Z.",
    )
    args = parser.parse_args(argv)

    if args.print_base_version:
        print(parse_cmake_version(_repo_root() / "CMakeLists.txt"))
        return 0
    if args.check_tag is not None:
        try:
            print(validate_release_tag(args.check_tag))
        except ValueError as exc:
            print(f"::error::{exc}", file=sys.stderr)
            return 1
        return 0

    cuda_flag: bool | None = True if args.cuda else False if args.cpu else None
    resolved = resolve_wheel_metadata(cuda=cuda_flag)
    if args.print_version:
        print(resolved["version"])
        return 0
    for requirement in resolved["dependencies"]:
        print(requirement)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
