"""Select cheap PR or complete release wheel targets without weakening full-matrix gates."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

FAST_ARCHITECTURES = "120"
FULL_ARCHITECTURES = "80;90-real;120-real"

# Diff-based and fail-closed: source/packaging/architecture changes cannot
# silently receive a one-architecture qualification.
FULL_MATRIX_FILES = frozenset(
    {
        ".github/workflows/wheels.yml",
        "CMakeLists.txt",
        "cmake/GenerativeQCCudaImplib.cmake",
        "cmake/cuda_wheel_payload.ld",
        "pyproject.toml",
        "python/ci/prepare-wheel-build.sh",
        "python/ci/repair-wheel.sh",
        "tools/ci_cpu_ccache_snapshot.py",
        "tools/ci_select_wheel_matrix.py",
        "tools/generate_cuda_implib.py",
        "tools/generate_nvidia_host_api.py",
        "tools/link_cuda_implib.py",
        "tools/publish_github_release.py",
        "tools/verify_wheel_payload.py",
        "tools/wheel_metadata.py",
    }
)
FULL_MATRIX_PREFIXES = (
    ".github/actions/restore-wheel-ccache/",
    "cmake/3rdparty/implib/",
    "src/runtime/nvidia_host_api/",
)


def requires_full_matrix(changed_paths: Iterable[str]) -> bool:
    """Flag PR edits to the wheel's target, linker, toolchain, or packaging path."""
    return any(
        path in FULL_MATRIX_FILES
        or any(path.startswith(prefix) for prefix in FULL_MATRIX_PREFIXES)
        for path in changed_paths
    )


def select_architectures(event_name: str, changed_paths: Iterable[str] = ()) -> str:
    """PRs are cheap unless their changed files require native cross-arch proof."""
    if event_name == "pull_request":
        return (
            FULL_ARCHITECTURES
            if requires_full_matrix(changed_paths)
            else FAST_ARCHITECTURES
        )
    if event_name in {"push", "schedule", "workflow_dispatch"}:
        return FULL_ARCHITECTURES
    raise ValueError(f"unsupported wheel event: {event_name}")


def pull_request_paths(base: str, head: str) -> list[str]:
    """Compare exact immutable PR commits; never downgrade on a missing diff."""
    if not all(re.fullmatch(r"[0-9a-fA-F]{40}", sha) for sha in (base, head)):
        raise ValueError("missing or invalid PR base/head SHA")
    changed = subprocess.check_output(
        ["git", "diff", "--no-ext-diff", "--name-only", "-z", base, head]
    )
    return [os.fsdecode(path) for path in changed.split(b"\0") if path]


CROSS_PLATFORM_CPU_WHEEL_FILES = frozenset(
    {
        ".github/workflows/wheels.yml",
        "cmake/GenerativeQCCpuLinalg.cmake",
        "cmake/GenerativeQCHostHessianAot.cmake",
        "python/ci/install-ccache.sh",
        "python/ci/prepare-wheel-build.sh",
        "python/ci/repair-desktop-wheel.py",
        "python/ci/repair-wheel.sh",
        "tools/ci_select_wheel_matrix.py",
        "tools/verify_wheel_payload.py",
        "tools/xtb/resolve-openblas-wheel.py",
        "tools/xtb/scipy_openblas32_manifest.json",
        "tools/xtb/stage-openblas-wheel.py",
    }
)


def requires_cross_platform_cpu_wheels(
    event_name: str, ref: str = "", changed_paths: Iterable[str] = ()
) -> bool:
    """Run extra OS/arch CPU wheels on tags, weekly schedule, manual dispatch, and cross-platform PRs."""
    if event_name in {"schedule", "workflow_dispatch"}:
        return True
    if event_name == "push":
        return ref.startswith("refs/tags/v")
    if event_name == "pull_request":
        return any(path in CROSS_PLATFORM_CPU_WHEEL_FILES for path in changed_paths)
    raise ValueError(f"unsupported wheel event: {event_name}")


def main(argv: list[str] | None = None) -> None:
    import sys

    args = sys.argv[1:] if argv is None else argv
    event_name = os.environ["GITHUB_EVENT_NAME"]
    changed_paths = (
        pull_request_paths(os.environ["GQC_PR_BASE_SHA"], os.environ["GQC_PR_HEAD_SHA"])
        if event_name == "pull_request"
        else []
    )
    if "--cross-platform-cpu" in args:
        ref = os.environ.get("GITHUB_REF", "")
        enabled = requires_cross_platform_cpu_wheels(event_name, ref, changed_paths)
        value = "true" if enabled else "false"
        with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
            output.write(f"cross_platform_cpu={value}\n")
        print(f"Cross-platform CPU wheels enabled: {value}")
        return

    architectures = select_architectures(event_name, changed_paths)
    mode = "full" if architectures == FULL_ARCHITECTURES else "fast"
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        output.write(f"architectures={architectures}\nmode={mode}\n")
    print(f"Wheel CUDA matrix: {mode} ({architectures})")


if __name__ == "__main__":
    main()
