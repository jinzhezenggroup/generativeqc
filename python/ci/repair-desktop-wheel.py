#!/usr/bin/env python3
"""Repair macOS (delocate) and Windows (delvewheel) GenerativeQC CPU wheels.

Uses the persistent reviewed ``scipy-openblas32`` provider environment prepared
before ``cibuildwheel`` so wheel repair can locate and bundle the OpenBLAS
runtime after PEP 517 removes its temporary build isolation directory.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def _resolve_provider_dir(project_dir: Path, provider_python: Path) -> Path:
    resolver = project_dir / "tools" / "xtb" / "resolve-openblas-wheel.py"
    manifest = project_dir / "tools" / "xtb" / "scipy_openblas32_manifest.json"
    output = subprocess.check_output(
        [str(provider_python), str(resolver), "--manifest", str(manifest)],
        text=True,
    )
    payload = json.loads(output)
    provider_path = Path(payload["provider_path"]).resolve()
    if not provider_path.is_file():
        msg = f"Resolved OpenBLAS provider does not exist: {provider_path}"
        raise FileNotFoundError(msg)
    return provider_path.parent


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print(
            "usage: repair-desktop-wheel.py <dest_dir> <wheel>",
            file=sys.stderr,
        )
        return 2
    dest_dir = Path(args[0]).resolve()
    wheel = Path(args[1]).resolve()
    project_dir = Path(__file__).resolve().parents[2]
    provider_python = Path(
        os.environ.get("GQC_OPENBLAS_PROVIDER_PYTHON", sys.executable)
    )
    provider_dir = _resolve_provider_dir(project_dir, provider_python)

    if sys.platform == "darwin":
        env = os.environ.copy()
        extra_paths = [str(provider_dir)]
        dylibs_dir = provider_dir.parent / ".dylibs"
        if dylibs_dir.is_dir():
            extra_paths.append(str(dylibs_dir))
        if existing := env.get("DYLD_FALLBACK_LIBRARY_PATH"):
            extra_paths.append(existing)
        env["DYLD_FALLBACK_LIBRARY_PATH"] = os.pathsep.join(extra_paths)
        delocate_archs = os.environ.get("GQC_DELOCATE_ARCHS", "arm64")
        delocate_exe = provider_python.parent / "delocate-wheel"
        delocate_cmd = str(delocate_exe) if delocate_exe.is_file() else "delocate-wheel"
        subprocess.run(
            [
                delocate_cmd,
                "--require-archs",
                delocate_archs,
                # CMake pre-stages the private OpenBLAS support libs in
                # generativeqc/.dylibs; use a distinct delocate subdirectory
                # so delocate-wheel does not abort on the existing directory.
                "--lib-sdir",
                ".delocate-dylibs",
                "-w",
                str(dest_dir),
                "-v",
                str(wheel),
            ],
            env=env,
            check=True,
        )
        return 0

    if sys.platform == "win32":
        subprocess.run(
            [
                sys.executable,
                "-m",
                "delvewheel",
                "repair",
                "--add-path",
                str(provider_dir),
                "-w",
                str(dest_dir),
                str(wheel),
            ],
            check=True,
        )
        return 0

    msg = (
        f"repair-desktop-wheel.py supports macOS and Windows only (got {sys.platform})"
    )
    raise RuntimeError(msg)


if __name__ == "__main__":
    raise SystemExit(main())
