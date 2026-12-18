#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage the reviewed scipy-openblas32 private provider for macOS and Windows wheels.

Resolves and SHA-256-verifies the installed ``scipy-openblas32`` build input via
``resolve-openblas-wheel.py`` (never importing ``scipy_openblas32``), copies each
reviewed library under its private collision-free name into the CMake build
staging directory, and on macOS rewrites Mach-O install IDs / load paths and
re-applies ad-hoc code signatures required by Apple Silicon.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import importlib

    _resolver = importlib.import_module("resolve-openblas-wheel")
else:
    import importlib

    _resolver = importlib.import_module(".resolve-openblas-wheel", package=__package__)


def _apply_macos_rewrites(target: Path, record: dict[str, Any]) -> None:
    """Rewrite Mach-O install ID and support load paths, then ad-hoc re-sign."""
    install_id = record.get("install_id")
    if install_id:
        subprocess.run(
            ["install_name_tool", "-id", str(install_id), str(target)],
            check=True,
        )
    for rewrite in record.get("load_rewrites") or ():
        subprocess.run(
            [
                "install_name_tool",
                "-change",
                str(rewrite["from"]),
                str(rewrite["to"]),
                str(target),
            ],
            check=True,
        )
    # Apple Silicon enforces valid code signatures after Mach-O header edits.
    subprocess.run(
        ["codesign", "--force", "--sign", "-", str(target)],
        check=True,
    )


def stage_provider(
    *,
    manifest_path: Path,
    stage_dir: Path,
    platform_name: str | None = None,
    architecture: str | None = None,
    distribution: importlib.metadata.Distribution | None = None,
) -> dict[str, Any]:
    """Verify and stage all private OpenBLAS libraries for macOS or Windows."""
    manifest = _resolver.load_manifest(manifest_path)
    resolved_platform = platform_name or platform.system()
    resolved_arch = architecture or platform.machine()
    dist = (
        importlib.metadata.distribution(manifest["dependency"]["name"])
        if distribution is None
        else distribution
    )
    resolved = _resolver.resolve_provider(
        manifest, resolved_platform, resolved_arch, dist
    )
    if resolved["bundle_strategy"] != "renamed-direct-provider":
        msg = (
            f"Target {resolved['target']} uses bundle_strategy="
            f"{resolved['bundle_strategy']!r}, not 'renamed-direct-provider'"
        )
        raise ValueError(msg)

    stage_root = stage_dir.resolve()
    if stage_root.exists():
        shutil.rmtree(stage_root)
    stage_root.mkdir(parents=True, exist_ok=True)

    staged_files: list[dict[str, str]] = []
    for record in resolved["files"]:
        dest_rel = str(record["install_destination"]).strip("/")
        install_name = str(record["install_name"])
        dest_dir = stage_root / dest_rel
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / install_name
        shutil.copy2(Path(record["path"]), dest_path)
        dest_path.chmod(0o755)
        if resolved["platform"] == "macos":
            _apply_macos_rewrites(dest_path, record)
        staged_files.append(
            {
                "role": str(record["role"]),
                "staged_path": dest_path.as_posix(),
                "install_destination": dest_rel,
                "install_name": install_name,
            }
        )

    return {
        "target": resolved["target"],
        "platform": resolved["platform"],
        "architecture": resolved["architecture"],
        "expected_config_prefix": resolved["expected_config_prefix"],
        "provider_install_name": resolved["provider_install_name"],
        "files": staged_files,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point used by CMake during macOS/Windows wheel builds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--stage-dir", required=True, type=Path)
    parser.add_argument("--platform", default=platform.system())
    parser.add_argument("--architecture", default=platform.machine())
    args = parser.parse_args(argv)

    result = stage_provider(
        manifest_path=args.manifest,
        stage_dir=args.stage_dir,
        platform_name=args.platform,
        architecture=args.architecture,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
