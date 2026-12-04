#!/usr/bin/env python3
"""Verify wheel JIT asset completeness and transitive local header closure.

Checks ``[tool.scikit-build.wheel.force-include]`` in ``pyproject.toml`` so that
every packaged JIT header or source file exists, maps to its canonical asset
path inside the wheel, and includes its complete transitive local
``#include "..."`` closure. This prevents installed-wheel JIT regressions when
native headers under ``src/`` or ``include/`` add new local includes.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)
NATIVE_SUFFIXES = (".h", ".hpp", ".hh", ".hxx", ".cuh", ".cu", ".c", ".cc", ".cpp")
RUNTIME_DATA_DESTINATIONS = {
    "data/basis_pack.json": "generativeqc/data/basis_pack.json",
    "manifests/public_methods.json": "generativeqc/data/public_methods.json",
}


def audit_wheel_jit_assets(root: Path = ROOT) -> dict[str, object]:
    """Validate all wheel force-include entries and their local header closure."""
    pyproject = root / "pyproject.toml"
    config = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    force_include: dict[str, str] = dict(
        config["tool"]["scikit-build"]["wheel"]["force-include"]
    )

    errors: list[str] = []
    include_roots = (root / "src", root / "include")

    # 1. Verify existence and canonical destination mapping.
    for src_rel, dst_rel in force_include.items():
        src_path = root / src_rel
        if not src_path.exists():
            errors.append(f"missing source path in force-include: {src_rel}")
            continue
        expected_dst = RUNTIME_DATA_DESTINATIONS.get(
            src_rel, f"generativeqc_compiler/assets/{src_rel}"
        )
        if dst_rel != expected_dst:
            errors.append(
                f"non-canonical wheel destination for {src_rel}: "
                f"got {dst_rel!r}, expected {expected_dst!r}"
            )

    # 2. Verify complete transitive local #include "..." closure across all
    # packaged C/C++/CUDA files.
    seen: set[Path] = set()
    pending: list[Path] = [
        (root / rel).resolve()
        for rel in force_include
        if rel.endswith(NATIVE_SUFFIXES) and (root / rel).is_file()
    ]
    checked_native_files = 0
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        checked_native_files += 1
        current_rel = current.relative_to(root).as_posix()
        text = current.read_text(encoding="utf-8", errors="replace")
        for include_name in INCLUDE_RE.findall(text):
            resolved: Path | None = None
            for base in (current.parent, *include_roots):
                candidate = (base / include_name).resolve()
                if candidate.is_file():
                    try:
                        candidate.relative_to(root)
                    except ValueError:
                        continue
                    resolved = candidate
                    break
            if resolved is None:
                # Build-time or JIT-time generated header not checked into source.
                continue
            resolved_rel = resolved.relative_to(root).as_posix()
            if resolved_rel not in force_include:
                errors.append(
                    f"missing transitive JIT header: {current_rel} includes "
                    f'"{include_name}" -> {resolved_rel}'
                )
            else:
                pending.append(resolved)

    return {
        "force_include_entries": len(force_include),
        "checked_native_files": checked_native_files,
        "errors": sorted(set(errors)),
    }


def main(argv: list[str] | None = None) -> int:
    """Run the wheel JIT asset audit and exit non-zero on any drift."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    report = audit_wheel_jit_assets(args.root.resolve())
    errors = report["errors"]
    assert isinstance(errors, list)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for error in errors:
            print(error, file=sys.stderr)
        print(
            f"Checked {report['force_include_entries']} wheel force-include entries "
            f"({report['checked_native_files']} native files); {len(errors)} errors"
        )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
