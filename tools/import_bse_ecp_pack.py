"""Offline importer for curated BSE complete-JSON-0.1 heavy-element ECP basis packs.

Converts pinned MolSSI Basis Set Exchange complete JSON 0.1 files into
GenerativeQC's canonical ``generativeqc.basis`` v1 schema under
``python/generativeqc/data/ecp/`` together with a SHA-256 manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from generativeqc.basis_import import import_bse

DEFAULT_ECP_SPECS: tuple[tuple[str, str, str], ...] = (
    ("def2-svp", "ecp_def2-svp-ecp.json", "spherical"),
    ("def2-tzvp", "ecp_def2-tzvp-ecp.json", "spherical"),
    ("lanl2dz", "ecp_lanl2dz.json", "cartesian"),
)


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bse-dir",
        type=Path,
        required=True,
        help="Directory holding pinned BSE complete JSON 0.1 source files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "python/generativeqc/data/ecp",
        help="Target package data directory.",
    )
    parser.add_argument(
        "--source-version",
        default="Basis Set Exchange 0.11",
        help="Pinned BSE version string recorded in basis provenance.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries: dict[str, dict[str, object]] = {}
    for canonical_name, filename, representation in DEFAULT_ECP_SPECS:
        src = args.bse_dir / filename
        basis = import_bse(
            src,
            source="Basis Set Exchange",
            source_version=args.source_version,
            license="BSD-3-Clause",
            representation=representation,
        )
        out_path = args.output_dir / f"{canonical_name}.json"
        basis.write(out_path)
        ecp_elements = sorted(
            el.atomic_number for el in basis.elements if el.ecp_core_electrons > 0
        )
        manifest_entries[canonical_name] = {
            "file": out_path.name,
            "bse_name": basis.name,
            "representation": basis.representation,
            "element_count": len(basis.elements),
            "ecp_element_count": len(ecp_elements),
            "ecp_atomic_numbers": ecp_elements,
            "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
            "output_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
            "basis_identity": basis.identity,
            "license": "BSD-3-Clause",
            "source_version": args.source_version,
        }
        print(
            f"Imported {canonical_name}: {len(basis.elements)} elements "
            f"({len(ecp_elements)} with ECP) -> {_display_path(out_path)}"
        )

    manifest = {
        "schema": "generativeqc.ecp-basis-pack",
        "schema_version": 1,
        "source": args.source_version,
        "bases": manifest_entries,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {_display_path(manifest_path)}")


if __name__ == "__main__":
    main()
