#!/usr/bin/env python3
"""Offline importer for pinned implicit-solvent and atomic cavity-radius parameters.

Parses ``src/tblite/solvation/data.f90`` from ``tblite/tblite``
(commit ``9cc26b019710cc188ed341e3da27e39e788b4ac0``, LGPL-3.0-or-later), which
bundles:
  - 94 solvents with static dielectric constant ``eps``, refractive index ``n``,
    and Minnesota SMD Abraham descriptors (``alpha``, ``beta``, ``gamma``,
    ``phi2``, ``psi2``), plus standard aliases (``water``/``h2o``, ``dmso``,
    ``dmf``, ``thf``, ``mecn``, ``ch2cl2``, ``chcl3``, etc.)
  - Atomic van der Waals cavity radii in Ångström (Z=1..94) for three standard
    sets: Bondi-Mantina (2009), COSMO, and D3.

Emits ``python/generativeqc/data/solvation/solvents.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "python/generativeqc/data/solvation/solvents.json"
TBLITE_REPO = "https://github.com/tblite/tblite"
TBLITE_REV = "9cc26b019710cc188ed341e3da27e39e788b4ac0"
TBLITE_LICENSE = "LGPL-3.0-or-later"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _join_fortran(text: str) -> str:
    lines: list[str] = []
    buf = ""
    for raw in text.splitlines():
        clean = raw.split("!", 1)[0].rstrip()
        if not clean:
            continue
        if buf:
            clean = clean.lstrip()
            clean = clean.removeprefix("&")
        if clean.endswith("&"):
            buf += clean[:-1] + " "
        else:
            buf += clean
            lines.append(buf)
            buf = ""
    if buf:
        lines.append(buf)
    return "\n".join(lines)


def _parse_radii_array(
    joined: str, name: str, symbols: dict[str, float | None]
) -> list[float | None]:
    m = re.search(
        rf"real\(wp\),\s*parameter\s*::\s*{re.escape(name)}\([^)]*\)\s*=\s*aatoau\s*\*\s*\[(.*?)\]",
        joined,
        re.IGNORECASE | re.DOTALL,
    )
    if m is None:
        raise ValueError(f"missing radii array {name}")
    out: list[float | None] = []
    for raw_tok in m.group(1).split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        low = tok.lower()
        if low in symbols:
            out.append(symbols[low])
            continue
        cleaned = (
            re.sub(r"_wp$", "", tok, flags=re.IGNORECASE)
            .replace("d", "e")
            .replace("D", "e")
        )
        out.append(float(cleaned))
    return out


EXPECTED_SOLVATION_SHA256 = (
    "ac6c1f800d6a6842d9e984cdebb654ae0100b82c9ebaed0cbee9a90060e897a1"
)


def parse_solvation_data(f90_path: Path) -> dict[str, Any]:
    """Parse tblite solvation/data.f90 after verifying its pinned SHA-256 digest."""
    digest = _sha256(f90_path)
    if digest != EXPECTED_SOLVATION_SHA256:
        raise ValueError(
            f"SHA-256 mismatch for pinned {TBLITE_REV} src/tblite/solvation/data.f90: "
            f"expected {EXPECTED_SOLVATION_SHA256}, got {digest}"
        )
    text = f90_path.read_text(encoding="utf-8")
    joined = _join_fortran(text)

    radii_d3 = _parse_radii_array(joined, "vdw_rad_d3", {"missing": None})
    radii_cosmo = _parse_radii_array(
        joined, "vdw_rad_cosmo", {"missing": None, "cosmostub": 2.223}
    )
    radii_bondi = _parse_radii_array(joined, "vdw_rad_bondi", {"missing": None})
    if len(radii_d3) != 94 or len(radii_cosmo) != 94 or len(radii_bondi) != 88:
        raise ValueError(
            f"unexpected radii table lengths: d3={len(radii_d3)}, cosmo={len(radii_cosmo)}, bondi={len(radii_bondi)}"
        )

    solvents: dict[str, dict[str, Any]] = {}
    aliases: dict[str, str] = {}

    case_re = re.compile(
        r"case\(([^)]+)\)\s*\n\s*data\s*=\s*solvent_data\(([^)]+)\)",
        re.IGNORECASE,
    )
    for match in case_re.finditer(joined):
        raw_keys = [
            k.strip().strip('"').strip("'").lower() for k in match.group(1).split(",")
        ]
        if "inf" in raw_keys:
            continue
        raw_args = [a.strip() for a in match.group(2).split(",")]
        nums = [
            float(
                re.sub(r"_wp$", "", tok, flags=re.IGNORECASE)
                .replace("d", "e")
                .replace("D", "e")
            )
            for tok in raw_args[:7]
        ]
        canonical = (
            raw_args[7].strip().strip('"').strip("'").lower()
            if len(raw_args) >= 8
            else raw_keys[0]
        )
        eps, n_idx, alpha, beta, gamma, phi2, psi2 = nums
        solvents[canonical] = {
            "name": canonical,
            "dielectric": eps,
            "refractive_index": n_idx,
            "optical_dielectric": round(n_idx * n_idx, 12),
            "abraham_acidity": alpha,
            "abraham_basicity": beta,
            "surface_tension": gamma,
            "aromaticity_squared": phi2,
            "halogenicity_squared": psi2,
        }
        for key in raw_keys:
            normalized_key = re.sub(r"[\s,\-_]+", "", key)
            if normalized_key != canonical:
                aliases[normalized_key] = canonical

    if len(solvents) < 80:
        raise ValueError(f"expected >=80 solvents, parsed only {len(solvents)}")

    return {
        "schema": "generativeqc.solvation-parameters",
        "schema_version": 1,
        "upstream": {
            "repository": TBLITE_REPO,
            "revision": TBLITE_REV,
            "path": "src/tblite/solvation/data.f90",
            "license": TBLITE_LICENSE,
            "sha256": digest,
        },
        "cavity_radii_angstrom": {
            "bondi": radii_bondi,
            "cosmo": radii_cosmo,
            "d3": radii_d3,
        },
        "solvents": dict(sorted(solvents.items())),
        "aliases": dict(sorted(aliases.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solvation-f90", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    payload = parse_solvation_data(args.solvation_f90)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {args.output}: {len(payload['solvents'])} solvents, "
        f"{len(payload['aliases'])} aliases, 3 radii sets"
    )


if __name__ == "__main__":
    main()
