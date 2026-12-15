#!/usr/bin/env python3
"""Offline importer for pinned upstream tblite GFN1/GFN2/IPEA1 parameter snapshots.

Parses pinned Fortran parameter sources from ``tblite/tblite``
(commit ``9cc26b019710cc188ed341e3da27e39e788b4ac0``, LGPL-3.0-or-later):
  - ``src/tblite/xtb/gfn1.f90``
  - ``src/tblite/xtb/gfn2.f90``
  - ``src/tblite/xtb/ipea1.f90``
  - ``src/tblite/data/spin.f90``
  - ``src/tblite/basis/slater.f90``

Emits ``tools/parameters/tblite_parameters.json`` and optionally cross-verifies
checked-in native C++ headers (``src/xtb/native/data/parameters/gfn2.hpp`` and
``src/xtb/native/data/parameters/tblite_spin.hpp``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "tools/parameters/tblite_parameters.json"
TBLITE_REPO = "https://github.com/tblite/tblite"
TBLITE_REV = "9cc26b019710cc188ed341e3da27e39e788b4ac0"
TBLITE_LICENSE = "LGPL-3.0-or-later"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _join_fortran(text: str) -> str:
    """Strip Fortran comments and join ampersand line continuations."""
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


def _eval_fortran_float(tok: str) -> float:
    cleaned = re.sub(r"_wp$", "", tok.strip(), flags=re.IGNORECASE)
    cleaned = cleaned.replace("d", "e").replace("D", "e")
    if "/" in cleaned:
        num, den = cleaned.split("/", 1)
        return float(num) / float(den)
    return float(cleaned)


def _parse_scalar(joined: str, name: str) -> float:
    m = re.search(
        rf"\b{re.escape(name)}\s*=\s*([0-9eEdD.+\-/_wp\s]+?)(?:,|\n|$)",
        joined,
        re.IGNORECASE,
    )
    if m is None:
        raise ValueError(f"missing Fortran scalar {name}")
    return _eval_fortran_float(m.group(1))


def _parse_real_array_1d(joined: str, name: str) -> list[float]:
    m = re.search(
        rf"real\(wp\),\s*parameter\s*::\s*{re.escape(name)}\([^)]*\)\s*=\s*"
        rf"(?:([0-9eEdD.+\-_wp]+)\s*\*\s*)?\[(.*?)\]",
        joined,
        re.IGNORECASE | re.DOTALL,
    )
    if m is None:
        raise ValueError(f"missing Fortran 1D array {name}")
    scale = _eval_fortran_float(m.group(1)) if m.group(1) else 1.0
    vals: list[float] = []
    for raw_tok in m.group(2).split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        vals.append(scale * _eval_fortran_float(tok))
    return vals


def _parse_spin_constants(spin_f90: Path) -> list[list[float]]:
    """Parse 86x6 element spin constants (ss, sp, pp, sd, pd, dd) from spin.f90."""
    joined = _join_fortran(spin_f90.read_text(encoding="utf-8"))
    m = re.search(
        r"spin_constants\s*\(\s*6\s*,\s*86\s*\)\s*=\s*reshape\s*\(\s*\[(.*?)\]",
        joined,
        re.IGNORECASE | re.DOTALL,
    )
    if m is None:
        raise ValueError(f"could not locate spin_constants table in {spin_f90}")
    flat = [_eval_fortran_float(t) for t in m.group(1).split(",") if t.strip()]
    if len(flat) != 86 * 6:
        raise ValueError(f"expected 516 spin entries, got {len(flat)}")
    return [flat[i * 6 : (i + 1) * 6] for i in range(86)]


def _parse_xtb_method(f90_path: Path, method: str) -> dict[str, Any]:
    joined = _join_fortran(f90_path.read_text(encoding="utf-8"))
    globals_dict: dict[str, float] = {
        "s6": _parse_scalar(joined, "s6"),
        "s8": _parse_scalar(joined, "s8"),
        "a1": _parse_scalar(joined, "a1"),
        "a2": _parse_scalar(joined, "a2"),
        "s9": _parse_scalar(joined, "s9"),
        "rep_kexp": _parse_scalar(joined, "rep_kexp"),
        "rep_rexp": _parse_scalar(joined, "rep_rexp"),
        "enscale": _parse_scalar(joined, "enscale"),
        "evtoau_inv": 27.21138505,
    }
    if method == "GFN2-xTB":
        globals_dict["rep_kexp_light"] = _parse_scalar(joined, "rep_kexp_light")
        globals_dict["wexp"] = _parse_scalar(joined, "wexp")
    else:
        globals_dict["gexp"] = _parse_scalar(joined, "gexp")
        globals_dict["kdiff"] = _parse_scalar(joined, "kdiff")

    rep_alpha = _parse_real_array_1d(joined, "rep_alpha")
    rep_zeff = _parse_real_array_1d(joined, "rep_zeff")
    gam_name = "chemical_hardness" if method == "IPEA1-xTB" else "hubbard_parameter"
    gam = _parse_real_array_1d(joined, gam_name)
    gam3 = _parse_real_array_1d(joined, "p_hubbard_derivs")
    if not (len(rep_alpha) == len(rep_zeff) == len(gam) == len(gam3) == 86):
        raise ValueError(f"{method} element arrays must all have length 86")

    record: dict[str, Any] = {
        "method": method,
        "max_element": 86,
        "globals": globals_dict,
        "rep_alpha": rep_alpha,
        "rep_zeff": rep_zeff,
        "gam": gam,
        "gam3": gam3,
    }
    if method == "GFN2-xTB":
        record["dipole_kernel"] = _parse_real_array_1d(joined, "p_dkernel")
        record["quadrupole_kernel"] = _parse_real_array_1d(joined, "p_qkernel")
        record["multipole_radius"] = _parse_real_array_1d(joined, "p_rad")
        record["multipole_valence_cn"] = _parse_real_array_1d(joined, "p_vcn")
    else:
        record["halogen_bond"] = _parse_real_array_1d(joined, "halogen_bond")
    return record


def verify_against_native_headers(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Cross-verify tblite snapshot against checked-in native C++ xTB headers."""
    spin_hpp = (ROOT / "src/xtb/native/data/parameters/tblite_spin.hpp").read_text(
        encoding="utf-8"
    )
    rows = re.findall(r"\{\{([^{}]+)\}\}", spin_hpp)
    if len(rows) != 86:
        raise AssertionError(
            f"expected 86 spin rows in tblite_spin.hpp, got {len(rows)}"
        )
    max_spin_diff = 0.0
    for z_idx, row_text in enumerate(rows):
        native_vals = [float(x.strip()) for x in row_text.split(",")]
        ref_vals = snapshot["spin_constants"][z_idx]
        for a, b in zip(native_vals, ref_vals, strict=True):
            max_spin_diff = max(max_spin_diff, abs(a - b))
    if max_spin_diff > 1e-12:
        raise AssertionError(
            f"spin_constants mismatch vs tblite_spin.hpp: {max_spin_diff}"
        )

    gfn2_hpp = (ROOT / "src/xtb/native/data/parameters/gfn2.hpp").read_text(
        encoding="utf-8"
    )
    gfn2_g = snapshot["methods"]["GFN2-xTB"]["globals"]
    # Verify core GFN2 dispersion & repulsion scalars appear in kGlobal.
    m_global = re.search(r"GlobalParameters\s+kGlobal\{(.*?)\};", gfn2_hpp, re.DOTALL)
    if m_global is None:
        raise AssertionError("missing kGlobal in gfn2.hpp")
    global_nums = [
        float(x)
        for x in re.findall(r"[-+]?\d+\.\d+(?:[eE][-+]?\d+)?", m_global.group(1))
    ]
    # In gfn2.hpp: wexp=0.5, kpol=2.0, enscale=0.02, shell_pair_scale[9], pair_default,
    # s6, s8, a1, a2, s9, rep_kexp, rep_klight
    expected_checks = [
        (global_nums[0], gfn2_g["wexp"]),
        (global_nums[2], gfn2_g["enscale"]),
        (global_nums[13], gfn2_g["s6"]),
        (global_nums[14], gfn2_g["s8"]),
        (global_nums[15], gfn2_g["a1"]),
        (global_nums[16], gfn2_g["a2"]),
        (global_nums[17], gfn2_g["s9"]),
        (global_nums[18], gfn2_g["rep_kexp"]),
        (global_nums[19], gfn2_g["rep_kexp_light"]),
    ]
    max_gfn2_diff = max(abs(a - b) for a, b in expected_checks)
    if max_gfn2_diff > 1e-12:
        raise AssertionError(f"GFN2 global mismatch vs gfn2.hpp: {max_gfn2_diff}")

    return {
        "max_spin_diff": max_spin_diff,
        "max_gfn2_global_diff": max_gfn2_diff,
        "verified_elements": 86,
    }


EXPECTED_TBLITE_SHA256: dict[str, str] = {
    "src/tblite/xtb/gfn1.f90": "dad7fb96fbcd43cdddd3817c14f4082af6efa22968c2066097afff2433337d32",
    "src/tblite/xtb/gfn2.f90": "cfe0d99d744be38f8e25a3271734ac16ae06156999b6182059b63782e8e6b432",
    "src/tblite/xtb/ipea1.f90": "2990bcbaf1b9cc84c24c076ecb95c12080b3c601d9fee96996ce1fe069f7f382",
    "src/tblite/data/spin.f90": "2833e0636ae0148d6ffde82b39b7bdf83f7f8034ff08b26b6e90ffd27466e34e",
    "src/tblite/basis/slater.f90": "4f672e46f37537c5e93dbd35bd2847a40d99914ca0f6b89cad70275d9600f684",
}


def _resolve_tblite_source(tblite_dir: Path, rel_path: str) -> Path:
    nested = tblite_dir / rel_path
    if nested.is_file():
        return nested
    flat = tblite_dir / rel_path.replace("/", "_")
    if flat.is_file():
        return flat
    raise FileNotFoundError(
        f"missing pinned tblite file {rel_path!r} under {tblite_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tblite-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--verify-native", action="store_true")
    args = parser.parse_args()

    resolved = {
        rel: _resolve_tblite_source(args.tblite_dir, rel)
        for rel in EXPECTED_TBLITE_SHA256
    }
    verified_hashes: dict[str, str] = {}
    for rel, path in resolved.items():
        digest = _sha256(path)
        if digest != EXPECTED_TBLITE_SHA256[rel]:
            raise ValueError(
                f"SHA-256 mismatch for pinned {TBLITE_REV} {rel}: "
                f"expected {EXPECTED_TBLITE_SHA256[rel]}, got {digest}"
            )
        verified_hashes[rel] = digest

    gfn1_f90 = resolved["src/tblite/xtb/gfn1.f90"]
    gfn2_f90 = resolved["src/tblite/xtb/gfn2.f90"]
    ipea1_f90 = resolved["src/tblite/xtb/ipea1.f90"]
    spin_f90 = resolved["src/tblite/data/spin.f90"]

    snapshot = {
        "schema": "generativeqc.tblite-parameters",
        "schema_version": 1,
        "upstream": {
            "repository": TBLITE_REPO,
            "revision": TBLITE_REV,
            "license": TBLITE_LICENSE,
            "files": verified_hashes,
        },
        "methods": {
            "GFN1-xTB": _parse_xtb_method(gfn1_f90, "GFN1-xTB"),
            "GFN2-xTB": _parse_xtb_method(gfn2_f90, "GFN2-xTB"),
            "IPEA1-xTB": _parse_xtb_method(ipea1_f90, "IPEA1-xTB"),
        },
        "spin_constants": _parse_spin_constants(spin_f90),
    }

    if args.verify_native:
        report = verify_against_native_headers(snapshot)
        print("Native cross-check passed:", report)

    args.output.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} ({len(snapshot['methods'])} methods, 86 elements)")


if __name__ == "__main__":
    main()
