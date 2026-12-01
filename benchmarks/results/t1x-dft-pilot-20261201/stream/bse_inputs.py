"""One BSE snapshot, two engines: GenerativeQC BasisSet and PySCF basis/ECP dicts.

Copied from benchmarks/results/rmd17-pilot-20261129/stream/bse_inputs.py
(042126b5f); the only change is that ``subset`` keeps the "gto_cartesian"
function type. Both engines receive the same BSE v1 complete-JSON records
(orbital, ECP and auxiliary). GenerativeQC imports them through its public ``import_bse``; PySCF
receives the identical exponents/coefficients, and its ECP passes through
PySCF's own NWChem parser (BSE ``r_exponents`` are NWChem ``n`` columns; the
highest-l component is the local ``ul`` channel). Each system gets a basis that
contains only its own elements, because GenerativeQC evaluates ECP admission on
the whole BasisSet (python/generativeqc/calculator.py:1373-1375).
"""

from __future__ import annotations

import json
import lzma
from pathlib import Path

SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu "
    "Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs "
    "Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl "
    "Pb Bi Po At Rn"
).split()
LABEL = "spdfghik"


def read(path: Path) -> dict:
    opener = lzma.open if str(path).endswith(".xz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def subset(bse: dict, atomic_numbers: set[int]) -> dict:
    """A complete-schema BSE document restricted to the given elements."""
    missing = sorted(z for z in atomic_numbers if str(z) not in bse["elements"])
    if missing:
        raise KeyError(f"{bse['name']}: no data for Z={missing}")
    out = {k: v for k, v in bse.items() if k != "elements"}
    out["elements"] = {str(z): bse["elements"][str(z)] for z in sorted(atomic_numbers)}
    # 6-31G(d) marks its d shell "gto_cartesian" in BSE. The pilot uses the
    # spherical representation for both engines (import_bse(representation=
    # "spherical") and PySCF cart=False), so the tag is kept and overridden.
    kinds = {"gto", "gto_spherical", "gto_cartesian"}
    if any(e.get("ecp_potentials") for e in out["elements"].values()):
        kinds.add("scalar_ecp")
    out["function_types"] = sorted(k for k in bse["function_types"] if k in kinds)
    return out


def gqc_basis(bse: dict, atomic_numbers: set[int], scratch: Path, role: str):
    from generativeqc import import_bse

    path = scratch / f"{role}-{'-'.join(map(str, sorted(atomic_numbers)))}.json"
    path.write_text(json.dumps(subset(bse, atomic_numbers), sort_keys=True))
    return import_bse(
        path,
        source="MolSSI Basis Set Exchange API (complete JSON 0.1)",
        source_version=f"{bse['name']} v{bse['version']} ({bse['revision_date']})",
        license="Basis Set Exchange data; original basis references retained in source JSON",
        representation="spherical",
    )


def pyscf_basis(bse: dict, atomic_numbers: set[int]) -> dict:
    """PySCF [l, [exp, c1, c2, ...], ...] shells, general contractions kept."""
    out = {}
    for z in sorted(atomic_numbers):
        shells = []
        for shell in bse["elements"][str(z)]["electron_shells"]:
            momenta, rows, exps = (
                shell["angular_momentum"], shell["coefficients"], shell["exponents"]
            )
            groups = [(momenta[0], rows)] if len(momenta) == 1 else [
                (l, [row]) for l, row in zip(momenta, rows, strict=True)
            ]
            for l, columns in groups:
                shells.append(
                    [l, *[[float(e), *[float(c[i]) for c in columns]] for i, e in enumerate(exps)]]
                )
        out[SYMBOLS[z - 1]] = shells
    return out


def nwchem_ecp_text(bse: dict, atomic_numbers: set[int]) -> str:
    lines = ["ECP"]
    for z in sorted(atomic_numbers):
        element = bse["elements"][str(z)]
        potentials = element.get("ecp_potentials")
        if not potentials:
            continue
        symbol = SYMBOLS[z - 1]
        lines.append(f"{symbol} nelec {int(element['ecp_electrons'])}")
        top = max(max(p["angular_momentum"]) for p in potentials)
        for potential in sorted(
            potentials, key=lambda p: (p["angular_momentum"][0] != top, p["angular_momentum"][0])
        ):
            (l,) = potential["angular_momentum"]
            lines.append(f"{symbol} {'ul' if l == top else LABEL[l]}")
            (coefficients,) = potential["coefficients"]
            for n, a, c in zip(
                potential["r_exponents"], potential["gaussian_exponents"], coefficients, strict=True
            ):
                lines.append(f"  {int(n)}  {a}  {c}")
    lines.append("END")
    return "\n".join(lines)


def pyscf_ecp(bse: dict, atomic_numbers: set[int]) -> dict:
    from pyscf.gto.basis import parse_nwchem

    text = nwchem_ecp_text(bse, atomic_numbers)
    out = {}
    for z in sorted(atomic_numbers):
        if bse["elements"][str(z)].get("ecp_potentials"):
            symbol = SYMBOLS[z - 1]
            out[symbol] = parse_nwchem.parse_ecp(text, symbol)
    return out


def element_lmax(bse: dict, atomic_numbers: set[int]) -> int:
    return max(
        max(s["angular_momentum"])
        for z in atomic_numbers
        for s in bse["elements"][str(z)]["electron_shells"]
    )
