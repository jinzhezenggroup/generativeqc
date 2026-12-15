#!/usr/bin/env python3
"""Offline importer for NIST CODATA 2022 constants and NIST/IUPAC atomic masses.

Parses pinned upstream files:
  1. Official NIST CODATA 2022 ``allascii.txt`` (Public Domain)
  2. NIST SRD144 nuclide masses via QCElemental (BSD-3-Clause / NIST Public Domain)
  3. IUPAC standard atomic weights via PySCF v2.14.0 ``elements.py`` (Apache-2.0)

Emits:
  - ``python/generativeqc/data/constants_codata_2022.json``
  - ``python/generativeqc/data/isotopes_nist.json``
  - ``include/generativeqc/constants.hpp``
  - ``src/molecule/isotopes.hpp``
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CONSTANTS_JSON = ROOT / "python/generativeqc/data/constants_codata_2022.json"
ISOTOPES_JSON = ROOT / "python/generativeqc/data/isotopes_nist.json"
CONSTANTS_HPP = ROOT / "include/generativeqc/constants.hpp"
ISOTOPES_HPP = ROOT / "src/molecule/isotopes.hpp"

# Required NIST CODATA 2022 quantities mapped to canonical GenerativeQC keys.
CODATA_REQUIRED: dict[str, str] = {
    "speed of light in vacuum": "speed_of_light_m_s",
    "Planck constant": "planck_j_s",
    "elementary charge": "elementary_charge_c",
    "Boltzmann constant": "boltzmann_j_k",
    "Avogadro constant": "avogadro_mol_inv",
    "Bohr radius": "bohr_radius_m",
    "Hartree energy": "hartree_energy_j",
    "Hartree energy in eV": "hartree_to_ev",
    "hartree-inverse meter relationship": "hartree_to_inv_m",
    "hartree-kelvin relationship": "hartree_to_kelvin",
    "hartree-hertz relationship": "hartree_to_hz",
    "electron mass": "electron_mass_kg",
    "electron mass in u": "electron_mass_u",
    "proton mass": "proton_mass_kg",
    "proton mass in u": "proton_mass_u",
    "proton-electron mass ratio": "proton_electron_mass_ratio",
    "atomic mass constant": "dalton_kg",
    "fine-structure constant": "fine_structure_constant",
    "inverse fine-structure constant": "inverse_fine_structure_constant",
    "Rydberg constant": "rydberg_inv_m",
    "atomic unit of electric dipole mom.": "au_electric_dipole_c_m",
    "atomic unit of electric field": "au_electric_field_v_m",
    "atomic unit of force": "au_force_n",
}

# Exact NIST/IUPAC symbols Z=1..118.
SYMBOLS = (
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
    "Rf",
    "Db",
    "Sg",
    "Bh",
    "Hs",
    "Mt",
    "Ds",
    "Rg",
    "Cn",
    "Nh",
    "Fl",
    "Mc",
    "Lv",
    "Ts",
    "Og",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_codata_allascii(path: Path) -> dict[str, dict[str, Any]]:
    """Parse fixed-column NIST CODATA ``allascii.txt`` into exact float records."""
    text = path.read_text(encoding="utf-8")
    if "2022 CODATA adjustment" not in text:
        raise ValueError(f"{path} does not appear to be NIST CODATA 2022 allascii.txt")
    parsed: dict[str, dict[str, Any]] = {}
    for line in text.splitlines()[11:]:
        if not line.strip():
            continue
        quantity = line[:60].strip()
        if quantity not in CODATA_REQUIRED:
            continue
        rest = line[60:].strip()
        # Split value, uncertainty, unit using 2+ space columns.
        cols = re.split(r"\s{2,}", rest)
        raw_val = cols[0].replace(" ", "").replace("...", "")
        raw_unc = cols[1].replace(" ", "") if len(cols) > 1 else ""
        unit = cols[2].strip() if len(cols) > 2 else ""
        key = CODATA_REQUIRED[quantity]
        parsed[key] = {
            "quantity": quantity,
            "value": float(raw_val),
            "raw_value": raw_val,
            "uncertainty": raw_unc,
            "unit": unit,
        }
    missing = set(CODATA_REQUIRED.values()) - set(parsed)
    if missing:
        raise ValueError(f"missing CODATA 2022 entries: {sorted(missing)}")
    return parsed


def build_codata_payload(codata_path: Path) -> dict[str, Any]:
    """Build the canonical CODATA 2022 JSON payload with derived QC conversions."""
    entries = parse_codata_allascii(codata_path)
    vals = {k: v["value"] for k, v in entries.items()}

    # Exact derived quantum-chemistry unit conversion factors.
    bohr_to_angstrom = vals["bohr_radius_m"] * 1.0e10
    angstrom_to_bohr = 1.0 / bohr_to_angstrom
    hartree_to_kj_mol = vals["hartree_energy_j"] * vals["avogadro_mol_inv"] * 1.0e-3
    # Exact thermochemical calorie definition: 1 cal_th = 4.184 J.
    hartree_to_kcal_mol = hartree_to_kj_mol / 4.184
    hartree_to_cm1 = vals["hartree_to_inv_m"] * 1.0e-2
    dalton_to_electron_mass = 1.0 / vals["electron_mass_u"]
    # Matches generativeqc.vibrations._FREQUENCY_CM1 bit-for-bit.
    hessian_au_to_cm1 = math.sqrt(
        vals["hartree_energy_j"] / (vals["dalton_kg"] * vals["bohr_radius_m"] ** 2)
    ) / (2.0 * math.pi * vals["speed_of_light_m_s"] * 100.0)
    # 1 Debye = 1e-21 / c C*m (exact SI relationship via c in m/s).
    au_dipole_to_debye = (
        vals["au_electric_dipole_c_m"] * vals["speed_of_light_m_s"] * 1.0e21
    )

    derived = {
        "bohr_to_angstrom": bohr_to_angstrom,
        "angstrom_to_bohr": angstrom_to_bohr,
        "hartree_to_ev": vals["hartree_to_ev"],
        "ev_to_hartree": 1.0 / vals["hartree_to_ev"],
        "hartree_to_kj_mol": hartree_to_kj_mol,
        "hartree_to_kcal_mol": hartree_to_kcal_mol,
        "hartree_to_cm1": hartree_to_cm1,
        "hartree_to_kelvin": vals["hartree_to_kelvin"],
        "speed_of_light_au": vals["inverse_fine_structure_constant"],
        "dalton_to_electron_mass": dalton_to_electron_mass,
        "hessian_au_to_cm1": hessian_au_to_cm1,
        "au_dipole_to_debye": au_dipole_to_debye,
        "molar_gas_constant_j_mol_k": vals["boltzmann_j_k"] * vals["avogadro_mol_inv"],
        "reduced_planck_j_s": vals["planck_j_s"] / (2.0 * math.pi),
    }

    return {
        "schema": "generativeqc.physical-constants",
        "schema_version": 1,
        "standard": "CODATA 2022",
        "upstream": {
            "source": "NIST CODATA 2022 Fundamental Physical Constants",
            "url": "https://physics.nist.gov/cuu/Constants/Table/allascii.txt",
            "license": "Public-Domain-US-Government",
            "allascii_sha256": _sha256(codata_path),
        },
        "fundamental": dict(sorted(entries.items())),
        "derived": dict(sorted(derived.items())),
    }


def _load_python_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load Python data module {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Elements with no IUPAC CIAAW standard atomic weight (radioactive elements with
# no stable terrestrial isotopes; PySCF fills MASSES with isotope fallbacks to
# avoid NaNs, which must not be published as CIAAW standard atomic weights).
NO_STANDARD_ATOMIC_WEIGHT_Z: frozenset[int] = frozenset(
    {43, 61, 84, 85, 86, 87, 88, 89, *range(93, 119)}
)


def build_isotopes_payload(
    nist_weights_path: Path, pyscf_elements_path: Path
) -> dict[str, Any]:
    """Combine NIST SRD144 nuclide masses with IUPAC standard atomic weights (Z=1..118)."""
    nist_mod = _load_python_module(nist_weights_path, "_nist_weights")
    pyscf_mod = _load_python_module(pyscf_elements_path, "_pyscf_elements")
    naw = nist_mod.nist_2011_atomic_weights
    std_masses = pyscf_mod.MASSES

    # Collect per-element isotope maps and principal isotope (EA == symbol).
    per_symbol_isotopes: dict[str, dict[int, float]] = {sym: {} for sym in SYMBOLS}
    principal_mass: dict[str, tuple[int, float]] = {}

    for ee, ea, a_num, mass_str in zip(
        naw["_EE"], naw["EA"], naw["A"], naw["mass"], strict=True
    ):
        if ee not in per_symbol_isotopes:
            continue
        mass_val = float(mass_str)
        a_int = int(a_num)
        if ea == ee:
            principal_mass[ee] = (a_int, mass_val)
        elif ea in ("D", "T") or ea == f"{ee}{a_int}":
            per_symbol_isotopes[ee][a_int] = mass_val

    # Oganesson (Z=118) is absent from 2011 SRD144; fill from IUPAC/AME2020 (294Og).
    if "Og" not in principal_mass:
        og_mass = float(std_masses[118])
        principal_mass["Og"] = (294, og_mass)
        per_symbol_isotopes["Og"][294] = og_mass

    elements_out: list[dict[str, Any]] = []
    for z, sym in enumerate(SYMBOLS, start=1):
        p_a, p_mass = principal_mass[sym]
        iso_map = {
            str(a): per_symbol_isotopes[sym][a]
            for a in sorted(per_symbol_isotopes[sym])
        }
        elements_out.append(
            {
                "atomic_number": z,
                "symbol": sym,
                "standard_atomic_weight": None
                if z in NO_STANDARD_ATOMIC_WEIGHT_Z
                else float(std_masses[z]),
                "most_abundant_mass_number": p_a,
                "most_abundant_isotope_mass": p_mass,
                "isotopes": iso_map,
            }
        )

    return {
        "schema": "generativeqc.atomic-masses-isotopes",
        "schema_version": 1,
        "units": "dalton",
        "upstream": {
            "nuclide_masses": {
                "source": "NIST SRD144 via MolSSI/QCElemental",
                "repository": "https://github.com/MolSSI/QCElemental",
                "revision": "90fda8fa100444da90b47c316a600130af3f1dc4",
                "path": "qcelemental/data/nist_2011_atomic_weights.py",
                "license": "BSD-3-Clause",
                "sha256": _sha256(nist_weights_path),
            },
            "standard_atomic_weights": {
                "source": "IUPAC CIAAW standard atomic weights via PySCF v2.14.0",
                "repository": "https://github.com/pyscf/pyscf",
                "revision": "v2.14.0",
                "path": "pyscf/data/elements.py",
                "license": "Apache-2.0",
                "sha256": _sha256(pyscf_elements_path),
            },
        },
        "elements": elements_out,
    }


def render_constants_hpp(payload: dict[str, Any]) -> str:
    """Emit header-only C++20 constexpr CODATA 2022 constants."""
    f = {k: v["value"] for k, v in payload["fundamental"].items()}
    d = payload["derived"]
    sha = payload["upstream"]["allascii_sha256"]
    return f"""// Generated by tools/parameters/import_codata_and_isotopes.py; do not edit.
// Source: NIST CODATA 2022 (allascii.txt, sha256={sha}).
// Note: Method-pinned historical constants (such as xTB eV/Eh or X2C alpha)
// remain owned by their respective method headers for oracle parity.
#pragma once

namespace generativeqc::constants::codata2022 {{

inline constexpr const char* kStandard = "CODATA 2022";
inline constexpr const char* kSourceSha256 = "{sha}";

// Exact SI 2019 definitions and NIST CODATA 2022 fundamental values
inline constexpr double kSpeedOfLightMS = {f["speed_of_light_m_s"]:.17g};
inline constexpr double kPlanckJS = {f["planck_j_s"]:.17g};
inline constexpr double kReducedPlanckJS = {d["reduced_planck_j_s"]:.17g};
inline constexpr double kElementaryChargeC = {f["elementary_charge_c"]:.17g};
inline constexpr double kBoltzmannJK = {f["boltzmann_j_k"]:.17g};
inline constexpr double kAvogadroMolInv = {f["avogadro_mol_inv"]:.17g};
inline constexpr double kMolarGasConstantJMolK = {d["molar_gas_constant_j_mol_k"]:.17g};
inline constexpr double kBohrRadiusM = {f["bohr_radius_m"]:.17g};
inline constexpr double kHartreeEnergyJ = {f["hartree_energy_j"]:.17g};
inline constexpr double kElectronMassKg = {f["electron_mass_kg"]:.17g};
inline constexpr double kElectronMassU = {f["electron_mass_u"]:.17g};
inline constexpr double kProtonMassKg = {f["proton_mass_kg"]:.17g};
inline constexpr double kProtonMassU = {f["proton_mass_u"]:.17g};
inline constexpr double kDaltonKg = {f["dalton_kg"]:.17g};
inline constexpr double kFineStructureConstant = {f["fine_structure_constant"]:.17g};
inline constexpr double kInverseFineStructureConstant = {f["inverse_fine_structure_constant"]:.17g};
inline constexpr double kRydbergInvM = {f["rydberg_inv_m"]:.17g};

// Derived quantum-chemistry conversion factors
inline constexpr double kBohrToAngstrom = {d["bohr_to_angstrom"]:.17g};
inline constexpr double kAngstromToBohr = {d["angstrom_to_bohr"]:.17g};
inline constexpr double kHartreeToEv = {d["hartree_to_ev"]:.17g};
inline constexpr double kEvToHartree = {d["ev_to_hartree"]:.17g};
inline constexpr double kHartreeToKjMol = {d["hartree_to_kj_mol"]:.17g};
inline constexpr double kHartreeToKcalMol = {d["hartree_to_kcal_mol"]:.17g};
inline constexpr double kHartreeToCm1 = {d["hartree_to_cm1"]:.17g};
inline constexpr double kHartreeToKelvin = {d["hartree_to_kelvin"]:.17g};
inline constexpr double kSpeedOfLightAu = {d["speed_of_light_au"]:.17g};
inline constexpr double kDaltonToElectronMass = {d["dalton_to_electron_mass"]:.17g};
inline constexpr double kHessianAuToCm1 = {d["hessian_au_to_cm1"]:.17g};
inline constexpr double kAuDipoleToDebye = {d["au_dipole_to_debye"]:.17g};

}}  // namespace generativeqc::constants::codata2022
"""


def render_isotopes_hpp(payload: dict[str, Any]) -> str:
    """Emit header-only C++20 constexpr Z=1..118 atomic weight & principal isotope tables."""
    elems = payload["elements"]
    std_vals = ",\n    ".join(
        "0.0"
        if e["standard_atomic_weight"] is None
        else f"{e['standard_atomic_weight']:.17g}"
        for e in elems
    )
    iso_vals = ",\n    ".join(f"{e['most_abundant_isotope_mass']:.17g}" for e in elems)
    mass_nums = ", ".join(str(e["most_abundant_mass_number"]) for e in elems)
    return f"""// Generated by tools/parameters/import_codata_and_isotopes.py; do not edit.
// Sources: NIST SRD144 (nuclide masses) + IUPAC CIAAW (standard atomic weights).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace generativeqc::molecule {{

inline constexpr std::size_t kMaxAtomicNumber = 118u;

// IUPAC CIAAW standard atomic weights in Daltons, indexed by (Z - 1) for Z = 1..118.
// Entries are 0.0 when an element has no CIAAW standard atomic weight (e.g. Tc, Pm,
// Po..Ac, Np..Og); use kMostAbundantIsotopeMasses for principal nuclide masses.
inline constexpr std::array<double, kMaxAtomicNumber> kStandardAtomicWeights{{
    {std_vals}
}};

// NIST SRD144 principal-isotope atomic masses in Daltons, indexed by (Z - 1).
inline constexpr std::array<double, kMaxAtomicNumber> kMostAbundantIsotopeMasses{{
    {iso_vals}
}};

// Principal-isotope mass numbers A, indexed by (Z - 1) for Z = 1..118.
inline constexpr std::array<std::uint16_t, kMaxAtomicNumber> kMostAbundantMassNumbers{{
    {mass_nums}
}};

constexpr double standard_atomic_weight(int atomic_number) noexcept {{
  if (atomic_number < 1 || atomic_number > static_cast<int>(kMaxAtomicNumber)) return 0.0;
  return kStandardAtomicWeights[static_cast<std::size_t>(atomic_number - 1)];
}}

constexpr double most_abundant_isotope_mass(int atomic_number) noexcept {{
  if (atomic_number < 1 || atomic_number > static_cast<int>(kMaxAtomicNumber)) return 0.0;
  return kMostAbundantIsotopeMasses[static_cast<std::size_t>(atomic_number - 1)];
}}

}}  // namespace generativeqc::molecule
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codata-allascii", type=Path, required=True)
    parser.add_argument("--nist-weights", type=Path, required=True)
    parser.add_argument("--pyscf-elements", type=Path, required=True)
    args = parser.parse_args()

    codata_payload = build_codata_payload(args.codata_allascii)
    isotopes_payload = build_isotopes_payload(args.nist_weights, args.pyscf_elements)

    CONSTANTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    CONSTANTS_JSON.write_text(
        json.dumps(codata_payload, indent=2) + "\n", encoding="utf-8"
    )
    ISOTOPES_JSON.write_text(
        json.dumps(isotopes_payload, indent=2) + "\n", encoding="utf-8"
    )
    CONSTANTS_HPP.write_text(render_constants_hpp(codata_payload), encoding="utf-8")
    ISOTOPES_HPP.write_text(render_isotopes_hpp(isotopes_payload), encoding="utf-8")
    print(
        f"Wrote CODATA 2022 ({len(codata_payload['fundamental'])} fundamental, "
        f"{len(codata_payload['derived'])} derived) and "
        f"{len(isotopes_payload['elements'])} elements."
    )


if __name__ == "__main__":
    main()
