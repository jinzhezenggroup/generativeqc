"""Offline NIST CODATA 2022 fundamental physical constants and unit conversions.

Values are loaded from the bundled, SHA-256-tracked JSON snapshot generated
from NIST's official CODATA 2022 ``allascii.txt`` table. Method-pinned
historical constants (such as xTB's ``27.21138505`` eV/Eh or X2C's speed of
light) remain owned by their respective methods to preserve oracle parity.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

_DATA_PATH = Path(__file__).resolve().parent / "data/constants_codata_2022.json"


@lru_cache(maxsize=1)
def _load_codata_2022() -> dict[str, Any]:
    payload = json.loads(_DATA_PATH.read_text(encoding="utf-8"))
    if (
        payload.get("schema") != "generativeqc.physical-constants"
        or payload.get("schema_version") != 1
    ):
        raise ValueError("unsupported physical constants snapshot schema")
    return payload


_PAYLOAD = _load_codata_2022()
_FUNDAMENTAL = {k: float(v["value"]) for k, v in _PAYLOAD["fundamental"].items()}
_DERIVED = {k: float(v) for k, v in _PAYLOAD["derived"].items()}

CODATA_2022: MappingProxyType[str, float] = MappingProxyType(
    {**_FUNDAMENTAL, **_DERIVED}
)

# Exact SI 2019 & NIST CODATA 2022 fundamental constants
SPEED_OF_LIGHT_M_S: float = _FUNDAMENTAL["speed_of_light_m_s"]
PLANCK_J_S: float = _FUNDAMENTAL["planck_j_s"]
REDUCED_PLANCK_J_S: float = _DERIVED["reduced_planck_j_s"]
ELEMENTARY_CHARGE_C: float = _FUNDAMENTAL["elementary_charge_c"]
BOLTZMANN_J_K: float = _FUNDAMENTAL["boltzmann_j_k"]
AVOGADRO_MOL_INV: float = _FUNDAMENTAL["avogadro_mol_inv"]
MOLAR_GAS_CONSTANT_J_MOL_K: float = _DERIVED["molar_gas_constant_j_mol_k"]
BOHR_RADIUS_M: float = _FUNDAMENTAL["bohr_radius_m"]
HARTREE_ENERGY_J: float = _FUNDAMENTAL["hartree_energy_j"]
ELECTRON_MASS_KG: float = _FUNDAMENTAL["electron_mass_kg"]
ELECTRON_MASS_U: float = _FUNDAMENTAL["electron_mass_u"]
PROTON_MASS_KG: float = _FUNDAMENTAL["proton_mass_kg"]
PROTON_MASS_U: float = _FUNDAMENTAL["proton_mass_u"]
DALTON_KG: float = _FUNDAMENTAL["dalton_kg"]
FINE_STRUCTURE_CONSTANT: float = _FUNDAMENTAL["fine_structure_constant"]
INVERSE_FINE_STRUCTURE_CONSTANT: float = _FUNDAMENTAL["inverse_fine_structure_constant"]
RYDBERG_INV_M: float = _FUNDAMENTAL["rydberg_inv_m"]

# Derived quantum-chemistry conversion factors
BOHR_TO_ANGSTROM: float = _DERIVED["bohr_to_angstrom"]
ANGSTROM_TO_BOHR: float = _DERIVED["angstrom_to_bohr"]
HARTREE_TO_EV: float = _DERIVED["hartree_to_ev"]
EV_TO_HARTREE: float = _DERIVED["ev_to_hartree"]
HARTREE_TO_KJ_MOL: float = _DERIVED["hartree_to_kj_mol"]
HARTREE_TO_KCAL_MOL: float = _DERIVED["hartree_to_kcal_mol"]
HARTREE_TO_CM1: float = _DERIVED["hartree_to_cm1"]
HARTREE_TO_KELVIN: float = _DERIVED["hartree_to_kelvin"]
SPEED_OF_LIGHT_AU: float = _DERIVED["speed_of_light_au"]
DALTON_TO_ELECTRON_MASS: float = _DERIVED["dalton_to_electron_mass"]
HESSIAN_AU_TO_CM1: float = _DERIVED["hessian_au_to_cm1"]
AU_DIPOLE_TO_DEBYE: float = _DERIVED["au_dipole_to_debye"]


def codata_2022() -> MappingProxyType[str, float]:
    """Return the immutable NIST CODATA 2022 physical-constants mapping."""
    return CODATA_2022


def constants_provenance() -> MappingProxyType[str, Any]:
    """Return immutable provenance metadata for the bundled CODATA 2022 snapshot."""
    return MappingProxyType(dict(_PAYLOAD["upstream"]))
