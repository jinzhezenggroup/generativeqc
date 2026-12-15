"""Offline implicit-solvent parameter and atomic cavity-radius registry.

Provides pinned, immutable solvent descriptors (static dielectric constant,
refractive index, optical dielectric, and Minnesota SMD Abraham descriptors)
plus Bondi-Mantina, COSMO, and D3 van der Waals cavity radii imported offline
from ``tblite/tblite`` (LGPL-3.0-or-later).

This module supplies audited physical parameter data only; it does not claim
execution support for continuum solvation models on any SCF backend.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .constants import ANGSTROM_TO_BOHR
from .elements import atomic_number

_DATA_PATH = Path(__file__).resolve().parent / "data/solvation/solvents.json"

# Extra conventional chemistry abbreviations not in tblite's Fortran table.
_EXTRA_ALIASES: dict[str, str] = {
    "dcm": "methylenechloride",
    "meoh": "methanol",
    "etoh": "ethanol",
    "ccl4": "carbontet",
    "acn": "acetonitrile",
    "ch3cn": "acetonitrile",
    "et2o": "diethylether",
}


@dataclass(frozen=True)
class SolventSpec:
    """Immutable continuum-solvent parameter record (Minnesota SMD / CPCM).

    Field units and conventions follow ``tblite`` / Minnesota SMD:
      - ``dielectric``: static relative permittivity (dimensionless).
      - ``refractive_index``: optical refractive index ``n`` (dimensionless).
      - ``optical_dielectric``: optical permittivity ``n**2`` (dimensionless).
      - ``abraham_acidity`` / ``abraham_basicity``: Abraham hydrogen-bond
        acidity ``alpha`` and basicity ``beta`` (dimensionless).
      - ``surface_tension``: macroscopic surface tension ``gamma`` in
        Minnesota SMD units (``cal mol^-1 Angstrom^-2``).
      - ``aromaticity_squared``: squared aromaticity fraction ``phi**2``
        (dimensionless), matching ``tblite``'s ``phi2`` column directly.
      - ``halogenicity_squared``: squared electronegative halogenicity fraction
        ``psi**2`` (dimensionless), matching ``tblite``'s ``psi2`` column.
    """

    name: str
    dielectric: float
    refractive_index: float
    optical_dielectric: float
    abraham_acidity: float
    abraham_basicity: float
    surface_tension: float
    aromaticity_squared: float
    halogenicity_squared: float


@lru_cache(maxsize=1)
def _load_solvation_data() -> dict[str, Any]:
    payload = json.loads(_DATA_PATH.read_text(encoding="utf-8"))
    if (
        payload.get("schema") != "generativeqc.solvation-parameters"
        or payload.get("schema_version") != 1
    ):
        raise ValueError("unsupported solvation parameter snapshot schema")
    return payload


def _normalize_solvent_key(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("solvent name must be a nonempty string")
    return re.sub(r"[\s,\-_]+", "", name.strip().lower())


def available_solvents() -> tuple[str, ...]:
    """Return the sorted tuple of canonical solvent names in the offline registry."""
    return tuple(sorted(_load_solvation_data()["solvents"]))


def get_solvent(name: str) -> SolventSpec:
    """Resolve a canonical solvent name or common alias into an immutable SolventSpec."""
    key = _normalize_solvent_key(name)
    data = _load_solvation_data()
    solvents = data["solvents"]
    aliases = data["aliases"]
    canonical = solvents.get(key)
    if canonical is None:
        mapped = aliases.get(key) or _EXTRA_ALIASES.get(key)
        if mapped is not None:
            canonical = solvents.get(mapped)
    if canonical is None:
        raise KeyError(f"unknown solvent {name!r}")
    return SolventSpec(**canonical)


def cavity_radius_angstrom(element: Any, *, model: str = "bondi") -> float:
    """Return the atomic van der Waals cavity radius in Ångström for ``model``.

    Supported models are ``"bondi"`` (Mantina-Bondi 2009), ``"cosmo"`` (COSMO
    optimized radii), and ``"d3"`` (Grimme D3 homoatomic radii). Raises
    ``ValueError`` when an element has no tabulated radius in the chosen model.
    """
    if model not in ("bondi", "cosmo", "d3"):
        raise ValueError(
            f"unsupported cavity radius model {model!r}; expected 'bondi', 'cosmo', or 'd3'"
        )
    z = atomic_number(element)
    table = _load_solvation_data()["cavity_radii_angstrom"][model]
    if z > len(table) or table[z - 1] is None:
        raise ValueError(
            f"cavity radius model {model!r} does not tabulate atomic number Z={z}"
        )
    return float(table[z - 1])


def cavity_radius_bohr(element: Any, *, model: str = "bondi") -> float:
    """Return the atomic van der Waals cavity radius in Bohr (CODATA 2022)."""
    return cavity_radius_angstrom(element, model=model) * ANGSTROM_TO_BOHR


def solvation_provenance() -> MappingProxyType[str, Any]:
    """Return immutable upstream provenance metadata for the solvation registry."""
    return MappingProxyType(dict(_load_solvation_data()["upstream"]))
