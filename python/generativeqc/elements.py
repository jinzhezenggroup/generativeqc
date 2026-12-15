"""Element identity and electron bookkeeping, independent of bundled basis data."""

import json
import math
import typing
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral
from pathlib import Path

# Names identify nuclei only. Their presence does not advertise an executable
# basis, ECP, relativistic Hamiltonian, or validated transition-metal method.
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
ATOMIC_NUMBERS = {symbol: z for z, symbol in enumerate(SYMBOLS, 1)}


def checked_integer(
    value: typing.Any,
    name: typing.Any,
    *,
    low: typing.Any = 0,
    high: typing.Any = 2**31 - 1,
) -> typing.Any:
    """Reject truncation and overflow before constructing native integer fields."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not low <= value <= high
    ):
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return int(value)


def atomic_number(value: typing.Any) -> typing.Any:
    """Resolve an IUPAC symbol or an exact integer Z without basis lookup."""
    if isinstance(value, str):
        try:
            return ATOMIC_NUMBERS[value.capitalize()]
        except KeyError as error:
            raise ValueError(f"unknown element symbol {value!r}") from error
    return checked_integer(value, "atomic number", low=1, high=118)


@dataclass(frozen=True)
class ElectronState:
    """Nuclei, effective ionic cores and requested occupations are distinct."""

    atomic_numbers: tuple[int, ...]
    nuclear_charges: tuple[int, ...]
    ecp_core_electrons: tuple[int, ...]
    ionic_charge: int
    electron_count: int
    multiplicity: int
    nalpha: int
    nbeta: int


def electron_state(
    atoms: typing.Any,
    *,
    charge: typing.Any = 0,
    multiplicity: typing.Any = 1,
    element_metadata: typing.Any = None,
    electron_count: typing.Any = None,
) -> typing.Any:
    """Compute active electrons including declared ECP cores, without execution.

    A schema can describe an ECP's active-electron count even while capability
    preflight rejects its Hamiltonian. Never pass that metadata through the
    all-electron native ABI by merely modifying the ionic charge.
    """
    from .calculator import Atom

    atoms = tuple(Atom.from_value(a) for a in atoms)
    charge = checked_integer(charge, "ionic charge", low=-(2**31), high=2**31 - 1)
    multiplicity = checked_integer(multiplicity, "multiplicity", low=1, high=2**31 - 1)
    numbers, nuclei, cores = [], [], []
    for atom in atoms:
        z = atomic_number(atom.atomic_number)
        if len(atom.position) != 3 or not all(math.isfinite(v) for v in atom.position):
            raise ValueError("atom coordinates must be three finite Bohr values")
        metadata = (element_metadata or {}).get(z)
        nucleus = z if metadata is None else metadata.nuclear_charge
        core = 0 if metadata is None else metadata.ecp_core_electrons
        numbers.append(z)
        nuclei.append(nucleus)
        cores.append(core)
    if not numbers:
        raise ValueError("electron state requires atoms")
    count = sum(nuclei) - sum(cores) - charge
    checked_integer(count, "active electron count", low=1)
    if electron_count is not None:
        checked_integer(electron_count, "requested electron count", low=1)
        if electron_count != count:
            raise ValueError(
                "requested electron count conflicts with nuclei, ECP cores and ionic charge"
            )
    unpaired = multiplicity - 1
    if unpaired > count or (count - unpaired) % 2:
        raise ValueError(
            "electron count and multiplicity require integer nonnegative spin occupations"
        )
    return ElectronState(
        tuple(numbers),
        tuple(nuclei),
        tuple(cores),
        charge,
        count,
        multiplicity,
        (count + unpaired) // 2,
        (count - unpaired) // 2,
    )


_ISOTOPES_PATH = Path(__file__).resolve().parent / "data/isotopes_nist.json"


@lru_cache(maxsize=1)
def _isotope_table() -> tuple[dict[str, typing.Any], ...]:
    payload = json.loads(_ISOTOPES_PATH.read_text(encoding="utf-8"))
    if (
        payload.get("schema") != "generativeqc.atomic-masses-isotopes"
        or payload.get("schema_version") != 1
    ):
        raise ValueError("unsupported atomic masses/isotopes snapshot schema")
    elements = payload["elements"]
    if len(elements) != 118:
        raise ValueError("isotopes snapshot must contain elements Z=1..118")
    return tuple(elements)


def _resolve_element_and_isotope(
    element: typing.Any, mass_number: int | None = None
) -> tuple[int, int | None]:
    """Resolve an element symbol, Z, or D/T shorthand into (Z, optional A)."""
    checked_a = (
        None
        if mass_number is None
        else checked_integer(mass_number, "mass_number", low=1, high=400)
    )
    if isinstance(element, str):
        key = element.upper()
        if key == "D":
            if checked_a is not None and checked_a != 2:
                raise ValueError("deuterium 'D' conflicts with explicit mass_number")
            return 1, 2
        if key == "T":
            if checked_a is not None and checked_a != 3:
                raise ValueError("tritium 'T' conflicts with explicit mass_number")
            return 1, 3
    z = atomic_number(element)
    return z, checked_a


def standard_atomic_weight(element: typing.Any) -> float:
    """Return the IUPAC CIAAW standard atomic weight in Daltons for element Z or symbol.

    Raises ``ValueError`` for elements without an IUPAC CIAAW standard atomic
    weight (such as Tc, Pm, Po..Ac, and Np..Og); callers needing a mass for
    radioactive elements should use :func:`most_abundant_isotope_mass` or
    :func:`isotope_mass` explicitly.
    """
    z = atomic_number(element)
    record = _isotope_table()[z - 1]
    weight = record["standard_atomic_weight"]
    if weight is None:
        raise ValueError(
            f"element {record['symbol']!r} (Z={z}) has no IUPAC CIAAW standard atomic "
            "weight; use most_abundant_isotope_mass() or isotope_mass() instead"
        )
    return float(weight)


def most_abundant_isotope_mass(element: typing.Any) -> float:
    """Return the NIST SRD144 principal-isotope atomic mass in Daltons."""
    z, explicit_a = _resolve_element_and_isotope(element)
    if explicit_a is not None:
        return isotope_mass(z, explicit_a)
    return float(_isotope_table()[z - 1]["most_abundant_isotope_mass"])


def isotope_mass(element: typing.Any, mass_number: int | None = None) -> float:
    """Return the exact NIST SRD144 nuclide mass in Daltons for (element, A).

    Accepts ``"D"`` and ``"T"`` shorthands for deuterium and tritium. When
    ``mass_number`` is omitted for an ordinary element, returns the principal
    (most abundant) isotope mass.
    """
    z, resolved_a = _resolve_element_and_isotope(element, mass_number)
    record = _isotope_table()[z - 1]
    if resolved_a is None:
        return float(record["most_abundant_isotope_mass"])
    isotopes = record["isotopes"]
    key = str(resolved_a)
    if key not in isotopes:
        raise ValueError(
            f"unknown isotope mass number A={resolved_a} for element {record['symbol']!r} (Z={z})"
        )
    return float(isotopes[key])


def default_atomic_masses(
    atoms: typing.Any, *, mode: str = "most_abundant"
) -> tuple[float, ...]:
    """Return explicit atomic masses in Daltons for a sequence of atoms or elements.

    ``mode`` selects ``"most_abundant"`` (NIST principal isotope mass, standard
    for harmonic vibrational frequencies) or ``"standard"`` (IUPAC abundance-
    weighted standard atomic weight; explicit ``"D"``/``"T"`` isotope symbols
    still resolve to their exact nuclide masses). Callers pass the returned
    tuple explicitly to consumers such as :func:`generativeqc.analyze_harmonic_modes`.
    """
    if isinstance(atoms, (str, bytes)):
        raise TypeError(
            "atoms must be a sequence of atoms or element identifiers, not str/bytes"
        )
    if mode not in ("most_abundant", "standard"):
        raise ValueError("mode must be 'most_abundant' or 'standard'")

    def _lookup(species: typing.Any) -> float:
        if mode == "most_abundant":
            return most_abundant_isotope_mass(species)
        if isinstance(species, str) and species.upper() in ("D", "T"):
            return isotope_mass(species)
        return standard_atomic_weight(species)

    masses: list[float] = []
    for item in atoms:
        if hasattr(item, "atomic_number"):
            masses.append(_lookup(item.atomic_number))
        elif isinstance(item, (tuple, list)) and item:
            masses.append(_lookup(item[0]))
        else:
            masses.append(_lookup(item))
    if not masses:
        raise ValueError("default_atomic_masses requires at least one atom")
    return tuple(masses)
