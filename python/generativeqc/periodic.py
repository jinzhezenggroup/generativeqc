"""Public periodic-boundary cell, metadata, and capability contracts.

This module defines the user-facing ``Cell`` system contract separately from
``Calculator`` method identity, together with structured result metadata and
endpoint-specific periodic capability records. It builds directly on the
backend-neutral lattice representation in ``generativeqc_compiler.periodic``
and does not admit periodic calculation execution by itself.
"""

from __future__ import annotations

import ctypes
import math
import threading
import typing
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
from generative_compiler.common.provenance import canonical_hash
from generativeqc_compiler.periodic import (
    DEFAULT_MAX_IMAGE_CANDIDATES,
    PeriodicCell,
    PeriodicSystem,
)

from ._api_types import Atom
from .elements import atomic_number as _element_number

if typing.TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from ._api_types import MethodCapabilities

__all__ = [
    "BandStructureResult",
    "Cell",
    "DensityOfStatesResult",
    "KPointSampling",
    "OccupationMetadata",
    "PeriodicCapabilities",
    "PeriodicMetadata",
    "PeriodicState",
    "StressConvention",
]

_CELL_PAYLOAD_SCHEMA = "generativeqc.public-cell.v1"
_KPOINTS_PAYLOAD_SCHEMA = "generativeqc.periodic-kpoints.v1"
_METADATA_PAYLOAD_SCHEMA = "generativeqc.periodic-metadata.v1"

_ALLOWED_KPOINT_MODES = frozenset(
    {"gamma", "monkhorst_pack", "gamma_centered", "explicit"}
)
_ALLOWED_OCCUPATION_SCHEMES = frozenset(
    {"fixed", "fermi_dirac", "gaussian", "methfessel_paxton"}
)
_ALLOWED_OCCUPATION_OBJECTIVES = frozenset(
    {"internal_energy", "mermin_free_energy", "extrapolated_zero_smearing"}
)
_ALLOWED_PERIODIC_PROPERTIES = frozenset({"energy", "forces", "stress"})
_ALLOWED_PERIODIC_BACKENDS = frozenset({"cpu", "cuda"})
_ALLOWED_PERIODIC_DIMENSIONALITIES = frozenset({3})

_CANONICAL_STRESS_DEFINITION = "cauchy_dE_depsilon_over_volume"
_CANONICAL_STRESS_UNITS = "Hartree/Bohr^3"
_CANONICAL_STRESS_SIGN = "positive_dE_depsilon"
_CANONICAL_LATTICE_DERIVATIVE_UNITS = "Hartree/Bohr"
# Exact CODATA 2018 Boltzmann constant k_B in Hartree / Kelvin (1.380649e-23 J/K / E_h).
_KB_HARTREE_PER_KELVIN = 3.1668115634556076e-6


def _strict_bool(value: typing.Any, *, label: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{label} must be a bool")
    return value


def _strict_int(
    value: typing.Any,
    *,
    label: str,
    minimum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{label} must be an integer")
    integer = int(value)
    if minimum is not None and integer < minimum:
        raise ValueError(f"{label} must be >= {minimum}")
    return integer


def _finite_real_scalar(
    value: typing.Any,
    *,
    label: str,
    nonnegative: bool = False,
    positive: bool = False,
) -> float:
    if isinstance(value, (bool, str, bytes)) or np.iscomplexobj(value):
        raise TypeError(f"{label} must be a real scalar")
    array = np.asarray(value)
    if array.shape != ():
        raise TypeError(f"{label} must be a real scalar")
    try:
        scalar = float(array)
    except (TypeError, ValueError, OverflowError) as error:
        raise TypeError(f"{label} must be a real scalar") from error
    if not math.isfinite(scalar):
        raise ValueError(f"{label} must be finite")
    if positive and scalar <= 0.0:
        raise ValueError(f"{label} must be positive")
    if nonnegative and scalar < 0.0:
        raise ValueError(f"{label} must be nonnegative")
    return scalar


def _vector3_tuple(value: typing.Any, *, label: str) -> tuple[float, float, float]:
    if np.iscomplexobj(value):
        raise ValueError(f"{label} must be real")
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise TypeError(f"{label} must be numeric") from error
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must be a finite length-3 vector")
    return (float(array[0]), float(array[1]), float(array[2]))


def _coords_array(value: typing.Any, *, label: str) -> tuple[np.ndarray, bool]:
    """Validate one (3,) point or a batch (N, 3) of finite real coordinates."""
    if np.iscomplexobj(value):
        raise ValueError(f"{label} must be real")
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise TypeError(f"{label} must be numeric") from error
    if array.ndim == 1 and array.shape == (3,):
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{label} must be finite")
        return array.copy(), True
    if array.ndim == 2 and array.shape[1] == 3:
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{label} must be finite")
        return array.copy(), False
    raise ValueError(f"{label} must have shape (3,) or (N, 3)")


def _normalize_atom_entry(
    entry: Atom | tuple[str | int, Sequence[float]],
) -> Atom:
    """Normalize one public Atom or ``(element, position_bohr)`` tuple."""
    if isinstance(entry, Atom):
        return entry
    if isinstance(entry, (str, bytes)):
        raise TypeError("each atom must be an Atom or (element, position) pair")
    try:
        element, position = entry
    except (TypeError, ValueError) as error:
        raise TypeError(
            "each atom must be an Atom or (element, position) pair"
        ) from error
    if isinstance(element, (bool, np.bool_)):
        raise TypeError("atomic number must not be a boolean")
    z = _element_number(element)
    xyz = _vector3_tuple(position, label="atom position")
    return Atom(z, xyz)


@dataclass(frozen=True)
class Cell:
    """Immutable 3-D periodic atomic system in Bohr coordinates.

    ``Cell`` separates periodic boundary-condition geometry from ``Calculator``
    method identity. Direct lattice vectors ``a``, ``b``, and ``c`` are stored
    as rows in Bohr such that a fractional row vector ``u`` maps to Cartesian
    coordinates as ``u @ lattice``. Atomic positions are stored verbatim in
    unwrapped Cartesian Bohr coordinates in input order; constructing or
    updating a ``Cell`` never implicitly wraps or reorders atoms.

    Partial periodic boundary conditions (0-D, 1-D, or 2-D ``pbc`` tuples) are
    explicitly rejected with ``NotImplementedError`` rather than silently
    treated as 3-D periodic. Constructing a ``Cell`` does not by itself admit
    periodic electronic-structure execution; see :ref:`python-periodic-values`,
    :ref:`python-periodic-errors`, and :ref:`python-periodic-ownership`.
    """

    atoms: typing.Any
    lattice: typing.Any
    pbc: tuple[bool, bool, bool] = (True, True, True)
    units: str = "Bohr"
    charge: int = 0
    multiplicity: int = 1
    geometry_generation: int = 0
    cell_generation: int = 0
    _system: PeriodicSystem = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate atoms, direct lattice, PBC flags, units, and generations."""
        if isinstance(self.atoms, (str, bytes, Cell)):
            raise TypeError("atoms must be a non-empty iterable of atoms")
        try:
            raw_atoms = tuple(self.atoms)
        except TypeError as error:
            raise TypeError("atoms must be a non-empty iterable of atoms") from error
        if not raw_atoms:
            raise ValueError("at least one atom is required")

        normalized_atoms = tuple(_normalize_atom_entry(atom) for atom in raw_atoms)
        charge = _strict_int(self.charge, label="charge")
        multiplicity = _strict_int(self.multiplicity, label="multiplicity", minimum=1)
        geometry_generation = _strict_int(
            self.geometry_generation, label="geometry_generation", minimum=0
        )
        cell_generation = _strict_int(
            self.cell_generation, label="cell_generation", minimum=0
        )

        periodic_cell = PeriodicCell(
            lattice=self.lattice,
            periodic_axes=self.pbc,
            units=self.units,
        )
        periodic_system = PeriodicSystem(
            cell=periodic_cell,
            atomic_numbers=tuple(atom.atomic_number for atom in normalized_atoms),
            positions_bohr=tuple(atom.position for atom in normalized_atoms),
            charge=charge,
            spin=multiplicity - 1,
            geometry_generation=geometry_generation,
            cell_generation=cell_generation,
        )

        object.__setattr__(self, "atoms", normalized_atoms)
        object.__setattr__(self, "lattice", periodic_cell.lattice)
        object.__setattr__(self, "pbc", periodic_cell.periodic_axes)
        object.__setattr__(self, "units", periodic_cell.units)
        object.__setattr__(self, "charge", charge)
        object.__setattr__(self, "multiplicity", multiplicity)
        object.__setattr__(self, "geometry_generation", geometry_generation)
        object.__setattr__(self, "cell_generation", cell_generation)
        object.__setattr__(self, "_system", periodic_system)

    @classmethod
    def from_fractional(
        cls,
        atoms: Iterable[tuple[str | int, Sequence[float]]],
        lattice: typing.Any,
        *,
        pbc: tuple[bool, bool, bool] = (True, True, True),
        units: str = "Bohr",
        charge: int = 0,
        multiplicity: int = 1,
    ) -> Cell:
        """Construct a ``Cell`` from ``(element, fractional_coords)`` pairs.

        Fractional coordinates are mapped to Cartesian Bohr via ``u @ lattice``
        without wrapping. Validates the lattice and PBC contract identically to
        ``Cell(...)`` and returns a detached immutable ``Cell``.
        """
        if isinstance(atoms, (str, bytes, Cell)):
            raise TypeError(
                "atoms must be a non-empty iterable of (element, fractional) pairs"
            )
        periodic_cell = PeriodicCell(lattice=lattice, periodic_axes=pbc, units=units)
        try:
            raw_atoms = tuple(atoms)
        except TypeError as error:
            raise TypeError(
                "atoms must be a non-empty iterable of (element, fractional) pairs"
            ) from error
        if not raw_atoms:
            raise ValueError("at least one atom is required")

        cartesian_atoms: list[Atom] = []
        for entry in raw_atoms:
            if isinstance(entry, (str, bytes, Atom)):
                raise TypeError(
                    "each fractional atom must be an (element, fractional) pair"
                )
            try:
                element, fractional = entry
            except (TypeError, ValueError) as error:
                raise TypeError(
                    "each fractional atom must be an (element, fractional) pair"
                ) from error
            if isinstance(element, (bool, np.bool_)):
                raise TypeError("atomic number must not be a boolean")
            z = _element_number(element)
            xyz = periodic_cell.fractional_to_cartesian(fractional)
            cartesian_atoms.append(Atom(z, xyz))

        return cls(
            atoms=tuple(cartesian_atoms),
            lattice=periodic_cell.lattice,
            pbc=periodic_cell.periodic_axes,
            units=periodic_cell.units,
            charge=charge,
            multiplicity=multiplicity,
        )

    @property
    def atomic_numbers(self) -> tuple[int, ...]:
        """Return atomic numbers in input atom order."""
        return self._system.atomic_numbers

    @property
    def positions(self) -> np.ndarray:
        """Return a fresh detached ``(natoms, 3)`` float64 array in Bohr."""
        return np.asarray(self._system.positions_bohr, dtype=np.float64).copy()

    @property
    def lattice_matrix(self) -> np.ndarray:
        """Return a fresh detached ``(3, 3)`` float64 row-vector lattice in Bohr."""
        return np.asarray(self._system.cell.lattice, dtype=np.float64).copy()

    @property
    def reciprocal_lattice(self) -> np.ndarray:
        """Return a fresh detached ``(3, 3)`` reciprocal lattice satisfying ``A @ B.T = 2*pi*I``."""
        return np.asarray(self._system.cell.reciprocal_lattice, dtype=np.float64).copy()

    @property
    def volume(self) -> float:
        """Return the positive unit-cell volume in Bohr^3."""
        return self._system.cell.volume

    @property
    def spin(self) -> int:
        """Return the number of unpaired electrons ``2S = multiplicity - 1``."""
        return self._system.spin

    @property
    def periodic_cell(self) -> PeriodicCell:
        """Return the underlying backend-neutral ``PeriodicCell`` contract."""
        return self._system.cell

    @property
    def periodic_system(self) -> PeriodicSystem:
        """Return the underlying backend-neutral ``PeriodicSystem`` contract."""
        return self._system

    @property
    def geometry_identity(self) -> str:
        """Return the canonical unwrapped atom/position hash independent of the cell."""
        return self._system.geometry_identity

    @property
    def cell_identity(self) -> str:
        """Return the canonical direct-lattice and PBC hash."""
        return self._system.cell_identity

    @property
    def identity(self) -> str:
        """Return the canonical scientific hash of geometry, cell, charge, and spin."""
        return self._system.identity

    @property
    def prepared_identity(self) -> str:
        """Return the cache-invalidation hash including geometry and cell generations."""
        return self._system.prepared_identity

    def fractional_to_cartesian(self, coordinates: typing.Any) -> np.ndarray:
        """Map ``(3,)`` or ``(N, 3)`` fractional coordinates to Cartesian Bohr.

        Returns a fresh detached float64 NumPy array without mutating this
        ``Cell``. Raises ``TypeError`` or ``ValueError`` for non-numeric,
        complex, non-finite, or wrong-shape inputs.
        """
        array, is_single = _coords_array(coordinates, label="fractional coordinates")
        if is_single:
            return np.asarray(
                self._system.cell.fractional_to_cartesian(array), dtype=np.float64
            )
        mapped = array @ np.asarray(self._system.cell.lattice, dtype=np.float64)
        if not np.all(np.isfinite(mapped)):
            raise ValueError("Cartesian coordinates must be finite")
        return mapped

    def cartesian_to_fractional(self, coordinates: typing.Any) -> np.ndarray:
        """Map ``(3,)`` or ``(N, 3)`` Cartesian Bohr coordinates to fractional coordinates.

        Returns a fresh detached float64 NumPy array without mutating this
        ``Cell``. Raises ``TypeError`` or ``ValueError`` for non-numeric,
        complex, non-finite, or wrong-shape inputs.
        """
        array, is_single = _coords_array(coordinates, label="Cartesian coordinates")
        if is_single:
            return np.asarray(
                self._system.cell.cartesian_to_fractional(array), dtype=np.float64
            )
        inverse = np.linalg.inv(np.asarray(self._system.cell.lattice, dtype=np.float64))
        mapped = array @ inverse
        if not np.all(np.isfinite(mapped)):
            raise ValueError("fractional coordinates must be finite")
        return mapped

    def wrap_fractional(self, coordinates: typing.Any) -> np.ndarray:
        """Explicitly wrap ``(3,)`` or ``(N, 3)`` fractional coordinates into ``[0, 1)^3``.

        Does not mutate this ``Cell`` or change public atom identity.
        """
        array, is_single = _coords_array(coordinates, label="fractional coordinates")
        if is_single:
            return np.asarray(
                self._system.cell.wrap_fractional(array), dtype=np.float64
            )
        wrapped = array - np.floor(array)
        wrapped[wrapped == 1.0] = 0.0
        if not np.all(np.isfinite(wrapped)):
            raise ValueError("wrapped fractional coordinates must be finite")
        return wrapped

    def wrap_cartesian(self, coordinates: typing.Any) -> np.ndarray:
        """Explicitly wrap ``(3,)`` or ``(N, 3)`` Cartesian Bohr coordinates into the unit cell.

        Does not mutate this ``Cell`` or change public atom identity.
        """
        array, is_single = _coords_array(coordinates, label="Cartesian coordinates")
        if is_single:
            return np.asarray(self._system.cell.wrap_cartesian(array), dtype=np.float64)
        return self.fractional_to_cartesian(
            self.wrap_fractional(self.cartesian_to_fractional(array))
        )

    def lattice_image_offsets(
        self,
        cutoff_bohr: typing.Any,
        *,
        max_candidates: int = DEFAULT_MAX_IMAGE_CANDIDATES,
    ) -> tuple[tuple[int, int, int], ...]:
        """Enumerate integer lattice offsets ``n`` with ``||n @ lattice|| <= cutoff_bohr``.

        Delegates to ``PeriodicCell.lattice_image_offsets`` with deterministic
        lexicographic ordering and bounded search-box safety checks. Does not
        wrap or mutate stored atoms.
        """
        return self._system.cell.lattice_image_offsets(
            cutoff_bohr, max_candidates=max_candidates
        )

    def with_positions(self, positions_bohr: typing.Any) -> Cell:
        """Return a new ``Cell`` with updated unwrapped Bohr positions.

        Increments ``geometry_generation`` by 1 while keeping ``cell_generation``
        and the lattice unchanged. Never wraps or reorders atoms.
        """
        updated_system = self._system.with_positions(positions_bohr)
        updated_atoms = tuple(
            Atom(z, pos)
            for z, pos in zip(
                updated_system.atomic_numbers,
                updated_system.positions_bohr,
                strict=True,
            )
        )
        return Cell(
            atoms=updated_atoms,
            lattice=self.lattice,
            pbc=self.pbc,
            units=self.units,
            charge=self.charge,
            multiplicity=self.multiplicity,
            geometry_generation=updated_system.geometry_generation,
            cell_generation=updated_system.cell_generation,
        )

    def with_lattice(
        self,
        lattice: typing.Any,
        *,
        scale_positions: bool = False,
    ) -> Cell:
        """Return a new ``Cell`` with an updated 3x3 row-vector lattice in Bohr.

        Increments ``cell_generation`` by 1. When ``scale_positions=False``
        (default), unwrapped Cartesian Bohr coordinates and
        ``geometry_generation`` are preserved verbatim. When
        ``scale_positions=True``, fractional coordinates are mapped onto the
        new lattice and ``geometry_generation`` is also incremented by 1.
        """
        scale = _strict_bool(scale_positions, label="scale_positions")
        new_periodic_cell = PeriodicCell(
            lattice=lattice, periodic_axes=self.pbc, units=self.units
        )
        updated_system = self._system.with_cell(new_periodic_cell)
        if scale:
            fractional = self.cartesian_to_fractional(self.positions)
            scaled_positions = fractional @ np.asarray(
                new_periodic_cell.lattice, dtype=np.float64
            )
            updated_system = updated_system.with_positions(scaled_positions)
        updated_atoms = tuple(
            Atom(z, pos)
            for z, pos in zip(
                updated_system.atomic_numbers,
                updated_system.positions_bohr,
                strict=True,
            )
        )
        return Cell(
            atoms=updated_atoms,
            lattice=new_periodic_cell.lattice,
            pbc=self.pbc,
            units=self.units,
            charge=self.charge,
            multiplicity=self.multiplicity,
            geometry_generation=updated_system.geometry_generation,
            cell_generation=updated_system.cell_generation,
        )

    def make_supercell(self, size: Sequence[int]) -> Cell:
        """Construct an ``(nx, ny, nz)`` periodic supercell in deterministic cell-major order.

        Cell ``(0, 0, 0)`` occupies indices ``0 .. len(self.atoms) - 1`` and
        subsequent unit cells follow lexicographic ``(ix, iy, iz)`` order with
        lattice rows ``(nx * a, ny * b, nz * c)``.
        """
        raw = tuple(size)
        if len(raw) != 3:
            raise ValueError("supercell size must have exactly three positive ints")
        nx = _strict_int(raw[0], label="size[0]", minimum=1)
        ny = _strict_int(raw[1], label="size[1]", minimum=1)
        nz = _strict_int(raw[2], label="size[2]", minimum=1)
        lat = self.lattice_matrix
        new_lattice = np.array(
            [nx * lat[0], ny * lat[1], nz * lat[2]], dtype=np.float64
        )
        supercell_atoms: list[Atom] = []
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    shift = ix * lat[0] + iy * lat[1] + iz * lat[2]
                    for atom in self.atoms:
                        pos = np.asarray(atom.position, dtype=np.float64) + shift
                        supercell_atoms.append(
                            Atom(
                                atom.atomic_number,
                                (float(pos[0]), float(pos[1]), float(pos[2])),
                            )
                        )
        return Cell(
            atoms=tuple(supercell_atoms),
            lattice=new_lattice,
            pbc=self.pbc,
            units=self.units,
            charge=self.charge * nx * ny * nz,
            multiplicity=1 + (self.multiplicity - 1) * nx * ny * nz,
        )

    def to_payload(self) -> dict[str, object]:
        """Return a detached, JSON-serializable dictionary describing this ``Cell``."""
        return {
            "schema": _CELL_PAYLOAD_SCHEMA,
            "atomic_numbers": list(self.atomic_numbers),
            "positions_bohr": [list(atom.position) for atom in self.atoms],
            "lattice_bohr": [list(row) for row in self.lattice],
            "pbc": list(self.pbc),
            "units": self.units,
            "charge": self.charge,
            "multiplicity": self.multiplicity,
            "geometry_generation": self.geometry_generation,
            "cell_generation": self.cell_generation,
            "geometry_identity": self.geometry_identity,
            "cell_identity": self.cell_identity,
            "identity": self.identity,
            "prepared_identity": self.prepared_identity,
        }


@dataclass(frozen=True)
class KPointSampling:
    """Brillouin-zone k-point sampling metadata for a periodic calculation.

    ``kpoints_fractional`` holds reciprocal-space points in fractional units of
    the reciprocal lattice rows ``B`` satisfying ``A @ B.T = 2*pi*I``. Positive
    ``weights`` must sum to ``1.0`` within ``1e-12``. See
    :ref:`python-periodic-values` and :ref:`python-periodic-ownership`.
    """

    mode: str = "gamma"
    mesh: tuple[int, int, int] | None = (1, 1, 1)
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0)
    kpoints_fractional: tuple[tuple[float, float, float], ...] = ((0.0, 0.0, 0.0),)
    weights: tuple[float, ...] = (1.0,)
    symmetry_reduced: bool = False

    def __post_init__(self) -> None:
        """Validate sampling mode, mesh, shift, fractional k-points, and weights."""
        if not isinstance(self.mode, str) or self.mode not in _ALLOWED_KPOINT_MODES:
            allowed = ", ".join(sorted(_ALLOWED_KPOINT_MODES))
            raise ValueError(f"k-point sampling mode must be one of: {allowed}")
        symmetry_reduced = _strict_bool(self.symmetry_reduced, label="symmetry_reduced")
        shift = _vector3_tuple(self.shift, label="k-point shift")

        mesh_tuple: tuple[int, int, int] | None
        if self.mesh is None:
            if self.mode in ("monkhorst_pack", "gamma_centered"):
                raise ValueError(f"k-point mode {self.mode!r} requires a 3-int mesh")
            mesh_tuple = None
        else:
            raw_mesh = tuple(self.mesh)
            if len(raw_mesh) != 3:
                raise ValueError("k-point mesh must have exactly three positive ints")
            mesh_tuple = (
                _strict_int(raw_mesh[0], label="mesh[0]", minimum=1),
                _strict_int(raw_mesh[1], label="mesh[1]", minimum=1),
                _strict_int(raw_mesh[2], label="mesh[2]", minimum=1),
            )

        raw_kpoints = tuple(self.kpoints_fractional)
        if not raw_kpoints:
            raise ValueError("kpoints_fractional must be non-empty")
        normalized_kpoints = tuple(
            _vector3_tuple(point, label="kpoint") for point in raw_kpoints
        )

        raw_weights = tuple(self.weights)
        if len(raw_weights) != len(normalized_kpoints):
            raise ValueError("weights must have the same length as kpoints_fractional")
        normalized_weights = tuple(
            _finite_real_scalar(weight, label="k-point weight", positive=True)
            for weight in raw_weights
        )
        if not math.isclose(
            math.fsum(normalized_weights), 1.0, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError("k-point weights must sum to 1.0 within 1e-12")

        if self.mode == "gamma":
            if mesh_tuple is not None and mesh_tuple != (1, 1, 1):
                raise ValueError("gamma mode requires mesh=(1, 1, 1) or None")
            if shift != (0.0, 0.0, 0.0):
                raise ValueError("gamma mode requires zero shift")
            if normalized_kpoints != ((0.0, 0.0, 0.0),):
                raise ValueError("gamma mode requires kpoints_fractional=((0, 0, 0),)")
            if not math.isclose(normalized_weights[0], 1.0, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError("gamma mode requires unit weight")

        object.__setattr__(self, "mesh", mesh_tuple)
        object.__setattr__(self, "shift", shift)
        object.__setattr__(self, "kpoints_fractional", normalized_kpoints)
        object.__setattr__(self, "weights", normalized_weights)
        object.__setattr__(self, "symmetry_reduced", symmetry_reduced)

    @classmethod
    def gamma(cls) -> KPointSampling:
        """Return the canonical Gamma-only Brillouin-zone sampling descriptor."""
        return cls(
            mode="gamma",
            mesh=(1, 1, 1),
            shift=(0.0, 0.0, 0.0),
            kpoints_fractional=((0.0, 0.0, 0.0),),
            weights=(1.0,),
            symmetry_reduced=False,
        )

    @classmethod
    def gamma_centered(
        cls,
        mesh: Sequence[int],
        *,
        shift: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> KPointSampling:
        """Build a uniform Gamma-centered Brillouin-zone k-point mesh.

        Generates ``nx * ny * nz`` fractional reciprocal-space points
        ``(i / nx + sx, j / ny + sy, k / nz + sz)`` for ``0 <= i < nx``,
        ``0 <= j < ny``, ``0 <= k < nz`` with uniform weights
        ``1 / (nx * ny * nz)``. ``shift`` is specified in fractional reciprocal
        lattice units.
        """
        raw_mesh = tuple(mesh)
        if len(raw_mesh) != 3:
            raise ValueError("k-point mesh must have exactly three positive ints")
        nx = _strict_int(raw_mesh[0], label="mesh[0]", minimum=1)
        ny = _strict_int(raw_mesh[1], label="mesh[1]", minimum=1)
        nz = _strict_int(raw_mesh[2], label="mesh[2]", minimum=1)
        sx, sy, sz = _vector3_tuple(shift, label="k-point shift")
        points = tuple(
            (i / nx + sx, j / ny + sy, k / nz + sz)
            for i in range(nx)
            for j in range(ny)
            for k in range(nz)
        )
        weight = 1.0 / len(points)
        return cls(
            mode="gamma_centered",
            mesh=(nx, ny, nz),
            shift=(sx, sy, sz),
            kpoints_fractional=points,
            weights=(weight,) * len(points),
            symmetry_reduced=False,
        )

    @classmethod
    def monkhorst_pack(
        cls,
        mesh: Sequence[int],
        *,
        shift: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> KPointSampling:
        """Build a uniform Monkhorst-Pack Brillouin-zone k-point mesh.

        Generates ``nx * ny * nz`` fractional reciprocal-space points
        ``((2*i - nx + 1) / (2*nx) + sx, (2*j - ny + 1) / (2*ny) + sy,
        (2*k - nz + 1) / (2*nz) + sz)`` with uniform weights
        ``1 / (nx * ny * nz)``. ``shift`` is specified in fractional reciprocal
        lattice units.
        """
        raw_mesh = tuple(mesh)
        if len(raw_mesh) != 3:
            raise ValueError("k-point mesh must have exactly three positive ints")
        nx = _strict_int(raw_mesh[0], label="mesh[0]", minimum=1)
        ny = _strict_int(raw_mesh[1], label="mesh[1]", minimum=1)
        nz = _strict_int(raw_mesh[2], label="mesh[2]", minimum=1)
        sx, sy, sz = _vector3_tuple(shift, label="k-point shift")
        points = tuple(
            (
                (2 * i - nx + 1) / (2 * nx) + sx,
                (2 * j - ny + 1) / (2 * ny) + sy,
                (2 * k - nz + 1) / (2 * nz) + sz,
            )
            for i in range(nx)
            for j in range(ny)
            for k in range(nz)
        )
        weight = 1.0 / len(points)
        return cls(
            mode="monkhorst_pack",
            mesh=(nx, ny, nz),
            shift=(sx, sy, sz),
            kpoints_fractional=points,
            weights=(weight,) * len(points),
            symmetry_reduced=False,
        )

    @classmethod
    def explicit(
        cls,
        kpoints_fractional: Iterable[Sequence[float]],
        weights: Iterable[float] | None = None,
    ) -> KPointSampling:
        """Build an explicit Brillouin-zone k-point sampling descriptor.

        When ``weights`` is ``None``, equal weights ``1 / N`` are assigned to
        all ``N`` fractional k-points.
        """
        points = tuple(
            _vector3_tuple(point, label="kpoint") for point in kpoints_fractional
        )
        if not points:
            raise ValueError("kpoints_fractional must be non-empty")
        resolved_weights = (
            (1.0 / len(points),) * len(points) if weights is None else tuple(weights)
        )
        return cls(
            mode="explicit",
            mesh=None,
            shift=(0.0, 0.0, 0.0),
            kpoints_fractional=points,
            weights=resolved_weights,
            symmetry_reduced=False,
        )

    @classmethod
    def band_path(
        cls,
        nodes: Sequence[Sequence[float]],
        *,
        points_per_segment: int = 10,
    ) -> KPointSampling:
        """Build a piecewise-linear high-symmetry Brillouin-zone band path.

        Connects consecutive fractional k-point ``nodes`` with
        ``points_per_segment`` uniform subdivisions per segment without
        duplicating interior endpoints. Returns an explicit ``KPointSampling``
        with uniform weights ``1 / N``.
        """
        raw_nodes = tuple(
            _vector3_tuple(node, label="band_path node") for node in nodes
        )
        if len(raw_nodes) < 2:
            raise ValueError("band_path requires at least two k-point nodes")
        n_seg = _strict_int(points_per_segment, label="points_per_segment", minimum=1)
        points: list[tuple[float, float, float]] = [raw_nodes[0]]
        for seg_idx in range(len(raw_nodes) - 1):
            start = raw_nodes[seg_idx]
            end = raw_nodes[seg_idx + 1]
            for step in range(1, n_seg + 1):
                t = step / n_seg
                points.append(
                    (
                        start[0] + t * (end[0] - start[0]),
                        start[1] + t * (end[1] - start[1]),
                        start[2] + t * (end[2] - start[2]),
                    )
                )
        return cls.explicit(points)

    @property
    def identity(self) -> str:
        """Return the canonical scientific hash of this k-point sampling."""
        return canonical_hash(self.to_payload())

    def to_payload(self) -> dict[str, object]:
        """Return a detached, JSON-serializable k-point sampling dictionary."""
        return {
            "schema": _KPOINTS_PAYLOAD_SCHEMA,
            "mode": self.mode,
            "mesh": None if self.mesh is None else list(self.mesh),
            "shift": list(self.shift),
            "kpoints_fractional": [list(pt) for pt in self.kpoints_fractional],
            "weights": list(self.weights),
            "symmetry_reduced": self.symmetry_reduced,
        }


@dataclass(frozen=True)
class OccupationMetadata:
    """Electronic occupation and smearing metadata for a periodic result.

    Explicitly records both the occupation ``scheme`` and the differentiated
    thermodynamic ``objective`` (``internal_energy``, ``mermin_free_energy``,
    or ``extrapolated_zero_smearing``) so atomic forces and stress remain
    auditably tied to the reported scalar objective. See
    :ref:`python-periodic-values` and :ref:`python-periodic-ownership`.
    """

    scheme: str = "fixed"
    electronic_temperature_k: float | None = None
    smearing_width_eh: float | None = None
    fermi_level_eh: float | None = None
    objective: str = "internal_energy"
    entropy_contribution_eh: float | None = None

    def __post_init__(self) -> None:
        """Validate occupation scheme, temperature/smearing controls, and objective."""
        if (
            not isinstance(self.scheme, str)
            or self.scheme not in _ALLOWED_OCCUPATION_SCHEMES
        ):
            allowed = ", ".join(sorted(_ALLOWED_OCCUPATION_SCHEMES))
            raise ValueError(f"occupation scheme must be one of: {allowed}")
        if (
            not isinstance(self.objective, str)
            or self.objective not in _ALLOWED_OCCUPATION_OBJECTIVES
        ):
            allowed = ", ".join(sorted(_ALLOWED_OCCUPATION_OBJECTIVES))
            raise ValueError(f"occupation objective must be one of: {allowed}")

        temp = (
            None
            if self.electronic_temperature_k is None
            else _finite_real_scalar(
                self.electronic_temperature_k,
                label="electronic_temperature_k",
                nonnegative=True,
            )
        )
        width = (
            None
            if self.smearing_width_eh is None
            else _finite_real_scalar(
                self.smearing_width_eh,
                label="smearing_width_eh",
                nonnegative=True,
            )
        )
        fermi = (
            None
            if self.fermi_level_eh is None
            else _finite_real_scalar(self.fermi_level_eh, label="fermi_level_eh")
        )
        entropy = (
            None
            if self.entropy_contribution_eh is None
            else _finite_real_scalar(
                self.entropy_contribution_eh, label="entropy_contribution_eh"
            )
        )

        if self.scheme == "fixed":
            if self.objective != "internal_energy":
                raise ValueError(
                    "fixed occupations require objective='internal_energy'"
                )
            if temp not in (None, 0.0) or width not in (None, 0.0):
                raise ValueError(
                    "fixed occupations cannot declare nonzero temperature or smearing"
                )
        elif temp is None and width is None:
            raise ValueError(
                f"smeared occupation scheme {self.scheme!r} requires "
                "electronic_temperature_k or smearing_width_eh"
            )

        object.__setattr__(self, "electronic_temperature_k", temp)
        object.__setattr__(self, "smearing_width_eh", width)
        object.__setattr__(self, "fermi_level_eh", fermi)
        object.__setattr__(self, "entropy_contribution_eh", entropy)

    @classmethod
    def _build_smeared(
        cls,
        scheme: str,
        *,
        smearing_width_eh: float | None = None,
        electronic_temperature_k: float | None = None,
        objective: str = "mermin_free_energy",
    ) -> OccupationMetadata:
        if smearing_width_eh is None and electronic_temperature_k is None:
            raise ValueError(
                f"smeared occupation scheme {scheme!r} requires a positive "
                "smearing_width_eh or electronic_temperature_k"
            )
        width = (
            None
            if smearing_width_eh is None
            else _finite_real_scalar(
                smearing_width_eh, label="smearing_width_eh", positive=True
            )
        )
        temp = (
            None
            if electronic_temperature_k is None
            else _finite_real_scalar(
                electronic_temperature_k,
                label="electronic_temperature_k",
                positive=True,
            )
        )
        if width is None:
            assert temp is not None
            width = temp * _KB_HARTREE_PER_KELVIN
        elif temp is None:
            temp = width / _KB_HARTREE_PER_KELVIN
        else:
            expected_width = temp * _KB_HARTREE_PER_KELVIN
            if abs(width - expected_width) > 1.0e-9 * max(width, expected_width):
                raise ValueError(
                    "smearing_width_eh and electronic_temperature_k are inconsistent "
                    "with sigma = k_B * T_e"
                )
        return cls(
            scheme=scheme,
            electronic_temperature_k=temp,
            smearing_width_eh=width,
            objective=objective,
        )

    @classmethod
    def fixed(cls) -> OccupationMetadata:
        """Build fixed integer ground-state occupation metadata."""
        return cls(
            scheme="fixed",
            electronic_temperature_k=0.0,
            objective="internal_energy",
        )

    @classmethod
    def fermi_dirac(
        cls,
        *,
        electronic_temperature_k: float | None = None,
        smearing_width_eh: float | None = None,
        objective: str = "mermin_free_energy",
    ) -> OccupationMetadata:
        """Build Fermi-Dirac metallic smearing metadata (sigma = k_B * T_e)."""
        return cls._build_smeared(
            "fermi_dirac",
            smearing_width_eh=smearing_width_eh,
            electronic_temperature_k=electronic_temperature_k,
            objective=objective,
        )

    @classmethod
    def gaussian(
        cls,
        *,
        smearing_width_eh: float | None = None,
        electronic_temperature_k: float | None = None,
        objective: str = "mermin_free_energy",
    ) -> OccupationMetadata:
        """Build Gaussian metallic smearing metadata."""
        return cls._build_smeared(
            "gaussian",
            smearing_width_eh=smearing_width_eh,
            electronic_temperature_k=electronic_temperature_k,
            objective=objective,
        )

    @classmethod
    def methfessel_paxton(
        cls,
        *,
        smearing_width_eh: float | None = None,
        electronic_temperature_k: float | None = None,
        objective: str = "mermin_free_energy",
    ) -> OccupationMetadata:
        """Build first-order Methfessel-Paxton metallic smearing metadata."""
        return cls._build_smeared(
            "methfessel_paxton",
            smearing_width_eh=smearing_width_eh,
            electronic_temperature_k=electronic_temperature_k,
            objective=objective,
        )

    def to_payload(self) -> dict[str, object]:
        """Return a detached, JSON-serializable occupation metadata dictionary."""
        return {
            "scheme": self.scheme,
            "electronic_temperature_k": self.electronic_temperature_k,
            "smearing_width_eh": self.smearing_width_eh,
            "fermi_level_eh": self.fermi_level_eh,
            "objective": self.objective,
            "entropy_contribution_eh": self.entropy_contribution_eh,
        }


@dataclass(frozen=True)
class StressConvention:
    """Canonical public sign and unit convention for periodic stress tensors.

    GenerativeQC defines the symmetric ``(3, 3)`` Cauchy stress tensor as
    ``sigma_ab = (1 / V) * dE / d_eps_ab`` in ``Hartree/Bohr^3`` for
    infinitesimal homogeneous strain ``A' = A @ (I + eps^T)`` (positive tensile
    strain increasing energy yields positive stress; hydrostatic pressure is
    ``P = -(1 / 3) * Tr(sigma)``). Corresponding direct-lattice row derivatives
    use ``Hartree/Bohr``. See :ref:`python-periodic-values` and
    :ref:`python-periodic-ownership`.
    """

    definition: str = _CANONICAL_STRESS_DEFINITION
    units: str = _CANONICAL_STRESS_UNITS
    sign_convention: str = _CANONICAL_STRESS_SIGN
    lattice_derivative_units: str = _CANONICAL_LATTICE_DERIVATIVE_UNITS

    def __post_init__(self) -> None:
        """Enforce the single canonical public stress sign and unit contract."""
        if self.definition != _CANONICAL_STRESS_DEFINITION:
            raise ValueError(
                f"stress definition must be {_CANONICAL_STRESS_DEFINITION!r}"
            )
        if self.units != _CANONICAL_STRESS_UNITS:
            raise ValueError(f"stress units must be {_CANONICAL_STRESS_UNITS!r}")
        if self.sign_convention != _CANONICAL_STRESS_SIGN:
            raise ValueError(
                f"stress sign_convention must be {_CANONICAL_STRESS_SIGN!r}"
            )
        if self.lattice_derivative_units != _CANONICAL_LATTICE_DERIVATIVE_UNITS:
            raise ValueError(
                "lattice_derivative_units must be "
                f"{_CANONICAL_LATTICE_DERIVATIVE_UNITS!r}"
            )

    def to_payload(self) -> dict[str, object]:
        """Return a detached, JSON-serializable stress convention dictionary."""
        return {
            "definition": self.definition,
            "units": self.units,
            "sign_convention": self.sign_convention,
            "lattice_derivative_units": self.lattice_derivative_units,
        }


@dataclass(frozen=True)
class PeriodicCapabilities:
    """Endpoint-specific periodic boundary-condition capabilities.

    Periodic support is admitted per capability axis rather than as a single
    flag: energy admission does not imply atomic forces, stress, CUDA, general
    k-points, metallic smearing, or periodic exact exchange. Unadmitted
    methods report ``supported=False`` with empty capability sets. See
    :ref:`python-periodic-values` and :ref:`python-periodic-ownership`.
    """

    supported: bool = False
    supported_dimensionalities: frozenset[int] = field(default_factory=frozenset)
    supported_properties: frozenset[str] = field(default_factory=frozenset)
    supported_backends: frozenset[str] = field(default_factory=frozenset)
    supports_gamma_only: bool = False
    supports_kpoints: bool = False
    supports_metallic_occupations: bool = False
    supports_exact_exchange: bool = False

    def __post_init__(self) -> None:
        """Validate capability flags and fail closed on inconsistent combinations."""
        supported = _strict_bool(self.supported, label="supported")
        gamma_only = _strict_bool(self.supports_gamma_only, label="supports_gamma_only")
        kpoints = _strict_bool(self.supports_kpoints, label="supports_kpoints")
        metallic = _strict_bool(
            self.supports_metallic_occupations, label="supports_metallic_occupations"
        )
        exact_exchange = _strict_bool(
            self.supports_exact_exchange, label="supports_exact_exchange"
        )

        dims = frozenset(
            _strict_int(d, label="supported_dimensionalities element")
            for d in self.supported_dimensionalities
        )
        if not dims <= _ALLOWED_PERIODIC_DIMENSIONALITIES:
            raise ValueError("supported_dimensionalities currently admits only {3}")

        props = frozenset(self.supported_properties)
        if any(not isinstance(p, str) for p in props) or not (
            props <= _ALLOWED_PERIODIC_PROPERTIES
        ):
            allowed = ", ".join(sorted(_ALLOWED_PERIODIC_PROPERTIES))
            raise ValueError(f"supported_properties must be a subset of: {allowed}")

        backends = frozenset(self.supported_backends)
        if any(not isinstance(b, str) for b in backends) or not (
            backends <= _ALLOWED_PERIODIC_BACKENDS
        ):
            allowed = ", ".join(sorted(_ALLOWED_PERIODIC_BACKENDS))
            raise ValueError(f"supported_backends must be a subset of: {allowed}")

        if not supported:
            if (
                dims
                or props
                or backends
                or gamma_only
                or kpoints
                or metallic
                or exact_exchange
            ):
                raise ValueError(
                    "unsupported periodic capabilities cannot advertise enabled axes"
                )
        else:
            if not dims:
                raise ValueError(
                    "supported periodic capabilities must declare at least one dimensionality"
                )
            if "energy" not in props:
                raise ValueError(
                    "supported periodic capabilities must include 'energy' in supported_properties"
                )
            if not backends:
                raise ValueError(
                    "supported periodic capabilities must declare at least one backend"
                )
            if not (gamma_only or kpoints):
                raise ValueError(
                    "supported periodic capabilities must admit gamma-only or general k-points"
                )

        object.__setattr__(self, "supported", supported)
        object.__setattr__(self, "supported_dimensionalities", dims)
        object.__setattr__(self, "supported_properties", props)
        object.__setattr__(self, "supported_backends", backends)
        object.__setattr__(self, "supports_gamma_only", gamma_only)
        object.__setattr__(self, "supports_kpoints", kpoints)
        object.__setattr__(self, "supports_metallic_occupations", metallic)
        object.__setattr__(self, "supports_exact_exchange", exact_exchange)

    def to_payload(self) -> dict[str, object]:
        """Return a detached, JSON-serializable periodic capability dictionary."""
        return {
            "supported": self.supported,
            "supported_dimensionalities": sorted(self.supported_dimensionalities),
            "supported_properties": sorted(self.supported_properties),
            "supported_backends": sorted(self.supported_backends),
            "supports_gamma_only": self.supports_gamma_only,
            "supports_kpoints": self.supports_kpoints,
            "supports_metallic_occupations": self.supports_metallic_occupations,
            "supports_exact_exchange": self.supports_exact_exchange,
        }


@dataclass(frozen=True)
class PeriodicMetadata:
    """Structured periodic execution metadata attached to periodic results.

    Finite molecular calculations leave ``Result.periodic`` and
    ``BatchItemResult.periodic`` as ``None``. Periodic calculations record the
    executed direct lattice, volume, canonical cell identity, k-point sampling,
    electronic occupations, periodic backend identity, and optional stress
    convention. See :ref:`python-periodic-values` and
    :ref:`python-periodic-ownership`.
    """

    lattice_bohr: tuple[tuple[float, float, float], ...]
    volume_bohr3: float
    cell_identity: str
    kpoints: KPointSampling
    occupations: OccupationMetadata
    periodic_backend: str
    pbc: tuple[bool, bool, bool] = (True, True, True)
    stress_convention: StressConvention | None = None
    energy_components: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        """Validate lattice, volume consistency, identity, and nested metadata."""
        periodic_cell = PeriodicCell(
            lattice=self.lattice_bohr,
            periodic_axes=self.pbc,
            units="Bohr",
        )
        volume = _finite_real_scalar(
            self.volume_bohr3, label="volume_bohr3", positive=True
        )
        if not math.isclose(volume, periodic_cell.volume, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("volume_bohr3 must match determinant of lattice_bohr")
        if not isinstance(self.cell_identity, str) or not self.cell_identity.strip():
            raise ValueError("cell_identity must be a non-empty string")
        if self.cell_identity != periodic_cell.identity:
            raise ValueError("cell_identity must match the canonical lattice identity")
        if not isinstance(self.kpoints, KPointSampling):
            raise TypeError("kpoints must be a KPointSampling instance")
        if not isinstance(self.occupations, OccupationMetadata):
            raise TypeError("occupations must be an OccupationMetadata instance")
        if (
            not isinstance(self.periodic_backend, str)
            or not self.periodic_backend.strip()
        ):
            raise ValueError("periodic_backend must be a non-empty string")
        if self.stress_convention is not None and not isinstance(
            self.stress_convention, StressConvention
        ):
            raise TypeError(
                "stress_convention must be a StressConvention instance or None"
            )
        frozen_components: Mapping[str, float] | None = None
        if self.energy_components is not None:
            if not isinstance(self.energy_components, typing.Mapping):
                raise TypeError("energy_components must be a mapping or None")
            cleaned: dict[str, float] = {}
            for key, raw_value in self.energy_components.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError("energy_components keys must be non-empty strings")
                cleaned[key] = _finite_real_scalar(
                    raw_value, label=f"energy_components[{key!r}]"
                )
            frozen_components = MappingProxyType(cleaned)

        object.__setattr__(self, "lattice_bohr", periodic_cell.lattice)
        object.__setattr__(self, "pbc", periodic_cell.periodic_axes)
        object.__setattr__(self, "volume_bohr3", volume)
        object.__setattr__(self, "energy_components", frozen_components)

    @classmethod
    def from_cell(
        cls,
        cell: Cell,
        *,
        periodic_backend: str,
        kpoints: KPointSampling | None = None,
        occupations: OccupationMetadata | None = None,
        stress_convention: StressConvention | None = None,
        energy_components: Mapping[str, float] | None = None,
    ) -> PeriodicMetadata:
        """Build a validated ``PeriodicMetadata`` record directly from a ``Cell``."""
        if not isinstance(cell, Cell):
            raise TypeError("cell must be a Cell instance")
        return cls(
            lattice_bohr=cell.lattice,
            pbc=cell.pbc,
            volume_bohr3=cell.volume,
            cell_identity=cell.cell_identity,
            kpoints=KPointSampling.gamma() if kpoints is None else kpoints,
            occupations=(OccupationMetadata() if occupations is None else occupations),
            periodic_backend=periodic_backend,
            stress_convention=stress_convention,
            energy_components=energy_components,
        )

    def to_payload(self) -> dict[str, object]:
        """Return a detached, JSON-serializable periodic metadata dictionary."""
        return {
            "schema": _METADATA_PAYLOAD_SCHEMA,
            "lattice_bohr": [list(row) for row in self.lattice_bohr],
            "pbc": list(self.pbc),
            "volume_bohr3": self.volume_bohr3,
            "cell_identity": self.cell_identity,
            "kpoints": self.kpoints.to_payload(),
            "occupations": self.occupations.to_payload(),
            "periodic_backend": self.periodic_backend,
            "stress_convention": (
                None
                if self.stress_convention is None
                else self.stress_convention.to_payload()
            ),
            "energy_components": (
                None if self.energy_components is None else dict(self.energy_components)
            ),
        }


_PERIODIC_ADMITTED_OPERATIONS = frozenset(
    {"singlepoint", "PreparedBatch", "hessian", "hvp", "estimate_resources"}
)


_BAND_STRUCTURE_PAYLOAD_SCHEMA = "generativeqc.periodic-band-structure.v1"
_DOS_PAYLOAD_SCHEMA = "generativeqc.periodic-dos.v1"
_ALLOWED_DOS_BROADENINGS = frozenset({"gaussian", "lorentzian"})


def _broaden_spectrum(
    grid: np.ndarray,
    levels: np.ndarray,
    weights: np.ndarray,
    *,
    sigma: float,
    broadening: str,
    integrated: bool = False,
    projections: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Sum both electronic bands and phonon modes in bounded state/grid blocks."""
    energies = levels.reshape(-1)
    state_weights = np.repeat(weights, levels.shape[1])
    total = np.zeros(grid.size)
    cumulative = np.zeros_like(total) if integrated else None
    projected = None
    if projections is not None:
        projections = projections.reshape(energies.size, -1)
        projected = np.zeros((projections.shape[1], grid.size))

    # Keep each dense broadening temporary within 512 KiB even for very
    # long grids. A grid slice is reduced over all states before moving on.
    grid_step = min(4096, grid.size)
    state_step = 65536 // grid_step
    for start in range(0, grid.size, grid_step):
        g = slice(start, start + grid_step)
        for first in range(0, energies.size, state_step):
            s = slice(first, first + state_step)
            x = grid[None, g] - energies[s, None]
            if broadening == "gaussian":
                x /= sigma
                kernel = np.exp(-0.5 * x**2) / (math.sqrt(2.0 * math.pi) * sigma)
                if cumulative is not None:
                    x *= -1.0 / math.sqrt(2.0)
                    cdf = np.fromiter(
                        map(math.erfc, x.flat), dtype=np.float64, count=x.size
                    ).reshape(x.shape)
                    cumulative[g] += 0.5 * (state_weights[s] @ cdf)
            else:
                kernel = (sigma / math.pi) / (x * x + sigma * sigma)
                if cumulative is not None:
                    # Avoid subtracting two nearly equal half-areas below a band.
                    cdf = np.arctan2(sigma, -x) / math.pi
                    cumulative[g] += state_weights[s] @ cdf

            kernel *= state_weights[s, None]
            total[g] += kernel.sum(axis=0)
            if projected is not None and projections is not None:
                projected[:, g] += projections[s].T @ kernel

    return total, cumulative, projected


@dataclass(frozen=True)
class BandStructureResult:
    """Detached non-SCF periodic Kohn-Sham band structure result.

    All energies are in Hartree, reciprocal-space path distances ``k_distances``
    are in ``Bohr^-1``, and ``atom_projections`` (when present) are Mulliken
    band weights of shape ``(nk, nbands, natoms)`` summing to ``1.0`` across
    atoms for every ``(k, band)`` state.
    """

    kpoints_fractional: np.ndarray
    k_distances: np.ndarray
    eigenvalues_eh: np.ndarray
    atom_projections: np.ndarray | None
    fermi_level_eh: float
    vbm_eh: float | None
    cbm_eh: float | None
    band_gap_eh: float | None
    state_identity: str
    periodic_backend: str
    labels: tuple[tuple[int, str], ...] = ()
    spin_polarized: bool = False

    @property
    def n_kpoints(self) -> int:
        """Return the number of evaluated k-points."""
        return int(self.eigenvalues_eh.shape[0])

    @property
    def n_bands(self) -> int:
        """Return the number of canonical bands per k-point."""
        return int(self.eigenvalues_eh.shape[1])

    @property
    def eigenvalues_alpha_eh(self) -> np.ndarray:
        """Return the alpha-spin band eigenvalues in Hartree with shape ``(nk, n_mo)``."""
        if self.spin_polarized:
            return self.eigenvalues_eh[:, : self.n_bands // 2]
        return self.eigenvalues_eh

    @property
    def eigenvalues_beta_eh(self) -> np.ndarray:
        """Return the beta-spin band eigenvalues in Hartree with shape ``(nk, n_mo)``."""
        if self.spin_polarized:
            return self.eigenvalues_eh[:, self.n_bands // 2 :]
        return self.eigenvalues_eh

    def to_payload(self) -> dict[str, object]:
        """Return a detached, JSON-serializable band-structure dictionary."""
        return {
            "schema": _BAND_STRUCTURE_PAYLOAD_SCHEMA,
            "kpoints_fractional": self.kpoints_fractional.tolist(),
            "k_distances": self.k_distances.tolist(),
            "eigenvalues_eh": self.eigenvalues_eh.tolist(),
            "atom_projections": (
                None
                if self.atom_projections is None
                else self.atom_projections.tolist()
            ),
            "fermi_level_eh": self.fermi_level_eh,
            "vbm_eh": self.vbm_eh,
            "cbm_eh": self.cbm_eh,
            "band_gap_eh": self.band_gap_eh,
            "state_identity": self.state_identity,
            "periodic_backend": self.periodic_backend,
            "labels": [[idx, label] for idx, label in self.labels],
            "spin_polarized": self.spin_polarized,
        }


@dataclass(frozen=True)
class DensityOfStatesResult:
    """Detached periodic total, integrated, and atom-projected density of states.

    ``energies_eh`` is in Hartree, ``total_dos`` and ``projected_dos`` are in
    states per Hartree per unit cell. A spatial band contributes two states
    for a paired calculation and each spin-resolved band contributes one.
    ``integrated_dos`` gives the analytic cumulative state count up to each
    energy, including unoccupied bands. Atom projections sum to the total DOS.
    """

    energies_eh: np.ndarray
    total_dos: np.ndarray
    integrated_dos: np.ndarray
    projected_dos: np.ndarray | None
    fermi_level_eh: float
    broadening: str
    sigma_eh: float
    kpoints: KPointSampling
    state_identity: str
    periodic_backend: str
    spin_polarized: bool = False

    def to_payload(self) -> dict[str, object]:
        """Return a detached, JSON-serializable DOS dictionary."""
        return {
            "schema": _DOS_PAYLOAD_SCHEMA,
            "energies_eh": self.energies_eh.tolist(),
            "total_dos": self.total_dos.tolist(),
            "integrated_dos": self.integrated_dos.tolist(),
            "projected_dos": (
                None if self.projected_dos is None else self.projected_dos.tolist()
            ),
            "fermi_level_eh": self.fermi_level_eh,
            "broadening": self.broadening,
            "sigma_eh": self.sigma_eh,
            "kpoints": self.kpoints.to_payload(),
            "state_identity": self.state_identity,
            "periodic_backend": self.periodic_backend,
            "spin_polarized": self.spin_polarized,
        }


class PeriodicState:
    """Reusable, immutable converged periodic electronic state.

    Retains a converged native periodic SCF calculation handle so non-SCF band
    structures (:meth:`band_structure`) and total/atom-projected densities of
    states (:meth:`density_of_states`) can be evaluated repeatedly on arbitrary
    k-point paths or denser DOS meshes without re-running SCF or mutating the
    converged state.

    Use as a context manager or call :meth:`close` to release native resources
    deterministically.
    """

    def __init__(
        self,
        *,
        library: typing.Any,
        context: ctypes.c_void_p,
        calculation: ctypes.c_void_p,
        result: typing.Any,
        cell: Cell,
        method: str,
        basis: str,
        kpoints: KPointSampling,
        occupations: OccupationMetadata,
        ks_payload: typing.Any = None,
        density_fitting_payload: dict[str, object] | None = None,
        spin_polarized: bool = False,
        ecp_core_electrons: int = 0,
    ) -> None:
        """Bind an immutable converged native periodic SCF state handle."""
        self._lock = threading.Lock()
        self._library = library
        self._context = context
        self._calculation = calculation
        self._closed = False
        self._spin_polarized = bool(spin_polarized)
        self._ecp_core_electrons = int(ecp_core_electrons)
        try:
            self._result = result
            self._cell = cell
            self._method = method
            self._basis = basis
            self._kpoints = kpoints
            self._occupations = occupations
            self._periodic_backend = str(result.executed_backend)
            self._state_identity = canonical_hash(
                {
                    "schema": "generativeqc.periodic-state.v1",
                    "cell_identity": cell.identity,
                    "method": method,
                    "basis": basis,
                    "kpoints": kpoints.to_payload(),
                    "occupations": occupations.to_payload(),
                    "periodic_backend": self._periodic_backend,
                    "ks": ks_payload,
                    "density_fitting": density_fitting_payload,
                }
            )
            # Evaluate the SCF k-mesh bands once up front to determine VBM, CBM,
            # band gap, and Fermi level consistently for both insulators and metals.
            self._scf_eigenvalues, self._scf_projections = self._eval_native_bands(
                kpoints.kpoints_fractional, compute_projections=True
            )
            # Native ECP eigenvalues span valence + virtual orbitals only, so
            # subtract ECP core electrons before indexing VBM/CBM/Fermi level.
            n_elec = sum(cell.atomic_numbers) - self._ecp_core_electrons - cell.charge
            n_bands = int(self._scf_eigenvalues.shape[1])
            if occupations.scheme != "fixed" and occupations.fermi_level_eh is not None:
                self._fermi_level_eh = float(occupations.fermi_level_eh)
                self._vbm_eh: float | None = None
                self._cbm_eh: float | None = None
                self._band_gap_eh: float | None = None
                self._direct_band_gap_eh: float | None = None
            elif self._spin_polarized:
                n_mo = n_bands // 2
                spin_excess = cell.multiplicity - 1
                n_alpha = (n_elec + spin_excess) // 2
                n_beta = (n_elec - spin_excess) // 2
                eigs_a = self._scf_eigenvalues[:, :n_mo]
                eigs_b = self._scf_eigenvalues[:, n_mo : 2 * n_mo]
                vbm_k_list: list[np.ndarray] = []
                cbm_k_list: list[np.ndarray] = []
                if 0 < n_alpha <= n_mo:
                    vbm_k_list.append(eigs_a[:, n_alpha - 1])
                if 0 <= n_alpha < n_mo:
                    cbm_k_list.append(eigs_a[:, n_alpha])
                if 0 < n_beta <= n_mo:
                    vbm_k_list.append(eigs_b[:, n_beta - 1])
                if 0 <= n_beta < n_mo:
                    cbm_k_list.append(eigs_b[:, n_beta])
                if not vbm_k_list:
                    self._vbm_eh = None
                    self._cbm_eh = None
                    self._band_gap_eh = None
                    self._direct_band_gap_eh = None
                    self._fermi_level_eh = (
                        float(self._scf_eigenvalues.max()) if n_bands > 0 else 0.0
                    )
                else:
                    vbm_k = np.max(np.stack(vbm_k_list, axis=0), axis=0)
                    vbm = float(vbm_k.max())
                    self._vbm_eh = vbm
                    if cbm_k_list:
                        cbm_k = np.min(np.stack(cbm_k_list, axis=0), axis=0)
                        cbm = float(cbm_k.min())
                        self._cbm_eh = cbm
                        self._band_gap_eh = max(0.0, cbm - vbm)
                        self._direct_band_gap_eh = max(
                            0.0, float((cbm_k - vbm_k).min())
                        )
                        self._fermi_level_eh = 0.5 * (vbm + cbm)
                    else:
                        self._cbm_eh = None
                        self._band_gap_eh = None
                        self._direct_band_gap_eh = None
                        self._fermi_level_eh = vbm
            else:
                n_occ = n_elec // 2
                if n_occ <= 0 or n_occ > n_bands:
                    self._vbm_eh = None
                    self._cbm_eh = None
                    self._band_gap_eh = None
                    self._direct_band_gap_eh = None
                    self._fermi_level_eh = (
                        float(self._scf_eigenvalues[:, -1].max())
                        if n_bands > 0
                        else 0.0
                    )
                else:
                    vbm = float(self._scf_eigenvalues[:, n_occ - 1].max())
                    self._vbm_eh = vbm
                    if n_occ < n_bands:
                        cbm = float(self._scf_eigenvalues[:, n_occ].min())
                        self._cbm_eh = cbm
                        self._band_gap_eh = max(0.0, cbm - vbm)
                        self._direct_band_gap_eh = max(
                            0.0,
                            float(
                                (
                                    self._scf_eigenvalues[:, n_occ]
                                    - self._scf_eigenvalues[:, n_occ - 1]
                                ).min()
                            ),
                        )
                        self._fermi_level_eh = 0.5 * (vbm + cbm)
                    else:
                        self._cbm_eh = None
                        self._band_gap_eh = None
                        self._direct_band_gap_eh = None
                        self._fermi_level_eh = vbm
        except BaseException:
            self.close()
            raise

    @property
    def closed(self) -> bool:
        """Return whether native resources held by this state have been released."""
        return self._closed

    @property
    def result(self) -> typing.Any:
        """Return the detached converged SCF ``Result``."""
        return self._result

    @property
    def energy(self) -> float:
        """Return the converged SCF total energy in Hartree."""
        return float(self._result.energy)

    @property
    def cell(self) -> Cell:
        """Return the immutable ``Cell`` for this converged periodic state."""
        return self._cell

    @property
    def kpoints(self) -> KPointSampling:
        """Return the SCF Brillouin-zone k-point sampling."""
        return self._kpoints

    @property
    def occupations(self) -> OccupationMetadata:
        """Return the converged occupation metadata."""
        return self._occupations

    @property
    def method(self) -> str:
        """Return the method name."""
        return self._method

    @property
    def periodic_backend(self) -> str:
        """Return the executed backend (``'cpu'`` or ``'cuda'``)."""
        return self._periodic_backend

    @property
    def state_identity(self) -> str:
        """Return the canonical scientific hash identifying this periodic state."""
        return self._state_identity

    @property
    def spin_polarized(self) -> bool:
        """Return whether this periodic state is spin-polarized (UKS)."""
        return self._spin_polarized

    @property
    def fermi_level_eh(self) -> float:
        """Return the Fermi level / chemical potential in Hartree."""
        return self._fermi_level_eh

    @property
    def vbm_eh(self) -> float | None:
        """Return the valence band maximum in Hartree for closed-shell fixed occupations."""
        return self._vbm_eh

    @property
    def cbm_eh(self) -> float | None:
        """Return the conduction band minimum in Hartree when virtual bands exist."""
        return self._cbm_eh

    @property
    def band_gap_eh(self) -> float | None:
        """Return the fundamental indirect band gap in Hartree for fixed occupations."""
        return self._band_gap_eh

    @property
    def direct_band_gap_eh(self) -> float | None:
        """Return the minimum direct vertical band gap in Hartree for fixed occupations."""
        return self._direct_band_gap_eh

    def close(self) -> None:
        """Release retained native calculation and context resources."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            calc = self._calculation
            ctx = self._context
            lib = self._library
            self._calculation = ctypes.c_void_p()
            self._context = ctypes.c_void_p()
            if lib is not None:
                if calc and calc.value:
                    lib.generativeqc_calculation_destroy(calc)
                if ctx and ctx.value:
                    lib.generativeqc_context_destroy(ctx)

    def __enter__(self) -> PeriodicState:  # noqa: PYI034
        """Return this periodic state handle for context-managed use."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Release retained native resources upon leaving the context block."""
        self.close()

    def __del__(self) -> None:
        """Release retained native resources if not already closed."""
        self.close()

    def _eval_native_bands(
        self,
        kpoints_fractional: Sequence[Sequence[float]],
        *,
        compute_projections: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        from . import _native

        pts = tuple(_vector3_tuple(pt, label="kpoint") for pt in kpoints_fractional)
        if not pts:
            raise ValueError("kpoints must be non-empty")
        nk = len(pts)
        with self._lock:
            if self._closed or not self._calculation.value:
                raise RuntimeError("PeriodicState has been closed")
            eval_fn = getattr(
                self._library,
                "generativeqc_calculation_eval_periodic_bands_v1",
                None,
            )
            if eval_fn is None:
                raise NotImplementedError(
                    "native library lacks periodic band evaluation"
                )
            query = _native.PeriodicBandOutputV1(
                ctypes.sizeof(_native.PeriodicBandOutputV1),
                _native.ABI_VERSION,
                0,
                0,
                0,
                0,
                None,
                None,
            )
            _native.check(
                self._library,
                eval_fn(self._calculation, None, 0, ctypes.byref(query)),
                context=self._context,
            )
            band_cap = int(query.band_count)
            natoms = int(query.atom_count)
            if band_cap <= 0 or natoms <= 0:
                raise RuntimeError(
                    "native periodic state reported invalid band capacity"
                )

            k_buf = (ctypes.c_double * (3 * nk))()
            for idx, (kx, ky, kz) in enumerate(pts):
                k_buf[3 * idx + 0] = kx
                k_buf[3 * idx + 1] = ky
                k_buf[3 * idx + 2] = kz

            eig_buf = (ctypes.c_double * (nk * band_cap))()
            proj_buf = (
                (ctypes.c_double * (nk * band_cap * natoms))()
                if compute_projections
                else None
            )
            output = _native.PeriodicBandOutputV1(
                ctypes.sizeof(_native.PeriodicBandOutputV1),
                _native.ABI_VERSION,
                0,
                0,
                band_cap,
                0,
                eig_buf,
                proj_buf,
            )
            _native.check(
                self._library,
                eval_fn(self._calculation, k_buf, nk, ctypes.byref(output)),
                context=self._context,
            )
            nbands = int(output.band_count)
            eigs = (
                np.ctypeslib.as_array(eig_buf)[: nk * nbands].copy().reshape(nk, nbands)
            )
            projs = (
                np.ctypeslib.as_array(proj_buf)[: nk * nbands * natoms]
                .copy()
                .reshape(nk, nbands, natoms)
                if proj_buf is not None
                else None
            )
            return eigs, projs

    def band_structure(
        self,
        kpoints: KPointSampling | Sequence[Sequence[float]],
        *,
        compute_projections: bool = True,
        labels: Sequence[tuple[int, str]] | None = None,
    ) -> BandStructureResult:
        """Evaluate non-SCF Kohn-Sham band eigenvalues along arbitrary k-points.

        Accepts a :class:`KPointSampling` (such as :meth:`KPointSampling.band_path`)
        or a sequence of fractional reciprocal-space ``(kx, ky, kz)`` vectors.
        Does not re-run SCF or mutate this ``PeriodicState``.
        """
        want_proj = _strict_bool(compute_projections, label="compute_projections")
        if isinstance(kpoints, KPointSampling):
            pts_tuple = kpoints.kpoints_fractional
        else:
            pts_tuple = tuple(_vector3_tuple(pt, label="kpoint") for pt in kpoints)
            if not pts_tuple:
                raise ValueError("kpoints must be non-empty")

        eigs, projs = self._eval_native_bands(pts_tuple, compute_projections=want_proj)
        k_frac = np.asarray(pts_tuple, dtype=np.float64)
        k_cart = k_frac @ self._cell.reciprocal_lattice
        k_dist = np.zeros(len(pts_tuple), dtype=np.float64)
        if len(pts_tuple) > 1:
            diffs = np.diff(k_cart, axis=0)
            k_dist[1:] = np.cumsum(np.linalg.norm(diffs, axis=1))

        cleaned_labels: tuple[tuple[int, str], ...] = ()
        if labels is not None:
            parsed: list[tuple[int, str]] = []
            for idx, name in labels:
                i = _strict_int(idx, label="label index", minimum=0)
                if i >= len(pts_tuple):
                    raise ValueError("label index out of bounds for kpoints")
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("label name must be a non-empty string")
                parsed.append((i, name))
            cleaned_labels = tuple(parsed)

        return BandStructureResult(
            kpoints_fractional=k_frac,
            k_distances=k_dist,
            eigenvalues_eh=eigs,
            atom_projections=projs,
            fermi_level_eh=self._fermi_level_eh,
            vbm_eh=self._vbm_eh,
            cbm_eh=self._cbm_eh,
            band_gap_eh=self._band_gap_eh,
            state_identity=self._state_identity,
            periodic_backend=self._periodic_backend,
            labels=cleaned_labels,
            spin_polarized=self._spin_polarized,
        )

    def density_of_states(
        self,
        energies_eh: Sequence[float] | np.ndarray | None = None,
        *,
        kpoints: KPointSampling | None = None,
        broadening: str = "gaussian",
        sigma_eh: float = 0.01,
        n_points: int = 501,
        energy_window_eh: tuple[float, float] | None = None,
        projected: bool = True,
    ) -> DensityOfStatesResult:
        """Evaluate total, analytic integrated, and atom-projected DOS.

        When ``kpoints`` is ``None``, reuses the converged SCF Brillouin-zone
        mesh; passing a denser ``KPointSampling`` evaluates non-SCF bands on
        that mesh from the fixed converged potential without mutating state.
        """
        if self._closed:
            raise RuntimeError("PeriodicState has been closed")
        if (
            not isinstance(broadening, str)
            or broadening not in _ALLOWED_DOS_BROADENINGS
        ):
            allowed = ", ".join(sorted(_ALLOWED_DOS_BROADENINGS))
            raise ValueError(f"broadening must be one of: {allowed}")
        sigma = _finite_real_scalar(sigma_eh, label="sigma_eh", positive=True)
        want_proj = _strict_bool(projected, label="projected")

        if kpoints is None:
            dos_kpoints = self._kpoints
            eigs = self._scf_eigenvalues
            projs = self._scf_projections if want_proj else None
        else:
            if not isinstance(kpoints, KPointSampling):
                raise TypeError("kpoints must be a KPointSampling instance or None")
            dos_kpoints = kpoints
            eigs, projs = self._eval_native_bands(
                kpoints.kpoints_fractional, compute_projections=want_proj
            )

        if energies_eh is not None:
            if isinstance(energies_eh, np.ndarray):
                if np.iscomplexobj(energies_eh) or energies_eh.dtype == np.bool_:
                    raise ValueError(
                        "energies_eh must be a non-empty 1-D finite real array"
                    )
                if energies_eh.dtype == object and any(
                    isinstance(v, (bool, np.bool_, complex, np.complexfloating))
                    for v in energies_eh.flat
                ):
                    raise ValueError(
                        "energies_eh must be a non-empty 1-D finite real array"
                    )
            else:
                obj_grid = np.asarray(energies_eh, dtype=object)
                if (
                    obj_grid.ndim != 1
                    or obj_grid.size == 0
                    or any(
                        isinstance(v, (bool, np.bool_, complex, np.complexfloating))
                        for v in obj_grid.flat
                    )
                ):
                    raise ValueError(
                        "energies_eh must be a non-empty 1-D finite real array"
                    )
            grid = np.asarray(energies_eh, dtype=np.float64)
            if grid.ndim != 1 or grid.size == 0 or not np.all(np.isfinite(grid)):
                raise ValueError(
                    "energies_eh must be a non-empty 1-D finite real array"
                )
            grid = grid.copy()
        else:
            count = _strict_int(n_points, label="n_points", minimum=2)
            if energy_window_eh is not None:
                lo = _finite_real_scalar(
                    energy_window_eh[0], label="energy_window_eh[0]"
                )
                hi = _finite_real_scalar(
                    energy_window_eh[1], label="energy_window_eh[1]"
                )
                if not (hi > lo):
                    raise ValueError("energy_window_eh must satisfy low < high")
            else:
                pad = max(6.0 * sigma, 0.2)
                lo = float(eigs.min()) - pad
                hi = float(eigs.max()) + pad
            grid = np.linspace(lo, hi, count, dtype=np.float64)

        spin_factor = 1.0 if self._spin_polarized else 2.0
        total_dos, integrated_dos, projected_dos = _broaden_spectrum(
            grid,
            eigs,
            spin_factor * np.asarray(dos_kpoints.weights, dtype=np.float64),
            sigma=sigma,
            broadening=broadening,
            integrated=True,
            projections=projs,
        )
        assert integrated_dos is not None

        return DensityOfStatesResult(
            energies_eh=grid,
            total_dos=total_dos,
            integrated_dos=integrated_dos,
            projected_dos=projected_dos,
            fermi_level_eh=self._fermi_level_eh,
            broadening=broadening,
            sigma_eh=sigma,
            kpoints=dos_kpoints,
            state_identity=self._state_identity,
            periodic_backend=self._periodic_backend,
            spin_polarized=self._spin_polarized,
        )

    def cpks_hvp(
        self,
        direction: Sequence[Sequence[float]] | np.ndarray,
        *,
        tolerance: float = 1.0e-9,
        max_iterations: int = 64,
    ) -> typing.Any:
        """Compute an analytic periodic CPKS atomic Hessian-vector product ``H @ v``.

        Solves the matrix-free Sternheimer linear-response equations directly
        from this converged ``PeriodicState`` without re-running SCF on
        displaced geometries or mutating this state.
        """
        from . import _native
        from .phonons import PeriodicCpksHvpResult, _strict_real_array

        tol = _finite_real_scalar(tolerance, label="tolerance", positive=True)
        max_it = _strict_int(max_iterations, label="max_iterations", minimum=1)
        if max_it > 0xFFFFFFFF:
            raise ValueError("max_iterations must be <= 2**32 - 1")
        nat = len(self._cell.atoms)
        arr = _strict_real_array(direction, label="direction")
        if arr.shape == (nat, 3):
            flat = arr.reshape(3 * nat)
        elif arr.shape == (3 * nat,):
            flat = arr
        else:
            raise ValueError(
                f"direction must have shape ({nat}, 3) or ({3 * nat},), got {arr.shape}"
            )
        if not np.all(np.isfinite(flat)):
            raise ValueError("direction must contain finite real values")

        with self._lock:
            if self._closed or not self._calculation.value:
                raise RuntimeError("PeriodicState has been closed")
            fn = getattr(
                self._library,
                "generativeqc_calculation_periodic_cpks_hvp_v1",
                None,
            )
            if fn is None:
                raise NotImplementedError(
                    "native library lacks analytic periodic CPKS HVP"
                )
            dir_buf = (ctypes.c_double * (3 * nat))(*flat.tolist())
            out_buf = (ctypes.c_double * (3 * nat))()
            iters_c = ctypes.c_uint32(0)
            res_c = ctypes.c_double(0.0)
            _native.check(
                self._library,
                fn(
                    self._calculation,
                    dir_buf,
                    3 * nat,
                    float(tol),
                    int(max_it),
                    out_buf,
                    ctypes.byref(iters_c),
                    ctypes.byref(res_c),
                ),
                context=self._context,
            )
            hvp_arr = np.ctypeslib.as_array(out_buf).copy().reshape(nat, 3)

        return PeriodicCpksHvpResult(
            direction=flat.copy().reshape(nat, 3),
            value=hvp_arr,
            iterations=int(iters_c.value),
            residual=float(res_c.value),
            cell_identity=self._cell.identity,
            periodic_backend=self._periodic_backend,
            method=self._method,
        )

    def dfpt_qpoint(
        self,
        q_fractional: Sequence[float],
        *,
        tolerance: float = 1.0e-9,
        max_iterations: int = 64,
        masses_dalton: Sequence[float] | None = None,
    ) -> typing.Any:
        """Evaluate primitive-cell DFPT force constants ``Phi(q)`` and ``D(q)``.

        Computes the Hermitian force-constant matrix at arbitrary fractional
        phonon wavevector ``q_fractional`` directly on the primitive unit cell
        without supercell expansion or mutating this ``PeriodicState``.
        """
        from . import _native
        from .phonons import (
            _CM1_TO_THZ,
            PeriodicDfptQPointResult,
            _signed_frequencies_cm1,
            cell_origin_fc_to_dynamical_matrix,
        )

        qf = _vector3_tuple(q_fractional, label="q_fractional")
        tol = _finite_real_scalar(tolerance, label="tolerance", positive=True)
        max_it = _strict_int(max_iterations, label="max_iterations", minimum=1)
        if max_it > 0xFFFFFFFF:
            raise ValueError("max_iterations must be <= 2**32 - 1")
        nat = len(self._cell.atoms)
        n3 = 3 * nat

        with self._lock:
            if self._closed or not self._calculation.value:
                raise RuntimeError("PeriodicState has been closed")
            fn = getattr(
                self._library,
                "generativeqc_calculation_periodic_dfpt_qpoint_v2",
                None,
            )
            if fn is None:
                raise NotImplementedError(
                    "native library lacks primitive-cell periodic DFPT"
                )
            q_buf = (ctypes.c_double * 3)(qf[0], qf[1], qf[2])
            re_buf = (ctypes.c_double * (n3 * n3))()
            im_buf = (ctypes.c_double * (n3 * n3))()
            iters_c = ctypes.c_uint32(0)
            res_c = ctypes.c_double(0.0)
            raw_sym_c = ctypes.c_double(0.0)
            _native.check(
                self._library,
                fn(
                    self._calculation,
                    q_buf,
                    float(tol),
                    int(max_it),
                    re_buf,
                    im_buf,
                    ctypes.byref(iters_c),
                    ctypes.byref(res_c),
                    ctypes.byref(raw_sym_c),
                ),
                context=self._context,
            )
            fc_re = np.ctypeslib.as_array(re_buf).copy().reshape(n3, n3)
            fc_im = np.ctypeslib.as_array(im_buf).copy().reshape(n3, n3)

        fc_q = fc_re + 1j * fc_im
        dyn_q = cell_origin_fc_to_dynamical_matrix(
            self._cell, fc_q, qf, masses_dalton=masses_dalton
        )
        evals, evecs = np.linalg.eigh(dyn_q)
        freqs_cm1 = _signed_frequencies_cm1(evals)
        freqs_thz = freqs_cm1 * _CM1_TO_THZ
        return PeriodicDfptQPointResult(
            q_fractional=np.asarray(qf, dtype=np.float64),
            force_constants_q=fc_q,
            dynamical_matrix_q=dyn_q,
            frequencies_cm1=freqs_cm1,
            frequencies_thz=freqs_thz,
            eigenvalues_eh_bohr2_da=evals,
            eigenvectors=evecs.T,
            iterations=int(iters_c.value),
            max_residual=float(res_c.value),
            raw_symmetry_error=float(raw_sym_c.value),
            cell_identity=self._cell.identity,
            periodic_backend=self._periodic_backend,
            method=self._method,
        )

    def dfpt_dynamical_matrix(
        self,
        q_fractional: Sequence[float],
        *,
        tolerance: float = 1.0e-9,
        max_iterations: int = 64,
        masses_dalton: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Return the primitive-cell DFPT C-type dynamical matrix ``D(q)``."""
        res = self.dfpt_qpoint(
            q_fractional,
            tolerance=tolerance,
            max_iterations=max_iterations,
            masses_dalton=masses_dalton,
        )
        return res.dynamical_matrix_q.copy()

    def dfpt_phonons(
        self,
        qpoints: KPointSampling | Sequence[Sequence[float]],
        *,
        tolerance: float = 1.0e-9,
        max_iterations: int = 64,
        masses_dalton: Sequence[float] | None = None,
        labels: Sequence[tuple[int, str]] | None = None,
    ) -> typing.Any:
        """Compute primitive-cell DFPT phonon dispersion across arbitrary ``qpoints``.

        Evaluates :meth:`dfpt_qpoint` directly at every requested fractional
        wavevector (including non-commensurate paths) without supercell
        expansion, returning a detached :class:`PeriodicPhononResult`.
        """
        from .phonons import _CM1_TO_THZ, PeriodicPhononResult, _signed_frequencies_cm1

        if isinstance(qpoints, KPointSampling):
            pts = qpoints.kpoints_fractional
        else:
            pts = tuple(_vector3_tuple(pt, label="qpoint") for pt in qpoints)
            if not pts:
                raise ValueError("qpoints must be non-empty")

        nq = len(pts)
        n_prim = len(self._cell.atoms)
        n_modes = 3 * n_prim
        evals = np.zeros((nq, n_modes), dtype=np.float64)
        evecs = np.zeros((nq, n_modes, n_modes), dtype=np.complex128)
        measured_sym_err = 0.0
        measured_asr_res: float | None = None
        for iq, qf in enumerate(pts):
            qres = self.dfpt_qpoint(
                qf,
                tolerance=tolerance,
                max_iterations=max_iterations,
                masses_dalton=masses_dalton,
            )
            evals[iq] = qres.eigenvalues_eh_bohr2_da
            evecs[iq] = qres.eigenvectors
            fc_q = qres.force_constants_q
            measured_sym_err = max(measured_sym_err, float(qres.raw_symmetry_error))
            if all(abs(c - round(c)) <= 1.0e-12 for c in qf):
                blocks = fc_q.real.reshape(n_prim, 3, n_prim, 3)
                asr_val = float(np.max(np.abs(np.sum(blocks, axis=2))))
                measured_asr_res = (
                    asr_val
                    if measured_asr_res is None
                    else max(measured_asr_res, asr_val)
                )

        freqs_cm1 = _signed_frequencies_cm1(evals)
        freqs_thz = freqs_cm1 * _CM1_TO_THZ
        q_frac = np.asarray(pts, dtype=np.float64)
        q_cart = q_frac @ self._cell.reciprocal_lattice
        q_dist = np.zeros(nq, dtype=np.float64)
        if nq > 1:
            q_dist[1:] = np.cumsum(np.linalg.norm(np.diff(q_cart, axis=0), axis=1))

        cleaned_labels: tuple[tuple[int, str], ...] = ()
        if labels is not None:
            parsed: list[tuple[int, str]] = []
            for idx, name in labels:
                i = _strict_int(idx, label="label index", minimum=0)
                if i >= nq:
                    raise ValueError("label index out of bounds for qpoints")
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("label name must be a non-empty string")
                parsed.append((i, name))
            cleaned_labels = tuple(parsed)

        return PeriodicPhononResult(
            qpoints_fractional=q_frac,
            q_distances=q_dist,
            frequencies_cm1=freqs_cm1,
            frequencies_thz=freqs_thz,
            eigenvalues_eh_bohr2_da=evals,
            eigenvectors=evecs,
            supercell_mesh=(1, 1, 1),
            raw_symmetry_error=measured_sym_err,
            raw_asr_residual=measured_asr_res,
            asr_projected=False,
            periodic_backend=self._periodic_backend,
            method=self._method,
            labels=cleaned_labels,
        )


def _reject_unadmitted_periodic_system(
    system: typing.Any,
    *,
    method_name: str,
    capabilities: MethodCapabilities | None,
    operation: str,
) -> None:
    """Fail closed when a ``Cell`` reaches an endpoint without periodic admission."""
    if not isinstance(system, Cell):
        return
    periodic = None if capabilities is None else getattr(capabilities, "periodic", None)
    if (
        operation not in _PERIODIC_ADMITTED_OPERATIONS
        or periodic is None
        or not periodic.supported
    ):
        raise NotImplementedError(
            f"periodic Cell execution is not yet admitted for method "
            f"{method_name!r} in {operation}; finite molecular atom sequences "
            "remain the supported input contract"
        )


def _normalize_batch_systems(
    systems: typing.Any,
    *,
    method_name: str,
    capabilities: MethodCapabilities | None,
    operation: str,
) -> tuple[tuple[tuple[Atom, ...], ...], tuple[Cell, ...] | None]:
    """Materialize batch systems as either finite atom sequences or admitted periodic ``Cell``s.

    Single-use iterables are consumed once so generators are never exhausted by
    pre-validation. Mixing periodic ``Cell`` instances and finite atom sequences
    in one batch is rejected fail-closed.
    """
    _reject_unadmitted_periodic_system(
        systems,
        method_name=method_name,
        capabilities=capabilities,
        operation=operation,
    )
    if isinstance(systems, Cell):
        raise TypeError(
            "batch systems must be a sequence of systems, not a single Cell"
        )
    raw_items = list(systems)
    cells: list[Cell] = []
    finite_items: list[tuple[Atom, ...]] = []
    for item in raw_items:
        if isinstance(item, Cell):
            _reject_unadmitted_periodic_system(
                item,
                method_name=method_name,
                capabilities=capabilities,
                operation=operation,
            )
            cells.append(item)
            finite_items.append(item.atoms)
        else:
            finite_items.append(tuple(Atom.from_value(atom) for atom in item))
    if cells and len(cells) != len(raw_items):
        raise NotImplementedError(
            f"cannot mix periodic Cell and finite molecular systems in {operation}"
        )
    return tuple(finite_items), (tuple(cells) if cells else None)


def _normalize_finite_systems(
    systems: typing.Any,
    *,
    method_name: str,
    capabilities: MethodCapabilities | None,
    operation: str,
) -> tuple[tuple[Atom, ...], ...]:
    """Materialize a batch of finite atom sequences while rejecting unadmitted ``Cell`` inputs.

    Single-use iterables are consumed once so generators are never exhausted by
    pre-validation.
    """
    _reject_unadmitted_periodic_system(
        systems,
        method_name=method_name,
        capabilities=capabilities,
        operation=operation,
    )
    normalized: list[tuple[Atom, ...]] = []
    for system in systems:
        _reject_unadmitted_periodic_system(
            system,
            method_name=method_name,
            capabilities=capabilities,
            operation=operation,
        )
        normalized.append(tuple(Atom.from_value(atom) for atom in system))
    return tuple(normalized)
