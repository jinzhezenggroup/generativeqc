"""Native double-hybrid DFT evaluation on top of MethodIR, KS SCF, and PT2.

Double-hybrid density functionals combine:
1. A self-consistent Kohn-Sham reference (semilocal XC + exact exchange),
2. Spin-component-scaled second-order perturbation energy evaluated on the
   converged canonical Kohn-Sham orbitals (``c_os * E_PT2^(OS) + c_ss * E_PT2^(SS)``),
3. Optional pinned dispersion correction (D3(BJ) or D4(BJ-EEQ-ATM)).

All three stages execute strictly through GenerativeQC's native C++ engines
with no external runtime library calls.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from generativeqc_compiler.method import (
    METHOD_CATALOG,
    D3Spec,
    D4Spec,
    DispersionCorrectionPrimitive,
    MethodIR,
    MethodSpec,
    PT2CorrelationPrimitive,
    resolve_method,
)

from .calculator import Atom, Calculator
from .dispersion import evaluate_d3_correction, evaluate_d4_correction
from .elements import atomic_number

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from .ks import KsOptions

# Human-readable hyphenated aliases mapped to their canonical catalog names.
_DOUBLE_HYBRID_ALIASES: dict[str, str] = {
    "B2GP-PLYP": "B2GPPLYP",
    "B2GP-PLYP-D3(BJ)": "B2GPPLYP-D3(BJ)",
    "B2GP-PLYP-D4(BJ-EEQ-ATM)": "B2GPPLYP-D4(BJ-EEQ-ATM)",
    "DSD-PBEP86": "DSDPBEP86",
    "DSD-PBEP86-D3(BJ)": "DSDPBEP86-D3(BJ)",
    "DSD-PBEP86-D4(BJ-EEQ-ATM)": "DSDPBEP86-D4(BJ-EEQ-ATM)",
    "DSD-BLYP": "DSDBLYP",
    "DSD-BLYP-D3(BJ)": "DSDBLYP-D3(BJ)",
    "DSD-BLYP-D4(BJ-EEQ-ATM)": "DSDBLYP-D4(BJ-EEQ-ATM)",
}


@dataclass(frozen=True)
class DoubleHybridResult:
    """Immutable energy decomposition and provenance of one double-hybrid run.

    All energies are in Hartree. ``energy`` equals
    ``ks_energy + pt2_correlation_energy + dispersion_energy``.
    """

    method: str
    energy: float
    ks_energy: float
    pt2_opposite_spin_energy: float
    pt2_same_spin_energy: float
    pt2_opposite_spin_scale: float
    pt2_same_spin_scale: float
    pt2_correlation_energy: float
    dispersion_energy: float
    converged: bool
    iterations: int
    spin: str
    frozen_core: int
    method_identity: str
    manifest_identity: str


def available_double_hybrids() -> tuple[str, ...]:
    """Return canonical double-hybrid method identifiers from the audited catalog."""
    return tuple(
        sorted(
            name
            for name, spec in METHOD_CATALOG.items()
            if spec.pt2_correlation is not None
        )
    )


def _normalize_double_hybrid_name(name: str) -> str:
    """Normalize case and common hyphenated double-hybrid names to catalog keys."""
    upper = name.strip().upper()
    if upper in _DOUBLE_HYBRID_ALIASES:
        return _DOUBLE_HYBRID_ALIASES[upper]
    # Preserve exact case for D3(BJ) / D4(BJ-EEQ-ATM) suffixes already uppercase.
    return upper


def _extract_atoms(
    atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
) -> tuple[list[Atom], np.ndarray, np.ndarray]:
    """Normalize atom descriptors into Atom objects, atomic numbers, and Bohr xyz."""
    atom_list: list[Atom] = []
    zs: list[int] = []
    coords: list[list[float]] = []
    for item in atoms:
        if isinstance(item, Atom):
            atom_list.append(item)
            zs.append(int(item.atomic_number))
            coords.append([float(v) for v in item.position])
        else:
            species, position = item
            z = atomic_number(species)
            pos = tuple(float(v) for v in position)
            if len(pos) != 3:
                raise ValueError("each atom coordinate must have length 3")
            atom_list.append(Atom(z, pos))
            zs.append(int(z))
            coords.append(list(pos))
    if not atom_list:
        raise ValueError("double-hybrid evaluation requires at least one atom")
    return (
        atom_list,
        np.asarray(zs, dtype=np.int32),
        np.asarray(coords, dtype=np.float64),
    )


def evaluate_double_hybrid(
    atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
    method: str | MethodSpec | MethodIR,
    *,
    basis: typing.Any = "def2-svp",
    charge: int = 0,
    multiplicity: int = 1,
    unrestricted: bool | None = None,
    frozen_core: int | None = None,
    ks_options: KsOptions | None = None,
    energy_tolerance: float = 1.0e-10,
    density_tolerance: float = 1.0e-7,
    max_iterations: int = 100,
    denominator_threshold: float = 1.0e-10,
    pt2_budget_bytes: int = 1024 * 1024 * 1024,
    basis_representation: str = "spherical",
) -> DoubleHybridResult:
    """Evaluate a double-hybrid DFT total energy using native KS SCF + PT2 + dispersion.

    Accepts any canonical double-hybrid name (such as ``"B2PLYP"``,
    ``"B2PLYP-D3(BJ)"``, ``"B2GP-PLYP-D3(BJ)"``, ``"PBE0-DH"``,
    ``"DSD-PBEP86-D3(BJ)"``, ``"DSD-BLYP-D3(BJ)"``, ``"R2SCAN0-DH"``, or their
    ``-D4(BJ-EEQ-ATM)`` composites) as well as explicit :class:`MethodSpec` or
    :class:`MethodIR` objects containing a :class:`PT2CorrelationPrimitive`.
    """
    if type(charge) is not int:
        raise TypeError("charge must be an int")
    if type(multiplicity) is not int or multiplicity < 1:
        raise ValueError("multiplicity must be a positive integer")
    spin = (
        ("polarized" if multiplicity > 1 else "unpolarized")
        if unrestricted is None
        else ("polarized" if unrestricted else "unpolarized")
    )
    if isinstance(method, MethodIR):
        method_ir = method
        if method_ir.spin != spin:
            raise ValueError(
                f"MethodIR spin {method_ir.spin!r} does not match requested spin {spin!r}"
            )
    elif isinstance(method, MethodSpec):
        method_ir = resolve_method(method, spin=spin)
    elif isinstance(method, str):
        method_ir = resolve_method(_normalize_double_hybrid_name(method), spin=spin)
    else:
        raise TypeError("method must be a method name, MethodSpec, or MethodIR")

    pt2_primitives = tuple(
        p for p in method_ir.primitives if isinstance(p, PT2CorrelationPrimitive)
    )
    if len(pt2_primitives) != 1:
        raise ValueError(
            f"method {method_ir.identifier!r} does not declare a PT2CorrelationPrimitive"
        )
    pt2_spec = pt2_primitives[0].specification
    dispersion_primitives = tuple(
        p for p in method_ir.primitives if isinstance(p, DispersionCorrectionPrimitive)
    )
    electronic_primitives = tuple(
        p
        for p in method_ir.primitives
        if not isinstance(p, (PT2CorrelationPrimitive, DispersionCorrectionPrimitive))
    )
    electronic_ir = MethodIR(
        f"{method_ir.identifier}-KS",
        method_ir.spin,
        electronic_primitives,
        basis=method_ir.basis,
    )

    atom_list, atomic_numbers, coordinates = _extract_atoms(atoms)
    if frozen_core is not None and (
        type(frozen_core) is not int or not 0 <= frozen_core <= 0xFFFFFFFF
    ):
        raise ValueError("frozen_core must be an integer in [0, 2**32 - 1]")
    resolved_frozen_core = 0 if frozen_core is None else frozen_core
    if pt2_spec.frozen_core and resolved_frozen_core == 0:
        raise ValueError(
            "PT2CorrelationSpec declares frozen_core=True; pass an explicit "
            "positive frozen_core orbital count"
        )
    if not pt2_spec.frozen_core and resolved_frozen_core > 0:
        raise ValueError(
            "frozen_core > 0 requires a PT2CorrelationSpec with frozen_core=True "
            "so MethodIR identity matches execution"
        )

    if ks_options is not None:
        from .ks import KsOptions as _KsOptions

        if not isinstance(ks_options, _KsOptions):
            raise TypeError("ks_options must be KsOptions")
        if ks_options.functional is not None or ks_options.composition is not None:
            raise ValueError(
                "ks_options for evaluate_double_hybrid may only set execution controls"
            )
    from ._ks_snapshot import NativeKsSnapshot

    calc = Calculator(
        method=electronic_ir,
        basis=basis,
        basis_representation=basis_representation,
        device="cpu",
        ks_options=ks_options,
        energy_tolerance=energy_tolerance,
        density_tolerance=density_tolerance,
        max_iterations=max_iterations,
    )
    with calc.prepare_batch(
        [atom_list],
        charges=[charge],
        multiplicities=[multiplicity],
        ks_export=True,
    ) as batch:
        batch_result = batch.execute(properties=("energy",))
        item = batch_result.items[0]
        if not item.succeeded or not item.converged:
            raise RuntimeError(
                f"double-hybrid KS SCF failed for {method_ir.identifier!r}: "
                f"{item.status_message} (converged={item.converged})"
            )
        ks_energy = float(item.energy)
        iterations = int(item.iterations)
        snapshot = NativeKsSnapshot(
            batch,
            0,
            allow_reference_domain=True,
            defer_cpu_grid_wire=True,
        )
        try:
            e_os, e_ss = snapshot.pt2_spin_energies(
                frozen_core=resolved_frozen_core,
                denominator_threshold=denominator_threshold,
                budget_bytes=pt2_budget_bytes,
            )
        finally:
            snapshot.close()

    dispersion_energy = 0.0
    if dispersion_primitives:
        disp_spec = dispersion_primitives[0].specification
        disp_ir = MethodIR(
            f"{method_ir.identifier}-DISP",
            method_ir.spin,
            (*electronic_primitives, dispersion_primitives[0]),
            basis=method_ir.basis,
        )
        if isinstance(disp_spec, D3Spec):
            dispersion_energy = float(
                evaluate_d3_correction(disp_ir, atomic_numbers, coordinates).energy
            )
        elif isinstance(disp_spec, D4Spec):
            dispersion_energy = float(
                evaluate_d4_correction(
                    disp_ir,
                    atomic_numbers,
                    coordinates,
                    total_charge=float(charge),
                ).energy
            )
        else:
            raise NotImplementedError(
                f"unsupported dispersion correction for double hybrid: {type(disp_spec).__name__}"
            )

    c_os = float(pt2_spec.opposite_spin)
    c_ss = float(pt2_spec.same_spin)
    pt2_energy = c_os * e_os + c_ss * e_ss
    total_energy = ks_energy + pt2_energy + dispersion_energy
    return DoubleHybridResult(
        method=method_ir.identifier,
        energy=total_energy,
        ks_energy=ks_energy,
        pt2_opposite_spin_energy=e_os,
        pt2_same_spin_energy=e_ss,
        pt2_opposite_spin_scale=c_os,
        pt2_same_spin_scale=c_ss,
        pt2_correlation_energy=pt2_energy,
        dispersion_energy=dispersion_energy,
        converged=True,
        iterations=iterations,
        spin=method_ir.spin,
        frozen_core=resolved_frozen_core,
        method_identity=method_ir.identity,
        manifest_identity=method_ir.manifest_identity,
    )
