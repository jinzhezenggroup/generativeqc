"""Scalar semilocal Gaussian ECPs in the BSE/NWChem convention.

The highest angular channel is the local residual potential; lower channels
are projector differences, not absolute potentials. Radial coefficients
multiply r**(n-2) exp(-alpha*r*r). The separate Coulomb tail uses Z-core.
No runtime reference-package dependency or implicit parameter download.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generativeqc_compiler.integral.ecp_policy import (
    MAX_CPU_POLAR_POINTS,
    MAX_CPU_RADIAL_POINTS,
)

from .basis import BasisSet, load_basis, validate_ecp_data
from .elements import checked_integer

_SMALL_CORE_HALIDE_ECP_ELECTRONS = {35: 10, 53: 28}

# Canonical Stuttgart-Cologne small-core scalar MDF ECP parameters
# (Peterson et al., J. Chem. Phys. 119, 11113 (2003)), matching
# src/integrals/ecp_f12_catalog.cpp and BSE/PySCF cc-pVnZ-PP records (#3529).
_CANONICAL_SMALL_CORE_MDF_TERMS: dict[
    int, tuple[tuple[int, int, float, float], ...]
] = {
    # Br (Z=35) ECP10MDF
    35: (
        (0, 2, 70.024257, 49.962834),
        (0, 2, 31.178412, 370.014205),
        (0, 2, 7.156593, 10.241439),
        (1, 2, 46.773471, 99.112244),
        (1, 2, 46.184120, 198.253046),
        (1, 2, 21.713858, 28.261740),
        (1, 2, 20.941792, 56.623366),
        (2, 2, 50.698839, -18.605853),
        (2, 2, 50.644764, -27.923280),
        (2, 2, 15.447509, -0.379693),
        (2, 2, 15.500259, -0.780583),
        (2, 2, 2.800391, 0.035968),
        (2, 2, 1.077480, 0.094397),
        (3, 2, 14.465606, -1.091269),
        (3, 2, 21.234065, -2.887691),
    ),
    # I (Z=53) ECP28MDF
    53: (
        (0, 2, 40.033376, 49.989649),
        (0, 2, 17.300576, 281.006556),
        (0, 2, 8.851720, 61.416739),
        (1, 2, 15.720141, 67.416239),
        (1, 2, 15.208222, 134.807696),
        (1, 2, 8.294186, 14.566548),
        (1, 2, 7.753949, 28.968422),
        (2, 2, 13.817751, 35.538756),
        (2, 2, 13.587805, 53.339759),
        (2, 2, 6.947630, 9.716466),
        (2, 2, 6.960099, 14.977500),
        (3, 2, 18.522950, -20.176618),
        (3, 2, 18.251035, -26.088077),
        (3, 2, 7.557901, -0.220434),
        (3, 2, 7.597404, -0.221646),
    ),
}

_ALLOWED_ECP_FIELDS = {
    "ecp_type",
    "angular_momentum",
    "r_exponents",
    "gaussian_exponents",
    "coefficients",
}


def _matches_canonical_small_core_mdf(atomic_number: int, ecp_data: str | None) -> bool:
    """Verify exact canonical ECP10MDF (Br) / ECP28MDF (I) scientific identity."""
    expected = _CANONICAL_SMALL_CORE_MDF_TERMS.get(atomic_number)
    if expected is None or not ecp_data:
        return False
    try:
        potentials = json.loads(ecp_data)
        validate_ecp_data(potentials)
    except (TypeError, ValueError, NotImplementedError):
        return False
    channels = [p["angular_momentum"][0] for p in potentials]
    if len(set(channels)) != len(channels):
        return False
    local = max(channels)
    if local != 4:
        return False
    matched = [False] * len(expected)
    for potential in potentials:
        if set(potential) - _ALLOWED_ECP_FIELDS or len(potential["coefficients"]) != 1:
            return False
        channel = potential["angular_momentum"][0]
        for power, exponent_raw, coefficient_raw in zip(
            potential["r_exponents"],
            potential["gaussian_exponents"],
            potential["coefficients"][0],
            strict=True,
        ):
            exponent = float(exponent_raw)
            coefficient = float(coefficient_raw)
            if channel == local:
                if coefficient != 0.0:
                    return False
                continue
            found = False
            for idx, (exp_ch, exp_pow, exp_alpha, exp_coeff) in enumerate(expected):
                if matched[idx]:
                    continue
                if (
                    channel == exp_ch
                    and power == exp_pow
                    and abs(exponent - exp_alpha) <= 1.0e-12 * max(1.0, abs(exp_alpha))
                    and abs(coefficient - exp_coeff)
                    <= 1.0e-12 * max(1.0, abs(exp_coeff))
                ):
                    matched[idx] = True
                    found = True
                    break
            if not found:
                return False
    return all(matched)


def _small_core_halide_ecp_spherical_g(basis: typing.Any, atoms: typing.Any) -> bool:
    """Return True when every ECP atom matches canonical Br ECP10MDF / I ECP28MDF in a spherical basis (#3529)."""
    if not isinstance(basis, BasisSet) or basis.representation != "spherical":
        return False
    has_ecp = False
    for atom in atoms:
        element = basis.by_element.get(atom.atomic_number)
        core = element.ecp_core_electrons if element else 0
        if not core:
            continue
        if _SMALL_CORE_HALIDE_ECP_ELECTRONS.get(atom.atomic_number) != core:
            return False
        if not _matches_canonical_small_core_mdf(atom.atomic_number, element.ecp_data):
            return False
        has_ecp = True
    return has_ecp


def resolve_ecp(basis: typing.Any, atoms: typing.Any) -> typing.Any:
    """Resolve immutable source records to atom-mapped scalar residual terms."""
    cores, terms = [], []
    metadata = basis.by_element if isinstance(basis, BasisSet) else {}
    max_orbital_angular = 4 if _small_core_halide_ecp_spherical_g(basis, atoms) else 3
    for atom_index, atom in enumerate(atoms):
        element = metadata.get(atom.atomic_number)
        core = element.ecp_core_electrons if element else 0
        cores.append(core)
        if not core:
            continue
        if core >= atom.atomic_number:
            raise ValueError("ECP core count must leave a positive ionic charge")
        potentials = json.loads(element.ecp_data)
        # Requires ecp_type == "scalar_ecp" and one angular channel per record,
        # as well as valid radial arrays, before interpreting the local channel.
        validate_ecp_data(potentials)
        channels = [p["angular_momentum"][0] for p in potentials]
        if len(set(channels)) != len(channels):
            raise ValueError("duplicate ECP angular channel")
        local = max(channels)
        if local > 4:
            raise NotImplementedError(
                "ECP local channel must be s/p/d/f/g; projectors at most f"
            )
        if any(s.angular_momentum > max_orbital_angular for s in element.shells):
            raise NotImplementedError(
                "ECP execution supports orbital s/p/d/f/g shells for spherical small-core Br/I ECPs"
                if max_orbital_angular == 4
                else "ECP execution supports orbital s/p/d/f shells"
            )
        for potential in potentials:
            if set(potential) - {
                "ecp_type",
                "angular_momentum",
                "r_exponents",
                "gaussian_exponents",
                "coefficients",
            }:
                raise NotImplementedError(
                    "unknown ECP parameter fields require an explicit format conversion"
                )
            if len(potential["coefficients"]) != 1:
                raise NotImplementedError(
                    "ECP requires exactly one scalar coefficient row"
                )
            channel = potential["angular_momentum"][0]
            for power, exponent, coefficient in zip(
                potential["r_exponents"],
                potential["gaussian_exponents"],
                potential["coefficients"][0],
                strict=True,
            ):
                if power > 4:
                    raise NotImplementedError(
                        "ECP radial powers are supported from 0 through 4"
                    )
                terms.append(
                    (
                        atom_index,
                        -1 if channel == local else channel,
                        power,
                        float(exponent),
                        float(coefficient),
                    )
                )
    if terms:
        # Applies to mixed all-electron/ECP atoms too.
        for atom in atoms:
            element = metadata.get(atom.atomic_number)
            if element is None:
                raise NotImplementedError(
                    f"basis {basis.name!r} has no element Z={atom.atomic_number}"
                )
            if any(s.angular_momentum > max_orbital_angular for s in element.shells):
                raise NotImplementedError(
                    "ECP execution supports orbital s/p/d/f/g shells for spherical small-core Br/I ECPs"
                    if max_orbital_angular == 4
                    else "ECP execution supports orbital s/p/d/f shells"
                )
    return tuple(cores), tuple(terms)


@dataclass(frozen=True)
class ECPIntegrals:
    """Separate residual matrices and atom/xyz energy derivatives (Hartree/bohr)."""

    local: np.ndarray
    nonlocal_: np.ndarray
    local_derivative: np.ndarray | None
    nonlocal_derivative: np.ndarray | None
    radial_points: int
    polar_points: int
    backend: str
    model_identity: str

    def quadrature_difference(self, refined: typing.Any) -> typing.Any:
        """Empirical discretization evidence; not a rigorous error bound."""
        if (
            not isinstance(refined, ECPIntegrals)
            or refined.local.shape != self.local.shape
            or refined.model_identity != self.model_identity
        ):
            raise ValueError(
                "quadrature comparisons require matching ECP models, geometry and matrix layouts"
            )
        result = {
            "local_matrix_max_abs": float(np.max(np.abs(self.local - refined.local))),
            "nonlocal_matrix_max_abs": float(
                np.max(np.abs(self.nonlocal_ - refined.nonlocal_))
            ),
        }
        if self.local_derivative is not None and refined.local_derivative is not None:
            result.update(
                local_derivative_max_abs=float(
                    np.max(np.abs(self.local_derivative - refined.local_derivative))
                ),
                nonlocal_derivative_max_abs=float(
                    np.max(
                        np.abs(self.nonlocal_derivative - refined.nonlocal_derivative)
                    )
                ),
            )
        return result

    @property
    def matrix(self) -> typing.Any:
        return self.local + self.nonlocal_

    def contract(self, weights: typing.Any) -> typing.Any:
        """Contract fixed arbitrary real AO weights, including nonsymmetric ones."""
        if self.local_derivative is None:
            raise ValueError("ECP derivatives were not requested")
        if np.iscomplexobj(weights):
            raise TypeError("ECP weights must be real")
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != self.local.shape or not np.isfinite(weights).all():
            raise ValueError("ECP weights must be finite and match the full AO matrix")
        return np.einsum(
            "axij,ij->ax", self.local_derivative + self.nonlocal_derivative, weights
        )


def ecp_integrals(
    atoms: typing.Any,
    basis: typing.Any,
    *,
    charge: typing.Any = 0,
    multiplicity: typing.Any = 1,
    device: typing.Any = "cpu",
    derivatives: typing.Any = True,
    radial_points: typing.Any = 160,
    polar_points: typing.Any = 32,
) -> typing.Any:
    """Evaluate native ECP residuals, without SCF or evaluating electron repulsion.

    Quadrature settings are explicit. Compare a refined grid to assess
    discretization error independently from floating-point/backend differences.
    CPU raw-integral diagnostics admit up to 1536 radial and 192 polar points;
    CUDA retains its 512/96 limits. These controls do not change the checked
    SCF/force quadrature or promote any electronic/second-order capability.
    """
    from . import _native
    from .basis_capabilities import resolved_basis_metadata
    from .calculator import Atom, Calculator
    from .profiles import canonical_hash

    if not isinstance(basis, BasisSet):
        raise TypeError("ECP evaluation requires an owned canonical BasisSet")
    atoms = tuple(Atom.from_value(a) for a in atoms)
    radial_points = checked_integer(
        radial_points,
        "radial points",
        low=16,
        high=MAX_CPU_RADIAL_POINTS if device == "cpu" else 512,
    )
    polar_points = checked_integer(
        polar_points,
        "polar points",
        low=8,
        high=MAX_CPU_POLAR_POINTS if device == "cpu" else 96,
    )
    if type(derivatives) is not bool:
        raise TypeError("derivatives must be boolean")
    resolve_ecp(basis, atoms)
    qualified_halide_g = _small_core_halide_ecp_spherical_g(basis, atoms)
    ecp_operator = "nuclear_attraction"
    ecp_derivative_order = 1 if derivatives else 0
    ecp_consumer = "full_df" if device == "cuda" and qualified_halide_g else None
    shells = basis.shells_for(
        atoms,
        backend=device,
        operator=ecp_operator,
        derivative_order=ecp_derivative_order,
        consumer=ecp_consumer,
    )
    calculator = Calculator(basis=basis, device=device)
    context = ctypes.c_void_p()
    _native.check(
        calculator._library,
        calculator._library.generativeqc_context_create(
            ctypes.byref(calculator._context_descriptor()), ctypes.byref(context)
        ),
    )
    system = None
    try:
        system = calculator._create_native_system(
            context,
            atoms,
            charge,
            multiplicity,
            operator=ecp_operator,
            derivative_order=ecp_derivative_order,
            consumer=ecp_consumer,
        )
        n = sum(
            (s.angular_momentum + 1) * (s.angular_momentum + 2) // 2
            if basis.representation == "cartesian"
            else 2 * s.angular_momentum + 1
            for s in shells
        )
        ncoord = 3 * len(atoms) if derivatives else 0
        output = np.empty((2, 1 + ncoord, n, n), dtype=np.float64)
        _native.check(
            calculator._library,
            calculator._library.generativeqc_system_ecp_integrals(
                context,
                system,
                radial_points,
                polar_points,
                derivatives,
                output.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                output.size,
            ),
            context=context,
        )
        if not np.isfinite(output).all():
            raise ArithmeticError("nonfinite ECP integral output")
        output.setflags(write=False)
        return ECPIntegrals(
            output[0, 0],
            output[1, 0],
            output[0, 1:].reshape(len(atoms), 3, n, n) if derivatives else None,
            output[1, 1:].reshape(len(atoms), 3, n, n) if derivatives else None,
            radial_points,
            polar_points,
            device,
            canonical_hash(
                {
                    "basis": resolved_basis_metadata(
                        basis,
                        shells,
                        atoms,
                        representation=basis.representation,
                        charge=charge,
                        multiplicity=multiplicity,
                        role="orbital",
                    )["mathematical_identity"],
                    "geometry": [(a.atomic_number, a.position) for a in atoms],
                }
            ),
        )
    finally:
        if system is not None:
            calculator._library.generativeqc_system_destroy(system)
        calculator._library.generativeqc_context_destroy(context)


_BUNDLED_ECP_DIR = Path(__file__).resolve().parent / "data" / "ecp"
_BUNDLED_ECP_MANIFEST = _BUNDLED_ECP_DIR / "manifest.json"


def _load_ecp_manifest() -> dict[str, typing.Any]:
    payload = json.loads(_BUNDLED_ECP_MANIFEST.read_text(encoding="utf-8"))
    if payload.get("schema") != "generativeqc.ecp-basis-pack" or payload.get(
        "schema_version"
    ) != 1:
        raise ValueError("unsupported bundled ECP basis manifest schema")
    return payload


def bundled_ecp_basis_names() -> tuple[str, ...]:
    """Return canonical selectors for offline-imported heavy-element ECP basis sets."""
    return tuple(sorted(_load_ecp_manifest()["bases"]))


def load_ecp_basis(name: str) -> BasisSet:
    """Load and checksum-verify a bundled heavy-element BSE ECP basis record.

    Returned records carry full BSE provenance and scalar ECP definitions, and
    can be passed directly to ``Calculator(basis=load_ecp_basis("def2-svp"))``.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("ECP basis name must be a non-empty string")
    canonical = name.strip().lower().replace("_", "-")
    entry = _load_ecp_manifest()["bases"].get(canonical)
    if entry is None:
        supported = ", ".join(bundled_ecp_basis_names())
        raise ValueError(
            f"unknown bundled ECP basis {name!r}; available: {supported}"
        )
    path = _BUNDLED_ECP_DIR / str(entry["file"])
    actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_sha != entry["output_sha256"]:
        raise RuntimeError(
            f"bundled ECP basis {canonical!r} failed SHA-256 verification"
        )
    basis = load_basis(path)
    if basis.identity != entry["basis_identity"]:
        raise RuntimeError(
            f"bundled ECP basis {canonical!r} identity mismatch against manifest"
        )
    return basis
