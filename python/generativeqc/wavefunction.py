"""Wavefunction and real-space electronic-structure post-analysis.

Provides self-contained, production-grade post-analysis directly from detached
:class:`generativeqc.ElectronicDensity` objects without requiring PySCF or any
external wavefunction post-processor:

- Population and bond-order analysis: Mulliken and Lowdin atomic charges and
  spin populations, Mayer and Wiberg (Lowdin) bond-order matrices, Mayer total,
  bonded, and free atomic valences, and natural orbitals.
- Exact analytic real-space fields (using native FP64 AO value/gradient/Hessian
  jets): electron density, spin density, density gradient and Laplacian,
  reduced density gradient (RDG) and ``sign(lambda_2) * rho`` for NCI weak
  interaction analysis, kinetic energy density ``tau``, Becke-Edgecombe ELF,
  Schmider-Becke LOL, and exact analytic McMurchie-Davidson molecular
  electrostatic potential (ESP).
- Quantitative molecular ESP surface analysis on a density isosurface
  (surface area, extrema, Politzer GIPF variances and balance parameter, and
  molecular polarity index).
- Conceptual DFT condensed and real-space Fukui functions and dual descriptor.
- Orbital composition (Mulliken, Lowdin, Ros-Schuit SCPA) and broadened
  TDOS/PDOS curves.
- Standard Gaussian ``.cube`` field export and ``.molden`` wavefunction export.
"""

from __future__ import annotations

import ctypes
import math
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _native
from ._electronic_properties import ElectronicDensity, _bind, _pointer
from .elements import SYMBOLS

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .calculator import Shell

HARTREE_TO_KCAL_MOL = 627.5094740631
"""Conversion factor from Hartree to kcal/mol (CODATA 2022)."""

REAL_SPACE_FIELDS = frozenset(
    {
        "density",
        "spin_density",
        "gradient",
        "gradient_norm",
        "laplacian",
        "hessian_eigenvalues",
        "rdg",
        "sign_lambda2_rho",
        "kinetic_energy_density",
        "elf",
        "lol",
        "esp",
    }
)
"""Supported field names for :func:`evaluate_real_space_fields` and :func:`write_field_cube`."""

_CARTESIAN_ORDERS: dict[int, tuple[tuple[int, int, int], ...]] = {
    0: ((0, 0, 0),),
    1: ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    2: ((2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2)),
    3: (
        (3, 0, 0),
        (2, 1, 0),
        (2, 0, 1),
        (1, 2, 0),
        (1, 1, 1),
        (1, 0, 2),
        (0, 3, 0),
        (0, 2, 1),
        (0, 1, 2),
        (0, 0, 3),
    ),
}

# Exact spherical-to-Cartesian polynomial coefficients in libcint/CCA order:
# spherical m = -l..+l mapped onto Cartesian tuples in _CARTESIAN_ORDERS[l].
# Each row gives coefficients of x^lx y^ly z^lz for the unit-sphere-normalized
# real solid harmonic Y_{lm}(r) / r^l.
_SPHERICAL_TO_CARTESIAN: dict[int, np.ndarray] = {
    0: np.array([[math.sqrt(1.0 / (4.0 * math.pi))]], dtype=np.float64),
    1: np.eye(3, dtype=np.float64) * math.sqrt(3.0 / (4.0 * math.pi)),
    2: np.array(
        [
            # d_{-2}: sqrt(15/(4pi)) * xy
            [0.0, math.sqrt(15.0 / (4.0 * math.pi)), 0.0, 0.0, 0.0, 0.0],
            # d_{-1}: sqrt(15/(4pi)) * yz
            [0.0, 0.0, 0.0, 0.0, math.sqrt(15.0 / (4.0 * math.pi)), 0.0],
            # d_{0}: sqrt(5/(16pi)) * (2z^2 - x^2 - y^2)
            [
                -math.sqrt(5.0 / (16.0 * math.pi)),
                0.0,
                0.0,
                -math.sqrt(5.0 / (16.0 * math.pi)),
                0.0,
                2.0 * math.sqrt(5.0 / (16.0 * math.pi)),
            ],
            # d_{+1}: sqrt(15/(4pi)) * xz
            [0.0, 0.0, math.sqrt(15.0 / (4.0 * math.pi)), 0.0, 0.0, 0.0],
            # d_{+2}: sqrt(15/(16pi)) * (x^2 - y^2)
            [
                math.sqrt(15.0 / (16.0 * math.pi)),
                0.0,
                0.0,
                -math.sqrt(15.0 / (16.0 * math.pi)),
                0.0,
                0.0,
            ],
        ],
        dtype=np.float64,
    ),
    3: np.array(
        [
            # f_{-3}: sqrt(35/(32pi)) * (3 x^2 y - y^3)
            [
                0.0,
                3.0 * math.sqrt(35.0 / (32.0 * math.pi)),
                0.0,
                0.0,
                0.0,
                0.0,
                -math.sqrt(35.0 / (32.0 * math.pi)),
                0.0,
                0.0,
                0.0,
            ],
            # f_{-2}: sqrt(105/(4pi)) * xyz
            [
                0.0,
                0.0,
                0.0,
                0.0,
                math.sqrt(105.0 / (4.0 * math.pi)),
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            # f_{-1}: sqrt(21/(32pi)) * (4 y z^2 - x^2 y - y^3)
            [
                0.0,
                -math.sqrt(21.0 / (32.0 * math.pi)),
                0.0,
                0.0,
                0.0,
                0.0,
                -math.sqrt(21.0 / (32.0 * math.pi)),
                0.0,
                4.0 * math.sqrt(21.0 / (32.0 * math.pi)),
                0.0,
            ],
            # f_{0}: sqrt(7/(16pi)) * (2 z^3 - 3 x^2 z - 3 y^2 z)
            [
                0.0,
                0.0,
                -3.0 * math.sqrt(7.0 / (16.0 * math.pi)),
                0.0,
                0.0,
                0.0,
                0.0,
                -3.0 * math.sqrt(7.0 / (16.0 * math.pi)),
                0.0,
                2.0 * math.sqrt(7.0 / (16.0 * math.pi)),
            ],
            # f_{+1}: sqrt(21/(32pi)) * (4 x z^2 - x^3 - x y^2)
            [
                -math.sqrt(21.0 / (32.0 * math.pi)),
                0.0,
                0.0,
                -math.sqrt(21.0 / (32.0 * math.pi)),
                0.0,
                4.0 * math.sqrt(21.0 / (32.0 * math.pi)),
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            # f_{+2}: sqrt(105/(16pi)) * (x^2 z - y^2 z)
            [
                0.0,
                0.0,
                math.sqrt(105.0 / (16.0 * math.pi)),
                0.0,
                0.0,
                0.0,
                0.0,
                -math.sqrt(105.0 / (16.0 * math.pi)),
                0.0,
                0.0,
            ],
            # f_{+3}: sqrt(35/(32pi)) * (x^3 - 3 x y^2)
            [
                math.sqrt(35.0 / (32.0 * math.pi)),
                0.0,
                0.0,
                -3.0 * math.sqrt(35.0 / (32.0 * math.pi)),
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        ],
        dtype=np.float64,
    ),
}

# Six consistent tetrahedra partitioning a unit cube [0..7] along its main diagonal (0 -> 7).
_CUBE_TETRAHEDRA: tuple[tuple[int, int, int, int], ...] = (
    (0, 5, 1, 6),
    (0, 1, 2, 6),
    (0, 2, 3, 6),
    (0, 3, 7, 6),
    (0, 7, 4, 6),
    (0, 4, 5, 6),
)

_CUBE_CORNER_OFFSETS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ],
    dtype=np.int64,
)


def _freeze(array: np.ndarray) -> np.ndarray:
    """Return a read-only NumPy view/copy to protect immutable result fields."""
    out = np.array(array, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


def _double_factorial(n: int) -> float:
    """Return ``n!!`` as a float, with ``(-1)!! = 0!! = 1``."""
    if n <= 1:
        return 1.0
    value = 1.0
    for k in range(n, 1, -2):
        value *= float(k)
    return value


def _gto_radial_norm(angular: int, exponent: float) -> float:
    """Return libcint/PySCF radial primitive normalization ``gto_norm(l, alpha)``."""
    # From int_0^inf r^(2l+2) exp(-2*alpha*r^2) dr = sqrt(pi)*(2l+1)!! / (2^(l+2)*(2*alpha)^(l+3/2)).
    return math.sqrt(
        (2.0 ** (angular + 2))
        * ((2.0 * exponent) ** (angular + 1.5))
        / (math.sqrt(math.pi) * _double_factorial(2 * angular + 1))
    )


def _ao_atom_map(density: ElectronicDensity) -> np.ndarray:
    """Return the 0-based atom index owning each AO in ``density``."""
    spherical = density._representation == "spherical"
    sizes = [
        2 * shell.angular_momentum + 1
        if spherical
        else (shell.angular_momentum + 1) * (shell.angular_momentum + 2) // 2
        for shell in density._shells
    ]
    return np.repeat([shell.atom_index for shell in density._shells], sizes)


def _compute_overlap(density: ElectronicDensity) -> np.ndarray:
    """Compute the exact AO overlap matrix ``S`` for ``density`` via the native CPU library."""
    from .calculator import Calculator

    calculator = Calculator(
        basis=density._shells,
        device="cpu",
        basis_representation=density._representation,
    )
    library = calculator._library
    _bind(library)
    context = ctypes.c_void_p()
    system = ctypes.c_void_p()
    _native.check(
        library,
        library.generativeqc_context_create(
            ctypes.byref(calculator._context_descriptor()),
            ctypes.byref(context),
        ),
    )
    try:
        system = calculator._create_native_system(
            context,
            density._atoms,
            density._charge,
            density._multiplicity,
        )
        nao = density.matrix.shape[0]
        overlap = np.empty((nao, nao), dtype=np.float64)
        _native.check(
            library,
            library.generativeqc_system_cross_overlap_cpu(
                context,
                system,
                system,
                _pointer(overlap),
                overlap.size,
            ),
            context=context,
        )
        return overlap
    finally:
        if system:
            library.generativeqc_system_destroy(system)
        library.generativeqc_context_destroy(context)


def _spin_densities(density: ElectronicDensity) -> tuple[np.ndarray, np.ndarray]:
    """Split ``density`` into ``(P_alpha, P_beta)`` matrices."""
    total = np.asarray(density.matrix, dtype=np.float64)
    if density.spin_matrix is None:
        half = 0.5 * total
        return half, half
    spin = np.asarray(density.spin_matrix, dtype=np.float64)
    return 0.5 * (total + spin), 0.5 * (total - spin)


def _validate_points(points: Any) -> np.ndarray:
    """Validate and copy an ``(N, 3)`` finite real Bohr coordinate array."""
    raw = np.asarray(points)
    if np.iscomplexobj(raw) or raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError("points must be a real (n, 3) array in Bohr")
    out = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError("points must contain finite coordinates")
    return out


@dataclass(frozen=True)
class PopulationAnalysis:
    """Atomic charges, spin populations, Mayer/Wiberg bond orders, and natural orbitals.

    All arrays are detached read-only copies. Atomic charges are in elementary
    charge and sum to the molecular charge; spin populations sum to
    ``N_alpha - N_beta``. Bond orders are symmetric ``(natom, natom)`` matrices
    with zero diagonal. ``natural_orbitals`` are column-major AO coefficients
    orthonormal under ``overlap_matrix`` (``C.T @ S @ C = I``) ordered by
    descending ``natural_occupations``.
    """

    mulliken_charges: np.ndarray
    mulliken_spin_populations: np.ndarray
    lowdin_charges: np.ndarray
    lowdin_spin_populations: np.ndarray
    mayer_bond_orders: np.ndarray
    wiberg_bond_orders: np.ndarray
    mayer_total_valence: np.ndarray
    mayer_bonded_valence: np.ndarray
    mayer_free_valence: np.ndarray
    natural_occupations: np.ndarray
    natural_orbitals: np.ndarray
    overlap_matrix: np.ndarray


def analyze_populations(density: ElectronicDensity) -> PopulationAnalysis:
    """Compute Mulliken/Lowdin populations, Mayer/Wiberg bond orders, valences, and NOs.

    Works for both closed-shell (RHF/RKS) and open-shell (UHF/UKS) detached
    :class:`ElectronicDensity` states without re-running SCF.
    """
    if not isinstance(density, ElectronicDensity):
        raise TypeError("density must be an ElectronicDensity instance")
    overlap = _compute_overlap(density)
    ao_atoms = _ao_atom_map(density)
    natom = len(density._atoms)
    nuclear = np.array(
        [atom.atomic_number for atom in density._atoms], dtype=np.float64
    )
    p_alpha, p_beta = _spin_densities(density)
    p_total = p_alpha + p_beta
    p_spin = p_alpha - p_beta

    # Mulliken populations and spin populations.
    mulliken_ao = np.einsum("ij,ji->i", p_total, overlap)
    mulliken_spin_ao = np.einsum("ij,ji->i", p_spin, overlap)
    mulliken_charges = nuclear - np.bincount(
        ao_atoms, weights=mulliken_ao, minlength=natom
    )
    mulliken_spin = np.bincount(ao_atoms, weights=mulliken_spin_ao, minlength=natom)

    # Lowdin symmetric orthogonalization S^(1/2) and S^(-1/2).
    eigvals, eigvecs = np.linalg.eigh(overlap)
    if eigvals[0] <= 0.0:
        raise ValueError("Lowdin analysis requires a positive-definite overlap matrix")
    sqrt_eig = np.sqrt(eigvals)
    s_half = (eigvecs * sqrt_eig) @ eigvecs.T
    s_inv_half = (eigvecs / sqrt_eig) @ eigvecs.T

    p_lowdin_alpha = s_half @ p_alpha @ s_half
    p_lowdin_beta = s_half @ p_beta @ s_half
    p_lowdin_total = p_lowdin_alpha + p_lowdin_beta
    p_lowdin_spin = p_lowdin_alpha - p_lowdin_beta

    lowdin_charges = nuclear - np.bincount(
        ao_atoms, weights=np.diag(p_lowdin_total), minlength=natom
    )
    lowdin_spin = np.bincount(ao_atoms, weights=np.diag(p_lowdin_spin), minlength=natom)

    # Exact closed-shell and spin-polarized Mayer and Wiberg (Lowdin) bond orders:
    # B_AB = 2 * sum_{mu in A, nu in B} [(P^a S)_{mu nu}(P^a S)_{nu mu}
    #                                  + (P^b S)_{mu nu}(P^b S)_{nu mu}]
    # which reduces to sum_{mu in A, nu in B} (P S)_{mu nu}(P S)_{nu mu} when P^a = P^b = P/2.
    ps_alpha = p_alpha @ overlap
    ps_beta = p_beta @ overlap
    ps_total = ps_alpha + ps_beta
    mayer_ao_pair = 2.0 * (ps_alpha * ps_alpha.T + ps_beta * ps_beta.T)
    wiberg_ao_pair = 2.0 * (p_lowdin_alpha**2 + p_lowdin_beta**2)

    atom_slices = [np.flatnonzero(ao_atoms == atom) for atom in range(natom)]
    mayer_bo = np.zeros((natom, natom), dtype=np.float64)
    wiberg_bo = np.zeros((natom, natom), dtype=np.float64)
    for a in range(natom):
        idx_a = atom_slices[a]
        if idx_a.size == 0:
            continue
        for b in range(a + 1, natom):
            idx_b = atom_slices[b]
            if idx_b.size == 0:
                continue
            val_m = float(mayer_ao_pair[np.ix_(idx_a, idx_b)].sum())
            val_w = float(wiberg_ao_pair[np.ix_(idx_a, idx_b)].sum())
            mayer_bo[a, b] = mayer_bo[b, a] = val_m
            wiberg_bo[a, b] = wiberg_bo[b, a] = val_w

    # Mayer total valence V_A = 2 * sum_{mu in A} (P S)_{mu mu} - sum_{mu, nu in A} (P S)_{mu nu} (P S)_{nu mu}
    # Bonded valence B_A = sum_{B != A} B_{AB}, free valence F_A = V_A - B_A.
    # For closed-shell states F_A = 0 identically; for radicals F_A measures unpaired spin valence.
    ps_total_sq = ps_total * ps_total.T
    mayer_total_val = np.zeros(natom, dtype=np.float64)
    for a in range(natom):
        idx_a = atom_slices[a]
        if idx_a.size == 0:
            continue
        diag_sum = float(np.diag(ps_total)[idx_a].sum())
        intra_sum = float(ps_total_sq[np.ix_(idx_a, idx_a)].sum())
        mayer_total_val[a] = 2.0 * diag_sum - intra_sum
    mayer_bonded_val = mayer_bo.sum(axis=1)
    mayer_free_val = mayer_total_val - mayer_bonded_val

    # Natural orbitals from diagonalizing the Lowdin-orthogonalized total density S^(1/2) P S^(1/2).
    no_occ, no_ortho = np.linalg.eigh(0.5 * (p_lowdin_total + p_lowdin_total.T))
    order = np.argsort(no_occ)[::-1]
    natural_occ = no_occ[order]
    natural_orbitals = s_inv_half @ no_ortho[:, order]

    return PopulationAnalysis(
        mulliken_charges=_freeze(mulliken_charges),
        mulliken_spin_populations=_freeze(mulliken_spin),
        lowdin_charges=_freeze(lowdin_charges),
        lowdin_spin_populations=_freeze(lowdin_spin),
        mayer_bond_orders=_freeze(mayer_bo),
        wiberg_bond_orders=_freeze(wiberg_bo),
        mayer_total_valence=_freeze(mayer_total_val),
        mayer_bonded_valence=_freeze(mayer_bonded_val),
        mayer_free_valence=_freeze(mayer_free_val),
        natural_occupations=_freeze(natural_occ),
        natural_orbitals=_freeze(natural_orbitals),
        overlap_matrix=_freeze(overlap),
    )


def _boys_array(max_m: int, t: np.ndarray) -> np.ndarray:
    """Evaluate Boys functions ``F_m(T)`` for ``m = 0..max_m`` to IEEE-754 precision.

    Uses the all-positive Kummer series plus downward recurrence for ``T < 36``
    and the exact asymptotic formula plus upward recurrence for ``T >= 36``
    (where ``erfc(sqrt(T)) < 2.2e-17``), avoiding SciPy dependencies and
    catastrophic cancellation.
    """
    t = np.asarray(t, dtype=np.float64)
    out = np.empty((max_m + 1, t.shape[0]), dtype=np.float64)
    small = t < 36.0
    if np.any(small):
        ts = t[small]
        exp_neg = np.exp(-ts)
        # Convergent all-positive Kummer series for F_{max_m}(T).
        denom = float(2 * max_m + 1)
        term = np.full_like(ts, 1.0 / denom)
        acc = term.copy()
        two_t = 2.0 * ts
        for k in range(1, 140):
            denom += 2.0
            term = term * (two_t / denom)
            acc += term
            if np.max(term) <= 1e-16 * np.max(acc):
                break
        f_curr = exp_neg * acc
        out[max_m, small] = f_curr
        for m in range(max_m, 0, -1):
            f_curr = (two_t * f_curr + exp_neg) / float(2 * m - 1)
            out[m - 1, small] = f_curr
    large = ~small
    if np.any(large):
        tl = t[large]
        exp_neg = np.exp(-tl)
        f_curr = 0.5 * np.sqrt(math.pi / tl)
        out[0, large] = f_curr
        inv_2t = 0.5 / tl
        for m in range(max_m):
            f_curr = ((2 * m + 1) * f_curr - exp_neg) * inv_2t
            out[m + 1, large] = f_curr
    return out


def _hermite_e_1d(la: int, lb: int, pa: float, pb: float, inv_2p: float) -> np.ndarray:
    """Build 1D McMurchie-Davidson expansion table ``E[i, j, t]`` for ``0<=i<=la, 0<=j<=lb``."""
    max_t = la + lb
    e = np.zeros((la + 1, lb + 1, max_t + 1), dtype=np.float64)
    e[0, 0, 0] = 1.0
    for i in range(la):
        for t in range(i + 2):
            val = pa * e[i, 0, t]
            if t > 0:
                val += inv_2p * e[i, 0, t - 1]
            if t + 1 <= max_t:
                val += (t + 1) * e[i, 0, t + 1]
            e[i + 1, 0, t] = val
    for j in range(lb):
        for i in range(la + 1):
            for t in range(i + j + 2):
                val = pb * e[i, j, t]
                if t > 0:
                    val += inv_2p * e[i, j, t - 1]
                if t + 1 <= max_t:
                    val += (t + 1) * e[i, j, t + 1]
                e[i, j + 1, t] = val
    return e


def _cartesian_self_overlap_1d(li: int, alpha: float, beta: float) -> float:
    """Return 1D integral ``int x^{2*li} exp(-(alpha+beta) x^2) dx``."""
    p = alpha + beta
    return math.sqrt(math.pi / p) * _double_factorial(2 * li - 1) / ((2.0 * p) ** li)


def _expand_density_to_cartesian(
    density: ElectronicDensity,
) -> tuple[list[tuple[np.ndarray, int, np.ndarray, np.ndarray]], np.ndarray]:
    """Transform ``density.matrix`` into unit-Gaussian Cartesian shell blocks.

    Returns ``(cart_shells, p_cart)`` where each shell entry is
    ``(center_bohr, angular, exponents, scaled_coeffs_per_cart_component)`` such
    that the Cartesian primitive function ``(x-A)^lx (y-A)^ly (z-A)^lz *
    sum_k scaled_coeffs[comp, k] * exp(-exponents[k] * |r-A|^2)`` matches the
    exact normalized public AO basis (spherical or Cartesian) of ``density``.
    """
    spherical = density._representation == "spherical"
    cart_shells: list[tuple[np.ndarray, int, np.ndarray, np.ndarray]] = []
    transform_blocks: list[np.ndarray] = []

    for shell in density._shells:
        ang = shell.angular_momentum
        if ang > 3:
            raise NotImplementedError(
                "analytic ESP currently supports shells through f (l <= 3)"
            )
        center = np.asarray(density._atoms[shell.atom_index].position, dtype=np.float64)
        exps = np.array([prim.exponent for prim in shell.primitives], dtype=np.float64)
        # Apply libcint/PySCF radial primitive normalization.
        rad_c = np.array(
            [
                prim.coefficient * _gto_radial_norm(ang, prim.exponent)
                for prim in shell.primitives
            ],
            dtype=np.float64,
        )
        # Normalize contracted radial function so int_0^inf R(r)^2 r^2 dr = 1.
        # Pair radial integral: int_0^inf r^(2l+2) exp(-(a+b)r^2) dr
        #   = sqrt(pi) * (2l+1)!! / (2^(l+2) * (a+b)^(l+3/2)).
        alpha_sum = exps[:, None] + exps[None, :]
        rad_ovlp = (
            math.sqrt(math.pi)
            * _double_factorial(2 * ang + 1)
            / ((2.0 ** (ang + 2)) * (alpha_sum ** (ang + 1.5)))
        )
        rad_norm = math.sqrt(float(rad_c @ rad_ovlp @ rad_c))
        if rad_norm > 0.0:
            rad_c = rad_c / rad_norm

        cart_tuples = _CARTESIAN_ORDERS[ang]
        ncart = len(cart_tuples)
        if spherical:
            # For spherical AOs, all Cartesian components share the contracted radial
            # function rad_c, and the solid harmonic matrix maps spherical -> Cartesian.
            coeff_table = np.broadcast_to(rad_c[None, :], (ncart, len(exps))).copy()
            transform_blocks.append(_SPHERICAL_TO_CARTESIAN[ang])
        else:
            # For Cartesian AOs, GenerativeQC normalizes each Cartesian component to unit self-overlap.
            coeff_table = np.empty((ncart, len(exps)), dtype=np.float64)
            for idx, (lx, ly, lz) in enumerate(cart_tuples):
                ovlp = np.empty((len(exps), len(exps)), dtype=np.float64)
                for p_i, prim_a in enumerate(shell.primitives):
                    for p_j, prim_b in enumerate(shell.primitives):
                        ovlp[p_i, p_j] = (
                            _cartesian_self_overlap_1d(
                                lx, prim_a.exponent, prim_b.exponent
                            )
                            * _cartesian_self_overlap_1d(
                                ly, prim_a.exponent, prim_b.exponent
                            )
                            * _cartesian_self_overlap_1d(
                                lz, prim_a.exponent, prim_b.exponent
                            )
                        )
                comp_norm = math.sqrt(float(rad_c @ ovlp @ rad_c))
                coeff_table[idx] = rad_c / comp_norm if comp_norm > 0.0 else rad_c
            transform_blocks.append(np.eye(ncart, dtype=np.float64))
        cart_shells.append((center, ang, exps, coeff_table))

    # Build block-diagonal transformation T of shape (nao_public, nao_cart).
    total_pub = sum(block.shape[0] for block in transform_blocks)
    total_cart = sum(block.shape[1] for block in transform_blocks)
    t_mat = np.zeros((total_pub, total_cart), dtype=np.float64)
    row = col = 0
    for block in transform_blocks:
        r_sz, c_sz = block.shape
        t_mat[row : row + r_sz, col : col + c_sz] = block
        row += r_sz
        col += c_sz

    p_total = np.asarray(density.matrix, dtype=np.float64)
    p_cart = t_mat.T @ p_total @ t_mat
    return cart_shells, p_cart


def _build_hermite_density(
    density: ElectronicDensity,
) -> list[tuple[np.ndarray, float, int, list[tuple[int, int, int, float]]]]:
    """Pre-contract ``density.matrix`` into screened Hermite density primitives.

    Each entry is ``(P_center, p_exponent, max_L, [(t, u, v, D_tuv), ...])``
    absorbing the ``2*pi/p * exp(-q*|A-B|^2)`` prefactor and symmetric shell-pair
    multiplicity so point evaluation only loops over surviving Hermite terms.
    """
    cart_shells, p_cart = _expand_density_to_cartesian(density)
    shell_offsets: list[int] = []
    offset = 0
    for _, ang, _, _ in cart_shells:
        shell_offsets.append(offset)
        offset += len(_CARTESIAN_ORDERS[ang])

    hermite_pairs: list[
        tuple[np.ndarray, float, int, list[tuple[int, int, int, float]]]
    ] = []
    nshell = len(cart_shells)
    for sa in range(nshell):
        center_a, la, exps_a, coeffs_a = cart_shells[sa]
        off_a = shell_offsets[sa]
        carts_a = _CARTESIAN_ORDERS[la]
        na = len(carts_a)
        for sb in range(sa, nshell):
            center_b, lb, exps_b, coeffs_b = cart_shells[sb]
            off_b = shell_offsets[sb]
            carts_b = _CARTESIAN_ORDERS[lb]
            nb = len(carts_b)
            p_block = p_cart[off_a : off_a + na, off_b : off_b + nb]
            if float(np.max(np.abs(p_block))) < 1e-16:
                continue
            sym_factor = 1.0 if sa == sb else 2.0
            ab = center_a - center_b
            ab_sq = float(np.dot(ab, ab))
            max_l = la + lb

            for ia, alpha in enumerate(exps_a):
                ca = coeffs_a[:, ia]
                for ib, beta in enumerate(exps_b):
                    cb = coeffs_b[:, ib]
                    p_exp = float(alpha + beta)
                    q_exp = float(alpha * beta / p_exp)
                    prefac = (
                        sym_factor * (2.0 * math.pi / p_exp) * math.exp(-q_exp * ab_sq)
                    )
                    if prefac < 1e-18:
                        continue
                    w_block = p_block * np.outer(ca, cb) * prefac
                    if float(np.max(np.abs(w_block))) < 1e-16:
                        continue
                    center_p = (alpha * center_a + beta * center_b) / p_exp
                    pa = center_p - center_a
                    pb = center_p - center_b
                    inv_2p = 0.5 / p_exp
                    ex = _hermite_e_1d(la, lb, float(pa[0]), float(pb[0]), inv_2p)
                    ey = _hermite_e_1d(la, lb, float(pa[1]), float(pb[1]), inv_2p)
                    ez = _hermite_e_1d(la, lb, float(pa[2]), float(pb[2]), inv_2p)

                    d_tuv = np.zeros(
                        (max_l + 1, max_l + 1, max_l + 1), dtype=np.float64
                    )
                    for idx_a, (ixa, iya, iza) in enumerate(carts_a):
                        for idx_b, (ixb, iyb, izb) in enumerate(carts_b):
                            w = float(w_block[idx_a, idx_b])
                            if abs(w) < 1e-16:
                                continue
                            ex_slice = ex[ixa, ixb, : ixa + ixb + 1]
                            ey_slice = ey[iya, iyb, : iya + iyb + 1]
                            ez_slice = ez[iza, izb, : iza + izb + 1]
                            d_tuv[
                                : ixa + ixb + 1,
                                : iya + iyb + 1,
                                : iza + izb + 1,
                            ] += w * np.einsum(
                                "t,u,v->tuv", ex_slice, ey_slice, ez_slice
                            )

                    nonzero = [
                        (int(t), int(u), int(v), float(d_tuv[t, u, v]))
                        for t in range(max_l + 1)
                        for u in range(max_l + 1 - t)
                        for v in range(max_l + 1 - t - u)
                        if abs(d_tuv[t, u, v]) >= 1e-15
                    ]
                    if nonzero:
                        hermite_pairs.append((center_p, p_exp, max_l, nonzero))
    return hermite_pairs


def _hermite_r_batch(
    max_l: int, p_exp: float, rpc: np.ndarray
) -> dict[tuple[int, int, int], np.ndarray]:
    """Compute vectorized Hermite Coulomb integrals ``R_{t,u,v}^{(0)}(p, P-C)``."""
    r2 = np.einsum("ij,ij->i", rpc, rpc)
    boys = _boys_array(max_l, p_exp * r2)
    # Level-by-level table r_table[m][(t, u, v)] for t + u + v <= max_l - m.
    scale = 1.0
    r_level: list[dict[tuple[int, int, int], np.ndarray]] = []
    for m in range(max_l + 1):
        r_level.append({(0, 0, 0): scale * boys[m]})
        scale *= -2.0 * p_exp

    if max_l == 0:
        return r_level[0]

    dx, dy, dz = rpc[:, 0], rpc[:, 1], rpc[:, 2]
    # Build upward in total angular degree n = t + u + v from 1..max_l.
    for n in range(1, max_l + 1):
        for m in range(max_l - n + 1):
            curr = r_level[m]
            nxt = r_level[m + 1]
            for t in range(n + 1):
                for u in range(n - t + 1):
                    v = n - t - u
                    if t > 0:
                        val = dx * nxt[(t - 1, u, v)]
                        if t > 1:
                            val = val + (t - 1) * nxt[(t - 2, u, v)]
                    elif u > 0:
                        val = dy * nxt[(t, u - 1, v)]
                        if u > 1:
                            val = val + (u - 1) * nxt[(t, u - 2, v)]
                    else:
                        val = dz * nxt[(t, u, v - 1)]
                        if v > 1:
                            val = val + (v - 1) * nxt[(t, u, v - 2)]
                    curr[(t, u, v)] = val
    return r_level[0]


def _evaluate_esp_from_hermite(
    atom_coords: np.ndarray,
    atom_charges: np.ndarray,
    hermite_pairs: list[
        tuple[np.ndarray, float, int, list[tuple[int, int, int, float]]]
    ],
    pts: np.ndarray,
    block_size: int,
) -> np.ndarray:
    """Evaluate ESP on validated ``pts`` using precomputed Hermite density pairs."""
    npts = len(pts)
    esp = np.zeros(npts, dtype=np.float64)
    for begin in range(0, npts, block_size):
        end = min(begin + block_size, npts)
        chunk = pts[begin:end]
        # Nuclear attraction term: sum_A Z_A / |r - R_A|.
        diff = chunk[:, None, :] - atom_coords[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        with np.errstate(divide="ignore"):
            v_nuc = np.sum(atom_charges[None, :] / dist, axis=1)
        v_el = np.zeros(end - begin, dtype=np.float64)
        for center_p, p_exp, max_l, terms in hermite_pairs:
            rpc = center_p[None, :] - chunk
            r_vals = _hermite_r_batch(max_l, p_exp, rpc)
            for t, u, v, d_coeff in terms:
                v_el += d_coeff * r_vals[(t, u, v)]
        esp[begin:end] = v_nuc - v_el
    return esp


def evaluate_esp(
    density: ElectronicDensity,
    points: Any,
    *,
    block_size: int = 2048,
) -> np.ndarray:
    """Evaluate exact analytic molecular electrostatic potential ``V(r)`` in Hartree/e.

    Computes::

        V(r) = sum_A Z_A / |r - R_A| - sum_{mu, nu} P_{mu, nu} <phi_mu | 1/|r' - r| | phi_nu>

    using McMurchie-Davidson Hermite Gaussian expansion for all-electron s/p/d/f
    bases (spherical or Cartesian). Points coincident with a nucleus yield
    ``+inf`` for the nuclear singularity.
    """
    if not isinstance(density, ElectronicDensity):
        raise TypeError("density must be an ElectronicDensity instance")
    pts = _validate_points(points)
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if len(pts) == 0:
        return np.empty(0, dtype=np.float64)

    atom_coords = np.array([atom.position for atom in density._atoms], dtype=np.float64)
    atom_charges = np.array(
        [atom.atomic_number for atom in density._atoms], dtype=np.float64
    )
    hermite_pairs = _build_hermite_density(density)
    return _evaluate_esp_from_hermite(
        atom_coords, atom_charges, hermite_pairs, pts, block_size
    )


@dataclass(frozen=True)
class RealSpaceFields:
    """Real-space electronic-structure fields evaluated at Bohr coordinates ``points``.

    Unrequested fields are ``None``. All present arrays are read-only copies:

    - ``density``: electron density ``rho`` (e/Bohr^3).
    - ``spin_density``: ``rho_alpha - rho_beta`` (e/Bohr^3).
    - ``gradient``: ``grad rho`` of shape ``(N, 3)``; ``gradient_norm``: ``|grad rho|``.
    - ``laplacian``: ``nabla^2 rho`` (QTAIM charge concentration/depletion).
    - ``hessian_eigenvalues``: sorted ``(lambda_1 <= lambda_2 <= lambda_3)`` of ``nabla nabla rho``.
    - ``rdg``: reduced density gradient ``s(r) = |grad rho| / (2 (3 pi^2)^(1/3) rho^(4/3))``.
    - ``sign_lambda2_rho``: ``sign(lambda_2) * rho`` for NCI weak-interaction mapping.
    - ``kinetic_energy_density``: positive-definite Lagrangian ``tau(r)``.
    - ``elf``: Becke-Edgecombe Electron Localization Function in ``[0, 1]``.
    - ``lol``: Schmider-Becke Localized Orbital Locator in ``[0, 1]``.
    - ``esp``: exact analytic molecular electrostatic potential ``V(r)`` in Hartree/e.
    """

    points: np.ndarray
    density: np.ndarray | None = None
    spin_density: np.ndarray | None = None
    gradient: np.ndarray | None = None
    gradient_norm: np.ndarray | None = None
    laplacian: np.ndarray | None = None
    hessian_eigenvalues: np.ndarray | None = None
    rdg: np.ndarray | None = None
    sign_lambda2_rho: np.ndarray | None = None
    kinetic_energy_density: np.ndarray | None = None
    elf: np.ndarray | None = None
    lol: np.ndarray | None = None
    esp: np.ndarray | None = None


def evaluate_real_space_fields(
    density: ElectronicDensity,
    points: Any,
    *,
    fields: Iterable[str] = (
        "density",
        "rdg",
        "sign_lambda2_rho",
        "laplacian",
        "elf",
        "lol",
        "esp",
    ),
    block_size: int = 4096,
) -> RealSpaceFields:
    """Evaluate exact analytic real-space Multiwfn-style fields on ``points`` (Bohr).

    Uses native FP64 AO value/gradient/Hessian jets (``NativeAO.evaluate``) for
    all density-derived fields and exact McMurchie-Davidson integrals for ESP.
    """
    if not isinstance(density, ElectronicDensity):
        raise TypeError("density must be an ElectronicDensity instance")
    pts = _validate_points(points)
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    requested = frozenset(fields)
    unknown = requested - REAL_SPACE_FIELDS
    if unknown:
        raise ValueError(f"unsupported real-space fields: {sorted(unknown)}")
    return _evaluate_real_space_fields_impl(density, pts, requested, block_size)


def _evaluate_real_space_fields_impl(
    density: ElectronicDensity,
    pts: np.ndarray,
    requested: frozenset[str],
    block_size: int,
    *,
    ao_basis: Any = None,
    esp_cache: tuple[
        np.ndarray,
        np.ndarray,
        list[tuple[np.ndarray, float, int, list[tuple[int, int, int, float]]]],
    ]
    | None = None,
) -> RealSpaceFields:
    """Evaluate validated real-space fields, optionally reusing AO/ESP resources."""
    npts = len(pts)
    need_order2 = bool(
        requested & {"laplacian", "hessian_eigenvalues", "sign_lambda2_rho"}
    )
    need_order1 = need_order2 or bool(
        requested
        & {"gradient", "gradient_norm", "rdg", "kinetic_energy_density", "elf", "lol"}
    )
    need_order0 = need_order1 or bool(requested & {"density", "spin_density"})
    ao_order = 2 if need_order2 else (1 if need_order1 else 0)

    out_rho = np.empty(npts) if "density" in requested else None
    out_spin = np.empty(npts) if "spin_density" in requested else None
    out_grad = np.empty((npts, 3)) if "gradient" in requested else None
    out_gnorm = np.empty(npts) if "gradient_norm" in requested else None
    out_lap = np.empty(npts) if "laplacian" in requested else None
    out_heigs = np.empty((npts, 3)) if "hessian_eigenvalues" in requested else None
    out_rdg = np.empty(npts) if "rdg" in requested else None
    out_sl2r = np.empty(npts) if "sign_lambda2_rho" in requested else None
    out_tau = np.empty(npts) if "kinetic_energy_density" in requested else None
    out_elf = np.empty(npts) if "elf" in requested else None
    out_lol = np.empty(npts) if "lol" in requested else None

    p_alpha, p_beta = _spin_densities(density)
    p_total = p_alpha + p_beta
    p_spin = p_alpha - p_beta
    unrestricted = density.spin_matrix is not None

    c_rdg = 2.0 * ((3.0 * math.pi * math.pi) ** (1.0 / 3.0))
    c_f_closed = 0.3 * ((3.0 * math.pi * math.pi) ** (2.0 / 3.0))
    c_f_spin = 0.3 * ((6.0 * math.pi * math.pi) ** (2.0 / 3.0))

    if need_order0 and npts > 0:
        basis_cm = nullcontext(ao_basis) if ao_basis is not None else density._ao()
        with basis_cm as basis:
            for begin in range(0, npts, block_size):
                end = min(begin + block_size, npts)
                jets = basis.evaluate(pts[begin:end], order=ao_order)
                phi = jets[0]  # (m, nao)
                p_phi = phi @ p_total
                rho = np.einsum("pi,pi->p", p_phi, phi)
                if out_rho is not None:
                    out_rho[begin:end] = rho
                if out_spin is not None:
                    if unrestricted:
                        out_spin[begin:end] = np.einsum(
                            "pi,ij,pj->p", phi, p_spin, phi, optimize=True
                        )
                    else:
                        out_spin[begin:end] = 0.0

                if need_order1:
                    gx, gy, gz = jets[1], jets[2], jets[3]
                    grad = np.empty((end - begin, 3), dtype=np.float64)
                    grad[:, 0] = 2.0 * np.einsum("pi,pi->p", p_phi, gx)
                    grad[:, 1] = 2.0 * np.einsum("pi,pi->p", p_phi, gy)
                    grad[:, 2] = 2.0 * np.einsum("pi,pi->p", p_phi, gz)
                    gnorm = np.linalg.norm(grad, axis=1)
                    if out_grad is not None:
                        out_grad[begin:end] = grad
                    if out_gnorm is not None:
                        out_gnorm[begin:end] = gnorm
                    if out_rdg is not None:
                        safe_rho = np.maximum(rho, 1e-30)
                        out_rdg[begin:end] = gnorm / (c_rdg * (safe_rho ** (4.0 / 3.0)))

                    if requested & {"kinetic_energy_density", "elf", "lol"}:
                        if not unrestricted:
                            tau = 0.5 * (
                                np.einsum("pi,ij,pj->p", gx, p_total, gx, optimize=True)
                                + np.einsum(
                                    "pi,ij,pj->p", gy, p_total, gy, optimize=True
                                )
                                + np.einsum(
                                    "pi,ij,pj->p", gz, p_total, gz, optimize=True
                                )
                            )
                            safe_rho = np.maximum(rho, 1e-30)
                            d0 = c_f_closed * (safe_rho ** (5.0 / 3.0))
                            if out_tau is not None:
                                out_tau[begin:end] = tau
                            if out_elf is not None:
                                d_val = np.maximum(
                                    tau - (gnorm**2) / (8.0 * safe_rho), 0.0
                                )
                                chi = d_val / np.maximum(d0, 1e-30)
                                out_elf[begin:end] = 1.0 / (1.0 + chi * chi)
                            if out_lol is not None:
                                denom = np.maximum(d0 + tau, 1e-30)
                                out_lol[begin:end] = np.clip(d0 / denom, 0.0, 1.0)
                        else:
                            pa_phi = phi @ p_alpha
                            pb_phi = phi @ p_beta
                            rho_a = np.maximum(
                                np.einsum("pi,pi->p", pa_phi, phi), 1e-30
                            )
                            rho_b = np.maximum(
                                np.einsum("pi,pi->p", pb_phi, phi), 1e-30
                            )
                            ga_sq = (
                                (2.0 * np.einsum("pi,pi->p", pa_phi, gx)) ** 2
                                + (2.0 * np.einsum("pi,pi->p", pa_phi, gy)) ** 2
                                + (2.0 * np.einsum("pi,pi->p", pa_phi, gz)) ** 2
                            )
                            gb_sq = (
                                (2.0 * np.einsum("pi,pi->p", pb_phi, gx)) ** 2
                                + (2.0 * np.einsum("pi,pi->p", pb_phi, gy)) ** 2
                                + (2.0 * np.einsum("pi,pi->p", pb_phi, gz)) ** 2
                            )
                            tau_a = 0.5 * (
                                np.einsum("pi,ij,pj->p", gx, p_alpha, gx, optimize=True)
                                + np.einsum(
                                    "pi,ij,pj->p", gy, p_alpha, gy, optimize=True
                                )
                                + np.einsum(
                                    "pi,ij,pj->p", gz, p_alpha, gz, optimize=True
                                )
                            )
                            tau_b = 0.5 * (
                                np.einsum("pi,ij,pj->p", gx, p_beta, gx, optimize=True)
                                + np.einsum(
                                    "pi,ij,pj->p", gy, p_beta, gy, optimize=True
                                )
                                + np.einsum(
                                    "pi,ij,pj->p", gz, p_beta, gz, optimize=True
                                )
                            )
                            tau_tot = tau_a + tau_b
                            d0 = c_f_spin * (
                                rho_a ** (5.0 / 3.0) + rho_b ** (5.0 / 3.0)
                            )
                            if out_tau is not None:
                                out_tau[begin:end] = tau_tot
                            if out_elf is not None:
                                d_val = np.maximum(
                                    tau_tot - 0.125 * (ga_sq / rho_a + gb_sq / rho_b),
                                    0.0,
                                )
                                chi = d_val / np.maximum(d0, 1e-30)
                                out_elf[begin:end] = 1.0 / (1.0 + chi * chi)
                            if out_lol is not None:
                                denom = np.maximum(d0 + tau_tot, 1e-30)
                                out_lol[begin:end] = np.clip(d0 / denom, 0.0, 1.0)

                if need_order2:
                    # NativeAO order=2 jet ordering (CCA/libcint):
                    # 4:(2,0,0)=xx, 5:(1,1,0)=xy, 6:(1,0,1)=xz, 7:(0,2,0)=yy, 8:(0,1,1)=yz, 9:(0,0,2)=zz
                    px_g = gx @ p_total
                    py_g = gy @ p_total
                    pz_g = gz @ p_total
                    hxx = 2.0 * (
                        np.einsum("pi,pi->p", p_phi, jets[4])
                        + np.einsum("pi,pi->p", px_g, gx)
                    )
                    hxy = 2.0 * (
                        np.einsum("pi,pi->p", p_phi, jets[5])
                        + np.einsum("pi,pi->p", px_g, gy)
                    )
                    hxz = 2.0 * (
                        np.einsum("pi,pi->p", p_phi, jets[6])
                        + np.einsum("pi,pi->p", px_g, gz)
                    )
                    hyy = 2.0 * (
                        np.einsum("pi,pi->p", p_phi, jets[7])
                        + np.einsum("pi,pi->p", py_g, gy)
                    )
                    hyz = 2.0 * (
                        np.einsum("pi,pi->p", p_phi, jets[8])
                        + np.einsum("pi,pi->p", py_g, gz)
                    )
                    hzz = 2.0 * (
                        np.einsum("pi,pi->p", p_phi, jets[9])
                        + np.einsum("pi,pi->p", pz_g, gz)
                    )
                    if out_lap is not None:
                        out_lap[begin:end] = hxx + hyy + hzz
                    if out_heigs is not None or out_sl2r is not None:
                        hess = np.empty((end - begin, 3, 3), dtype=np.float64)
                        hess[:, 0, 0] = hxx
                        hess[:, 0, 1] = hess[:, 1, 0] = hxy
                        hess[:, 0, 2] = hess[:, 2, 0] = hxz
                        hess[:, 1, 1] = hyy
                        hess[:, 1, 2] = hess[:, 2, 1] = hyz
                        hess[:, 2, 2] = hzz
                        eigs = np.linalg.eigvalsh(hess)
                        if out_heigs is not None:
                            out_heigs[begin:end] = eigs
                        if out_sl2r is not None:
                            # Sign of middle eigenvalue lambda_2 times rho (NCI convention).
                            sign_l2 = np.where(eigs[:, 1] >= 0.0, 1.0, -1.0)
                            out_sl2r[begin:end] = sign_l2 * rho

    if "esp" in requested:
        if npts == 0:
            out_esp = np.empty(0, dtype=np.float64)
        elif esp_cache is not None:
            atom_coords, atom_charges, hermite_pairs = esp_cache
            out_esp = _evaluate_esp_from_hermite(
                atom_coords, atom_charges, hermite_pairs, pts, min(block_size, 2048)
            )
        else:
            out_esp = evaluate_esp(density, pts, block_size=min(block_size, 2048))
    else:
        out_esp = None

    return RealSpaceFields(
        points=_freeze(pts),
        density=_freeze(out_rho) if out_rho is not None else None,
        spin_density=_freeze(out_spin) if out_spin is not None else None,
        gradient=_freeze(out_grad) if out_grad is not None else None,
        gradient_norm=_freeze(out_gnorm) if out_gnorm is not None else None,
        laplacian=_freeze(out_lap) if out_lap is not None else None,
        hessian_eigenvalues=_freeze(out_heigs) if out_heigs is not None else None,
        rdg=_freeze(out_rdg) if out_rdg is not None else None,
        sign_lambda2_rho=_freeze(out_sl2r) if out_sl2r is not None else None,
        kinetic_energy_density=_freeze(out_tau) if out_tau is not None else None,
        elf=_freeze(out_elf) if out_elf is not None else None,
        lol=_freeze(out_lol) if out_lol is not None else None,
        esp=_freeze(out_esp) if out_esp is not None else None,
    )


def _marching_tetrahedra(
    field: np.ndarray, origin: np.ndarray, spacing: float, isovalue: float
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a welded triangle mesh ``(vertices, triangles)`` for ``field == isovalue``."""
    _nx, ny, nz = field.shape
    vertex_index: dict[tuple[int, int], int] = {}
    vertices: list[np.ndarray] = []
    triangles: list[tuple[int, int, int]] = []

    def grid_id(ix: int, iy: int, iz: int) -> int:
        return (ix * ny + iy) * nz + iz

    def interp_vertex(
        p0: tuple[int, int, int],
        p1: tuple[int, int, int],
        v0: float,
        v1: float,
    ) -> int:
        id0 = grid_id(*p0)
        id1 = grid_id(*p1)
        key = (id0, id1) if id0 < id1 else (id1, id0)
        cached = vertex_index.get(key)
        if cached is not None:
            return cached
        denom = v1 - v0
        t = (
            0.5
            if abs(denom) < 1e-18
            else float(np.clip((isovalue - v0) / denom, 0.0, 1.0))
        )
        c0 = origin + np.array(p0, dtype=np.float64) * spacing
        c1 = origin + np.array(p1, dtype=np.float64) * spacing
        idx = len(vertices)
        vertices.append(c0 + t * (c1 - c0))
        vertex_index[key] = idx
        return idx

    # Pre-filter active cubes that straddle the isovalue for fast extraction.
    c000 = field[:-1, :-1, :-1]
    c100 = field[1:, :-1, :-1]
    c110 = field[1:, 1:, :-1]
    c010 = field[:-1, 1:, :-1]
    c001 = field[:-1, :-1, 1:]
    c101 = field[1:, :-1, 1:]
    c111 = field[1:, 1:, 1:]
    c011 = field[:-1, 1:, 1:]
    cube_corners = np.stack([c000, c100, c110, c010, c001, c101, c111, c011], axis=0)
    cmin = np.min(cube_corners, axis=0)
    cmax = np.max(cube_corners, axis=0)
    active_ix, active_iy, active_iz = np.nonzero(
        (cmin <= isovalue) & (cmax >= isovalue)
    )

    for ix, iy, iz in zip(
        active_ix.tolist(), active_iy.tolist(), active_iz.tolist(), strict=True
    ):
        corners = [
            (ix + int(dx), iy + int(dy), iz + int(dz))
            for dx, dy, dz in _CUBE_CORNER_OFFSETS
        ]
        vals = [float(field[cx, cy, cz]) for cx, cy, cz in corners]
        for tet in _CUBE_TETRAHEDRA:
            inside = [k for k in tet if vals[k] >= isovalue]
            outside = [k for k in tet if vals[k] < isovalue]
            n_in = len(inside)
            if n_in == 0 or n_in == 4:
                continue
            if n_in == 1:
                i0 = inside[0]
                o0, o1, o2 = outside
                v0 = interp_vertex(corners[i0], corners[o0], vals[i0], vals[o0])
                v1 = interp_vertex(corners[i0], corners[o1], vals[i0], vals[o1])
                v2 = interp_vertex(corners[i0], corners[o2], vals[i0], vals[o2])
                triangles.append((v0, v1, v2))
            elif n_in == 3:
                o0 = outside[0]
                i0, i1, i2 = inside
                v0 = interp_vertex(corners[o0], corners[i0], vals[o0], vals[i0])
                v1 = interp_vertex(corners[o0], corners[i1], vals[o0], vals[i1])
                v2 = interp_vertex(corners[o0], corners[i2], vals[o0], vals[i2])
                triangles.append((v0, v2, v1))
            else:
                i0, i1 = inside
                o0, o1 = outside
                a = interp_vertex(corners[i0], corners[o0], vals[i0], vals[o0])
                b = interp_vertex(corners[i0], corners[o1], vals[i0], vals[o1])
                c = interp_vertex(corners[i1], corners[o0], vals[i1], vals[o0])
                d = interp_vertex(corners[i1], corners[o1], vals[i1], vals[o1])
                triangles.append((a, b, d))
                triangles.append((a, d, c))

    if not vertices:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int32)
    return np.asarray(vertices, dtype=np.float64), np.asarray(triangles, dtype=np.int32)


@dataclass(frozen=True)
class EspSurfaceAnalysis:
    """Quantitative molecular ESP surface analysis on a density isosurface.

    Implements Politzer's GIPF surface descriptors and the Molecular Polarity
    Index (``MPI = integral |V(r)| dS / A``) on the ``rho = isovalue`` surface
    (default ``0.001`` e/Bohr^3, Bader's van der Waals surface definition).
    Energies are in Hartree/e and coordinates/areas are in Bohr / Bohr^2.
    """

    isovalue: float
    vertices: np.ndarray
    triangles: np.ndarray
    vertex_esp: np.ndarray
    surface_area_bohr2: float
    positive_area_bohr2: float
    negative_area_bohr2: float
    esp_min: float
    esp_max: float
    esp_min_point: np.ndarray
    esp_max_point: np.ndarray
    esp_mean: float
    esp_positive_mean: float
    esp_negative_mean: float
    variance_positive: float
    variance_negative: float
    variance_total: float
    balance_parameter: float
    molecular_polarity_index: float

    @property
    def molecular_polarity_index_kcal_mol(self) -> float:
        """Return the Molecular Polarity Index (MPI) converted to kcal/mol."""
        return self.molecular_polarity_index * HARTREE_TO_KCAL_MOL


def analyze_esp_surface(
    density: ElectronicDensity,
    *,
    isovalue: float = 0.001,
    spacing: float = 0.3,
    padding: float = 4.5,
    block_size: int = 4096,
) -> EspSurfaceAnalysis:
    """Extract the ``rho = isovalue`` molecular surface and compute quantitative ESP descriptors."""
    if not isinstance(density, ElectronicDensity):
        raise TypeError("density must be an ElectronicDensity instance")
    if not math.isfinite(isovalue) or isovalue <= 0.0:
        raise ValueError("isovalue must be a positive finite density in e/Bohr^3")
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("spacing must be a positive finite step in Bohr")
    if not math.isfinite(padding) or padding <= 0.0:
        raise ValueError("padding must be positive and finite in Bohr")

    coords = np.array([atom.position for atom in density._atoms], dtype=np.float64)
    lo = coords.min(axis=0) - padding
    hi = coords.max(axis=0) + padding
    counts = np.maximum(np.ceil((hi - lo) / spacing).astype(np.int64) + 1, 4)
    xs = lo[0] + np.arange(counts[0], dtype=np.float64) * spacing
    ys = lo[1] + np.arange(counts[1], dtype=np.float64) * spacing
    zs = lo[2] + np.arange(counts[2], dtype=np.float64) * spacing
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    rho = density.evaluate(grid, block_size=block_size).reshape(
        tuple(int(c) for c in counts)
    )

    vertices, triangles = _marching_tetrahedra(rho, lo, spacing, isovalue)
    if len(vertices) == 0 or len(triangles) == 0:
        raise ValueError(f"no molecular isosurface found at isovalue={isovalue}")

    vertex_esp = evaluate_esp(density, vertices, block_size=min(block_size, 2048))
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    tri_areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    tri_esp = (
        vertex_esp[triangles[:, 0]]
        + vertex_esp[triangles[:, 1]]
        + vertex_esp[triangles[:, 2]]
    ) / 3.0

    total_area = float(tri_areas.sum())
    if total_area <= 0.0:
        raise ValueError("extracted isosurface has zero area")

    pos_mask = tri_esp >= 0.0
    neg_mask = ~pos_mask
    pos_area = float(tri_areas[pos_mask].sum())
    neg_area = float(tri_areas[neg_mask].sum())
    esp_mean = float(np.dot(tri_areas, tri_esp) / total_area)
    pos_mean = (
        float(np.dot(tri_areas[pos_mask], tri_esp[pos_mask]) / pos_area)
        if pos_area > 0.0
        else 0.0
    )
    neg_mean = (
        float(np.dot(tri_areas[neg_mask], tri_esp[neg_mask]) / neg_area)
        if neg_area > 0.0
        else 0.0
    )
    var_pos = (
        float(
            np.dot(tri_areas[pos_mask], (tri_esp[pos_mask] - pos_mean) ** 2) / pos_area
        )
        if pos_area > 0.0
        else 0.0
    )
    var_neg = (
        float(
            np.dot(tri_areas[neg_mask], (tri_esp[neg_mask] - neg_mean) ** 2) / neg_area
        )
        if neg_area > 0.0
        else 0.0
    )
    var_tot = var_pos + var_neg
    balance = (var_pos * var_neg) / (var_tot * var_tot) if var_tot > 0.0 else 0.0
    mpi = float(np.dot(tri_areas, np.abs(tri_esp)) / total_area)

    idx_min = int(np.argmin(vertex_esp))
    idx_max = int(np.argmax(vertex_esp))
    tri_frozen = np.array(triangles, dtype=np.int32, copy=True)
    tri_frozen.setflags(write=False)

    return EspSurfaceAnalysis(
        isovalue=float(isovalue),
        vertices=_freeze(vertices),
        triangles=tri_frozen,
        vertex_esp=_freeze(vertex_esp),
        surface_area_bohr2=total_area,
        positive_area_bohr2=pos_area,
        negative_area_bohr2=neg_area,
        esp_min=float(vertex_esp[idx_min]),
        esp_max=float(vertex_esp[idx_max]),
        esp_min_point=_freeze(vertices[idx_min]),
        esp_max_point=_freeze(vertices[idx_max]),
        esp_mean=esp_mean,
        esp_positive_mean=pos_mean,
        esp_negative_mean=neg_mean,
        variance_positive=var_pos,
        variance_negative=var_neg,
        variance_total=var_tot,
        balance_parameter=float(balance),
        molecular_polarity_index=mpi,
    )


@dataclass(frozen=True)
class DosAnalysis:
    """Orbital atomic composition and broadened TDOS/PDOS curves.

    ``orbital_composition`` has shape ``(nmo, natom)`` with each row summing to
    1.0. ``tdos`` has shape ``(ngrid,)`` and ``pdos`` has shape ``(natom, ngrid)``
    with ``pdos.sum(axis=0) == tdos``.
    """

    energy_grid: np.ndarray
    tdos: np.ndarray
    pdos: np.ndarray
    orbital_composition: np.ndarray
    method: str
    broadening: str
    fwhm: float


def compute_dos(
    orbital_energies: Any,
    orbital_coefficients: Any,
    overlap: Any,
    ao_atoms: Any,
    *,
    energy_grid: Any = None,
    fwhm: float = 0.05,
    broadening: str = "gaussian",
    method: str = "mulliken",
    n_points: int = 400,
) -> DosAnalysis:
    """Compute orbital atomic composition (Mulliken/Lowdin/SCPA) and TDOS/PDOS curves.

    MO coefficients and the Hermitian AO overlap may be real or complex.
    The real-valued populations are invariant under orbital and AO rephasing.
    """
    energies = np.asarray(orbital_energies, dtype=np.float64)
    complex_input = np.iscomplexobj(orbital_coefficients) or np.iscomplexobj(overlap)
    dtype = np.complex128 if complex_input else np.float64
    coeffs = np.asarray(orbital_coefficients, dtype=dtype)
    ovlp = np.asarray(overlap, dtype=dtype)
    atoms = np.asarray(ao_atoms, dtype=np.int64)
    if energies.ndim != 1 or coeffs.ndim != 2 or ovlp.ndim != 2:
        raise ValueError("expected 1D energies and 2D coefficient/overlap matrices")
    nao, nmo = coeffs.shape
    if energies.shape != (nmo,) or ovlp.shape != (nao, nao) or atoms.shape != (nao,):
        raise ValueError(
            "incompatible shapes between energies, coefficients, overlap, and ao_atoms"
        )
    if not math.isfinite(fwhm) or fwhm <= 0.0:
        raise ValueError("fwhm must be positive and finite")
    if method not in {"mulliken", "lowdin", "scpa"}:
        raise ValueError("method must be 'mulliken', 'lowdin', or 'scpa'")
    if broadening not in {"gaussian", "lorentzian"}:
        raise ValueError("broadening must be 'gaussian' or 'lorentzian'")

    natom = int(atoms.max()) + 1 if atoms.size else 0
    if method == "mulliken":
        # The diagonal of the symmetrized Mulliken population is real.
        ao_weights = (coeffs.conj() * (ovlp @ coeffs)).real
    elif method == "lowdin":
        eigvals, eigvecs = np.linalg.eigh(ovlp)
        if eigvals[0] <= 0.0:
            raise ValueError(
                "Lowdin orbital composition requires positive-definite overlap"
            )
        s_half = (eigvecs * np.sqrt(eigvals)) @ eigvecs.conj().T
        ao_weights = np.abs(s_half @ coeffs) ** 2
    else:
        # SCPA uses squared amplitudes, normalized after summing by atom.
        ao_weights = np.abs(coeffs) ** 2

    composition = np.zeros((nmo, natom), dtype=np.float64)
    for atom in range(natom):
        mask = atoms == atom
        if np.any(mask):
            composition[:, atom] = ao_weights[mask].sum(axis=0)
    # Normalize slight floating-point drift so every orbital row sums cleanly to 1.
    row_sums = composition.sum(axis=1, keepdims=True)
    if not np.all(np.isfinite(row_sums) & (row_sums > 0.0)):
        raise ValueError("each orbital must have finite, positive total weight")
    composition /= row_sums

    if energy_grid is None:
        if type(n_points) is not int or n_points < 2:
            raise ValueError("n_points must be an integer >= 2")
        margin = max(4.0 * fwhm, 0.1 * (float(energies.max() - energies.min()) or 1.0))
        grid = np.linspace(
            float(energies.min()) - margin, float(energies.max()) + margin, n_points
        )
    else:
        grid = np.asarray(energy_grid, dtype=np.float64)
        if grid.ndim != 1 or grid.size < 1 or not np.isfinite(grid).all():
            raise ValueError("energy_grid must be a non-empty finite 1D array")

    delta = grid[None, :] - energies[:, None]  # (nmo, ngrid)
    if broadening == "gaussian":
        sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        kernel = np.exp(-0.5 * (delta / sigma) ** 2) / (
            sigma * math.sqrt(2.0 * math.pi)
        )
    else:
        gamma = 0.5 * fwhm
        kernel = (gamma / math.pi) / (delta * delta + gamma * gamma)

    tdos = kernel.sum(axis=0)
    pdos = composition.T @ kernel  # (natom, ngrid)
    return DosAnalysis(
        energy_grid=_freeze(grid),
        tdos=_freeze(tdos),
        pdos=_freeze(pdos),
        orbital_composition=_freeze(composition),
        method=method,
        broadening=broadening,
        fwhm=float(fwhm),
    )


@dataclass(frozen=True)
class FukuiAnalysis:
    """Condensed conceptual-DFT Fukui indices and dual descriptor per atom.

    For an N-electron reference state, N-1 cation, and N+1 anion at fixed
    geometry:

    - ``f_plus = q(N) - q(N+1)`` (nucleophilic attack susceptibility, sums to 1).
    - ``f_minus = q(N-1) - q(N)`` (electrophilic attack susceptibility, sums to 1).
    - ``f_zero = 0.5 * (f_plus + f_minus)`` (radical attack susceptibility, sums to 1).
    - ``dual_descriptor = f_plus - f_minus`` (positive = electrophilic region, sums to 0).
    """

    method: str
    f_plus: np.ndarray
    f_minus: np.ndarray
    f_zero: np.ndarray
    dual_descriptor: np.ndarray
    neutral_charges: np.ndarray
    cation_charges: np.ndarray
    anion_charges: np.ndarray


def _validate_fukui_triplet(
    neutral: ElectronicDensity,
    cation: ElectronicDensity,
    anion: ElectronicDensity,
) -> None:
    """Verify the common geometry and relative charges of the three densities."""
    for name, obj in (("neutral", neutral), ("cation", cation), ("anion", anion)):
        if not isinstance(obj, ElectronicDensity):
            raise TypeError(f"{name} must be an ElectronicDensity instance")
    if len(neutral._atoms) != len(cation._atoms) or len(neutral._atoms) != len(
        anion._atoms
    ):
        raise ValueError(
            "neutral, cation, and anion densities must share the same atom count"
        )
    for idx, (a_n, a_c, a_a) in enumerate(
        zip(neutral._atoms, cation._atoms, anion._atoms, strict=True)
    ):
        if (
            a_n.atomic_number != a_c.atomic_number
            or a_n.atomic_number != a_a.atomic_number
        ):
            raise ValueError(f"atomic number mismatch at atom {idx}")
        pos_n = np.asarray(a_n.position, dtype=np.float64)
        if (
            np.linalg.norm(pos_n - np.asarray(a_c.position, dtype=np.float64)) > 1e-6
            or np.linalg.norm(pos_n - np.asarray(a_a.position, dtype=np.float64)) > 1e-6
        ):
            raise ValueError(
                f"nuclear geometry mismatch at atom {idx}; Fukui requires fixed geometry"
            )
    q = neutral._charge
    if cation._charge != q + 1 or anion._charge != q - 1:
        raise ValueError(
            f"Fukui densities require charges ({q}, {q + 1}, {q - 1}), "
            f"got ({q}, {cation._charge}, {anion._charge})"
        )


def analyze_fukui(
    neutral: ElectronicDensity,
    cation: ElectronicDensity,
    anion: ElectronicDensity,
    *,
    method: str = "lowdin",
) -> FukuiAnalysis:
    """Compute condensed atomic Fukui indices ``(f+, f-, f0)`` and dual descriptor."""
    _validate_fukui_triplet(neutral, cation, anion)
    if method not in {"lowdin", "mulliken"}:
        raise ValueError("method must be 'lowdin' or 'mulliken'")
    pop_n = analyze_populations(neutral)
    pop_c = analyze_populations(cation)
    pop_a = analyze_populations(anion)
    q_n = pop_n.lowdin_charges if method == "lowdin" else pop_n.mulliken_charges
    q_c = pop_c.lowdin_charges if method == "lowdin" else pop_c.mulliken_charges
    q_a = pop_a.lowdin_charges if method == "lowdin" else pop_a.mulliken_charges
    f_plus = q_n - q_a
    f_minus = q_c - q_n
    f_zero = 0.5 * (f_plus + f_minus)
    dual = f_plus - f_minus
    return FukuiAnalysis(
        method=method,
        f_plus=_freeze(f_plus),
        f_minus=_freeze(f_minus),
        f_zero=_freeze(f_zero),
        dual_descriptor=_freeze(dual),
        neutral_charges=_freeze(q_n),
        cation_charges=_freeze(q_c),
        anion_charges=_freeze(q_a),
    )


def evaluate_fukui_fields(
    neutral: ElectronicDensity,
    cation: ElectronicDensity,
    anion: ElectronicDensity,
    points: Any,
    *,
    block_size: int = 4096,
) -> dict[str, np.ndarray]:
    """Evaluate real-space Fukui functions ``f+``, ``f-``, ``f0``, and ``dual_descriptor``."""
    _validate_fukui_triplet(neutral, cation, anion)
    pts = _validate_points(points)
    rho_n = neutral.evaluate(pts, block_size=block_size)
    rho_c = cation.evaluate(pts, block_size=block_size)
    rho_a = anion.evaluate(pts, block_size=block_size)
    f_plus = rho_a - rho_n
    f_minus = rho_n - rho_c
    f_zero = 0.5 * (f_plus + f_minus)
    dual = f_plus - f_minus
    return {
        "f_plus": _freeze(f_plus),
        "f_minus": _freeze(f_minus),
        "f_zero": _freeze(f_zero),
        "dual_descriptor": _freeze(dual),
    }


def write_field_cube(
    path: str | Path,
    density: ElectronicDensity,
    field: str,
    *,
    origin: Any,
    shape: Any,
    spacing: Any = 0.2,
    block_size: int = 4096,
) -> None:
    """Write any supported real-space field (e.g. ``esp``, ``elf``, ``lol``, ``rdg``) to a Cube file."""
    if field not in REAL_SPACE_FIELDS or field in {"gradient", "hessian_eigenvalues"}:
        raise ValueError(f"field {field!r} is not a scalar real-space field")
    raw_origin, raw_spacing, raw_shape = (
        np.asarray(origin),
        np.asarray(spacing),
        np.asarray(shape),
    )
    if (
        np.iscomplexobj(raw_origin)
        or raw_origin.shape != (3,)
        or np.iscomplexobj(raw_spacing)
        or raw_spacing.shape not in ((), (3,))
        or raw_shape.shape != (3,)
        or raw_shape.dtype.kind not in "iu"
        or np.any(raw_shape < 1)
    ):
        raise ValueError(
            "cube requires real origin/spacing and three positive integer counts"
        )
    orig = np.asarray(raw_origin, dtype=np.float64)
    step = np.broadcast_to(np.asarray(raw_spacing, dtype=np.float64), (3,))
    if (
        not np.isfinite(orig).all()
        or not np.isfinite(step).all()
        or np.any(step <= 0.0)
    ):
        raise ValueError("cube origin/spacing must be finite with positive spacing")
    counts = tuple(int(c) for c in raw_shape)
    total = counts[0] * counts[1] * counts[2]

    with Path(path).open("w", encoding="ascii") as out:
        out.write(f"GenerativeQC real-space field: {field}\n")
        out.write(f"Field {field} in atomic units\n")
        out.write(
            f"{len(density._atoms):5d}" + "".join(f" {v: .10f}" for v in orig) + "\n"
        )
        for axis, count in enumerate(counts):
            vec = np.zeros(3)
            vec[axis] = step[axis]
            out.write(f"{count:5d}" + "".join(f" {v: .10f}" for v in vec) + "\n")
        out.writelines(
            f"{atom.atomic_number:5d} {float(atom.atomic_number): .10f}"
            + "".join(f" {v: .10f}" for v in atom.position)
            + "\n"
            for atom in density._atoms
        )
        written = 0
        # Hold one NativeAO context or precomputed Hermite density across all
        # cube chunks instead of rebuilding native/Hermite tables per block.
        esp_cache = None
        if field == "esp" and total > 0:
            atom_coords = np.array(
                [atom.position for atom in density._atoms], dtype=np.float64
            )
            atom_charges = np.array(
                [atom.atomic_number for atom in density._atoms], dtype=np.float64
            )
            esp_cache = (atom_coords, atom_charges, _build_hermite_density(density))
        ao_cm = density._ao() if field != "esp" and total > 0 else nullcontext(None)
        requested_field = frozenset((field,))
        with ao_cm as ao_basis:
            for begin in range(0, total, block_size):
                indices = np.arange(
                    begin, min(begin + block_size, total), dtype=np.int64
                )
                ijk = np.column_stack(np.unravel_index(indices, counts))
                values = getattr(
                    _evaluate_real_space_fields_impl(
                        density,
                        orig + ijk * step,
                        requested_field,
                        block_size,
                        ao_basis=ao_basis,
                        esp_cache=esp_cache,
                    ),
                    field,
                )
                for val in values:
                    out.write(f" {float(val): .10e}")
                    written += 1
                    if written % 6 == 0:
                        out.write("\n")
        if written % 6:
            out.write("\n")


# Molden spherical/Cartesian ordering permutations relative to libcint/GenerativeQC order:
# libcint spherical: s; px, py, pz; d-2, d-1, d0, d+1, d+2; f-3, f-2, f-1, f0, f+1, f+2, f+3
# Molden spherical:  s; px, py, pz; d0, d+1, d-1, d+2, d-2; f0, f+1, f-1, f+2, f-2, f+3, f-3
_MOLDEN_SPH_ORDER: dict[int, tuple[int, ...]] = {
    0: (0,),
    1: (0, 1, 2),
    2: (2, 3, 1, 4, 0),
    3: (3, 4, 2, 5, 1, 6, 0),
}
# Molden Cartesian:
# d: xx, yy, zz, xy, xz, yz  (from libcint: xx, xy, xz, yy, yz, zz)
# f: xxx, yyy, zzz, xyy, xxy, xxz, xzz, yzz, yyz, xyz
#    (from libcint: xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz)
_MOLDEN_CART_ORDER: dict[int, tuple[int, ...]] = {
    0: (0,),
    1: (0, 1, 2),
    2: (0, 3, 5, 1, 2, 4),
    3: (0, 6, 9, 3, 1, 2, 5, 8, 7, 4),
}
_ANGULAR_LETTERS = ("s", "p", "d", "f")


def _molden_real_array(values: Any, name: str) -> np.ndarray:
    """Validate data before opening a real-valued Molden output file."""
    raw = np.asarray(values)
    if np.iscomplexobj(raw):
        if np.any(raw.imag != 0.0):
            raise ValueError(f"{name} must be real for Molden export")
        raw = raw.real
    if raw.dtype == object and any(np.iscomplexobj(item) for item in raw.flat):
        raise ValueError(f"{name} must be real for Molden export")
    try:
        array = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite real numbers") from exc
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def write_molden(
    path: str | Path,
    density: ElectronicDensity,
    *,
    orbital_energies: Any = None,
    orbital_coefficients: Any = None,
    orbital_occupations: Any = None,
    spin: str = "Alpha",
) -> None:
    """Export a standard ``.molden`` wavefunction file compatible with external viewers.

    When canonical MO coefficients/occupations are omitted, exports the natural
    orbitals and natural occupations of ``density`` (exact density-matrix
    reproduction). Supports spherical (``[5D]``/``[7F]``) and Cartesian s/p/d/f
    basis sets. Supply finite real coefficients of shape ``(nao, nmo)`` and
    one occupation and energy per orbital when given. Invalid orbital data
    raise ``ValueError`` before the destination is opened.
    """
    if not isinstance(density, ElectronicDensity):
        raise TypeError("density must be an ElectronicDensity instance")
    if spin not in {"Alpha", "Beta"}:
        raise ValueError("spin must be 'Alpha' or 'Beta'")

    spherical = density._representation == "spherical"
    nao = density.matrix.shape[0]
    if orbital_coefficients is None:
        pop = analyze_populations(density)
        orbital_coefficients = pop.natural_orbitals
        if orbital_occupations is None:
            orbital_occupations = pop.natural_occupations

    mo_coeff = _molden_real_array(orbital_coefficients, "orbital_coefficients")
    if mo_coeff.ndim != 2 or mo_coeff.shape[0] != nao or mo_coeff.shape[1] == 0:
        raise ValueError(
            f"orbital_coefficients must have shape ({nao}, nmo) with nmo > 0"
        )
    nmo = mo_coeff.shape[1]

    def orbital_vector(values: Any, name: str) -> np.ndarray:
        if values is None:
            return np.zeros(nmo, dtype=np.float64)
        array = _molden_real_array(values, name)
        if array.shape != (nmo,):
            raise ValueError(f"{name} must have shape ({nmo},)")
        return array

    mo_occ = orbital_vector(orbital_occupations, "orbital_occupations")
    mo_ene = orbital_vector(orbital_energies, "orbital_energies")

    # Build AO permutation and per-AO Cartesian normalization conversion to Molden convention.
    # Molden expects primitives to be unnormalized (contraction coefficients as stored in basis),
    # Group shells by ascending atom_index (matching the [GTO] block layout)
    # while recording each shell's original AO offset in density._shells so
    # [MO] rows remain aligned even for non-atom-grouped custom Shell lists.
    perm: list[int] = []
    ao_scale: list[float] = []
    shells_by_atom: list[list[tuple[Shell, float, int]]] = [[] for _ in density._atoms]

    offset = 0
    for shell in density._shells:
        ang = shell.angular_momentum
        if ang > 3:
            raise NotImplementedError(
                "Molden export supports shells through f (l <= 3)"
            )
        exps = np.array([prim.exponent for prim in shell.primitives], dtype=np.float64)
        rad_c = np.array(
            [
                prim.coefficient * _gto_radial_norm(ang, prim.exponent)
                for prim in shell.primitives
            ],
            dtype=np.float64,
        )
        alpha_sum = exps[:, None] + exps[None, :]
        rad_ovlp = (
            math.sqrt(math.pi)
            * _double_factorial(2 * ang + 1)
            / ((2.0 ** (ang + 2)) * (alpha_sum ** (ang + 1.5)))
        )
        rad_norm = math.sqrt(float(rad_c @ rad_ovlp @ rad_c))
        shells_by_atom[shell.atom_index].append((shell, rad_norm, offset))
        offset += 2 * ang + 1 if spherical else len(_CARTESIAN_ORDERS[ang])

    for atom_shells in shells_by_atom:
        for shell, _rad_norm, shell_offset in atom_shells:
            ang = shell.angular_momentum
            if spherical:
                order = _MOLDEN_SPH_ORDER[ang]
            else:
                # Both GenerativeQC Cartesian AOs and standard Molden Cartesian MOs
                # are unit-normalized per Cartesian component (scale = 1.0).
                order = _MOLDEN_CART_ORDER[ang]
            for local in order:
                perm.append(shell_offset + local)
                ao_scale.append(1.0)

    perm_arr = np.asarray(perm, dtype=np.int64)
    scale_arr = np.asarray(ao_scale, dtype=np.float64)
    mo_molden = mo_coeff[perm_arr, :] * scale_arr[:, None]
    if not np.isfinite(mo_molden).all():
        raise ValueError("orbital_coefficients must remain finite after Molden scaling")

    with Path(path).open("w", encoding="ascii") as out:
        out.write("[Molden Format]\n")
        out.write("made by GenerativeQC\n")
        out.write("[Atoms] AU\n")
        for idx, atom in enumerate(density._atoms, start=1):
            sym = SYMBOLS[atom.atomic_number - 1]
            x, y, z = atom.position
            out.write(
                f"{sym:<2s} {idx:4d} {atom.atomic_number:4d} {x:18.10f} {y:18.10f} {z:18.10f}\n"
            )
        out.write("[GTO]\n")
        for atom_idx, atom_shells in enumerate(shells_by_atom, start=1):
            out.write(f" {atom_idx:4d} 0\n")
            for shell, rad_norm, _shell_offset in atom_shells:
                letter = _ANGULAR_LETTERS[shell.angular_momentum]
                out.write(f" {letter} {len(shell.primitives):4d} 1.00\n")
                scale = 1.0 / rad_norm if rad_norm > 0.0 else 1.0
                out.writelines(
                    f" {prim.exponent:20.10E} {prim.coefficient * scale:20.10E}\n"
                    for prim in shell.primitives
                )
            out.write("\n")
        if spherical:
            out.write("[5D]\n[7F]\n")
        else:
            out.write("[6D]\n[10F]\n")
        out.write("[MO]\n")
        for mo_idx in range(mo_molden.shape[1]):
            out.write(" Sym= A\n")
            out.write(f" Ene= {float(mo_ene[mo_idx]): .10E}\n")
            out.write(f" Spin= {spin}\n")
            out.write(f" Occup= {float(mo_occ[mo_idx]): .10E}\n")
            out.writelines(
                f" {ao_idx + 1:4d} {float(mo_molden[ao_idx, mo_idx]): 20.12E}\n"
                for ao_idx in range(mo_molden.shape[0])
            )


__all__ = [
    "HARTREE_TO_KCAL_MOL",
    "REAL_SPACE_FIELDS",
    "DosAnalysis",
    "EspSurfaceAnalysis",
    "FukuiAnalysis",
    "PopulationAnalysis",
    "RealSpaceFields",
    "analyze_esp_surface",
    "analyze_fukui",
    "analyze_populations",
    "compute_dos",
    "evaluate_esp",
    "evaluate_fukui_fields",
    "evaluate_real_space_fields",
    "write_field_cube",
    "write_molden",
]
