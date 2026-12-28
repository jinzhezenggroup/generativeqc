"""Periodic atomic Hessian-vector products, supercell force constants, and phonons.

Builds exact harmonic second derivatives at fixed direct lattice from
GenerativeQC's native CPU and CUDA analytic periodic force engines (all
admitted periodic methods including ``gfn2-xtb``, semilocal/meta-GGA RKS/UKS,
global and screened hybrids, ECPs, and D3/D4 dispersion), using primitive-cell
translational invariance for supercell force-constant assembly, exact symmetric
acoustic sum-rule projection, Wigner-Seitz minimum-image dynamical matrices
``D(q)``, phonon dispersion, phonon DOS, and harmonic vibrational
thermodynamics.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass

import numpy as np

from . import periodic as _periodic
from .elements import default_atomic_masses
from .periodic import (
    _KB_HARTREE_PER_KELVIN,
    KPointSampling,
    OccupationMetadata,
    _finite_real_scalar,
    _strict_bool,
    _strict_int,
    _vector3_tuple,
)
from .vibrations import _FREQUENCY_CM1, _LIGHT_METRE_SECOND

if typing.TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "PeriodicCpksHvpResult",
    "PeriodicDfptQPointResult",
    "PeriodicForceConstants",
    "PeriodicHessianVectorProductResult",
    "PeriodicPhononResult",
    "PhononDosResult",
    "cell_origin_fc_to_dynamical_matrix",
    "compute_periodic_force_constants",
    "compute_periodic_hvp",
]

# Exact 2022 CODATA conversion factors consistent with generativeqc.vibrations.
_CM1_TO_THZ = _LIGHT_METRE_SECOND * 1.0e-10  # 0.0299792458 THz / cm^-1
# Exact CODATA 2022 Planck constant h (J*s) and Hartree energy E_h (J).
_PLANCK_JOULE_SECOND = 6.62607015e-34
_HARTREE_JOULE = 4.3597447222060e-18
_CM1_TO_HARTREE = (_PLANCK_JOULE_SECOND * _LIGHT_METRE_SECOND * 100.0) / _HARTREE_JOULE

_HVP_PAYLOAD_SCHEMA = "generativeqc.periodic-hvp.v1"
_CPKS_HVP_PAYLOAD_SCHEMA = "generativeqc.periodic-cpks-hvp.v1"
_DFPT_QPOINT_PAYLOAD_SCHEMA = "generativeqc.periodic-dfpt-qpoint.v1"
_FC_PAYLOAD_SCHEMA = "generativeqc.periodic-force-constants.v1"
_PHONON_PAYLOAD_SCHEMA = "generativeqc.periodic-phonons.v1"
_PHONON_DOS_PAYLOAD_SCHEMA = "generativeqc.periodic-phonon-dos.v1"
_ALLOWED_PHONON_BROADENINGS = frozenset({"gaussian", "lorentzian"})


def _normalize_supercell_mesh(
    supercell: Sequence[int],
) -> tuple[int, int, int]:
    raw = tuple(supercell)
    if len(raw) != 3:
        raise ValueError("supercell must have exactly three positive ints")
    return (
        _strict_int(raw[0], label="supercell[0]", minimum=1),
        _strict_int(raw[1], label="supercell[1]", minimum=1),
        _strict_int(raw[2], label="supercell[2]", minimum=1),
    )


def _strict_real_array(values: typing.Any, *, label: str) -> np.ndarray:
    """Convert ``values`` to a detached float64 ndarray, rejecting bools and complex entries."""
    if isinstance(values, np.ndarray):
        if np.iscomplexobj(values) or values.dtype == np.bool_:
            raise ValueError(f"{label} must contain finite real numeric values")
        if values.dtype == object and any(
            isinstance(v, (bool, np.bool_, complex, np.complexfloating))
            for v in values.flat
        ):
            raise ValueError(f"{label} must contain finite real numeric values")
    else:
        obj = np.asarray(values, dtype=object)
        if any(
            isinstance(v, (bool, np.bool_, complex, np.complexfloating))
            for v in obj.flat
        ):
            raise ValueError(f"{label} must contain finite real numeric values")
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain finite real numeric values") from exc
    return arr.copy()


def _normalize_masses(
    cell: _periodic.Cell,
    masses_dalton: Sequence[float] | None,
) -> np.ndarray:
    if masses_dalton is None:
        return np.asarray(default_atomic_masses(cell.atoms), dtype=np.float64)
    arr = _strict_real_array(masses_dalton, label="masses_dalton")
    if arr.ndim != 1 or arr.shape != (len(cell.atoms),):
        raise ValueError(
            f"masses_dalton must have length {len(cell.atoms)}, got shape {arr.shape}"
        )
    if not np.all(np.isfinite(arr)) or not np.all(arr > 0.0):
        raise ValueError("masses_dalton must contain strictly positive finite values")
    return arr


def _signed_frequencies_cm1(eigenvalues: np.ndarray) -> np.ndarray:
    """Convert mass-weighted eigenvalues (Ha / (Bohr^2 * Da)) to signed cm^-1."""
    signs = np.where(eigenvalues < 0.0, -1.0, 1.0)
    return signs * np.sqrt(np.abs(eigenvalues)) * _FREQUENCY_CM1


def _lll_reduce_lattice_3d(basis: np.ndarray, delta: float = 0.99) -> np.ndarray:
    """Return an LLL-reduced unimodular row basis generating the same 3-D Bravais lattice."""
    b = np.asarray(basis, dtype=np.float64).copy()

    def _gram_schmidt(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ortho = np.zeros_like(mat)
        mu = np.eye(3, dtype=np.float64)
        norms2 = np.zeros(3, dtype=np.float64)
        for i in range(3):
            v = mat[i].copy()
            for j in range(i):
                mu[i, j] = float(np.dot(mat[i], ortho[j])) / norms2[j]
                v -= mu[i, j] * ortho[j]
            ortho[i] = v
            norms2[i] = float(np.dot(v, v))
        return mu, norms2

    mu, norms2 = _gram_schmidt(b)
    k = 1
    while k < 3:
        for j in range(k - 1, -1, -1):
            q = round(mu[k, j])
            if q != 0:
                b[k] -= q * b[j]
                mu, norms2 = _gram_schmidt(b)
        if norms2[k] >= (delta - mu[k, k - 1] ** 2) * norms2[k - 1]:
            k += 1
        else:
            b[[k, k - 1]] = b[[k - 1, k]]
            mu, norms2 = _gram_schmidt(b)
            k = max(k - 1, 1)
    return b


def _build_wigner_seitz_vectors(
    primitive_cell: _periodic.Cell,
    supercell: _periodic.Cell,
) -> list[list[np.ndarray]]:
    """Precompute exact minimum-image supercell displacement sets for every (k1, I_sc).

    Uses 3-D LLL reduction of the supercell lattice combined with the exact
    Cauchy-Schwarz dual-norm integer search box so all minimum-image Cartesian
    vectors ``r(I_sc) + R_sc - r(k1)`` (including boundary degeneracies of
    multiplicity > 1) are guaranteed to be found for arbitrarily skewed cells.
    """
    n_prim = len(primitive_cell.atoms)
    n_sc = len(supercell.atoms)
    sc_lat = supercell.lattice_matrix
    red_lat = _lll_reduce_lattice_3d(sc_lat)
    inv_red = np.linalg.inv(red_lat)
    dual_norms = np.linalg.norm(inv_red, axis=0)
    pos_sc = supercell.positions

    ws_vectors: list[list[np.ndarray]] = []
    for k1 in range(n_prim):
        row: list[np.ndarray] = []
        r1 = pos_sc[k1]
        for idx_sc in range(n_sc):
            dr0 = pos_sc[idx_sc] - r1
            # Wrap into the centered LLL-reduced fractional box [-0.5, 0.5]^3.
            frac = dr0 @ inv_red
            dr_wrapped = dr0 - np.round(frac) @ red_lat
            frac_w = dr_wrapped @ inv_red
            # Exact Cauchy-Schwarz bound: any shift n in Z^3 achieving
            # ||dr_wrapped + n @ red_lat|| <= r_ub must satisfy
            # |frac_w[j] + n_j| <= r_ub * ||inv_red[:, j]||_2 for j = 0, 1, 2.
            r_ub = float(np.linalg.norm(dr_wrapped)) + 1.0e-8
            lo = [
                math.floor(-float(frac_w[j]) - r_ub * float(dual_norms[j]))
                for j in range(3)
            ]
            hi = [
                math.ceil(-float(frac_w[j]) + r_ub * float(dual_norms[j]))
                for j in range(3)
            ]
            grid_0, grid_1, grid_2 = np.meshgrid(
                np.arange(lo[0], hi[0] + 1, dtype=np.float64),
                np.arange(lo[1], hi[1] + 1, dtype=np.float64),
                np.arange(lo[2], hi[2] + 1, dtype=np.float64),
                indexing="ij",
            )
            shifts_int = np.column_stack(
                (grid_0.ravel(), grid_1.ravel(), grid_2.ravel())
            )
            candidates = dr_wrapped[None, :] + shifts_int @ red_lat
            norms = np.linalg.norm(candidates, axis=1)
            dmin = float(norms.min())
            min_mask = norms <= dmin + 1.0e-8
            row.append(candidates[min_mask].copy())
        ws_vectors.append(row)
    return ws_vectors


@dataclass(frozen=True)
class PeriodicHessianVectorProductResult:
    """Detached periodic atomic Hessian-vector product ``H @ v`` at fixed cell.

    ``direction`` is in Bohr and ``value`` is in ``Hartree/Bohr^2`` with shape
    ``(natoms, 3)`` matching atom input order.
    """

    direction: np.ndarray
    value: np.ndarray
    step_bohr: float
    force_evaluations: int
    cell_identity: str
    periodic_backend: str
    method: str

    def to_payload(self) -> dict[str, object]:
        """Return a detached, JSON-serializable HVP record."""
        return {
            "schema": _HVP_PAYLOAD_SCHEMA,
            "direction": self.direction.tolist(),
            "value": self.value.tolist(),
            "step_bohr": self.step_bohr,
            "force_evaluations": self.force_evaluations,
            "cell_identity": self.cell_identity,
            "periodic_backend": self.periodic_backend,
            "method": self.method,
        }


@dataclass(frozen=True)
class PeriodicPhononResult:
    """Detached harmonic phonon dispersion across arbitrary Brillouin-zone q-points.

    ``frequencies_cm1`` and ``frequencies_thz`` use negative real values for
    imaginary modes (consistent with :class:`generativeqc.HarmonicAnalysis`).
    ``q_distances`` are cumulative reciprocal-space path distances in ``Bohr^-1``.
    ``eigenvectors`` has shape ``(nq, 3*n_prim, 3*n_prim)`` with mode index along
    axis 1 (``eigenvectors[iq, mode]`` is the normalized complex polarization vector).
    """

    qpoints_fractional: np.ndarray
    q_distances: np.ndarray
    frequencies_cm1: np.ndarray
    frequencies_thz: np.ndarray
    eigenvalues_eh_bohr2_da: np.ndarray
    eigenvectors: np.ndarray
    supercell_mesh: tuple[int, int, int]
    raw_symmetry_error: float | None
    raw_asr_residual: float | None
    asr_projected: bool
    periodic_backend: str
    method: str
    labels: tuple[tuple[int, str], ...] = ()

    @property
    def n_qpoints(self) -> int:
        """Return the number of evaluated phonon wavevectors."""
        return int(self.frequencies_cm1.shape[0])

    @property
    def n_modes(self) -> int:
        """Return the number of phonon branches (``3 * n_prim``)."""
        return int(self.frequencies_cm1.shape[1])

    def to_payload(self) -> dict[str, object]:
        """Return a detached, JSON-serializable phonon dispersion dictionary."""
        return {
            "schema": _PHONON_PAYLOAD_SCHEMA,
            "qpoints_fractional": self.qpoints_fractional.tolist(),
            "q_distances": self.q_distances.tolist(),
            "frequencies_cm1": self.frequencies_cm1.tolist(),
            "frequencies_thz": self.frequencies_thz.tolist(),
            "eigenvalues_eh_bohr2_da": self.eigenvalues_eh_bohr2_da.tolist(),
            "supercell_mesh": list(self.supercell_mesh),
            "raw_symmetry_error": self.raw_symmetry_error,
            "raw_asr_residual": self.raw_asr_residual,
            "asr_projected": self.asr_projected,
            "periodic_backend": self.periodic_backend,
            "method": self.method,
            "labels": [[idx, name] for idx, name in self.labels],
        }


@dataclass(frozen=True)
class PhononDosResult:
    """Detached harmonic phonon density of states and vibrational thermodynamics.

    ``dos_per_cm1`` integrates to ``3 * n_prim`` states per primitive unit cell
    across the frequency axis. ``zero_point_energy_eh`` is in Hartree per
    primitive unit cell.
    """

    frequencies_cm1: np.ndarray
    dos_per_cm1: np.ndarray
    zero_point_energy_eh: float
    qpoints: KPointSampling
    broadening: str
    sigma_cm1: float
    _sample_frequencies_cm1: np.ndarray
    _sample_weights: np.ndarray

    def thermal_properties(
        self,
        temperature_k: float,
        *,
        frequency_cutoff_cm1: float = 1.0,
    ) -> dict[str, float]:
        """Compute harmonic vibrational thermodynamics per primitive cell at ``temperature_k``.

        Returns ``free_energy_eh`` (Helmholtz ``F_vib(T)``), ``internal_energy_eh``
        (``U_vib(T)``), ``entropy_eh_per_k`` (``S_vib(T)``), and
        ``heat_capacity_cv_eh_per_k`` (``C_V(T)``) in atomic units (Hartree and
        Hartree/K), skipping acoustic zero/imaginary modes below ``frequency_cutoff_cm1``.
        """
        temp = _finite_real_scalar(
            temperature_k, label="temperature_k", nonnegative=True
        )
        cutoff = _finite_real_scalar(
            frequency_cutoff_cm1, label="frequency_cutoff_cm1", nonnegative=True
        )
        freqs = self._sample_frequencies_cm1  # (nq, nmodes)
        weights = self._sample_weights  # (nq,)
        real_mask = freqs > cutoff
        hw = np.where(real_mask, freqs * _CM1_TO_HARTREE, 0.0)
        zpe = float(np.sum(weights[:, None] * (0.5 * hw)))
        if temp == 0.0:
            return {
                "temperature_k": 0.0,
                "zero_point_energy_eh": zpe,
                "free_energy_eh": zpe,
                "internal_energy_eh": zpe,
                "entropy_eh_per_k": 0.0,
                "heat_capacity_cv_eh_per_k": 0.0,
            }
        kbt = _KB_HARTREE_PER_KELVIN * temp
        # Evaluate thermally stable expressions without overflow for large x = hw / (k_B T).
        free_e = 0.0
        internal_e = 0.0
        cv = 0.0
        for iq in range(freqs.shape[0]):
            wq = float(weights[iq])
            for mode in range(freqs.shape[1]):
                if not real_mask[iq, mode]:
                    continue
                e_mode = float(hw[iq, mode])
                x = e_mode / kbt
                if x > 700.0:
                    free_e += wq * (0.5 * e_mode)
                    internal_e += wq * (0.5 * e_mode)
                else:
                    emx = math.exp(-x)
                    one_m_emx = -math.expm1(-x)
                    free_e += wq * (0.5 * e_mode + kbt * math.log(one_m_emx))
                    occ = emx / one_m_emx
                    internal_e += wq * (0.5 * e_mode + e_mode * occ)
                    cv += (
                        wq
                        * _KB_HARTREE_PER_KELVIN
                        * (x * x * emx)
                        / (one_m_emx * one_m_emx)
                    )
        entropy = (internal_e - free_e) / temp
        return {
            "temperature_k": temp,
            "zero_point_energy_eh": zpe,
            "free_energy_eh": free_e,
            "internal_energy_eh": internal_e,
            "entropy_eh_per_k": entropy,
            "heat_capacity_cv_eh_per_k": cv,
        }

    def to_payload(self) -> dict[str, object]:
        """Return a detached, JSON-serializable phonon DOS dictionary."""
        return {
            "schema": _PHONON_DOS_PAYLOAD_SCHEMA,
            "frequencies_cm1": self.frequencies_cm1.tolist(),
            "dos_per_cm1": self.dos_per_cm1.tolist(),
            "zero_point_energy_eh": self.zero_point_energy_eh,
            "qpoints": self.qpoints.to_payload(),
            "broadening": self.broadening,
            "sigma_cm1": self.sigma_cm1,
        }


@dataclass(frozen=True)
class PeriodicForceConstants:
    """Supercell harmonic force-constant matrix and dynamical-matrix evaluator.

    ``force_constants`` has shape ``(n_prim, n_sc, 3, 3)`` in ``Hartree/Bohr^2``
    and ``full_hessian`` (aliased as ``matrix``) has shape ``(3*n_sc, 3*n_sc)``.
    """

    primitive_cell: _periodic.Cell
    supercell: _periodic.Cell
    supercell_mesh: tuple[int, int, int]
    force_constants: np.ndarray
    full_hessian: np.ndarray
    masses_dalton: np.ndarray
    raw_symmetry_error: float
    raw_asr_residual: float
    asr_projected: bool
    step_bohr: float
    force_evaluations: int
    periodic_backend: str
    method: str
    _ws_vectors: tuple[tuple[np.ndarray, ...], ...]

    @property
    def matrix(self) -> np.ndarray:
        """Return a detached copy of the full ``(3*n_sc, 3*n_sc)`` Cartesian Hessian."""
        return self.full_hessian.copy()

    def dynamical_matrix(self, q_fractional: Sequence[float]) -> np.ndarray:
        """Evaluate the Hermitian ``(3*n_prim, 3*n_prim)`` dynamical matrix ``D(q)``.

        ``q_fractional`` is specified in fractional units of the primitive cell's
        reciprocal lattice ``B`` (``A @ B.T = 2*pi*I``). Returned entries are in
        ``Hartree / (Bohr^2 * Dalton)`` using Wigner-Seitz minimum-image phase
        factors matching supercell periodicity.
        """
        qf = _vector3_tuple(q_fractional, label="q_fractional")
        q_cart = (
            np.asarray(qf, dtype=np.float64) @ self.primitive_cell.reciprocal_lattice
        )
        n_prim = len(self.primitive_cell.atoms)
        n_sc = len(self.supercell.atoms)
        inv_sqrt_m = 1.0 / np.sqrt(self.masses_dalton)
        dyn = np.zeros((3 * n_prim, 3 * n_prim), dtype=np.complex128)
        for k1 in range(n_prim):
            m1 = inv_sqrt_m[k1]
            for idx_sc in range(n_sc):
                k2 = idx_sc % n_prim
                m2 = inv_sqrt_m[k2]
                vecs = self._ws_vectors[k1][idx_sc]
                phase = np.mean(np.exp(1j * (vecs @ q_cart)))
                dyn[3 * k1 : 3 * k1 + 3, 3 * k2 : 3 * k2 + 3] += (
                    (m1 * m2) * phase * self.force_constants[k1, idx_sc]
                )
        return 0.5 * (dyn + dyn.conj().T)

    def phonon_dispersion(
        self,
        qpoints: KPointSampling | Sequence[Sequence[float]],
        *,
        labels: Sequence[tuple[int, str]] | None = None,
    ) -> PeriodicPhononResult:
        """Diagonalize ``D(q)`` across arbitrary Brillouin-zone wavevectors ``qpoints``."""
        if isinstance(qpoints, KPointSampling):
            pts = qpoints.kpoints_fractional
        else:
            pts = tuple(_vector3_tuple(pt, label="qpoint") for pt in qpoints)
            if not pts:
                raise ValueError("qpoints must be non-empty")

        nq = len(pts)
        n_modes = 3 * len(self.primitive_cell.atoms)
        evals = np.zeros((nq, n_modes), dtype=np.float64)
        evecs = np.zeros((nq, n_modes, n_modes), dtype=np.complex128)
        for iq, qf in enumerate(pts):
            dyn = self.dynamical_matrix(qf)
            w, v = np.linalg.eigh(dyn)
            evals[iq] = w
            evecs[iq] = v.T  # mode-major: evecs[iq, mode] is normalized eigenvector

        freqs_cm1 = _signed_frequencies_cm1(evals)
        freqs_thz = freqs_cm1 * _CM1_TO_THZ
        q_frac = np.asarray(pts, dtype=np.float64)
        q_cart = q_frac @ self.primitive_cell.reciprocal_lattice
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
            supercell_mesh=self.supercell_mesh,
            raw_symmetry_error=self.raw_symmetry_error,
            raw_asr_residual=self.raw_asr_residual,
            asr_projected=self.asr_projected,
            periodic_backend=self.periodic_backend,
            method=self.method,
            labels=cleaned_labels,
        )

    def phonon_dos(
        self,
        frequencies_cm1: Sequence[float] | np.ndarray | None = None,
        *,
        qpoints: KPointSampling | None = None,
        qmesh: Sequence[int] = (8, 8, 8),
        broadening: str = "gaussian",
        sigma_cm1: float = 10.0,
        n_points: int = 501,
        frequency_window_cm1: tuple[float, float] | None = None,
    ) -> PhononDosResult:
        """Compute harmonic phonon DOS and zero-point energy on a Brillouin-zone q-mesh."""
        if (
            not isinstance(broadening, str)
            or broadening not in _ALLOWED_PHONON_BROADENINGS
        ):
            allowed = ", ".join(sorted(_ALLOWED_PHONON_BROADENINGS))
            raise ValueError(f"broadening must be one of: {allowed}")
        sigma = _finite_real_scalar(sigma_cm1, label="sigma_cm1", positive=True)
        if qpoints is None:
            mesh = _normalize_supercell_mesh(qmesh)
            dos_qpts = KPointSampling.gamma_centered(mesh)
        else:
            if not isinstance(qpoints, KPointSampling):
                raise TypeError("qpoints must be a KPointSampling instance or None")
            dos_qpts = qpoints

        # DOS and thermodynamics use only eigenvalues. Do not retain a
        # complex eigenvector matrix for every q point on the mesh.
        sample_freqs = np.empty(
            (len(dos_qpts.kpoints_fractional), 3 * len(self.primitive_cell.atoms)),
            dtype=np.float64,
        )
        for iq, qf in enumerate(dos_qpts.kpoints_fractional):
            sample_freqs[iq] = _signed_frequencies_cm1(
                np.linalg.eigvalsh(self.dynamical_matrix(qf))
            )
        weights = np.asarray(dos_qpts.weights, dtype=np.float64)

        if frequencies_cm1 is not None:
            grid = _strict_real_array(frequencies_cm1, label="frequencies_cm1")
            if grid.ndim != 1 or grid.size == 0 or not np.all(np.isfinite(grid)):
                raise ValueError(
                    "frequencies_cm1 must be a non-empty 1-D finite real array"
                )
        else:
            count = _strict_int(n_points, label="n_points", minimum=2)
            if frequency_window_cm1 is not None:
                if (
                    isinstance(frequency_window_cm1, (str, bytes))
                    or len(frequency_window_cm1) != 2
                ):
                    raise ValueError("frequency_window_cm1 must be a (low, high) pair")
                lo = _finite_real_scalar(
                    frequency_window_cm1[0], label="frequency_window_cm1[0]"
                )
                hi = _finite_real_scalar(
                    frequency_window_cm1[1], label="frequency_window_cm1[1]"
                )
                if not (hi > lo):
                    raise ValueError("frequency_window_cm1 must satisfy low < high")
            else:
                pad = max(6.0 * sigma, 50.0)
                lo = min(0.0, float(np.min(sample_freqs)) - pad)
                hi = float(np.max(sample_freqs)) + pad
            grid = np.linspace(lo, hi, count, dtype=np.float64)

        dos, _, _ = _periodic._broaden_spectrum(
            grid, sample_freqs, weights, sigma=sigma, broadening=broadening
        )
        zpe_eh = float(
            np.sum(
                weights[:, None]
                * np.where(
                    sample_freqs > 1.0, 0.5 * sample_freqs * _CM1_TO_HARTREE, 0.0
                )
            )
        )
        return PhononDosResult(
            frequencies_cm1=grid,
            dos_per_cm1=dos,
            zero_point_energy_eh=zpe_eh,
            qpoints=dos_qpts,
            broadening=broadening,
            sigma_cm1=sigma,
            _sample_frequencies_cm1=sample_freqs,
            _sample_weights=weights.copy(),
        )

    def to_payload(self) -> dict[str, object]:
        """Return a detached, JSON-serializable force-constants dictionary."""
        return {
            "schema": _FC_PAYLOAD_SCHEMA,
            "primitive_cell": self.primitive_cell.to_payload(),
            "supercell_mesh": list(self.supercell_mesh),
            "force_constants": self.force_constants.tolist(),
            "masses_dalton": self.masses_dalton.tolist(),
            "raw_symmetry_error": self.raw_symmetry_error,
            "raw_asr_residual": self.raw_asr_residual,
            "asr_projected": self.asr_projected,
            "step_bohr": self.step_bohr,
            "force_evaluations": self.force_evaluations,
            "periodic_backend": self.periodic_backend,
            "method": self.method,
        }


def _validate_periodic_force_context(
    calculator: typing.Any,
    cell: _periodic.Cell,
    *,
    kpoints: KPointSampling | None,
    occupations: OccupationMetadata | None,
    operation: str,
) -> None:
    """Validate periodic method, backend, cell, and sampling admission before force work."""
    validate = getattr(calculator, "_validate_periodic_request", None)
    if callable(validate):
        validate(
            cell,
            requested_properties=frozenset({"energy", "forces"}),
            kpoints=kpoints,
            occupations=occupations,
            operation=operation,
        )
        return
    if kpoints is not None and not isinstance(kpoints, KPointSampling):
        raise TypeError("kpoints must be a KPointSampling instance or None")
    if occupations is not None and not isinstance(occupations, OccupationMetadata):
        raise TypeError("occupations must be an OccupationMetadata instance or None")
    caps = getattr(calculator, "_capabilities", None)
    method_name = str(getattr(calculator, "_method_name", "unknown"))
    _periodic._reject_unadmitted_periodic_system(
        cell,
        method_name=method_name,
        capabilities=caps,
        operation=operation,
    )
    device_name = str(getattr(calculator, "_device_name", "cpu"))
    periodic_caps = None if caps is None else getattr(caps, "periodic", None)
    if (
        periodic_caps is None
        or device_name not in periodic_caps.supported_backends
        or "forces" not in periodic_caps.supported_properties
    ):
        raise NotImplementedError(
            f"periodic {operation} requires analytic periodic forces for "
            f"{method_name!r} on backend {device_name!r}"
        )


def compute_periodic_hvp(
    calculator: typing.Any,
    cell: _periodic.Cell,
    direction: typing.Any,
    *,
    kpoints: KPointSampling | None = None,
    occupations: OccupationMetadata | None = None,
    step_bohr: float = 5.0e-4,
) -> PeriodicHessianVectorProductResult:
    """Compute a periodic atomic Hessian-vector product ``H @ v`` at fixed cell.

    Uses centered directional differences of GenerativeQC's exact analytic
    periodic forces along ``direction`` (2 force evaluations, or 0 when
    ``direction == 0``), preserving the calculator's CPU/CUDA backend, k-point
    sampling, and metallic smearing controls.
    """
    if not isinstance(cell, _periodic.Cell):
        raise TypeError("cell must be a Cell instance")
    _validate_periodic_force_context(
        calculator,
        cell,
        kpoints=kpoints,
        occupations=occupations,
        operation="hvp",
    )
    step = _finite_real_scalar(step_bohr, label="step_bohr", positive=True)
    vec = _strict_real_array(direction, label="direction")
    nat = len(cell.atoms)
    if vec.shape != (nat, 3) or not np.all(np.isfinite(vec)):
        raise ValueError(f"direction must be a finite real ({nat}, 3) array")
    max_abs = float(np.max(np.abs(vec)))
    if max_abs == 0.0:
        return PeriodicHessianVectorProductResult(
            direction=vec,
            value=np.zeros((nat, 3), dtype=np.float64),
            step_bohr=step,
            force_evaluations=0,
            cell_identity=cell.identity,
            periodic_backend=str(calculator._device_name),
            method=str(calculator._method_name),
        )

    scale = step / max_abs
    delta = vec * scale
    pos0 = cell.positions
    res_plus = calculator.singlepoint(
        cell.with_positions(pos0 + delta),
        properties=("energy", "forces"),
        kpoints=kpoints,
        occupations=occupations,
    )
    res_minus = calculator.singlepoint(
        cell.with_positions(pos0 - delta),
        properties=("energy", "forces"),
        kpoints=kpoints,
        occupations=occupations,
    )
    if not res_plus.converged or not res_minus.converged:
        raise RuntimeError(
            "periodic SCF did not converge during periodic HVP evaluation"
        )
    if res_plus.forces is None or res_minus.forces is None:
        raise RuntimeError("periodic HVP requires analytic atomic forces")

    # -(F(R + scale*v) - F(R - scale*v)) / (2 * scale) = (d^2 E / dR^2) @ v
    hvp = -(res_plus.forces - res_minus.forces) / (2.0 * scale)
    return PeriodicHessianVectorProductResult(
        direction=vec,
        value=hvp,
        step_bohr=step,
        force_evaluations=2,
        cell_identity=cell.identity,
        periodic_backend=str(res_plus.executed_backend),
        method=str(calculator._method_name),
    )


def compute_periodic_force_constants(
    calculator: typing.Any,
    cell: _periodic.Cell,
    *,
    supercell: Sequence[int] = (1, 1, 1),
    kpoints: KPointSampling | None = None,
    occupations: OccupationMetadata | None = None,
    masses_dalton: Sequence[float] | None = None,
    step_bohr: float = 5.0e-4,
    symmetrize: bool = True,
    project_acoustic_sum_rule: bool = True,
) -> PeriodicForceConstants:
    """Assemble supercell harmonic force constants from exact analytic periodic forces.

    Exploits crystal lattice translational invariance across the ``(nx, ny, nz)``
    supercell so only the ``n_prim`` atoms in the reference primitive cell
    ``(0, 0, 0)`` are displaced (``6 * n_prim`` analytic force evaluations,
    independent of supercell volume). Symmetrizes the supercell Hessian and
    optionally applies the exact symmetric translational acoustic sum-rule
    projection ``P @ H @ P`` (which preserves both symmetry and lattice
    translational invariance while setting the three Gamma acoustic frequencies
    identically to zero).
    """
    if not isinstance(cell, _periodic.Cell):
        raise TypeError("cell must be a Cell instance")
    _validate_periodic_force_context(
        calculator,
        cell,
        kpoints=kpoints,
        occupations=occupations,
        operation="hessian",
    )
    mesh = _normalize_supercell_mesh(supercell)
    step = _finite_real_scalar(step_bohr, label="step_bohr", positive=True)
    do_sym = _strict_bool(symmetrize, label="symmetrize")
    do_asr = _strict_bool(project_acoustic_sum_rule, label="project_acoustic_sum_rule")
    masses = _normalize_masses(cell, masses_dalton)

    nx, ny, nz = mesh
    sc_cell = cell if mesh == (1, 1, 1) else cell.make_supercell(mesh)
    n_prim = len(cell.atoms)
    n_sc = len(sc_cell.atoms)
    pos0 = sc_cell.positions

    raw_fc = np.zeros((n_prim, n_sc, 3, 3), dtype=np.float64)
    backend_name = str(calculator._device_name)
    force_evals = 0

    for kappa in range(n_prim):
        for alpha in range(3):
            disp = np.zeros_like(pos0)
            disp[kappa, alpha] = step
            res_plus = calculator.singlepoint(
                sc_cell.with_positions(pos0 + disp),
                properties=("energy", "forces"),
                kpoints=kpoints,
                occupations=occupations,
            )
            res_minus = calculator.singlepoint(
                sc_cell.with_positions(pos0 - disp),
                properties=("energy", "forces"),
                kpoints=kpoints,
                occupations=occupations,
            )
            force_evals += 2
            if not res_plus.converged or not res_minus.converged:
                raise RuntimeError(
                    "periodic SCF did not converge during force-constant assembly"
                )
            if res_plus.forces is None or res_minus.forces is None:
                raise RuntimeError(
                    "periodic force-constant assembly requires analytic atomic forces"
                )
            backend_name = str(res_plus.executed_backend)
            # Phi(0 kappa alpha, I_sc beta) = -dF_{I_sc, beta} / dR_{0 kappa alpha}
            raw_fc[kappa, :, alpha, :] = -(res_plus.forces - res_minus.forces) / (
                2.0 * step
            )

    # Expand compact (n_prim, n_sc, 3, 3) into full (3*n_sc, 3*n_sc) supercell Hessian
    # by exact periodic translational equivalence: Phi(L1 k1, L2 k2) = Phi(0 k1, (L2-L1) k2).
    full_h = np.zeros((3 * n_sc, 3 * n_sc), dtype=np.float64)
    for i1 in range(nx):
        for j1 in range(ny):
            for k1_cell in range(nz):
                c1 = (i1 * ny + j1) * nz + k1_cell
                for i2 in range(nx):
                    di = (i2 - i1) % nx
                    for j2 in range(ny):
                        dj = (j2 - j1) % ny
                        for k2_cell in range(nz):
                            dk = (k2_cell - k1_cell) % nz
                            c2 = (i2 * ny + j2) * nz + k2_cell
                            dc = (di * ny + dj) * nz + dk
                            for a1 in range(n_prim):
                                row = 3 * (c1 * n_prim + a1)
                                for a2 in range(n_prim):
                                    col = 3 * (c2 * n_prim + a2)
                                    full_h[row : row + 3, col : col + 3] = raw_fc[
                                        a1, dc * n_prim + a2
                                    ]

    raw_sym_err = float(np.max(np.abs(full_h - full_h.T)))
    if do_sym:
        full_h = 0.5 * (full_h + full_h.T)

    # Measure raw acoustic sum-rule residual before projection.
    asr_blocks = np.zeros((n_prim, 3, 3), dtype=np.float64)
    for a1 in range(n_prim):
        for idx_sc in range(n_sc):
            asr_blocks[a1] += full_h[3 * a1 : 3 * a1 + 3, 3 * idx_sc : 3 * idx_sc + 3]
    raw_asr_res = float(np.max(np.abs(asr_blocks)))

    if do_asr:
        # Exact symmetric orthogonal projection P = I - T T^T onto the subspace
        # orthogonal to uniform rigid translations; preserves both H = H^T and
        # supercell lattice translational invariance.
        t_basis = np.zeros((3 * n_sc, 3), dtype=np.float64)
        inv_sqrt_n = 1.0 / math.sqrt(n_sc)
        for atom_idx in range(n_sc):
            for axis in range(3):
                t_basis[3 * atom_idx + axis, axis] = inv_sqrt_n
        th = t_basis.T @ full_h
        ht = full_h @ t_basis
        tht = th @ t_basis
        full_h = full_h - t_basis @ th - ht @ t_basis.T + t_basis @ tht @ t_basis.T
        if do_sym:
            full_h = 0.5 * (full_h + full_h.T)

    final_fc = np.zeros((n_prim, n_sc, 3, 3), dtype=np.float64)
    for a1 in range(n_prim):
        for idx_sc in range(n_sc):
            final_fc[a1, idx_sc] = full_h[
                3 * a1 : 3 * a1 + 3, 3 * idx_sc : 3 * idx_sc + 3
            ]

    ws_vecs = tuple(tuple(row) for row in _build_wigner_seitz_vectors(cell, sc_cell))
    return PeriodicForceConstants(
        primitive_cell=cell,
        supercell=sc_cell,
        supercell_mesh=mesh,
        force_constants=final_fc,
        full_hessian=full_h,
        masses_dalton=masses,
        raw_symmetry_error=raw_sym_err,
        raw_asr_residual=raw_asr_res,
        asr_projected=do_asr,
        step_bohr=step,
        force_evaluations=force_evals,
        periodic_backend=backend_name,
        method=str(calculator._method_name),
        _ws_vectors=ws_vecs,
    )


@dataclass(frozen=True)
class PeriodicCpksHvpResult:
    """Detached periodic CPKS atomic Hessian-vector product ``H @ v``.

    Solves the analytic matrix-free Coupled-Perturbed Kohn-Sham (Sternheimer)
    linear-response equations for the orbital/density response on the CPU host
    (from a converged CPU or CUDA periodic SCF state without re-solving SCF on
    displaced geometries), contracted with fixed-density central directional
    skeleton and Hellmann-Feynman force derivatives. ``direction`` is a
    dimensionless Cartesian atomic direction vector and ``value`` is in
    ``Hartree / Bohr^2`` with shape ``(natoms, 3)`` (scaling linearly to
    ``Hartree / Bohr`` if ``direction`` carries Bohr displacement units).
    ``periodic_backend`` reports ``"cpu"`` for the host response execution.
    """

    direction: np.ndarray
    value: np.ndarray
    iterations: int
    residual: float
    cell_identity: str
    periodic_backend: str
    method: str

    def to_payload(self) -> dict[str, object]:
        """Return a detached, JSON-serializable analytic CPKS HVP record."""
        return {
            "schema": _CPKS_HVP_PAYLOAD_SCHEMA,
            "direction": self.direction.tolist(),
            "value": self.value.tolist(),
            "iterations": self.iterations,
            "residual": self.residual,
            "cell_identity": self.cell_identity,
            "periodic_backend": self.periodic_backend,
            "method": self.method,
        }


@dataclass(frozen=True)
class PeriodicDfptQPointResult:
    """Detached primitive-cell q-point DFPT force-constant and dynamical-matrix result.

    Executed on the CPU host from a converged CPU or CUDA primitive-cell
    periodic RKS state (``periodic_backend == "cpu"``). ``force_constants_q`` is
    the Hermitian cell-origin force-constant matrix
    ``Phi_{k1 alpha, k2 beta}(q) = sum_R Phi(0 k1 alpha, R k2 beta) exp(+i q.R)``
    in ``Hartree / Bohr^2``. ``dynamical_matrix_q`` applies the exact C-type
    atomic phase ``exp(+i q.(r_{k2} - r_{k1})) / sqrt(M_{k1} M_{k2})`` in
    ``Hartree / (Bohr^2 * Dalton)`` so eigenvalues and eigenvectors match
    :meth:`PeriodicForceConstants.dynamical_matrix` at any commensurate ``q``.
    """

    q_fractional: np.ndarray
    force_constants_q: np.ndarray
    dynamical_matrix_q: np.ndarray
    frequencies_cm1: np.ndarray
    frequencies_thz: np.ndarray
    eigenvalues_eh_bohr2_da: np.ndarray
    eigenvectors: np.ndarray
    iterations: int
    max_residual: float
    cell_identity: str
    periodic_backend: str
    method: str
    raw_symmetry_error: float = 0.0

    def to_payload(self) -> dict[str, object]:
        """Return a detached, JSON-serializable primitive-cell DFPT q-point record."""
        return {
            "schema": _DFPT_QPOINT_PAYLOAD_SCHEMA,
            "q_fractional": self.q_fractional.tolist(),
            "force_constants_q_real": self.force_constants_q.real.tolist(),
            "force_constants_q_imag": self.force_constants_q.imag.tolist(),
            "dynamical_matrix_q_real": self.dynamical_matrix_q.real.tolist(),
            "dynamical_matrix_q_imag": self.dynamical_matrix_q.imag.tolist(),
            "frequencies_cm1": self.frequencies_cm1.tolist(),
            "frequencies_thz": self.frequencies_thz.tolist(),
            "eigenvalues_eh_bohr2_da": self.eigenvalues_eh_bohr2_da.tolist(),
            "iterations": self.iterations,
            "max_residual": self.max_residual,
            "raw_symmetry_error": self.raw_symmetry_error,
            "cell_identity": self.cell_identity,
            "periodic_backend": self.periodic_backend,
            "method": self.method,
        }


def cell_origin_fc_to_dynamical_matrix(
    cell: _periodic.Cell,
    force_constants_q: np.ndarray,
    q_fractional: Sequence[float],
    *,
    masses_dalton: Sequence[float] | None = None,
) -> np.ndarray:
    """Convert cell-origin DFPT force constants ``Phi(q)`` to C-type ``D(q)``.

    Multiplies each ``(k1, k2)`` 3x3 block by
    ``exp(+i q_cart . (r_{k2} - r_{k1})) / sqrt(M_{k1} M_{k2})`` and enforces
    exact Hermiticity so ``D(q)`` is in ``Hartree / (Bohr^2 * Dalton)`` and
    directly comparable with :meth:`PeriodicForceConstants.dynamical_matrix`.
    """
    qf = _vector3_tuple(q_fractional, label="q_fractional")
    n_prim = len(cell.atoms)
    n3 = 3 * n_prim
    fc = np.asarray(force_constants_q, dtype=np.complex128)
    if fc.shape != (n3, n3):
        raise ValueError(
            f"force_constants_q must have shape ({n3}, {n3}), got {fc.shape}"
        )
    masses = _normalize_masses(cell, masses_dalton)
    inv_sqrt_m = 1.0 / np.sqrt(masses)
    q_cart = np.asarray(qf, dtype=np.float64) @ cell.reciprocal_lattice
    pos = cell.positions
    dyn = np.zeros((n3, n3), dtype=np.complex128)
    for k1 in range(n_prim):
        for k2 in range(n_prim):
            dr = pos[k2] - pos[k1]
            phase = np.exp(1j * float(np.dot(q_cart, dr)))
            scale = float(inv_sqrt_m[k1] * inv_sqrt_m[k2]) * phase
            dyn[3 * k1 : 3 * k1 + 3, 3 * k2 : 3 * k2 + 3] = (
                scale * fc[3 * k1 : 3 * k1 + 3, 3 * k2 : 3 * k2 + 3]
            )
    return 0.5 * (dyn + dyn.conj().T)
