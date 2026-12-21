"""Stable public API records shared by the single-point and batch facades.

The execution facades deliberately import these records instead of defining
their own copies.  Keeping the records in a dependency-light module lets
model-resolution and result-translation tests run without loading the native
library or constructing an execution context.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass, field

from .elements import atomic_number as element_number

if typing.TYPE_CHECKING:
    import numpy as np

    from ._electronic_properties import ElectronicDensity
    from .accuracy import AccuracyAssessment
    from .ks_diagnostics import KsDiagnostic, KsTransportDiagnostic
    from .orbital_stability import StabilityReport
    from .periodic import PeriodicCapabilities, PeriodicMetadata
    from .precision_policy import PrecisionValidation


@dataclass(frozen=True)
class Atom:
    """Validated nucleus data in Bohr coordinates."""

    atomic_number: int
    position: tuple[float, float, float]

    def __post_init__(self) -> None:
        """Own finite coordinates and validate nuclei independently of basis data."""
        z = element_number(self.atomic_number)
        xyz = tuple(float(v) for v in self.position)
        if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
            raise ValueError("atom coordinates must be three finite Bohr values")
        object.__setattr__(self, "atomic_number", z)
        object.__setattr__(self, "position", xyz)

    @classmethod
    def from_value(cls, value: Atom | tuple[str | int, typing.Sequence[float]]) -> Atom:
        """Normalize the public ``(element, position)`` tuple form."""
        if isinstance(value, cls):
            return value
        element, position = value
        atomic_number = element_number(element)
        xyz = tuple(float(component) for component in position)
        if len(xyz) != 3:
            raise ValueError("atom coordinates must have three components")
        return cls(atomic_number, xyz)  # type: ignore[arg-type]


@dataclass(frozen=True)
class Primitive:
    "One Gaussian primitive with exponent and contraction coefficient."

    exponent: float
    coefficient: float


@dataclass(frozen=True)
class Shell:
    "A basis shell assigned to a zero-based atom index and angular momentum."

    atom_index: int
    angular_momentum: int
    primitives: tuple[Primitive, ...]


def _scaled_frobenius_norm(arr: typing.Any) -> float:
    """Compute an overflow/underflow-safe Frobenius norm for a finite real array."""
    import numpy as np

    if arr.size == 0:
        return 0.0
    scale = float(np.max(np.abs(arr)))
    if scale == 0.0:
        return 0.0
    return scale * float(np.linalg.norm(arr / scale))


@dataclass(frozen=True)
class CcSinglesDiagnostic:
    """Documented singles-amplitude T1 diagnostic for a converged CC solve.

    Reports the derived Lee-Taylor / spin-orbital ``t1_diagnostic``, the raw
    singles Frobenius norm ``t1_norm``, and the active correlated electron count
    ``correlated_electrons`` so downstream consumers can audit normalization
    directly.

    Conventions:

    - Restricted (``normalization == "restricted_spatial"``):
      ``correlated_electrons = 2 * n_occ_act`` (excluding frozen-core
      orbitals), ``t1_norm = ||t1||_F`` in spatial orbitals,
      ``t1_diagnostic = t1_norm / sqrt(correlated_electrons)``, and
      ``t1_alpha_norm = t1_beta_norm = None``.
    - Unrestricted (``normalization == "unrestricted_spin_orbital"``):
      ``correlated_electrons = n_alpha_act + n_beta_act`` (including singly
      occupied active electrons and excluding frozen-core orbitals),
      ``t1_alpha_norm = ||t1_alpha||_F``, ``t1_beta_norm = ||t1_beta||_F``,
      ``t1_norm = hypot(t1_alpha_norm, t1_beta_norm)`` in spin orbitals, and
      ``t1_diagnostic = t1_norm / sqrt(2 * correlated_electrons)``.

    In the symmetry-preserving closed-shell singlet limit
    (``n_alpha_act == n_beta_act`` and ``t1_alpha == t1_beta``), the
    unrestricted formula matches the restricted ``t1_diagnostic`` identically.
    Non-converged CC calculations, MP2/UMP2, and zero active correlated
    electrons never publish this record. See :ref:`python-results-values` and
    :ref:`python-results-ownership`.
    """

    t1_diagnostic: float
    t1_norm: float
    correlated_electrons: int
    normalization: str
    t1_alpha_norm: float | None = None
    t1_beta_norm: float | None = None

    @classmethod
    def from_restricted_amplitudes(cls, t1: typing.Any) -> CcSinglesDiagnostic:
        """Compute the restricted spatial-orbital T1 diagnostic from ``t1``.

        ``t1`` must be a finite real 2D array of shape ``(n_occ_act, n_vir)``
        with ``n_occ_act > 0`` (active correlated spatial occupied orbitals,
        excluding frozen core). Raises ``ValueError`` for non-2D, complex,
        non-finite, or zero-occupied inputs. Returns a fresh detached record.
        """
        import numpy as np

        arr = np.asarray(t1)
        if np.iscomplexobj(arr):
            raise ValueError("t1 amplitudes must be real-valued")
        arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError("restricted t1 must be a 2D (n_occ_act, n_vir) array")
        n_occ_act = int(arr.shape[0])
        if n_occ_act <= 0:
            raise ValueError(
                "restricted T1 diagnostic requires at least one active occupied orbital"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("t1 amplitudes must be finite")
        n_corr = 2 * n_occ_act
        t1_norm = _scaled_frobenius_norm(arr)
        t1_diag = t1_norm / math.sqrt(n_corr)
        if not (math.isfinite(t1_norm) and math.isfinite(t1_diag)):
            raise ValueError("computed T1 diagnostic is not finite")
        return cls(
            t1_diagnostic=t1_diag,
            t1_norm=t1_norm,
            correlated_electrons=n_corr,
            normalization="restricted_spatial",
            t1_alpha_norm=None,
            t1_beta_norm=None,
        )

    @classmethod
    def from_unrestricted_amplitudes(
        cls, t1_alpha: typing.Any, t1_beta: typing.Any
    ) -> CcSinglesDiagnostic:
        """Compute the unrestricted spin-orbital T1 diagnostic from ``(t1_alpha, t1_beta)``.

        Each spin block must be a finite real 2D array of shape
        ``(n_spin_act, n_vir_spin)`` excluding frozen-core orbitals, with total
        active correlated electrons ``N_corr = n_alpha_act + n_beta_act > 0``.
        Raises ``ValueError`` for non-2D, complex, non-finite, or zero-electron
        inputs. Returns a fresh detached record.
        """
        import numpy as np

        arr_a = np.asarray(t1_alpha)
        arr_b = np.asarray(t1_beta)
        if np.iscomplexobj(arr_a) or np.iscomplexobj(arr_b):
            raise ValueError("unrestricted t1 amplitudes must be real-valued")
        arr_a = np.asarray(arr_a, dtype=np.float64)
        arr_b = np.asarray(arr_b, dtype=np.float64)
        if arr_a.ndim != 2 or arr_b.ndim != 2:
            raise ValueError(
                "unrestricted t1_alpha and t1_beta must be 2D (n_occ_act, n_vir) arrays"
            )
        n_corr = int(arr_a.shape[0]) + int(arr_b.shape[0])
        if n_corr <= 0:
            raise ValueError(
                "unrestricted T1 diagnostic requires at least one active correlated electron"
            )
        if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
            raise ValueError("unrestricted t1 amplitudes must be finite")
        alpha_norm = _scaled_frobenius_norm(arr_a)
        beta_norm = _scaled_frobenius_norm(arr_b)
        t1_norm = math.hypot(alpha_norm, beta_norm)
        t1_diag = t1_norm / math.sqrt(2.0 * n_corr)
        if not (
            math.isfinite(alpha_norm)
            and math.isfinite(beta_norm)
            and math.isfinite(t1_norm)
            and math.isfinite(t1_diag)
        ):
            raise ValueError("computed unrestricted T1 diagnostic is not finite")
        return cls(
            t1_diagnostic=t1_diag,
            t1_norm=t1_norm,
            correlated_electrons=n_corr,
            normalization="unrestricted_spin_orbital",
            t1_alpha_norm=alpha_norm,
            t1_beta_norm=beta_norm,
        )

    def to_payload(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary of this singles diagnostic."""
        return {
            "t1_diagnostic": self.t1_diagnostic,
            "t1_norm": self.t1_norm,
            "correlated_electrons": self.correlated_electrons,
            "normalization": self.normalization,
            "t1_alpha_norm": self.t1_alpha_norm,
            "t1_beta_norm": self.t1_beta_norm,
        }


@dataclass(frozen=True)
class CorrelationResult:
    """Canonical post-HF components and completed phase diagnostics.

    Energy components and denominators use Hartree; byte/count fields and
    millisecond timings follow their names. Converged coupled-cluster results
    also populate ``t1_diagnostic``, ``t1_norm``, ``correlated_electrons``,
    ``t1_normalization``, optional unrestricted ``t1_alpha_norm`` /
    ``t1_beta_norm``, and the structured ``singles_diagnostic`` record; these
    remain ``None`` for MP2/UMP2 and non-converged CC calculations. These are
    completed-phase observations, not a separate accuracy certificate. See
    :ref:`python-results-values` and :ref:`python-results-ownership`."""

    reference_energy: float
    opposite_spin_energy: float
    same_spin_energy: float
    minimum_absolute_denominator: float
    reference_residual: float
    numeric_capacity_bytes: int
    energy_tile_count: int
    mo_host_staging: bool
    correlation_owned_device_bytes: int
    correlation_provider_retained_bytes: int
    mo_transfer_bytes: int
    host_to_device_ms: float
    device_to_host_ms: float
    transform_library_ms: float
    tensor_kernel_ms: float
    equation_hash: str
    response_iterations: int
    response_restarts: int
    response_absolute_residual: float
    response_relative_residual: float
    response_workspace_bytes: int
    derivative_workspace_bytes: int
    planned_endpoint_peak_bytes: int
    measured_endpoint_peak_bytes: int
    force_provenance_flags: int
    response_operator_hash: str
    measured_response_workspace_peak_bytes: int
    response_workspace_allocation_count: int
    ccsd_iterations: int
    ccsd_diis_restarts: int
    ccsd_correlation_energy: float
    ccsd_energy_change: float
    ccsd_singles_residual_max: float
    ccsd_doubles_residual_max: float
    ccsd_replay_singles_residual_max: float
    ccsd_replay_doubles_residual_max: float
    ccsd_setup_h2d_bytes: int
    ccsd_scalar_d2h_bytes: int
    ccsd_amplitude_d2h_bytes: int
    ccsd_synchronizations: int
    ccsd_replay_equation_hash: str
    ccsd_t_triples_energy: float
    ccsd_t_virtual_triples: int
    ccsd_t_workspace_bytes: int
    ccsd_t_equation_hash: str
    reference_execution_plan_reused: bool
    reference_execution_plan_owned_device_bytes: int
    t1_diagnostic: float | None = None
    t1_norm: float | None = None
    correlated_electrons: int | None = None
    t1_alpha_norm: float | None = None
    t1_beta_norm: float | None = None
    t1_normalization: str | None = None
    singles_diagnostic: CcSinglesDiagnostic | None = None


@dataclass(frozen=True)
class CcPerformanceResult:
    """Native CC phase/work and executed FP32 auxiliary-warmup telemetry.

    Optional FP32 fields are unavailable on older libraries and batch owners;
    a requested policy alone never supplies executed counters.
    """

    reference_seconds: float
    problem_seconds: float
    provider_seconds: float
    source_seconds: float
    solver_seconds: float
    iteration_seconds: float
    replay_seconds: float
    update_seconds: float
    diis_seconds: float
    triples_seconds: float
    source_scans: int
    source_reads: int
    source_values: int
    transform_fmas: int
    transform_stages: int
    mo_blocks: int
    cuda_transform_calls: int
    cuda_batch_calls: int
    iteration_graph_calls: int
    replay_graph_calls: int
    update_calls: int
    generated_error_checks: int
    diis_gram_calls: int
    diis_coefficient_calls: int
    diis_combine_calls: int
    ccsd_fp32_requested: bool | None = None
    ccsd_fp32_executed: bool | None = None
    ccsd_fp32_refused: bool | None = None
    ccsd_fp32_evaluations: int | None = None
    ccsd_fp32_gemm_calls: int | None = None
    ccsd_fp32_cast_elements: int | None = None
    # DF force endpoints only. None means unavailable, including energy-only
    # calls; zero means measured zero. Phase times include their nested work.
    lambda_seconds: float | None = None
    source_response_seconds: float | None = None
    orbital_seconds: float | None = None
    lambda_fp32_requested: bool | None = None
    lambda_fp32_executed: bool | None = None
    lambda_fp32_refused: bool | None = None
    lambda_fp32_iterations: int | None = None
    lambda_fp64_iterations: int | None = None
    lambda_fp32_actions: int | None = None
    lambda_fp64_actions: int | None = None
    lambda_fp32_gemm_calls: int | None = None
    lambda_fp32_cast_elements: int | None = None
    lambda_auxiliary_batch_size: int | None = None
    lambda_numeric_capacity_bytes: int | None = None
    lambda_owned_device_bytes: int | None = None


@dataclass(frozen=True)
class Result:
    """Single-system output with separate convergence and stationarity measures.

    Energy is Hartree and optional ``forces`` has shape ``(natoms, 3)`` in
    Hartree/Bohr, with force equal to minus the nuclear energy gradient.
    Single-point failures raise instead of returning this record. Published
    arrays outlive the native calculation; frozen fields do not recursively
    freeze contained arrays or mappings. ``precision_validation`` holds the
    optional strict-endpoint or application-budget report from ``PrecisionCalculator``; ordinary
    calculations leave it unset. See :ref:`python-results-values`
    and :ref:`python-results-ownership`.

    Opt-in electronic outputs are ``dipole`` (xyz e*Bohr at the coordinate
    origin), ``charges`` (Mulliken atomic partial charges), ``lowdin_charges``
    (Lowdin atomic partial charges), and ``density`` (detached total/spin AO
    density with real-space sampling). Charge units are elementary charge;
    each partition sums to the molecular charge. Unrequested fields are None.
    These are mean-field, not correlated/relaxed response densities.

    ``spin_squared`` reports the mean-field spin-squared expectation value
    ``<S^2>`` (dimensionless, ``hbar = 1``) for converged HF/KS calculations:
    exact ``0.0`` for restricted closed-shell RHF/RKS, and
    ``S_z (S_z + 1) + N_beta - Tr(D_a S D_b S)`` for unrestricted UHF/UKS.
    It is ``None`` for unconverged/failed calculations or methods where
    mean-field ``<S^2>`` is not defined.

    Optional ``stress`` (shape ``(3, 3)`` in Hartree/Bohr^3, Cauchy stress
    ``sigma = (1 / V) * dE / d_eps``) and ``periodic`` (``PeriodicMetadata``)
    are reserved for admitted periodic calculations and remain ``None`` for
    finite molecular calculations."""

    energy: float
    forces: np.ndarray | None
    converged: bool
    iterations: int
    energy_change: float
    density_rms: float
    executed_backend: str
    basis_metadata: dict = field(default_factory=dict)
    accuracy: AccuracyAssessment | None = None
    resource_diagnostics: dict | None = None
    precision: dict | None = None
    incremental_direct_jk: dict | None = None
    correlation: CorrelationResult | None = None
    cc_performance: CcPerformanceResult | None = None
    physical_residual_rms: float | None = None
    ks_diagnostic: KsDiagnostic | None = None
    ks_transport_diagnostic: KsTransportDiagnostic | None = None
    exchange_provider: str | None = None
    dispersion: object | None = None
    initial_guess: dict | None = None
    precision_validation: PrecisionValidation | None = None
    dipole: np.ndarray | None = None
    charges: np.ndarray | None = None
    lowdin_charges: np.ndarray | None = None
    density: ElectronicDensity | None = None
    fock_builds: int | None = None
    stability: StabilityReport | None = None
    spin_squared: float | None = None
    stress: np.ndarray | None = None
    periodic: PeriodicMetadata | None = None

    @property
    def dipole_debye(self) -> np.ndarray | None:
        """Return a fresh xyz dipole in Debye, or None when not requested.

        ``dipole`` itself is in e*Bohr, referenced to the coordinate origin;
        charged systems therefore have origin-dependent dipoles.
        """
        from ._electronic_properties import AU_TO_DEBYE

        return None if self.dipole is None else self.dipole * AU_TO_DEBYE


def _default_periodic_capabilities() -> PeriodicCapabilities:
    """Return the default fail-closed periodic capability record."""
    from .periodic import PeriodicCapabilities

    return PeriodicCapabilities()


@dataclass(frozen=True)
class MethodCapabilities:
    """Executable properties exposed by one public capability boundary.

    ``method_capabilities()`` reports the backend-neutral registry view.
    ``Calculator.capabilities`` and ``PreparedBatch.capabilities`` may refine
    that view after backend, basis, and composed endpoint admission are known.
    ``periodic`` reports explicit endpoint-specific periodic boundary-condition
    capabilities and defaults to ``supported=False`` until a periodic endpoint
    is independently qualified and admitted.
    """

    method: str
    family: str
    available: bool
    supports_batch: bool
    supported_properties: frozenset[str]
    supported_second_order: frozenset[str] = field(default_factory=frozenset)
    second_order_backend: str | None = None
    second_order_options: frozenset[str] = field(default_factory=frozenset)
    periodic: PeriodicCapabilities = field(
        default_factory=_default_periodic_capabilities
    )


__all__ = [
    "Atom",
    "CcPerformanceResult",
    "CcSinglesDiagnostic",
    "CorrelationResult",
    "MethodCapabilities",
    "Primitive",
    "Result",
    "Shell",
]
