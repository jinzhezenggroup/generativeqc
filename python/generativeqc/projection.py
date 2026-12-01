"""Metric least-squares transport of occupied HF subspaces between AO bases.

Cross overlaps are rectangular ``S_target,source`` matrices. Projection is an
initial-state proposal: the target solver must rebuild and converge its own
Hamiltonian. No virtual orbitals or correlated amplitudes are transported.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

import numpy as np

# The former 4096-by-4096 envelope at the installed owner's numeric rate.
# Preserve the default capacity without requiring both metrics to be small.
_NUMERIC_BYTES_PER_ENTRY = 256
_DEFAULT_MATRIX_WORKSPACE_BYTES = 12 << 30
_MAX_WORKSPACE_BYTES = (1 << 64) - 1


class ProjectionRejected(ValueError):
    """The source state or target space cannot support a valid occupied proposal."""


@dataclass(frozen=True)
class ProjectionPolicy:
    """Reproducible spectral cutoffs and a worst-direction norm-loss gate.

    Metric eigenvalues at or below ``relative_threshold * largest`` are removed.
    The residual is the largest principal sine between source occupied space
    and its target-metric least-squares image, before reorthonormalization.
    An explicitly supplied policy can also cap the AO count of each metric.
    """

    relative_threshold: float = 1e-10
    validation_tolerance: float = 1e-7
    maximum_residual: float = 0.5
    maximum_ao: int = 4096

    def __post_init__(self) -> None:
        """Validate finite projection thresholds in (0, 1] and a positive AO limit."""
        for name in ("relative_threshold", "validation_tolerance", "maximum_residual"):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} must be finite and in (0,1]")
        if type(self.maximum_ao) is not int or self.maximum_ao < 1:
            raise ValueError("maximum_ao must be a positive integer")


@dataclass(frozen=True)
class ProjectionDiagnostics:
    """Numerical validity of the seed, separate from target SCF convergence."""

    source_metric_rank: int
    target_metric_rank: int
    occupied_rank: int
    minimum_projected_norm_squared: float
    projection_residual: float
    normal_equation_residual: float
    metric_orthogonality_error: float
    electron_trace: float
    metric_idempotency_error: float


@dataclass(frozen=True)
class OccupiedProjection:
    """Detached immutable proposal with its actual metric execution owner.

    ``execution_owner`` is ``native_cpu`` for explicit matrix transport or
    ``native_cpu_system`` for native metric preparation and all-spin transport;
    ``python_compatibility`` identifies explicit old/custom-policy science.
    """

    coefficients: np.ndarray
    density: np.ndarray
    diagnostics: ProjectionDiagnostics
    execution_owner: str = "python_compatibility"


def _immutable(array: typing.Any) -> typing.Any:
    array = np.ascontiguousarray(array, dtype=np.float64)
    return np.frombuffer(array.tobytes(), dtype=np.float64).reshape(array.shape)


def _array(value: typing.Any, shape: typing.Any, name: typing.Any) -> typing.Any:
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise ProjectionRejected(f"{name} requires real orbitals")
    array = np.asarray(raw, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ProjectionRejected(f"{name} has invalid dimensions or nonfinite values")
    return array


def _bounded_metric_array(
    value: typing.Any, name: str, policy: typing.Any
) -> np.ndarray:
    """Check metric dimensions without FP64 conversion or eigensolver work."""
    raw = np.asarray(value)
    if (
        raw.ndim != 2
        or raw.shape[0] != raw.shape[1]
        or not 0 < len(raw) <= policy.maximum_ao
    ):
        raise ProjectionRejected(f"{name} must be a bounded nonempty square AO metric")
    return raw


def _matrix_workspace_bytes(source_ao: int, target_ao: int) -> int:
    """Conservatively quote dense transport without an installed native query."""
    return _NUMERIC_BYTES_PER_ENTRY * (
        source_ao**2 + target_ao**2 + source_ao * target_ao
    )


def _admit_matrix_workspace(
    source_overlap: typing.Any,
    target_overlap: typing.Any,
    policy: typing.Any,
    maximum_host_bytes: int,
) -> tuple[np.ndarray, np.ndarray, typing.Any]:
    """Quote dense numeric work before copying or factoring either metric."""
    if (
        type(maximum_host_bytes) is not int
        or not 0 < maximum_host_bytes <= _MAX_WORKSPACE_BYTES
    ):
        raise ValueError("maximum_host_bytes must be a positive uint64 byte capacity")
    if policy is None:
        # The byte bound itself keeps both AO dimensions below the BLAS index
        # width. Caller-supplied policies still impose their own AO ceiling.
        policy = ProjectionPolicy(maximum_ao=_MAX_WORKSPACE_BYTES)
    source = _bounded_metric_array(source_overlap, "source overlap", policy)
    target = _bounded_metric_array(target_overlap, "target overlap", policy)
    if _matrix_workspace_bytes(len(source), len(target)) > maximum_host_bytes:
        raise MemoryError("basis projection exceeds maximum_host_bytes")
    return source, target, policy


def _metric(value: typing.Any, name: str, policy: typing.Any) -> typing.Any:
    raw = _bounded_metric_array(value, name, policy)
    matrix = _array(raw, raw.shape, name)
    scale = max(float(np.linalg.norm(matrix, ord=2)), np.finfo(float).tiny)
    if np.max(np.abs(matrix - matrix.T)) > policy.validation_tolerance * scale:
        raise ProjectionRejected(f"{name} is not Hermitian")
    matrix = (matrix + matrix.T) / 2
    values, vectors = np.linalg.eigh(matrix)
    if values[-1] <= 0 or values[0] < -policy.validation_tolerance * values[-1]:
        raise ProjectionRejected(f"{name} is not positive semidefinite")
    keep = values > policy.relative_threshold * values[-1]
    return matrix, values[keep], vectors[:, keep]


def project_occupied(
    source_overlap: typing.Any,
    target_overlap: typing.Any,
    cross_overlap: typing.Any,
    source_coefficients: typing.Any,
    *,
    occupation: typing.Any = 2,
    policy: typing.Any = None,
    maximum_host_bytes: int = _DEFAULT_MATRIX_WORKSPACE_BYTES,
) -> typing.Any:
    """Project an occupied subspace with the shared installed CPU transport.

    Coefficients are source-AO by occupied; occupation is 1 for a spin channel
    or 2 for RHF. Output density is gauge invariant and immutable. Projection
    is only a seed: the target must converge its own Hamiltonian. Old libraries,
    custom policies and unbounded metadata retain explicit Python compatibility;
    a selected native/load error never retries scientific work in Python.
    ``maximum_host_bytes`` bounds the dense numeric workspace, not caller arrays
    or allocator overhead. Only an explicit policy imposes an AO ceiling.
    """
    if type(occupation) is not int or occupation not in (1, 2):
        raise ValueError("occupation must be 1 (one spin) or 2 (restricted)")
    from . import _projection_native

    source_overlap, target_overlap, policy = _admit_matrix_workspace(
        source_overlap, target_overlap, policy, maximum_host_bytes
    )
    result = _projection_native.project(
        source_overlap,
        target_overlap,
        cross_overlap,
        source_coefficients,
        occupied=None,
        occupation=occupation,
        policy=policy,
        maximum_bytes=maximum_host_bytes,
    )
    if result is not None:
        return result
    return _project_occupied_python(
        source_overlap,
        target_overlap,
        cross_overlap,
        source_coefficients,
        occupation=occupation,
        policy=policy,
    )


def _project_occupied_python(
    source_overlap: typing.Any,
    target_overlap: typing.Any,
    cross_overlap: typing.Any,
    source_coefficients: typing.Any,
    *,
    occupation: typing.Any = 2,
    policy: typing.Any = None,
) -> typing.Any:
    """Project a real occupied subspace, then orthonormalize in the target metric.

    Coefficients have shape ``(source_AOs, occupied_orbitals)`` and must satisfy
    ``C.T @ S_source @ C = I``. ``occupation=2`` produces an RHF density; use
    separate calls with ``occupation=1`` for UHF alpha/beta subspaces. Input
    rotations/phases change coefficient gauge but preserve the output density.
    Rank loss rejects the entire proposal; missing orbitals are never invented.
    """
    policy = ProjectionPolicy() if policy is None else policy
    if type(occupation) is not int or occupation not in (1, 2):
        raise ValueError("occupation must be 1 (one spin) or 2 (restricted)")
    source, source_values, source_vectors = _metric(
        source_overlap, "source overlap", policy
    )
    target, target_values, target_vectors = _metric(
        target_overlap, "target overlap", policy
    )
    cross = _array(cross_overlap, (len(target), len(source)), "cross overlap")
    raw_coefficients = np.asarray(source_coefficients)
    if raw_coefficients.ndim != 2 or raw_coefficients.shape[0] != len(source):
        raise ProjectionRejected("source occupied coefficients have invalid dimensions")
    occupied = raw_coefficients.shape[1]
    if occupied > min(len(source_values), len(target_values)):
        raise ProjectionRejected(
            "source or target metric has insufficient occupied rank"
        )
    coefficients = _array(
        raw_coefficients, (len(source), occupied), "source coefficients"
    )
    identity = np.eye(occupied)
    if not np.allclose(
        coefficients.T @ source @ coefficients,
        identity,
        atol=policy.validation_tolerance,
        rtol=0,
    ):
        raise ProjectionRejected("source occupied orbitals are not metric orthonormal")
    # Discarded source metric directions cannot carry an arbitrary null-space
    # coefficient that contaminates the rectangular overlap multiplication.
    retained = source_vectors @ (source_vectors.T @ coefficients)
    if np.linalg.norm(coefficients - retained) > policy.validation_tolerance * max(
        1.0, np.linalg.norm(coefficients)
    ):
        raise ProjectionRejected(
            "source occupied orbitals contain discarded metric directions"
        )
    right = cross @ coefficients
    projected = target_vectors @ ((target_vectors.T @ right) / target_values[:, None])
    gram = projected.T @ target @ projected
    norms, rotation = np.linalg.eigh((gram + gram.T) / 2)
    minimum = float(norms[0]) if occupied else 1.0
    if occupied and minimum <= policy.relative_threshold:
        raise ProjectionRejected("occupied projection lost rank in the target basis")
    if occupied and norms[-1] > 1 + policy.validation_tolerance:
        raise ProjectionRejected(
            "cross overlap is inconsistent with normalized source and target metrics"
        )
    residual = float(np.sqrt(max(0.0, 1.0 - minimum)))
    if residual > policy.maximum_residual:
        raise ProjectionRejected(
            f"projection residual {residual:.6g} exceeds {policy.maximum_residual:.6g}"
        )
    orthogonal = projected @ ((rotation / np.sqrt(norms)) @ rotation.T)
    density = occupation * orthogonal @ orthogonal.T
    metric_error = float(np.linalg.norm(orthogonal.T @ target @ orthogonal - identity))
    idempotency = float(
        np.linalg.norm(density @ target @ density - occupation * density)
    )
    trace = float(np.trace(density @ target))
    if (
        metric_error > policy.validation_tolerance * max(1, occupied)
        or abs(trace - occupation * occupied)
        > policy.validation_tolerance * max(1, occupation * occupied)
        or idempotency
        > policy.validation_tolerance * occupation * max(1.0, np.linalg.norm(density))
    ):
        raise ProjectionRejected("target seed failed metric/electron validation")
    diagnostics = ProjectionDiagnostics(
        len(source_values),
        len(target_values),
        occupied,
        minimum,
        residual,
        float(
            np.linalg.norm(target @ projected - right) / max(1.0, np.linalg.norm(right))
        ),
        metric_error,
        trace,
        idempotency,
    )
    return OccupiedProjection(_immutable(orthogonal), _immutable(density), diagnostics)


def project_density(
    source_overlap: typing.Any,
    target_overlap: typing.Any,
    cross_overlap: typing.Any,
    source_density: typing.Any,
    *,
    occupied_orbitals: typing.Any,
    occupation: typing.Any = 2,
    policy: typing.Any = None,
    maximum_host_bytes: int = _DEFAULT_MATRIX_WORKSPACE_BYTES,
) -> typing.Any:
    """Validate a pure HF density and transport its occupied space natively.

    The native owner reconstructs the declared integer-occupied source, rejects
    fractional/discarded components and applies the same transport used for
    occupied columns. Custom/old-protocol compatibility is explicit and never
    used as a retry after a native failure. Target SCF convergence is separate.
    Uses the same dense numeric budget and optional explicit AO ceiling as
    :func:`project_occupied`.
    """
    if type(occupied_orbitals) is not int or occupied_orbitals < 0:
        raise ValueError("occupied_orbitals must be a nonnegative integer")
    if type(occupation) is not int or occupation not in (1, 2):
        raise ValueError("occupation must be 1 or 2")
    from . import _projection_native

    source_overlap, target_overlap, policy = _admit_matrix_workspace(
        source_overlap, target_overlap, policy, maximum_host_bytes
    )
    result = _projection_native.project(
        source_overlap,
        target_overlap,
        cross_overlap,
        source_density,
        occupied=occupied_orbitals,
        occupation=occupation,
        policy=policy,
        maximum_bytes=maximum_host_bytes,
    )
    if result is not None:
        return result
    return _project_density_python(
        source_overlap,
        target_overlap,
        cross_overlap,
        source_density,
        occupied_orbitals=occupied_orbitals,
        occupation=occupation,
        policy=policy,
    )


def _project_density_python(
    source_overlap: typing.Any,
    target_overlap: typing.Any,
    cross_overlap: typing.Any,
    source_density: typing.Any,
    *,
    occupied_orbitals: typing.Any,
    occupation: typing.Any = 2,
    policy: typing.Any = None,
) -> typing.Any:
    """Reconstruct a pure HF occupied space from a validated AO density, then project.

    Diagonalize ``S_source**(1/2) D S_source**(1/2)`` in the retained metric
    space. Its eigenvalues must be the declared 0/1 or 0/2 occupations. Mixed,
    fractional, wrong-electron and non-idempotent source states are rejected.
    No canonical/virtual orbital completion or source Fock is needed.
    """
    policy = ProjectionPolicy() if policy is None else policy
    if type(occupied_orbitals) is not int or occupied_orbitals < 0:
        raise ValueError("occupied_orbitals must be a nonnegative integer")
    if type(occupation) is not int or occupation not in (1, 2):
        raise ValueError("occupation must be 1 or 2")
    metric, values, vectors = _metric(source_overlap, "source overlap", policy)
    density = _array(source_density, metric.shape, "source density")
    if not np.allclose(density, density.T, atol=policy.validation_tolerance, rtol=0):
        raise ProjectionRejected("source density is not Hermitian")
    if occupied_orbitals > len(values):
        raise ProjectionRejected("source metric has insufficient occupied rank")
    rooted = vectors * np.sqrt(values)
    orthogonal_density = rooted.T @ density @ rooted
    populations, orbitals = np.linalg.eigh(
        (orthogonal_density + orthogonal_density.T) / 2
    )
    expected = np.zeros(len(values))
    if occupied_orbitals:
        expected[-occupied_orbitals:] = occupation
    if not np.allclose(populations, expected, atol=policy.validation_tolerance, rtol=0):
        raise ProjectionRejected(
            "source density has inconsistent electron count or fractional occupations"
        )
    selected = orbitals[:, len(values) - occupied_orbitals :]
    coefficients = (vectors / np.sqrt(values)) @ selected
    reconstructed = occupation * coefficients @ coefficients.T
    if not np.allclose(
        reconstructed,
        density,
        atol=policy.validation_tolerance,
        rtol=policy.validation_tolerance,
    ):
        raise ProjectionRejected(
            "source density contains unsupported discarded metric components"
        )
    return _project_occupied_python(
        metric,
        target_overlap,
        cross_overlap,
        coefficients,
        occupation=occupation,
        policy=policy,
    )
