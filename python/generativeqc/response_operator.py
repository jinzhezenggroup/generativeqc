"""Installed matrix-free RHF/CPKS orbital-response operators.

The equations, operator identities, resource contract and transpose semantics
are production-owned here. Repository tools retain compatibility re-exports.
"""

from __future__ import annotations

import math
import numbers
import time
import typing

import numpy as np

from generativeqc.profiles import canonical_hash

from .response_problem import (
    ResponseProblem,
    ResponseUnsupported,
    RotationLayout,
)

__all__ = [
    "CPKSResponseOperator",
    "DenseMatrixResponseOperator",
    "RHFResponseOperator",
    "cpks_operator_identity",
    "rhf_operator_identity",
    "validate_rotation_layout",
]


def rhf_operator_identity(backend: typing.Any) -> typing.Any:
    """Stable operator key for one RHF J/K backend."""
    return canonical_hash(
        {
            "method": "rhf",
            "backend": backend.identity,
            "exchange_fraction": 0.5,
            "parameterization": "density-response-symmetric-ov",
        }
    )


def _checked_cpks_exact_exchange_fraction(fraction: typing.Any) -> float:
    """Check the physical full-range-exchange fraction before response binding."""
    if isinstance(fraction, bool) or not isinstance(fraction, numbers.Real):
        raise TypeError("CPKS exact-exchange fraction must be a real scalar")
    value = float(fraction)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("CPKS exact-exchange fraction must be finite and in [0, 1]")
    return value


def _require_cpks_exchange_provider(backend: typing.Any, fraction: float) -> None:
    """Never admit a hybrid using a semilocal J-only response backend."""
    if fraction and getattr(backend, "supports_full_range_exchange", False) is not True:
        raise ResponseUnsupported(
            "hybrid CPKS requires an explicitly qualified full-range K provider"
        )


def cpks_operator_identity(
    backend: typing.Any,
    xc_kernel: typing.Any,
    *,
    exact_exchange_fraction: typing.Any = 0.0,
) -> typing.Any:
    """Bind both the live J/K/XC owner and physical hybrid mixing coefficient."""
    fraction = _checked_cpks_exact_exchange_fraction(exact_exchange_fraction)
    _require_cpks_exchange_provider(backend, fraction)
    return canonical_hash(
        {
            "method": "cpks",
            "backend": backend.identity,
            "xc_kernel": xc_kernel.identity,
            # Restricted D is spin-summed: Fock K action has coefficient -a/2.
            # The semilocal a=0 identity remains byte-for-byte unchanged.
            "exchange_fraction": 0.5 * fraction,
            "parameterization": "density-response-symmetric-ov",
        }
    )


class _BaseResponseOperator:
    """Shared validation/statistics for density-response operators."""

    def __init__(self, problem: ResponseProblem, backend: typing.Any) -> None:
        if not isinstance(problem, ResponseProblem):
            raise TypeError("expected ResponseProblem")
        self.problem = problem
        self.backend = backend
        validate = getattr(backend, "validate_reference", None)
        if validate is not None:
            validate(problem.reference)
        self.nbf = problem.reference.nmo
        self.dimension = problem.dimension
        self.statistics = {
            "actions": 0,
            "transpose_actions": 0,
            "seconds": 0.0,
            "backend_seconds": 0.0,
            "peak_workspace_bytes": 0,
        }

    @property
    def identity(self) -> typing.Any:
        return self.problem.operator_identity

    @property
    def host_workspace_bytes(self) -> typing.Any:
        """Conservative logical host buffers simultaneously owned by one action."""
        backend = getattr(self.backend, "host_workspace_bytes", None)
        if type(backend) is not int or backend < 0:
            raise ValueError("response backend must declare host_workspace_bytes")
        kernel = getattr(self, "xc_kernel", None)
        kernel_bytes = 0
        if kernel is not None:
            kernel_bytes = getattr(kernel, "host_workspace_bytes", None)
            if type(kernel_bytes) is not int or kernel_bytes < 0:
                raise ValueError(
                    "XC response kernel must declare host_workspace_bytes before "
                    "implicit response binding"
                )
        # Covers response vectors plus AO/MO density/Fock transform buffers. Opaque
        # BLAS/Python allocator storage and borrowed provider/source storage remain
        # outside this logical contract and are documented separately.
        return (
            backend + kernel_bytes + (7 * self.nbf * self.nbf + 3 * self.dimension) * 8
        )

    @property
    def device_workspace_bytes(self) -> typing.Any:
        """Retained/peak device bytes declared by the selected response provider."""
        value = getattr(self.backend, "device_workspace_bytes", None)
        if type(value) is not int or value < 0:
            raise ValueError("response backend must declare device_workspace_bytes")
        return value

    @property
    def resource_identity(self) -> typing.Any:
        return canonical_hash(
            {
                "problem": self.problem.identity,
                "operator": self.identity,
                "backend": self.backend.identity,
                "host_workspace_bytes": self.host_workspace_bytes,
                "device_workspace_bytes": self.device_workspace_bytes,
                "scope": "logical-response-action-v1",
            }
        )

    def _record(self, started: typing.Any, backend_started: typing.Any) -> None:
        self.statistics["actions"] += 1
        self.statistics["seconds"] += time.perf_counter() - started
        self.statistics["backend_seconds"] += time.perf_counter() - backend_started
        workspace = (
            3 * self.nbf * self.nbf * 8
            + 2 * self.dimension * 8
            + getattr(self.backend, "statistics", {}).get("peak_bytes", 0)
        )
        self.statistics["peak_workspace_bytes"] = max(
            self.statistics["peak_workspace_bytes"], workspace
        )

    def _delta_density_ao(self, vector: typing.Any) -> typing.Any:
        x = self.problem.layout.validate_vector(vector)
        delta_mo = self.problem.layout.density_matrix(x)
        c = self.problem.reference.coefficients
        return x, c @ delta_mo @ c.T

    def induced_fock(
        self, delta_density: typing.Any, *, transpose: typing.Any = False
    ) -> typing.Any:
        """Apply the method-specific first-order Fock map to an AO density direction.

        This is the common closed-shell response boundary used by orbital-response
        and nuclear-perturbation consumers. RHF contributes J-1/2 K; semilocal
        CPKS contributes J plus the XC feature-Hessian action. Future hybrid
        operators extend this method rather than teaching Hessian code method algebra.
        """
        delta_ao = np.asarray(delta_density)
        if np.iscomplexobj(delta_ao):
            raise ValueError("density response must be real")
        delta_ao = np.asarray(delta_ao, dtype=np.float64)
        if delta_ao.shape != (self.nbf, self.nbf) or not np.isfinite(delta_ao).all():
            raise ValueError(
                f"density response must be a finite ({self.nbf}, {self.nbf}) AO matrix"
            )
        if not np.allclose(delta_ao, delta_ao.T, atol=2e-10, rtol=2e-12):
            raise ValueError("density response must be symmetric")
        coulomb, exchange = self.backend.coulomb_exchange(delta_ao)
        xc = self._xc_response(delta_ao, transpose=transpose)
        response = coulomb - self.exchange_fraction * exchange + xc
        if not np.isfinite(response).all():
            raise FloatingPointError("nonfinite induced Fock response")
        return response

    def _base_action(
        self, vector: typing.Any, *, transpose: typing.Any = False
    ) -> typing.Any:
        started = time.perf_counter()
        x, delta_ao = self._delta_density_ao(vector)
        backend_started = time.perf_counter()
        response_ao = self.induced_fock(delta_ao, transpose=transpose)
        response_mo = (
            self.problem.reference.coefficients.T
            @ response_ao
            @ self.problem.reference.coefficients
        )
        nocc = self.problem.layout.nocc
        nvirt = self.problem.layout.nvirt
        occupied = self.problem.layout.occupied
        virtual = self.problem.layout.virtual
        x_ia = x.reshape(nocc, nvirt)
        eps = self.problem.reference.orbital_energies
        response = (
            eps[list(virtual)][None, :] - eps[list(occupied)][:, None]
        ) * x_ia + response_mo[np.ix_(virtual, occupied)].T
        self._record(started, backend_started)
        if transpose:
            self.statistics["transpose_actions"] += 1
        return self.problem.layout.validate_vector(response.reshape(-1))

    def _xc_response(
        self, delta_ao: typing.Any, *, transpose: typing.Any = False
    ) -> typing.Any:
        """Semilocal XC response; RHF has none."""
        del delta_ao, transpose
        return 0.0

    def apply(self, vector: typing.Any) -> typing.Any:
        """Apply the Jacobian action to one response vector."""
        return self._base_action(vector)

    def apply_transpose(self, vector: typing.Any) -> typing.Any:
        """Apply the transpose action under the Euclidean response metric.

        The real closed-shell RHF/CPKS Jacobian is symmetric for the canonical
        nonredundant parameterization.  The explicit entry point keeps the
        contract testable and leaves room for future nonsymmetric backends.
        """
        return self._base_action(vector, transpose=True)

    def apply_many(self, matrix: typing.Any) -> typing.Any:
        """Apply the operator to every column while sharing operator state."""
        values = self.problem.validate_rhs(matrix)
        return np.column_stack(
            [self.apply(values[:, column]) for column in range(values.shape[1])]
        )

    def dot_identity(self, left: typing.Any, right: typing.Any) -> typing.Any:
        """Return the JVP/VJP dot-product identity error."""
        left = self.problem.layout.validate_vector(left)
        right = self.problem.layout.validate_vector(right)
        lhs = float(np.dot(left, self.apply(right)))
        rhs = float(np.dot(self.apply_transpose(left), right))
        scale = max(1.0, abs(lhs), abs(rhs))
        return abs(lhs - rhs) / scale

    def to_dense(
        self,
        *,
        maximum_actions: int = 4096,
        maximum_numeric_bytes: int = (128 << 20) + (64 << 10),
    ) -> typing.Any:
        """Export the diagnostic Jacobian, one operator application per column.

        The two limits bound operator calls and FP64 export panels, not the
        work or scratch within an operator call. Normal solves stay matrix-free.
        """
        if type(maximum_actions) is not int or maximum_actions < 0:
            raise ValueError("maximum_actions must be a nonnegative integer")
        if type(maximum_numeric_bytes) is not int or maximum_numeric_bytes < 0:
            raise ValueError("maximum_numeric_bytes must be a nonnegative integer")
        dimension = self.dimension
        if dimension > maximum_actions:
            raise ValueError("dense response materialization exceeds maximum_actions")
        # The dense output, input basis vector and transient result column.
        if 8 * dimension * (dimension + 2) > maximum_numeric_bytes:
            raise MemoryError(
                "dense response materialization exceeds maximum_numeric_bytes"
            )
        result = np.empty((dimension, dimension))
        # Only the current column is nonzero; reuse one input vector rather
        # than allocating a fresh full-length array for every oracle action.
        basis = np.zeros(dimension)
        for column in range(dimension):
            basis.fill(0.0)
            basis[column] = 1.0
            result[:, column] = self.apply(basis)
        return result


class RHFResponseOperator(_BaseResponseOperator):
    """Matrix-free closed-shell RHF orbital-response Jacobian.

    The action follows the canonical nonredundant occupied-virtual
    parameterization documented in :class:`RotationLayout`.  It is explicitly
    symmetric for real RHF and exposes both JVP and VJP entry points.
    """

    exchange_fraction = 0.5

    def __init__(self, problem: typing.Any, backend: typing.Any) -> None:
        """Bind an RHF response problem to its matching integral backend."""
        super().__init__(problem, backend)
        if problem.method != "rhf":
            raise ResponseUnsupported("RHFResponseOperator requires an RHF problem")
        expected = rhf_operator_identity(backend)
        if problem.operator_identity != expected:
            raise ValueError("problem operator_identity does not match its RHF backend")

    @classmethod
    def build_problem(
        cls,
        reference: typing.Any,
        backend: typing.Any,
        *,
        rhs_layout: typing.Any = "ov-response-vector",
        perturbation_labels: typing.Any = (),
    ) -> typing.Any:
        """Create the exact problem snapshot used by this operator."""
        return ResponseProblem.from_reference(
            reference,
            method="rhf",
            operator_identity=rhf_operator_identity(backend),
            rhs_layout=rhs_layout,
            perturbation_labels=perturbation_labels,
        )


class CPKSResponseOperator(_BaseResponseOperator):
    """Matrix-free closed-shell J/K/XC response with explicit exchange admission.

    The XC kernel must match the converged KS reference. Nonzero full-range
    exchange is admitted only with a provider explicitly declaring raw exact K;
    this algebra contract alone does not qualify a native hybrid Hessian.
    """

    exchange_fraction = 0.0

    def __init__(
        self,
        problem: typing.Any,
        backend: typing.Any,
        xc_kernel: typing.Any,
        *,
        exact_exchange_fraction: typing.Any = 0.0,
    ) -> None:
        """Bind a CPKS problem and the coefficient of its exact K response."""
        fraction = _checked_cpks_exact_exchange_fraction(exact_exchange_fraction)
        _require_cpks_exchange_provider(backend, fraction)
        super().__init__(problem, backend)
        if problem.method != "cpks":
            raise ResponseUnsupported("CPKSResponseOperator requires a CPKS problem")
        if problem.reference.algorithm != "KS":
            raise ResponseUnsupported("CPKS requires a converged KS reference")
        validate = getattr(xc_kernel, "validate_reference", None)
        if validate is not None:
            validate(problem.reference)
        else:
            for name in ("grid_identity", "functional_identity"):
                if getattr(xc_kernel, name, None) != getattr(
                    problem.reference, name, None
                ):
                    raise ValueError(f"XC kernel/reference {name} mismatch")
            if (
                getattr(xc_kernel, "basis_identity", None)
                != problem.reference.basis_hash
            ):
                raise ValueError("XC kernel/reference basis_identity mismatch")
        self.xc_kernel = xc_kernel
        self.exact_exchange_fraction = fraction
        self.exchange_fraction = 0.5 * fraction
        expected = cpks_operator_identity(
            backend, xc_kernel, exact_exchange_fraction=fraction
        )
        if problem.operator_identity != expected:
            raise ValueError(
                "problem operator_identity does not match its CPKS backend/kernel"
            )

    @classmethod
    def build_problem(
        cls,
        reference: typing.Any,
        backend: typing.Any,
        xc_kernel: typing.Any,
        *,
        rhs_layout: typing.Any = "ov-response-vector",
        perturbation_labels: typing.Any = (),
        exact_exchange_fraction: typing.Any = 0.0,
    ) -> typing.Any:
        """Create a method-bound CPKS problem with no implicit exchange fallback."""
        return ResponseProblem.from_reference(
            reference,
            method="cpks",
            operator_identity=cpks_operator_identity(
                backend, xc_kernel, exact_exchange_fraction=exact_exchange_fraction
            ),
            rhs_layout=rhs_layout,
            perturbation_labels=perturbation_labels,
        )

    def induced_fock(
        self, delta_density: typing.Any, *, transpose: typing.Any = False
    ) -> typing.Any:
        """Reject loss of the declared full-range K capability during a solve."""
        _require_cpks_exchange_provider(self.backend, self.exact_exchange_fraction)
        return super().induced_fock(delta_density, transpose=transpose)

    def _xc_response(
        self, delta_ao: typing.Any, *, transpose: typing.Any = False
    ) -> typing.Any:
        if transpose:
            return self.xc_kernel.apply_transpose(delta_ao)
        return self.xc_kernel.apply(delta_ao)


class DenseMatrixResponseOperator:
    """Explicit matrix action for GPU-transformed control evidence only.

    The production shared path is :class:`RHFResponseOperator`, which never
    materializes this matrix.  This wrapper exists so a CUDA MO-block transform
    can be compared against the same solver/recycling code without pretending
    that a dense action is matrix-free.
    """

    def __init__(
        self, problem: typing.Any, matrix: typing.Any, *, backend_identity: typing.Any
    ) -> None:
        """Validate and retain a dense response matrix for control comparisons."""
        if not isinstance(problem, ResponseProblem):
            raise TypeError("expected ResponseProblem")
        value = np.asarray(matrix, dtype=np.float64)
        if value.shape != (problem.dimension, problem.dimension):
            raise ValueError("dense response matrix has the wrong shape")
        if not np.isfinite(value).all():
            raise ValueError("dense response matrix must be finite")
        self.problem = problem
        self.matrix = value
        self.dimension = problem.dimension
        self.backend_identity = backend_identity
        self.statistics = {
            "actions": 0,
            "transpose_actions": 0,
            "seconds": 0.0,
            "peak_workspace_bytes": value.nbytes,
        }

    @property
    def identity(self) -> typing.Any:
        """Return the identity of this dense response operator and its source."""
        return canonical_hash(
            {
                "problem": self.problem.identity,
                "backend": self.backend_identity,
                "matrix": "dense-explicit-control",
            }
        )

    def apply(self, vector: typing.Any) -> typing.Any:
        """Apply the dense response Jacobian to a rotation vector."""
        started = time.perf_counter()
        value = self.matrix @ np.asarray(vector, dtype=np.float64)
        self.statistics["actions"] += 1
        self.statistics["seconds"] += time.perf_counter() - started
        return value

    def apply_transpose(self, vector: typing.Any) -> typing.Any:
        """Apply the transposed dense response Jacobian to a rotation vector."""
        started = time.perf_counter()
        value = self.matrix.T @ np.asarray(vector, dtype=np.float64)
        self.statistics["transpose_actions"] += 1
        self.statistics["seconds"] += time.perf_counter() - started
        return value

    def dot_identity(self, left: typing.Any, right: typing.Any) -> typing.Any:
        """Measure the normalized forward/transpose duality residual."""
        lhs = float(np.dot(left, self.apply(right)))
        rhs = float(np.dot(self.apply_transpose(left), right))
        return abs(lhs - rhs) / max(1.0, abs(lhs), abs(rhs))


def validate_rotation_layout(problem: typing.Any) -> typing.Any:
    """Public checked accessor for callers implementing #153-style RHS code."""
    if not isinstance(problem.layout, RotationLayout):
        raise TypeError("problem layout is not a RotationLayout")
    return problem.layout
