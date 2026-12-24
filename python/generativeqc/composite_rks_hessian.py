"""Complete range-separated meta-GGA/VV10 stationary Hessians using compiler AD.

The compiler owns all feature, functional, pair, integral and stationary-weight
derivatives. This adapter binds those partials to one converged native state and
the installed implicit CPKS solver. WB97M-V admits physical RKS/UKS spin spaces,
Cartesian/spherical AOs, full-rank DF and scalar ECPs in FP64. CUDA uses a
device-resident numerical owner with no host derivative fallback. No
displaced SCF or reference engine enters production; quadrature/active-set
branches and occupations remain fixed during differentiation.

CPU direct all-electron full-range RKS/UKS and scalar-ECP RKS graphs can also
enter the low-level qualification owner. Scalar-ECP UKS is restricted to the
native analytic Gaussian specialization. Scalar ECPs reuse the existing
effective-charge, perturbation and bounded second-order sources. They do not
inherit WB97M-V's public capability admission:
independent molecular, spherical/Ni and resource gates remain prerequisites.
"""

from __future__ import annotations

import ctypes as ct
import time
import typing
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType, SimpleNamespace

from generativeqc_compiler.common.array_execution import arrays as np
from generativeqc_compiler.common.arrays import immutable
from generativeqc_compiler.dft import NativeAO
from generativeqc_compiler.dft._generated_native_semilocal import (
    SEMILOCAL_FAMILY_BY_CODE,
)
from generativeqc_compiler.dft.ao import directional_ao_jets
from generativeqc_compiler.integral.ir import four_center_eri_operator
from generativeqc_compiler.integral.range_separation import CoulombKernel
from generativeqc_compiler.method import (
    StationaryHVPPlan,
    StationaryMeanField,
    compile_ks_execution_plan,
)
from generativeqc_compiler.method.nuclear_repulsion_array import nuclear_repulsion_hvp
from generativeqc_compiler.method.stationary_gradient import SCF_POINT_MODEL
from generativeqc_compiler.method.stationary_grid_second import (
    GRID_FIELD_WORKSPACE_PANELS,
    SemilocalPointPartials,
    StationaryGridSecondOrder,
    features,
)
from generativeqc_compiler.tensor import execute
from generativeqc_compiler.xc.grid_response import (
    partition_mixed_response,
    partition_response,
)
from generativeqc_compiler.xc.potential import (
    assemble_coefficients,
    assemble_coefficients_directional,
)

from . import _native
from ._dft_gradient import (
    StationaryDerivativeContract,
    StationaryKsState,
    _native_ao_atoms,
)
from .df_hessian import DFSecondOrder
from .ecp_hessian import ECPSecondOrder, _gaussian_source_supported
from .fock import FockBuildSpec, FockPlan, FockTerm
from .hessian_basis import HessianBasis
from .ks import (
    composite_stationary_second_order_eligible,
    gqc_rxn3c_stationary_second_order_eligible,
    wb97x_stationary_second_order_eligible,
)
from .profiles import canonical_hash
from .response_operator import CPKSResponseOperator
from .response_solver import DiagonalPreconditioner, GMRESOptions, solve
from .rks_hessian import (
    RKSHessianResult,
    _checked_integral_budget,
)
from .rks_hessian_directional import _validate_partition_provenance
from .rks_hessian_integrals import (
    RKSIntegralTopology,
    checked_direction,
    generated_directional_spin_integral_first_order,
    generated_weighted_first_integral_gradient,
    generated_weighted_second_integral_hvp,
)
from .rks_response import RKSResponseReference, _basis_hash, _geometry_hash
from .second_order import (
    StationaryHVPContributor,
    StationaryPerturbationProvider,
    StationaryResponseDriver,
    StationarySecondOrderExecutor,
)
from .spin_stationary import SpinCPKSOperator
from .stationary_nuclear import solve_stationary_nuclear_perturbation


@dataclass(frozen=True, eq=False)
class CompositeRKSHVPResult:
    """Detached complete AD HVP, with raw source contributions and diagnostics."""

    direction: np.ndarray
    value: np.ndarray
    components: typing.Mapping[str, np.ndarray]
    identity: str
    _diagnostics: typing.Mapping[str, typing.Any]

    @property
    def diagnostics(self) -> dict:
        """Return a detached copy of the completed endpoint's work record."""
        return deepcopy(dict(self._diagnostics))


class _CompositeJK:
    """Native linear J/K map, including physical primitive exchange coefficients."""

    def __init__(
        self,
        state: StationaryKsState,
        basis: typing.Any,
        ecp: ECPSecondOrder | None = None,
    ) -> None:
        self.basis = basis
        self.plan_basis = basis
        self.auxiliary = None
        coulomb, exchange, threshold = state._source.fock_provider_proof()
        self.fitted = coulomb == "density-fitted"
        if self.fitted and exchange not in ("density-fitted", None, "none"):
            raise NotImplementedError(
                "composite DF Hessian requires fitted full-range J or fitted J/K"
            )
        if not self.fitted and (coulomb, exchange) not in (
            ("exact", "exact"),
            ("exact", None),
            ("exact", "none"),
        ):
            raise NotImplementedError(
                "composite Hessian has no response rule for this J/K approximation"
            )
        self.metric_threshold = threshold
        self.spins = state.density.shape[0]
        self.device = state._source.backend
        self.device_id = (
            state._source._batch._calculator._device_id if self.device == "cuda" else 0
        )
        spin = "unrestricted" if self.spins == 2 else "restricted"
        self.plans = []
        self.host_workspace_bytes = 12 * basis.nao**2 * 8
        self.device_workspace_bytes = 0
        self.statistics = {"actions": 0, "seconds": 0.0, "peak_bytes": 0}
        absent = FockTerm(present=False, coefficient=0)
        try:
            if ecp is not None:
                self.plan_basis = NativeAO(
                    tuple(
                        replace(atom, atomic_number=atom.atomic_number - core)
                        for atom, core in zip(
                            basis.atoms, state._source.ecp_cores, strict=True
                        )
                    ),
                    basis.shells,
                    representation=basis.representation,
                    charge=basis.charge,
                    multiplicity=basis.multiplicity,
                )
            exchange_terms = compile_ks_execution_plan(state._source.method_ir).exchange
            short_exchange = next(
                (
                    term.coefficient
                    for term in exchange_terms
                    if term.operator == "short-range"
                ),
                None,
            )
            full_exchange = next(
                (
                    term.coefficient
                    for term in exchange_terms
                    if term.operator == "full-range"
                ),
                None,
            )
            fitted_exchange = (
                short_exchange if short_exchange is not None else full_exchange
            )
            if self.fitted:
                if exchange == "density-fitted" and fitted_exchange is None:
                    raise NotImplementedError(
                        "composite fitted hybrid Hessian requires a short-range or "
                        "full-range exchange fraction"
                    )
                calculator = state._source._batch._calculator
                auxiliary_spec = calculator._auxiliary_basis
                auxiliary_shells = (
                    basis.shells
                    if auxiliary_spec is None
                    else calculator._shells_for_atoms(
                        basis.atoms, auxiliary_spec, operator="df_metric"
                    )
                )
                self.auxiliary = NativeAO(
                    self.plan_basis.atoms,
                    auxiliary_shells,
                    representation=getattr(
                        auxiliary_spec, "representation", basis.representation
                    ),
                    charge=basis.charge,
                    multiplicity=basis.multiplicity,
                )
            self.plans.append(
                FockPlan(
                    self.plan_basis,
                    FockBuildSpec(
                        spin=spin,
                        derivative_order=0,
                        coulomb=FockTerm(approximation="density_fitted")
                        if self.fitted
                        else FockTerm(),
                        exchange=FockTerm(
                            coefficient=(-1 if self.spins == 2 else -0.5)
                            * float(fitted_exchange),
                            approximation="density_fitted",
                        )
                        if (self.fitted and fitted_exchange is not None)
                        else absent,
                    ),
                    auxiliary=self.auxiliary,
                    device=self.device,
                    device_id=self.device_id,
                    screening_tolerance=0,
                    metric_relative_threshold=threshold if self.fitted else 1e-10,
                )
            )
            if self.fitted:
                rank = self.plans[0].diagnostics["auxiliary_rank"]
                if type(rank) is not int or not 0 < rank <= self.auxiliary.nao:
                    raise ValueError("native DF metric rank is invalid")
                if rank != self.auxiliary.nao:
                    raise NotImplementedError(
                        "DF Hessian requires a full-rank metric; "
                        "rank-truncated metric response is not qualified"
                    )
            for term in exchange_terms:
                if self.fitted and term.operator != "long-range":
                    continue
                self.plans.append(
                    FockPlan(
                        self.plan_basis,
                        FockBuildSpec(
                            spin=spin,
                            derivative_order=0,
                            coulomb=absent,
                            exchange=FockTerm(
                                coefficient=(-1 if self.spins == 2 else -0.5)
                                * float(
                                    term.coefficient - short_exchange
                                    if (self.fitted and short_exchange is not None)
                                    else term.coefficient
                                ),
                                operator=term.operator.replace("-", "_"),
                                omega=float(term.omega),
                            ),
                        ),
                        device=self.device,
                        device_id=self.device_id,
                        screening_tolerance=0,
                    )
                )
            zero = np.zeros(
                (2, basis.nao, basis.nao) if self.spins == 2 else (basis.nao, basis.nao)
            )
            hcore = self.plans[0].evaluate(zero).fock
            self.hcore = immutable(
                (hcore[0] if self.spins == 2 else hcore)
                + (0 if ecp is None else ecp.matrix)
            )
            self.device_workspace_bytes = sum(
                plan.diagnostics["device_bytes"] for plan in self.plans
            )
            self.identity = canonical_hash(
                {
                    "plans": [plan.identity for plan in self.plans],
                    "state": state.identity.to_payload(),
                }
            )
        except Exception:
            self.close()
            raise

    def validate_reference(self, reference: typing.Any) -> None:
        for plan in self.plans:
            plan._ensure_open()
        if reference.geometry_hash != _geometry_hash(
            self.basis
        ) or reference.basis_hash != _basis_hash(self.basis):
            raise ValueError("composite JK/reference identity mismatch")

    def coulomb_exchange(self, density: np.ndarray) -> tuple:
        started = time.perf_counter()
        value = np.zeros_like(density)
        for plan in self.plans:
            result = plan.evaluate(density)
            if result.coulomb is not None:
                value += plan.spec.coulomb.coefficient * result.coulomb
            if result.exchange is not None:
                value += plan.spec.exchange.coefficient * result.exchange
        self.statistics["actions"] += 1
        self.statistics["seconds"] += time.perf_counter() - started
        # CPKS has zero external exchange fraction: this backend already applies
        # each primitive's restricted -a/2 coefficient exactly once.
        return immutable(value), immutable(np.zeros_like(value))

    def close(self) -> None:
        for plan in self.plans:
            plan.close()
        if self.plan_basis is not self.basis:
            self.plan_basis.close()
        if self.auxiliary is not None:
            self.auxiliary.close()


def _ao_coefficients(values: np.ndarray) -> dict:
    spins = (values.shape[0] - 4) // 5
    fields = values[: 5 * spins].reshape(spins, 5, -1)
    return {
        "rho": fields[:, 0],
        "gradient": fields[:, 1:4].transpose(0, 2, 1),
        "tau": 0.5 * fields[:, 4],
    }


def _same_semilocal_functional(left: typing.Any, right: typing.Any) -> bool:
    return left.identity == right.identity or (
        left.spin == right.spin
        and left.version == right.version
        and tuple(sorted(left.components)) == tuple(sorted(right.components))
    )


class _NativeSemilocalGridPoints:
    """Reuse the token-bound scaled LDA/PBE SCF and response point workers.

    The compiler grid owner still owns feature and grid-weight pullbacks. This
    provider only supplies native physical potentials/JVPs, preserving the
    scaled tail arithmetic and C2 spin policy of the actual converged SCF.
    """

    # Conservatively include tile copies and the streamed native jet stack.
    workspace_bytes_per_point = 32768

    def __init__(self, state: StationaryKsState, functional: typing.Any) -> None:
        record = SEMILOCAL_FAMILY_BY_CODE.get(state._source.functional_code)
        if (
            state._source.backend != "cpu"
            or record is None
            or record["legacy_cpu_point_response_slot"] is None
            or "tau" in functional.ingredients
            or not _same_semilocal_functional(state._source.functional, functional)
        ):
            raise NotImplementedError(
                "native grid points require a matching CPU LDA/PBE state"
            )
        self.state, self.functional = state, functional
        self.source_functional = state._source.functional
        self.spins = 2 if functional.spin == "polarized" else 1
        self.pbe = bool(record["legacy_cpu_point_response_slot"])
        self.functional_identity = functional.identity
        self.identity = canonical_hash(
            {
                "native_point_model": state.identity.regularization_identity,
                "functional": functional.identity,
                "semilocal_scales": state._source.coefficients[:2],
                "response": "native-scaled-cartesian-direction-v2",
            }
        )

    def evaluate(
        self, fields: np.ndarray, direction: np.ndarray
    ) -> SemilocalPointPartials:
        """Evaluate one bounded feature tile without a different XC expression."""
        values = fields.reshape(self.spins, 5, -1)
        moving = direction.reshape(self.spins, 5, -1)
        rho, gradient = values[:, 0], values[:, 1:4].transpose(0, 2, 1)
        drho, dgradient = moving[:, 0], moving[:, 1:4].transpose(0, 2, 1)
        if self.spins == 1:
            spin_rho = np.repeat(rho * 0.5, 2, axis=0)
            spin_gradient = np.repeat(gradient * 0.5, 2, axis=0)
            response = self.state._source.evaluate_rks_response_points(
                self.pbe, rho[0], gradient[0], drho[0], dgradient[0]
            )
        else:
            spin_rho, spin_gradient = rho, gradient
            response = self.state._source.evaluate_uks_response_points(
                self.pbe, rho, gradient, drho, dgradient
            )
        primal = self.state._source.evaluate_xc_points(
            self.source_functional, spin_rho, spin_gradient
        )
        potential = np.zeros_like(values)
        if self.spins == 1:
            potential[0, 0] = primal["rho"].mean(axis=0)
            potential[0, 1:4] = primal["gradient"].mean(axis=0).T
        else:
            potential[:, 0] = primal["rho"]
            potential[:, 1:4] = primal["gradient"].transpose(0, 2, 1)
        delta = np.zeros_like(values)
        delta[:, 0] = response["rho"]
        delta[:, 1:4] = response["gradient"].transpose(0, 2, 1)
        return SemilocalPointPartials(
            primal["energy"],
            potential.reshape(fields.shape),
            delta.reshape(fields.shape),
        )


class _NativeNonlocalPairProvider:
    """Bind the multi-threaded C++ VV10/rVV10 second-order pair kernel."""

    _SYMBOL = "generativeqc_internal_nonlocal_second_order_cpu_v1"

    def __init__(self, library: typing.Any, primitive: typing.Any) -> None:
        symbol = getattr(library, self._SYMBOL, None)
        if symbol is None:
            raise NotImplementedError("native CPU VV10 second-order symbol unavailable")
        spec = primitive.spec
        variant = getattr(spec, "variant", None)
        if variant == "vv10":
            self._variant_code = _native.NONLOCAL_VV10
        elif variant == "rvv10":
            self._variant_code = _native.NONLOCAL_RVV10
        else:
            raise NotImplementedError(f"unsupported nonlocal variant: {variant!r}")
        self._fn = symbol
        self._fn.argtypes = [
            ct.c_int32,
            ct.c_double,
            ct.c_double,
            ct.c_double,
            ct.c_size_t,
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double),
            ct.c_size_t,
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double),
        ]
        self._fn.restype = ct.c_int
        self._b = float(spec.b)
        self._c = float(spec.c)
        self._coefficient = float(primitive.coefficient)
        self.identity = canonical_hash(
            {
                "native_nonlocal_second_order": self._SYMBOL,
                "variant": variant,
                "b": self._b,
                "c": self._c,
                "coefficient": self._coefficient,
            }
        )

    @classmethod
    def for_state(
        cls, state: StationaryKsState, primitive: typing.Any
    ) -> _NativeNonlocalPairProvider | None:
        if primitive is None or state._source.backend != "cpu":
            return None
        library = getattr(state._source, "_library", None)
        if library is None or not hasattr(library, cls._SYMBOL):
            return None
        try:
            return cls(library, primitive)
        except NotImplementedError:
            return None

    def evaluate(
        self,
        fields: np.ndarray,
        direction: np.ndarray,
        *,
        budget_bytes: int,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        count = fields.shape[1]
        base = np.empty_like(fields, dtype=np.float64, order="C")
        delta = np.empty_like(fields, dtype=np.float64, order="C")
        energy = ct.c_double(0.0)
        status = self._fn(
            self._variant_code,
            self._b,
            self._c,
            self._coefficient,
            count,
            fields.ctypes.data_as(ct.POINTER(ct.c_double)),
            direction.ctypes.data_as(ct.POINTER(ct.c_double)),
            max(0, int(budget_bytes)),
            ct.byref(energy),
            base.ctypes.data_as(ct.POINTER(ct.c_double)),
            delta.ctypes.data_as(ct.POINTER(ct.c_double)),
        )
        if status == _native.STATUS_OUT_OF_MEMORY:
            raise MemoryError(
                "VV10 native second-order workspace exceeds grid_budget_bytes"
            )
        if status == _native.STATUS_NUMERICAL_FAILURE:
            raise FloatingPointError("nonfinite native VV10 second-order grid partials")
        if status != _native.STATUS_SUCCESS:
            raise RuntimeError(
                f"native CPU VV10 second-order kernel failed with status {status}"
            )
        return float(energy.value), base, delta


class _CompositeGrid:
    """Bind compiler grid partials to native AO jets and moving Becke weights."""

    # Class-level defaults keep lightweight object.__new__(_CompositeGrid) test
    # fixtures working on the unified single-grid path without duplicating setup.
    split_nonlocal_grid: bool = False
    nonlocal_model: StationaryGridSecondOrder | None = None
    nonlocal_reference: typing.Any = None

    def __init__(
        self,
        state: StationaryKsState,
        basis: typing.Any,
        *,
        grid_budget_bytes: int,
        max_nonlocal_pairs: int,
    ) -> None:
        self.state, self.basis, self.grid = state, basis, state.grid
        source_nonlocal_grid = getattr(state._source, "nonlocal_grid", state.grid)
        self.split_nonlocal_grid = source_nonlocal_grid is not state.grid
        self.nonlocal_grid = source_nonlocal_grid
        # The native carrier can be PBE even when the physical graph is B3LYP.
        # Differentiate the token-bound MethodIR, never the carrier selector.
        self.spec = compile_ks_execution_plan(
            state._source.method_ir
        ).semilocal.functional
        self.functional_identity = self.spec.identity
        self.grid_identity = self.grid.identity
        self.nonlocal_grid_identity = self.nonlocal_grid.identity
        self.basis_identity = _basis_hash(basis)
        self.natom = basis.natom
        self.owners = np.asarray(self.grid.owners, dtype=np.int64)
        self.centers = np.asarray([atom.position for atom in basis.atoms])
        self.ao_atoms = _native_ao_atoms(basis)
        self.atomic_weights = np.asarray(state._source.atomic_weights)
        self.grid_spec = state._source.grid_spec
        self.partition_radii = (
            self.grid_spec.partition_radii(basis.atoms) if self.grid_spec else None
        )
        if (
            self.grid_spec is None
            or self.atomic_weights.shape != self.grid.weights.shape
        ):
            raise ValueError(
                "composite Hessian requires retained native grid provenance"
            )
        nonlocal_primitive = next(
            (
                primitive
                for primitive in state._source.method_ir.primitives
                if primitive.kind == "nonlocal_correlation"
            ),
            None,
        )
        if self.split_nonlocal_grid:
            if nonlocal_primitive is None:
                raise ValueError(
                    "independent nonlocal grid requires a nonlocal correlation primitive"
                )
            self.nonlocal_owners = np.asarray(self.nonlocal_grid.owners, dtype=np.int64)
            self.nonlocal_atomic_weights = np.asarray(
                getattr(state._source, "nonlocal_atomic_weights", ())
            )
            self.nonlocal_grid_spec = getattr(state._source, "nonlocal_grid_spec", None)
            self.nonlocal_partition_radii = (
                self.nonlocal_grid_spec.partition_radii(basis.atoms)
                if self.nonlocal_grid_spec
                else None
            )
            if (
                self.nonlocal_grid_spec is None
                or self.nonlocal_atomic_weights.shape
                != self.nonlocal_grid.weights.shape
            ):
                raise ValueError(
                    "composite Hessian requires retained native nonlocal grid provenance"
                )
        else:
            self.nonlocal_owners = self.owners
            self.nonlocal_atomic_weights = self.atomic_weights
            self.nonlocal_grid_spec = self.grid_spec
            self.nonlocal_partition_radii = self.partition_radii
        xc_ao_bytes = (
            basis.numeric_bytes
            + len(self.grid.points) * (basis.nao * 8 * 64 + 64)
            + 4096
        )
        nl_ao_bytes = (
            (
                basis.numeric_bytes
                + len(self.nonlocal_grid.points) * (basis.nao * 8 * 64 + 64)
                + 4096
            )
            if self.split_nonlocal_grid
            else 0
        )
        ao_bytes = xc_ao_bytes + nl_ao_bytes
        if ao_bytes >= grid_budget_bytes:
            raise MemoryError(
                "AO jet/motion workspace exceeds grid_budget_bytes "
                f"(required_ao_bytes={ao_bytes}, cap={grid_budget_bytes})"
            )
        nonlocal_provider = _NativeNonlocalPairProvider.for_state(
            state, nonlocal_primitive
        )
        point_provider = (
            _NativeSemilocalGridPoints(state, self.spec)
            if SEMILOCAL_FAMILY_BY_CODE.get(state._source.functional_code, {}).get(
                "legacy_cpu_point_response_slot"
            )
            is not None
            else None
        )
        self.model = StationaryGridSecondOrder(
            self.spec,
            None if self.split_nonlocal_grid else nonlocal_primitive,
            budget_bytes=grid_budget_bytes - ao_bytes,
            max_pair_evaluations=max_nonlocal_pairs,
            point_provider=point_provider,
            nonlocal_provider=None if self.split_nonlocal_grid else nonlocal_provider,
        )
        self.nonlocal_model = (
            StationaryGridSecondOrder(
                self.spec,
                nonlocal_primitive,
                budget_bytes=grid_budget_bytes - ao_bytes,
                max_pair_evaluations=max_nonlocal_pairs,
                nonlocal_provider=nonlocal_provider,
            )
            if self.split_nonlocal_grid
            else None
        )
        self.host_workspace_bytes = grid_budget_bytes
        retained_grid_bytes = (
            GRID_FIELD_WORKSPACE_PANELS
            * self.model.field_count
            * 8
            * (
                len(self.grid.points)
                + (len(self.nonlocal_grid.points) if self.split_nonlocal_grid else 0)
            )
        )
        self.feature_budget_bytes = self.model.budget_bytes - retained_grid_bytes
        if self.feature_budget_bytes < 1:
            raise MemoryError(
                "retained grid partials exceed grid_budget_bytes "
                f"(required>{ao_bytes + retained_grid_bytes}, cap={grid_budget_bytes})"
            )
        self._point_kernel: np.ndarray | None = None
        # The native tile must consume the admitted reserve, not its unrelated
        # default cap; keep that reserve excluded from the scalar-grid budget.
        self.jets = basis.evaluate(self.grid.points, 3, budget_bytes=xc_ao_bytes)
        self.fields = np.vstack(
            (
                self.feature_fields(),
                self.grid.weights,
                self.grid.points.T,
            )
        )
        self.zero_jets = np.zeros_like(self.jets[:4])
        if self.split_nonlocal_grid:
            self.nonlocal_jets = basis.evaluate(
                self.nonlocal_grid.points, 3, budget_bytes=nl_ao_bytes
            )
            self.nonlocal_fields = np.vstack(
                (
                    self.feature_fields(jets=self.nonlocal_jets),
                    self.nonlocal_grid.weights,
                    self.nonlocal_grid.points.T,
                )
            )
            self.nonlocal_zero_jets = np.zeros_like(self.nonlocal_jets[:4])
        else:
            self.nonlocal_jets = self.jets
            self.nonlocal_fields = self.fields
            self.nonlocal_zero_jets = self.zero_jets
        self.identity = canonical_hash(
            {
                "model": self.model.identity,
                "nonlocal_model": (
                    self.nonlocal_model.identity
                    if self.nonlocal_model is not None
                    else None
                ),
                "nonlocal_grid": (
                    self.nonlocal_grid_identity if self.split_nonlocal_grid else None
                ),
                "state": state.identity.to_payload(),
            }
        )
        self.statistics = {
            "actions": 0,
            "seconds": 0.0,
            "peak_bytes": 0,
            "pair_evaluations": 0,
            "point_kernel_bytes": 0,
            "point_kernel_reserved_bytes": 0,
            "point_kernel_builds": 0,
            "point_kernel_reuses": 0,
            "point_kernel_fallbacks": 0,
        }
        self.reference = self.evaluate(np.zeros_like(self.fields))
        self.nonlocal_reference = (
            self.evaluate_nonlocal(np.zeros_like(self.nonlocal_fields))
            if self.split_nonlocal_grid
            else None
        )

    def feature_fields(
        self,
        *,
        delta_density: np.ndarray | None = None,
        jets: np.ndarray | None = None,
        **options: typing.Any,
    ) -> np.ndarray:
        """Evaluate each physical spin density with the same AO TensorIR program."""
        active_jets = self.jets if jets is None else jets
        if delta_density is not None and delta_density.ndim == 2:
            delta_density = delta_density[None]
        try:
            return np.concatenate(
                [
                    features(
                        active_jets,
                        density,
                        delta_density=None
                        if delta_density is None
                        else delta_density[spin],
                        max_bytes=self.feature_budget_bytes,
                        **options,
                    )
                    for spin, density in enumerate(self.state.density)
                ]
            )
        except MemoryError:
            if self._point_kernel is None:
                raise
            self._release_point_kernel()
        return self.feature_fields(delta_density=delta_density, jets=jets, **options)

    def public_fock(self, values: np.ndarray) -> np.ndarray:
        """Retain a spin axis only for a genuinely unrestricted reference."""
        return values if self.model.spins == 2 else values[0]

    def reference_fock(self) -> np.ndarray:
        """Assemble the complete primal XC + VV10 Fock matrix across active grids."""
        fock = self.public_fock(
            assemble_coefficients(
                self.jets[:4],
                _ao_coefficients(self.reference.coefficients),
                np.ones(len(self.grid.points)),
            )
        )
        if self.split_nonlocal_grid:
            assert self.nonlocal_reference is not None
            fock = fock + self.public_fock(
                assemble_coefficients(
                    self.nonlocal_jets[:4],
                    _ao_coefficients(self.nonlocal_reference.coefficients),
                    np.ones(len(self.nonlocal_grid.points)),
                )
            )
        return fock

    def validate_reference(self, reference: typing.Any) -> None:
        self.state._source.check_current()
        if (
            reference.functional_identity != self.functional_identity
            or reference.grid_identity != self.grid_identity
            or reference.basis_hash != self.basis_identity
        ):
            raise ValueError("composite grid/reference identity mismatch")

    def evaluate(self, direction: np.ndarray) -> typing.Any:
        try:
            result = self.model.evaluate(self.fields, direction)
        except MemoryError:
            if self._point_kernel is None:
                raise
            self._release_point_kernel()
        else:
            self.statistics["pair_evaluations"] += result.pair_evaluations
            return result
        result = self.model.evaluate(self.fields, direction)
        self.statistics["pair_evaluations"] += result.pair_evaluations
        return result

    def evaluate_nonlocal(self, direction: np.ndarray) -> typing.Any:
        assert self.nonlocal_model is not None
        try:
            result = self.nonlocal_model.evaluate_nonlocal(
                self.nonlocal_fields, direction
            )
        except MemoryError:
            if self._point_kernel is None:
                raise
            self._release_point_kernel()
        else:
            self.statistics["pair_evaluations"] += result.pair_evaluations
            return result
        result = self.nonlocal_model.evaluate_nonlocal(self.nonlocal_fields, direction)
        self.statistics["pair_evaluations"] += result.pair_evaluations
        return result

    def _release_point_kernel(self) -> None:
        """Give required feature/geometry work priority over optional storage."""
        self._point_kernel = None
        reserve = self.statistics["point_kernel_reserved_bytes"]
        self.feature_budget_bytes += reserve
        self.model.budget_bytes += reserve
        if self.nonlocal_model is not None:
            self.nonlocal_model.budget_bytes += reserve
        self.statistics["point_kernel_bytes"] = 0
        self.statistics["point_kernel_reserved_bytes"] = 0
        self.statistics["point_kernel_fallbacks"] += 1

    def _fixed_state_point_kernel(self) -> np.ndarray | None:
        """Reuse compiler-AD feature partials only within this fixed-state owner.

        Semilocal point derivatives are diagonal in the grid-point index, but
        retain all same/cross-spin feature coupling. VV10 is not point-local.
        Native point providers do not promise arbitrary unit-feature tangents
        in density tails, so they keep their original physical-direction path.
        Geometry/moving-weight derivatives also continue to use ``evaluate``.
        """
        if (
            self.model.nonlocal_primitive is not None
            or self.model.point_provider is not None
        ):
            return None
        if self._point_kernel is not None:
            return self._point_kernel
        count, points = self.model.feature_count, len(self.grid.points)
        cache_bytes = count * count * points * 8
        reserve = 2 * cache_bytes
        if reserve >= self.feature_budget_bytes:
            self.statistics["point_kernel_fallbacks"] += 1
            return None
        # Charge retained/candidate overlap against both independent consumers:
        # AO feature TensorIR and the scalar AD tile must see the same lease.
        self.feature_budget_bytes -= reserve
        self.model.budget_bytes -= reserve
        if self.nonlocal_model is not None:
            self.nonlocal_model.budget_bytes -= reserve
        started = time.perf_counter()
        try:
            candidate = np.empty((count, count, points))
            direction = np.zeros_like(self.fields)
            for column in range(count):
                direction[column] = 1
                result = self.evaluate(direction)
                candidate[:, column] = result.directional_coefficients[:count]
                direction[column] = 0
            if not np.isfinite(candidate).all():
                raise ValueError("fixed-state grid point kernel must be finite")
            candidate.setflags(write=False)
        except BaseException:
            self.feature_budget_bytes += reserve
            self.model.budget_bytes += reserve
            if self.nonlocal_model is not None:
                self.nonlocal_model.budget_bytes += reserve
            raise
        self._point_kernel = candidate
        self.statistics.update(
            point_kernel_bytes=cache_bytes,
            point_kernel_reserved_bytes=reserve,
            point_kernel_builds=self.statistics["point_kernel_builds"] + 1,
            point_kernel_build_seconds=time.perf_counter() - started,
        )
        return candidate

    def apply(self, delta_density: np.ndarray) -> np.ndarray:
        """Apply the fixed-state XC (+ VV10) response with bounded optional point reuse."""
        started = time.perf_counter()
        try:
            self._fixed_state_point_kernel()
        except MemoryError:
            # A smaller scalar-AD tile can fail after cache admission. Its
            # candidate is gone and both leases are restored before fallback.
            self.statistics["point_kernel_fallbacks"] += 1
        # Do not borrow the panel before feature construction: that consumer
        # can evict it to recover its independently required minimum workspace.
        moving = self.feature_fields(
            left=self.zero_jets,
            delta_density=delta_density,
        )
        kernel = self._point_kernel
        if kernel is None:
            direction = np.zeros_like(self.fields)
            direction[: self.model.feature_count] = moving
            coefficients = self.evaluate(direction).directional_coefficients
        else:
            if not np.isfinite(moving).all():
                raise ValueError("grid fields/directions must be finite")
            coefficients = np.zeros_like(self.fields)
            coefficients[: self.model.feature_count] = np.einsum(
                "ijp,jp->ip", kernel, moving
            )
            if not np.isfinite(coefficients).all():
                raise FloatingPointError("nonfinite fixed-state grid response")
            self.statistics["point_kernel_reuses"] += 1
        response = self.public_fock(
            assemble_coefficients(
                self.jets[:4],
                _ao_coefficients(coefficients),
                np.ones(len(self.grid.points)),
            )
        )
        if self.split_nonlocal_grid:
            nl_moving = self.feature_fields(
                left=self.nonlocal_zero_jets,
                delta_density=delta_density,
                jets=self.nonlocal_jets,
            )
            nl_direction = np.zeros_like(self.nonlocal_fields)
            nl_direction[: self.model.feature_count] = nl_moving
            nl_coeffs = self.evaluate_nonlocal(nl_direction).directional_coefficients
            response = response + self.public_fock(
                assemble_coefficients(
                    self.nonlocal_jets[:4],
                    _ao_coefficients(nl_coeffs),
                    np.ones(len(self.nonlocal_grid.points)),
                )
            )
        self.statistics["actions"] += 1
        self.statistics["seconds"] += time.perf_counter() - started
        return immutable(response)

    apply_transpose = apply

    def motion(
        self,
        centers: np.ndarray,
        points: np.ndarray,
        *,
        jets: np.ndarray | None = None,
    ) -> np.ndarray:
        return directional_ao_jets(
            self.jets if jets is None else jets,
            1,
            ao_atoms=self.ao_atoms,
            point_motion=points,
            center_motion=centers,
        )

    def partition(
        self,
        vector: np.ndarray,
        *,
        grid: typing.Any | None = None,
        owners: np.ndarray | None = None,
        atomic_weights: np.ndarray | None = None,
        grid_spec: typing.Any | None = None,
        partition_radii: typing.Any | None = None,
    ) -> typing.Any:
        active_grid = self.grid if grid is None else grid
        active_owners = self.owners if owners is None else owners
        active_atomic = (
            self.atomic_weights if atomic_weights is None else atomic_weights
        )
        active_spec = self.grid_spec if grid_spec is None else grid_spec
        active_radii = (
            self.partition_radii if partition_radii is None else partition_radii
        )
        result = partition_response(
            active_grid.points,
            self.centers,
            point_motion=vector[active_owners],
            center_motion=vector,
            iterations=active_spec.partition_iterations,
            coincident_tolerance=active_spec.coincident_tolerance,
            atomic_radii=active_radii,
        )
        selected = (np.arange(len(active_owners)), active_owners)
        _validate_partition_provenance(
            active_atomic, active_grid.weights, result.weights[selected]
        )
        return result

    def _grid_direction(
        self,
        vector: np.ndarray,
        delta_density: np.ndarray | None,
        *,
        grid: typing.Any,
        owners: np.ndarray,
        atomic_weights: np.ndarray,
        grid_spec: typing.Any,
        partition_radii: typing.Any,
        jets: np.ndarray,
    ) -> tuple:
        point_motion = vector[owners]
        dir_jets = self.motion(vector, point_motion, jets=jets)
        partition = self.partition(
            vector,
            grid=grid,
            owners=owners,
            atomic_weights=atomic_weights,
            grid_spec=grid_spec,
            partition_radii=partition_radii,
        )
        selected = (np.arange(len(owners)), owners)
        weights = atomic_weights * partition.directional[selected]
        fields = np.vstack(
            (
                self.feature_fields(
                    left=dir_jets,
                    delta_density=delta_density,
                    jets=jets,
                ),
                weights,
                point_motion.T,
            )
        )
        return fields, dir_jets, partition.branch_identity

    def direction(
        self, vector: np.ndarray, delta_density: np.ndarray | None = None
    ) -> tuple:
        return self._grid_direction(
            vector,
            delta_density,
            grid=self.grid,
            owners=self.owners,
            atomic_weights=self.atomic_weights,
            grid_spec=self.grid_spec,
            partition_radii=self.partition_radii,
            jets=self.jets,
        )

    def frozen_fock(self, vector: np.ndarray) -> np.ndarray:
        direction, jets, _ = self.direction(vector)
        partials = self.evaluate(direction)
        fock = self.public_fock(
            assemble_coefficients_directional(
                self.jets[:4],
                jets,
                _ao_coefficients(partials.coefficients),
                _ao_coefficients(partials.directional_coefficients),
                np.ones(len(self.grid.points)),
                np.zeros(len(self.grid.points)),
            )
        )
        if self.split_nonlocal_grid:
            nl_dir, nl_jets, _ = self._grid_direction(
                vector,
                None,
                grid=self.nonlocal_grid,
                owners=self.nonlocal_owners,
                atomic_weights=self.nonlocal_atomic_weights,
                grid_spec=self.nonlocal_grid_spec,
                partition_radii=self.nonlocal_partition_radii,
                jets=self.nonlocal_jets,
            )
            nl_partials = self.evaluate_nonlocal(nl_dir)
            fock = fock + self.public_fock(
                assemble_coefficients_directional(
                    self.nonlocal_jets[:4],
                    nl_jets,
                    _ao_coefficients(nl_partials.coefficients),
                    _ao_coefficients(nl_partials.directional_coefficients),
                    np.ones(len(self.nonlocal_grid.points)),
                    np.zeros(len(self.nonlocal_grid.points)),
                )
            )
        return immutable(fock)

    def _accumulate_grid_hvp(
        self,
        vector: np.ndarray,
        delta_density: np.ndarray,
        *,
        grid: typing.Any,
        owners: np.ndarray,
        atomic_weights: np.ndarray,
        grid_spec: typing.Any,
        partition_radii: typing.Any,
        jets: np.ndarray,
        fields_template: np.ndarray,
        right_jets: np.ndarray,
        branch: typing.Any,
        contributions: tuple[tuple[str, tuple[np.ndarray, np.ndarray]], ...],
        components: dict[str, np.ndarray],
    ) -> None:
        zeros_points = np.zeros_like(grid.points)
        zeros_centers = np.zeros_like(vector)
        selected = (np.arange(len(owners)), owners)
        for coordinate in range(vector.size):
            left = np.zeros_like(vector)
            left.reshape(-1)[coordinate] = 1
            left_points = left[owners]
            partition = partition_mixed_response(
                grid.points,
                self.centers,
                left_point_motion=left_points,
                left_center_motion=left,
                right_point_motion=vector[owners],
                right_center_motion=vector,
                iterations=grid_spec.partition_iterations,
                coincident_tolerance=grid_spec.coincident_tolerance,
                atomic_radii=partition_radii,
            )
            if partition.branch_identity != branch:
                raise ValueError("Becke branch changed during Hessian assembly")
            for kind, centers, points in (
                ("ao", left, zeros_points),
                ("grid", zeros_centers, left_points),
                ("weight", zeros_centers, zeros_points),
            ):
                left_fields = np.zeros_like(fields_template)
                mixed_fields = np.zeros_like(fields_template)
                # Weight-only motion has no left or mixed AO leg. Its feature
                # partials are structurally zero, even with a right density JVP.
                if kind != "weight":
                    left_jets = self.motion(centers, points, jets=jets)
                    left_extended = directional_ao_jets(
                        jets,
                        2,
                        ao_atoms=self.ao_atoms,
                        point_motion=points,
                        center_motion=centers,
                    )
                    mixed_jets = directional_ao_jets(
                        left_extended,
                        1,
                        ao_atoms=self.ao_atoms,
                        point_motion=vector[owners],
                        center_motion=vector,
                    )
                    left_fields[: self.model.feature_count] = self.feature_fields(
                        left=left_jets,
                        jets=jets,
                    )
                    mixed_fields[: self.model.feature_count] = self.feature_fields(
                        left=left_jets,
                        right=right_jets,
                        mixed=mixed_jets,
                        delta_density=delta_density,
                        jets=jets,
                    )
                left_fields[self.model.feature_count + 1 :] = points.T
                if kind == "weight":
                    left_fields[self.model.feature_count] = (
                        atomic_weights * partition.left[selected]
                    )
                    mixed_fields[self.model.feature_count] = (
                        atomic_weights * partition.mixed[selected]
                    )
                for prefix, coefficients in contributions:
                    base, moving = coefficients
                    components[f"{prefix}_{kind}"].reshape(-1)[coordinate] = np.sum(
                        moving * left_fields + base * mixed_fields
                    )

    def hvp(self, vector: np.ndarray, delta_density: np.ndarray) -> dict:
        components = {
            f"{prefix}_{kind}": np.zeros_like(vector)
            for prefix in ("xc", "nonlocal")
            for kind in ("ao", "grid", "weight")
        }
        direction, right_jets, branch = self.direction(vector, delta_density)
        partials = self.evaluate(direction)
        if not self.split_nonlocal_grid:
            self._accumulate_grid_hvp(
                vector,
                delta_density,
                grid=self.grid,
                owners=self.owners,
                atomic_weights=self.atomic_weights,
                grid_spec=self.grid_spec,
                partition_radii=self.partition_radii,
                jets=self.jets,
                fields_template=self.fields,
                right_jets=right_jets,
                branch=branch,
                contributions=(
                    ("xc", partials.semilocal),
                    ("nonlocal", partials.nonlocal_correlation),
                ),
                components=components,
            )
        else:
            self._accumulate_grid_hvp(
                vector,
                delta_density,
                grid=self.grid,
                owners=self.owners,
                atomic_weights=self.atomic_weights,
                grid_spec=self.grid_spec,
                partition_radii=self.partition_radii,
                jets=self.jets,
                fields_template=self.fields,
                right_jets=right_jets,
                branch=branch,
                contributions=(("xc", partials.semilocal),),
                components=components,
            )
            nl_dir, nl_right_jets, nl_branch = self._grid_direction(
                vector,
                delta_density,
                grid=self.nonlocal_grid,
                owners=self.nonlocal_owners,
                atomic_weights=self.nonlocal_atomic_weights,
                grid_spec=self.nonlocal_grid_spec,
                partition_radii=self.nonlocal_partition_radii,
                jets=self.nonlocal_jets,
            )
            nl_partials = self.evaluate_nonlocal(nl_dir)
            self._accumulate_grid_hvp(
                vector,
                delta_density,
                grid=self.nonlocal_grid,
                owners=self.nonlocal_owners,
                atomic_weights=self.nonlocal_atomic_weights,
                grid_spec=self.nonlocal_grid_spec,
                partition_radii=self.nonlocal_partition_radii,
                jets=self.nonlocal_jets,
                fields_template=self.nonlocal_fields,
                right_jets=nl_right_jets,
                branch=nl_branch,
                contributions=(("nonlocal", nl_partials.nonlocal_correlation),),
                components=components,
            )
        return {name: immutable(value) for name, value in components.items()}


class CompositeRKSResponse(CPKSResponseOperator):
    """Live implicit RKS response with all MethodIR interaction primitives."""

    @classmethod
    def from_native(
        cls,
        batch: typing.Any,
        basis: typing.Any,
        *,
        grid_budget_bytes: int = 2 << 30,
        max_nonlocal_pairs: int = 2_000_000_000,
    ) -> typing.Self:
        """Bind qualified or explicitly low-level candidate graphs to native state.

        Full-range candidates reuse the existing physical RKS/UKS response and
        source owners. Admission here does not promote a public capability or
        relax the native state, Fock-provenance, or resource checks.
        """
        state = StationaryKsState.from_native(batch, basis)
        backend = None
        integral_basis = None
        try:
            if state._source.range_density_fitted:
                raise NotImplementedError(
                    "WB97M-V Hessian/HVP response does not support fitted LR exchange; "
                    "prepare with GENERATIVEQC_DF_RANGE_EXCHANGE=direct for the "
                    "qualified fitted-primary/exact-LR model"
                )
            if state._source.backend not in ("cpu", "cuda"):
                raise NotImplementedError(
                    "composite Hessian requires native CPU/CUDA KS"
                )
            method = state._source.method_ir
            hamiltonian_supported = state._source.hamiltonian == "all-electron" or (
                state._source.hamiltonian == "scalar-semilocal-ecp"
                and (
                    state.density.shape[0] == 1
                    or _gaussian_source_supported(state._source)
                )
            )
            primitive_kinds = {primitive.kind for primitive in method.primitives}
            fock_pair = state._source.fock_provider_proof()[:2]
            full_range_candidate = (
                state._source.backend == "cpu"
                and hamiltonian_supported
                and (
                    (
                        fock_pair
                        in (("exact", "exact"), ("density-fitted", "density-fitted"))
                        and primitive_kinds == {"semilocal_xc", "exact_exchange"}
                    )
                    or (
                        fock_pair
                        in (
                            ("exact", "exact"),
                            ("exact", None),
                            ("exact", "none"),
                            ("density-fitted", None),
                            ("density-fitted", "none"),
                        )
                        and primitive_kinds == {"semilocal_xc"}
                    )
                )
            )
            if not (
                composite_stationary_second_order_eligible(method)
                or (
                    state._source.backend == "cpu"
                    and hamiltonian_supported
                    and (
                        wb97x_stationary_second_order_eligible(method)
                        or gqc_rxn3c_stationary_second_order_eligible(method)
                    )
                )
                or full_range_candidate
            ):
                raise NotImplementedError(
                    "composite molecular Hessian requires canonical WB97M-V, "
                    "CPU WB97X, or a CPU semilocal/full-range hybrid RKS/UKS "
                    "direct or density-fitted qualification candidate"
                )
            if state._source.backend == "cuda":
                from .cuda_composite_hessian import CudaCompositeResponse

                return CudaCompositeResponse(
                    state,
                    basis,
                    batch,
                    grid_budget_bytes=grid_budget_bytes,
                    max_nonlocal_pairs=max_nonlocal_pairs,
                )
            plan = StationaryHVPPlan(
                state._source.method_ir,
                StationaryMeanField(
                    SCF_POINT_MODEL,
                    hamiltonian=state._source.hamiltonian,
                    coulomb="density-fitted-full-rank"
                    if state._source.fock_provider_proof()[0] == "density-fitted"
                    else "direct-full-range",
                ),
            )
            integral_basis = HessianBasis(basis)
            kernel = _CompositeGrid(
                state,
                basis,
                grid_budget_bytes=grid_budget_bytes,
                max_nonlocal_pairs=max_nonlocal_pairs,
            )
            persistent_grid = (
                kernel.jets.nbytes
                + 7 * kernel.fields.nbytes
                + (
                    kernel.nonlocal_jets.nbytes + 7 * kernel.nonlocal_fields.nbytes
                    if kernel.split_nonlocal_grid
                    else 0
                )
            )
            ecp = (
                ECPSecondOrder(
                    state, basis, budget_bytes=grid_budget_bytes - persistent_grid
                )
                if state._source.hamiltonian == "scalar-semilocal-ecp"
                else None
            )
            backend = _CompositeJK(state, basis, ecp)
            interaction, _ = backend.coulomb_exchange(
                state.density if backend.spins == 2 else state.density[0]
            )
            grid_fock = kernel.reference_fock()
            if (
                np.max(
                    abs(
                        backend.hcore
                        + interaction
                        + grid_fock
                        - (state.fock if backend.spins == 2 else state.fock[0])
                    )
                )
                > 2e-8
            ):
                raise ValueError("compiler AD/native SCF Fock provenance mismatch")
            if backend.spins == 2:
                result = CompositeUKSResponse(state, basis, backend, kernel)
            else:
                reference = RKSResponseReference(
                    overlap=state.overlap,
                    hcore=backend.hcore,
                    fock=state.fock[0],
                    coefficients=state.coefficients[0],
                    orbital_energies=state.orbital_energies[0],
                    occupations=state.occupations[0],
                    electron_count=int(np.sum(state.occupations[0])),
                    reference_energy=state._source.energy(),
                    scf_residual=state.physical_residual,
                    geometry_hash=_geometry_hash(basis),
                    basis_hash=_basis_hash(basis),
                    generation_id=canonical_hash(state.identity.to_payload()),
                    functional_identity=kernel.spec.identity,
                    grid_identity=state.grid.identity,
                    representation=basis.representation,
                    hf_backend=f"native-{backend.device}-composite-rks",
                    device_id=backend.device_id if backend.device == "cuda" else None,
                )
                result = cls(
                    cls.build_problem(reference, backend, kernel), backend, kernel
                )
            result.state, result.basis, result.plan = state, basis, plan
            result.contract = StationaryDerivativeContract(state.identity)
            result.integral_basis = integral_basis
            result.topology = RKSIntegralTopology.from_basis(integral_basis.cartesian)
            result.ecp = ecp
            result.df = None
            if ecp is not None:
                result.topology = replace(
                    result.topology,
                    atoms=tuple(
                        replace(atom, atomic_number=atom.atomic_number - core)
                        for atom, core in zip(
                            result.topology.atoms, state._source.ecp_cores, strict=True
                        )
                    ),
                )
            result.second_options = {
                "backend": backend.device,
                "compiler": batch._stationary_cuda_compiler()
                if backend.device == "cuda"
                else None,
                "device_id": backend.device_id,
            }
            return result
        except Exception:
            if backend is not None:
                backend.close()
            if integral_basis is not None:
                integral_basis.close()
            state._source.close()
            raise

    def validate_current(self) -> None:
        self.contract.validate(self.state)
        if not self.basis._handle:
            raise ValueError("composite Hessian AO owner is closed")
        self.backend.validate_reference(self.problem.reference)
        self.xc_kernel.validate_reference(self.problem.reference)

    def close(self) -> None:
        """Release only response-owned resources, not the borrowed AO/batch."""
        self.backend.close()
        if self.df is not None:
            self.df.close()
        self.integral_basis.close()
        self.state._source.close()

    def __enter__(self) -> typing.Self:
        self.validate_current()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class CompositeUKSResponse(SpinCPKSOperator, CompositeRKSResponse):
    """Coupled spin response sharing the composite integral/grid lifetime owner."""


class _PreparedIntegralWeights:
    """Borrow one response's fixed densities and reuse compiler weight programs.

    Public-to-Cartesian density pullbacks are invariant across shell blocks.
    Only mathematical programs, not shell weights or integral tensors, are
    retained by term count. The factory expires with its source contribution;
    it is never a geometry/state replay cache. MethodIR/TensorIR still owns
    every coefficient, spin factor and density-response product rule.
    """

    def __init__(
        self, operator: CompositeRKSResponse, response: typing.Any, source: str
    ) -> None:
        self.operator = operator
        self.source = source
        self.offsets = np.cumsum((0, *operator.topology.shell_sizes))
        self.blocks: dict[int, typing.Any] = {}
        overlap = source == "overlap_pulay"
        self.density = operator.integral_basis.density(
            operator.state.weighted_density if overlap else operator.state.density
        )
        self.moving = operator.integral_basis.density(
            response.energy_weighted_density_derivative
            if overlap
            else response.density_derivative
        )
        if self.moving.ndim == 2:
            self.moving = self.moving[None]

    def _evaluate(self, slots: tuple | None, *, moving: bool) -> np.ndarray:
        shape = (
            (self.operator.topology.nbf,) * 2
            if slots is None
            else tuple(self.operator.topology.shell_sizes[slot] for slot in slots)
        )
        weights = np.empty(int(np.prod(shape)))
        output = "response_weights" if moving else "weights"
        for tile in self.operator.plan.integral_term_tiles(weights.size, coordinates=1):
            # A Cartesian ffff shell already exceeds one symbolic block. Gather
            # only this tile's indices/feeds; the shell-local output is ephemeral.
            indices = np.array(
                np.unravel_index(np.arange(tile.start, tile.stop), shape)
            )
            if slots is None:
                rows, columns = indices
                feeds = (
                    {
                        "weighted_density": self.density[:, rows, columns],
                        "d_weighted_density": self.moving[:, rows, columns],
                    }
                    if self.source == "overlap_pulay"
                    else {
                        "density_left": self.density[:, rows, columns],
                        "d_density_left": self.moving[:, rows, columns],
                    }
                )
            else:
                indices += self.offsets[list(slots), None]
                first, second, third, fourth = indices
                left, right = (
                    ((first, second), (third, fourth))
                    if self.source == "coulomb"
                    else ((first, third), (second, fourth))
                )
                feeds = {
                    "density_left": self.density[:, left[0], left[1]],
                    "density_right": self.density[:, right[0], right[1]],
                    "d_density_left": self.moving[:, left[0], left[1]],
                    "d_density_right": self.moving[:, right[0], right[1]],
                }
            terms = tile.stop - tile.start
            if terms not in self.blocks:
                self.blocks[terms] = self.operator.plan.integral_block(
                    self.source, terms=terms, coordinates=1
                )
            block = self.blocks[terms]
            program = block.response_weights if moving else block.weights
            weights[tile] = execute(program, feeds).outputs[output]
        return weights.reshape(shape)

    def fixed(self, slots: tuple | None = None) -> np.ndarray:
        """Evaluate only the fixed cotangent needed by the second-integral pass."""
        return self._evaluate(slots, moving=False)

    def moving_weights(self, slots: tuple | None = None) -> np.ndarray:
        """Evaluate only its density-response JVP for the first-integral pass."""
        return self._evaluate(slots, moving=True)


def _composite_integral_hvp(
    operator: CompositeRKSResponse,
    response: typing.Any,
    source: str,
    direction: np.ndarray,
    cache: typing.Any,
    budget_bytes: int,
) -> np.ndarray:
    """Contract public-space stationary weights in a fixed Cartesian workspace."""
    weights = _PreparedIntegralWeights(operator, response, source)
    if source == "coulomb":
        fixed_options = {"eri_shell_weights": weights.fixed}
        moving_options = {"eri_shell_weights": weights.moving_weights}
    else:
        fixed_options = {"pair_weights": weights.fixed()}
        moving_options = {"pair_weights": weights.moving_weights()}
    first = generated_weighted_first_integral_gradient(
        operator.topology, source, cache=cache, **moving_options
    )
    second, _ = generated_weighted_second_integral_hvp(
        operator.topology,
        source,
        direction,
        cache=cache,
        budget_bytes=budget_bytes,
        **operator.second_options,
        **fixed_options,
    )
    return immutable(first + second)


def composite_rks_hvp(
    operator: CompositeRKSResponse,
    direction: typing.Any,
    *,
    cache: typing.Any = ".artifacts",
    integral_budget_bytes: int = 64 << 20,
    solver_options: GMRESOptions | None = None,
) -> CompositeRKSHVPResult:
    """Execute a complete compiler-AD HVP using one implicit nuclear response."""
    if getattr(operator, "cuda_resident", False):
        return operator.hvp(
            direction,
            cache=cache,
            integral_budget_bytes=integral_budget_bytes,
            solver_options=solver_options,
        )
    if operator.backend.device != "cpu":
        raise ValueError(
            "CUDA Hessians require the resident owner; host AD fallback is disabled"
        )
    started = time.perf_counter()
    operator.validate_current()
    vector = checked_direction(direction, len(operator.topology.atoms))
    if solver_options is not None and not isinstance(solver_options, GMRESOptions):
        raise TypeError("solver_options must be GMRESOptions")
    _checked_integral_budget(
        SimpleNamespace(_source=operator.topology), integral_budget_bytes
    )
    initial_grid_statistics = dict(operator.xc_kernel.statistics)
    initial_pairs = initial_grid_statistics["pair_evaluations"]
    if operator.backend.fitted and operator.df is None:
        fitting = DFSecondOrder(
            operator.state,
            operator.integral_basis,
            operator.backend.auxiliary,
            operator.backend.metric_threshold,
            budget_bytes=integral_budget_bytes,
        )
        try:
            fitting.prepare(cache)
            primary = operator.backend.plans[0]
            value = primary.evaluate(
                operator.state.density
                if fitting.spins == 2
                else operator.state.density[0]
            )
            expected = primary.spec.coulomb.coefficient * value.coulomb + (
                primary.spec.exchange.coefficient * value.exchange
                if primary.spec.exchange.present
                else 0.0
            )
            if np.max(abs(fitting.fock() - expected)) > 2e-8:
                raise ValueError("compiler DF/native fitted Fock provenance mismatch")
            operator.df = fitting
        except Exception:
            fitting.close()
            raise
    if operator.df is not None:
        operator.df.check_budget(integral_budget_bytes)
    exchange_terms = compile_ks_execution_plan(operator.plan.method).exchange
    exchange = tuple(
        (
            four_center_eri_operator(
                CoulombKernel(term.operator.replace("-", "_"), float(term.omega))
            ),
            term.coefficient,
        )
        for term in exchange_terms
    )
    exchange_sources = {
        (
            "exact_exchange"
            if term.operator == "full-range"
            else "exchange_" + term.operator.replace("-", "_")
        ): entry[0]
        for term, entry in zip(exchange_terms, exchange, strict=True)
    }
    if operator.df is not None:
        short_fraction = next(
            (
                primitive.coefficient
                for primitive in operator.plan.method.primitives
                if primitive.kind == "range_separated_exchange"
                and primitive.operator == "short-range"
            ),
            None,
        )
        if short_fraction is not None:
            long_operator = exchange_sources["exchange_long_range"]
            exchange = tuple(
                (eri, coefficient - short_fraction)
                for eri, coefficient in exchange
                if eri == long_operator
            )
            exchange_sources["exchange_short_range"] = long_operator
        else:
            # Pure semilocal (J-only) or global hybrid (full-range J+K) DF owns
            # all Coulomb/exchange derivatives inside operator.df.
            exchange = ()

    first_source_work: dict[str, int] = {}

    def perturbation(vector: np.ndarray) -> tuple:
        densities = operator.integral_basis.density(operator.state.density)
        frozen, overlap, work = generated_directional_spin_integral_first_order(
            operator.topology,
            densities,
            vector,
            cache=cache,
            exchange_operators=exchange,
            include_coulomb=operator.df is None,
        )
        for name, count in work.items():
            first_source_work[name] = first_source_work.get(name, 0) + count
        frozen_blocks = operator.integral_basis.matrix(frozen)
        return (
            operator.xc_kernel.public_fock(np.asarray(frozen_blocks))
            + operator.xc_kernel.frozen_fock(vector)
            + (0 if operator.ecp is None else operator.ecp.frozen_fock(vector))
            + (0 if operator.df is None else operator.df.frozen_fock(vector)),
            operator.integral_basis.matrix(overlap),
        )

    response_preconditioner = "none"

    def response_driver(values: tuple) -> typing.Any:
        nonlocal response_preconditioner
        if isinstance(operator, CompositeUKSResponse):
            preconditioner = DiagonalPreconditioner.from_spin_orbital_gaps(
                operator.state.orbital_energies, operator.layout.occupied
            )
            response_preconditioner = (
                "spin-orbital-gap"
                if preconditioner is not None
                else "none-singular-spin-orbital-gap"
            )
            return operator.solve_nuclear(
                *values,
                GMRESOptions() if solver_options is None else solver_options,
                preconditioner=preconditioner,
            )
        preconditioner = DiagonalPreconditioner.from_orbital_gaps(
            operator.problem.reference.orbital_energies, operator.problem.layout
        )
        response_preconditioner = (
            "orbital-gap" if preconditioner is not None else "none-singular-orbital-gap"
        )
        return solve_stationary_nuclear_perturbation(
            operator,
            *values,
            solver=partial(solve, preconditioner=preconditioner),
            options=GMRESOptions() if solver_options is None else solver_options,
        )

    grid_components = {}
    ecp_components = {}
    df_components = {}

    def contribution(context: typing.Any, source: str) -> np.ndarray:
        response = context.response
        if operator.df is not None and source in (
            "coulomb",
            "exchange_short_range",
            "exact_exchange",
        ):
            if not df_components:
                df_components.update(
                    operator.df.hvp(context.direction, response.density_derivative)
                )
            if source == "coulomb":
                return df_components["coulomb"]
            if source == "exact_exchange":
                return df_components["exchange"]
        if source.startswith("ecp_"):
            if not ecp_components:
                moving = response.density_derivative
                ecp_components.update(
                    operator.ecp.hvp(
                        context.direction,
                        operator.state.density.sum(axis=0),
                        moving.sum(axis=0) if moving.ndim == 3 else moving,
                    )
                )
            return ecp_components[source]
        if source.startswith(("xc_", "nonlocal_")):
            if not grid_components:
                grid_components.update(
                    operator.xc_kernel.hvp(
                        context.direction, response.density_derivative
                    )
                )
            return grid_components[source]
        if source in ("one_electron", "coulomb", "overlap_pulay"):
            return _composite_integral_hvp(
                operator,
                response,
                source,
                context.direction,
                cache,
                integral_budget_bytes,
            )
        if source in exchange_sources:
            weights = _PreparedIntegralWeights(operator, response, source)
            first = generated_weighted_first_integral_gradient(
                operator.topology,
                "coulomb",
                eri_shell_weights=weights.moving_weights,
                eri_operator=exchange_sources[source],
                cache=cache,
            )
            second, _ = generated_weighted_second_integral_hvp(
                operator.topology,
                "coulomb",
                context.direction,
                eri_shell_weights=weights.fixed,
                eri_operator=exchange_sources[source],
                cache=cache,
                budget_bytes=integral_budget_bytes,
                **operator.second_options,
            )
            value = first + second
            if operator.df is not None and source == "exchange_short_range":
                value = df_components["exchange"] - value
            return immutable(value)
        if source == "nuclear":
            return nuclear_repulsion_hvp(
                np.asarray([atom.position for atom in operator.topology.atoms]),
                np.asarray([atom.atomic_number for atom in operator.topology.atoms]),
                context.direction,
            )
        raise ValueError(f"unbound composite RKS source {source!r}")

    executor = StationarySecondOrderExecutor(
        operator.plan,
        natoms=len(operator.topology.atoms),
        perturbation=StationaryPerturbationProvider(operator.identity, perturbation),
        response=StationaryResponseDriver(operator.identity, response_driver),
        contributors=tuple(
            StationaryHVPContributor(
                source,
                canonical_hash({"plan": operator.plan.identity, "source": source}),
                lambda context, source=source: contribution(context, source),
            )
            for source in operator.plan.source_names
        ),
    )
    executed = executor.apply(vector)
    response, components, value = (
        executed.response,
        executed.components,
        immutable(executed.value),
    )
    operator.validate_current()
    identity = canonical_hash(
        {
            "plan": operator.plan.identity,
            "state": operator.state.identity.to_payload(),
            "direction": vector.tolist(),
            "value": value.tolist(),
        }
    )
    diagnostics = {
        **executed.diagnostics,
        "derivative_method": "compiler-automatic-differentiation",
        "public_calculator_endpoint": False,
        "backend": operator.backend.device,
        "spin": operator.state.identity.spin,
        "representation": operator.basis.representation,
        "first_integral_backend": "cpu",
        **{"first_source_" + name: count for name, count in first_source_work.items()},
        "second_integral_backend": operator.backend.device,
        "grid_ad_backend": "cpu",
        "ecp_ad_backend": "cpu" if operator.ecp is not None else None,
        "ecp_owner_work": None
        if operator.ecp is None
        else dict(operator.ecp.statistics),
        "df_integral_ad_backend": "cpu" if operator.df is not None else None,
        "density_fitting": "full-rank-full-range-jk-plus-exact-lr"
        if operator.df is not None
        else "none",
        "df_metric_threshold": operator.backend.metric_threshold
        if operator.df is not None
        else None,
        "execution_residency": "host",
        "nuclear_response_solves": 1,
        "response_preconditioner": response_preconditioner,
        "displaced_scf_evaluations": 0,
        "response_residual_norm": response.solve_result.residual_norm,
        "response_iterations": response.solve_result.iterations,
        **{
            "grid_" + name: operator.xc_kernel.statistics[name]
            - initial_grid_statistics[name]
            for name in (
                "actions",
                "point_kernel_builds",
                "point_kernel_reuses",
                "point_kernel_fallbacks",
            )
        },
        "grid_point_kernel_bytes": operator.xc_kernel.statistics["point_kernel_bytes"],
        "grid_point_kernel_reserved_bytes": operator.xc_kernel.statistics[
            "point_kernel_reserved_bytes"
        ],
        "source_names": operator.plan.source_names,
        "pair_evaluations": operator.xc_kernel.statistics["pair_evaluations"]
        - initial_pairs,
        "assembly_seconds": time.perf_counter() - started,
    }
    return CompositeRKSHVPResult(
        immutable(vector),
        value,
        MappingProxyType(components),
        identity,
        MappingProxyType(diagnostics),
    )


def composite_rks_hessian(
    operator: CompositeRKSResponse,
    *,
    cache: typing.Any = ".artifacts",
    integral_budget_bytes: int = 64 << 20,
    output_budget_bytes: int = 64 << 20,
    solver_options: GMRESOptions | None = None,
) -> RKSHessianResult:
    """Assemble raw Cartesian columns; never symmetrize or project errors away."""
    if getattr(operator, "cuda_resident", False):
        return operator.matrix(
            cache=cache,
            integral_budget_bytes=integral_budget_bytes,
            output_budget_bytes=output_budget_bytes,
            solver_options=solver_options,
        )
    if operator.backend.device != "cpu":
        raise ValueError(
            "CUDA Hessians require the resident owner; host AD fallback is disabled"
        )
    started = time.perf_counter()
    natom = len(operator.topology.atoms)
    coordinates = 3 * natom
    if type(output_budget_bytes) is not int or not 0 < output_budget_bytes < 2**63:
        raise ValueError("output_budget_bytes must be a positive int64 byte count")
    if 2 * coordinates**2 * 8 > output_budget_bytes:
        raise ValueError("full Hessian publication exceeds output_budget_bytes")
    matrix = np.empty((coordinates, coordinates))
    residuals = []
    iterations = []
    first_source_work: dict[str, int] = {}
    initial_grid_statistics = dict(operator.xc_kernel.statistics)
    for coordinate in range(coordinates):
        direction = np.zeros((natom, 3))
        direction.reshape(-1)[coordinate] = 1
        result = composite_rks_hvp(
            operator,
            direction,
            cache=cache,
            integral_budget_bytes=integral_budget_bytes,
            solver_options=solver_options,
        )
        matrix[:, coordinate] = result.value.reshape(-1)
        residuals.append(result.diagnostics["response_residual_norm"])
        iterations.append(result.diagnostics["response_iterations"])
        for name, count in result.diagnostics.items():
            if name.startswith("first_source_"):
                first_source_work[name] = first_source_work.get(name, 0) + count
    diagnostics = {
        "derivative_method": "compiler-automatic-differentiation",
        "public_calculator_endpoint": False,
        "backend": operator.backend.device,
        "spin": operator.state.identity.spin,
        "representation": operator.basis.representation,
        "first_integral_backend": "cpu",
        **first_source_work,
        "second_integral_backend": operator.backend.device,
        "grid_ad_backend": "cpu",
        "ecp_ad_backend": "cpu" if operator.ecp is not None else None,
        "ecp_owner_work": None
        if operator.ecp is None
        else dict(operator.ecp.statistics),
        "df_integral_ad_backend": "cpu" if operator.df is not None else None,
        "density_fitting": "full-rank-full-range-jk-plus-exact-lr"
        if operator.df is not None
        else "none",
        "df_metric_threshold": operator.backend.metric_threshold
        if operator.df is not None
        else None,
        "execution_residency": "host",
        "posthoc_symmetrization": False,
        "nuclear_response_solves": coordinates,
        "displaced_scf_evaluations": 0,
        "raw_symmetry_error": float(np.max(abs(matrix - matrix.T))),
        "response_residual_norms": tuple(residuals),
        "response_iterations": sum(iterations),
        "response_iterations_per_coordinate": tuple(iterations),
        **{
            "grid_" + name: operator.xc_kernel.statistics[name]
            - initial_grid_statistics[name]
            for name in (
                "actions",
                "point_kernel_builds",
                "point_kernel_reuses",
                "point_kernel_fallbacks",
            )
        },
        "grid_point_kernel_bytes": operator.xc_kernel.statistics["point_kernel_bytes"],
        "grid_point_kernel_reserved_bytes": operator.xc_kernel.statistics[
            "point_kernel_reserved_bytes"
        ],
        "source_names": operator.plan.source_names,
        "pair_evaluations": operator.xc_kernel.statistics["pair_evaluations"],
        "assembly_seconds": time.perf_counter() - started,
    }
    identity = canonical_hash(
        {
            "plan": operator.plan.identity,
            "state": operator.state.identity.to_payload(),
            "operator": operator.identity,
            "matrix": matrix.tolist(),
        }
    )
    return RKSHessianResult(immutable(matrix), identity, MappingProxyType(diagnostics))
