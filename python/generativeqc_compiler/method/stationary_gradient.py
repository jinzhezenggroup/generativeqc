"""Generated stationary mean-field source contractions (#163 B2.1).

This is a compiler/diagnostic boundary, not a molecular force implementation.
The stationary envelope supplies the Hamiltonian and overlap constraint that
an XC-only MethodIR cannot infer. Existing TensorIR AD generates integral
source weights; neither SCF iterations nor the supplied D/W are differentiated.
Native state/provider binding and complete CPU/CUDA endpoints remain separate.
"""

from __future__ import annotations

import typing
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from fractions import Fraction

from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    constant,
    einsum,
    input_tensor,
    reduce_sum,
    transpose_program,
)
from generativeqc_compiler.xc.density_work import DENSITY_WORK_DOMAIN
from generativeqc_compiler.xc.host_range_point import DOMAIN as RANGE_WORK_DOMAIN
from generativeqc_compiler.xc.libxc_work import LIBXC_WORK_DOMAIN

from .nonlocal_correlation import NonlocalCorrelationPrimitive
from .spec import (
    ExactExchangePrimitive,
    MethodIR,
    RangeSeparatedExchangePrimitive,
    SemilocalXCPrimitive,
    UnsupportedMethod,
)
from .typecheck import BackendCapability, verify_method_ir

VERSION = "stationary-gradient-plan-v3"
SCF_POINT_MODEL = "semilocal-scaled-v1/pbe-spin-c2-1e-18"

COMPOSITE_STATIONARY_EXTERNAL_SOURCES = (
    "exchange_short_range",
    "exchange_long_range",
    "nonlocal_ao",
    "nonlocal_grid",
    "nonlocal_weight",
)

_STATIONARY_GRADIENT_CAPABILITY = BackendCapability(
    "stationary-gradient-plan",
    ("float64",),
    ("unpolarized", "polarized"),
    (1,),
    ("rho", "sigma", "tau"),
    (
        "semilocal-xc",
        "full-range-exchange",
        "short-range-exchange",
        "long-range-exchange",
        "nonlocal-correlation",
    ),
)


@dataclass(frozen=True)
class StationaryMeanField:
    """Explicit mathematical envelope; no native-owner or solve-epoch tokens.

    Restricted D and W already include occupation two. Unrestricted inputs
    contain separately occupation-weighted alpha/beta blocks. This contract
    does not certify that any supplied arrays are a converged physical state.
    """

    point_model: str
    hamiltonian: str = "all-electron"
    coulomb: str = "direct-full-range"
    occupations: str = "fixed-integer"
    topology_policy: str = "stable-explicit-grid-v1"
    dtype: str = "float64"

    def __post_init__(self) -> None:
        if self.point_model not in (
            "interior-v1",
            SCF_POINT_MODEL,
            LIBXC_WORK_DOMAIN,
            DENSITY_WORK_DOMAIN,
            RANGE_WORK_DOMAIN,
            "libxc-7.0/work-mgga-v1/smooth-lr-a1.35-order16",
        ):
            raise UnsupportedMethod("unsupported XC point-model contract")
        if self.hamiltonian not in ("all-electron", "scalar-semilocal-ecp"):
            raise UnsupportedMethod("unsupported stationary hamiltonian contract")
        if self.coulomb not in ("direct-full-range", "density-fitted-full-rank"):
            raise UnsupportedMethod("unsupported stationary coulomb contract")
        supported = {
            "occupations": "fixed-integer",
            "topology_policy": "stable-explicit-grid-v1",
            "dtype": "float64",
        }
        for name, value in supported.items():
            if getattr(self, name) != value:
                raise UnsupportedMethod(f"unsupported stationary {name} contract")


@dataclass(frozen=True)
class GradientSource:
    """Required derivative source and the part of its chain owned upstream."""

    name: str
    primitive: str
    geometric_sources: tuple[str, ...]


_SOURCES = (
    GradientSource("one_electron", "one_electron", ("ao_center", "nuclear_center")),
    GradientSource("coulomb", "coulomb", ("all_eri_centers",)),
    GradientSource("xc_ao", "semilocal_xc", ("ao_center",)),
    GradientSource("xc_grid", "semilocal_xc", ("grid_point",)),
    GradientSource("xc_weight", "semilocal_xc", ("partition_weight",)),
    GradientSource("overlap_pulay", "overlap_constraint", ("ao_center",)),
    GradientSource("nuclear", "nuclear_repulsion", ("nuclear_center",)),
)
_NONLOCAL_SOURCES = (
    GradientSource("nonlocal_ao", "nonlocal_correlation", ("ao_center",)),
    GradientSource("nonlocal_grid", "nonlocal_correlation", ("grid_point",)),
    GradientSource("nonlocal_weight", "nonlocal_correlation", ("partition_weight",)),
)
_INTEGRAL_SOURCES = ("one_electron", "coulomb", "overlap_pulay")
_RANGE_EXCHANGE_SOURCE = {
    "short-range": "exchange_short_range",
    "long-range": "exchange_long_range",
}
_ECP_SOURCES = (
    GradientSource("ecp_local", "ecp_local_residual", ("ao_center", "ecp_center")),
    GradientSource(
        "ecp_nonlocal", "ecp_projector_residual", ("ao_center", "ecp_center")
    ),
)


def _positive(value: typing.Any, name: typing.Any) -> typing.Any:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _input(
    name: typing.Any, indices: typing.Any, *, differentiable: typing.Any = False
) -> typing.Any:
    return input_tensor(
        name, TensorSpec(tuple(indices), role="input", differentiable=differentiable)
    )


def ordered_component_sum(
    atoms: int, sources: tuple[str, ...], provenance: dict[str, typing.Any]
) -> Program:
    """Build the common unit-weight stationary sum in provider-independent order."""
    atom = Index("a", IndexSpace("atoms", "batch", atoms))
    axis = Index("x", IndexSpace("cartesian", "batch", 3))
    nodes = [_input(name, (atom, axis)) for name in sources]
    return Program(
        {"gradient": add(*nodes, coefficients=(1,) * len(nodes))},
        provenance=provenance,
    )


def _unit_seeded_weight(primal: typing.Any) -> typing.Any:
    """Specialize the generated scalar-objective VJP at its exact unit seed.

    This is SSA substitution, not another AD rule. Rebuilding through Node's
    validated constructor preserves the existing TensorIR semantics. Dead
    integral values and the external cotangent seed disappear from the program.
    """
    reverse = transpose_program(primal, ("energy",), inputs=("integrals",))
    mapped = {}
    for node in reverse.program.live_nodes:
        if node.op == "input" and node.attrs["name"] == "bar_energy":
            mapped[node] = constant(
                (1,), replace(node.spec, role="constant", differentiable=False)
            )
        else:
            mapped[node] = replace(node, inputs=tuple(mapped[n] for n in node.inputs))
    return mapped[reverse.program.outputs["bar_integrals"]]


@dataclass(frozen=True)
class IntegralGradientBlock:
    """Executable, bounded ordered-element contraction, before atom scatter.

    ``integral_derivatives[t,q]`` holds only one provider tile and one coordinate
    block. The caller supplies full ordered AO-pair/quartet tuples, not packed
    tuples with implicit symmetry multiplicities. No global AO-rank-four
    cotangent or coordinate-by-integral Jacobian is requested by this interface.
    """

    source: str
    plan_identity: str
    objective: Program
    weights: Program
    contraction: Program

    @property
    def identity(self) -> typing.Any:
        return canonical_hash(
            {
                "plan": self.plan_identity,
                "source": self.source,
                "objective": self.objective.logical_hash,
                "weights": self.weights.logical_hash,
                "contraction": self.contraction.logical_hash,
            }
        )


@dataclass(frozen=True)
class StationaryGradientPlan:
    """One stationary plan for semilocal and range-exchange MethodIR sources.

    Construction represents a complete inventory, not complete executable
    geometric providers. Integral contractions and the final reduction are
    generated here; XC/grid derivatives, atom scatter and native state binding
    still come from independently qualified consumers. Public admission must
    separately verify the complete executable provider inventory.
    """

    method: MethodIR
    mean_field: StationaryMeanField

    def __post_init__(self) -> None:
        if not isinstance(self.method, MethodIR):
            raise TypeError("stationary gradient requires resolved MethodIR")
        if not isinstance(self.mean_field, StationaryMeanField):
            raise TypeError(
                "stationary gradient requires an explicit mean-field envelope"
            )
        semilocal = tuple(
            p for p in self.method.primitives if type(p) is SemilocalXCPrimitive
        )
        ranges = tuple(
            p
            for p in self.method.primitives
            if type(p) is RangeSeparatedExchangePrimitive
        )
        exchange = tuple(
            p for p in self.method.primitives if type(p) is ExactExchangePrimitive
        )
        nonlocal_primitives = tuple(
            p for p in self.method.primitives if type(p) is NonlocalCorrelationPrimitive
        )
        if (
            len(semilocal) != 1
            or len(exchange) > 1
            or len(nonlocal_primitives) > 1
            or len(self.method.primitives)
            != len(semilocal) + len(ranges) + len(exchange) + len(nonlocal_primitives)
        ):
            raise UnsupportedMethod(
                "required primitive has no stationary-gradient rule"
            )
        # A plan describes additive primitive derivatives, not backend admission.
        # Runtime owners must qualify the complete source inventory separately;
        # a functional-name check here would erase otherwise valid compositions.
        verify_method_ir(
            self.method,
            capability=_STATIONARY_GRADIENT_CAPABILITY,
            dtype=self.mean_field.dtype,
            derivative_order=1,
        )
        required = {"energy-density", "feature-gradient"}
        if not required <= set(semilocal[0].derivative_capabilities):
            raise UnsupportedMethod("required XC feature derivative is unavailable")
        if (
            exchange
            and "eri-first-derivative" not in exchange[0].derivative_capabilities
        ):
            raise UnsupportedMethod("required exchange ERI derivative is unavailable")
        if any(
            "nuclear-gradient" not in primitive.derivative_capabilities
            for primitive in ranges
        ):
            raise UnsupportedMethod(
                "required range-exchange nuclear derivative is unavailable"
            )
        if (
            nonlocal_primitives
            and "nuclear-gradient" not in nonlocal_primitives[0].derivative_capabilities
        ):
            raise UnsupportedMethod(
                "required nonlocal-correlation nuclear derivative is unavailable"
            )

    @property
    def exchange(self) -> typing.Any:
        """Full-range exchange only; a single SR/LR node is not a global hybrid."""
        return next(
            (p for p in self.method.primitives if type(p) is ExactExchangePrimitive),
            None,
        )

    @property
    def range_exchange_primitives(self) -> typing.Any:
        """Return the canonical SR/LR exchange nodes owned by MethodIR."""
        return tuple(
            primitive
            for primitive in self.method.primitives
            if type(primitive) is RangeSeparatedExchangePrimitive
        )

    @property
    def range_exchange_sources(self) -> typing.Any:
        return tuple(
            GradientSource(
                _RANGE_EXCHANGE_SOURCE[primitive.operator],
                primitive.operator + "-exchange",
                ("all_eri_centers",),
            )
            for primitive in self.range_exchange_primitives
        )

    def range_exchange_primitive(self, source: typing.Any) -> typing.Any:
        """Resolve one source to its exact MethodIR coefficient/operator/omega."""
        for primitive in self.range_exchange_primitives:
            if _RANGE_EXCHANGE_SOURCE[primitive.operator] == source:
                return primitive
        raise ValueError("source is not a range-exchange gradient primitive")

    @property
    def sources(self) -> typing.Any:
        base = (*_SOURCES[:2], *self.range_exchange_sources, *_SOURCES[2:])
        sources = (
            (
                replace(base[0], primitive="kinetic_effective_charge_attraction"),
                *_ECP_SOURCES,
                *base[1:-1],
                replace(base[-1], primitive="effective_charge_nuclear_repulsion"),
            )
            if self.mean_field.hamiltonian == "scalar-semilocal-ecp"
            else base
        )
        if self.exchange is not None:
            sources = (
                *sources[:2],
                GradientSource(
                    "exact_exchange", "exact_exchange", ("all_eri_centers",)
                ),
                *sources[2:],
            )
        if not any(
            type(p) is NonlocalCorrelationPrimitive for p in self.method.primitives
        ):
            return sources
        result = []
        for source in sources:
            result.append(source)
            if source.name == "xc_weight":
                result.extend(_NONLOCAL_SOURCES)
        return tuple(result)

    @property
    def source_names(self) -> typing.Any:
        return tuple(source.name for source in self.sources)

    @property
    def external_source_names(self) -> tuple[str, ...]:
        """Separate range/nonlocal/ECP providers from primary stationary sources."""
        primary = {source.name for source in _SOURCES} | {"exact_exchange"}
        return tuple(source for source in self.source_names if source not in primary)

    @property
    def spin_blocks(self) -> typing.Any:
        return 2 if self.method.spin == "polarized" else 1

    def to_payload(self) -> typing.Any:
        payload = {
            "schema": VERSION
            if self.exchange is None
            else "stationary-gradient-plan-v2/global-hybrid",
            "method": self.method.semantic_payload(),
            "mean_field": asdict(self.mean_field),
            "sources": [asdict(source) for source in self.sources],
            "convention": "gradient in Eh/bohr; force is its negative",
            "density_convention": "occupation-weighted; sum alpha/beta for Coulomb",
            "integral_layout": "full ordered tuples; no implicit symmetry factors",
            "xc_coefficients": "already applied inside the resolved semilocal primitive",
            "nonlocal_chain_rule": (
                "AO-center, grid-point, and partition-weight sources are distinct "
                "and must each be consumed exactly once"
            ),
        }

        if self.range_exchange_primitives:
            payload["schema"] = "stationary-gradient-plan-v3/range-separated-hybrid"
            payload["range_exchange"] = (
                "ordered (i,k|j,l); density pairs (i,j)*(k,l); "
                "RKS -a/4, UKS same-spin -a/2; omega held fixed"
            )
        return payload

    @property
    def identity(self) -> typing.Any:
        """Mathematics only; backend artifacts and live leases have other owners."""
        return canonical_hash(self.to_payload())

    def require_native_endpoint(self, backend: typing.Any) -> None:
        """A generated plan alone never grants a complete molecular capability."""
        if backend not in ("cpu", "cuda"):
            raise ValueError("unknown stationary-gradient backend")
        raise NotImplementedError(
            f"complete {backend} stationary gradients require native state/provider "
            "binding and independent XC/grid/endpoint qualification (#163 B2.2/C)"
        )

    def integral_block(
        self,
        source: typing.Any,
        *,
        terms: typing.Any,
        coordinates: typing.Any = 3,
        max_elements: typing.Any = 65536,
        differentiate_densities: bool = False,
        mixed_density_fitted_correction: bool = False,
    ) -> typing.Any:
        """Generate dL/dI and its contraction with a bounded derivative tile.

        L_h = sum_t D_total[t] h[t]
        L_J = 1/2 sum_t D_total_left[t] D_total_right[t] (ab|cd)[t]
        L_S = -sum_t W_total[t] S[t]

        In the J block each t denotes an ordered quartet: left/right densities
        are the corresponding (ab)/(cd) entries. In the h/S blocks t denotes an
        ordered pair. Providers remain responsible for correct center mapping.
        Only I is differentiated by this first-order block. Setting
        ``differentiate_densities`` preserves D/W as differentiable inputs for
        a later weight JVP; it never differentiates an SCF iteration. D/W must
        come from a validated stationary owner at native endpoint binding.
        ``mixed_density_fitted_correction`` changes only the LR weight to
        (a_long-a_short): full-range fitted exchange is supplied by a separate
        native owner. It does not evaluate exact SR in place of fitted exchange.
        """
        range_primitive = None
        if source in tuple(s.name for s in self.range_exchange_sources):
            range_primitive = self.range_exchange_primitive(source)
        elif (
            source
            not in (
                *_INTEGRAL_SOURCES,
                *(s.name for s in _ECP_SOURCES),
                "exact_exchange",
            )
            or source not in self.source_names
        ):
            raise ValueError("source is not an integral-gradient primitive")
        _positive(terms, "terms")
        _positive(coordinates, "coordinates")
        _positive(max_elements, "max_elements")
        if type(differentiate_densities) is not bool:
            raise TypeError("differentiate_densities must be bool")
        if type(mixed_density_fitted_correction) is not bool:
            raise TypeError("mixed_density_fitted_correction must be bool")
        range_coefficient = range_primitive.coefficient if range_primitive else None
        if mixed_density_fitted_correction:
            primitives = {
                primitive.operator: primitive
                for primitive in self.range_exchange_primitives
            }
            if (
                range_primitive is None
                or range_primitive.operator != "long-range"
                or set(primitives) != {"short-range", "long-range"}
                or primitives["short-range"].omega != range_primitive.omega
            ):
                raise ValueError(
                    "mixed fitted correction requires a matched SR/LR graph"
                )
            range_coefficient -= primitives["short-range"].coefficient
            if range_coefficient == 0:
                raise ValueError("mixed fitted correction must be nonzero")
        # Gate before generating any shape-sized AD constants or executing data.
        if terms * (coordinates + 2 * self.spin_blocks + 4) > max_elements:
            raise ValueError("integral-gradient block exceeds the element budget")
        t = Index("t", IndexSpace("ordered_terms", "batch", terms))
        s = Index("s", IndexSpace("density_spin", "spin", self.spin_blocks))
        q = Index("q", IndexSpace("coordinate_block", "batch", coordinates))
        integrals = _input("integrals", (t,), differentiable=True)
        left_name = "weighted_density" if source == "overlap_pulay" else "density_left"
        # Opt-in typing preserves existing first-gradient artifact identities
        # while allowing HVP consumers to differentiate this same weight DAG.
        left_input = _input(left_name, (s, t), differentiable=differentiate_densities)
        if source == "exact_exchange":
            energy = einsum(
                "st,st,t->",
                left_input,
                _input("density_right", (s, t), differentiable=differentiate_densities),
                integrals,
                coefficient=self.exchange.fock_coefficient(self.method.spin) / 2,
            )
        elif range_primitive is not None:
            assert range_coefficient is not None
            # For an ordered exchange quartet (i,k|j,l), callers bind the two
            # density inputs to (i,j) and (k,l). RKS total density carries
            # occupation two; UKS keeps alpha/beta separate and has no cross-spin
            # exchange. These are the same coefficients as fixed-density Fock:
            # Ex_RKS=-a/4 DD(ik|jl), Ex_UKS=-a/2 sum_s D_sD_s(ik|jl).
            right = _input(
                "density_right", (s, t), differentiable=differentiate_densities
            )
            factor = -range_coefficient * (
                Fraction(1, 2) if self.spin_blocks == 2 else Fraction(1, 4)
            )
            energy = einsum(
                "st,st,t->", left_input, right, integrals, coefficient=factor
            )
        else:
            left = reduce_sum(left_input, (0,))
            if source == "coulomb":
                right = reduce_sum(
                    _input(
                        "density_right", (s, t), differentiable=differentiate_densities
                    ),
                    (0,),
                )
                energy = einsum(
                    "t,t,t->", left, right, integrals, coefficient=Fraction(1, 2)
                )
            else:
                factor = -1 if source == "overlap_pulay" else 1
                energy = einsum("t,t->", left, integrals, coefficient=factor)
        provenance = {"stationary_plan": self.identity, "source": source}
        objective = Program({"energy": energy}, provenance=provenance)
        weight = _unit_seeded_weight(objective)
        weights = Program({"weights": weight}, provenance=provenance)
        gradient = einsum("t,tq->q", weight, _input("integral_derivatives", (t, q)))
        contraction = Program({"gradient": gradient}, provenance=provenance)
        return IntegralGradientBlock(
            source, self.identity, objective, weights, contraction
        )

    def validate_source_coverage(
        self,
        *,
        sources: typing.Any = None,
        combined_two_electron: bool = False,
    ) -> tuple[str, ...]:
        """Validate complete source coverage without constructing reduction IR.

        Native/AOT reductions need the same fail-closed coverage gate as the
        generated TensorIR sum, but do not need to regenerate that program.
        """
        if type(combined_two_electron) is not bool:
            raise TypeError("combined_two_electron must be bool")
        if combined_two_electron and self.range_exchange_sources:
            raise ValueError(
                "combined two-electron reduction requires full-range sources"
            )
        # This is an explicit realization of the same unit-weight source sum.
        # The provider computes J'+K' with the canonical MethodIR coefficients;
        # neither independent source can be relabelled or silently padded.
        expected = (
            tuple(
                "two_electron" if name == "coulomb" else name
                for name in self.source_names
                if not (combined_two_electron and name == "exact_exchange")
            )
            if combined_two_electron
            else self.source_names
        )
        sources = expected if sources is None else tuple(sources)
        if any(not isinstance(name, str) for name in sources):
            raise TypeError("gradient source names must be strings")
        if len(sources) != len(set(sources)):
            raise ValueError("duplicate gradient source")
        if set(sources) != set(expected):
            raise ValueError("incomplete or unknown gradient source coverage")
        return expected

    def reduction_program(
        self,
        *,
        atoms: typing.Any,
        sources: typing.Any = None,
        combined_two_electron: bool = False,
    ) -> typing.Any:
        """Generate a complete unit-weight sum after validating source coverage.

        Inputs are already atom-scattered gradients, including MethodIR XC
        coefficients. Reweighting them here would double count those terms.
        """
        _positive(atoms, "atoms")
        expected = self.validate_source_coverage(
            sources=sources, combined_two_electron=combined_two_electron
        )
        return ordered_component_sum(
            atoms,
            expected,
            {
                "stationary_plan": self.identity,
                "role": "component-reduction",
                **(
                    {"integral_layout": "combined-two-electron"}
                    if combined_two_electron
                    else {}
                ),
            },
        )

    def reduce_diagnostic(
        self,
        components: typing.Any,
        *,
        atoms: typing.Any,
        max_bytes: typing.Any = 8 * 1024 * 1024,
    ) -> typing.Any:
        """Strict CPU-interpreter diagnostic; never certifies public forces.

        The existing interpreter checks shape, FP64 dtype, finite values and
        logical retained-byte budget. It returns detached arrays transactionally.
        Live owner/provider checks belong to the native consumer, not this API.
        """
        if not isinstance(components, Mapping):
            raise TypeError("gradient components must be a mapping")
        program = self.reduction_program(atoms=atoms, sources=components.keys())
        from generativeqc_compiler.tensor import execute

        return execute(program, components, max_bytes=max_bytes).outputs["gradient"]
