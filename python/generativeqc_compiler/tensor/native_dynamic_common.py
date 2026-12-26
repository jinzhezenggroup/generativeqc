"""Shared symbolic-extent, arena, GEMM, and admission helpers for dynamic TensorIR lowering.

This module owns the backend-neutral parts of runtime-shaped TensorIR native
code generation (previously embedded inside ``tools/generate_rccsd_native.py``).
It stays strictly stdlib + ``generativeqc_compiler.tensor`` so build-time
generators can run under ``python -S`` without NumPy or runtime packages.
"""

from __future__ import annotations

import typing
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from .cuda_gemm import gemm_contract
from .gemm_lowering import match_direct_gemm
from .materialization import plan_materializations
from .native_arena import SymbolicArenaPlan, plan_symbolic_arena
from .optimize import prepare_for_backend
from .precision import PrecisionSchedule, describe_precision
from .program import Program

if typing.TYPE_CHECKING:
    import argparse
    from collections.abc import Iterable

    from .ir import Node
    from .types import Index, TensorSpec

REPRESENTATIVE = (2, 3)
REPRESENTATIVE_ORBITALS = sum(REPRESENTATIVE)
# Representative occupied/virtual ratio used solely for pricing symbolic
# runtime-shape materialization candidates (REPRESENTATIVE=(2, 3) has v < o^2
# and would misclassify O(V^4) elimination as a work regression).
MATERIALIZATION_EVALUATION_EXTENTS = {"occupied": 4, "virtual": 16}

DEFAULT_INPUT_NAMES = (
    "foo",
    "fov",
    "fvv",
    "ovov",
    "ovvo",
    "oovv",
    "ovvv",
    "ovoo",
    "oooo",
    "vvvv",
    "d1",
    "d2",
    "t1",
    "t2",
)

TRIPLES_RESPONSE_INPUTS = (
    "ovvv",
    "ovoo",
    "ovov",
    "fov",
    "t1",
    "t2",
    "eps_o",
    "eps_v",
)

_cross_size_arena = ContextVar("native_cross_size_arena", default=False)


def prepare_production(
    program: Program,
    backend: str,
    *,
    preserve_reduction_order: bool = False,
) -> Program:
    """Apply the shared backend preparation and materialization passes before lowering."""
    prepared = prepare_for_backend(
        program,
        backend,
        preserve_reduction_order=preserve_reduction_order,
    )
    if (
        not preserve_reduction_order
        and prepared.provenance.get("precision_execution") is None
    ):
        plan = plan_materializations(
            prepared,
            allow_reassociation=True,
            evaluation_extents=MATERIALIZATION_EVALUATION_EXTENTS,
        )
        if plan.program.logical_hash != prepared.logical_hash:
            prepared = prepare_for_backend(
                plan.program,
                backend,
                preserve_reduction_order=preserve_reduction_order,
            )
    return prepared


def reassociated_independent(program: Program, backend: str) -> Program:
    """Lower separately expanded equations with bounded-degree contractions.

    Output-driven ordering avoids retaining all independent contraction branches
    at one dependency level. Runtime admission keeps the strict schedule when
    its symbolic-shape arena is smaller, including extreme occupied/virtual ratios.
    """
    prepared = prepare_production(program, backend)
    return Program(
        prepared.outputs,
        provenance={**prepared.provenance, "native_execution_order": "dependencies"},
    )


def execution_nodes(program: Program) -> tuple[typing.Any, ...]:
    """Return the selected topological execution order for dynamic emission."""
    if program.provenance.get("native_execution_order") == "dependencies":
        return program.dependency_order
    return program.live_nodes


def prepare_program_indices(program: Program) -> dict[int, str]:
    """Assign sequential emission indices and C++ SSA names to live nodes."""
    names: dict[int, str] = {}
    for number, node in enumerate(execution_nodes(program)):
        object.__setattr__(node, "_emit_index", number)
        names[number] = f"n{number}"
    return names


def _kind(index: Index) -> str:
    kind = index.space.kind
    if kind not in ("occupied", "virtual") or index.start != 0:
        raise ValueError(f"unsupported RCCSD index domain: {index}")
    return kind


def dim_expr(index: Index) -> str:
    """Map a TensorIR index domain to its runtime C++ extent identifier."""
    if index.space.kind in ("occupied", "virtual") and index.space.spin in (
        "alpha",
        "beta",
    ):
        if index.start != 0 or index.stop != index.space.size:
            raise ValueError(f"unsupported unrestricted index slice: {index}")
        if index.space.name.startswith(("tile_", "moment_")):
            if index.space.size != 1:
                raise ValueError("native unrestricted triples require singleton tiles")
            return "tile_extent"
        return ("o" if index.space.kind == "occupied" else "v") + (
            "a" if index.space.spin == "alpha" else "b"
        )
    if index.space.kind == "orbital" and index.space.spin in ("alpha", "beta"):
        spin = "a" if index.space.spin == "alpha" else "b"
        bounds = (index.start, index.stop)
        if index.space.size != 6:
            raise ValueError(
                "native unrestricted full frames use the 3/3 representative"
            )
        if bounds == (0, 3):
            return f"o{spin}"
        if bounds == (3, 6):
            return f"v{spin}"
        if bounds == (0, 6):
            return f"n{spin}"
        raise ValueError(f"unsupported unrestricted full-frame slice: {index}")
    if index.space.kind in ("occupied", "virtual"):
        return "o" if _kind(index) == "occupied" else "v"
    if index.space.kind == "batch":
        return "q"
    if (
        index.space.kind == "pair"
        and index.space.name == "occupied_pairs"
        and index.start == 0
        and index.stop == index.space.size
    ):
        return "occupied_pairs"
    if index.space.kind == "orbital" and index.space.size == REPRESENTATIVE_ORBITALS:
        bounds = (index.start, index.stop)
        if bounds == (0, REPRESENTATIVE[0]):
            return "o"
        if bounds == (REPRESENTATIVE[0], REPRESENTATIVE_ORBITALS):
            return "v"
        if bounds == (0, REPRESENTATIVE_ORBITALS):
            return "n"
    raise ValueError(f"unsupported runtime-shape RCCSD index domain: {index}")


def uses_occupied_pairs(program: Program) -> bool:
    """Return True if any live tensor uses the triangular occupied-pair extent."""
    return any(
        index.space.kind == "pair"
        and index.space.name == "occupied_pairs"
        and dim_expr(index) == "occupied_pairs"
        for node in program.live_nodes
        for index in node.spec.indices
    )


def occupied_pair_declaration(*, checked: bool) -> str:
    """Divide before multiplying, admitting the triangular extent without wrap."""
    extent = (
        "o%2?checked_mul(o,o/2+1):checked_mul(o/2,checked_add(o,1))"
        if checked
        else "o%2?o*(o/2+1):(o/2)*(o+1)"
    )
    return f"  const std::size_t occupied_pairs={extent};"


def size_expr(spec: TensorSpec) -> str:
    """Emit a checked host element-count expression for a tensor specification."""
    if not spec.indices:
        return "1"
    return "checked_product({" + ",".join(dim_expr(i) for i in spec.indices) + "})"


def device_size_expr(spec: TensorSpec) -> str:
    """Emit an unchecked device element-count expression after host admission."""
    if not spec.indices:
        return "1"
    return "*".join(dim_expr(i) for i in spec.indices)


def fraction_literal(value: tuple[int, int]) -> str:
    """Render an exact rational numerator/denominator pair as a C++ FP64 literal."""
    num, den = value
    if den == 1:
        return f"{num}.0"
    return f"({num}.0/{den}.0)"


def default_input_access(name: str, *, cuda: bool = False) -> str:
    """Resolve default struct-member access for conventional RCCSD inputs."""
    if name not in DEFAULT_INPUT_NAMES:
        raise ValueError(f"unexpected RCCSD input {name!r}")
    return f"s.{name}" if cuda else f"inputs.{name}"


def label_dims(node: typing.Any) -> dict[typing.Any, str]:
    """Map every einsum label on ``node`` to its validated runtime extent symbol."""
    result: dict[typing.Any, str] = {}
    for operand, labels in zip(node.inputs, node.attrs["labels"], strict=True):
        for index, label in zip(operand.spec.indices, labels, strict=True):
            dim = dim_expr(index)
            previous = result.setdefault(label, dim)
            if previous != dim:
                raise ValueError("einsum label crosses incompatible runtime domains")
    return result


def flat_index(labels: tuple[typing.Any, ...], spec: TensorSpec) -> str:
    """Emit a row-major linear offset expression from einsum loop variables."""
    if not labels:
        return "0"
    expression = f"l{labels[0]}"
    for label, index in zip(labels[1:], spec.indices[1:], strict=True):
        expression = f"({expression}*{dim_expr(index)}+l{label})"
    return expression


def flat_coords(coords: list[str], spec: TensorSpec) -> str:
    """Emit a row-major linear offset expression from explicit coordinate strings."""
    if not coords:
        return "0"
    expression = coords[0]
    for coord, index in zip(coords[1:], spec.indices[1:], strict=True):
        expression = f"({expression}*{dim_expr(index)}+{coord})"
    return expression


def runtime_bound(value: int, index: Index | None = None) -> str:
    """Translate a representative slice boundary into its runtime extent expression."""
    if value == 0:
        return "0"
    if index is not None and index.space.spin in ("alpha", "beta"):
        spin = "a" if index.space.spin == "alpha" else "b"
        if value == 3:
            return f"o{spin}"
        if value == 6:
            return f"n{spin}"
        raise ValueError(f"unsupported unrestricted runtime slice boundary {value}")
    if value == REPRESENTATIVE[0]:
        return "o"
    if value == REPRESENTATIVE_ORBITALS:
        return "n"
    raise ValueError(f"unsupported runtime RCCSD slice boundary {value}")


def scaled_bilinear_cpp() -> str:
    """Emit the host helper for overflow-free scaled bilinear products."""
    return r"""inline bool generated_scaled_bilinear(
    double a,double b,double c,double d,double e,double f,double& out){
  if(e==0.0||f==0.0) return false;
  int ea,eb,ec,ed,ee,ef;
  const double ma=std::frexp(a,&ea), mb=std::frexp(b,&eb);
  const double mc=std::frexp(c,&ec), md=std::frexp(d,&ed);
  const double me=std::frexp(e,&ee), mf=std::frexp(f,&ef);
  double p=ma*mb,q=mc*md,pe=std::fma(ma,mb,-p),qe=std::fma(mc,md,-q);
  const int ep=ea+eb,eq=ec+ed,exponent=p==0.0?eq:(q==0.0?ep:std::max(ep,eq));
  constexpr int limit=110;
  const int dp=ep-exponent,dq=eq-exponent;
  if(dp < -limit){p=0.0;pe=0.0;} else {p=std::scalbn(p,dp);pe=std::scalbn(pe,dp);}
  if(dq < -limit){q=0.0;qe=0.0;} else {q=std::scalbn(q,dq);qe=std::scalbn(qe,dq);}
  const double difference=p-q,tail=difference-p;
  const double residual=(p-(difference-tail))-(q+tail);
  const double numerator=difference+((pe-qe)+residual);
  out=std::scalbn(numerator/(me*mf),exponent-ee-ef);
  return std::isfinite(out);
}"""


def canonical_d2_consumer(node: typing.Any) -> bool:
    """Return True only when a divide node consumes the declared Jacobi ``d2`` input."""
    return (
        node.op == "divide"
        and node.inputs[1].op == "input"
        and node.inputs[1].attrs["name"] == "d2"
    )


def cross_size_arena_selected() -> bool:
    """Expose the cross-size arena emission selection to paired consumers."""
    return _cross_size_arena.get()


def add_cross_size_arena_argument(parser: argparse.ArgumentParser) -> None:
    """Expose one explicit CLI flag for paired capacity and pointer emissions."""
    parser.add_argument(
        "--cross-size-arena",
        action="store_true",
        help="coalesce disjoint FP64 scratch slots in all selected CPU/CUDA outputs",
    )


@contextmanager
def cross_size_arena_candidate(enabled: bool = True) -> typing.Iterator[None]:
    """Select a default-off storage candidate for a paired CPU/CUDA emission.

    Thread-local scope keeps imported emitters consistent with admission headers
    without changing equations, cache policy or subsequent emissions.
    """
    if type(enabled) is not bool:
        raise TypeError("cross-size arena selection must be bool")
    token = _cross_size_arena.set(enabled)
    try:
        yield
    finally:
        _cross_size_arena.reset(token)


def _is_sha256_hex(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def validate_dynamic_precision_schedule(program: Program) -> PrecisionSchedule:
    """Resolve and enforce fail-closed precision contracts for dynamic lowering.

    Uniform FP64 programs return their resolved ``PrecisionSchedule`` directly.
    Any dynamic program carrying reduced-precision (``float32``) storage must
    originate from ``tensor.precision.lower_precision`` with an intact request
    identity, ``strict_audit_dtype == "float64"``, controller-owned audit,
    explicit qualification for every live reduced-precision computation, and
    (when inputs are externally narrowed at a native staging boundary) a
    distinct 64-hex ``fp64_source_equation`` paired with a matching
    ``native_precision_boundary`` qualification.
    """
    dtypes = {node.spec.dtype for node in program.live_nodes} - {"int64"}
    if len(dtypes) != 1 or not dtypes <= {"float32", "float64"}:
        raise ValueError("native dynamic schedules require uniform floating storage")
    schedule = describe_precision(program)
    if dtypes == {"float64"}:
        return schedule
    if schedule.request_identity is None:
        raise ValueError(
            "native FP32 schedules require a lowered tensor.precision request identity"
        )
    if schedule.strict_audit_dtype != "float64":
        raise ValueError(
            "native FP32 schedules must retain float64 strict audit ownership"
        )
    if schedule.audit_owner != "method-controller":
        raise ValueError(
            "native FP32 schedules must retain method-controller audit ownership"
        )
    qualified_values = dict(schedule.qualification_scope)
    names = program.debug_names
    unqualified = [
        names[node]
        for node in program.live_nodes
        if node.spec.dtype == "float32"
        and node.op not in ("input", "constant", "cast")
        and not qualified_values.get(names[node])
    ]
    if unqualified:
        raise ValueError(
            "native FP32 schedules require explicit precision qualification for every "
            f"computed value (missing: {', '.join(unqualified[:4])})"
        )
    if any(
        node.op == "input" and node.spec.dtype == "float32"
        for node in program.live_nodes
    ):
        fp64_source = program.provenance.get("fp64_source_equation")
        if not _is_sha256_hex(fp64_source) or fp64_source == program.logical_hash:
            raise ValueError(
                "externally narrowed native FP32 schedules require a distinct "
                "fp64_source_equation provenance hash"
            )
        boundary = program.provenance.get("native_precision_boundary")
        if not isinstance(boundary, str) or not boundary:
            raise ValueError(
                "externally narrowed native FP32 schedules require a "
                "native_precision_boundary provenance label"
            )
        qualifications = {
            qualification for _, qualification in schedule.qualification_scope
        }
        if qualifications != {boundary}:
            raise ValueError(
                "native_precision_boundary must match every precision qualification "
                "in the lowered schedule"
            )
    return schedule


def arena_plan(
    program: Program, *, retained_nodes: tuple[typing.Any, ...] = ()
) -> SymbolicArenaPlan:
    """Bind runtime extents to the shared TensorIR symbolic storage schedule."""
    dtypes = {node.spec.dtype for node in program.live_nodes} - {"int64"}
    if dtypes and dtypes != {"float64"}:
        validate_dynamic_precision_schedule(program)
    return plan_symbolic_arena(
        program,
        dimension_symbol=dim_expr,
        execution_nodes=execution_nodes(program),
        retained_nodes=retained_nodes,
        **({"storage_dtype": "float32"} if dtypes == {"float32"} else {}),
        cross_size_reuse=cross_size_arena_selected(),
    )


def runtime_constant(node: typing.Any) -> str:
    """Lower only proved shape-polymorphic constant families.

    UHF occupations are unit projectors, not literal representative-size
    matrices. Refuse other nonuniform constants rather than extrapolating an
    arbitrary small tensor to a different physical orbital population.
    """
    values = tuple(node.attrs["values"])
    if values and len(set(values)) == 1:
        return fraction_literal(values[0])
    if len(node.spec.indices) == 2 and node.spec.shape[0] == node.spec.shape[1]:
        count = node.spec.shape[0]
        dimension = dim_expr(node.spec.indices[0])
        diagonal = tuple(
            (int(row == col), 1) for row in range(count) for col in range(count)
        )
        if values == diagonal:
            return f"(flat/{dimension}==flat%{dimension}?1.0:0.0)"
        index = node.spec.indices[0]
        if index.space.kind == "orbital" and index.space.spin in ("alpha", "beta"):
            occupied = tuple(
                (int(row == col and row < 3), 1)
                for row in range(count)
                for col in range(count)
            )
            if count == 6 and values == occupied:
                spin = "a" if index.space.spin == "alpha" else "b"
                return f"(flat/{dimension}==flat%{dimension}&&flat/{dimension}<o{spin}?1.0:0.0)"
    raise ValueError("constant has no qualified runtime-shape lowering")


def emit_contraction_query(
    program: Program,
    name: str,
    *,
    batch_dim: bool = False,
    nodes: Iterable[Node] | None = None,
) -> str:
    """Query exact scalar summands, not hardware FLOPs or measured traffic."""
    terms: Counter[tuple[str, ...]] = Counter()
    for node in program.live_nodes if nodes is None else nodes:
        if node.op == "einsum":
            terms[tuple(sorted(label_dims(node).values()))] += 1
    lines = [
        f"inline std::size_t {name}(std::size_t o,std::size_t v{',std::size_t q' if batch_dim else ''}) {{",
        "  std::size_t total=0;",
    ]
    if any("n" in dimensions for dimensions in terms):
        lines.append("  const auto n=checked_add(o,v);")
    if any("occupied_pairs" in dimensions for dimensions in terms):
        lines.append(occupied_pair_declaration(checked=True))
    for dimensions, count in sorted(terms.items()):
        factors = ",".join((str(count), *dimensions))
        lines.append(f"  total=checked_add(total,checked_product({{{factors}}}));")
    return "\n".join([*lines, "  return total;", "}"])


def emit_work_query(
    program: Program,
    name: str,
    *,
    dimensions: tuple[str, ...],
) -> str:
    """Publish checked scalar summands for arbitrary named runtime dimensions."""
    parameters = ",".join(f"std::size_t {dimension}" for dimension in dimensions)
    unused_dims = "".join(f"(void){dimension};" for dimension in dimensions)
    lines = [
        f"inline std::size_t {name}({parameters}){{{unused_dims}",
        "std::size_t work=0;",
    ]
    for node in execution_nodes(program):
        if node.op == "einsum":
            extents = ",".join(label_dims(node).values()) or "1"
            lines.append(f"work=checked_add(work,checked_product({{{extents}}}));")
    return "\n".join([*lines, "return work;}"])


def emit_required_function(
    program: Program,
    name: str,
    *,
    batch_dim: bool = False,
    retained_nodes: tuple[typing.Any, ...] = (),
    storage_slice: slice | None = None,
    dimension_names: tuple[str, ...] = ("o", "v"),
) -> str:
    """Emit a checked host query returning required arena elements for ``program``."""
    pieces = arena_plan(program, retained_nodes=retained_nodes).sizes
    if storage_slice is not None:
        pieces = pieces[storage_slice]
    # Emit sequential checked additions rather than an expression whose parser
    # nesting grows with the AD graph. Clang's default bracket limit is finite.
    body = "std::size_t required=0;"
    for piece in pieces:
        body += f"required=checked_add(required,{piece});"
    dimensions = ",".join(f"std::size_t {name}" for name in dimension_names)
    if batch_dim:
        dimensions += ",std::size_t q"
    pair_extent = (
        occupied_pair_declaration(checked=True) if uses_occupied_pairs(program) else ""
    )
    unused_dims = "".join(f"(void){dim};" for dim in dimension_names) + (
        "(void)q;" if batch_dim else ""
    )
    return (
        f"inline std::size_t {name}({dimensions}){{"
        + unused_dims
        + (
            "[[maybe_unused]] const std::size_t n=checked_add(o,v);"
            if dimension_names == ("o", "v")
            else ""
        )
        + f"{pair_extent}{body}return required;}}"
    )


def emit_independent_admission(strict: Program, fast: Program, name: str) -> str:
    """Retain the original capacity ceiling and select the matching execution."""
    return "\n".join(
        (
            emit_required_function(strict, f"{name}_strict_arena_elements"),
            emit_required_function(fast, f"{name}_reassociated_arena_elements"),
            (
                f"inline bool {name}_uses_reassociation(std::size_t o,std::size_t v){{"
                f"const auto ceiling={name}_strict_arena_elements(o,v);"
                # An optional contraction intermediate may overflow at an extreme
                # shape even when the original schedule remains representable.
                f"try{{return {name}_reassociated_arena_elements(o,v)<=ceiling;}}"
                "catch(const std::length_error&){return false;}}"
            ),
            (
                f"inline std::size_t {name}_arena_elements(std::size_t o,std::size_t v){{"
                f"return {name}_uses_reassociation(o,v)?{name}_reassociated_arena_elements(o,v):"
                f"{name}_strict_arena_elements(o,v);}}"
            ),
            (
                f"inline const char* {name}_selected_program_hash(std::size_t o,std::size_t v){{"
                f'return {name}_uses_reassociation(o,v)?"{fast.logical_hash}":"{strict.logical_hash}";}}'
            ),
        )
    )


@dataclass(frozen=True)
class PackedDirectGemm:
    """Runtime-shape direct or swapped-output GEMM recipe for native dynamic lowering."""

    ta: str
    tb: str
    batch: str
    m: str
    n: str
    k: str
    swapped: bool
    batched: bool

    @property
    def dimensions(self) -> tuple[str, ...]:
        """Symbolic runtime dimensions required to fit LP64 BLAS bounds."""
        return (
            (self.batch, self.m, self.n, self.k)
            if self.batched
            else (self.m, self.n, self.k)
        )


def packed_direct_gemm(
    node: typing.Any, *, allow_swap: bool = True
) -> PackedDirectGemm | None:
    """Derive a zero-pack direct or swapped-output runtime-shape GEMM recipe.

    Recognizes consistent intra-group label permutations across
    ``(batch, M, N, K)`` and optional swapped ``(batch, N, M)`` output layouts
    through the shared :func:`match_direct_gemm` classifier.
    """
    if node.op != "einsum":
        return None
    g = gemm_contract(node)
    if g is None or not g.m_labels or not g.n_labels or not g.k_labels:
        return None
    direct = match_direct_gemm(g, ignore_singletons=False, allow_swap=allow_swap)
    if direct is None:
        return None
    dims = label_dims(node)
    batched = bool(direct.batch_order)

    def extent(labels: tuple[int, ...], *, force_checked: bool = False) -> str:
        if not labels:
            return "1"
        if len(labels) == 1 and not force_checked:
            return dims[labels[0]]
        return "checked_product({" + ",".join(dims[label] for label in labels) + "})"

    return PackedDirectGemm(
        ta=direct.ta,
        tb=direct.tb,
        batch=extent(direct.batch_order, force_checked=True) if batched else "1",
        m=extent(direct.left_rows, force_checked=batched),
        n=extent(direct.right_cols, force_checked=batched),
        k=extent(direct.k_order, force_checked=batched),
        swapped=direct.swapped,
        batched=batched,
    )


def packed_matrix_gemm(node: typing.Any) -> tuple[str, str, str, str, str] | None:
    """Derive a packed row-major matrix call without an extra packing arena.

    The optional native consumer supplies stream-bound BLAS and finite auditing.
    Scalars, batches and contractions needing packing retain the ordinary
    generated kernel. No equation or contraction order is rewritten.
    """
    recipe = packed_direct_gemm(node, allow_swap=False)
    if recipe is None or recipe.batched:
        return None
    return recipe.ta, recipe.tb, recipe.m, recipe.n, recipe.k


def packed_batched_matrix_gemm(
    node: typing.Any,
) -> tuple[str, str, str, str, str, str] | None:
    """Recognize leading packed batches; every matrix has an explicit stride.

    One-sided Q axes are folded into ordinary GEMMs by ``packed_matrix_gemm``.
    Here Q must be shared by both operands and survive in the output.
    """
    recipe = packed_direct_gemm(node, allow_swap=False)
    if recipe is None or not recipe.batched:
        return None
    return recipe.ta, recipe.tb, recipe.batch, recipe.m, recipe.n, recipe.k


def resolve_output_fields(
    output_type: str,
    outputs: dict[str, str],
    *,
    output_fields: tuple[str, ...] | None = None,
    cuda: bool = False,
) -> list[str]:
    """Return ordered C++ struct initializer expressions for generated outputs."""
    if output_fields is not None:
        return [outputs[key] for key in output_fields]
    if cuda:
        if output_type == "DeviceIterationOutputs":
            return [
                outputs["correlation_energy"],
                outputs["singles_residual"],
                outputs["doubles_residual"],
                outputs["next_t1"],
                outputs["next_t2"],
            ]
        if output_type == "DeviceReplayOutputs":
            return [
                outputs["correlation_energy"],
                outputs["singles_residual"],
                outputs["doubles_residual"],
            ]
        if output_type == "DeviceLambdaOutputs":
            return [outputs["bar_t1"], outputs["bar_t2"]]
        if output_type in ("DeviceParameterOutput", "ParameterOutput"):
            if len(outputs) != 1:
                raise ValueError(
                    "RCCSD CUDA parameter VJP must expose exactly one output"
                )
            return [next(iter(outputs.values()))]
        if output_type == "DeviceHamiltonianOutputs":
            return [
                outputs["hcore"],
                outputs["eri"],
                outputs["overlap"],
                outputs["rotation_gradient"],
                outputs["stationarity"],
                outputs["orbital_rhs"],
            ]
        if output_type == "DeviceHamiltonianSmallOutputs":
            return [
                outputs["hcore"],
                outputs["overlap"],
                outputs["rotation_gradient"],
                outputs["stationarity"],
                outputs["orbital_rhs"],
            ]
        if output_type == "DeviceEriWeightOutput":
            return [outputs["eri"]]
        if output_type == "DeviceOrbitalJvpOutput":
            return [outputs["d_fov"]]
        if output_type == "TriplesResolventOutputs":
            return [outputs["x"], outputs["y"]]
        if output_type == "TriplesResponseOutputs":
            return [outputs[f"bar_{name}"] for name in TRIPLES_RESPONSE_INPUTS]
        raise ValueError(f"unsupported RCCSD generated CUDA output type {output_type}")

    if output_type == "IterationOutputs":
        return [
            f"*{outputs['correlation_energy']}",
            outputs["singles_residual"],
            outputs["doubles_residual"],
            outputs["next_t1"],
            outputs["next_t2"],
        ]
    if output_type == "ReplayOutputs":
        return [
            f"*{outputs['correlation_energy']}",
            outputs["singles_residual"],
            outputs["doubles_residual"],
        ]
    if output_type == "LambdaOutputs":
        return [outputs["bar_t1"], outputs["bar_t2"]]
    if output_type == "ParameterOutput":
        if len(outputs) != 1:
            raise ValueError("RCCSD parameter VJP must expose exactly one output")
        return [next(iter(outputs.values()))]
    if output_type == "HamiltonianOutputs":
        return [
            outputs["hcore"],
            outputs["eri"],
            outputs["overlap"],
            outputs["rotation_gradient"],
            outputs["stationarity"],
            outputs["orbital_rhs"],
        ]
    if output_type == "HamiltonianControlOutputs":
        return [outputs["stationarity"], outputs["orbital_rhs"]]
    if output_type == "HamiltonianSmallOutputs":
        return [
            outputs["hcore"],
            outputs["overlap"],
            outputs["rotation_gradient"],
            outputs["stationarity"],
            outputs["orbital_rhs"],
        ]
    if output_type == "EriWeightOutput":
        return [outputs["eri"]]
    if output_type == "OrbitalJvpOutput":
        return [outputs["d_fov"]]
    if output_type == "TriplesResolventOutputs":
        return [outputs["x"], outputs["y"]]
    if output_type == "TriplesResponseOutputs":
        return [outputs[f"bar_{name}"] for name in TRIPLES_RESPONSE_INPUTS]
    raise ValueError(f"unsupported RCCSD generated CPU output type {output_type}")
