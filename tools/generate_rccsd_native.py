"""Generate runtime-shape native RCCSD evaluators from the audited TensorIR.

The emitted CPU and CUDA programs are a productization bridge for #149 C.  They
consume the same #148 physical residual DAGs as the Python validation path; the
only specialization removed here is the concrete occupied/virtual extent.
"""

from __future__ import annotations

import argparse
import re
import sys
import typing
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "python"))

from fractions import Fraction
from hashlib import sha256

from generativeqc_compiler.cc.doubles import build_ccsd_program
from generativeqc_compiler.cc.gradient_equations import (
    build_fock_small_weight_program,
    build_fock_weight_program,
    build_hamiltonian_eri_weight_program,
    build_hamiltonian_programs,
    build_hamiltonian_small_weight_program,
)
from generativeqc_compiler.cc.lambda_equations import (
    PARAMETERS,
    build_lambda_programs,
    build_parameter_vjp,
)
from generativeqc_compiler.cc.triples_fock_response import (
    build_runtime_triples_resolvent_program,
    build_triples_fock_moment_program,
)
from generativeqc_compiler.cc.triples_tiles import build_runtime_tile_triples_program
from generativeqc_compiler.tensor.ad_program import (
    transpose_program,
)
from generativeqc_compiler.tensor.cuda_gemm import gemm_contract
from generativeqc_compiler.tensor.ir import (
    add,
    divide,
    input_tensor,
)
from generativeqc_compiler.tensor.iteration_reuse import (
    IterationReusePlan,
    analyze_iteration_reuse,
    invariant_frontier,
)
from generativeqc_compiler.tensor.lowering import TensorLoweringAdapter
from generativeqc_compiler.tensor.materialization import plan_materializations
from generativeqc_compiler.tensor.native_arena import (
    SymbolicArenaPlan,
    analyze_native_copy_roundtrips,
    plan_symbolic_arena,
)
from generativeqc_compiler.tensor.native_lowering import contraction_initializer
from generativeqc_compiler.tensor.optimize import prepare_for_backend
from generativeqc_compiler.tensor.program import Program
from generativeqc_compiler.tensor.scaled_arithmetic import emit_scaled_bilinear

if typing.TYPE_CHECKING:
    from collections.abc import Iterable

    from generativeqc_compiler.tensor import Node
    from generativeqc_compiler.tensor.types import Index, TensorSpec

REPRESENTATIVE = (2, 3)
REPRESENTATIVE_ORBITALS = sum(REPRESENTATIVE)
# Representative occupied/virtual ratio used solely for pricing symbolic
# runtime-shape materialization candidates (REPRESENTATIVE=(2, 3) has v < o^2
# and would misclassify O(V^4) elimination as a work regression).
MATERIALIZATION_EVALUATION_EXTENTS = {"occupied": 4, "virtual": 16}


def contraction_query(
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
            terms[tuple(sorted(_label_dims(node).values()))] += 1
    lines = [
        f"inline std::size_t {name}(std::size_t o,std::size_t v{',std::size_t q' if batch_dim else ''}) {{",
        "  std::size_t total=0;",
    ]
    if any("n" in dimensions for dimensions in terms):
        lines.append("  const auto n=checked_add(o,v);")
    if any("occupied_pairs" in dimensions for dimensions in terms):
        lines.append(_occupied_pair_declaration(checked=True))
    for dimensions, count in sorted(terms.items()):
        factors = ",".join((str(count), *dimensions))
        lines.append(f"  total=checked_add(total,checked_product({{{factors}}}));")
    return "\n".join([*lines, "  return total;", "}"])


def _prepare_production(
    program: Program,
    backend: str,
    *,
    preserve_reduction_order: bool = False,
) -> Program:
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


def _reassociated_independent(program: Program, backend: str) -> Program:
    """Lower the separately expanded equations with bounded-degree contractions.

    Output-driven ordering avoids retaining all independent contraction branches
    at one dependency level. Runtime admission keeps the strict schedule when
    its symbolic-shape arena is smaller, including extreme occupied/virtual ratios.
    """
    prepared = _prepare_production(program, backend)
    return Program(
        prepared.outputs,
        provenance={**prepared.provenance, "native_execution_order": "dependencies"},
    )


def _execution_nodes(program: Program) -> tuple[typing.Any, ...]:
    if program.provenance.get("native_execution_order") == "dependencies":
        return program.dependency_order
    return program.live_nodes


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


def iteration_program(
    nocc: int, nvir: int, *, external_virtual_correction: bool = False
) -> Program:
    """Generated physical R plus the undamped Jacobi trial.

    Damping is a runtime solver control applied outside this TensorIR so one
    AOT program serves every legal damping value without changing R itself.
    """
    physical = build_ccsd_program(
        nocc,
        nvir,
        form="shared",
        diagnostics=False,
        external_virtual_correction=external_virtual_correction,
    )
    return with_jacobi_update(physical)


def with_jacobi_update(physical: Program) -> Program:
    """Attach the common undamped update to an already-derived physical graph.

    Factorized consumers change the residual schedule, while this shared owner
    preserves exactly the same Jacobi and runtime-damping contract.
    """
    inputs = {n.attrs["name"]: n for n in physical.live_nodes if n.op == "input"}
    outputs = dict(physical.outputs)
    for index, residual in enumerate(("singles_residual", "doubles_residual"), 1):
        t = inputs[f"t{index}"]
        d = input_tensor(f"d{index}", t.spec)
        outputs[f"next_t{index}"] = add(
            t,
            divide(physical.outputs[residual], d),
            coefficients=(1, Fraction(1)),
        )
    return Program(
        outputs,
        provenance={
            "physical_equation": physical.logical_hash,
            "iteration": "undamped Jacobi; runtime damping is a control",
        },
    )


INPUT_NAMES = (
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


def _kind(index: Index) -> str:
    kind = index.space.kind
    if kind not in ("occupied", "virtual") or index.start != 0:
        raise ValueError(f"unsupported RCCSD index domain: {index}")
    return kind


def _dim(index: Index) -> str:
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


def _uses_occupied_pairs(program: Program) -> bool:
    return any(
        index.space.kind == "pair"
        and index.space.name == "occupied_pairs"
        and _dim(index) == "occupied_pairs"
        for node in program.live_nodes
        for index in node.spec.indices
    )


def _occupied_pair_declaration(*, checked: bool) -> str:
    """Divide before multiplying, admitting the triangular extent without wrap."""
    extent = (
        "o%2?checked_mul(o,o/2+1):checked_mul(o/2,checked_add(o,1))"
        if checked
        else "o%2?o*(o/2+1):(o/2)*(o+1)"
    )
    return f"  const std::size_t occupied_pairs={extent};"


def _size(spec: TensorSpec) -> str:
    if not spec.indices:
        return "1"
    return "checked_product({" + ",".join(_dim(i) for i in spec.indices) + "})"


def _device_size(spec: TensorSpec) -> str:
    if not spec.indices:
        return "1"
    return "*".join(_dim(i) for i in spec.indices)


def ordered_batch_accumulation(
    program: Program,
    name: str,
    state_type: str,
    output_type: str,
    batch_expression: str,
    fields: dict[str, str] | None = None,
    *,
    source_program: Program | None = None,
    element_offsets: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Emit one fused consumer of typed Q-major outputs in their original order.

    This shared primal/adjoint lowering never builds a Q subtotal: every output
    lane starts from its retained accumulator, checks each individual addition,
    and visits Q in increasing order. Thus tile boundaries cannot regroup the
    reduction or hide overflow before a later cancelling contribution.
    Target extents and optional Q strides come solely from the supplied
    TensorIR. A separately typed source may use storage coordinates with an
    explicit element-offset mapping; their mathematical admission belongs to
    its compiler transform and native consumer, not this storage lowering.
    """
    fields = fields or {key: key for key in program.outputs}
    source_program = program if source_program is None else source_program
    element_offsets = {} if element_offsets is None else element_offsets
    if set(element_offsets) - set(fields):
        raise ValueError("ordered accumulation has an unknown output offset")
    sizes, device_sizes, strides, offsets = {}, {}, {}, {}
    for key, field in fields.items():
        spec = program.outputs[key].spec
        batched = bool(spec.indices and spec.indices[0].space.kind == "batch")
        if batched:
            spec = replace(spec, indices=spec.indices[1:], symmetries=())
        sizes[field], device_sizes[field] = _size(spec), _device_size(spec)
        source_spec = source_program.outputs[key].spec
        source_batched = bool(
            source_spec.indices and source_spec.indices[0].space.kind == "batch"
        )
        if source_batched:
            source_spec = replace(
                source_spec, indices=source_spec.indices[1:], symmetries=()
            )
        if (
            tuple(map(_dim, source_spec.indices)) != tuple(map(_dim, spec.indices))
            and key not in element_offsets
        ):
            raise ValueError("ordered accumulation requires a storage-coordinate map")
        strides[field] = _device_size(source_spec) if source_batched else "0"
        offsets[field] = element_offsets.get(key, "x")
    targets = ", ".join("double* target_" + field for field in fields.values())
    declaration = (
        f"void accumulate_{name}_cuda({state_type}& s, {output_type} values, {targets})"
    )
    lines = [
        f"__global__ void accumulate_{name}_kernel({output_type} values,{targets},std::size_t o,std::size_t v,std::size_t q,int* error) {{",
        *(
            [_occupied_pair_declaration(checked=False)]
            if _uses_occupied_pairs(program) or _uses_occupied_pairs(source_program)
            else []
        ),
        "  std::size_t limit=0;",
        *(f"  if ({size}>limit) limit={size};" for size in device_sizes.values()),
        "  for(std::size_t x=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;x<limit;x+=std::size_t(blockDim.x)*gridDim.x){",
    ]
    for field in fields.values():
        lines += [
            f"    if(x<{device_sizes[field]}){{",
            f"      double value=target_{field}[x];",
            f"      for(std::size_t Q=0;Q<q;++Q) value=generativeqc_tensor::finite(value+values.{field}[Q*({strides[field]})+{offsets[field]}],error,1);",
            f"      target_{field}[x]=value; }}",
        ]
    lines += [
        "  }",
        "}",
        declaration + " {",
        "  const auto o=s.o,v=s.v;",
        *(
            [_occupied_pair_declaration(checked=True)]
            if _uses_occupied_pairs(program)
            else []
        ),
        "  const auto count=std::max({" + ",".join(sizes.values()) + "});",
        f"  accumulate_{name}_kernel<<<generativeqc_tensor::blocks(count,256),256,0,s.stream>>>(values,"
        + ",".join("target_" + field for field in fields.values())
        + ",o,v,"
        + batch_expression
        + ",s.error);",
        "  generativeqc_tensor::cuda_check(cudaGetLastError());",
        "}",
    ]
    return declaration, "\n".join(lines)


def _fraction(value: tuple[int, int]) -> str:
    num, den = value
    if den == 1:
        return f"{num}.0"
    return f"({num}.0/{den}.0)"


def _input_access(name: str, *, cuda: bool = False) -> str:
    if name not in INPUT_NAMES:
        raise ValueError(f"unexpected RCCSD input {name!r}")
    return f"s.{name}" if cuda else f"inputs.{name}"


def _label_dims(node: typing.Any) -> dict[typing.Any, str]:
    result = {}
    for operand, labels in zip(node.inputs, node.attrs["labels"], strict=True):
        for index, label in zip(operand.spec.indices, labels, strict=True):
            dim = _dim(index)
            previous = result.setdefault(label, dim)
            if previous != dim:
                raise ValueError("einsum label crosses incompatible runtime domains")
    return result


def _flat_index(labels: tuple[typing.Any, ...], spec: TensorSpec) -> str:
    if not labels:
        return "0"
    expression = f"l{labels[0]}"
    for label, index in zip(labels[1:], spec.indices[1:], strict=True):
        expression = f"({expression}*{_dim(index)}+l{label})"
    return expression


def _flat_coords(coords: list[str], spec: TensorSpec) -> str:
    if not coords:
        return "0"
    expression = coords[0]
    for coord, index in zip(coords[1:], spec.indices[1:], strict=True):
        expression = f"({expression}*{_dim(index)}+{coord})"
    return expression


def _runtime_bound(value: int, index: Index | None = None) -> str:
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


def _scaled_bilinear_cpp() -> str:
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


def canonical_denominators_cpp() -> str:
    """One scalar IR serves host admission and fused CPU/CUDA consumers.

    Both generated core headers can be used independently. The guard publishes
    this common definition once, outside their potentially different namespaces.
    No full denominator tensor or separate reconstruction kernel is emitted.
    """
    from generativeqc_compiler.method.cc_denominators import (
        canonical_denominator_program,
    )
    from generativeqc_compiler.tensor.scalar_cpp import emit_scalar_cpp

    functions = []
    for doubles in (False, True):
        name = "canonical_double" if doubles else "canonical_single"
        order = ("ei", "ea", "ej", "eb", "shift") if doubles else ("ei", "ea", "shift")
        code = emit_scalar_cpp(
            canonical_denominator_program(doubles=doubles),
            function_name=name,
            input_order=order,
            output_order=("physical", "shifted"),
            caller_owned_checks=True,
            ordered_native_sums=True,
            output_dependency_order=True,
        )
        functions.append(code.replace("inline bool", "GENERATIVEQC_CC_HD inline bool"))
    return "\n".join(
        [
            "#ifndef GENERATIVEQC_CANONICAL_DENOMINATORS_DEFINED",
            "#define GENERATIVEQC_CANONICAL_DENOMINATORS_DEFINED",
            "#if defined(__CUDACC__)",
            "#define GENERATIVEQC_CC_HD __host__ __device__",
            "#else",
            "#define GENERATIVEQC_CC_HD",
            "#endif",
            "namespace generativeqc::cc::generated {",
            *functions,
            "GENERATIVEQC_CC_HD inline double canonical_d2_at(std::size_t flat,std::size_t o,std::size_t v,const double* eps,double shift){",
            "  const auto b=flat%v; flat/=v; const auto a=flat%v; flat/=v;",
            "  const auto j=flat%o,i=flat/o; double physical,shifted;",
            "  canonical_double(eps[i],eps[o+a],eps[j],eps[o+b],shift,physical,shifted);",
            "  return shifted;",
            "}",
            "}  // namespace generativeqc::cc::generated",
            "#undef GENERATIVEQC_CC_HD",
            "#endif",
        ]
    )


def restricted_pairs_cpp() -> str:
    """Shared storage-only permutation/metric contract, separate from CC equations."""
    from generativeqc_compiler.cc.pair_coordinates import cpp_coordinates

    return cpp_coordinates()


def _canonical_d2_consumer(node: typing.Any) -> bool:
    """Only the declared Jacobi d2 input admits the canonical input view."""
    return (
        node.op == "divide"
        and node.inputs[1].op == "input"
        and node.inputs[1].attrs["name"] == "d2"
    )


def _iteration_reuse_plan(program: Program) -> IterationReusePlan:
    """Declare the conventional solver's immutable reference inputs explicitly.

    This adapter is only for the dense iteration graph. DF external corrections
    change with amplitudes and must not acquire this lifetime by implication.
    The generic proof knows neither RCCSD nor its amplitude names.
    """
    input_names = {
        node.attrs["name"] for node in program.live_nodes if node.op == "input"
    }
    if input_names - set(INPUT_NAMES):
        raise ValueError("iteration reuse requires conventional RCCSD inputs")
    return analyze_iteration_reuse(
        program, invariant_inputs=tuple(sorted(input_names - {"t1", "t2"}))
    )


_cross_size_arena = ContextVar("native_cross_size_arena", default=False)


def cross_size_arena_selected() -> bool:
    """Expose the emission selection to consumers protecting retained siblings."""
    return _cross_size_arena.get()


def add_cross_size_arena_argument(parser: argparse.ArgumentParser) -> None:
    """Expose one explicit selection for paired capacity and pointer emissions."""
    parser.add_argument(
        "--cross-size-arena",
        action="store_true",
        help="coalesce disjoint FP64 scratch slots in all selected CPU/CUDA outputs",
    )


@contextmanager
def cross_size_arena_candidate(enabled: bool = True) -> typing.Iterator[None]:
    """Select a default-off storage candidate for a paired CPU/CUDA emission.

    Thread-local scope keeps imported DF emitters consistent with admission
    headers without changing equations, cache policy or subsequent emissions.
    """
    if type(enabled) is not bool:
        raise TypeError("cross-size arena selection must be bool")
    token = _cross_size_arena.set(enabled)
    try:
        yield
    finally:
        _cross_size_arena.reset(token)


def _arena_plan(
    program: Program, *, retained_nodes: tuple[typing.Any, ...] = ()
) -> SymbolicArenaPlan:
    """Bind RCCSD runtime extents to the shared TensorIR storage schedule."""
    return plan_symbolic_arena(
        program,
        dimension_symbol=_dim,
        execution_nodes=_execution_nodes(program),
        retained_nodes=retained_nodes,
        **(
            {"storage_dtype": "float32"}
            if all(node.spec.dtype == "float32" for node in program.live_nodes)
            else {}
        ),
        cross_size_reuse=cross_size_arena_selected(),
    )


def _runtime_constant(node: typing.Any) -> str:
    """Lower only proved shape-polymorphic constant families.

    UHF occupations are unit projectors, not literal representative-size
    matrices. Refuse other nonuniform constants rather than extrapolating an
    arbitrary small tensor to a different physical orbital population.
    """
    values = tuple(node.attrs["values"])
    if values and len(set(values)) == 1:
        return _fraction(values[0])
    if len(node.spec.indices) == 2 and node.spec.shape[0] == node.spec.shape[1]:
        count = node.spec.shape[0]
        dimension = _dim(node.spec.indices[0])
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


def _cpu_node(
    node: typing.Any, number: int, names: dict[int, str], *, storage: str
) -> list[str]:
    out = names[number]
    size = _size(node.spec)
    lines = [f"  double* {out}={storage};"]
    if node.op == "constant":
        lines.append(
            f"for(std::size_t flat=0;flat<{size};++flat){out}[flat]={_runtime_constant(node)};"
        )
    elif node.op == "add":
        terms = []
        for source, coefficient in zip(
            node.inputs, node.attrs["coefficients"], strict=True
        ):
            terms.append(f"{_fraction(coefficient)}*{names[source._emit_index]}[i]")
        lines += [
            f"  for(std::size_t i=0;i<{size};++i){{",
            f"    const double value={' + '.join(terms)};",
            '    if(!std::isfinite(value)) throw std::runtime_error("nonfinite RCCSD add");',
            f"    {out}[i]=value;",
            "  }",
        ]
    elif node.op == "reshape":
        source = node.inputs[0]
        lines += [
            f'if({_size(source.spec)}!={size}) throw std::invalid_argument("runtime reshape size mismatch");',
            f"if({size})std::copy_n({names[source._emit_index]},{size},{out});",
        ]
    elif node.op == "multiply":
        a, b = (names[x._emit_index] for x in node.inputs)
        lines += [
            f"  for(std::size_t i=0;i<{size};++i){{",
            f"    const double value={a}[i]*{b}[i];",
            '    if(!std::isfinite(value)) throw std::runtime_error("nonfinite RCCSD multiply");',
            f"    {out}[i]=value;",
            "  }",
        ]
    elif node.op == "divide":
        a, b = (names[x._emit_index] for x in node.inputs)
        denominator = f"{b}[i]"
        if _canonical_d2_consumer(node):
            denominator = (
                "(inputs.canonical_eps ? ::generativeqc::cc::generated::canonical_d2_at("
                f"i,o,v,inputs.canonical_eps,inputs.canonical_level_shift) : {denominator})"
            )
        lines += [
            f"  for(std::size_t i=0;i<{size};++i){{",
            f"    const double denominator={denominator};",
            '    if(denominator==0.0) throw std::runtime_error("zero RCCSD denominator");',
            f"    const double value={a}[i]/denominator;",
            '    if(!std::isfinite(value)) throw std::runtime_error("nonfinite RCCSD divide");',
            f"    {out}[i]=value;",
            "  }",
        ]
    elif node.op == "scaled_bilinear":
        args = [names[x._emit_index] for x in node.inputs]
        lines += [
            f"  for(std::size_t i=0;i<{size};++i){{",
            "    double value=0.0;",
            (
                f"    if(!generated_scaled_bilinear({','.join(f'{arg}[i]' for arg in args)},value)) "
                'throw std::runtime_error("nonfinite RCCSD scaled_bilinear");'
            ),
            f"    {out}[i]=value;",
            "  }",
        ]
    elif node.op == "einsum":
        labels = node.attrs["labels"]
        output = tuple(node.attrs["output"])
        dims = _label_dims(node)
        all_labels = sorted(dims)
        reduced = [label for label in all_labels if label not in output]
        lines.append(f"  for(std::size_t flat=0;flat<{size};++flat){{")
        if output:
            lines.append("    std::size_t rem=flat;")
        for label in reversed(output):
            dim = dims[label]
            lines += [f"    const std::size_t l{label}=rem%{dim};", f"    rem/={dim};"]
        lines += ["    double sum=0.0;"]
        indent = "    "
        for label in reduced:
            dim = dims[label]
            lines.append(
                f"{indent}for(std::size_t l{label}=0;l{label}<{dim};++l{label}){{"
            )
            indent += "  "
        factors = []
        for source, source_labels in zip(node.inputs, labels, strict=True):
            factors.append(
                f"{names[source._emit_index]}[{_flat_index(tuple(source_labels), source.spec)}]"
            )
        lines.append(f"{indent}sum += {' * '.join(factors)};")
        for _ in reduced:
            indent = indent[:-2]
            lines.append(f"{indent}}}")
        lines += [
            f"    const double value={_fraction(node.attrs['coefficient'])}*sum;",
            '    if(!std::isfinite(value)) throw std::runtime_error("nonfinite RCCSD einsum");',
            f"    {out}[flat]=value;",
            "  }",
        ]
    elif node.op == "broadcast":
        source = node.inputs[0]
        axes = tuple(node.attrs["axes"])
        lines += [
            f"  for(std::size_t flat=0;flat<{size};++flat){{",
            "    std::size_t rem=flat;",
        ]
        coords = [""] * len(node.spec.indices)
        for axis in reversed(range(len(node.spec.indices))):
            dim = _dim(node.spec.indices[axis])
            lines += [f"    const std::size_t c{axis}=rem%{dim};", f"    rem/={dim};"]
            coords[axis] = f"c{axis}"
        source_index = _flat_coords([coords[axis] for axis in axes], source.spec)
        lines += [
            f"    const double value={names[source._emit_index]}[{source_index}];",
            f"    {out}[flat]=value;",
            "  }",
        ]
    elif node.op == "reduce":
        source = node.inputs[0]
        reduced = set(node.attrs["axes"])
        source_size = _size(source.spec)
        lines.append(f"  std::fill_n({out},{size},0.0);")
        lines += [
            f"  for(std::size_t flat=0;flat<{source_size};++flat){{",
            "    std::size_t rem=flat;",
        ]
        source_coords = [""] * len(source.spec.indices)
        for axis in reversed(range(len(source.spec.indices))):
            dim = _dim(source.spec.indices[axis])
            lines += [f"    const std::size_t c{axis}=rem%{dim};", f"    rem/={dim};"]
            source_coords[axis] = f"c{axis}"
        kept = [
            coord for axis, coord in enumerate(source_coords) if axis not in reduced
        ]
        target_index = _flat_coords(kept, node.spec)
        lines += [
            f"    {out}[{target_index}]+={names[source._emit_index]}[flat];",
            "  }",
        ]
    elif node.op == "runtime_indexed_select":
        source = node.inputs[0]
        maps = node.inputs[1:]
        axes = tuple(node.attrs["axes"])
        selected = dict(zip(axes, maps, strict=True))
        lines += [
            f"  for(std::size_t flat=0;flat<{size};++flat){{",
            "    std::size_t rem=flat;",
        ]
        out_coords = [""] * len(node.spec.indices)
        for axis in reversed(range(len(node.spec.indices))):
            dim = _dim(node.spec.indices[axis])
            lines += [f"    const std::size_t c{axis}=rem%{dim};", f"    rem/={dim};"]
            out_coords[axis] = f"c{axis}"
        source_coords = []
        remaining = iter(out_coords[1:])
        for axis, index in enumerate(source.spec.indices):
            if axis in selected:
                map_name = names[selected[axis]._emit_index]
                dim = _dim(index)
                lines.append(f"    const auto m{axis}={map_name}[c0];")
                lines.append(
                    f'    if(m{axis}<0||static_cast<std::size_t>(m{axis})>={dim}) throw std::runtime_error("runtime triples index out of bounds");'
                )
                source_coords.append(f"static_cast<std::size_t>(m{axis})")
            else:
                source_coords.append(next(remaining))
        source_index = _flat_coords(source_coords, source.spec)
        lines += [
            f"    {out}[flat]={names[source._emit_index]}[{source_index}];",
            "  }",
        ]
    elif node.op == "runtime_indexed_scatter_add":
        source = node.inputs[0]
        maps = node.inputs[1:]
        axes = tuple(node.attrs["axes"])
        selected = dict(zip(axes, maps, strict=True))
        source_size = _size(source.spec)
        lines.append(f"  std::fill_n({out},{size},0.0);")
        lines += [
            f"  for(std::size_t flat=0;flat<{source_size};++flat){{",
            "    std::size_t rem=flat;",
        ]
        source_coords = [""] * len(source.spec.indices)
        for axis in reversed(range(len(source.spec.indices))):
            dim = _dim(source.spec.indices[axis])
            lines += [f"    const std::size_t c{axis}=rem%{dim};", f"    rem/={dim};"]
            source_coords[axis] = f"c{axis}"
        target_coords = []
        remaining = iter(source_coords[1:])
        for axis, index in enumerate(node.spec.indices):
            if axis in selected:
                map_name = names[selected[axis]._emit_index]
                dim = _dim(index)
                lines.append(f"    const auto m{axis}={map_name}[c0];")
                lines.append(
                    f'    if(m{axis}<0||static_cast<std::size_t>(m{axis})>={dim}) throw std::runtime_error("runtime triples scatter index out of bounds");'
                )
                target_coords.append(f"static_cast<std::size_t>(m{axis})")
            else:
                target_coords.append(next(remaining))
        target_index = _flat_coords(target_coords, node.spec)
        lines += [
            f"    {out}[{target_index}]+={names[source._emit_index]}[flat];",
            "  }",
        ]
    elif node.op == "slice":
        source = node.inputs[0]
        ranges = tuple(node.attrs["ranges"])
        rank = len(node.spec.indices)
        lines += [
            f"  for(std::size_t flat=0;flat<{size};++flat){{",
            "    std::size_t rem=flat;",
        ]
        coords = [""] * rank
        for axis in reversed(range(rank)):
            dim = _dim(node.spec.indices[axis])
            lines += [f"    const std::size_t c{axis}=rem%{dim};", f"    rem/={dim};"]
            coords[axis] = (
                f"(c{axis}+{_runtime_bound(ranges[axis][0], source.spec.indices[axis])})"
            )
        source_index = _flat_coords(coords, source.spec)
        lines += [
            f"    const double value={names[source._emit_index]}[{source_index}];",
            '    if(!std::isfinite(value)) throw std::runtime_error("nonfinite RCCSD slice");',
            f"    {out}[flat]=value;",
            "  }",
        ]
    elif node.op == "scatter_add":
        source = node.inputs[0]
        axis = node.attrs["axis"]
        positions = tuple(node.attrs["positions"])
        if not positions or positions != tuple(range(positions[0], positions[-1] + 1)):
            raise ValueError("runtime RCCSD scatter requires contiguous positions")
        offset = _runtime_bound(positions[0], node.spec.indices[axis])
        source_size = _size(source.spec)
        lines.append(f"  std::fill_n({out},{size},0.0);")
        lines += [
            f"  for(std::size_t flat=0;flat<{source_size};++flat){{",
            "    std::size_t rem=flat;",
        ]
        coords = [""] * len(source.spec.indices)
        for source_axis in reversed(range(len(source.spec.indices))):
            dim = _dim(source.spec.indices[source_axis])
            lines += [
                f"    const std::size_t c{source_axis}=rem%{dim};",
                f"    rem/={dim};",
            ]
            coords[source_axis] = (
                f"(c{source_axis}+{offset})"
                if source_axis == axis
                else f"c{source_axis}"
            )
        target_index = _flat_coords(coords, node.spec)
        lines += [
            f"    {out}[{target_index}]+={names[source._emit_index]}[flat];",
            "  }",
        ]
    elif node.op == "transpose":
        source = node.inputs[0]
        rank = len(node.spec.indices)
        axes = tuple(node.attrs["axes"])
        if len(axes) != rank or sorted(axes) != list(range(rank)):
            raise ValueError("invalid native RCCSD transpose permutation")
        source_coords: list[str | None] = [None] * rank
        lines += [
            f"  for(std::size_t flat=0;flat<{size};++flat){{",
            "    std::size_t rem=flat;",
        ]
        for axis in reversed(range(rank)):
            dim = _dim(node.spec.indices[axis])
            lines += [
                f"    const std::size_t c{axis}=rem%{dim};",
                f"    rem/={dim};",
            ]
        for out_axis, source_axis in enumerate(axes):
            source_coords[source_axis] = f"c{out_axis}"
        if any(coord is None for coord in source_coords):
            raise ValueError("invalid native RCCSD transpose coordinate map")
        index = typing.cast("list[str]", source_coords)[0] if source_coords else "0"
        for coord, spec_index in zip(
            source_coords[1:], source.spec.indices[1:], strict=True
        ):
            index = f"({index}*{_dim(spec_index)}+{coord})"
        lines += [
            f"    const double value={names[source._emit_index]}[{index}];",
            '    if(!std::isfinite(value)) throw std::runtime_error("nonfinite RCCSD transpose");',
            f"    {out}[flat]=value;",
            "  }",
        ]
    else:
        raise ValueError(f"unsupported native RCCSD CPU op {node.op}")
    return lines


def _prepare_program(program: Program) -> dict[int, str]:
    names = {}
    for number, node in enumerate(_execution_nodes(program)):
        object.__setattr__(node, "_emit_index", number)
        names[number] = f"n{number}"
    return names


def _cpu_function(
    program: Program,
    function_name: str,
    output_type: str,
    *,
    signature: str = "const Inputs& inputs",
    input_overrides: dict[str, str] | None = None,
    batch_dim: bool = False,
    output_fields: tuple[str, ...] | None = None,
    reuse_plan: IterationReusePlan | None = None,
    reuse_phase: typing.Literal["prepare", "dynamic"] | None = None,
    dimension_names: tuple[str, ...] = ("o", "v"),
) -> str:
    names = _prepare_program(program)
    if (reuse_plan is None) != (reuse_phase is None):
        raise ValueError("reuse emission requires both a plan and phase")
    retained = () if reuse_plan is None else reuse_plan.invariant_nodes
    retained_ids = {id(node) for node in retained}
    arena_plan = _arena_plan(program, retained_nodes=retained)
    input_overrides = {} if input_overrides is None else dict(input_overrides)
    dimensions = ",".join(f"std::size_t {name}" for name in dimension_names)
    if batch_dim:
        dimensions += ",std::size_t q"
    lines = [
        f"inline {output_type} {function_name}({dimensions},{signature},double* arena,std::size_t arena_elements){{",
        *(
            ["  const std::size_t n=checked_add(o,v);"]
            if dimension_names == ("o", "v")
            else []
        ),
        *(
            [_occupied_pair_declaration(checked=True)]
            if _uses_occupied_pairs(program)
            else []
        ),
        "  std::size_t cursor=0;",
        "  auto allocate=[&](std::size_t count)->double*{",
        "    const auto next=checked_add(cursor,count);",
        '    if(next>arena_elements) throw std::length_error("RCCSD generated CPU arena is too small");',
        "    double* result=arena+cursor; cursor=next; return result;",
        "  };",
        *[
            f"  double* slot{slot}=allocate({size});"
            for slot, size in enumerate(arena_plan.sizes)
        ],
    ]
    for number, node in enumerate(_execution_nodes(program)):
        if node.op == "input":
            input_name = node.attrs["name"]
            access = input_overrides.get(input_name)
            if access is None:
                access = _input_access(input_name)
            ctype = "std::int64_t" if node.spec.dtype == "int64" else "double"
            lines.append(f"  const {ctype}* {names[number]}={access};")
        else:
            selected = reuse_phase is None or (
                (id(node) in retained_ids) == (reuse_phase == "prepare")
            )
            if selected:
                lines += _cpu_node(
                    node, number, names, storage=f"slot{arena_plan.node_slots[number]}"
                )
            elif reuse_phase == "dynamic":
                lines.append(
                    f"  const double* {names[number]}=slot{arena_plan.node_slots[number]};"
                )
    if output_type == "void":
        lines.append("}")
        return "\n".join(lines)
    outputs = {
        key: names[typing.cast("typing.Any", value)._emit_index]
        for key, value in program.outputs.items()
    }
    if output_fields is not None:
        returned = [outputs[key] for key in output_fields]
    elif output_type == "IterationOutputs":
        returned = [
            f"*{outputs['correlation_energy']}",
            outputs["singles_residual"],
            outputs["doubles_residual"],
            outputs["next_t1"],
            outputs["next_t2"],
        ]
    elif output_type == "ReplayOutputs":
        returned = [
            f"*{outputs['correlation_energy']}",
            outputs["singles_residual"],
            outputs["doubles_residual"],
        ]
    elif output_type == "LambdaOutputs":
        returned = [outputs["bar_t1"], outputs["bar_t2"]]
    elif output_type == "ParameterOutput":
        if len(outputs) != 1:
            raise ValueError("RCCSD parameter VJP must expose exactly one output")
        returned = [next(iter(outputs.values()))]
    elif output_type == "HamiltonianOutputs":
        returned = [
            outputs["hcore"],
            outputs["eri"],
            outputs["overlap"],
            outputs["rotation_gradient"],
            outputs["stationarity"],
            outputs["orbital_rhs"],
        ]
    elif output_type == "HamiltonianControlOutputs":
        returned = [outputs["stationarity"], outputs["orbital_rhs"]]
    elif output_type == "HamiltonianSmallOutputs":
        returned = [
            outputs["hcore"],
            outputs["overlap"],
            outputs["rotation_gradient"],
            outputs["stationarity"],
            outputs["orbital_rhs"],
        ]
    elif output_type == "EriWeightOutput":
        returned = [outputs["eri"]]
    elif output_type == "OrbitalJvpOutput":
        returned = [outputs["d_fov"]]
    elif output_type == "TriplesResolventOutputs":
        returned = [outputs["x"], outputs["y"]]
    elif output_type == "TriplesResponseOutputs":
        returned = [outputs[f"bar_{name}"] for name in TRIPLES_RESPONSE_INPUTS]
    else:
        raise ValueError(f"unsupported RCCSD generated CPU output type {output_type}")
    lines.append("  return {" + ",".join(returned) + "};")
    lines.append("}")
    return "\n".join(lines)


def _required_function(
    program: Program,
    name: str,
    *,
    batch_dim: bool = False,
    retained_nodes: tuple[typing.Any, ...] = (),
    storage_slice: slice | None = None,
    dimension_names: tuple[str, ...] = ("o", "v"),
) -> str:
    pieces = _arena_plan(program, retained_nodes=retained_nodes).sizes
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
        _occupied_pair_declaration(checked=True)
        if _uses_occupied_pairs(program)
        else ""
    )
    return (
        f"inline std::size_t {name}({dimensions}){{"
        + (
            "[[maybe_unused]] const std::size_t n=checked_add(o,v);"
            if dimension_names == ("o", "v")
            else ""
        )
        + f"{pair_extent}{body}return required;}}"
    )


def _independent_admission(strict: Program, fast: Program, name: str) -> str:
    """Retain the original capacity ceiling and select the matching execution."""
    return "\n".join(
        (
            _required_function(strict, f"{name}_strict_arena_elements"),
            _required_function(fast, f"{name}_reassociated_arena_elements"),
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


def _independent_cpu(
    strict: Program,
    fast: Program,
    name: str,
    output_type: str,
    *,
    seeds: tuple[str, ...] = (),
) -> str:
    signature = "const Inputs& inputs" + "".join(
        f",const double* {seed}" for seed in seeds
    )
    arguments = (
        "o,v,inputs," + "".join(f"{seed}," for seed in seeds) + "arena,arena_elements"
    )
    return "\n".join(
        [
            *[
                _cpu_function(
                    program,
                    f"run_{name}_{variant}_cpu",
                    output_type,
                    signature=signature,
                    input_overrides={seed: seed for seed in seeds},
                )
                for variant, program in (("strict", strict), ("reassociated", fast))
            ],
            (
                f"inline {output_type} run_{name}_cpu(std::size_t o,std::size_t v,{signature},"
                "double* arena,std::size_t arena_elements){"
                f"return {name}_uses_reassociation(o,v)?run_{name}_reassociated_cpu({arguments}):"
                f"run_{name}_strict_cpu({arguments});}}"
            ),
        ]
    )


def cpu_header() -> str:
    """Share admission metadata with CUDA, but keep host evaluators CPU-only."""
    iteration = _prepare_production(iteration_program(*REPRESENTATIVE), "cpu")
    iteration_reuse = _iteration_reuse_plan(iteration)
    iteration_cuda = _prepare_production(iteration_program(*REPRESENTATIVE), "cuda")
    cuda_reuse = _iteration_reuse_plan(iteration_cuda)
    if iteration_reuse.identity != cuda_reuse.identity or _arena_plan(
        iteration, retained_nodes=iteration_reuse.invariant_nodes
    ) != _arena_plan(iteration_cuda, retained_nodes=cuda_reuse.invariant_nodes):
        raise ValueError("iteration CPU/CUDA reuse proof or pinned arena diverged")
    iteration_bindings = [
        recipe
        for node in iteration_cuda.live_nodes
        if (recipe := (_packed_matrix_gemm(node) or _packed_batched_matrix_gemm(node)))
        is not None
    ]
    iteration_dimensions = sorted(
        {dimension for recipe in iteration_bindings for dimension in recipe[2:]}
    )
    expanded = build_ccsd_program(*REPRESENTATIVE, form="expanded", diagnostics=False)
    replay = _prepare_production(expanded, "cpu", preserve_reduction_order=True)
    replay_fast = _reassociated_independent(expanded, "cpu")
    lambda_programs = build_lambda_programs(*REPRESENTATIVE, form="shared")
    lambda_independent = build_lambda_programs(*REPRESENTATIVE, form="expanded")
    lambda_rhs = _prepare_production(lambda_programs.energy_vjp.program, "cpu")
    lambda_transpose = _prepare_production(lambda_programs.residual_vjp.program, "cpu")
    independent_rhs = _prepare_production(
        lambda_independent.energy_vjp.program,
        "cpu",
        preserve_reduction_order=True,
    )
    independent_transpose = _prepare_production(
        lambda_independent.residual_vjp.program,
        "cpu",
        preserve_reduction_order=True,
    )
    independent_rhs_fast = _reassociated_independent(
        lambda_independent.energy_vjp.program, "cpu"
    )
    independent_transpose_fast = _reassociated_independent(
        lambda_independent.residual_vjp.program, "cpu"
    )
    parameter_vjps = {
        parameter: _prepare_production(
            build_parameter_vjp(lambda_programs.primal, parameter).program,
            "cpu",
        )
        for parameter in PARAMETERS
    }
    hamiltonian = build_hamiltonian_programs(
        *REPRESENTATIVE, explicit_density_input=True
    )
    hamiltonian_control = _prepare_production(
        Program(
            {
                name: hamiltonian.weights.outputs[name]
                for name in ("stationarity", "orbital_rhs")
            },
            provenance={
                "parent": hamiltonian.weights.logical_hash,
                "scope": "orbital-control response without retained ERI cotangent",
            },
        ),
        "cpu",
    )
    hamiltonian_weights = _prepare_production(hamiltonian.weights, "cpu")
    hamiltonian_small_weights = _prepare_production(
        build_hamiltonian_small_weight_program(
            *REPRESENTATIVE, explicit_density_input=True
        ),
        "cpu",
    )
    hamiltonian_eri_weights = _prepare_production(
        build_hamiltonian_eri_weight_program(
            *REPRESENTATIVE, explicit_density_input=True
        ),
        "cpu",
    )
    orbital_jvp = _prepare_production(hamiltonian.orbital_jvp.program, "cpu")
    fock_weights = _prepare_production(
        build_fock_weight_program(*REPRESENTATIVE, explicit_density_input=True),
        "cpu",
    )
    fock_small_weights = _prepare_production(
        build_fock_small_weight_program(*REPRESENTATIVE, explicit_density_input=True),
        "cpu",
    )
    hamiltonian_input_names = tuple(
        sorted(
            n.attrs["name"] for n in hamiltonian_weights.live_nodes if n.op == "input"
        )
    )
    hamiltonian_control_input_names = tuple(
        sorted(
            n.attrs["name"] for n in hamiltonian_control.live_nodes if n.op == "input"
        )
    )
    orbital_jvp_input_names = tuple(
        sorted(n.attrs["name"] for n in orbital_jvp.live_nodes if n.op == "input")
    )
    fock_weight_input_names = tuple(
        sorted(n.attrs["name"] for n in fock_weights.live_nodes if n.op == "input")
    )
    triples_primal = build_runtime_tile_triples_program(*REPRESENTATIVE, capacity=6)
    triples_response = _prepare_production(
        transpose_program(
            triples_primal,
            ("triples_energy",),
            inputs=TRIPLES_RESPONSE_INPUTS,
            max_elements=100_000_000,
        ).program,
        "cpu",
    )
    triples_input_nodes = {
        n.attrs["name"]: n for n in triples_response.live_nodes if n.op == "input"
    }
    triples_input_names = tuple(sorted(triples_input_nodes))
    response_seed_signature = (
        "const Inputs& inputs,const double* bar_correlation_energy,"
        "const double* bar_singles_residual,const double* bar_doubles_residual"
    )
    response_seed_overrides = {
        "bar_correlation_energy": "bar_correlation_energy",
        "bar_singles_residual": "bar_singles_residual",
        "bar_doubles_residual": "bar_doubles_residual",
    }
    return "\n".join(
        [
            "// Generated by tools/generate_rccsd_native.py from #148 TensorIR.",
            "#pragma once",
            "#include <algorithm>",
            "#include <cmath>",
            "#include <cstddef>",
            "#include <cstdint>",
            "#include <initializer_list>",
            "#include <limits>",
            "#include <stdexcept>",
            canonical_denominators_cpp(),
            restricted_pairs_cpp(),
            "namespace generativeqc::cc::generated {",
            _scaled_bilinear_cpp(),
            'inline std::size_t checked_add(std::size_t a,std::size_t b){if(b>std::numeric_limits<std::size_t>::max()-a)throw std::length_error("RCCSD size overflow");return a+b;}',
            'inline std::size_t checked_product(std::initializer_list<std::size_t> values){std::size_t x=1;for(auto v:values){if(v&&x>std::numeric_limits<std::size_t>::max()/v)throw std::length_error("RCCSD size overflow");x*=v;}return x;}',
            "struct Inputs {",
            *[f"  const double* {name}{{}};" for name in INPUT_NAMES],
            "  const double* canonical_eps{}; double canonical_level_shift{};",
            "};",
            "struct IterationOutputs { double energy{}; const double* r1{}; const double* r2{}; const double* next_t1{}; const double* next_t2{}; };",
            "struct ReplayOutputs { double energy{}; const double* r1{}; const double* r2{}; };",
            "struct LambdaOutputs { const double* t1{}; const double* t2{}; };",
            "struct ParameterOutput { const double* values{}; };",
            "struct HamiltonianWeightInputs {",
            *[f"  const double* {name}{{}};" for name in hamiltonian_input_names],
            "};",
            "struct OrbitalJvpInputs {",
            *[f"  const double* {name}{{}};" for name in orbital_jvp_input_names],
            "};",
            "struct FockWeightInputs {",
            *[f"  const double* {name}{{}};" for name in fock_weight_input_names],
            "};",
            "struct TriplesResponseInputs {",
            *[
                f"  const {'std::int64_t' if triples_input_nodes[name].spec.dtype == 'int64' else 'double'}* {name}{{}};"
                for name in triples_input_names
            ],
            "};",
            "struct HamiltonianOutputs { const double* hcore{}; const double* eri{}; const double* overlap{}; const double* rotation_gradient{}; const double* stationarity{}; const double* orbital_rhs{}; };",
            "struct HamiltonianControlOutputs { const double* stationarity{}; const double* orbital_rhs{}; };",
            "struct HamiltonianSmallOutputs { const double* hcore{}; const double* overlap{}; const double* rotation_gradient{}; const double* stationarity{}; const double* orbital_rhs{}; };",
            "struct EriWeightOutput { const double* eri{}; };",
            "struct OrbitalJvpOutput { const double* d_fov{}; };",
            "struct TriplesResponseOutputs {",
            *[f"  const double* {name}{{}};" for name in TRIPLES_RESPONSE_INPUTS],
            "};",
            f'inline constexpr const char* iteration_equation_hash="{iteration.provenance["physical_equation"]}";',
            f"inline constexpr std::size_t iteration_prepared_contractions={len(iteration_bindings)};",
            (
                "inline bool iteration_prepared_dimensions_fit(std::size_t o,std::size_t v){"
                "[[maybe_unused]] const auto n=checked_add(o,v);try{return "
                "iteration_prepared_contractions!=0 && "
                + " && ".join(
                    f"{dimension}<=2147483647ULL" for dimension in iteration_dimensions
                )
                + ";}catch(const std::length_error&){return false;}}"
            ),
            f'inline constexpr const char* iteration_program_hash="{iteration.logical_hash}";',
            f'inline constexpr const char* iteration_reuse_plan_hash="{iteration_reuse.identity}";',
            f"inline constexpr std::size_t iteration_invariant_operation_count={len(iteration_reuse.invariant_nodes)};",
            f"inline constexpr std::size_t iteration_dynamic_operation_count={len(iteration_reuse.dynamic_nodes)};",
            f'inline constexpr const char* replay_equation_hash="{replay.logical_hash}";',
            f'inline constexpr const char* lambda_rhs_program_hash="{lambda_rhs.logical_hash}";',
            f'inline constexpr const char* lambda_transpose_program_hash="{lambda_transpose.logical_hash}";',
            f'inline constexpr const char* lambda_independent_rhs_program_hash="{independent_rhs.logical_hash}";',
            f'inline constexpr const char* lambda_independent_transpose_program_hash="{independent_transpose.logical_hash}";',
            *[
                f'inline constexpr const char* parameter_{parameter}_program_hash="{program.logical_hash}";'
                for parameter, program in parameter_vjps.items()
            ],
            f'inline constexpr const char* hamiltonian_weights_program_hash="{hamiltonian_weights.logical_hash}";',
            f'inline constexpr const char* hamiltonian_control_program_hash="{hamiltonian_control.logical_hash}";',
            f'inline constexpr const char* hamiltonian_small_weights_program_hash="{hamiltonian_small_weights.logical_hash}";',
            f'inline constexpr const char* hamiltonian_eri_weights_program_hash="{hamiltonian_eri_weights.logical_hash}";',
            f'inline constexpr const char* orbital_jvp_program_hash="{orbital_jvp.logical_hash}";',
            f'inline constexpr const char* fock_weights_program_hash="{fock_weights.logical_hash}";',
            f'inline constexpr const char* fock_small_weights_program_hash="{fock_small_weights.logical_hash}";',
            f'inline constexpr const char* triples_response_program_hash="{triples_response.logical_hash}";',
            _required_function(iteration, "iteration_arena_elements"),
            _required_function(
                iteration,
                "iteration_reuse_arena_elements",
                retained_nodes=iteration_reuse.invariant_nodes,
            ),
            _independent_admission(replay, replay_fast, "replay"),
            _required_function(lambda_rhs, "lambda_rhs_arena_elements"),
            _required_function(lambda_transpose, "lambda_transpose_arena_elements"),
            _independent_admission(
                independent_rhs, independent_rhs_fast, "lambda_independent_rhs"
            ),
            _independent_admission(
                independent_transpose,
                independent_transpose_fast,
                "lambda_independent_transpose",
            ),
            *[
                _required_function(program, f"parameter_{parameter}_arena_elements")
                for parameter, program in parameter_vjps.items()
            ],
            _required_function(
                hamiltonian_weights, "hamiltonian_weights_arena_elements"
            ),
            _required_function(
                hamiltonian_control, "hamiltonian_control_arena_elements"
            ),
            _required_function(
                hamiltonian_small_weights, "hamiltonian_small_weights_arena_elements"
            ),
            _required_function(
                hamiltonian_eri_weights, "hamiltonian_eri_weights_arena_elements"
            ),
            _required_function(orbital_jvp, "orbital_jvp_arena_elements"),
            _required_function(fock_weights, "fock_weights_arena_elements"),
            _required_function(fock_small_weights, "fock_small_weights_arena_elements"),
            _required_function(
                triples_response, "triples_response_arena_elements", batch_dim=True
            ),
            "#ifndef __CUDACC__",
            _cpu_function(iteration, "run_iteration_cpu", "IterationOutputs"),
            _cpu_function(
                iteration,
                "run_iteration_reuse_prepare_cpu",
                "void",
                reuse_plan=iteration_reuse,
                reuse_phase="prepare",
            ),
            _cpu_function(
                iteration,
                "run_iteration_reused_cpu",
                "IterationOutputs",
                reuse_plan=iteration_reuse,
                reuse_phase="dynamic",
            ),
            _independent_cpu(replay, replay_fast, "replay", "ReplayOutputs"),
            _cpu_function(
                lambda_rhs,
                "run_lambda_rhs_cpu",
                "LambdaOutputs",
                signature="const Inputs& inputs,const double* bar_correlation_energy",
                input_overrides={"bar_correlation_energy": "bar_correlation_energy"},
            ),
            _cpu_function(
                lambda_transpose,
                "run_lambda_transpose_cpu",
                "LambdaOutputs",
                signature=(
                    "const Inputs& inputs,const double* bar_singles_residual,"
                    "const double* bar_doubles_residual"
                ),
                input_overrides={
                    "bar_singles_residual": "bar_singles_residual",
                    "bar_doubles_residual": "bar_doubles_residual",
                },
            ),
            _independent_cpu(
                independent_rhs,
                independent_rhs_fast,
                "lambda_independent_rhs",
                "LambdaOutputs",
                seeds=("bar_correlation_energy",),
            ),
            _independent_cpu(
                independent_transpose,
                independent_transpose_fast,
                "lambda_independent_transpose",
                "LambdaOutputs",
                seeds=("bar_singles_residual", "bar_doubles_residual"),
            ),
            *[
                _cpu_function(
                    program,
                    f"run_parameter_{parameter}_cpu",
                    "ParameterOutput",
                    signature=response_seed_signature,
                    input_overrides=response_seed_overrides,
                )
                for parameter, program in parameter_vjps.items()
            ],
            _cpu_function(
                hamiltonian_weights,
                "run_hamiltonian_weights_cpu",
                "HamiltonianOutputs",
                signature="const HamiltonianWeightInputs& inputs",
                input_overrides={
                    name: f"inputs.{name}" for name in hamiltonian_input_names
                },
            ),
            _cpu_function(
                hamiltonian_control,
                "run_hamiltonian_control_cpu",
                "HamiltonianControlOutputs",
                signature="const HamiltonianWeightInputs& inputs",
                input_overrides={
                    name: f"inputs.{name}" for name in hamiltonian_control_input_names
                },
            ),
            _cpu_function(
                hamiltonian_small_weights,
                "run_hamiltonian_small_weights_cpu",
                "HamiltonianSmallOutputs",
                signature="const HamiltonianWeightInputs& inputs",
                input_overrides={
                    name: f"inputs.{name}" for name in hamiltonian_input_names
                },
            ),
            _cpu_function(
                hamiltonian_eri_weights,
                "run_hamiltonian_eri_weights_cpu",
                "EriWeightOutput",
                signature="const HamiltonianWeightInputs& inputs",
                input_overrides={
                    name: f"inputs.{name}" for name in hamiltonian_input_names
                },
            ),
            _cpu_function(
                orbital_jvp,
                "run_orbital_jvp_cpu",
                "OrbitalJvpOutput",
                signature="const OrbitalJvpInputs& inputs",
                input_overrides={
                    name: f"inputs.{name}" for name in orbital_jvp_input_names
                },
            ),
            _cpu_function(
                fock_weights,
                "run_fock_weights_cpu",
                "HamiltonianOutputs",
                signature="const FockWeightInputs& inputs",
                input_overrides={
                    name: f"inputs.{name}" for name in fock_weight_input_names
                },
            ),
            _cpu_function(
                fock_small_weights,
                "run_fock_small_weights_cpu",
                "HamiltonianSmallOutputs",
                signature="const FockWeightInputs& inputs",
                input_overrides={
                    name: f"inputs.{name}" for name in fock_weight_input_names
                },
            ),
            _cpu_function(
                triples_response,
                "run_triples_response_cpu",
                "TriplesResponseOutputs",
                signature="const TriplesResponseInputs& inputs",
                input_overrides={
                    name: f"inputs.{name}" for name in triples_input_names
                },
                batch_dim=True,
            ),
            "#endif",
            "}",
            "",
        ]
    )


def _parallel_scalar_reduction_kernel(
    node: typing.Any,
    number: int,
    prefix: str,
    arguments: list[str],
    *,
    batch_dim: bool,
    dynamic_node_number: bool = False,
) -> str | None:
    """Emit a deterministic block-parallel FP64 scalar reduction.

    The native RCCSD iteration used to assign a scalar output to one CUDA
    thread, leaving millions of contraction terms serial.  This lowering
    flattens the same lexicographic reduction domain across one 256-thread
    block and delegates the deterministic block combine to the shared tensor provider.
    Small domains and providers without block reduction keep the historical
    source-major serial order. Callers must
    opt in explicitly; independent physical replay therefore remains the
    serial acceptance oracle.
    """
    diagnostic_node = "node_number" if dynamic_node_number else number
    if node.spec.indices or node.op not in ("reduce", "einsum"):
        return None

    decode: list[str] = []
    if node.op == "reduce":
        source = node.inputs[0]
        axes = tuple(node.attrs["axes"])
        if axes != tuple(range(len(source.spec.indices))):
            return None
        if any(_dim(index) == "q" for index in source.spec.indices) and not batch_dim:
            return None
        reduction_count = _device_size(source.spec)
        term = "a0[r]"
        result = "sum"
    else:
        if tuple(node.attrs["output"]):
            return None
        dims = _label_dims(node)
        reduced = sorted(dims)
        if not reduced or ("q" in (dims[label] for label in reduced) and not batch_dim):
            return None
        reduction_count = "*".join(dims[label] for label in reduced)
        decode.append("std::size_t rem=r;")
        for label in reversed(reduced):
            dim = dims[label]
            decode += [f"const std::size_t l{label}=rem%{dim};", f"rem/={dim};"]
        factors = [
            f"a{i}[{_flat_index(tuple(labels), source.spec)}]"
            for i, (source, labels) in enumerate(
                zip(node.inputs, node.attrs["labels"], strict=True)
            )
        ]
        term = factors[0]
        for factor in factors[1:]:
            term = f"__dmul_rn({term},{factor})"
        result = f"__dmul_rn({_fraction(node.attrs['coefficient'])},sum)"

    def contribution(indent: str) -> list[str]:
        return [
            *(f"{indent}{line}" for line in decode),
            f"{indent}sum=__dadd_rn(sum,{term});",
        ]

    serial = "\n".join(contribution("      "))
    parallel = "\n".join(contribution("    "))
    orbital_declaration = (
        "  const std::size_t n=o+v;\n"
        if any(
            _dim(index) == "n"
            for source in node.inputs
            for index in source.spec.indices
        )
        else ""
    )
    return f"""__global__ void {prefix}_node_{number}({",".join(arguments)}){{
{orbital_declaration}#if GENERATIVEQC_TENSOR_HAS_STRICT_FP64_BLOCK_REDUCE
  using BlockReduce = generativeqc::tensor::StrictFp64BlockReduce<256>;
  __shared__ BlockReduce::TempStorage temp_storage;
#endif
  const std::size_t reduction_count={reduction_count};
#if GENERATIVEQC_TENSOR_HAS_STRICT_FP64_BLOCK_REDUCE
  if(reduction_count<32)
#endif
  {{
    if(threadIdx.x==0){{
      double sum=0.0;
      for(std::size_t r=0;r<reduction_count;++r){{
{serial}
      }}
      out[0]=generativeqc_tensor::finite({result},error,{diagnostic_node});
    }}
    return;
  }}
#if GENERATIVEQC_TENSOR_HAS_STRICT_FP64_BLOCK_REDUCE
  double sum=0.0;
  for(std::size_t r=threadIdx.x;r<reduction_count;r+=blockDim.x){{
{parallel}
  }}
  sum=BlockReduce::sum(sum,temp_storage);
  if(threadIdx.x==0)
    out[0]=generativeqc_tensor::finite({result},error,{diagnostic_node});
#endif
}}"""


def _cuda_kernel(
    node: typing.Any,
    number: int,
    prefix: str,
    names: dict[int, str],
    *,
    batch_dim: bool = False,
    parallel_scalar_reductions: bool = False,
    dimension_names: tuple[str, ...] = ("o", "v"),
    dynamic_node_number: bool = False,
) -> str:
    """Emit node arithmetic, optionally binding its diagnostic ID at launch."""
    diagnostic_node = "node_number" if dynamic_node_number else number
    diagnostic_error = "node_number+1" if dynamic_node_number else number + 1
    size = _device_size(node.spec)
    arguments = [
        f"const {'std::int64_t' if source.spec.dtype == 'int64' else 'double'}* a{i}"
        for i, source in enumerate(node.inputs)
    ]
    arguments += ["double* out", *(f"std::size_t {name}" for name in dimension_names)]
    if _canonical_d2_consumer(node):
        arguments += ["const double* canonical_eps", "double canonical_level_shift"]
    if batch_dim:
        arguments.append("std::size_t q")
    arguments.append("int* error")
    if dynamic_node_number:
        arguments.append("int node_number")
    if parallel_scalar_reductions:
        parallel = _parallel_scalar_reduction_kernel(
            node,
            number,
            prefix,
            arguments,
            batch_dim=batch_dim,
            dynamic_node_number=dynamic_node_number,
        )
        if parallel is not None:
            return parallel
    uses_complete_orbital = any(
        _dim(index) == "n"
        for spec in (node.spec, *(source.spec for source in node.inputs))
        for index in spec.indices
    )
    uses_occupied_pairs = any(
        _dim(index) == "occupied_pairs"
        for spec in (node.spec, *(source.spec for source in node.inputs))
        for index in spec.indices
    )
    lines = [
        f"__global__ void {prefix}_node_{number}({','.join(arguments)}){{",
        *(["  const std::size_t n=o+v;"] if uses_complete_orbital else []),
        *([_occupied_pair_declaration(checked=False)] if uses_occupied_pairs else []),
        f"  const std::size_t count={size};",
        "  for(std::size_t flat=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;flat<count;flat+=std::size_t(blockDim.x)*gridDim.x){",
    ]
    if node.op == "constant":
        lines.append(f"out[flat]={_runtime_constant(node)};")
    elif node.op == "reshape":
        lines.append("out[flat]=a0[flat];")
    elif node.op == "add":
        terms = [
            f"{_fraction(c)}*a{i}[flat]"
            for i, c in enumerate(node.attrs["coefficients"])
        ]
        expression = " + ".join(terms)
        if node.spec.dtype == "float32":
            terms = [
                f"__fmul_rn({_float32_native_source(_fraction(coefficient))},a{index}[flat])"
                for index, coefficient in enumerate(node.attrs["coefficients"])
            ]
            expression = terms[0]
            for term in terms[1:]:
                expression = f"__fadd_rn({expression},{term})"
        lines += [
            f"    const double value={expression};",
            f"    out[flat]=generativeqc_tensor::finite(value,error,{diagnostic_node});",
        ]
    elif node.op == "divide":
        denominator = "a1[flat]"
        if _canonical_d2_consumer(node):
            denominator = (
                "(canonical_eps ? ::generativeqc::cc::generated::canonical_d2_at("
                "flat,o,v,canonical_eps,canonical_level_shift) : a1[flat])"
            )
        lines += [
            f"    out[flat]=generativeqc_tensor::quotient(a0[flat],{denominator},error,{diagnostic_node});"
        ]
    elif node.op == "multiply":
        lines.append(
            f"    out[flat]=generativeqc_tensor::finite(__dmul_rn(a0[flat],a1[flat]),error,{diagnostic_node});"
        )
    elif node.op == "scaled_bilinear":
        args = ",".join(f"a{i}[flat]" for i in range(6))
        lines.append(
            f"    out[flat]=triples_scaled_bilinear({args},error,{diagnostic_node});"
        )
    elif node.op in (
        "broadcast",
        "reduce",
        "runtime_indexed_select",
        "runtime_indexed_scatter_add",
    ):
        source = node.inputs[0]
        axes = tuple(node.attrs["axes"])
        coords = [f"c{axis}" for axis in range(len(node.spec.indices))]
        if coords:
            lines.append("    std::size_t rem=flat;")
        for axis in reversed(range(len(coords))):
            dim = _dim(node.spec.indices[axis])
            lines += [f"    const std::size_t c{axis}=rem%{dim};", f"    rem/={dim};"]
        if node.op == "broadcast":
            index = _flat_coords([coords[axis] for axis in axes], source.spec)
            lines.append(
                f"    out[flat]=generativeqc_tensor::finite(a0[{index}],error,{diagnostic_node});"
            )
        elif node.op == "reduce":
            remaining = iter(coords)
            source_coords = [
                f"r{axis}" if axis in axes else next(remaining)
                for axis in range(len(source.spec.indices))
            ]
            lines.append("    double sum=0.0;")
            # Match the source-major CPU accumulation order for each output.
            for axis in sorted(axes):
                lines.append(
                    f"    for(std::size_t r{axis}=0;r{axis}<{_dim(source.spec.indices[axis])};++r{axis}){{"
                )
            index = _flat_coords(source_coords, source.spec)
            lines.append(f"    sum=__dadd_rn(sum,a0[{index}]);")
            lines += ["    }"] * len(axes)
            lines.append(
                f"    out[flat]=generativeqc_tensor::finite(sum,error,{diagnostic_node});"
            )
        elif node.op == "runtime_indexed_select":
            remaining = iter(coords[1:])
            source_coords = []
            lines.append("    bool valid=true;")
            for axis, index in enumerate(source.spec.indices):
                if axis in axes:
                    map_index = axes.index(axis) + 1
                    lines += [
                        f"    const auto m{axis}=a{map_index}[c0];",
                        f"    valid=valid && m{axis}>=0 && static_cast<std::size_t>(m{axis})<{_dim(index)};",
                    ]
                    source_coords.append(f"static_cast<std::size_t>(m{axis})")
                else:
                    source_coords.append(next(remaining))
            index = _flat_coords(source_coords, source.spec)
            lines += [
                f"    if(!valid){{atomicCAS(error,0,{diagnostic_error});out[flat]=0.0;continue;}}",
                f"    out[flat]=generativeqc_tensor::finite(a0[{index}],error,{diagnostic_node});",
            ]
        else:
            # One writer per destination, reducing matching lanes in source order.
            # This deliberately avoids atomic FP adds and their nondeterminism.
            source_coords = [
                "lane",
                *[coord for axis, coord in enumerate(coords) if axis not in axes],
            ]
            index = _flat_coords(source_coords, source.spec)
            lines += [
                "    double sum=0.0;",
                "    for(std::size_t lane=0;lane<q;++lane){",
                "      bool valid=true,match=true;",
            ]
            for map_index, axis in enumerate(axes, 1):
                dim = _dim(node.spec.indices[axis])
                lines += [
                    f"      const auto m{axis}=a{map_index}[lane];",
                    f"      valid=valid && m{axis}>=0 && static_cast<std::size_t>(m{axis})<{dim};",
                    f"      match=match && static_cast<std::size_t>(m{axis})==c{axis};",
                ]
            lines += [
                f"      if(!valid){{atomicCAS(error,0,{diagnostic_error});continue;}}",
                f"      if(match) sum=__dadd_rn(sum,a0[{index}]);",
                "    }",
                f"    out[flat]=generativeqc_tensor::finite(sum,error,{diagnostic_node});",
            ]
    elif node.op == "einsum":
        labels = node.attrs["labels"]
        output = tuple(node.attrs["output"])
        dims = _label_dims(node)
        all_labels = sorted(dims)
        reduced = [label for label in all_labels if label not in output]
        if output:
            lines.append("    std::size_t rem=flat;")
        for label in reversed(output):
            dim = dims[label]
            lines += [f"    const std::size_t l{label}=rem%{dim};", f"    rem/={dim};"]
        lines.append("    double sum=0.0;")
        indent = "    "
        for label in reduced:
            dim = dims[label]
            lines.append(
                f"{indent}for(std::size_t l{label}=0;l{label}<{dim};++l{label}){{"
            )
            indent += "  "
        factors = []
        for i, (source, source_labels) in enumerate(
            zip(node.inputs, labels, strict=True)
        ):
            factors.append(f"a{i}[{_flat_index(tuple(source_labels), source.spec)}]")
        product = factors[0]
        for factor in factors[1:]:
            product = f"__dmul_rn({product},{factor})"
        lines.append(f"{indent}sum=__dadd_rn(sum,{product});")
        for _ in reduced:
            indent = indent[:-2]
            lines.append(f"{indent}}}")
        coefficient = _fraction(node.attrs["coefficient"])
        lines += [
            f"    const double value=__dmul_rn({coefficient},sum);",
            f"    out[flat]=generativeqc_tensor::finite(value,error,{diagnostic_node});",
        ]
    elif node.op == "slice":
        source = node.inputs[0]
        ranges = tuple(node.attrs["ranges"])
        rank = len(node.spec.indices)
        if len(ranges) != rank:
            raise ValueError("runtime RCCSD CUDA slice rank mismatch")
        if rank:
            lines.append("    std::size_t rem=flat;")
        coords = [""] * rank
        for axis in reversed(range(rank)):
            dim = _dim(node.spec.indices[axis])
            lines += [
                f"    const std::size_t c{axis}=rem%{dim};",
                f"    rem/={dim};",
            ]
            coords[axis] = (
                f"(c{axis}+{_runtime_bound(ranges[axis][0], source.spec.indices[axis])})"
            )
        source_index = _flat_coords(coords, source.spec)
        lines += [
            f"    const double value=a0[{source_index}];",
            f"    out[flat]=generativeqc_tensor::finite(value,error,{diagnostic_node});",
        ]
    elif node.op == "scatter_add":
        source = node.inputs[0]
        axis = node.attrs["axis"]
        positions = tuple(node.attrs["positions"])
        if not positions or positions != tuple(range(positions[0], positions[-1] + 1)):
            raise ValueError("runtime RCCSD CUDA scatter requires contiguous positions")
        offset = _runtime_bound(positions[0], node.spec.indices[axis])
        source_dim = _dim(source.spec.indices[axis])
        rank = len(node.spec.indices)
        if rank:
            lines.append("    std::size_t rem=flat;")
        coords = [""] * rank
        for target_axis in reversed(range(rank)):
            dim = _dim(node.spec.indices[target_axis])
            lines += [
                f"    const std::size_t c{target_axis}=rem%{dim};",
                f"    rem/={dim};",
            ]
            coords[target_axis] = f"c{target_axis}"
        source_coords = list(coords)
        source_coords[axis] = f"(c{axis}-{offset})"
        source_index = _flat_coords(source_coords, source.spec)
        lines += [
            f"    if(c{axis}<{offset} || c{axis}>={offset}+{source_dim}){{",
            "      out[flat]=0.0;",
            "    }else{",
            f"      const double value=a0[{source_index}];",
            f"      out[flat]=generativeqc_tensor::finite(value,error,{diagnostic_node});",
            "    }",
        ]
    elif node.op == "transpose":
        source = node.inputs[0]
        rank = len(node.spec.indices)
        axes = tuple(node.attrs["axes"])
        if len(axes) != rank or sorted(axes) != list(range(rank)):
            raise ValueError("invalid native RCCSD CUDA transpose permutation")
        source_coords: list[str | None] = [None] * rank
        if rank:
            lines.append("    std::size_t rem=flat;")
        for axis in reversed(range(rank)):
            dim = _dim(node.spec.indices[axis])
            lines += [
                f"    const std::size_t c{axis}=rem%{dim};",
                f"    rem/={dim};",
            ]
        for out_axis, source_axis in enumerate(axes):
            source_coords[source_axis] = f"c{out_axis}"
        if any(coord is None for coord in source_coords):
            raise ValueError("invalid native RCCSD CUDA transpose coordinate map")
        index = typing.cast("list[str]", source_coords)[0] if source_coords else "0"
        for coord, spec_index in zip(
            source_coords[1:], source.spec.indices[1:], strict=True
        ):
            index = f"({index}*{_dim(spec_index)}+{coord})"
        lines += [
            f"    const double value=a0[{index}];",
            f"    out[flat]=generativeqc_tensor::finite(value,error,{diagnostic_node});",
        ]
    else:
        raise ValueError(f"unsupported native RCCSD CUDA op {node.op}")
    lines += ["  }", "}"]
    source = "\n".join(lines)
    if node.spec.dtype == "float32":
        source = _float32_native_source(source)
    return source


def _float32_native_source(source: str) -> str:
    """Spell the uniform FP32 native schedule with round-to-nearest arithmetic.

    The caller supplies a typed FP32 TensorIR graph; this only selects C++
    scalar spellings, literals and CUDA intrinsics, never rewrites equations.
    Mixed-dtype programs are refused by the native emitter instead of relying
    on implicit pointer casts. FP64 schedules do not pass through this helper.
    """
    source = re.sub(r"\bdouble\b", "float", source)
    source = re.sub(r"\b__d(mul|add|sub|div)_rn\b", r"__f\1_rn", source)
    return re.sub(r"(?<![\w.])(\d+\.0)(?![\w.])", r"\1f", source)


def _packed_matrix_gemm(node: typing.Any) -> tuple[str, str, str, str, str] | None:
    """Derive a packed row-major matrix call, without an extra packing arena.

    The optional native consumer supplies stream-bound BLAS and finite auditing.
    Scalars, batches and contractions needing packing retain the
    ordinary generated kernel. No equation or contraction order is rewritten.
    """
    if node.op != "einsum":
        return None
    g = gemm_contract(node)
    if (
        g is None
        or g.batch_labels
        or not g.m_labels
        or not g.n_labels
        or not g.k_labels
        or g.output_labels != g.m_labels + g.n_labels
    ):
        return None

    def trans(labels: tuple, rows: tuple, cols: tuple) -> str | None:
        if labels == rows + cols:
            return "N"
        if labels == cols + rows:
            return "T"
        return None

    ta = trans(g.a_labels, g.m_labels, g.k_labels)
    tb = trans(g.b_labels, g.k_labels, g.n_labels)
    if ta is None or tb is None:
        return None
    dims = _label_dims(node)

    def extent(labels: tuple) -> str:
        if len(labels) == 1:
            return dims[labels[0]]
        return "checked_product({" + ",".join(dims[label] for label in labels) + "})"

    return ta, tb, extent(g.m_labels), extent(g.n_labels), extent(g.k_labels)


def _packed_batched_matrix_gemm(
    node: typing.Any,
) -> tuple[str, str, str, str, str, str] | None:
    """Recognize leading packed batches; every matrix has an explicit stride.

    One-sided Q axes are folded into ordinary GEMMs by _packed_matrix_gemm.
    Here Q must be shared by both operands and survive in the output.
    """
    if node.op != "einsum":
        return None
    g = gemm_contract(node)
    if (
        g is None
        or not g.batch_labels
        or not g.m_labels
        or not g.n_labels
        or not g.k_labels
        or g.output_labels != g.c_order
    ):
        return None

    def trans(labels: tuple, rows: tuple, cols: tuple) -> str | None:
        if labels == g.batch_labels + rows + cols:
            return "N"
        if labels == g.batch_labels + cols + rows:
            return "T"
        return None

    ta, tb = (
        trans(g.a_labels, g.m_labels, g.k_labels),
        trans(g.b_labels, g.k_labels, g.n_labels),
    )
    if ta is None or tb is None:
        return None
    dims = _label_dims(node)

    def extent(labels: tuple) -> str:
        return "checked_product({" + ",".join(dims[i] for i in labels) + "})"

    return (
        ta,
        tb,
        extent(g.batch_labels),
        extent(g.m_labels),
        extent(g.n_labels),
        extent(g.k_labels),
    )


class CudaKernelPool:
    """Intern exact emitted kernels within one CUDA translation unit/namespace.

    Only the entry symbol and diagnostic node number are abstracted. The full
    emitted signature/body still authenticates dimensions, dtype, indexing,
    coefficients, reduction order and error checks. Runners retain every launch
    and pass their original node number, so sharing changes compilation work,
    not graph work, arena lifetimes or failure attribution.
    Distinct translation units in the same C++ namespace must use distinct
    owner identifiers so equivalent kernels cannot introduce duplicate symbols.
    """

    def __init__(self, owner: str) -> None:
        if not isinstance(owner, str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", owner
        ):
            raise ValueError("CUDA kernel pool owner must be a C++ identifier")
        self._owner = owner
        self._symbols: dict[str, str] = {}

    def emit(
        self,
        node: typing.Any,
        *,
        batch_dim: bool = False,
        parallel_scalar_reductions: bool = False,
        dimension_names: tuple[str, ...] = ("o", "v"),
    ) -> tuple[str, str]:
        """Return a launch symbol and its definition only on first use."""
        source = _cuda_kernel(
            node,
            0,
            "shared",
            {},
            batch_dim=batch_dim,
            parallel_scalar_reductions=parallel_scalar_reductions,
            dimension_names=dimension_names,
            dynamic_node_number=True,
        )
        if source in self._symbols:
            return self._symbols[source], ""
        symbol = self._owner + "_node_" + sha256(source.encode("utf-8")).hexdigest()
        self._symbols[source] = symbol
        return symbol, source.replace("shared_node_0(", f"{symbol}(", 1)


def _cuda_program(
    program: Program,
    prefix: str,
    output_type: str,
    *,
    input_overrides: dict[str, str] | None = None,
    arena_field: str | None = None,
    state_type: str = "CudaState",
    batch_dim: bool = False,
    output_fields: tuple[str, ...] | None = None,
    reset_error: bool = True,
    prepared_contractions: str | None = None,
    kernel_prefix: str | None = None,
    emit_kernels: bool = True,
    elide_native_copy_roundtrips: bool = False,
    parallel_scalar_reductions: bool = False,
    reuse_plan: IterationReusePlan | None = None,
    reuse_phase: typing.Literal["prepare", "dynamic"] | None = None,
    reuse_storage_nodes: tuple[typing.Any, ...] | None = None,
    retained_arena_field: str | None = None,
    dimension_names: tuple[str, ...] = ("o", "v"),
    kernel_pool: CudaKernelPool | None = None,
) -> str:
    """Emit every scheduled launch, optionally reusing locally owned kernels."""
    if kernel_pool is not None and (not emit_kernels or kernel_prefix is not None):
        raise ValueError("shared kernels require locally emitted kernel ownership")
    dtypes = {node.spec.dtype for node in program.live_nodes} - {"int64"}
    if len(dtypes) != 1 or not dtypes <= {"float32", "float64"}:
        raise ValueError("native CUDA schedules require uniform floating storage")
    scalar_type = "float" if dtypes == {"float32"} else "double"
    names = _prepare_program(program)
    if (reuse_plan is None) != (reuse_phase is None):
        raise ValueError("reuse emission requires both a plan and phase")
    # Preparation still executes every proved invariant operation. The storage
    # cut may retain only their boundary values, never redefine either phase.
    invariant = () if reuse_plan is None else reuse_plan.invariant_nodes
    invariant_ids = {id(node) for node in invariant}
    retained = invariant if reuse_storage_nodes is None else reuse_storage_nodes
    if (
        reuse_storage_nodes is not None or retained_arena_field is not None
    ) and reuse_plan is None:
        raise ValueError("split retention storage requires a proven reuse plan")
    if len(set(retained)) != len(retained) or not set(retained) <= set(invariant):
        raise ValueError(
            "retention storage must contain unique proven invariant values"
        )
    if reuse_storage_nodes is not None and not set(
        invariant_frontier(program, reuse_plan)
    ) <= set(retained):
        raise ValueError("retention storage must preserve the invariant frontier")
    arena_plan = _arena_plan(program, retained_nodes=retained)
    if elide_native_copy_roundtrips and (
        reuse_plan is not None or not emit_kernels or kernel_prefix is not None
    ):
        raise ValueError(
            "native copy roundtrips require the complete original kernel schedule"
        )
    elided_nodes = (
        frozenset(
            analyze_native_copy_roundtrips(
                program,
                dimension_symbol=_dim,
                execution_nodes=_execution_nodes(program),
            ).elided_nodes
        )
        if elide_native_copy_roundtrips
        else frozenset()
    )
    input_overrides = {} if input_overrides is None else dict(input_overrides)
    kernels = []
    kernel_symbols = {}
    kernel_name = prefix if kernel_prefix is None else kernel_prefix
    for number, node in enumerate(_execution_nodes(program)):
        if (
            emit_kernels
            and node.op != "input"
            and not (
                (prepared_contractions and _packed_matrix_gemm(node) is not None)
                or (
                    prepared_contractions
                    and _packed_batched_matrix_gemm(node) is not None
                )
            )
        ):
            if kernel_pool is not None:
                symbol, definition = kernel_pool.emit(
                    node,
                    batch_dim=batch_dim,
                    parallel_scalar_reductions=parallel_scalar_reductions,
                    dimension_names=dimension_names,
                )
                kernel_symbols[number] = symbol
                if definition:
                    kernels.append(definition)
            else:
                kernels.append(
                    _cuda_kernel(
                        node,
                        number,
                        kernel_name,
                        names,
                        batch_dim=batch_dim,
                        parallel_scalar_reductions=parallel_scalar_reductions,
                        dimension_names=dimension_names,
                    )
                )
    uses_complete_orbital = any(
        _dim(index) == "n"
        for node in _execution_nodes(program)
        if node.op != "input"
        for index in node.spec.indices
    )
    uses_occupied_pairs = _uses_occupied_pairs(program)
    lines = kernels + [
        f"static {output_type} run_{prefix}({state_type}& s){{",
        "  auto* arena=s."
        + (
            arena_field
            or (
                "iteration_arena"
                if prefix == "iteration"
                else "replay_arena"
                if prefix == "replay"
                else "response_arena"
            )
        )
        + ";",
        *(f"  const auto {name}=s.{name};" for name in dimension_names),
        *([_occupied_pair_declaration(checked=True)] if uses_occupied_pairs else []),
        *(["  const auto q=s.q;"] if batch_dim else []),
        *(["  const std::size_t n=checked_add(o,v);"] if uses_complete_orbital else []),
        "  std::size_t cursor=0;",
        f"  auto allocate=[&](std::size_t count)->{scalar_type}*{{{scalar_type}* p=arena+cursor;cursor=checked_add(cursor,count);return p;}};",
        *(
            [
                f"  auto* retained_arena=s.{retained_arena_field};",
                "  std::size_t retained_cursor=0;",
                "  auto retain=[&](std::size_t count)->double*{double* pointer=retained_arena+retained_cursor;retained_cursor=checked_add(retained_cursor,count);return pointer;};",
            ]
            if retained_arena_field is not None
            else []
        ),
        *[
            f"  {scalar_type}* slot{slot}="
            + (
                "retain"
                if retained_arena_field is not None and slot < len(retained)
                else "allocate"
            )
            + f"({size});"
            for slot, size in enumerate(arena_plan.sizes)
        ],
        *(
            [
                "  generativeqc_tensor::cuda_check(cudaMemsetAsync(s.error,0,sizeof(int),s.stream));"
            ]
            if reset_error
            else []
        ),
    ]
    bindings = []
    adapter = TensorLoweringAdapter(program) if prepared_contractions else None
    for number, node in enumerate(_execution_nodes(program)):
        if node.op == "input":
            input_name = node.attrs["name"]
            access = (
                input_overrides[input_name]
                if input_name in input_overrides
                else _input_access(input_name, cuda=True)
            )
            ctype = "std::int64_t" if node.spec.dtype == "int64" else scalar_type
            lines.append(f"  const {ctype}* {names[number]}={access};")
            continue
        lines.append(
            f"  {scalar_type}* {names[number]}=slot{arena_plan.node_slots[number]};"
        )
        if reuse_phase is not None and (
            (id(node) in invariant_ids) != (reuse_phase == "prepare")
        ):
            continue
        if number in elided_nodes:
            continue
        sources = [names[x._emit_index] for x in node.inputs]
        gemm = _packed_matrix_gemm(node) if prepared_contractions else None
        batch_gemm = (
            _packed_batched_matrix_gemm(node) if prepared_contractions else None
        )
        if gemm is not None or batch_gemm is not None:
            assert adapter is not None
            if batch_gemm is not None:
                ta, tb, batch, m, columns, k = batch_gemm
            else:
                assert gemm is not None
                ta, tb, m, columns, k = gemm
                batch = "1"
            slot = len(bindings)
            bindings.append(
                contraction_initializer(
                    adapter,
                    node,
                    _dim,
                    transpose=(ta, tb),
                    extents=(batch, m, columns, k),
                    coefficient=_fraction(node.attrs["coefficient"]),
                )
            )
            shape_q = "q" if batch_dim else "1"
            lines.append(
                f"  {prepared_contractions}.execute({slot},o,v,{shape_q},s.stream,"
                f"{sources[0]},{sources[1]},{names[number]},s.error);"
            )
            continue
        count = _size(node.spec)
        launch_args = ",".join(
            [
                *sources,
                names[number],
                *(f"s.{name}" for name in dimension_names),
                *(
                    ["s.canonical_eps", "s.canonical_level_shift"]
                    if _canonical_d2_consumer(node)
                    else []
                ),
                *(["s.q"] if batch_dim else []),
                "s.error",
                *([str(number)] if kernel_pool is not None else []),
            ]
        )
        launch_symbol = kernel_symbols.get(number, f"{kernel_name}_node_{number}")
        lines += [
            f"  if({count}) {launch_symbol}<<<generativeqc_tensor::blocks(static_cast<generativeqc_tensor::I>({count}),256),256,0,s.stream>>>({launch_args});",
        ]
    if prepared_contractions:
        # Build descriptors once per owner and batch/tail shape, never in run().
        declarations = [
            f"static void bind_{prefix}({state_type}& s,generativeqc::tensor::CudaContractionContext& context,",
            "    std::size_t q,std::size_t& calls,std::size_t& summands){",
            "  const auto o=s.o,v=s.v;",
            *(
                [_occupied_pair_declaration(checked=True)]
                if uses_occupied_pairs
                else []
            ),
            *(["  const auto n=checked_add(o,v);"] if uses_complete_orbital else []),
            f"  {prepared_contractions}.add(o,v,q,{{",
            ",\n".join(bindings),
            "  },context,calls,summands);",
            "}",
        ]
        lines = declarations + lines
    lines.append("  generativeqc_tensor::cuda_check(cudaGetLastError());")
    if output_type == "void":
        lines.append("}")
        return "\n".join(lines)
    outputs = {
        key: names[typing.cast("typing.Any", value)._emit_index]
        for key, value in program.outputs.items()
    }
    if output_fields is not None:
        returned = [outputs[key] for key in output_fields]
    elif output_type == "DeviceIterationOutputs":
        returned = [
            outputs["correlation_energy"],
            outputs["singles_residual"],
            outputs["doubles_residual"],
            outputs["next_t1"],
            outputs["next_t2"],
        ]
    elif output_type == "DeviceReplayOutputs":
        returned = [
            outputs["correlation_energy"],
            outputs["singles_residual"],
            outputs["doubles_residual"],
        ]
    elif output_type == "DeviceLambdaOutputs":
        returned = [outputs["bar_t1"], outputs["bar_t2"]]
    elif output_type in ("DeviceParameterOutput", "ParameterOutput"):
        if len(outputs) != 1:
            raise ValueError("RCCSD CUDA parameter VJP must expose exactly one output")
        returned = [next(iter(outputs.values()))]
    elif output_type == "DeviceHamiltonianOutputs":
        returned = [
            outputs["hcore"],
            outputs["eri"],
            outputs["overlap"],
            outputs["rotation_gradient"],
            outputs["stationarity"],
            outputs["orbital_rhs"],
        ]
    elif output_type == "DeviceHamiltonianSmallOutputs":
        returned = [
            outputs["hcore"],
            outputs["overlap"],
            outputs["rotation_gradient"],
            outputs["stationarity"],
            outputs["orbital_rhs"],
        ]
    elif output_type == "DeviceEriWeightOutput":
        returned = [outputs["eri"]]
    elif output_type == "DeviceOrbitalJvpOutput":
        returned = [outputs["d_fov"]]
    elif output_type == "TriplesResolventOutputs":
        returned = [outputs["x"], outputs["y"]]
    elif output_type == "TriplesResponseOutputs":
        returned = [outputs[f"bar_{name}"] for name in TRIPLES_RESPONSE_INPUTS]
    else:
        raise ValueError(f"unsupported RCCSD generated CUDA output type {output_type}")
    lines.append("  return {" + ",".join(returned) + "};")
    lines.append("}")
    return "\n".join(lines)


def _independent_cuda(
    strict: Program,
    fast: Program,
    name: str,
    output_type: str,
    *,
    input_overrides: dict[str, str] | None = None,
    kernel_pool: CudaKernelPool | None = None,
) -> str:
    """Dispatch with the same shape/capacity decision used by host admission."""
    arena_field = "replay_arena" if name == "replay" else "response_arena"
    return "\n".join(
        [
            *[
                _cuda_program(
                    program,
                    f"{name}_{variant}",
                    output_type,
                    input_overrides=input_overrides,
                    arena_field=arena_field,
                    kernel_pool=kernel_pool,
                )
                for variant, program in (("strict", strict), ("reassociated", fast))
            ],
            (
                f"static {output_type} run_{name}(CudaState& s){{"
                f"return {name}_uses_reassociation(s.o,s.v)?run_{name}_reassociated(s):"
                f"run_{name}_strict(s);}}"
            ),
        ]
    )


def cuda_source() -> str:
    iteration = _prepare_production(iteration_program(*REPRESENTATIVE), "cuda")
    iteration_reuse = _iteration_reuse_plan(iteration)
    expanded = build_ccsd_program(*REPRESENTATIVE, form="expanded", diagnostics=False)
    replay = _prepare_production(expanded, "cuda", preserve_reduction_order=True)
    replay_fast = _reassociated_independent(expanded, "cuda")
    lambda_programs = build_lambda_programs(*REPRESENTATIVE, form="shared")
    lambda_independent = build_lambda_programs(*REPRESENTATIVE, form="expanded")
    lambda_rhs = _prepare_production(lambda_programs.energy_vjp.program, "cuda")
    lambda_transpose = _prepare_production(lambda_programs.residual_vjp.program, "cuda")
    independent_rhs = _prepare_production(
        lambda_independent.energy_vjp.program,
        "cuda",
        preserve_reduction_order=True,
    )
    independent_transpose = _prepare_production(
        lambda_independent.residual_vjp.program,
        "cuda",
        preserve_reduction_order=True,
    )
    independent_rhs_fast = _reassociated_independent(
        lambda_independent.energy_vjp.program, "cuda"
    )
    independent_transpose_fast = _reassociated_independent(
        lambda_independent.residual_vjp.program, "cuda"
    )
    parameter_vjps = {
        parameter: _prepare_production(
            build_parameter_vjp(lambda_programs.primal, parameter).program,
            "cuda",
        )
        for parameter in PARAMETERS
    }
    hamiltonian = build_hamiltonian_programs(
        *REPRESENTATIVE, explicit_density_input=True
    )
    hamiltonian_weights = _prepare_production(hamiltonian.weights, "cuda")
    hamiltonian_small_weights = _prepare_production(
        build_hamiltonian_small_weight_program(
            *REPRESENTATIVE, explicit_density_input=True
        ),
        "cuda",
    )
    hamiltonian_eri_weights = _prepare_production(
        build_hamiltonian_eri_weight_program(
            *REPRESENTATIVE, explicit_density_input=True
        ),
        "cuda",
    )
    orbital_jvp = _prepare_production(hamiltonian.orbital_jvp.program, "cuda")
    fock_weights = _prepare_production(
        build_fock_weight_program(*REPRESENTATIVE, explicit_density_input=True),
        "cuda",
    )
    fock_small_weights = _prepare_production(
        build_fock_small_weight_program(*REPRESENTATIVE, explicit_density_input=True),
        "cuda",
    )
    hamiltonian_input_names = tuple(
        sorted(
            n.attrs["name"] for n in hamiltonian_weights.live_nodes if n.op == "input"
        )
    )
    orbital_jvp_input_names = tuple(
        sorted(n.attrs["name"] for n in orbital_jvp.live_nodes if n.op == "input")
    )
    fock_weight_input_names = tuple(
        sorted(n.attrs["name"] for n in fock_weights.live_nodes if n.op == "input")
    )
    energy_seed = {"bar_correlation_energy": "s.bar_correlation_energy"}
    residual_seed = {
        "bar_singles_residual": "s.bar_singles_residual",
        "bar_doubles_residual": "s.bar_doubles_residual",
    }
    response_seed_overrides = {
        "bar_correlation_energy": "s.bar_correlation_energy",
        "bar_singles_residual": "s.bar_singles_residual",
        "bar_doubles_residual": "s.bar_doubles_residual",
    }
    kernel_pool = CudaKernelPool("rccsd_response")
    return "\n".join(
        [
            "// Generated by tools/generate_rccsd_native.py from #148 TensorIR.",
            '#include "tensor/cuda_reduction.cuh"',
            '#include "cc/cuda_solver_support.cuh"',
            '#include "generated_rccsd_cpu.hpp"',
            "namespace generativeqc::cc::generated {",
            _cuda_program(
                iteration,
                "iteration",
                "DeviceIterationOutputs",
                parallel_scalar_reductions=True,
            ),
            _cuda_program(
                iteration,
                "iteration_reuse_prepare",
                "void",
                arena_field="iteration_reuse_arena",
                kernel_prefix="iteration",
                emit_kernels=False,
                reuse_plan=iteration_reuse,
                reuse_phase="prepare",
            ),
            _cuda_program(
                iteration,
                "iteration_reused",
                "DeviceIterationOutputs",
                arena_field="iteration_reuse_arena",
                kernel_prefix="iteration",
                emit_kernels=False,
                reuse_plan=iteration_reuse,
                reuse_phase="dynamic",
                # Do not erase a failed asynchronous preparation before its
                # future owner has synchronized and checked the error word.
                reset_error=False,
            ),
            # Reuse the original scalar kernels for non-contraction nodes;
            # only the traversal and immutable typed bindings differ.
            _cuda_program(
                iteration,
                "iteration_prepared",
                "DeviceIterationOutputs",
                arena_field="iteration_arena",
                prepared_contractions="(*s.conventional_contractions)",
                kernel_prefix="iteration",
                emit_kernels=False,
            ),
            _independent_cuda(
                replay,
                replay_fast,
                "replay",
                "DeviceReplayOutputs",
                kernel_pool=kernel_pool,
            ),
            _cuda_program(
                lambda_rhs,
                "lambda_rhs",
                "DeviceLambdaOutputs",
                input_overrides=energy_seed,
                kernel_pool=kernel_pool,
            ),
            _cuda_program(
                lambda_transpose,
                "lambda_transpose",
                "DeviceLambdaOutputs",
                input_overrides=residual_seed,
                kernel_pool=kernel_pool,
            ),
            _independent_cuda(
                independent_rhs,
                independent_rhs_fast,
                "lambda_independent_rhs",
                "DeviceLambdaOutputs",
                input_overrides=energy_seed,
                kernel_pool=kernel_pool,
            ),
            _independent_cuda(
                independent_transpose,
                independent_transpose_fast,
                "lambda_independent_transpose",
                "DeviceLambdaOutputs",
                input_overrides=residual_seed,
                kernel_pool=kernel_pool,
            ),
            *[
                _cuda_program(
                    program,
                    f"parameter_{parameter}",
                    "DeviceParameterOutput",
                    input_overrides=response_seed_overrides,
                    kernel_pool=kernel_pool,
                )
                for parameter, program in parameter_vjps.items()
            ],
            _cuda_program(
                hamiltonian_weights,
                "hamiltonian_weights",
                "DeviceHamiltonianOutputs",
                input_overrides={name: f"s.{name}" for name in hamiltonian_input_names},
                kernel_pool=kernel_pool,
            ),
            _cuda_program(
                hamiltonian_small_weights,
                "hamiltonian_small_weights",
                "DeviceHamiltonianSmallOutputs",
                input_overrides={name: f"s.{name}" for name in hamiltonian_input_names},
                kernel_pool=kernel_pool,
            ),
            _cuda_program(
                hamiltonian_eri_weights,
                "hamiltonian_eri_weights",
                "DeviceEriWeightOutput",
                input_overrides={name: f"s.{name}" for name in hamiltonian_input_names},
                kernel_pool=kernel_pool,
            ),
            _cuda_program(
                fock_weights,
                "fock_weights",
                "DeviceHamiltonianOutputs",
                input_overrides={name: f"s.{name}" for name in fock_weight_input_names},
                kernel_pool=kernel_pool,
            ),
            _cuda_program(
                fock_small_weights,
                "fock_small_weights",
                "DeviceHamiltonianSmallOutputs",
                input_overrides={name: f"s.{name}" for name in fock_weight_input_names},
                kernel_pool=kernel_pool,
            ),
            _cuda_program(
                orbital_jvp,
                "orbital_jvp",
                "DeviceOrbitalJvpOutput",
                input_overrides={name: f"s.{name}" for name in orbital_jvp_input_names},
                kernel_pool=kernel_pool,
            ),
            "DeviceIterationOutputs run_iteration_cuda(CudaState& state){return run_iteration(state);}",
            "void run_iteration_reuse_prepare_cuda(CudaState& state){run_iteration_reuse_prepare(state);}",
            "DeviceIterationOutputs run_iteration_reused_cuda(CudaState& state){return run_iteration_reused(state);}",
            "DeviceIterationOutputs run_iteration_prepared_cuda(CudaState& state){return run_iteration_prepared(state);}",
            "void prepare_iteration_contractions(CudaState& state,tensor::CudaContractionContext& context,std::size_t& calls,std::size_t& summands){bind_iteration_prepared(state,context,1,calls,summands);}",
            "DeviceReplayOutputs run_replay_cuda(CudaState& state){return run_replay(state);}",
            "DeviceLambdaOutputs run_lambda_rhs_cuda(CudaState& state){return run_lambda_rhs(state);}",
            "DeviceLambdaOutputs run_lambda_transpose_cuda(CudaState& state){return run_lambda_transpose(state);}",
            "DeviceLambdaOutputs run_lambda_independent_rhs_cuda(CudaState& state){return run_lambda_independent_rhs(state);}",
            "DeviceLambdaOutputs run_lambda_independent_transpose_cuda(CudaState& state){return run_lambda_independent_transpose(state);}",
            "DeviceParameterOutput run_parameter_foo_cuda(CudaState& state){return run_parameter_foo(state);}",
            "DeviceParameterOutput run_parameter_fov_cuda(CudaState& state){return run_parameter_fov(state);}",
            "DeviceParameterOutput run_parameter_fvv_cuda(CudaState& state){return run_parameter_fvv(state);}",
            "DeviceParameterOutput run_parameter_ovov_cuda(CudaState& state){return run_parameter_ovov(state);}",
            "DeviceParameterOutput run_parameter_ovvo_cuda(CudaState& state){return run_parameter_ovvo(state);}",
            "DeviceParameterOutput run_parameter_oovv_cuda(CudaState& state){return run_parameter_oovv(state);}",
            "DeviceParameterOutput run_parameter_ovvv_cuda(CudaState& state){return run_parameter_ovvv(state);}",
            "DeviceParameterOutput run_parameter_ovoo_cuda(CudaState& state){return run_parameter_ovoo(state);}",
            "DeviceParameterOutput run_parameter_oooo_cuda(CudaState& state){return run_parameter_oooo(state);}",
            "DeviceParameterOutput run_parameter_vvvv_cuda(CudaState& state){return run_parameter_vvvv(state);}",
            "DeviceHamiltonianOutputs run_hamiltonian_weights_cuda(CudaState& state){return run_hamiltonian_weights(state);}",
            "DeviceHamiltonianSmallOutputs run_hamiltonian_small_weights_cuda(CudaState& state){return run_hamiltonian_small_weights(state);}",
            "DeviceEriWeightOutput run_hamiltonian_eri_weights_cuda(CudaState& state){return run_hamiltonian_eri_weights(state);}",
            "DeviceHamiltonianOutputs run_fock_weights_cuda(CudaState& state){return run_fock_weights(state);}",
            "DeviceHamiltonianSmallOutputs run_fock_small_weights_cuda(CudaState& state){return run_fock_small_weights(state);}",
            "DeviceOrbitalJvpOutput run_orbital_jvp_cuda(CudaState& state){return run_orbital_jvp(state);}",
            "}",
            "",
        ]
    )


def triples_response_cuda_source() -> str:
    """Emit only the paged triples VJP, sharing the CPU arena/identity contract.

    Keep this translation unit separate from the large CCSD response unit. The
    backend plans must agree before borrowing its generated admission function.
    """
    primal = build_runtime_tile_triples_program(*REPRESENTATIVE, capacity=6)
    vjp = transpose_program(
        primal,
        ("triples_energy",),
        inputs=TRIPLES_RESPONSE_INPUTS,
        max_elements=100_000_000,
    ).program
    cpu = _prepare_production(vjp, "cpu")
    program = _prepare_production(vjp, "cuda")
    if cpu.logical_hash != program.logical_hash or _arena_plan(cpu) != _arena_plan(
        program
    ):
        raise ValueError("triples CPU/CUDA response arena or identity diverged")
    return "\n".join(
        [
            "// Generated from the runtime-indexed standard-(T) TensorIR VJP.",
            '#include "cc/triples_response_cuda.cuh"',
            '#include "tensor/cuda_runtime.cuh"',
            "namespace generativeqc::cc::generated {",
            "using generativeqc_tensor::finite;",
            emit_scaled_bilinear("triples_"),
            _cuda_program(
                program,
                "triples_response",
                "TriplesResponseOutputs",
                input_overrides={
                    node.attrs["name"]: f"s.inputs.{node.attrs['name']}"
                    for node in program.live_nodes
                    if node.op == "input"
                },
                arena_field="arena",
                state_type="TriplesResponseCudaState",
                batch_dim=True,
                kernel_pool=CudaKernelPool("triples_response"),
            ),
            "TriplesResponseOutputs run_triples_response_cuda(TriplesResponseCudaState& s){return run_triples_response(s);}",
            "std::size_t triples_response_cuda_kernels_per_page(){return "
            + str(sum(node.op != "input" for node in _execution_nodes(program)))
            + ";}",
            "}",
            "",
        ]
    )


def _triples_fock_programs(backend: str) -> dict[str, Program]:
    """Share bounded scientific programs and require identical CPU/CUDA layouts."""
    raw = {
        "triples_resolvent": build_runtime_triples_resolvent_program(
            *REPRESENTATIVE, capacity=6
        ),
        **{
            f"triples_{block}_moment": build_triples_fock_moment_program(
                REPRESENTATIVE[0], capacity=6, block=block
            )
            for block in ("oo", "vv")
        },
    }
    result = {}
    for name, program in raw.items():
        cpu = _prepare_production(program, "cpu")
        chosen = cpu if backend == "cpu" else _prepare_production(program, backend)
        if cpu.logical_hash != chosen.logical_hash or _arena_plan(cpu) != _arena_plan(
            chosen
        ):
            raise ValueError("triples Fock CPU/CUDA arena or identity diverged")
        result[name] = chosen
    return result


def triples_fock_cpu_header() -> str:
    """Emit bounded resolvent vectors/moments without changing existing CC kernels."""
    programs = _triples_fock_programs("cpu")
    inputs = {
        node.attrs["name"]: node
        for node in programs["triples_resolvent"].live_nodes
        if node.op == "input"
    }
    parts = [
        "// Generated standard-(T) separable Fock resolvent from audited W/V/R3.",
        "#pragma once",
        '#include "generated_rccsd_cpu.hpp"',
        "namespace generativeqc::cc::generated {",
        "struct TriplesResolventInputs {",
        *[
            f"const {'std::int64_t' if node.spec.dtype == 'int64' else 'double'}* {name}{{}};"
            for name, node in sorted(inputs.items())
        ],
        "};",
        "struct TriplesResolventOutputs { const double* x{}; const double* y{}; };",
        "struct TriplesFockMomentInputs { const double* x_left{}; const double* y_left{}; const double* x_right{}; const double* y_right{}; };",
    ]
    for name, program in programs.items():
        vector = name == "triples_resolvent"
        input_type = "TriplesResolventInputs" if vector else "TriplesFockMomentInputs"
        output_type = "TriplesResolventOutputs" if vector else "ParameterOutput"
        parts.extend(
            [
                f'inline constexpr const char* {name}_program_hash="{program.logical_hash}";',
                _required_function(program, name + "_arena_elements", batch_dim=True),
                "#ifndef __CUDACC__",
                _cpu_function(
                    program,
                    "run_" + name + "_cpu",
                    output_type,
                    signature=f"const {input_type}& inputs",
                    input_overrides={
                        node.attrs["name"]: f"inputs.{node.attrs['name']}"
                        for node in program.live_nodes
                        if node.op == "input"
                    },
                    batch_dim=True,
                ),
                "#endif",
            ]
        )
    return "\n".join([*parts, "}", ""])


def triples_fock_cuda_source() -> str:
    """Emit the same bounded resolvent/moment programs for resident CUDA owners."""
    parts = [
        "// Generated standard-(T) separable Fock resolvent from audited W/V/R3.",
        '#include "cc/triples_fock_response_cuda.cuh"',
        '#include "tensor/cuda_runtime.cuh"',
        "namespace generativeqc::cc::generated {",
        "using generativeqc_tensor::finite;",
    ]
    kernel_pool = CudaKernelPool("triples_fock")
    for name, program in _triples_fock_programs("cuda").items():
        vector = name == "triples_resolvent"
        field = "inputs" if vector else "moments"
        output_type = "TriplesResolventOutputs" if vector else "ParameterOutput"
        parts.extend(
            [
                _cuda_program(
                    program,
                    name,
                    output_type,
                    input_overrides={
                        node.attrs["name"]: f"s.{field}.{node.attrs['name']}"
                        for node in program.live_nodes
                        if node.op == "input"
                    },
                    arena_field="arena",
                    state_type="TriplesFockCudaState",
                    batch_dim=True,
                    kernel_pool=kernel_pool,
                ),
                f"{output_type} run_{name}_cuda(TriplesFockCudaState& s){{return run_{name}(s);}}",
                f"std::size_t {name}_cuda_kernel_count(){{return {sum(node.op != 'input' for node in _execution_nodes(program))};}}",
            ]
        )
    return "\n".join([*parts, "}", ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-header", type=Path)
    parser.add_argument("--cuda-source", type=Path)
    parser.add_argument("--triples-cuda-source", type=Path)
    parser.add_argument("--triples-fock-cpu-header", type=Path)
    parser.add_argument("--triples-fock-cuda-source", type=Path)
    add_cross_size_arena_argument(parser)
    args = parser.parse_args()
    if not any(
        (
            args.cpu_header,
            args.cuda_source,
            args.triples_cuda_source,
            args.triples_fock_cpu_header,
            args.triples_fock_cuda_source,
        )
    ):
        parser.error("select a CPU header or CUDA source output")
    with cross_size_arena_candidate(args.cross_size_arena):
        _emit_requested(args)


def _emit_requested(args: argparse.Namespace) -> None:
    """Keep all outputs in the same storage-selection scope."""
    for path, emit in (
        (args.triples_fock_cpu_header, triples_fock_cpu_header),
        (args.triples_fock_cuda_source, triples_fock_cuda_source),
    ):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(emit(), encoding="utf-8")
    if args.cpu_header:
        args.cpu_header.parent.mkdir(parents=True, exist_ok=True)
        args.cpu_header.write_text(cpu_header(), encoding="utf-8")
    if args.cuda_source:
        args.cuda_source.parent.mkdir(parents=True, exist_ok=True)
        args.cuda_source.write_text(cuda_source(), encoding="utf-8")
    if args.triples_cuda_source:
        args.triples_cuda_source.parent.mkdir(parents=True, exist_ok=True)
        args.triples_cuda_source.write_text(
            triples_response_cuda_source(), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
