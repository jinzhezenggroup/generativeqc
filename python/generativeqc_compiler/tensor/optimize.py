"""Conservative, individually testable rewrites of an immutable definition.

No reassociation, symmetry inference, spin conversion, contraction planning,
or AD occurs here. The original Program remains the mathematical reference.
"""

from __future__ import annotations

import hashlib
import struct
import typing
from dataclasses import replace
from fractions import Fraction

from generativeqc_compiler.common.liveness import EffectKind
from generativeqc_compiler.common.pass_manager import PassManager, PassStage
from generativeqc_compiler.common.value_numbering import (
    ValueNumberingDiagnostics,
    ValueNumberTable,
)

from .complexity import analyze_complexity, reassociate_einsums
from .ir import PRIMITIVES, Node, _infer, constant
from .precision import precision_execution_contracts, remap_precision_execution
from .program import Program, hash_node
from .types import spec_to_payload

PASSES = (
    "dead_nodes",
    "identity_transposes",
    "view_canonicalization",
    "algebraic_canonicalization",
    "exact_cse",
    "scalar_constants",
)


def _constant_values(node: Node) -> tuple[Fraction, ...] | None:
    if node.op != "constant":
        return None
    return tuple(Fraction(*pair) for pair in node.attrs["values"])


def _round_fp(value: Fraction | float, dtype: str) -> float:
    """Round one scalar exactly at the declared TensorIR storage precision."""

    converted = float(value)
    if dtype == "float64":
        return converted
    if dtype == "float32":
        return struct.unpack("=f", struct.pack("=f", converted))[0]
    raise ValueError("constant folding supports floating TensorIR values only")


def _fp_bytes(value: float, dtype: str) -> bytes:
    return struct.pack("=d" if dtype == "float64" else "=f", value)


def _constant_fp_values(node: Node) -> tuple[float, ...]:
    values = _constant_values(node)
    assert values is not None
    return tuple(_round_fp(value, node.spec.dtype) for value in values)


def _evaluate_constant_node_fp(node: Node) -> tuple[bytes, ...] | None:
    """Evaluate one constant-only primitive without importing NumPy/interpreter.

    Every multiply/add/divide is rounded at the node dtype, matching the
    interpreter's ordinary float32/float64 storage semantics closely enough for
    the existing bitwise fold guard. Unsupported/non-finite conversions simply
    keep the original graph.
    """

    if node.spec.dtype not in ("float32", "float64"):
        return None
    try:
        columns = [_constant_fp_values(child) for child in node.inputs]
        values: list[float] = []
        for index in range(node.spec.size):
            if node.op == "add":
                value = _round_fp(0.0, node.spec.dtype)
                for pair, column in zip(
                    node.attrs["coefficients"], columns, strict=True
                ):
                    coefficient = _round_fp(Fraction(*pair), node.spec.dtype)
                    term = _round_fp(
                        coefficient * column[index],
                        node.spec.dtype,
                    )
                    value = _round_fp(value + term, node.spec.dtype)
            elif node.op == "multiply":
                value = _round_fp(
                    columns[0][index] * columns[1][index],
                    node.spec.dtype,
                )
            elif node.op == "divide":
                denominator = columns[1][index]
                if denominator == 0.0:
                    return None
                value = _round_fp(
                    columns[0][index] / denominator,
                    node.spec.dtype,
                )
            else:
                return None
            values.append(value)
        return tuple(_fp_bytes(value, node.spec.dtype) for value in values)
    except (OverflowError, ValueError):
        return None


def _fold(node: Node) -> Node:
    if node.op not in ("add", "multiply", "divide") or any(
        n.op != "constant" for n in node.inputs
    ):
        return node
    values = [_constant_values(n) for n in node.inputs]
    assert all(value is not None for value in values)
    columns = typing.cast("list[tuple[Fraction, ...]]", values)
    if node.op == "add":
        coefficients = tuple(Fraction(*pair) for pair in node.attrs["coefficients"])
        result = tuple(
            sum(
                (
                    coefficient * column[index]
                    for coefficient, column in zip(coefficients, columns, strict=True)
                ),
                Fraction(0),
            )
            for index in range(node.spec.size)
        )
    elif node.op == "multiply":
        result = tuple(
            columns[0][index] * columns[1][index] for index in range(node.spec.size)
        )
    elif all(columns[1][index] for index in range(node.spec.size)):
        result = tuple(
            columns[0][index] / columns[1][index] for index in range(node.spec.size)
        )
    else:
        return node  # Preserve the original division-by-zero diagnostic.
    candidate = constant(
        result,
        replace(
            node.spec,
            role="constant",
            differentiable=False,
            symmetries=(),
        ),
    )

    before = _evaluate_constant_node_fp(node)
    if before is None:
        return node
    try:
        after = tuple(
            _fp_bytes(_round_fp(value, node.spec.dtype), node.spec.dtype)
            for value in result
        )
    except (OverflowError, ValueError):
        return node
    return candidate if before == after else node


def _is_literal_one(node: Node) -> bool:
    values = _constant_values(node)
    return values is not None and all(value == 1 for value in values)


def _same_value_type(result: Node, value: Node) -> bool:
    """Allow identity removal only when all semantics except SSA role agree."""
    return replace(value.spec, role=result.spec.role) == result.spec


def _canonicalize_algebra(node: Node) -> Node:
    """Apply IEEE-safe algebraic identities without reassociation."""
    if node.op == "multiply":
        left, right = node.inputs
        if _is_literal_one(left) and _same_value_type(node, right):
            return right
        if _is_literal_one(right) and _same_value_type(node, left):
            return left
    if node.op == "divide":
        numerator, denominator = node.inputs
        if _is_literal_one(denominator) and _same_value_type(node, numerator):
            return numerator
    return node


def _canonicalize_view(node: Node) -> Node:
    """Collapse representation-only chains without changing arithmetic order."""
    if node.op == "concat":
        axis = node.attrs["axis"]
        if any(
            child.op == "concat" and child.attrs["axis"] == axis
            for child in node.inputs
        ):
            flattened: list[Node] = []
            for child in node.inputs:
                if child.op == "concat" and child.attrs["axis"] == axis:
                    flattened.extend(child.inputs)
                else:
                    flattened.append(child)
            from .ir import MAX_CONCAT_INPUTS

            if len(flattened) <= MAX_CONCAT_INPUTS:
                return Node("concat", tuple(flattened), node.spec, (("axis", axis),))
    if len(node.inputs) != 1:
        return node
    value = node.inputs[0]
    if node.op == "cast" and node.attrs["dtype"] == value.spec.dtype:
        return value
    if node.op == "reshape":
        source = value.inputs[0] if value.op == "reshape" else value
        if node.spec.indices == source.spec.indices:
            return source
        if source is not value:
            return Node("reshape", (source,), node.spec)
    if node.op == "transpose" and value.op == "transpose":
        inner = value.attrs["axes"]
        outer = node.attrs["axes"]
        axes = tuple(inner[index] for index in outer)
        source = value.inputs[0]
        if axes == tuple(range(len(axes))):
            return source
        return Node("transpose", (source,), node.spec, (("axes", axes),))
    if node.op == "slice":
        if value.op == "slice":
            inner = value.attrs["ranges"]
            outer = node.attrs["ranges"]
            ranges = tuple(
                (inner_start + outer_start, inner_start + outer_stop)
                for (inner_start, _), (outer_start, outer_stop) in zip(
                    inner, outer, strict=True
                )
            )
            return Node(
                "slice",
                (value.inputs[0],),
                node.spec,
                (("ranges", ranges),),
            )
        full = tuple((0, index.extent) for index in value.spec.indices)
        if node.attrs["ranges"] == full:
            return value
    if node.op == "gather":
        axis = node.attrs["axis"]
        positions = node.attrs["positions"]
        if value.op == "gather" and value.attrs["axis"] == axis:
            inner = value.attrs["positions"]
            positions = tuple(inner[index] for index in positions)
            return _canonicalize_view(
                Node(
                    "gather",
                    (value.inputs[0],),
                    node.spec,
                    (("axis", axis), ("positions", positions)),
                )
            )
        if positions == tuple(range(value.spec.indices[axis].extent)):
            if node.spec == value.spec:
                return value
            return Node("reshape", (value,), node.spec)
    if node.op == "broadcast":
        axes = node.attrs["axes"]
        if (
            axes == tuple(range(len(value.spec.indices)))
            and node.spec.indices == value.spec.indices
        ):
            return value
    return node


def _tensor_effect(node: Node) -> EffectKind:
    """Map validated TensorIR primitives onto the shared effect contract."""
    return (
        EffectKind.PURE
        if node.op in PRIMITIVES or node.op in {"input", "constant"}
        else EffectKind.OPAQUE
    )


def _same_semantic_value(left: Node, right: Node) -> bool:
    """Guard a value-number bucket hit with complete TensorIR semantics."""
    return (
        left.op == right.op
        and spec_to_payload(left.spec, logical=True)
        == spec_to_payload(right.spec, logical=True)
        and left.attributes == right.attributes
        and len(left.inputs) == len(right.inputs)
        and all(a is b for a, b in zip(left.inputs, right.inputs, strict=True))
    )


def _propagate_identity(node: Node) -> Node:
    """Return a proven value-preserving source, without IEEE reassociation."""
    if node.op == "transpose" and node.attrs["axes"] == tuple(
        range(len(node.spec.indices))
    ):
        return node.inputs[0]
    return _canonicalize_algebra(_canonicalize_view(node))


def _value_number(program: Program) -> tuple[Program, ValueNumberingDiagnostics]:
    """Run copy propagation plus effect-aware GVN over one TensorIR program."""
    table = ValueNumberTable[Node](equivalent=_same_semantic_value)
    replacements: dict[Node, Node] = {}
    hashes: dict[Node, str] = {}
    numbers: dict[Node, int] = {}
    execution_contracts = precision_execution_contracts(program)

    for node in program.nodes:
        inputs = tuple(replacements[child] for child in node.inputs)
        updated = node
        if inputs != node.inputs:
            spec = _infer(node.op, inputs, node.attrs, node.spec)
            updated = Node(node.op, inputs, spec, node.attributes)

        updated = _propagate_identity(updated)
        source_number = numbers.get(updated)
        if source_number is not None:
            decision = table.copy(source_number, updated)
        else:
            digest = hash_node(updated, hashes)
            decision = table.number(
                (digest, execution_contracts.get(node)),
                updated,
                effect=_tensor_effect(updated),
            )
            if not decision.reused:
                hashes[decision.representative] = digest
                numbers[decision.representative] = decision.number

        replacements[node] = decision.representative
        numbers.setdefault(decision.representative, decision.number)

    outputs = {name: replacements[node] for name, node in program.outputs.items()}
    definitions = tuple(replacements[node] for node in program.definitions)
    return (
        Program(
            outputs,
            definitions,
            remap_precision_execution(program, replacements, outputs, definitions),
        ),
        table.diagnostics,
    )


def rewrite(program: Program, pass_name: str) -> Program:
    """Apply one named pass, preserving the pre-rewrite program for comparison."""
    if pass_name not in PASSES:
        raise ValueError(f"unsupported tensor rewrite: {pass_name}")
    if pass_name == "dead_nodes":
        live = set(program.live_nodes)
        definitions = tuple(node for node in program.definitions if node in live)
        replacements = {node: node for node in program.nodes}
        outputs = dict(program.outputs)
        provenance = remap_precision_execution(
            program, replacements, outputs, definitions
        )
        return Program(outputs, definitions, provenance)
    if pass_name == "exact_cse":
        return _value_number(program)[0]
    replacements = {}
    for node in program.nodes:
        inputs = tuple(replacements[n] for n in node.inputs)
        updated = node
        if inputs != node.inputs:
            spec = _infer(node.op, inputs, node.attrs, node.spec)
            updated = Node(node.op, inputs, spec, node.attributes)
        if pass_name == "identity_transposes" and updated.op == "transpose":
            if updated.attrs["axes"] == tuple(range(len(updated.spec.indices))):
                updated = inputs[0]
        elif pass_name == "view_canonicalization":
            updated = _canonicalize_view(updated)
        elif pass_name == "algebraic_canonicalization":
            updated = _canonicalize_algebra(updated)
        elif pass_name == "scalar_constants":
            updated = _fold(updated)
        replacements[node] = updated
    outputs = {name: replacements[n] for name, n in program.outputs.items()}
    definitions = tuple(replacements[n] for n in program.definitions)
    return Program(
        outputs,
        definitions,
        remap_precision_execution(program, replacements, outputs, definitions),
    )


def _program_fingerprint(program: Program) -> str:
    """Track complete deterministic structure, including retained definitions."""
    return hashlib.sha256(program.dumps().encode()).hexdigest()


def _pass(
    pass_name: str,
    diagnostics: list[ValueNumberingDiagnostics] | None = None,
) -> typing.Callable[[Program], Program]:
    def apply(program: Program) -> Program:
        if pass_name == "exact_cse":
            result, stats = _value_number(program)
            if diagnostics is not None:
                diagnostics.append(stats)
            return result
        return rewrite(program, pass_name)

    return apply


def _project_requested_outputs(
    program: Program,
    requested_outputs: typing.Any,
) -> Program:
    """Make explicit output demand a compiler fact before liveness/scheduling."""

    if requested_outputs is None:
        return program
    if not isinstance(requested_outputs, (tuple, list)):
        raise TypeError("requested outputs must be a sequence")
    requested = tuple(requested_outputs)
    if not requested:
        raise ValueError("TensorIR specialization requires at least one output")
    if any(not isinstance(name, str) for name in requested):
        raise TypeError("requested output names must be strings")
    if len(set(requested)) != len(requested):
        raise ValueError("TensorIR specialization contains duplicate outputs")
    missing = tuple(name for name in requested if name not in program.outputs)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"TensorIR specialization requests unknown outputs: {names}")
    if set(requested) == set(program.outputs):
        return program
    outputs = {name: program.outputs[name] for name in requested}
    candidate = Program(outputs, definitions=program.definitions)
    provenance = remap_precision_execution(
        program,
        {node: node for node in candidate.live_nodes},
        outputs,
        program.definitions,
        allow_pruned=True,
    )
    return Program(outputs, definitions=program.definitions, provenance=provenance)


def _input_names(program: Program) -> tuple[str, ...]:
    return tuple(
        sorted(node.attrs["name"] for node in program.nodes if node.op == "input")
    )


def _pruning_diagnostics(
    before: Program,
    requested: Program,
    after: Program,
    *,
    require_minimal: bool = True,
) -> dict[str, typing.Any]:
    """Summarize #673 output/input/DCE pruning before backend lowering."""

    before_nodes = before.nodes
    after_nodes = after.nodes
    after_live_nodes = after.live_nodes
    available_outputs = tuple(before.outputs)
    requested_outputs = tuple(requested.outputs)
    retained_outputs = tuple(after.outputs)
    if requested_outputs != retained_outputs:
        raise ValueError("TensorIR optimizer changed requested output names")
    minimal_before_lowering = after_nodes == after_live_nodes
    if require_minimal and not minimal_before_lowering:
        raise ValueError("TensorIR optimizer left dead definitions before lowering")
    before_inputs = _input_names(before)
    after_inputs = _input_names(after)
    if not set(after_inputs) <= set(before_inputs):
        raise ValueError("TensorIR optimizer introduced a new external input")
    removed_outputs = tuple(
        name for name in available_outputs if name not in set(requested_outputs)
    )
    removed_inputs = tuple(
        name for name in before_inputs if name not in set(after_inputs)
    )
    return {
        "schema": "generativeqc.compiler.pruning.v1",
        "nodes_before": len(before_nodes),
        "nodes_after": len(after_nodes),
        "nodes_removed": len(before_nodes) - len(after_nodes),
        "definitions_before": len(before.definitions),
        "definitions_after": len(after.definitions),
        "definitions_removed": len(before.definitions) - len(after.definitions),
        "available_outputs": list(available_outputs),
        "requested_outputs": list(requested_outputs),
        "retained_outputs": list(retained_outputs),
        "removed_outputs": list(removed_outputs),
        "inputs_before": list(before_inputs),
        "inputs_after": list(after_inputs),
        "removed_inputs": list(removed_inputs),
        "minimal_before_lowering": minimal_before_lowering,
    }


def _optimizer(
    diagnostics: list[ValueNumberingDiagnostics] | None = None,
) -> PassManager[Program]:
    return PassManager(
        name="tensor.optimize",
        version=4,
        stages=(
            PassStage("dead_nodes", 1, _pass("dead_nodes"), invalidates=("liveness",)),
            PassStage("identity_transposes", 1, _pass("identity_transposes")),
            PassStage(
                "view_canonicalization",
                2,
                _pass("view_canonicalization"),
                invalidates=("liveness",),
            ),
            PassStage(
                "algebraic_canonicalization",
                1,
                _pass("algebraic_canonicalization"),
                invalidates=("liveness",),
            ),
            PassStage(
                "exact_cse",
                2,
                _pass("exact_cse", diagnostics),
                invalidates=("liveness",),
            ),
            PassStage(
                "scalar_constants",
                2,
                _pass("scalar_constants"),
                invalidates=("liveness",),
            ),
            # Folding may expose new value-number and liveness opportunities.
            PassStage(
                "post_fold_exact_cse",
                2,
                _pass("exact_cse", diagnostics),
                invalidates=("liveness",),
            ),
            PassStage(
                "post_fold_dead_nodes",
                1,
                _pass("dead_nodes"),
                invalidates=("liveness",),
            ),
        ),
        fingerprint=_program_fingerprint,
    )


def optimize(
    program: Program,
    *,
    requested_outputs: typing.Any = None,
    reassociate_contractions: bool = False,
    disabled_passes: typing.Any = (),
    stop_after: str | None = None,
) -> Program:
    """Run the TensorIR pipeline with explicit diagnostic bisection controls.

    disabled_passes and stop_after expose the shared PassManager controls without
    changing the default production pipeline. Non-default controls are recorded
    in provenance and participate in optimizer identity so diagnostic artifacts
    cannot be mistaken for the canonical optimized program.
    """
    if type(reassociate_contractions) is not bool:
        raise TypeError("reassociate_contractions must be a Boolean")
    requested = _project_requested_outputs(program, requested_outputs)
    value_numbering_diagnostics: list[ValueNumberingDiagnostics] = []
    run = _optimizer(value_numbering_diagnostics).run(
        requested,
        disabled=disabled_passes,
        stop_after=stop_after,
    )
    diagnostic_bisection = bool(run.disabled or run.stopped_after is not None)
    baseline = run.value
    pruning = _pruning_diagnostics(
        program,
        requested,
        baseline,
        require_minimal=not diagnostic_bisection,
    )
    reassociated = (
        reassociate_einsums(baseline) if reassociate_contractions else baseline
    )
    result = reassociated
    # Contraction reassociation creates binary sub-contractions that frequently
    # recur across multi-root graphs (e.g., CC residuals and Lambda VJPs). Run
    # exact value numbering + dead-node pruning on the reassociated graph so
    # duplicate binary intermediates are shared without altering reduction order.
    if (
        reassociate_contractions
        and not diagnostic_bisection
        and reassociated.logical_hash != baseline.logical_hash
    ):
        result, post_reassociation_stats = _value_number(reassociated)
        value_numbering_diagnostics.append(post_reassociation_stats)
        result = rewrite(result, "dead_nodes")
    complexity_diagnostics = None
    if reassociate_contractions:
        complexity_diagnostics = {
            "requested": analyze_complexity(requested).summary_payload(),
            "reassociated": analyze_complexity(reassociated).summary_payload(),
            "optimized": analyze_complexity(result).summary_payload(),
            "reassociation": {
                "enabled": True,
                "changed": baseline.logical_hash != reassociated.logical_hash,
                "logical_hash": reassociated.logical_hash,
                "post_cse_changed": (
                    len(result.live_nodes) != len(reassociated.live_nodes)
                    or result.logical_hash != reassociated.logical_hash
                ),
            },
        }
    return Program(
        result.outputs,
        provenance={
            **result.provenance,
            "original_logical_hash": program.logical_hash,
            "specialized_logical_hash": requested.logical_hash,
            "pruning_diagnostics": pruning,
            **(
                {"complexity_diagnostics": complexity_diagnostics}
                if complexity_diagnostics is not None
                else {}
            ),
            # Keep the established rewrite inventory for compatibility.
            "rewrites": list(PASSES) + ["exact_cse", "dead_nodes"],
            "optimizer_identity": run.pipeline_identity,
            "optimizer_diagnostics": {
                "nodes_before": len(program.nodes),
                "nodes_after": len(result.nodes),
                "disabled_passes": list(run.disabled),
                "stopped_after": run.stopped_after,
                "value_numbering": [
                    stats.to_payload() for stats in value_numbering_diagnostics
                ],
            },
            "optimizer_passes": [
                {
                    "name": record.name,
                    "version": record.version,
                    "changed": record.changed,
                    "before": record.before,
                    "after": record.after,
                    "invalidated_analyses": list(record.invalidated_analyses),
                }
                for record in run.records
            ],
        },
        definitions=result.definitions if diagnostic_bisection else (),
    )


PRODUCTION_BACKENDS = frozenset(("cpu", "cuda", "portable", "scalar"))


def prepare_for_backend(
    program: Program,
    backend: str,
    *,
    requested_outputs: typing.Any = None,
    preserve_reduction_order: bool = False,
    disabled_passes: typing.Any = (),
    stop_after: str | None = None,
    allow_cpu_boolean: bool = False,
    allow_cpu_where: bool = False,
    allow_cuda_boolean: bool = False,
    allow_cuda_where: bool = False,
) -> Program:
    """Prepare one production TensorIR program before backend-specific lowering.

    Portable preparation denotes one generated scientific source compiled for both
    CPU and CUDA; it is a provenance/lowering domain, not a third execution backend.
    The shared exact optimizer pipeline runs unless diagnostic controls select a
    prefix or disable passes. Default preparation inherits such controls from an
    already diagnostic input, so subsequent lowering does not erase the selection.
    Explicit non-default controls replace that selection; optimize(program)
    without controls resets it to the canonical pipeline.
    CPU/CUDA/portable lowering additionally applies
    only compiler-proven strict symbolic-degree contraction reassociation unless
    the caller explicitly preserves the source reduction tree. Explicit
    precision-execution programs keep their original tree until precision for
    compiler-created intermediates is defined.
    Boolean admission is opt-in for the materializing CPU owner. Shared CPU
    preparation and other emitters retain their fail-closed default.
    Forward where admission is a separate opt-in requiring that Boolean owner;
    dtype and primitive qualification remain the emitter's responsibility.
    """

    if not isinstance(program, Program):
        raise TypeError("production preparation requires a TensorIR Program")
    if backend not in PRODUCTION_BACKENDS:
        raise ValueError(f"unsupported TensorIR production backend: {backend}")
    if type(allow_cpu_boolean) is not bool or (allow_cpu_boolean and backend != "cpu"):
        raise ValueError("Boolean admission is limited to the materializing CPU owner")
    if type(allow_cpu_where) is not bool or (
        allow_cpu_where and (backend != "cpu" or not allow_cpu_boolean)
    ):
        raise ValueError("where admission requires the materializing CPU Boolean owner")
    if type(allow_cuda_boolean) is not bool or (
        allow_cuda_boolean and backend != "cuda"
    ):
        raise ValueError("CUDA Boolean admission is limited to the CUDA backend")
    if type(allow_cuda_where) is not bool or (
        allow_cuda_where and (backend != "cuda" or not allow_cuda_boolean)
    ):
        raise ValueError("CUDA where admission requires the CUDA Boolean owner")
    allow_boolean = allow_cpu_boolean or allow_cuda_boolean
    allow_where = allow_cpu_where or allow_cuda_where
    if type(preserve_reduction_order) is not bool:
        raise TypeError("preserve_reduction_order must be a Boolean")
    # Production emitters/planners prepare their input again. Carry an explicit
    # diagnostic selection across that boundary instead of silently running the
    # full pipeline and erasing the very regression being bisected. Calling
    # optimize(program) explicitly resets the selection to the canonical pipeline.
    if not disabled_passes and stop_after is None:
        inherited = program.provenance.get("optimizer_diagnostics", {})
        disabled_passes = inherited.get("disabled_passes", ())
        stop_after = inherited.get("stopped_after")
    allow_reassociation = (
        backend in ("cpu", "cuda", "portable")
        and not preserve_reduction_order
        and program.provenance.get("precision_execution") is None
    )
    prepared = optimize(
        program,
        requested_outputs=requested_outputs,
        reassociate_contractions=allow_reassociation,
        disabled_passes=disabled_passes,
        stop_after=stop_after,
    )
    if not allow_where and any(node.op == "where" for node in prepared.live_nodes):
        raise ValueError(f"{backend} TensorIR lowering does not support where")
    if backend not in ("cpu", "cuda") and any(
        node.op == "concat" for node in prepared.live_nodes
    ):
        raise ValueError(f"{backend} TensorIR lowering does not support concat")
    if not allow_boolean and any(
        node.spec.dtype == "bool"
        or node.op
        in {"equal", "not_equal", "greater", "greater_equal", "less", "less_equal"}
        for node in prepared.live_nodes
    ):
        raise ValueError(
            f"{backend} TensorIR lowering does not support bool data or comparisons"
        )
    diagnostics = prepared.provenance["optimizer_diagnostics"]
    diagnostic_bisection = bool(
        diagnostics["disabled_passes"] or diagnostics["stopped_after"] is not None
    )
    unchanged = (
        requested_outputs is None
        and not diagnostic_bisection
        and tuple(prepared.outputs) == tuple(program.outputs)
        and prepared.logical_hash == program.logical_hash
        and len(prepared.nodes) == len(program.nodes)
    )
    if unchanged:
        return program
    return Program(
        prepared.outputs,
        provenance={
            **prepared.provenance,
            "production_preparation": {
                "schema": "generativeqc.tensor.production-preparation.v1",
                "backend": backend,
                "preserve_reduction_order": preserve_reduction_order,
                "reassociation_enabled": allow_reassociation,
                "disabled_passes": list(
                    prepared.provenance["optimizer_diagnostics"]["disabled_passes"]
                ),
                "stopped_after": prepared.provenance["optimizer_diagnostics"][
                    "stopped_after"
                ],
            },
        },
        definitions=prepared.definitions if diagnostic_bisection else (),
    )
