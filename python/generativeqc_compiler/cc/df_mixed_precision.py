"""Explicit low-precision scratch for DF-CCSD preconvergence, not publication."""

from __future__ import annotations

from dataclasses import replace

from generativeqc_compiler.common.precision import PrecisionDirective
from generativeqc_compiler.tensor import Node, Program
from generativeqc_compiler.tensor.native_dynamic_common import (
    validate_dynamic_precision_schedule,
)
from generativeqc_compiler.tensor.precision import PrecisionSchedule, lower_precision

DF_CC_WARMUP_QUALIFICATION = "df-ccsd/fp32-auxiliary-warmup-v1"
DF_LAMBDA_WARMUP_QUALIFICATION = "df-lambda/fp32-auxiliary-warmup-v1"


def auxiliary_warmup_program(source: Program) -> Program:
    """Retype the existing auxiliary graph without changing its contractions.

    Native staging owns FP64-to-FP32 input conversions. Ordered Q accumulation
    widens the outputs to FP64. This program must never supply a convergence
    certificate: the controller switches permanently to the original FP64
    graph, clears mixed DIIS history and performs independent physical replay.
    """
    return _auxiliary_warmup_program(source, DF_CC_WARMUP_QUALIFICATION)


def lambda_auxiliary_warmup_program(source: Program) -> Program:
    """Retype only a bounded Lambda warm-start operator, never its certificate.

    The primal state and core adjoint remain FP64. The native owner widens each
    Q cotangent before ordered FP64 accumulation. A separate, original FP64
    GMRES solve must start from the warm proposal with a fresh physical residual;
    independent expanded audits and all parameter/force VJPs remain unchanged.
    """
    return _auxiliary_warmup_program(source, DF_LAMBDA_WARMUP_QUALIFICATION)


def resolve_warmup_precision_schedule(
    program: Program, *, expected_qualification: str | None = None
) -> PrecisionSchedule:
    """Resolve and audit the compiler ``PrecisionSchedule`` for a DF warmup graph.

    Enforces the shared dynamic precision-placement invariants (intact
    ``lower_precision`` request identity, ``strict_audit_dtype == "float64"``,
    ``method-controller`` audit ownership, distinct ``fp64_source_equation``,
    and per-node qualification) and optionally binds the schedule to one
    expected warmup qualification identifier.
    """
    schedule = validate_dynamic_precision_schedule(program)
    if not schedule.values or any(
        value.storage_dtype != "float32" for value in schedule.values
    ):
        raise ValueError("DF warmup precision schedule requires uniform float32 values")
    if expected_qualification is not None:
        boundary = program.provenance.get("native_precision_boundary")
        if boundary != expected_qualification:
            raise ValueError(
                f"expected DF warmup qualification {expected_qualification!r}, "
                f"got {boundary!r}"
            )
    return schedule


def _auxiliary_warmup_program(source: Program, qualification: str) -> Program:
    """Share uniform storage/compute lowering without sharing scientific identity."""
    if any(node.spec.dtype != "float64" for node in source.live_nodes):
        raise ValueError("DF auxiliary warmup requires a uniform FP64 source")
    mapping: dict[Node, Node] = {}
    for node in source.nodes:
        mapping[node] = Node(
            node.op,
            tuple(mapping[value] for value in node.inputs),
            replace(node.spec, dtype="float32"),
            node.attributes,
        )
    candidate = Program(
        {name: mapping[node] for name, node in source.outputs.items()},
        provenance={
            **source.provenance,
            "fp64_source_equation": source.logical_hash,
            "native_precision_boundary": qualification,
        },
    )
    directive = PrecisionDirective("float32", "float32", "float32", qualification)
    return lower_precision(
        candidate,
        {
            candidate.debug_names[node]: directive
            for node in candidate.live_nodes
            if node.op not in ("input", "constant", "cast")
        },
    )
