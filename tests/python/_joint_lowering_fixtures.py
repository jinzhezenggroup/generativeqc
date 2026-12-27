"""Shared joint-lowering fixture helpers for host C++ compilation tests."""

from __future__ import annotations

import typing
from dataclasses import replace

from generative_compiler.common.backend import TargetInfo
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.common.lowering_contract import (
    CandidateExecution,
    LoweringConstraints,
    LoweringCost,
    LoweringPrecision,
    OperandLayout,
)
from generative_compiler.common.lowering_provider import (
    LoweringCandidate,
    LoweringRequest,
    ProviderDescriptor,
)
from generative_compiler.common.precision import (
    CastBoundary,
    ExecutionPrecisionSchedule,
    PrecisionDirective,
)
from generative_compiler.common.specialization import (
    CompilationIdentity,
    TargetCapabilities,
)

SCIENCE = "a" * 64
COMPILATION = CompilationIdentity(SCIENCE, "b" * 64)
TARGET = TargetCapabilities(
    cuda_target_info("sm_80").target_info,
    features=(("test-library", True), ("toolkit-version", "12.9")),
)
GENERATED = ProviderDescriptor(
    "test.generated", "generated", "scalar", version="source-v1"
)
LIBRARY = ProviderDescriptor(
    "test.library",
    "library",
    "matmul",
    version="1.0",
    required_features=("test-library",),
)


def _precision(
    dtype: str = "float64",
    accumulation: str | None = None,
    qualification: str | None = None,
) -> LoweringPrecision:
    accumulation = accumulation or dtype
    directive = PrecisionDirective(dtype, dtype, accumulation, qualification)
    casts = (
        ()
        if dtype == "float64"
        else (
            CastBoundary("input:0", "float64", "float32", 6, 48, 24),
            CastBoundary("input:1", "float64", "float32", 6, 48, 24),
            CastBoundary("output", "float32", "float64", 4, 16, 32),
        )
    )
    return LoweringPrecision(
        ExecutionPrecisionSchedule((("operation", directive),)),
        "operation",
        (dtype, dtype),
        "float64",
        casts=casts,
        audit=None if dtype == "float64" else "independent-gate-v1",
    )


def _request(**changes: typing.Any) -> LoweringRequest:
    request = LoweringRequest(
        "tensor",
        "einsum",
        "cuda",
        "float64",
        "float64",
        (2, 2),
        scientific_identity=SCIENCE,
        operands=(
            OperandLayout("a", (0, 2), (2, 3), (3, 1)),
            OperandLayout("b", (2, 1), (3, 2), (2, 1)),
            OperandLayout("c", (0, 1), (2, 2), (2, 1), access="write"),
        ),
        precisions=(
            _precision(),
            _precision("float32", qualification="independent-gate-v1"),
        ),
        constraints=LoweringConstraints(),
        semantics=(("alpha", 1.0), ("beta", 0.0)),
    )
    return replace(request, **changes)


def _cost(
    precision: LoweringPrecision,
    *,
    prepare: int = 0,
    kernel: int = 100,
    cast: int = 0,
    pack: int = 0,
    audit: int = 0,
) -> LoweringCost:
    return LoweringCost(
        "test-fixture-complete-phase-cost",
        "estimated",
        prepare_ns=prepare,
        kernel_ns=kernel,
        cast_ns=cast,
        pack_ns=pack,
        refinement_ns=0,
        audit_ns=audit,
        fallback_ns=0,
        cast_bytes=sum(
            boundary.read_bytes + boundary.write_bytes for boundary in precision.casts
        ),
        launches=1,
    )


def _offer(
    request: LoweringRequest,
    provider: ProviderDescriptor = GENERATED,
    *,
    dtype: str = "float64",
    cost: LoweringCost | None = None,
    **changes: typing.Any,
) -> LoweringCandidate:
    precision = next(
        p for p in request.precisions if p.directive.compute_dtype == dtype
    )
    return replace(
        LoweringCandidate(
            request,
            "test-operation",
            (provider,),
            "ready",
            f"{dtype}->{precision.directive.accumulation_dtype}",
            execution=CandidateExecution(precision, "test-algorithm", request.operands),
            cost=cost or _cost(precision),
            target=TARGET
            if request.backend == "cuda"
            else TargetCapabilities(TargetInfo("cpu", "scalar", None, 1, None)),
        ),
        **changes,
    )


class _Provider:
    """Controlled provider double; it makes no real-device execution claim."""

    def __init__(
        self, descriptor: ProviderDescriptor, offers: tuple[LoweringCandidate, ...]
    ) -> None:
        self.descriptor = descriptor
        self.offers = offers

    def candidates(
        self, request: LoweringRequest, target: TargetCapabilities
    ) -> tuple[LoweringCandidate, ...]:
        return self.offers
