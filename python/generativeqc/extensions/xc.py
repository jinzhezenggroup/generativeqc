"""Public builders for exact, auditable XC compositions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from generativeqc_compiler.xc.libxc_bulk_capabilities import functional_capability
from generativeqc_compiler.xc.libxc_maple import MapleImportError
from generativeqc_compiler.xc.spec import COMPONENTS, FunctionalSpec, UnsupportedXC
from generativeqc_compiler.xc.spec import functional as _functional
from generativeqc_compiler.xc.user_expression import UserExpression
from generativeqc_compiler.xc.user_expression_program import UserExpressionProgram

from generativeqc._xc_user_expression import NativeUserExpression
from generativeqc._xc_user_ks import CompiledExpressionMethod

if TYPE_CHECKING:
    from pathlib import Path

    from generativeqc_compiler.common.cpp_adapter import CppCompilerAdapter
    from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter

API_VERSION = 1
Coefficient = int | str | Fraction


def _coefficient(value: Coefficient, label: str) -> Fraction:
    if type(value) not in (int, str, Fraction):
        raise TypeError(
            f"{label} requires an exact integer, rational string, or Fraction"
        )
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"invalid exact coefficient for {label}") from exc


def _normalize_components(
    components: Mapping[str, Coefficient] | Iterable[tuple[str, Coefficient]],
    *,
    allow_empty: bool = False,
) -> tuple[tuple[str, Fraction], ...]:
    items = components.items() if isinstance(components, Mapping) else components
    totals: dict[str, Fraction] = {}
    for item in items:
        if not isinstance(item, tuple) or len(item) != 2:
            raise TypeError("XC components require (component, coefficient) pairs")
        name, value = item
        if name not in COMPONENTS:
            raise UnsupportedXC(f"unsupported XC component {name!r}")
        totals[name] = totals.get(name, Fraction(0)) + _coefficient(
            value, f"component {name}"
        )
    result = tuple((name, value) for name, value in sorted(totals.items()) if value)
    if not result and not allow_empty:
        raise UnsupportedXC("functional composition cannot be empty")
    return result


def compose(
    identifier: str,
    components: Mapping[str, Coefficient] | Iterable[tuple[str, Coefficient]],
    *,
    spin: str = "unpolarized",
    exact_exchange: Coefficient = 0,
    range_omega: Coefficient = 0,
    long_range_exchange: Coefficient = 0,
) -> FunctionalSpec:
    """Build a deterministic FunctionalSpec without approximate float metadata."""
    return FunctionalSpec(
        identifier=identifier,
        components=_normalize_components(components),
        spin=spin,
        exact_exchange=_coefficient(exact_exchange, "exact exchange"),
        range_omega=_coefficient(range_omega, "range omega"),
        long_range_exchange=_coefficient(long_range_exchange, "long-range exchange"),
    )


def named(identifier: str, *, spin: str = "unpolarized") -> FunctionalSpec:
    """Resolve one audited built-in XC definition through the same spec type."""
    return _functional(identifier, spin=spin)


def expression(
    source: str,
    *,
    name: str = "user-expression",
    ingredients: tuple[str, ...] = ("rho",),
    language: str = "polynomial",
) -> UserExpression:
    """Seal a bounded spin-resolved formula; ``semilocal`` enables audited intrinsics."""
    return UserExpression(source, name=name, ingredients=ingredients, language=language)


def expression_program(
    formula: UserExpression, *, order: int = 2
) -> UserExpressionProgram:
    """Build bounded scalar feature derivatives for explicit CPU compilation.

    This point/batch program carries no MethodIR, SCF, force or CUDA admission.
    """
    return UserExpressionProgram(formula, order=order)


def compile_expression(
    program: UserExpressionProgram, *, compiler: CppCompilerAdapter, cache: str | Path
) -> NativeUserExpression:
    """Construct the runtime-owned native CPU point/batch adapter.

    Compilation requires a supported host compiler and verified cache launcher
    on a miss. The explicit program supplies all mathematics and bounds; this
    factory adds no functional catalogue, SCF, force, response or CUDA admission.
    """
    return NativeUserExpression(program, compiler=compiler, cache=cache)


def compile_expression_method(
    formula: UserExpression,
    *,
    compiler: CppCompilerAdapter,
    cache: str | Path,
    spin: str = "unpolarized",
    cuda_compiler: CudaCompilerAdapter | None = None,
    response_order: int = 1,
) -> CompiledExpressionMethod:
    """Explicitly compile a semilocal expression for native RKS or UKS.

    Pass the result as ``Calculator(method=...)``. The same order-one scalar
    program supplies the electronic Fock and moving-grid nuclear forces. Pass
    ``cuda_compiler`` to also emit a device point module; the native build and
    prepared system must separately admit CUDA energy or analytic forces.
    ``response_order=2`` also compiles the smooth LDA response leaf for CPU RKS.
    """
    from generativeqc_compiler.method.spec import MethodIR, UserExpressionXCPrimitive
    from generativeqc_compiler.xc.user_expression_native import (
        compile_ks_cuda_point,
        compile_ks_point,
    )

    primitive = UserExpressionXCPrimitive(formula)
    graph = MethodIR(formula.name, spin, (primitive,))
    if type(response_order) is not int or response_order not in (1, 2):
        raise ValueError("molecular XC response order must be 1 or 2")
    if response_order == 2 and (spin != "unpolarized" or cuda_compiler is not None):
        raise ValueError("molecular XC second order is limited to CPU RKS")
    program = expression_program(formula, order=1)
    response = expression_program(formula, order=2) if response_order == 2 else None
    artifact = compile_ks_point(
        program, compiler=compiler, cache=cache, response=response
    )
    cuda = (
        compile_ks_cuda_point(program, compiler=cuda_compiler, cache=cache)
        if cuda_compiler is not None
        else None
    )
    return CompiledExpressionMethod(
        graph,
        artifact.library,
        artifact.metadata["binary_sha256"],
        cuda.library if cuda else None,
        cuda.metadata["binary_sha256"] if cuda else None,
        response_order,
    )


def inspect(spec: FunctionalSpec | UserExpression) -> dict:
    """Return a detached, versioned description of a public XC extension."""
    if isinstance(spec, UserExpression):
        return {
            "extension_api_version": API_VERSION,
            "kind": "xc-expression",
            "identity": spec.identity,
            "spec": spec.to_payload(),
            "capability": spec.capability(),
        }
    if not isinstance(spec, FunctionalSpec):
        raise TypeError("XC inspection requires FunctionalSpec")
    return {
        "extension_api_version": API_VERSION,
        "kind": "xc",
        "identity": spec.identity,
        "spec": spec.to_payload(),
    }


def capability(
    identifier: str,
    *,
    evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Report evidence-backed support levels for one imported XC registration.

    This is an observation-only public view over the compiler-owned Libxc
    capability record. Representation, pointwise validation, target compilation,
    production-domain qualification, molecular validation, derivatives, and
    public promotion remain distinct; no later tier is inferred from an earlier
    one. Custom compositions therefore do not acquire production support merely
    by choosing an identifier that resembles a built-in name.
    """
    if not isinstance(identifier, str) or not identifier.strip():
        raise TypeError("XC capability queries require a non-empty identifier")
    try:
        record = functional_capability(identifier, evidence=evidence)
    except MapleImportError as exc:
        raise UnsupportedXC(str(exc)) from exc

    qualified = set(record.qualified_stages)
    return {
        "extension_api_version": API_VERSION,
        "kind": "xc-capability",
        "name": record.name,
        "identity": record.identity,
        "representable": "graph-imported" in qualified,
        "pointwise_validated": record.claim_level in qualified,
        "compiled_targets": {
            "cpu": "compiled-cpu" in qualified,
            "cuda": "compiled-cuda" in qualified,
        },
        "production_domain_qualified": "production-domain" in qualified,
        "cuda_runtime_validated": "gpu-runtime" in qualified,
        "molecular_validated": "molecular-scf" in qualified,
        "derivative_validation": {
            "forces": "forces" in qualified,
            "response": "response" in qualified,
        },
        "production_promoted": record.public_dft,
        "qualified_stages": list(record.qualified_stages),
        "ready_stages": list(record.ready_stages),
        "unqualified_stages": list(record.unqualified_stages),
        "stage_evidence": [item.to_payload() for item in record.stage_evidence],
    }


__all__ = [
    "API_VERSION",
    "Coefficient",
    "CompiledExpressionMethod",
    "FunctionalSpec",
    "NativeUserExpression",
    "UnsupportedXC",
    "UserExpression",
    "UserExpressionProgram",
    "capability",
    "compile_expression",
    "compile_expression_method",
    "compose",
    "expression",
    "expression_program",
    "inspect",
    "named",
]
