"""Construction data for the native named-KS catalog, not a general IR format.

The catalog sends the inputs of existing compiler types, not derived provenance
or the rounded coefficients used by native execution. The consumer authenticates
the reconstructed graph against the catalog's semantic and manifest digests.
"""

from __future__ import annotations

import json
from dataclasses import asdict, fields, is_dataclass
from fractions import Fraction
from typing import Any

from generativeqc_compiler.xc.spec import FunctionalSpec

from .basis_binding import BasisBinding
from .dispersion import ChgSpec, D3Spec, D4Spec, DispersionCorrectionPrimitive
from .gcp import GCPSpec, GeometricCounterpoisePrimitive
from .nonlocal_correlation import NonlocalCorrelationPrimitive, NonlocalCorrelationSpec
from .pt2 import PT2CorrelationPrimitive, PT2CorrelationSpec
from .spec import (
    ExactExchangePrimitive,
    MethodIR,
    MethodPrimitive,
    RangeSeparatedExchangePrimitive,
    SemilocalXCPrimitive,
)

_WIRE_VERSION = 1
MAX_NAMED_KS_GRAPH_BYTES = 16 * 1024


def _encode_primitive(node: MethodPrimitive) -> tuple[Any, ...]:
    if isinstance(node, SemilocalXCPrimitive):
        functional = node.functional
        return (
            "xc",
            functional.identifier,
            functional.version,
            str(functional.range_omega),
            [(name, str(weight)) for name, weight in functional.components],
        )
    if isinstance(node, ExactExchangePrimitive):
        return ("exchange", str(node.coefficient))
    if isinstance(node, RangeSeparatedExchangePrimitive):
        return ("range", node.operator, str(node.coefficient), str(node.omega))
    if isinstance(node, NonlocalCorrelationPrimitive):
        spec = node.spec
        return (
            "nlc",
            spec.variant,
            spec.version,
            str(spec.b),
            str(spec.c),
            str(node.coefficient),
        )
    if isinstance(node, DispersionCorrectionPrimitive):
        spec = node.specification
        if isinstance(spec, ChgSpec):
            return ("chg", asdict(spec))
        return ("d3" if isinstance(spec, D3Spec) else "d4", asdict(spec))
    if isinstance(node, GeometricCounterpoisePrimitive):
        return ("gcp", asdict(node.specification))
    if isinstance(node, PT2CorrelationPrimitive):
        spec = node.specification
        return (
            "pt2",
            spec.version,
            str(spec.opposite_spin),
            str(spec.same_spin),
            spec.frozen_core,
        )
    raise TypeError(f"unsupported native KS graph primitive {type(node).__name__}")


def encode_named_ks_graph(graph: MethodIR) -> str:
    """Encode a catalog graph; the enclosing receipt carries identifier and spin."""
    payload = json.dumps(
        (
            _WIRE_VERSION,
            graph.version,
            asdict(graph.basis) if graph.basis is not None else None,
            [_encode_primitive(node) for node in graph.primitives],
        ),
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    if len(payload) > MAX_NAMED_KS_GRAPH_BYTES:
        raise ValueError("native KS graph exceeds the receipt size limit")
    return payload


def _fraction(value: object) -> Fraction:
    if not isinstance(value, str):
        raise TypeError("native KS graph rational must be a string")
    return Fraction(value)


def _construct_record(cls: type, record: Any) -> Any:
    if not is_dataclass(cls):
        raise TypeError("native KS graph records require a dataclass constructor")
    if not isinstance(record, dict) or record.keys() != {f.name for f in fields(cls)}:
        raise ValueError(f"invalid native KS graph {cls.__name__} fields")
    if cls in (BasisBinding, GCPSpec):
        elements = record["supported_atomic_numbers"]
        if not isinstance(elements, list):
            raise ValueError("invalid native KS graph element domain")
        record = {**record, "supported_atomic_numbers": tuple(elements)}
    return cls(**record)


def _decode_primitive(record: Any, spin: str) -> MethodPrimitive:
    match record:
        case ["xc", identifier, version, omega, list(components)]:
            return SemilocalXCPrimitive(
                FunctionalSpec(
                    identifier,
                    tuple((name, _fraction(weight)) for name, weight in components),
                    spin=spin,
                    version=version,
                    range_omega=_fraction(omega),
                )
            )
        case ["exchange", coefficient]:
            return ExactExchangePrimitive(_fraction(coefficient))
        case ["range", operator, coefficient, omega]:
            return RangeSeparatedExchangePrimitive(
                _fraction(coefficient), _fraction(omega), operator
            )
        case ["nlc", variant, version, b, c, coefficient]:
            return NonlocalCorrelationPrimitive(
                NonlocalCorrelationSpec(variant, _fraction(b), _fraction(c), version),
                _fraction(coefficient),
            )
        case ["d3" | "d4" as kind, spec]:
            return DispersionCorrectionPrimitive(
                _construct_record(D3Spec if kind == "d3" else D4Spec, spec)
            )
        case ["chg", spec]:
            return DispersionCorrectionPrimitive(_construct_record(ChgSpec, spec))
        case ["gcp", spec]:
            return GeometricCounterpoisePrimitive(_construct_record(GCPSpec, spec))
        case ["pt2", str(version), opposite_spin, same_spin, bool(frozen_core)] if (
            type(frozen_core) is bool
        ):
            return PT2CorrelationPrimitive(
                PT2CorrelationSpec(
                    _fraction(opposite_spin),
                    _fraction(same_spin),
                    frozen_core=frozen_core,
                    version=version,
                )
            )
    raise ValueError("invalid native KS graph primitive")


def decode_named_ks_graph(payload: bytes, *, identifier: str, spin: str) -> MethodIR:
    """Rebuild typed IR from an exact receipt, without rediscovering a named recipe."""
    if not 0 < len(payload) <= MAX_NAMED_KS_GRAPH_BYTES:
        raise ValueError("invalid native KS graph size")
    match json.loads(payload.decode("ascii")):
        case [int(wire_version), str(version), basis, list(primitives)] if (
            type(wire_version) is int and wire_version == _WIRE_VERSION
        ):
            return MethodIR(
                identifier,
                spin,
                tuple(_decode_primitive(node, spin) for node in primitives),
                basis=_construct_record(BasisBinding, basis)
                if basis is not None
                else None,
                version=version,
            )
    raise ValueError("unsupported native KS graph receipt")
