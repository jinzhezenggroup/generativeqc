"""Immutable tensor SSA and fail-closed primitive legality checks.

Every factory and deserialized node passes the same validation. There are no
mutable destinations, implicit broadcasting, conjugation, or iteration nodes.
Exact factors remain integer numerator/denominator pairs until interpretation.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import pairwise
from math import isfinite
from struct import pack, unpack

from .types import Index, TensorSpec


def rational(value: typing.Any) -> tuple[int, int]:
    """Accept explicit exact coefficients, never approximate float spelling."""
    if type(value) not in (int, str, Fraction):
        raise TypeError("use an integer, Fraction, or rational string for coefficients")
    factor = Fraction(value)
    return factor.numerator, factor.denominator


def _fraction(pair: typing.Any) -> Fraction:
    if (
        not isinstance(pair, tuple)
        or len(pair) != 2
        or any(type(x) is not int for x in pair)
        or pair[1] <= 0
    ):
        raise ValueError("coefficient must be a normalized numerator/denominator pair")
    value = Fraction(*pair)
    if (value.numerator, value.denominator) != pair:
        raise ValueError("coefficient must be reduced")
    return value


def _execution_power_exponent(pair: typing.Any, dtype: typing.Any) -> typing.Any:
    """The exact binary exponent executed by this dtype, before AD algebra."""
    exponent = _fraction(pair)
    try:
        rounded = float(exponent)
        if dtype == "float32":
            rounded = unpack("f", pack("f", rounded))[0]
    except (OverflowError, ValueError) as exc:
        raise ValueError("power exponent is not representable") from exc
    if not isfinite(rounded) or (exponent and rounded == 0):
        raise ValueError("power exponent is not representable")
    return Fraction(rounded)


def _freeze(value: typing.Any) -> typing.Any:
    """Only JSON data can enter attributes; executable objects cannot."""
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(x) for x in value)
    if type(value) in (bool, int, str) or value is None:
        return value
    raise ValueError(
        "node attributes must contain only booleans, integers, strings, and sequences"
    )


@dataclass(frozen=True, eq=False)
class Node:
    """One typed SSA definition. Object identity preserves duplicate nodes.

    Structural equality is computed explicitly by the canonicalizer; Python
    recursion or a backend layout never decides mathematical equivalence.
    """

    op: str
    inputs: tuple[Node, ...]
    spec: TensorSpec
    attributes: tuple[tuple[str, object], ...] = ()

    def __post_init__(self) -> None:
        """Freeze inputs/attributes and validate the tensor specification and operation."""
        object.__setattr__(self, "inputs", tuple(self.inputs))
        if any(not isinstance(n, Node) for n in self.inputs):
            raise TypeError("node operands must be tensor nodes")
        if not isinstance(self.spec, TensorSpec):
            raise TypeError("node requires a TensorSpec")
        attrs = tuple(sorted((k, _freeze(v)) for k, v in self.attributes))
        if any(not isinstance(k, str) for k, _ in attrs) or len(dict(attrs)) != len(
            attrs
        ):
            raise ValueError("duplicate or invalid node attributes")
        object.__setattr__(self, "attributes", attrs)
        _validate(self)

    @property
    def attrs(self) -> dict:
        """Return a detached attribute map, retaining immutable values."""
        return dict(self.attributes)


@dataclass(frozen=True)
class PrimitiveContract:
    """AD/lowering boundary; non-differentiable primitives have no AD rule."""

    differentiable_operands: str
    accumulation: str
    storage: str = "fresh logical value; any physical aliases are read-only"


TRANSCENDENTALS = frozenset(("exp", "log", "sqrt", "power", "sin", "cos", "tanh"))
BINARY_TRANSCENDENTALS = frozenset(("atan2",))
COMPARISONS = frozenset(
    ("equal", "not_equal", "greater", "greater_equal", "less", "less_equal")
)
LOGICAL_OPS = frozenset(("logical_and", "logical_or", "logical_not"))
BOOLEAN_VIEWS = frozenset(("transpose", "reshape", "slice", "gather", "broadcast"))
MAX_CONCAT_INPUTS = 64


PRIMITIVES = {
    op: PrimitiveContract(
        "all real operands; integer indices and rational factors are static",
        "sum contributions when an operand is reused; gather repeats require scatter-add",
    )
    for op in (
        "add",
        "multiply",
        "divide",
        "scaled_bilinear",
        "exp",
        "log",
        "sqrt",
        "power",
        "sin",
        "cos",
        "tanh",
        "atan2",
        "einsum",
        "transpose",
        "reshape",
        "slice",
        "gather",
        "indexed_gather",
        "scatter_add",
        "segment_sum",
        "reduce",
        "broadcast",
        "cast",
    )
}
PRIMITIVES["runtime_indexed_select"] = PrimitiveContract(
    "all real operands (source only); int64 runtime index maps are non-differentiable",
    "pure indexed read; VJP accumulates repeated runtime coordinates by scatter-add",
)
PRIMITIVES["runtime_indexed_scatter_add"] = PrimitiveContract(
    "all real operands (source only); int64 runtime index maps are non-differentiable",
    "runtime indexed accumulation; VJP gathers the selected target coordinates",
)
PRIMITIVES["runtime_indexed_max"] = PrimitiveContract(
    "non-differentiable runtime indexed maximum reduction over real values",
    "no derivative through runtime indexed maximum",
)
PRIMITIVES["stop_gradient"] = PrimitiveContract(
    "all real operands (blocked at boundary; zero JVP/VJP)",
    "identity forward; zero tangent and cotangent",
)
PRIMITIVES["runtime_cartesian_select"] = PRIMITIVES["runtime_indexed_select"]
PRIMITIVES["runtime_cartesian_scatter_add"] = PRIMITIVES["runtime_indexed_scatter_add"]
PRIMITIVES["runtime_segment_sum"] = PrimitiveContract(
    "all real operands (value only); int64 runtime CSR offsets (length G+1) are non-differentiable",
    "linear segment reduction; exact VJP is runtime_segment_broadcast",
)
PRIMITIVES["runtime_segment_broadcast"] = PrimitiveContract(
    "all real operands (value only); int64 runtime CSR offsets (length G+1) are non-differentiable",
    "linear segment broadcast; exact VJP is runtime_segment_sum",
)
PRIMITIVES["grouped_einsum"] = PrimitiveContract(
    "all real operands (lhs and rhs only); int64 runtime CSR offsets are non-differentiable",
    "bilinear per-group contraction over variable-size ragged segments; VJP broadcasts cotangent then contracts",
)
PRIMITIVES["cubic_spline_1d"] = PrimitiveContract(
    "all real operands (query coordinates x only); static (M, W, 4) spline table is non-differentiable",
    "uniform piecewise-cubic polynomial evaluation with exact analytic derivatives up to order 3",
)
for op in COMPARISONS:
    PRIMITIVES[op] = PrimitiveContract(
        "real floating operands only; Boolean result is non-differentiable",
        "no derivative through comparison",
    )
for op in LOGICAL_OPS:
    PRIMITIVES[op] = PrimitiveContract(
        "Boolean operands only; Boolean result is non-differentiable",
        "no derivative through Boolean logic",
    )
PRIMITIVES["where"] = PrimitiveContract(
    "no unrestricted/generated AD rule; external-mask runtime reference AD only",
    "eager evaluation of all three operands; one selection per result element",
)
PRIMITIVES["concat"] = PrimitiveContract(
    "all real operands; Boolean values are not differentiable",
    "copy disjoint spans in operand order; pull back by slicing each span",
)
PRIMITIVES["conjugate"] = PrimitiveContract(
    "complex floating operand; explicit elementwise conjugation",
    "fresh complex tensor with conjugated entries",
)
PRIMITIVES["real"] = PrimitiveContract(
    "complex floating operand; extracts real component",
    "fresh real tensor of matching precision",
)
PRIMITIVES["imag"] = PrimitiveContract(
    "complex floating operand; extracts imaginary component",
    "fresh real tensor of matching precision",
)
PRIMITIVES["complex_compose"] = PrimitiveContract(
    "two real floating operands of identical domain/precision -> complex tensor",
    "fresh complex tensor re + i * im",
)


def _common(inputs: tuple[Node, ...]) -> TensorSpec:
    if not inputs:
        raise ValueError("operation requires operands")
    spec = inputs[0].spec
    if spec.dtype == "int64" or any(n.spec.dtype == "int64" for n in inputs):
        raise ValueError("int64 TensorIR controls cannot enter floating arithmetic")
    if any(
        (n.spec.dtype, n.spec.representation) != (spec.dtype, spec.representation)
        for n in inputs
    ):
        raise ValueError("operand dtype and orbital representation must agree")
    return spec


def _result(
    inputs: typing.Any, *, indices: typing.Any = None, symmetries: typing.Any = ()
) -> TensorSpec:
    return _common(inputs).result(
        indices=indices,
        symmetries=symmetries,
        differentiable=any(n.spec.differentiable for n in inputs),
    )


def _axes(
    value: typing.Any, rank: int, *, permutation: typing.Any = False
) -> tuple[int, ...]:
    value = tuple(value)
    if (
        any(type(i) is not int or not 0 <= i < rank for i in value)
        or len(set(value)) != len(value)
        or (permutation and len(value) != rank)
    ):
        raise ValueError("invalid or repeated axes")
    return value


def _generic_spec(spec: TensorSpec) -> bool:
    """Only anonymous positional domains may be interpreted by shape alone."""
    return (
        spec.representation == "general"
        and not spec.symmetries
        and all(
            index.space.kind == "matrix"
            and index.space.name == f"_array_extent_{index.space.size}"
            and index.space.spin is None
            for index in spec.indices
        )
    )


def _einsum_domains(
    inputs: typing.Any, labels: typing.Any, output: typing.Any
) -> typing.Any:
    if len(labels) != len(inputs):
        raise ValueError("einsum requires one label list per operand")
    domains = {}
    for node, names in zip(inputs, labels, strict=True):
        if len(names) != len(node.spec.indices):
            raise ValueError("einsum label rank does not match operand")
        for name, index in zip(names, node.spec.indices, strict=True):
            if type(name) is not int or name < 0:
                raise ValueError("einsum labels must be canonical nonnegative integers")
            if name in domains and domains[name].domain != index.domain:
                raise ValueError(
                    "einsum label reused across different index spaces/ranges"
                )
            domains[name] = index
    if len(set(output)) != len(output) or any(
        type(i) is not int or i not in domains for i in output
    ):
        raise ValueError("einsum outputs must be distinct labels present in the inputs")
    encountered = list(dict.fromkeys(i for names in labels for i in names))
    if encountered != list(range(len(encountered))):
        raise ValueError("einsum dummy labels must be normalized by first occurrence")
    return domains


def _infer(
    op: str, inputs: tuple[Node, ...], a: dict, declared: TensorSpec
) -> TensorSpec:
    """Infer safe result metadata; explicit view/cast types are checked here too."""
    if op == "where":
        if len(inputs) != 3:
            raise ValueError("where requires exactly three operands")
        condition, left, right = inputs
        if condition.spec.dtype != "bool":
            raise ValueError("where condition must be bool data")
        if left.spec.dtype not in ("float32", "float64") or (
            left.spec.dtype != right.spec.dtype
        ):
            raise ValueError("where branches require the same real float dtype")
        if any(not _generic_spec(value.spec) for value in inputs):
            raise ValueError(
                "where supports only generic arrays; scientific domains are unsupported"
            )
        domains = tuple(index.domain for index in left.spec.indices)
        if any(
            tuple(index.domain for index in value.spec.indices) != domains
            for value in (condition, right)
        ):
            raise ValueError(
                "where operands require identical index domains; broadcast explicitly"
            )
        return left.spec.result(
            differentiable=left.spec.differentiable or right.spec.differentiable
        )
    if op == "cast":
        if len(inputs) != 1:
            raise ValueError("cast requires exactly one operand")
        dtype = a["dtype"]
        if dtype not in ("float32", "float64", "complex64", "complex128"):
            raise ValueError(
                "cast target must be float32, float64, complex64, or complex128"
            )
        src_dtype = inputs[0].spec.dtype
        if src_dtype in ("int64", "bool"):
            raise ValueError(
                "int64 controls and bool data cannot be cast into scientific arithmetic"
            )
        if src_dtype in ("complex64", "complex128") and dtype in ("float32", "float64"):
            raise ValueError(
                "casting complex to real is disallowed; use explicit real_part or imag_part"
            )
        return replace(inputs[0].spec, dtype=dtype, role="intermediate")
    if op == "conjugate":
        if len(inputs) != 1:
            raise ValueError("conjugate requires exactly one operand")
        src = inputs[0].spec
        if src.dtype not in ("complex64", "complex128"):
            raise ValueError("conjugate requires a complex64 or complex128 operand")
        return src.result(symmetries=src.symmetries)
    if op in ("real", "imag"):
        if len(inputs) != 1:
            raise ValueError(f"{op} requires exactly one operand")
        src = inputs[0].spec
        if src.dtype not in ("complex64", "complex128"):
            raise ValueError(f"{op} requires a complex64 or complex128 operand")
        real_syms = tuple(
            replace(
                s,
                sign=s.sign if (op == "real" or not s.conjugate) else -s.sign,
                conjugate=False,
            )
            for s in src.symmetries
        )
        return TensorSpec(
            src.indices,
            dtype=src.real_dtype,
            symmetries=real_syms,
            representation=src.representation,
            role="intermediate",
            differentiable=src.differentiable,
        )
    if op == "complex_compose":
        if len(inputs) != 2:
            raise ValueError(
                "complex_compose requires exactly two real operands (re, im)"
            )
        re_spec, im_spec = inputs[0].spec, inputs[1].spec
        if re_spec.dtype not in ("float32", "float64") or (
            re_spec.dtype,
            re_spec.representation,
        ) != (im_spec.dtype, im_spec.representation):
            raise ValueError(
                "complex_compose requires two real operands with matching float dtype and representation"
            )
        if tuple(i.domain for i in re_spec.indices) != tuple(
            i.domain for i in im_spec.indices
        ):
            raise ValueError(
                "complex_compose operands must have identical index domains"
            )
        c_dtype = "complex64" if re_spec.dtype == "float32" else "complex128"
        return TensorSpec(
            re_spec.indices,
            dtype=c_dtype,
            representation=re_spec.representation,
            role="intermediate",
            differentiable=re_spec.differentiable or im_spec.differentiable,
        )
    if op == "stop_gradient":
        if len(inputs) != 1:
            raise ValueError("stop_gradient requires exactly one operand")
        if inputs[0].spec.dtype not in (
            "float32",
            "float64",
            "complex64",
            "complex128",
        ):
            raise ValueError(
                "stop_gradient requires float32, float64, complex64, or complex128 data"
            )
        return inputs[0].spec.result(differentiable=False)
    if op in COMPARISONS:
        if len(inputs) != 2:
            raise ValueError(f"{op} requires exactly two operands")
        left, right = inputs
        if left.spec.dtype not in ("float32", "float64") or (
            left.spec.dtype,
            left.spec.representation,
        ) != (right.spec.dtype, right.spec.representation):
            raise ValueError(
                "comparison operands require the same real float dtype and representation"
            )
        if tuple(i.domain for i in left.spec.indices) != tuple(
            i.domain for i in right.spec.indices
        ):
            raise ValueError("comparison operands must have identical index domains")
        return TensorSpec(left.spec.indices, dtype="bool", role="intermediate")
    if op == "logical_not":
        if len(inputs) != 1:
            raise ValueError("logical_not requires exactly one operand")
        operand = inputs[0]
        if operand.spec.dtype != "bool":
            raise ValueError("logical_not requires bool data")
        if operand.spec.representation != "general" or operand.spec.symmetries:
            raise ValueError(
                "logical_not requires general bool arrays without symmetries"
            )
        return TensorSpec(operand.spec.indices, dtype="bool", role="intermediate")
    if op in ("logical_and", "logical_or"):
        if len(inputs) != 2:
            raise ValueError(f"{op} requires exactly two operands")
        left, right = inputs
        if left.spec.dtype != "bool" or right.spec.dtype != "bool":
            raise ValueError(f"{op} requires bool operands")
        if (
            left.spec.representation != "general"
            or right.spec.representation != "general"
            or left.spec.symmetries
            or right.spec.symmetries
        ):
            raise ValueError(f"{op} requires general bool arrays without symmetries")
        if tuple(i.domain for i in left.spec.indices) != tuple(
            i.domain for i in right.spec.indices
        ):
            raise ValueError(f"{op} operands must have identical index domains")
        return TensorSpec(left.spec.indices, dtype="bool", role="intermediate")
    if op == "runtime_indexed_select":
        if len(inputs) < 2:
            raise ValueError("runtime_indexed_select requires a source and index maps")
        source, maps = inputs[0], inputs[1:]
        if source.spec.dtype not in ("float32", "float64"):
            raise ValueError("runtime_indexed_select source must be floating point")
        axes = tuple(a["axes"])
        if (
            len(axes) != len(maps)
            or tuple(sorted(axes)) != axes
            or len(set(axes)) != len(axes)
            or any(
                type(axis) is not int or not 0 <= axis < len(source.spec.indices)
                for axis in axes
            )
        ):
            raise ValueError(
                "runtime_indexed_select axes must be unique, sorted source axes"
            )
        if len(declared.indices) != 1 + len(source.spec.indices) - len(axes):
            raise ValueError(
                "runtime_indexed_select output rank is inconsistent with selected axes"
            )
        domain = declared.indices[0]
        if any(
            mapping.spec.dtype != "int64"
            or len(mapping.spec.indices) != 1
            or mapping.spec.indices[0].domain != domain.domain
            for mapping in maps
        ):
            raise ValueError(
                "runtime_indexed_select maps must be rank-one int64 controls on the output domain"
            )
        remaining = tuple(
            index for axis, index in enumerate(source.spec.indices) if axis not in axes
        )
        if tuple(index.domain for index in declared.indices[1:]) != tuple(
            index.domain for index in remaining
        ):
            raise ValueError(
                "runtime_indexed_select must preserve unselected source axes"
            )
        return TensorSpec(
            declared.indices,
            dtype=source.spec.dtype,
            representation=source.spec.representation,
            role="intermediate",
            differentiable=source.spec.differentiable,
        )
    if op == "runtime_indexed_max":
        if len(inputs) < 3:
            raise ValueError(
                "runtime_indexed_max requires init, source, and index maps"
            )
        init, source, maps = inputs[0], inputs[1], inputs[2:]
        if init.spec.dtype not in ("float32", "float64") or (
            init.spec.dtype,
            init.spec.representation,
        ) != (source.spec.dtype, source.spec.representation):
            raise ValueError(
                "runtime_indexed_max init and source require matching real float dtype and representation"
            )
        axes = tuple(a["axes"])
        if (
            len(axes) != len(maps)
            or tuple(sorted(axes)) != axes
            or len(set(axes)) != len(axes)
            or any(
                type(axis) is not int or not 0 <= axis < len(init.spec.indices)
                for axis in axes
            )
        ):
            raise ValueError(
                "runtime_indexed_max axes must be unique, sorted target axes"
            )
        if len(source.spec.indices) != 1 + len(init.spec.indices) - len(axes):
            raise ValueError(
                "runtime_indexed_max source rank is inconsistent with target axes"
            )
        domain = source.spec.indices[0]
        if any(
            mapping.spec.dtype != "int64"
            or len(mapping.spec.indices) != 1
            or mapping.spec.indices[0].domain != domain.domain
            for mapping in maps
        ):
            raise ValueError(
                "runtime_indexed_max maps must be rank-one int64 controls on the source domain"
            )
        remaining = tuple(
            index for axis, index in enumerate(init.spec.indices) if axis not in axes
        )
        if tuple(index.domain for index in source.spec.indices[1:]) != tuple(
            index.domain for index in remaining
        ):
            raise ValueError("runtime_indexed_max must preserve unselected target axes")
        return init.spec.result(differentiable=False)
    if op == "runtime_indexed_scatter_add":
        if len(inputs) < 2:
            raise ValueError(
                "runtime_indexed_scatter_add requires a source and index maps"
            )
        source, maps = inputs[0], inputs[1:]
        if source.spec.dtype not in ("float32", "float64"):
            raise ValueError(
                "runtime_indexed_scatter_add source must be floating point"
            )
        axes = tuple(a["axes"])
        if (
            len(axes) != len(maps)
            or tuple(sorted(axes)) != axes
            or len(set(axes)) != len(axes)
            or any(
                type(axis) is not int or not 0 <= axis < len(declared.indices)
                for axis in axes
            )
        ):
            raise ValueError(
                "runtime_indexed_scatter_add axes must be unique, sorted target axes"
            )
        if len(source.spec.indices) != 1 + len(declared.indices) - len(axes):
            raise ValueError(
                "runtime_indexed_scatter_add source rank is inconsistent with target axes"
            )
        domain = source.spec.indices[0]
        if any(
            mapping.spec.dtype != "int64"
            or len(mapping.spec.indices) != 1
            or mapping.spec.indices[0].domain != domain.domain
            for mapping in maps
        ):
            raise ValueError(
                "runtime_indexed_scatter_add maps must be rank-one int64 controls on the source domain"
            )
        remaining = tuple(
            index for axis, index in enumerate(declared.indices) if axis not in axes
        )
        if tuple(index.domain for index in source.spec.indices[1:]) != tuple(
            index.domain for index in remaining
        ):
            raise ValueError(
                "runtime_indexed_scatter_add must preserve unselected target axes"
            )
        return TensorSpec(
            declared.indices,
            dtype=source.spec.dtype,
            representation=source.spec.representation,
            role="intermediate",
            differentiable=source.spec.differentiable,
        )
    if op in ("runtime_cartesian_select", "runtime_cartesian_scatter_add"):
        if len(inputs) < 2:
            raise ValueError(f"{op} requires a source and runtime maps")
        source, maps = inputs[0], inputs[1:]
        axes = tuple(a["axes"])
        rank = len(source.spec.indices)
        if source.spec.dtype not in ("float32", "float64"):
            raise ValueError(f"{op} source must be floating point")
        if (
            len(declared.indices) != rank
            or len(axes) != len(maps)
            or any(type(axis) is not int or not 0 <= axis < rank for axis in axes)
            or tuple(sorted(set(axes))) != axes
        ):
            raise ValueError(f"{op} requires unique sorted axes and preserved rank")
        local = declared if op == "runtime_cartesian_select" else source.spec
        for axis, mapping in zip(axes, maps, strict=True):
            if (
                mapping.spec.dtype != "int64"
                or len(mapping.spec.indices) != 1
                or mapping.spec.indices[0].domain != local.indices[axis].domain
            ):
                raise ValueError(
                    f"{op} maps must be rank-one int64 controls on each local axis"
                )
        if any(
            source.spec.indices[axis].domain != declared.indices[axis].domain
            for axis in range(rank)
            if axis not in axes
        ):
            raise ValueError(f"{op} must preserve unselected axes")
        return TensorSpec(
            declared.indices,
            dtype=source.spec.dtype,
            representation=source.spec.representation,
            role="intermediate",
            differentiable=source.spec.differentiable,
        )
    if op in ("runtime_segment_sum", "runtime_segment_broadcast"):
        if len(inputs) != 2:
            raise ValueError(f"{op} requires (value, offsets)")
        source, offsets = inputs
        if source.spec.dtype not in ("float32", "float64"):
            raise ValueError(f"{op} value must be floating point")
        if (
            offsets.spec.dtype != "int64"
            or len(offsets.spec.indices) != 1
            or offsets.spec.representation != "general"
        ):
            raise ValueError(f"{op} offsets must be a rank-one general int64 tensor")
        axis = _axes((a["axis"],), len(source.spec.indices))[0]
        if len(declared.indices) != len(source.spec.indices):
            raise ValueError(f"{op} preserves tensor rank")
        for pos, (src_idx, dst_idx) in enumerate(
            zip(source.spec.indices, declared.indices, strict=True)
        ):
            if pos != axis and src_idx.domain != dst_idx.domain:
                raise ValueError(
                    f"{op} must preserve all axes outside the segment axis"
                )
        seg_extent = (
            declared.indices[axis].extent
            if op == "runtime_segment_sum"
            else source.spec.indices[axis].extent
        )
        if offsets.spec.indices[0].extent != seg_extent + 1:
            raise ValueError(
                f"{op} offsets length ({offsets.spec.indices[0].extent}) must equal segment_count + 1 ({seg_extent + 1})"
            )
        return TensorSpec(
            declared.indices,
            dtype=source.spec.dtype,
            representation=source.spec.representation,
            role="intermediate",
            differentiable=source.spec.differentiable,
        )
    if op == "cubic_spline_1d":
        if len(inputs) != 2:
            raise ValueError("cubic_spline_1d requires (x, coeffs)")
        x_node, coeffs_node = inputs
        if x_node.spec.dtype not in ("float32", "float64"):
            raise ValueError("cubic_spline_1d query x must be floating point")
        if (coeffs_node.spec.dtype, coeffs_node.spec.representation) != (
            x_node.spec.dtype,
            x_node.spec.representation,
        ):
            raise ValueError(
                "cubic_spline_1d coeffs must match query dtype and representation"
            )
        if len(coeffs_node.spec.indices) != 3 or coeffs_node.spec.shape[2] != 4:
            raise ValueError("cubic_spline_1d coeffs must have shape (M, W, 4)")
        if coeffs_node.spec.shape[0] < 1 or coeffs_node.spec.shape[1] < 1:
            raise ValueError("cubic_spline_1d coeffs requires M >= 1 and W >= 1")
        if coeffs_node.spec.differentiable:
            raise ValueError("cubic_spline_1d coeffs table must be non-differentiable")
        inv_step_frac = _fraction(a["inv_step"])
        if inv_step_frac <= 0:
            raise ValueError("cubic_spline_1d inv_step must be strictly positive")
        deriv = a["deriv"]
        if type(deriv) is not int or deriv not in (0, 1, 2, 3):
            raise ValueError("cubic_spline_1d deriv must be an int in {0, 1, 2, 3}")
        ch_idx = coeffs_node.spec.indices[1]
        used_names = {idx.name for idx in x_node.spec.indices}
        if ch_idx.name in used_names:
            suffix = len(x_node.spec.indices)
            cand_name = f"spline_ch_{suffix}"
            while cand_name in used_names:
                suffix += 1
                cand_name = f"spline_ch_{suffix}"
            ch_idx = Index(cand_name, ch_idx.space)
        return TensorSpec(
            (*x_node.spec.indices, ch_idx),
            dtype=x_node.spec.dtype,
            representation=x_node.spec.representation,
            role="intermediate",
            differentiable=x_node.spec.differentiable,
        )
    if op == "grouped_einsum":
        if len(inputs) != 3:
            raise ValueError("grouped_einsum requires (lhs, rhs, offsets)")
        lhs, rhs, offsets = inputs
        if lhs.spec.dtype not in ("float32", "float64") or (
            lhs.spec.dtype,
            lhs.spec.representation,
        ) != (rhs.spec.dtype, rhs.spec.representation):
            raise ValueError(
                "grouped_einsum lhs and rhs must share a real floating dtype and representation"
            )
        if (
            offsets.spec.dtype != "int64"
            or len(offsets.spec.indices) != 1
            or offsets.spec.representation != "general"
        ):
            raise ValueError(
                "grouped_einsum offsets must be a rank-one general int64 tensor"
            )
        if len(lhs.spec.indices) < 1 or len(rhs.spec.indices) < 1:
            raise ValueError(
                "grouped_einsum operands must include a leading ragged axis"
            )
        if lhs.spec.indices[0].domain != rhs.spec.indices[0].domain:
            raise ValueError(
                "grouped_einsum operands must share the leading ragged axis"
            )
        if len(declared.indices) < 1:
            raise ValueError("grouped_einsum output requires a leading group axis")
        group_index = declared.indices[0]
        if offsets.spec.indices[0].extent != group_index.extent + 1:
            raise ValueError(
                f"grouped_einsum offsets length ({offsets.spec.indices[0].extent}) must equal group_count + 1 ({group_index.extent + 1})"
            )
        labels = tuple(tuple(row) for row in a["labels"])
        output = tuple(a["output"])
        if len(labels) != 2:
            raise ValueError(
                "grouped_einsum requires exactly two per-element label tuples"
            )
        if (
            len(labels[0]) != len(lhs.spec.indices) - 1
            or len(labels[1]) != len(rhs.spec.indices) - 1
        ):
            raise ValueError(
                "grouped_einsum label ranks must match trailing operand axes"
            )
        domains: dict[int, Index] = {}
        for operand, op_labels in (
            (lhs, labels[0]),
            (rhs, labels[1]),
        ):
            for label, index in zip(op_labels, operand.spec.indices[1:], strict=True):
                prev = domains.get(label)
                if prev is not None and prev.domain != index.domain:
                    raise ValueError(
                        "grouped_einsum shared labels must share identical domains"
                    )
                domains[label] = index
        if len(output) != len(declared.indices) - 1:
            raise ValueError(
                "grouped_einsum output labels must match trailing output axes"
            )
        for label, index in zip(output, declared.indices[1:], strict=True):
            if label not in domains or domains[label].domain != index.domain:
                raise ValueError(
                    "grouped_einsum output axis does not match input domain"
                )
        _fraction(a["coefficient"])
        return TensorSpec(
            declared.indices,
            dtype=lhs.spec.dtype,
            representation=lhs.spec.representation,
            role="intermediate",
            differentiable=lhs.spec.differentiable or rhs.spec.differentiable,
        )
    base = _common(inputs)
    if op == "concat":
        if len(inputs) > MAX_CONCAT_INPUTS:
            raise ValueError(f"concat supports at most {MAX_CONCAT_INPUTS} operands")
        if not _generic_spec(declared) or any(
            not _generic_spec(node.spec) for node in inputs
        ):
            raise ValueError("concat supports only generic arrays")
        axis = _axes((a["axis"],), len(base.indices))[0]
        domains = tuple(index.domain for index in base.indices)
        if any(
            len(spec.indices) != len(domains)
            or any(
                index.domain != domains[position]
                for position, index in enumerate(spec.indices)
                if position != axis
            )
            for spec in (declared, *(node.spec for node in inputs))
        ):
            raise ValueError("concat requires matching domains outside its axis")
        result_axis = declared.indices[axis]
        extent = sum(node.spec.shape[axis] for node in inputs)
        if (
            result_axis.extent != extent
            or result_axis.space.size != extent
            or result_axis.start != 0
            or result_axis.selection is not None
        ):
            raise ValueError("concat requires a fresh positional result axis")
        return _result(inputs, indices=declared.indices)
    if base.dtype == "bool" and op not in BOOLEAN_VIEWS:
        raise ValueError(
            "bool TensorIR data cannot enter floating arithmetic or reductions"
        )
    if op in TRANSCENDENTALS:
        if len(inputs) != 1:
            raise ValueError(f"{op} requires exactly one operand")
        if base.dtype in ("complex64", "complex128") and op != "exp":
            raise ValueError(f"{op} is currently restricted to real floating tensors")
        if op == "power":
            _execution_power_exponent(a["exponent"], base.dtype)
        # Nonlinear scalar functions preserve permutation symmetry, not sign.
        return _result(
            inputs, symmetries=tuple(s for s in base.symmetries if s.sign == 1)
        )
    if op in ("add", "multiply", "divide", "scaled_bilinear", "atan2"):
        if base.dtype in ("complex64", "complex128") and op in (
            "scaled_bilinear",
            "atan2",
        ):
            raise ValueError(f"{op} requires real floating tensors")
        if any(
            tuple(i.domain for i in n.spec.indices)
            != tuple(i.domain for i in base.indices)
            for n in inputs
        ):
            raise ValueError("elementwise operands must have identical index domains")
        if op == "add":
            if len(a["coefficients"]) != len(inputs):
                raise ValueError("one exact coefficient is required per add operand")
            for pair in a["coefficients"]:
                _fraction(pair)
            symmetry = set(base.symmetries)
            for n in inputs[1:]:
                symmetry.intersection_update(n.spec.symmetries)
            return _result(inputs, symmetries=tuple(symmetry))
        if op == "scaled_bilinear":
            if len(inputs) != 6:
                raise ValueError("scaled_bilinear requires six operands")
            return _result(inputs)
        if len(inputs) != 2:
            raise ValueError(f"elementwise {op} requires two operands")
        # Products of antisymmetric tensors need not remain antisymmetric.
        return _result(inputs)
    if len(inputs) != 1 and op != "einsum":
        raise ValueError(f"{op} requires exactly one operand")
    if op == "einsum":
        domains = _einsum_domains(inputs, a["labels"], a["output"])
        if tuple(i.domain for i in declared.indices) != tuple(
            domains[name].domain for name in a["output"]
        ):
            raise ValueError(
                "einsum output index domains/order do not match its labels"
            )
        _fraction(a["coefficient"])
        return _result(inputs, indices=declared.indices)
    if op == "transpose":
        order = _axes(a["axes"], len(base.indices), permutation=True)
        inverse = {old: new for new, old in enumerate(order)}
        symmetries = tuple(
            replace(s, permutation=tuple(inverse[s.permutation[i]] for i in order))
            for s in base.symmetries
        )
        return _result(
            inputs, indices=tuple(base.indices[i] for i in order), symmetries=symmetries
        )
    if op == "reshape":
        if base.size != declared.size:
            raise ValueError("reshape must preserve element count")
        return _result(inputs, indices=declared.indices)
    if op == "slice":
        if len(a["ranges"]) != len(base.indices):
            raise ValueError("slice requires one half-open range per axis")
        indices = []
        for index, bounds in zip(base.indices, a["ranges"], strict=True):
            if (
                len(bounds) != 2
                or any(type(i) is not int for i in bounds)
                or not 0 <= bounds[0] <= bounds[1] <= index.extent
            ):
                raise ValueError("slice range is outside its input axis")
            start, stop = bounds
            indices.append(
                replace(index, start=index.start + start, stop=index.start + stop)
                if index.selection is None
                else replace(index, selection=index.selection[start:stop])
            )
        return _result(inputs, indices=indices)
    if op == "gather":
        axis = _axes((a["axis"],), len(base.indices))[0]
        index = base.indices[axis]
        positions = a["positions"]
        if any(type(i) is not int or not 0 <= i < index.extent for i in positions):
            raise ValueError("gather position is outside its input axis")
        indices = list(base.indices)
        indices[axis] = replace(
            index, selection=tuple(index.coordinate(i) for i in positions)
        )
        return _result(inputs, indices=indices)
    if op in ("indexed_gather", "scatter_add", "segment_sum"):
        axis = _axes((a["axis"],), len(base.indices))[0]
        if len(declared.indices) != len(base.indices):
            raise ValueError(f"{op} must preserve tensor rank")
        for position, (source, target) in enumerate(
            zip(base.indices, declared.indices, strict=True)
        ):
            if position != axis and source.domain != target.domain:
                raise ValueError(f"{op} may replace only its mapped axis")
        source = base.indices[axis]
        target = declared.indices[axis]
        if op == "indexed_gather":
            positions = a["positions"]
            if len(positions) != target.extent:
                raise ValueError("indexed_gather map length must match output axis")
            if any(type(i) is not int or not 0 <= i < source.extent for i in positions):
                raise ValueError("indexed_gather position is outside its source axis")
        elif op == "scatter_add":
            positions = a["positions"]
            if len(positions) != source.extent:
                raise ValueError("scatter_add map length must match input axis")
            if any(type(i) is not int or not 0 <= i < target.extent for i in positions):
                raise ValueError("scatter_add position is outside its target axis")
        else:
            offsets = a["offsets"]
            if (
                len(offsets) != target.extent + 1
                or any(type(i) is not int for i in offsets)
                or not offsets
                or offsets[0] != 0
                or offsets[-1] != source.extent
                or any(left > right for left, right in pairwise(offsets))
            ):
                raise ValueError(
                    "segment_sum offsets must be monotone [0, input_extent] "
                    "with one boundary per output segment"
                )
        return _result(inputs, indices=declared.indices)
    if op == "reduce":
        axes = _axes(a["axes"], len(base.indices))
        if axes != tuple(sorted(axes)):
            raise ValueError("reduction axes must be in canonical order")
        return _result(
            inputs,
            indices=tuple(
                index for i, index in enumerate(base.indices) if i not in axes
            ),
        )
    if op == "broadcast":
        axes = _axes(a["axes"], len(declared.indices))
        if len(axes) != len(base.indices):
            raise ValueError("broadcast maps every input axis to one output axis")
        for source, axis in zip(base.indices, axes, strict=True):
            target = declared.indices[axis]
            if source.domain != target.domain:
                raise ValueError(
                    "broadcast must preserve existing domains; insert new axes explicitly"
                )
        return _result(inputs, indices=declared.indices)
    raise ValueError(f"unsupported tensor primitive: {op}")


_ATTRS = {
    "input": {"name"},
    "constant": {"values"},
    "add": {"coefficients"},
    "multiply": set(),
    "divide": set(),
    "scaled_bilinear": set(),
    "exp": set(),
    "log": set(),
    "sqrt": set(),
    "sin": set(),
    "cos": set(),
    "tanh": set(),
    "atan2": set(),
    "power": {"exponent"},
    "einsum": {"labels", "output", "coefficient"},
    "transpose": {"axes"},
    "reshape": set(),
    "slice": {"ranges"},
    "concat": {"axis"},
    "gather": {"axis", "positions"},
    "indexed_gather": {"axis", "positions"},
    "scatter_add": {"axis", "positions"},
    "segment_sum": {"axis", "offsets"},
    "runtime_segment_sum": {"axis"},
    "runtime_segment_broadcast": {"axis"},
    "grouped_einsum": {"labels", "output", "coefficient"},
    "cubic_spline_1d": {"lower", "inv_step", "deriv"},
    "runtime_indexed_select": {"axes"},
    "runtime_indexed_scatter_add": {"axes"},
    "runtime_indexed_max": {"axes"},
    "runtime_cartesian_select": {"axes"},
    "runtime_cartesian_scatter_add": {"axes"},
    "reduce": {"axes"},
    "broadcast": {"axes"},
    "cast": {"dtype"},
    "conjugate": set(),
    "real": set(),
    "imag": set(),
    "complex_compose": set(),
    "stop_gradient": set(),
    "where": set(),
    **{op: set() for op in COMPARISONS},
    **{op: set() for op in LOGICAL_OPS},
}


_OPTIONAL_ATTRS = {
    "constant": {"structure"},
}


def _validate(node: Node) -> None:
    if node.op not in _ATTRS:
        raise ValueError(f"unsupported tensor primitive: {node.op}")
    a, spec = node.attrs, node.spec
    required = _ATTRS[node.op]
    allowed = required | _OPTIONAL_ATTRS.get(node.op, set())
    if not (required <= set(a) <= allowed):
        raise ValueError(f"invalid attributes for {node.op}")
    if node.op in ("input", "constant"):
        if node.inputs:
            raise ValueError("input/constant nodes cannot have operands")
        if node.op == "input":
            if not isinstance(a["name"], str) or not a["name"].isidentifier():
                raise ValueError("input name must be an identifier")
            if spec.role not in ("input", "parameter"):
                raise ValueError("input node requires input or parameter role")
        else:
            if spec.role != "constant" or spec.symmetries:
                raise ValueError(
                    "literal constants require constant role and no declared symmetry"
                )
            if len(a["values"]) != spec.size:
                raise ValueError("constant length must match logical shape")
            for value in a["values"]:
                if spec.dtype == "bool":
                    if type(value) is not bool:
                        raise ValueError("bool constants require literal True or False")
                else:
                    _fraction(value)
            if "structure" in a:
                if a["structure"] != "identity":
                    raise ValueError(
                        f"unsupported constant structure: {a['structure']!r}"
                    )
                if (
                    len(spec.indices) != 2
                    or spec.indices[0].domain != spec.indices[1].domain
                    or spec.dtype == "bool"
                ):
                    raise ValueError(
                        "identity constant requires a square numeric 2D spec on one domain"
                    )
                n = spec.shape[0]
                if any(
                    _fraction(a["values"][i * n + j]) != (1 if i == j else 0)
                    for i in range(n)
                    for j in range(n)
                ):
                    raise ValueError(
                        "identity constant values must equal the identity matrix"
                    )
        return
    expected = _infer(node.op, node.inputs, a, spec)
    if spec != expected:
        raise ValueError(f"declared {node.op} result disagrees with inferred type")


def _make(
    op: typing.Any,
    inputs: typing.Any,
    attrs: typing.Any = (),
    *,
    indices: typing.Any = None,
) -> Node:
    inputs = tuple(inputs)
    declared = _result(inputs, indices=indices)
    attrs = dict(attrs)
    spec = _infer(op, inputs, attrs, declared)
    return Node(op, inputs, spec, tuple(attrs.items()))


def input_tensor(name: str, spec: TensorSpec) -> Node:
    """Declare a named immutable external tensor or trainable parameter."""
    return Node("input", (), spec, (("name", name),))


def constant(
    values: typing.Any,
    spec: TensorSpec | None = None,
    *,
    structure: str | None = None,
) -> Node:
    """Define exact scalar or flattened row-major tensor literals.

    Pass ``structure="identity"`` to record explicit identity-matrix intent so
    dynamic-shape lowering preserves diagonal expansion even when the
    representative dimension is 1.
    """
    if spec is None:
        spec = TensorSpec(role="constant")
    if type(values) in (bool, int, str, Fraction):
        values = (values,)
    literals = (
        tuple(values) if spec.dtype == "bool" else tuple(rational(x) for x in values)
    )
    attrs: list[tuple[str, typing.Any]] = [("values", literals)]
    if structure is not None:
        attrs.append(("structure", structure))
    return Node("constant", (), spec, tuple(attrs))


def cast(value: Node, dtype: str) -> Node:
    """Explicit floating/complex precision conversion with round-to-nearest semantics.

    Casts are first-class SSA values. They preserve logical axes, symmetry,
    representation, and differentiability while changing only dtype. No
    arithmetic primitive performs implicit dtype conversion; complex-to-real
    conversion requires explicit ``real_part`` or ``imag_part``.
    """
    if dtype not in ("float32", "float64", "complex64", "complex128"):
        raise ValueError(
            "cast target must be float32, float64, complex64, or complex128"
        )
    spec = replace(value.spec, dtype=dtype, role="intermediate")
    return Node("cast", (value,), spec, (("dtype", dtype),))


def conjugate(value: Node) -> Node:
    """Explicit elementwise complex conjugation on complex64/complex128 tensors."""
    return _make("conjugate", (value,))


def real_part(value: Node) -> Node:
    """Extract the real component of a complex64/complex128 tensor."""
    return _make("real", (value,))


def imag_part(value: Node) -> Node:
    """Extract the imaginary component of a complex64/complex128 tensor."""
    return _make("imag", (value,))


def complex_compose(real: Node, imag: Node) -> Node:
    """Compose two matching-domain real tensors into a complex tensor ``real + 1j * imag``."""
    return _make("complex_compose", (real, imag))


def stop_gradient(value: Node) -> Node:
    """Return value unchanged in forward execution while blocking AD propagation."""
    return _make("stop_gradient", (value,))


def compare(op: str, left: Node, right: Node) -> Node:
    """Compare same-domain real values and produce non-differentiable bool data."""
    if op not in COMPARISONS:
        raise ValueError(f"unsupported TensorIR comparison: {op}")
    return _make(op, (left, right))


def logical_and(left: Node, right: Node) -> Node:
    """Elementwise Boolean conjunction on identical-domain bool tensors."""
    return _make("logical_and", (left, right))


def logical_or(left: Node, right: Node) -> Node:
    """Elementwise Boolean disjunction on identical-domain bool tensors."""
    return _make("logical_or", (left, right))


def logical_not(value: Node) -> Node:
    """Elementwise Boolean negation on a bool tensor."""
    return _make("logical_not", (value,))


def where(condition: Node, left: Node, right: Node) -> Node:
    """Select generic real values using bool data, with explicit casts/broadcasts.

    All operands remain live and finite-checked, including the unselected branch.
    Runtime reference AD and explicit first-order generated AD require a fixed
    external Boolean mask. Native qualification is the materializing FP64 CPU
    owner; default/public generated AD and higher orders remain unsupported.
    """
    inputs = (condition, left, right)
    spec = _infer("where", inputs, {}, left.spec)
    return Node("where", inputs, spec)


def add(*inputs: Node, coefficients: typing.Any = None) -> Node:
    """Ordered rational-scaled sum, with no floating-point reassociation."""
    coefficients = (1,) * len(inputs) if coefficients is None else tuple(coefficients)
    return _make(
        "add", inputs, {"coefficients": tuple(rational(x) for x in coefficients)}
    )


def multiply(left: Node, right: Node) -> Node:
    """Elementwise product; broadcasting must be represented explicitly."""
    return _make("multiply", (left, right))


def divide(left: Node, right: Node) -> Node:
    """Elementwise quotient; a zero denominator is an execution error."""
    return _make("divide", (left, right))


def scaled_bilinear(a: Node, b: Node, c: Node, d: Node, e: Node, f: Node) -> Node:
    """Range-safe (a*b - c*d)/(e*f), without implicit broadcasting.

    The products/difference share one arithmetic boundary. Binary exponent
    scaling and compensated products preserve finite results and cancellation;
    zero denominators and nonfinite final values remain execution errors.
    """
    return _make("scaled_bilinear", (a, b, c, d, e, f))


def exp(value: Node) -> Node:
    """Elementwise natural exponential, with finite input/result checks."""
    return _make("exp", (value,))


def log(value: Node) -> Node:
    """Elementwise natural logarithm, defined only for strictly positive input."""
    return _make("log", (value,))


def sqrt(value: Node) -> Node:
    """Nonnegative square root; zero is legal for values, singular for AD."""
    return _make("sqrt", (value,))


def power(value: Node, exponent: typing.Any) -> Node:
    """Positive-real-base power with a static exact rational exponent.

    Exponents use the same int/Fraction/rational-string spelling as coefficients,
    then round to the operand dtype at execution. Negative and zero bases are
    rejected even for integer/zero exponents. Dynamic/complex exponents are not
    supported. Underflow follows the existing arithmetic contract.
    """
    return _make("power", (value,), {"exponent": rational(exponent)})


def sin(value: Node) -> Node:
    """Elementwise sine, defined on all finite real inputs."""
    return _make("sin", (value,))


def cos(value: Node) -> Node:
    """Elementwise cosine, defined on all finite real inputs."""
    return _make("cos", (value,))


def tanh(value: Node) -> Node:
    """Elementwise hyperbolic tangent, defined on all finite real inputs."""
    return _make("tanh", (value,))


def atan2(y: Node, x: Node) -> Node:
    """Elementwise two-argument arctangent atan2(y, x); derivative singular at (0, 0)."""
    return _make("atan2", (y, x))


def einsum(equation: str, *inputs: Node, coefficient: typing.Any = 1) -> Node:
    """Explicit-output Einstein contraction without ellipses or conjugation.

    Alphabetic single-character labels are notation only. First-occurrence
    normalization makes dummy renaming immaterial to the logical equation.
    Repeated labels within an input take diagonals; omitted labels are summed.
    """
    if not isinstance(equation, str) or equation.count("->") != 1:
        raise ValueError("einsum requires an explicit 'inputs->output' equation")
    lhs, rhs = equation.replace(" ", "").split("->")
    terms = lhs.split(",")
    if any(not c.isascii() or not c.isalpha() for term in (*terms, rhs) for c in term):
        raise ValueError(
            "einsum supports alphabetic labels, without ellipses/conjugation"
        )
    mapping = {c: i for i, c in enumerate(dict.fromkeys("".join(terms)))}
    if any(c not in mapping for c in rhs):
        raise ValueError("einsum output label is absent from the inputs")
    labels = tuple(tuple(mapping[c] for c in term) for term in terms)
    output = tuple(mapping[c] for c in rhs)
    domains = _einsum_domains(inputs, labels, output)
    indices = tuple(replace(domains[mapping[c]], name=c) for c in rhs)
    return _make(
        "einsum",
        inputs,
        {"labels": labels, "output": output, "coefficient": rational(coefficient)},
        indices=indices,
    )


def transpose(value: Node, axes: typing.Any) -> Node:
    """Permute logical axes, carrying declared symmetry through the permutation."""
    return _make("transpose", (value,), {"axes": tuple(axes)})


def reshape(value: Node, indices: tuple[Index, ...]) -> Node:
    """Explicit row-major logical reshape; this is not an orbital transform."""
    return _make("reshape", (value,), indices=indices)


def slice_tensor(value: Node, ranges: typing.Any) -> Node:
    """Take unit-step, nonnegative half-open local ranges, including empties."""
    return _make("slice", (value,), {"ranges": tuple(tuple(r) for r in ranges)})


def gather(value: Node, axis: int, positions: typing.Any) -> Node:
    """Gather local positions, retaining repeated/reordered global coordinates."""
    return _make("gather", (value,), {"axis": axis, "positions": tuple(positions)})


def _mapped_axis(value: Node, axis: int, index: Index) -> tuple[Index, ...]:
    axis = _axes((axis,), len(value.spec.indices))[0]
    if not isinstance(index, Index):
        raise TypeError("mapped tensor axis requires an Index")
    indices = list(value.spec.indices)
    indices[axis] = index
    return tuple(indices)


def concat(inputs: tuple[Node, ...], axis: int, index: Index) -> Node:
    """Join generic values along a statically sized axis without arithmetic."""
    if not inputs:
        raise ValueError("concat requires operands")
    return _make(
        "concat", inputs, {"axis": axis}, indices=_mapped_axis(inputs[0], axis, index)
    )


def concat_ranges(node: Node) -> typing.Iterator[tuple[tuple[int, int], ...]]:
    """Enumerate each operand's half-open slice in the concatenated result."""
    axis = node.attrs["axis"]
    ranges = [(0, extent) for extent in node.spec.shape]
    start = 0
    for child in node.inputs:
        stop = start + child.spec.shape[axis]
        ranges[axis] = (start, stop)
        yield tuple(ranges)
        start = stop


def indexed_gather(
    value: Node, axis: int, positions: typing.Iterable[int], index: Index
) -> Node:
    """Gather through an immutable integer map into a distinct semantic axis."""
    return _make(
        "indexed_gather",
        (value,),
        {"axis": axis, "positions": tuple(positions)},
        indices=_mapped_axis(value, axis, index),
    )


def scatter_add(
    value: Node, axis: int, positions: typing.Iterable[int], index: Index
) -> Node:
    """Transpose of indexed gather; repeated target positions accumulate."""
    return _make(
        "scatter_add",
        (value,),
        {"axis": axis, "positions": tuple(positions)},
        indices=_mapped_axis(value, axis, index),
    )


def segment_sum(
    value: Node, axis: int, offsets: typing.Iterable[int], index: Index
) -> Node:
    """Reduce contiguous half-open segments, including empty segments."""
    return _make(
        "segment_sum",
        (value,),
        {"axis": axis, "offsets": tuple(offsets)},
        indices=_mapped_axis(value, axis, index),
    )


def runtime_segment_sum(value: Node, offsets: Node, axis: int, index: Index) -> Node:
    """Reduce contiguous half-open segments specified by a runtime int64 CSR offsets tensor."""
    indices = _mapped_axis(value, axis, index)
    declared = value.spec.result(indices=indices, symmetries=())
    attrs = {"axis": _axes((axis,), len(value.spec.indices))[0]}
    spec = _infer("runtime_segment_sum", (value, offsets), attrs, declared)
    return Node(
        "runtime_segment_sum", (value, offsets), spec, tuple(sorted(attrs.items()))
    )


def runtime_segment_broadcast(
    value: Node, offsets: Node, axis: int, index: Index
) -> Node:
    """Broadcast segment values onto a ragged axis using runtime int64 CSR offsets.

    Exact algebraic transpose (VJP) of :func:`runtime_segment_sum`: elements
    falling in ``[offsets[g], offsets[g + 1])`` receive ``value[..., g, ...]``
    and elements outside ``[offsets[0], offsets[G])`` are exact zero.
    """
    indices = _mapped_axis(value, axis, index)
    declared = value.spec.result(indices=indices, symmetries=())
    attrs = {"axis": _axes((axis,), len(value.spec.indices))[0]}
    spec = _infer("runtime_segment_broadcast", (value, offsets), attrs, declared)
    return Node(
        "runtime_segment_broadcast",
        (value, offsets),
        spec,
        tuple(sorted(attrs.items())),
    )


def cubic_spline_1d(
    x: Node,
    coeffs: Node,
    lower: typing.Any,
    inv_step: typing.Any,
    *,
    deriv: int = 0,
) -> Node:
    """Evaluate a uniform piecewise-cubic 1D spline (or its 1st/2nd/3rd derivative).

    Parameters
    ----------
    x
        Real floating query tensor of shape ``(*lead)``.
    coeffs
        Static real floating table of shape ``(M, W, 4)`` storing local interval
        polynomial coefficients ``(a0, a1, a2, a3)`` for
        ``P_m(dt) = a0 + dt * (a1 + dt * (a2 + dt * a3))`` with ``dt in [0, 1]``.
    lower
        Exact start coordinate ``x_0`` of interval 0.
    inv_step
        Exact strictly positive inverse grid spacing ``1 / h``.
    deriv
        Derivative order in ``{0, 1, 2, 3}`` with respect to ``x``.
    """
    attrs = {
        "lower": rational(lower),
        "inv_step": rational(inv_step),
        "deriv": int(deriv),
    }
    spec = _infer("cubic_spline_1d", (x, coeffs), attrs, x.spec)
    return Node("cubic_spline_1d", (x, coeffs), spec, tuple(sorted(attrs.items())))


def grouped_einsum(
    equation: str,
    lhs: Node,
    rhs: Node,
    offsets: Node,
    index: Index,
    *,
    coefficient: typing.Any = 1,
) -> Node:
    """Contract two leading-ragged-axis tensors and reduce over variable-size CSR groups.

    For each group ``g`` in ``0 .. index.extent - 1``:
    ``out[g, *out_axes] = coefficient * sum_{e = offsets[g]}^{offsets[g+1]-1} einsum(equation, lhs[e], rhs[e])``.

    ``equation`` specifies the per-element binary contraction on the trailing
    axes (e.g. ``"mk,kn->mn"``, ``"m,n->mn"``, or ``"k,k->"``).
    """
    if not isinstance(index, Index):
        raise TypeError("grouped_einsum requires an explicit group output Index")
    if not isinstance(equation, str) or equation.count("->") != 1:
        raise ValueError(
            "grouped_einsum requires an explicit 'lhs,rhs->output' equation"
        )
    lhs_rhs, out_part = equation.replace(" ", "").split("->")
    terms = lhs_rhs.split(",")
    if len(terms) != 2:
        raise ValueError("grouped_einsum requires exactly two per-element operands")
    if any(
        not c.isascii() or not c.isalpha() for term in (*terms, out_part) for c in term
    ):
        raise ValueError(
            "grouped_einsum supports alphabetic labels without ellipses or conjugation"
        )
    mapping = {c: i for i, c in enumerate(dict.fromkeys("".join(terms)))}
    if any(c not in mapping for c in out_part):
        raise ValueError("grouped_einsum output label is absent from the inputs")
    labels = tuple(tuple(mapping[c] for c in term) for term in terms)
    output = tuple(mapping[c] for c in out_part)
    if (
        len(labels[0]) != len(lhs.spec.indices) - 1
        or len(labels[1]) != len(rhs.spec.indices) - 1
    ):
        raise ValueError("grouped_einsum label ranks must match trailing operand axes")
    domains: dict[int, Index] = {}
    for operand, op_labels in ((lhs, labels[0]), (rhs, labels[1])):
        for label, idx in zip(op_labels, operand.spec.indices[1:], strict=True):
            prev = domains.get(label)
            if prev is not None and prev.domain != idx.domain:
                raise ValueError(
                    "grouped_einsum shared labels must share identical domains"
                )
            domains[label] = idx
    out_indices = (index, *(replace(domains[mapping[c]], name=c) for c in out_part))
    attrs = {
        "labels": labels,
        "output": output,
        "coefficient": rational(coefficient),
    }
    declared = lhs.spec.result(indices=out_indices, symmetries=())
    spec = _infer("grouped_einsum", (lhs, rhs, offsets), attrs, declared)
    return Node(
        "grouped_einsum", (lhs, rhs, offsets), spec, tuple(sorted(attrs.items()))
    )


def runtime_indexed_select(
    value: Node,
    selections: typing.Iterable[tuple[int, Node]],
    index: Index,
) -> Node:
    """Select runtime source coordinates into one explicit leading domain.

    Every map is a rank-one int64 control tensor on the output index and
    supplies one source coordinate per domain element. Selected axes disappear
    from the source; all remaining source axes retain their semantic domains.
    Executors validate every runtime coordinate before reading the source.
    """

    if not isinstance(index, Index):
        raise TypeError("runtime_indexed_select requires an explicit output Index")
    selections = tuple(selections)
    if not selections:
        raise ValueError("runtime_indexed_select requires at least one selected axis")
    axes = tuple(axis for axis, _ in selections)
    maps = tuple(mapping for _, mapping in selections)
    selected = set(axes)
    remaining = tuple(
        source_index
        for axis, source_index in enumerate(value.spec.indices)
        if axis not in selected
    )
    used_names = {item.name for item in remaining}
    leading = index
    if leading.name in used_names:
        suffix = 0
        candidate = f"{leading.name}_selected"
        while candidate in used_names:
            suffix += 1
            candidate = f"{leading.name}_selected_{suffix}"
        leading = replace(leading, name=candidate)
    indices = (leading,) + remaining
    declared = value.spec.result(indices=indices, symmetries=())
    spec = _infer(
        "runtime_indexed_select",
        (value, *maps),
        {"axes": axes},
        declared,
    )
    return Node(
        "runtime_indexed_select",
        (value, *maps),
        spec,
        (("axes", axes),),
    )


def runtime_indexed_scatter_add(
    value: Node,
    selections: typing.Iterable[tuple[int, Node]],
    indices: tuple[Index, ...],
) -> Node:
    """Accumulate one runtime-domain source into selected target coordinates.

    This is the exact transpose of :func:`runtime_indexed_select`: the leading
    source axis is the runtime domain, selected target axes are supplied by
    rank-one int64 maps, and repeated coordinates accumulate rather than
    overwrite.
    """

    selections = tuple(selections)
    if not selections:
        raise ValueError(
            "runtime_indexed_scatter_add requires at least one selected axis"
        )
    axes = tuple(axis for axis, _ in selections)
    maps = tuple(mapping for _, mapping in selections)
    indices = tuple(indices)
    declared = value.spec.result(indices=indices, symmetries=())
    spec = _infer(
        "runtime_indexed_scatter_add",
        (value, *maps),
        {"axes": axes},
        declared,
    )
    return Node(
        "runtime_indexed_scatter_add",
        (value, *maps),
        spec,
        (("axes", axes),),
    )


def runtime_indexed_max(
    init: Node,
    value: Node,
    selections: typing.Iterable[tuple[int, Node]],
) -> Node:
    """Elementwise scatter-max of source values into an initial target tensor."""
    selections = tuple(selections)
    if not selections:
        raise ValueError("runtime_indexed_max requires at least one axis")
    axes = tuple(axis for axis, _ in selections)
    maps = tuple(mapping for _, mapping in selections)
    spec = _infer(
        "runtime_indexed_max",
        (init, value, *maps),
        {"axes": axes},
        init.spec.result(differentiable=False),
    )
    return Node(
        "runtime_indexed_max",
        (init, value, *maps),
        spec,
        (("axes", axes),),
    )


def runtime_cartesian_select(
    value: Node, selections: typing.Iterable[tuple[int, Node, Index]]
) -> Node:
    """Select independent axes without expanding their Cartesian index maps.

    Unlike runtime_indexed_select's zipped coordinate domain, each selected
    axis retains its own local dimension. D[I,I] therefore shares one O(|I|)
    int64 control vector and materializes only the |I| by |I| result. Repeated
    coordinates are legal and the exact adjoint accumulates their multiplicity.
    """
    selections = tuple(selections)
    if not selections:
        raise ValueError("runtime_cartesian_select requires at least one axis")
    indices = list(value.spec.indices)
    for axis, _, index in selections:
        selected_axis = _axes((axis,), len(indices))[0]
        if not isinstance(index, Index):
            raise TypeError("Cartesian selection requires explicit local Index axes")
        indices[selected_axis] = index
    axes = tuple(axis for axis, _, _ in selections)
    operands = (value, *(mapping for _, mapping, _ in selections))
    declared = value.spec.result(indices=indices, symmetries=())
    spec = _infer("runtime_cartesian_select", operands, {"axes": axes}, declared)
    return Node("runtime_cartesian_select", operands, spec, (("axes", axes),))


def runtime_cartesian_scatter_add(
    value: Node,
    selections: typing.Iterable[tuple[int, Node]],
    indices: tuple[Index, ...],
) -> Node:
    """Transpose independent-axis selection into an explicit target domain."""
    selections = tuple(selections)
    if not selections:
        raise ValueError("runtime_cartesian_scatter_add requires at least one axis")
    axes = tuple(axis for axis, _ in selections)
    operands = (value, *(mapping for _, mapping in selections))
    declared = value.spec.result(indices=tuple(indices), symmetries=())
    spec = _infer("runtime_cartesian_scatter_add", operands, {"axes": axes}, declared)
    return Node("runtime_cartesian_scatter_add", operands, spec, (("axes", axes),))


def reduce_sum(value: Node, axes: typing.Any) -> Node:
    """Sum specified axes; reducing every axis produces a rank-zero scalar."""
    axes = _axes(axes, len(value.spec.indices))
    return _make("reduce", (value,), {"axes": tuple(sorted(axes))})


def broadcast(value: Node, indices: tuple[Index, ...], axes: typing.Any) -> Node:
    """Insert new axes with an explicit input-to-output axis map.

    Existing axes retain their populations/ranges. To expand a selected
    singleton across a different population, first reduce away that axis;
    equal numerical extents cannot authorize an orbital relabeling.
    """
    return _make("broadcast", (value,), {"axes": tuple(axes)}, indices=indices)
