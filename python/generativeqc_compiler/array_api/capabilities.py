"""Declared issue-#633 frontend subset; unsupported behavior fails closed."""

from __future__ import annotations

from .interop import DLPACK_INTEROP_VERSION

FRONTEND_VERSION = 1

## The 2025.12 standard is a comparison target, not an implementation claim.
# Group definitions own the bounded preview inventory and its matrix together.
_OPERATION_GROUPS: dict[str, tuple[str, ...]] = {
    "real-selection": ("where",),
    "real-elementwise": (
        "clip",
        "minimum",
        "maximum",
        "add",
        "subtract",
        "multiply",
        "divide",
        "negative",
        "positive",
        "pow",
        "exp",
        "log",
        "sqrt",
        "sin",
        "cos",
        "tanh",
        "atan2",
        "square",
        "reciprocal",
    ),
    "real-comparison": (
        "equal",
        "not_equal",
        "greater",
        "greater_equal",
        "less",
        "less_equal",
    ),
    "boolean-logic": (
        "logical_and",
        "logical_or",
        "logical_not",
    ),
    "array-creation": (
        "zeros",
        "ones",
        "full",
        "zeros_like",
        "ones_like",
        "full_like",
    ),
    "dtype-conversion": ("astype",),
    "real-reduction": (
        "sum",
        "mean",
        "var",
        "prod",
        "max",
        "min",
    ),
    "shape-transform": (
        "concat",
        "stack",
        "reshape_explicit_indices",
        "permute_dims",
        "reshape",
        "broadcast_to",
        "broadcast_shapes",
        "broadcast_arrays",
        "expand_dims",
        "squeeze",
        "moveaxis",
        "flip",
        "roll",
        "repeat",
        "tile",
        "broadcast_to_explicit_indices",
        "matrix_transpose",
    ),
    "static-indexing": (
        "slice",
        "take",
        "slice_static",
        "take_static",
    ),
    "tensor-algebra": (
        "matmul",
        "tensordot",
        "vecdot",
        "einsum_extension",
    ),
    "linalg-extension": (
        "linalg.diagonal",
        "linalg.matmul",
        "linalg.matrix_transpose",
        "linalg.outer",
        "linalg.tensordot",
        "linalg.trace",
        "linalg.vecdot",
    ),
}

# Keep the public export statically resolvable by the API contract checker.
# test_array_api_coverage_matrix verifies this literal against _OPERATION_GROUPS.
SUPPORTED_FUNCTIONS = frozenset(
    {
        "clip",
        "minimum",
        "maximum",
        "where",
        "add",
        "equal",
        "not_equal",
        "greater",
        "greater_equal",
        "less",
        "less_equal",
        "logical_and",
        "logical_or",
        "logical_not",
        "astype",
        "zeros",
        "ones",
        "full",
        "zeros_like",
        "ones_like",
        "full_like",
        "subtract",
        "multiply",
        "divide",
        "negative",
        "positive",
        "pow",
        "exp",
        "log",
        "sqrt",
        "sin",
        "cos",
        "tanh",
        "atan2",
        "square",
        "reciprocal",
        "sum",
        "mean",
        "var",
        "prod",
        "max",
        "min",
        "concat",
        "stack",
        "reshape_explicit_indices",
        "permute_dims",
        "reshape",
        "broadcast_to",
        "broadcast_shapes",
        "broadcast_arrays",
        "expand_dims",
        "squeeze",
        "moveaxis",
        "flip",
        "roll",
        "repeat",
        "tile",
        "slice",
        "take",
        "broadcast_to_explicit_indices",
        "slice_static",
        "take_static",
        "matmul",
        "tensordot",
        "vecdot",
        "matrix_transpose",
        "einsum_extension",
        "linalg.diagonal",
        "linalg.matmul",
        "linalg.matrix_transpose",
        "linalg.outer",
        "linalg.tensordot",
        "linalg.trace",
        "linalg.vecdot",
    }
)

_OPERATION_DTYPES: dict[str, str] = {
    "real-selection": "bool condition; float32|float64 branches",
    "real-elementwise": "float32|float64",
    "real-comparison": "float32|float64 -> bool",
    "boolean-logic": "bool -> bool",
    "array-creation": "bool|float32|float64 (operation-specific admission)",
    "dtype-conversion": "float32|float64",
    "real-reduction": "float32|float64",
    "shape-transform": "bool|float32|float64 (generic-array restrictions)",
    "static-indexing": "bool|float32|float64 (generic-array restrictions)",
    "tensor-algebra": "float32|float64",
    "linalg-extension": "float32|float64",
}

_AD_STATUS: dict[str, str] = {
    "real-selection": "fixed-external-mask-reference-AD; explicit-comparison-selector-opt-in; generated-fp64-first-order-opt-in",
    "real-elementwise": "TensorIR-rule-if-explicitly-differentiable",
    "real-comparison": "non-differentiable",
    "boolean-logic": "non-differentiable",
    "array-creation": "constant-no-input-adjoint",
    "dtype-conversion": "TensorIR-rule-if-explicitly-differentiable",
    "real-reduction": "TensorIR-rule-if-explicitly-differentiable",
    "shape-transform": "operation-dependent-TensorIR-rule",
    "static-indexing": "operation-dependent-TensorIR-rule",
    "tensor-algebra": "TensorIR-rule-if-explicitly-differentiable",
    "linalg-extension": "TensorIR-rule-if-explicitly-differentiable",
}

# Only reviewed keyword constraints are enumerated; empty means not audited.
_AUDITED_KEYWORDS: dict[str, dict[str, str]] = {
    "concat": {
        "axis": "static-signed-int|None; None-flattens-in-C-order",
        "arrays": "static-list|tuple; 1..64 generic arrays; matching non-joined dimensions",
        "capture": "bool-only or finite-real-float-promotion; no-mixed-bool-and-real",
    },
    "stack": {
        "axis": "static-signed-int; within-output-rank",
        "arrays": "static-list|tuple; 1..64 same-shaped generic arrays",
        "capture": "bool-only or finite-real-float-promotion; no-mixed-bool-and-real",
    },
    "var": {
        "axis": "static-int|tuple|None; signed; unique; empty-tuple-zero",
        "keepdims": "bool; generic-arrays-only",
        "correction": "finite-static-int|float; nonempty-reduction; positive-divisor; finite-nonzero-coefficient",
        "capture": "finite-generic-real-only; centered-two-pass; all-intermediates-finite; static-graph-budget",
    },
    "prod": {
        "axis": "static-int|tuple|None; signed; unique; empty-tuple-identity",
        "keepdims": "bool; generic-arrays-only",
        "dtype": "None|float32|float64; explicit-generic-cast-before-reduction; bounded-target-buffer",
        "capture": "finite-generic-real-only; empty-product-one; static-graph-budget",
    },
    **{
        name: {
            "axis": "static-int|tuple|None; signed; unique; empty-tuple-identity",
            "keepdims": "bool; generic-arrays-only",
            "capture": "finite-generic-real-only; empty-reduction-error; earliest-C-order-tie; static-graph-budget",
        }
        for name in ("max", "min")
    },
    **{
        name: {
            "capture": "finite-generic-real-only; at-least-one-array; first-operand-selected-on-ties",
            "operands": "broadcast-arrays; float32/float64-promotion; weak-exact-static-scalars",
        }
        for name in ("minimum", "maximum")
    },
    "clip": {
        "min": "None|finite-static-scalar|same-dtype-generic-broadcast-array",
        "max": "None|finite-static-scalar|same-dtype-generic-broadcast-array",
        "capture": "finite-only; lower-then-upper; current-value-selected-on-ties",
    },
    "sum": {
        "axis": "static-int|tuple|None",
        "keepdims": "generic-arrays-only",
        "dtype": "None|float32|float64; explicit-generic-cast-before-reduction; bounded-target-buffer",
    },
    "mean": {
        "axis": "static-int|tuple|None",
        "keepdims": "generic-arrays-only",
    },
    "reshape": {
        "shape": "static; at most one -1",
    },
    "expand_dims": {
        "axis": "static-int|tuple",
    },
    "flip": {
        "axis": "static-int|tuple|None",
        "capture": "gather extent <= 65536",
    },
    "roll": {
        "shift": "static-int|tuple; broadcast with axis; repeated axes accumulate",
        "axis": "static-int|tuple|None; None flattens in row-major order",
        "capture": "generic-only; total nonidentity gather positions <= 65536",
    },
    "repeat": {
        "repeats": "static nonnegative Python integer; per-element counts unsupported",
        "axis": "static signed integer or None; None flattens in row-major order",
        "capture": "generic-only; reshape/broadcast; backend resource budgets retained",
    },
    "tile": {
        "repetitions": "static nonnegative Python-integer tuple; leading ones pad shape/counts",
        "capture": "generic-only; reshape/broadcast; backend resource budgets retained",
    },
    "astype": {
        "dtype": "real float32/float64 only; bool identity unsupported",
        "copy": "eager-copy-policy",
        "device": "None-only",
    },
    "full": {
        "dtype": "bool|float32|float64; unsupported integer default",
        "device": "None-only",
    },
    "take": {
        "indices": "static nonnegative in-bounds tuple",
        "axis": "static",
    },
    "slice": {
        "ranges": "static in-bounds half-open",
    },
    "tensordot": {
        "axes": "static-int|pair-of-axis-sequences; equal contracted extents",
        "capture": "generic-real-only; at most 52 distinct labels",
    },
    "vecdot": {
        "axis": "static-int; equal contracted extents; broadcast remaining axes",
        "capture": "generic-real-only; rank <= 52",
    },
    "einsum_extension": {
        "equation": "explicit-output; no ellipsis",
    },
    "linalg.diagonal": {
        "offset": "static signed Python integer; scientific arrays require zero",
        "capture": "rank 2..52; position count <= 65536; scientific domains must match",
    },
    "linalg.trace": {
        "offset": "static signed Python integer; scientific arrays require zero",
        "dtype": "None|float32|float64; explicit dtype only on generic arrays",
        "capture": "rank 2..52; generic position count <= 65536; scientific domains must match",
    },
    "linalg.outer": {"capture": "two rank-one real inputs; generic real promotion"},
}

# Retain the existing capability IDs while identifying their callable endpoints.
_OPERATION_FUNCTIONS: dict[str, str] = {
    "reshape_explicit_indices": "reshape",
    "broadcast_to_explicit_indices": "broadcast_to",
    "slice_static": "slice",
    "take_static": "take",
    "einsum_extension": "einsum",
}

_OPERATION_OVERRIDES: dict[str, dict[str, str]] = {
    "var": {
        "ad": "centered-polynomial-first-order; rounding-not-classical-derivative",
        "dtype_backend": "reference-f32-f64; opt-in-cpu-f64-input-output-only; public-cuda-rejected",
    },
    "sum": {
        "dtype_backend": "reference-f32-f64; opt-in-cpu-f64-input-output-only; explicit-dtype-cuda-rejected",
        "dtype_ad": "canonical-cast-first-order-convention; rounding-not-classical-derivative",
    },
    "prod": {
        "ad": "polynomial-multiply-first-order; zero-safe; no-selector-opt-in",
        "dtype_backend": "reference-f32-f64; opt-in-cpu-f64-input-output-only; public-cuda-rejected",
        "dtype_ad": "canonical-cast-first-order-convention; rounding-not-classical-derivative",
    },
    **{
        name: {
            "ad": "comparison-selector-opt-in; selected-branch-only; nondifferentiable-at-ties",
        }
        for name in ("minimum", "maximum", "min", "max")
    },
    "clip": {
        "ad": "comparison-selector-opt-in; selected-branch-only; nondifferentiable-at-ties",
    },
    "reshape_explicit_indices": {"eager": "unsupported-symbolic-metadata-only"},
    "broadcast_to_explicit_indices": {"eager": "unsupported-symbolic-metadata-only"},
    "broadcast_shapes": {
        "dtypes": "not-applicable-static-shape-tuples",
        "device": "not-applicable-static-shape-tuples",
        "eager": "python-static-shape",
        "capture": "python-static-shape",
        "ad": "not-applicable-static-shape-tuples",
    },
}

# Reviewed frontend lowerings, not an intersection of frontend/primitive names:
# e.g. subtract/negative lower to add, mean to reduce/add, and matmul to einsum.
# Keep this allowlist explicit so new reference operations fail closed. Source
# emission tests check every entry against tensor.cpu without importing that
# backend here (which would introduce a compiler-package import cycle).
_NATIVE_CPU_OPERATIONS = frozenset(
    {
        "where",
        "add",
        "equal",
        "not_equal",
        "greater",
        "greater_equal",
        "less",
        "less_equal",
        "logical_and",
        "logical_or",
        "logical_not",
        "subtract",
        "multiply",
        "divide",
        "negative",
        "positive",
        "pow",
        "exp",
        "log",
        "sqrt",
        "sin",
        "cos",
        "tanh",
        "atan2",
        "square",
        "reciprocal",
        "zeros",
        "ones",
        "full",
        "zeros_like",
        "ones_like",
        "full_like",
        "sum",
        "mean",
        "concat",
        "stack",
        "reshape_explicit_indices",
        "permute_dims",
        "reshape",
        "broadcast_to",
        "broadcast_arrays",
        "expand_dims",
        "squeeze",
        "moveaxis",
        "flip",
        "roll",
        "repeat",
        "tile",
        "broadcast_to_explicit_indices",
        "matrix_transpose",
        "slice",
        "take",
        "slice_static",
        "take_static",
        "matmul",
        "tensordot",
        "vecdot",
        "einsum_extension",
        "linalg.diagonal",
        "linalg.matmul",
        "linalg.matrix_transpose",
        "linalg.outer",
        "linalg.tensordot",
        "linalg.trace",
        "linalg.vecdot",
    }
)

_NATIVE_CPU_BOOLEAN_OPERATIONS = (
    frozenset(
        _OPERATION_GROUPS["array-creation"]
        + _OPERATION_GROUPS["shape-transform"]
        + _OPERATION_GROUPS["static-indexing"]
    )
    & _NATIVE_CPU_OPERATIONS
)

_NATIVE_CPU_NOTES: dict[str, str] = {
    "where": "one-byte-bool-condition; finite-generic-float64-branches; eager-all-live-operands; generated-fixed-mask-AD-opt-in",
    **{
        name: "finite-float64-operands; one-byte-bool-result; non-differentiable"
        for name in _OPERATION_GROUPS["real-comparison"]
    },
    "astype": (
        "dtype-conversion-unsupported; float64-identity-only-after-cast-elision"
    ),
    "broadcast_shapes": "python-static-shape; no-native-operation",
    "broadcast_arrays": "unpack-tuple-into-array-or-mapping-trace-outputs",
    "concat": "disjoint-materialized-copies; no-dtype-conversion; float64-first-order-AD",
    "stack": "reshape-then-concat; no-dtype-conversion; float64-first-order-AD",
    "pow": "static-exact-scalar-exponent; strictly-positive-base",
    "log": "strictly-positive-input",
    "sqrt": "nonnegative-input",
    "divide": "nonzero-denominator",
    "reciprocal": "nonzero-input; generic-arrays-only",
}

_NATIVE_CUDA_QUALIFIED = frozenset(
    {"concat", "stack", "linalg.diagonal", "linalg.outer", "linalg.trace"}
)


def _operation_matrix() -> dict[str, dict[str, object]]:
    """Separate reference admission from bounded native lowering qualification."""
    return {
        name: {
            "function": _OPERATION_FUNCTIONS.get(name, name),
            "category": category,
            "dtypes": _OPERATION_DTYPES[category],
            "device": "device-none-cpu-reference",
            "eager": "numpy-reference",
            "capture": "tensorir",
            "ad": _AD_STATUS[category],
            "native_cpu": name in _NATIVE_CPU_OPERATIONS,
            "native_cpu_dtypes": (
                ("bool",)
                if category == "boolean-logic" and name in _NATIVE_CPU_OPERATIONS
                else ("bool", "float64")
                if name in _NATIVE_CPU_BOOLEAN_OPERATIONS
                else ("float64",)
                if name in _NATIVE_CPU_OPERATIONS
                else ()
            ),
            "native_cpu_notes": _NATIVE_CPU_NOTES.get(
                name,
                "subject-to-native_cpu_requires"
                if name in _NATIVE_CPU_OPERATIONS
                else "not-qualified",
            ),
            "native_cuda": name in _NATIVE_CUDA_QUALIFIED,
            "native_cuda_dtypes": (
                ("float32", "float64") if name in _NATIVE_CUDA_QUALIFIED else ()
            ),
            "native_cuda_notes": (
                "finite-fp32-fp64; admitted-keywords-only; first-order-AD; host-io"
                if name in _NATIVE_CUDA_QUALIFIED
                else "not-individually-qualified-by-this-matrix"
            ),
            "audited_keywords": dict(_AUDITED_KEYWORDS.get(name, {})),
            **_OPERATION_OVERRIDES.get(name, {}),
        }
        for category, names in _OPERATION_GROUPS.items()
        for name in names
    }


def capabilities() -> dict[str, object]:
    """Return a detached capability description for diagnostics/tests."""
    return {
        "frontend_version": FRONTEND_VERSION,
        "surface": "array-api-shaped-internal-preview",
        "array_api_version": None,
        "target_standard_for_gap_analysis": "2025.12",
        "operation_matrix_schema": "generativeqc.array-api-operation-coverage.v1",
        "operation_matrix_scope": "compiler-preview-inventory-excludes-public-helpers",
        "operation_matrix": _operation_matrix(),
        "native_cpu_scope": "bounded-tensorir-subset-not-array-api-conformance",
        "native_cpu_requires": (
            "all-live-nodes-float64-or-typed-bool",
            "all-live-primitives-supported-by-CPU_PRIMITIVES",
            "frontend-operation-and-keyword-constraints",
            "finite-runtime-values-and-operation-domains",
            "static-shapes-within-byte-work-node-budgets",
        ),
        "array_namespace_protocol": False,
        "implicit_broadcast": "generic-arrays",
        "reshape_requires_explicit_indices": "scientific-arrays-only",
        "broadcast_requires_explicit_indices_and_axes": "scientific-arrays-only",
        "generic_indexing": "integers-slices-newaxis-ellipsis-static",
        "generic_shape_manipulation": "static-reshape-transpose-gather",
        "permute_negative_axes": True,
        "flip_gather_axis_budget": 65536,
        "generic_slice_steps": "static-nonzero",
        "scientific_indexing": "rank-preserving-static-slices",
        "scientific_slice_ranges": "static-half-open-unit-step",
        "take_indices": "static-int-tuple",
        "dtype_promotion": "generic-float32-float64-explicit-cast",
        "scientific_dtype_promotion": False,
        "dtype_helpers": "bool-identity-or-real-float32-float64; finfo-real-only",
        "boolean_data": "typed-input-constant-comparison-reference-and-bounded-native-cpu",
        "comparison_inputs": "finite-real-float32-float64-only",
        "where_reference_scope": "finite-generic-real; eager-all-live-operands; explicit-broadcast-and-cast; external-mask-runtime-reference-AD; generated-fixed-mask-fp64-opt-in",
        "where_native_scope": "materializing-cpu-forward-and-opt-in-generated-fixed-mask-AD; one-byte-bool-condition; finite-generic-float64-branches; eager-all-live-operands",
        "boolean_native_lowering": True,
        "boolean_native_scope": "materializing-cpu-only; finite-float64-comparisons-and-typed-views-and-where; Boolean-data-nondifferentiable",
        "astype_devices": "device-none-only-cpu-reference",
        "uniform_creation": "typed-bool-or-exact-real-scalar-tensorir-broadcast",
        "creation_devices": "device-none-only-cpu-reference",
        "full_integer_default": "requires-unsupported-integer-dtype",
        "scientific_like_creation": False,
        "generic_reduction_keepdims": True,
        "scientific_reduction_keepdims": False,
        "empty_mean": "unsupported-nonfinite",
        "dynamic_shapes": False,
        "python_control_flow": False,
        "functions": tuple(sorted(SUPPORTED_FUNCTIONS)),
        "dlpack_interop": {
            "version": DLPACK_INTEROP_VERSION,
            "import": "same-device-zero-copy",
            "device_transfer": False,
            "stream_handoff": "consumer-owned-protocol",
            "raw_capsule_ownership": "not-retained",
        },
        "tensorir_metadata": (
            "index_spaces",
            "representation",
            "symmetry",
            "exact_coefficients",
            "role",
            "differentiability",
        ),
    }
