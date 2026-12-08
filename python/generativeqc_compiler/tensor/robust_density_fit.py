"""Bilinear robust operator contraction for density-fitted orbital-pair tiles."""

from __future__ import annotations

from .ad_program import transpose_program
from .ir import Node, add, einsum, input_tensor
from .program import Program
from .runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)
from .types import Index, IndexSpace, TensorSpec


def robust_fitted_operator(
    fit_left: Node, raw_left: Node, fit_right: Node, raw_right: Node, metric: Node
) -> Node:
    """Robust non-Coulomb integral for two Coulomb-fitted density tiles.

    Evaluates ``D_L^T (R_R - M D_R) + R_L^T D_R`` in Dunlap's robust fitting
    form so first-order density-fitting errors cancel quadratically.
    """
    residual = add(
        raw_right, einsum("ab,br->ar", metric, fit_right), coefficients=(1, -1)
    )
    return add(
        einsum("al,ar->lr", fit_left, residual),
        einsum("bl,br->lr", raw_left, fit_right),
    )


def build_robust_df_pair_program(n_aux: int, n_rows: int, n_cols: int) -> Program:
    """Build a standalone Dunlap robust DF pair-matrix TensorIR program.

    Evaluates ``M[l, r] = fit_left^T (raw_right - metric @ fit_right) + raw_left^T fit_right``
    for arbitrary auxiliary, row, and column extents.
    """
    if any(type(d) is not int or d <= 0 for d in (n_aux, n_rows, n_cols)):
        raise ValueError("n_aux, n_rows, and n_cols must be positive integers")
    aux_sp = IndexSpace("df_aux", "auxiliary", n_aux)
    row_sp = IndexSpace("df_rows", "orbital", n_rows)
    col_sp = IndexSpace("df_cols", "orbital", n_cols)
    a, b = Index("a", aux_sp), Index("b", aux_sp)
    l_idx = Index("l", row_sp)
    r_idx = Index("r", col_sp)

    fit_left = input_tensor(
        "fit_left", TensorSpec((a, l_idx), role="input", differentiable=True)
    )
    raw_left = input_tensor(
        "raw_left", TensorSpec((a, l_idx), role="input", differentiable=True)
    )
    fit_right = input_tensor(
        "fit_right", TensorSpec((a, r_idx), role="input", differentiable=True)
    )
    raw_right = input_tensor(
        "raw_right", TensorSpec((a, r_idx), role="input", differentiable=True)
    )
    metric = input_tensor(
        "metric", TensorSpec((a, b), role="input", differentiable=True)
    )
    return Program(
        {
            "matrix": robust_fitted_operator(
                fit_left, raw_left, fit_right, raw_right, metric
            )
        },
        provenance={"owner": "generativeqc_compiler.tensor.robust_density_fit"},
    )


def _robust_df_pair_aot_bundle(
    backend: str,
) -> tuple[tuple[RuntimeAotFunction, ...], RuntimeShapeSpec]:
    primal = build_robust_df_pair_program(4, 2, 3)
    vjp = transpose_program(primal, ("matrix",)).program
    spec = RuntimeShapeSpec.from_spaces(
        ("n_aux", "n_rows", "n_cols"),
        simple_spaces={
            "df_aux": "n_aux",
            "df_rows": "n_rows",
            "df_cols": "n_cols",
        },
    )
    return (
        RuntimeAotFunction(
            "robust_df_pair_primal", prepare_runtime_program(primal, backend=backend)
        ),
        RuntimeAotFunction(
            "robust_df_pair_vjp", prepare_runtime_program(vjp, backend=backend)
        ),
    ), spec


def emit_robust_df_pair_aot_cpu(
    *, namespace: str = "generativeqc::f12::robust_df_pair_aot"
) -> str:
    """Emit dynamic-shape CPU/BLAS AOT C++ header for robust DF pair primal + VJP."""
    functions, spec = _robust_df_pair_aot_bundle("cpu")
    return emit_runtime_aot_cpu(functions, spec, namespace=namespace)


def emit_robust_df_pair_aot_cuda(
    *, namespace: str = "generativeqc::f12::robust_df_pair_cuda_aot"
) -> str:
    """Emit dynamic-shape CUDA/cuBLAS AOT header for robust DF pair primal + VJP."""
    functions, spec = _robust_df_pair_aot_bundle("cuda")
    return emit_runtime_aot_cuda(functions, spec, namespace=namespace)
