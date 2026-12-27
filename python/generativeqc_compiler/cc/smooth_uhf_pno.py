"""Compiler-owned open-shell UHF smooth DLPNO PNO TensorIR & AOT kernels.

Lowers spin-resolved asymmetric opposite-spin (alpha-beta) two-leg virtual
filters ``Y = W_a X W_b^T``, weighted alpha-beta residual blending
``F = kappa (T - T0 - W_a (T - T0) W_b^T) + W_a R_ccsd W_b^T``, and
same-spin/opposite-spin pair densities ``D_a = T T^T``, ``D_b = T^T T``
together with their exact compiler-transposed reverse-mode VJPs to
dynamic-dimension FP64 C++/BLAS and CUDA/cuBLAS AOT headers.

Pure stdlib + ``generativeqc_compiler`` (runs under ``python -S`` at build
time). Every adjoint is derived by ``transpose_program`` over the primal
TensorIR graph.
"""

from __future__ import annotations

from functools import lru_cache

from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.ir import add, einsum, input_tensor
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

_REP_VA = 4
_REP_VB = 5


@lru_cache(maxsize=16)
def build_smooth_uhf_ab_filter_program(n_va: int, n_vb: int) -> Program:
    """Apply asymmetric opposite-spin virtual filter ``Y = W_a X W_b^T``."""
    if type(n_va) is not int or n_va < 1 or type(n_vb) is not int or n_vb < 1:
        raise ValueError("smooth_uhf_ab_filter requires positive n_va and n_vb")
    va = IndexSpace("smooth_uhf_vir_a", "virtual", n_va)
    vb = IndexSpace("smooth_uhf_vir_b", "virtual", n_vb)
    a, c = Index("a", va), Index("c", va)
    b, d = Index("b", vb), Index("d", vb)
    w_a = input_tensor("w_a", TensorSpec((a, c), role="input", differentiable=True))
    w_b = input_tensor("w_b", TensorSpec((b, d), role="input", differentiable=True))
    x = input_tensor("x", TensorSpec((c, d), role="input", differentiable=True))
    wx = einsum("ac,cd->ad", w_a, x)
    y = einsum("ad,bd->ab", wx, w_b)
    return Program(
        {"y": y},
        provenance={
            "method": "open-shell UHF asymmetric alpha-beta smooth PNO filter",
            "equation": "Y_ab = sum_{cd} W_a[a,c] X[c,d] W_b[b,d]",
        },
    )


@lru_cache(maxsize=16)
def build_smooth_uhf_ab_filter_vjp_program(n_va: int, n_vb: int) -> Program:
    """Derive exact reverse-mode VJPs ``(bar_w_a, bar_w_b, bar_x)`` via TensorIR AD."""
    primal = build_smooth_uhf_ab_filter_program(n_va, n_vb)
    vjp = transpose_program(primal, ("y",), inputs=("w_a", "w_b", "x")).program
    return Program(
        {
            "bar_w_a": vjp.outputs["bar_w_a"],
            "bar_w_b": vjp.outputs["bar_w_b"],
            "bar_x": vjp.outputs["bar_x"],
        },
        provenance={
            "method": "open-shell UHF asymmetric alpha-beta smooth PNO filter VJP",
            "equation": "Compiler-transposed reverse-mode adjoint of Y = W_a X W_b^T",
        },
    )


@lru_cache(maxsize=16)
def build_smooth_uhf_ab_weighted_residual_program(n_va: int, n_vb: int) -> Program:
    """Assemble weighted alpha-beta UCCSD residual ``F = kappa(I-M)(T-T0) + M(R)``."""
    if type(n_va) is not int or n_va < 1 or type(n_vb) is not int or n_vb < 1:
        raise ValueError(
            "smooth_uhf_ab_weighted_residual requires positive n_va and n_vb"
        )
    va = IndexSpace("smooth_uhf_vir_a", "virtual", n_va)
    vb = IndexSpace("smooth_uhf_vir_b", "virtual", n_vb)
    a, c = Index("a", va), Index("c", va)
    b, d = Index("b", vb), Index("d", vb)
    w_a = input_tensor("w_a", TensorSpec((a, c), role="input", differentiable=True))
    w_b = input_tensor("w_b", TensorSpec((b, d), role="input", differentiable=True))
    kappa = input_tensor("kappa", TensorSpec((), role="input", differentiable=False))
    r_ccsd = input_tensor(
        "r_ccsd", TensorSpec((c, d), role="input", differentiable=True)
    )
    t = input_tensor("t", TensorSpec((c, d), role="input", differentiable=True))
    t0 = input_tensor("t0", TensorSpec((c, d), role="input", differentiable=True))

    diff = add(t, t0, coefficients=(1, -1))
    m_diff = einsum("ad,bd->ab", einsum("ac,cd->ad", w_a, diff), w_b)
    im_diff = add(diff, m_diff, coefficients=(1, -1))
    m_r = einsum("ad,bd->ab", einsum("ac,cd->ad", w_a, r_ccsd), w_b)
    res = add(einsum(",ab->ab", kappa, im_diff), m_r)
    return Program(
        {"residual": res},
        provenance={
            "method": "open-shell UHF weighted alpha-beta UCCSD residual",
            "equation": "F = kappa (T - T0 - W_a (T - T0) W_b^T) + W_a R_ccsd W_b^T",
        },
    )


@lru_cache(maxsize=16)
def build_smooth_uhf_ab_weighted_residual_vjp_program(n_va: int, n_vb: int) -> Program:
    """Derive exact reverse-mode VJPs for weighted alpha-beta residual."""
    primal = build_smooth_uhf_ab_weighted_residual_program(n_va, n_vb)
    vjp = transpose_program(
        primal, ("residual",), inputs=("w_a", "w_b", "r_ccsd", "t", "t0")
    ).program
    return Program(
        {
            "bar_w_a": vjp.outputs["bar_w_a"],
            "bar_w_b": vjp.outputs["bar_w_b"],
            "bar_r_ccsd": vjp.outputs["bar_r_ccsd"],
            "bar_t": vjp.outputs["bar_t"],
            "bar_t0": vjp.outputs["bar_t0"],
        },
        provenance={
            "method": "open-shell UHF weighted alpha-beta UCCSD residual VJP",
            "equation": "Compiler-transposed reverse-mode adjoint of F",
        },
    )


@lru_cache(maxsize=16)
def build_smooth_uhf_ab_pair_densities_program(n_va: int, n_vb: int) -> Program:
    """Build opposite-spin alpha and beta pair densities ``D_a = T T^T``, ``D_b = T^T T``."""
    if type(n_va) is not int or n_va < 1 or type(n_vb) is not int or n_vb < 1:
        raise ValueError("smooth_uhf_ab_pair_densities requires positive n_va and n_vb")
    va = IndexSpace("smooth_uhf_vir_a", "virtual", n_va)
    vb = IndexSpace("smooth_uhf_vir_b", "virtual", n_vb)
    a = Index("a", va)
    b = Index("b", vb)
    t_ab = input_tensor("t_ab", TensorSpec((a, b), role="input", differentiable=True))
    d_a = einsum("ab,cb->ac", t_ab, t_ab)
    d_b = einsum("ab,ad->bd", t_ab, t_ab)
    return Program(
        {"d_a": d_a, "d_b": d_b},
        provenance={
            "method": "open-shell UHF opposite-spin alpha/beta pair densities",
            "equation": "D_a = T_ab T_ab^T, D_b = T_ab^T T_ab",
        },
    )


@lru_cache(maxsize=16)
def build_smooth_uhf_ab_pair_densities_vjp_program(n_va: int, n_vb: int) -> Program:
    """Derive exact reverse-mode VJP ``bar_t_ab`` from ``(cot_d_a, cot_d_b)``."""
    primal = build_smooth_uhf_ab_pair_densities_program(n_va, n_vb)
    vjp = transpose_program(primal, ("d_a", "d_b"), inputs=("t_ab",)).program
    return Program(
        {"bar_t_ab": vjp.outputs["bar_t_ab"]},
        provenance={
            "method": "open-shell UHF opposite-spin pair density VJP",
            "equation": "Compiler-transposed reverse-mode adjoint of (D_a, D_b)",
        },
    )


def _smooth_uhf_shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        ("n_va", "n_vb"),
        simple_spaces={"smooth_uhf_vir_a": "n_va", "smooth_uhf_vir_b": "n_vb"},
    )


def _smooth_uhf_aot_functions(
    *, backend: str = "cpu"
) -> tuple[RuntimeAotFunction, ...]:
    fn_specs = (
        ("smooth_uhf_ab_filter", build_smooth_uhf_ab_filter_program(_REP_VA, _REP_VB)),
        (
            "smooth_uhf_ab_filter_vjp",
            build_smooth_uhf_ab_filter_vjp_program(_REP_VA, _REP_VB),
        ),
        (
            "smooth_uhf_ab_weighted_residual",
            build_smooth_uhf_ab_weighted_residual_program(_REP_VA, _REP_VB),
        ),
        (
            "smooth_uhf_ab_weighted_residual_vjp",
            build_smooth_uhf_ab_weighted_residual_vjp_program(_REP_VA, _REP_VB),
        ),
        (
            "smooth_uhf_ab_pair_densities",
            build_smooth_uhf_ab_pair_densities_program(_REP_VA, _REP_VB),
        ),
        (
            "smooth_uhf_ab_pair_densities_vjp",
            build_smooth_uhf_ab_pair_densities_vjp_program(_REP_VA, _REP_VB),
        ),
    )
    return tuple(
        RuntimeAotFunction(name, prepare_runtime_program(prog, backend=backend))
        for name, prog in fn_specs
    )


def emit_smooth_uhf_pno_aot_cpu(
    namespace: str = "generativeqc::cc::smooth_uhf_pno_aot",
) -> str:
    """Emit dynamic-dimension CPU/BLAS C++ AOT header for UHF smooth PNO kernels."""
    return emit_runtime_aot_cpu(
        _smooth_uhf_aot_functions(backend="cpu"),
        _smooth_uhf_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.smooth_uhf_pno; do not edit.",
    )


def emit_smooth_uhf_pno_aot_cuda(
    namespace: str = "generativeqc::cc::smooth_uhf_pno_cuda_aot",
) -> str:
    """Emit dynamic-dimension CUDA/cuBLAS AOT header for UHF smooth PNO kernels."""
    return emit_runtime_aot_cuda(
        _smooth_uhf_aot_functions(backend="cuda"),
        _smooth_uhf_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.smooth_uhf_pno; do not edit.",
    )
