"""Compiler-owned smooth DLPNO spatial-domain TensorIR & AOT kernels.

Lowers the moving-domain smooth PAO virtual Gram operator, smooth combined
spatial-PNO spectral filter, and their exact compiler-transposed reverse-mode
VJPs to dynamic-dimension FP64 C++/BLAS and CUDA/cuBLAS AOT headers.

Pure stdlib + ``generativeqc_compiler`` (runs under ``python -S`` at build
time). Every adjoint is derived by ``transpose_program`` over the primal
TensorIR graph.
"""

from __future__ import annotations

from functools import lru_cache

from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.ir import broadcast, einsum, input_tensor, multiply
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

_REP_AO = 6
_REP_VIR = 5


@lru_cache(maxsize=16)
def build_smooth_spatial_pao_gram_program(n_ao: int, n_vir: int) -> Program:
    """Build smooth PAO virtual Gram matrix ``A = U_v^T diag(w_pao) U_v``.

    Here ``U_v = S^{1/2} C_vir`` has shape ``[n_ao, n_vir]`` with orthonormal
    columns ``U_v^T U_v = I_vir``, and ``w_pao`` has shape ``[n_ao]`` with
    entries in ``[0, 1]``. When all ``w_pao == 1``, ``A == I_vir`` identically;
    dropping zero-weight AOs leaves ``A`` and its derivatives invariant.
    """
    if type(n_ao) is not int or n_ao < 1 or type(n_vir) is not int or n_vir < 1:
        raise ValueError("smooth_spatial_pao_gram requires positive n_ao and n_vir")
    ao = IndexSpace("smooth_spatial_ao", "ao", n_ao)
    vir = IndexSpace("smooth_spatial_virtual", "virtual", n_vir)
    mu = Index("mu", ao)
    a = Index("a", vir)
    u_v = input_tensor("u_v", TensorSpec((mu, a), role="input", differentiable=True))
    w_pao = input_tensor("w_pao", TensorSpec((mu,), role="input", differentiable=True))
    w_mat = broadcast(w_pao, (mu, a), (0,))
    wu = multiply(u_v, w_mat)
    gram = einsum("ma,mb->ab", wu, u_v)
    return Program(
        {"gram": gram},
        provenance={
            "method": "smooth DLPNO PAO virtual Gram operator",
            "equation": "A_ab = sum_mu w_pao[mu] U_v[mu, a] U_v[mu, b]",
        },
    )


@lru_cache(maxsize=16)
def build_smooth_spatial_pao_gram_vjp_program(n_ao: int, n_vir: int) -> Program:
    """Derive exact reverse-mode VJPs ``(bar_u_v, bar_w_pao)`` via TensorIR AD."""
    primal = build_smooth_spatial_pao_gram_program(n_ao, n_vir)
    vjp = transpose_program(primal, ("gram",), inputs=("u_v", "w_pao")).program
    return Program(
        {"bar_u_v": vjp.outputs["bar_u_v"], "bar_w_pao": vjp.outputs["bar_w_pao"]},
        provenance={**vjp.provenance, "ad": "reverse_mode_pao_gram"},
    )


@lru_cache(maxsize=16)
def build_smooth_spatial_combine_filter_program(n_vir: int) -> Program:
    """Build symmetric combined filter ``W_eff = w_pair * (F_sp @ W_pno) @ F_sp``.

    Factored into two O(V^3) binary GEMMs so CPU/BLAS and CUDA/cuBLAS execute
    DGEMM in both primal and compiler-transposed VJP passes. Manifestly
    symmetric PSD with spectrum in ``[0, 1]`` and C2 smooth at ``w_pair = 0``.
    """
    if type(n_vir) is not int or n_vir < 1:
        raise ValueError("smooth_spatial_combine_filter requires positive n_vir")
    vir = IndexSpace("smooth_spatial_virtual", "virtual", n_vir)
    a, b = Index("a", vir), Index("b", vir)
    mat_spec = TensorSpec((a, b), role="input", differentiable=True)
    scalar_spec = TensorSpec((), role="input", differentiable=True)

    f_sp = input_tensor("f_sp", mat_spec)
    w_pno = input_tensor("w_pno", mat_spec)
    w_pair = input_tensor("w_pair", scalar_spec)

    left = einsum("ac,cd->ad", f_sp, w_pno)
    sandwich = einsum("ad,bd->ab", left, f_sp)
    w_eff = multiply(sandwich, broadcast(w_pair, (a, b), ()))
    return Program(
        {"w_eff": w_eff},
        provenance={
            "method": "smooth DLPNO combined spatial-PNO spectral filter",
            "equation": "W_eff = w_pair * F_sp W_pno F_sp^T",
        },
    )


@lru_cache(maxsize=16)
def build_smooth_spatial_combine_filter_vjp_program(n_vir: int) -> Program:
    """Derive exact reverse-mode VJPs ``(bar_f_sp, bar_w_pno, bar_w_pair)``."""
    primal = build_smooth_spatial_combine_filter_program(n_vir)
    vjp = transpose_program(
        primal, ("w_eff",), inputs=("f_sp", "w_pno", "w_pair")
    ).program
    return Program(
        {
            "bar_f_sp": vjp.outputs["bar_f_sp"],
            "bar_w_pno": vjp.outputs["bar_w_pno"],
            "bar_w_pair": vjp.outputs["bar_w_pair"],
        },
        provenance={**vjp.provenance, "ad": "reverse_mode_combine_filter"},
    )


def _smooth_spatial_shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        ("n_ao", "n_vir"),
        simple_spaces={
            "smooth_spatial_ao": "n_ao",
            "smooth_spatial_virtual": "n_vir",
        },
    )


def _smooth_spatial_aot_functions(
    *, backend: str = "cpu"
) -> tuple[RuntimeAotFunction, ...]:
    return (
        RuntimeAotFunction(
            "smooth_spatial_pao_gram",
            prepare_runtime_program(
                build_smooth_spatial_pao_gram_program(_REP_AO, _REP_VIR),
                backend=backend,
            ),
        ),
        RuntimeAotFunction(
            "smooth_spatial_pao_gram_vjp",
            prepare_runtime_program(
                build_smooth_spatial_pao_gram_vjp_program(_REP_AO, _REP_VIR),
                backend=backend,
            ),
        ),
        RuntimeAotFunction(
            "smooth_spatial_combine_filter",
            prepare_runtime_program(
                build_smooth_spatial_combine_filter_program(_REP_VIR),
                backend=backend,
            ),
        ),
        RuntimeAotFunction(
            "smooth_spatial_combine_filter_vjp",
            prepare_runtime_program(
                build_smooth_spatial_combine_filter_vjp_program(_REP_VIR),
                backend=backend,
            ),
        ),
    )


def emit_smooth_spatial_aot_cpu(
    namespace: str = "generativeqc::cc::smooth_spatial_aot",
) -> str:
    """Emit dynamic-dimension CPU/BLAS AOT C++ header for smooth spatial domains."""
    return emit_runtime_aot_cpu(
        _smooth_spatial_aot_functions(backend="cpu"),
        _smooth_spatial_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.smooth_spatial; do not edit.",
    )


def emit_smooth_spatial_aot_cuda(
    namespace: str = "generativeqc::cc::smooth_spatial_cuda_aot",
) -> str:
    """Emit dynamic-dimension CUDA/cuBLAS AOT header for smooth spatial domains."""
    return emit_runtime_aot_cuda(
        _smooth_spatial_aot_functions(backend="cuda"),
        _smooth_spatial_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.smooth_spatial; do not edit.",
    )
