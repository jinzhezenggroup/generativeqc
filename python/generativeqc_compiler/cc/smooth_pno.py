"""Compiler-owned smooth DLPNO spectral PNO filter TensorIR & AOT kernels.

Lowers the closed-shell pair natural orbital (PNO) density, two-leg smooth
doubles filter ``M(X) = W X W^T``, weighted CCSD doubles residual
``F = kappa * (I - M)(T - T0) + M(R_CCSD)``, and their compiler-derived
reverse-mode VJPs to dynamic-dimension FP64 C++/BLAS and CUDA/cuBLAS AOT
headers.

Pure stdlib + ``generativeqc_compiler`` (runs under ``python -S`` at build
time).  Zero manual VJP hand-derivation: every adjoint is produced by
``transpose_program`` over the primal TensorIR graph.
"""

from __future__ import annotations

from functools import lru_cache

from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.ir import (
    add,
    broadcast,
    einsum,
    input_tensor,
    multiply,
    transpose,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

_REP_VIR = 5


@lru_cache(maxsize=16)
def build_smooth_pno_pair_density_program(n_vir: int) -> Program:
    """Build restricted pair density ``D = inv_sym * (Ttilde^T T + Ttilde T^T)``.

    Matches GenerativeQC's spin-adapted pair-density convention
    (``tools/generativeqc_local_cc/spaces.py:pair_density``) where
    ``Ttilde = 2 T - T^T`` and ``inv_sym = 1 / (1 + delta_ij)`` (0.5 for
    diagonal occupied pairs ``i == j`` and 1.0 for off-diagonal pairs ``i != j``).
    """
    if type(n_vir) is not int or n_vir < 1:
        raise ValueError("smooth PNO pair density requires positive n_vir")
    vir = IndexSpace("smooth_pno_virtual", "virtual", n_vir)
    a, b = Index("a", vir), Index("b", vir)
    mat_spec = TensorSpec((a, b), role="input", differentiable=True)
    scalar_spec = TensorSpec((), role="input")

    t = input_tensor("t", mat_spec)
    inv_sym = input_tensor("inv_sym", scalar_spec)
    t_trans = transpose(t, (1, 0))
    t_tilde = add(t, t_trans, coefficients=(2, -1))
    term_left = einsum("ca,cb->ab", t_tilde, t)
    term_right = einsum("ac,bc->ab", t_tilde, t)
    raw_density = add(term_left, term_right)
    density = multiply(raw_density, broadcast(inv_sym, (a, b), ()))
    return Program(
        {"density": density},
        provenance={
            "method": "smooth DLPNO restricted pair natural orbital density",
            "convention": "D = (tildeT^T T + tildeT T^T) / (1 + delta_ij)",
        },
    )


@lru_cache(maxsize=16)
def build_smooth_pno_pair_density_vjp_program(n_vir: int) -> Program:
    """Derive exact reverse-mode VJP ``bar_t`` from ``bar_density`` via TensorIR AD."""
    primal = build_smooth_pno_pair_density_program(n_vir)
    vjp = transpose_program(primal, ("density",), inputs=("t",)).program
    return Program(
        {"bar_t": vjp.outputs["bar_t"]},
        provenance={**vjp.provenance, "ad": "reverse_mode_pair_density"},
    )


@lru_cache(maxsize=16)
def build_smooth_pno_weighted_residual_program(n_vir: int) -> Program:
    """Build weighted local CCSD doubles residual ``F_ij(W, T, T0, R, kappa)``.

    Implements the smooth spectral-band residual in an orthonormal parent
    virtual space:
        ``M(X) = W X W^T``
        ``F = kappa * (T - T0 - M(T - T0)) + M(R)``
    where ``W = f(D_ij)`` is the symmetric C2 quintic spectral filter matrix
    and ``kappa > 0`` has energy units (Hartree).
    """
    if type(n_vir) is not int or n_vir < 1:
        raise ValueError("smooth PNO weighted residual requires positive n_vir")
    vir = IndexSpace("smooth_pno_virtual", "virtual", n_vir)
    a, b = Index("a", vir), Index("b", vir)
    mat_spec = TensorSpec((a, b), role="input", differentiable=True)
    scalar_spec = TensorSpec((), role="input")

    filt = input_tensor("filter", mat_spec)
    t = input_tensor("t", mat_spec)
    t0 = input_tensor("t0", mat_spec)
    r_ccsd = input_tensor("r_ccsd", mat_spec)
    kappa = input_tensor("kappa", scalar_spec)

    dt = add(t, t0, coefficients=(1, -1))
    # Factor M(X) = (W @ X) @ W^T into two binary O(V^3) matrix multiplications
    # so both CPU/BLAS and CUDA/cuBLAS execute DGEMM in primal and VJP passes.
    m_dt_left = einsum("ac,cd->ad", filt, dt)
    m_dt = einsum("ad,bd->ab", m_dt_left, filt)
    m_r_left = einsum("ac,cd->ad", filt, r_ccsd)
    m_r = einsum("ad,bd->ab", m_r_left, filt)
    unfiltered_dt = add(dt, m_dt, coefficients=(1, -1))
    scaled_mp2_pin = multiply(unfiltered_dt, broadcast(kappa, (a, b), ()))
    residual = add(scaled_mp2_pin, m_r)
    return Program(
        {"residual": residual},
        provenance={
            "method": "smooth DLPNO spectral-filtered CCSD doubles residual",
            "equation": "(I - M)[kappa (T - T0)] + M[R_CCSD]",
        },
    )


@lru_cache(maxsize=16)
def build_smooth_pno_weighted_residual_vjp_program(n_vir: int) -> Program:
    """Derive exact reverse-mode VJPs ``(bar_filter, bar_t, bar_t0, bar_r_ccsd)``."""
    primal = build_smooth_pno_weighted_residual_program(n_vir)
    vjp = transpose_program(
        primal, ("residual",), inputs=("filter", "t", "t0", "r_ccsd")
    ).program
    return Program(
        {
            "bar_filter": vjp.outputs["bar_filter"],
            "bar_t": vjp.outputs["bar_t"],
            "bar_t0": vjp.outputs["bar_t0"],
            "bar_r_ccsd": vjp.outputs["bar_r_ccsd"],
        },
        provenance={**vjp.provenance, "ad": "reverse_mode_weighted_residual"},
    )


def _smooth_pno_shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        ("n_vir",),
        simple_spaces={"smooth_pno_virtual": "n_vir"},
    )


def _smooth_pno_aot_functions(
    *, backend: str = "cpu"
) -> tuple[RuntimeAotFunction, ...]:
    return (
        RuntimeAotFunction(
            "smooth_pno_pair_density",
            prepare_runtime_program(
                build_smooth_pno_pair_density_program(_REP_VIR), backend=backend
            ),
        ),
        RuntimeAotFunction(
            "smooth_pno_pair_density_vjp",
            prepare_runtime_program(
                build_smooth_pno_pair_density_vjp_program(_REP_VIR), backend=backend
            ),
        ),
        RuntimeAotFunction(
            "smooth_pno_weighted_residual",
            prepare_runtime_program(
                build_smooth_pno_weighted_residual_program(_REP_VIR), backend=backend
            ),
        ),
        RuntimeAotFunction(
            "smooth_pno_weighted_residual_vjp",
            prepare_runtime_program(
                build_smooth_pno_weighted_residual_vjp_program(_REP_VIR),
                backend=backend,
            ),
        ),
    )


def emit_smooth_pno_aot_cpu(
    *, namespace: str = "generativeqc::cc::smooth_pno_aot"
) -> str:
    """Emit dynamic-dimension FP64 C++/BLAS AOT header for smooth PNO contractions."""
    return emit_runtime_aot_cpu(
        _smooth_pno_aot_functions(backend="cpu"),
        _smooth_pno_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.smooth_pno; do not edit.",
    )


def emit_smooth_pno_aot_cuda(
    *, namespace: str = "generativeqc::cc::smooth_pno_cuda_aot"
) -> str:
    """Emit dynamic-dimension FP64 CUDA/cuBLAS AOT header for smooth PNO contractions."""
    return emit_runtime_aot_cuda(
        _smooth_pno_aot_functions(backend="cuda"),
        _smooth_pno_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.smooth_pno; do not edit.",
    )
