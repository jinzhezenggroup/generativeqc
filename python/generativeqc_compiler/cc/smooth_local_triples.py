"""Compiler-owned smooth DLPNO local perturbative triples TensorIR & AOT kernels.

Lowers the three-leg symmetric TNO virtual filter ``Q x Q x Q`` (factored into
three binary O(V^4) DGEMM contractions), the spin-adapted closed-shell (T)
virtual permutation contraction ``E = (1/3) sum (4T - 2P_2 T + P_3 T) V``, and
their exact compiler-transposed reverse-mode VJPs to dynamic-dimension FP64
C++/BLAS and CUDA/cuBLAS AOT headers.

Pure stdlib + ``generativeqc_compiler`` (runs under ``python -S`` at build
time). Every adjoint is derived by ``transpose_program`` over the primal
TensorIR graph.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.ir import add, einsum, input_tensor, transpose
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

_REP_VIR = 4


@lru_cache(maxsize=16)
def build_smooth_triples_apply_q_program(n_vir: int) -> Program:
    """Apply symmetric three-leg triple virtual filter ``Y = (Q x Q x Q) X``.

    Factored into three sequential binary O(V^4) contractions so both CPU/BLAS
    and CUDA/cuBLAS execute DGEMM in primal and compiler-transposed VJP passes
    while preserving exact 6-fold virtual permutation symmetry.
    """
    if type(n_vir) is not int or n_vir < 1:
        raise ValueError("smooth_triples_apply_q requires positive n_vir")
    vir = IndexSpace("smooth_triples_virtual", "virtual", n_vir)
    a, b, c = Index("a", vir), Index("b", vir), Index("c", vir)
    q = input_tensor("q", TensorSpec((a, b), role="input", differentiable=True))
    x = input_tensor("x", TensorSpec((a, b, c), role="input", differentiable=True))
    t1 = einsum("ap,pqr->aqr", q, x)
    t2 = einsum("bq,aqr->abr", q, t1)
    y = einsum("cr,abr->abc", q, t2)
    return Program(
        {"y": y},
        provenance={
            "method": "smooth DLPNO three-leg TNO virtual filter",
            "equation": "Y_abc = sum_{pqr} Q_ap Q_bq Q_cr X_pqr",
        },
    )


@lru_cache(maxsize=16)
def build_smooth_triples_apply_q_vjp_program(n_vir: int) -> Program:
    """Derive exact reverse-mode VJPs ``(bar_q, bar_x)`` via TensorIR AD."""
    primal = build_smooth_triples_apply_q_program(n_vir)
    vjp = transpose_program(primal, ("y",), inputs=("q", "x")).program
    return Program(
        {"bar_q": vjp.outputs["bar_q"], "bar_x": vjp.outputs["bar_x"]},
        provenance={**vjp.provenance, "ad": "reverse_mode_triples_apply_q"},
    )


@lru_cache(maxsize=16)
def build_smooth_triples_spin_energy_program(n_vir: int) -> Program:
    """Evaluate closed-shell spin-adapted (T) energy contribution for one triple.

    Computes:
        ``Z_abc = (4 T_abc - 2 T_acb - 2 T_bac - 2 T_cba + T_bca + T_cab) / 3``
        ``energy = sum_{abc} Z_abc * V_abc``
    matching canonical closed-shell CCSD(T) (PySCF ``ccsd_t``) to machine
    precision when summed over all occupied triples ``(i, j, k)``.
    """
    if type(n_vir) is not int or n_vir < 1:
        raise ValueError("smooth_triples_spin_energy requires positive n_vir")
    vir = IndexSpace("smooth_triples_virtual", "virtual", n_vir)
    a, b, c = Index("a", vir), Index("b", vir), Index("c", vir)
    t3_spec = TensorSpec((a, b, c), role="input", differentiable=True)
    t = input_tensor("t", t3_spec)
    v = input_tensor("v", t3_spec)

    t_acb = transpose(t, (0, 2, 1))
    t_bac = transpose(t, (1, 0, 2))
    t_cba = transpose(t, (2, 1, 0))
    t_bca = transpose(t, (1, 2, 0))
    t_cab = transpose(t, (2, 0, 1))

    s_pair = add(add(t_acb, t_bac), t_cba)
    s_cyc = add(t_bca, t_cab)
    z_main = add(t, s_pair, coefficients=(Fraction(4, 3), Fraction(-2, 3)))
    z = add(z_main, s_cyc, coefficients=(1, Fraction(1, 3)))
    energy = einsum("abc,abc->", z, v)
    return Program(
        {"energy": energy},
        provenance={
            "method": "smooth DLPNO closed-shell spin-adapted (T) triple energy",
            "equation": "E_ijk = (1/3) sum (4T_abc - 2(T_acb+T_bac+T_cba) + T_bca+T_cab) V_abc",
        },
    )


@lru_cache(maxsize=16)
def build_smooth_triples_spin_energy_vjp_program(n_vir: int) -> Program:
    """Derive exact reverse-mode VJPs ``(bar_t, bar_v)`` via TensorIR AD."""
    primal = build_smooth_triples_spin_energy_program(n_vir)
    vjp = transpose_program(primal, ("energy",), inputs=("t", "v")).program
    return Program(
        {"bar_t": vjp.outputs["bar_t"], "bar_v": vjp.outputs["bar_v"]},
        provenance={**vjp.provenance, "ad": "reverse_mode_triples_spin_energy"},
    )


def _smooth_triples_shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        ("n_vir",),
        simple_spaces={"smooth_triples_virtual": "n_vir"},
    )


def _smooth_triples_aot_functions(
    *, backend: str = "cpu"
) -> tuple[RuntimeAotFunction, ...]:
    return (
        RuntimeAotFunction(
            "smooth_triples_apply_q",
            prepare_runtime_program(
                build_smooth_triples_apply_q_program(_REP_VIR), backend=backend
            ),
        ),
        RuntimeAotFunction(
            "smooth_triples_apply_q_vjp",
            prepare_runtime_program(
                build_smooth_triples_apply_q_vjp_program(_REP_VIR), backend=backend
            ),
        ),
        RuntimeAotFunction(
            "smooth_triples_spin_energy",
            prepare_runtime_program(
                build_smooth_triples_spin_energy_program(_REP_VIR), backend=backend
            ),
        ),
        RuntimeAotFunction(
            "smooth_triples_spin_energy_vjp",
            prepare_runtime_program(
                build_smooth_triples_spin_energy_vjp_program(_REP_VIR), backend=backend
            ),
        ),
    )


def emit_smooth_local_triples_aot_cpu(
    namespace: str = "generativeqc::cc::smooth_local_triples_aot",
) -> str:
    """Emit dynamic-dimension CPU/BLAS AOT C++ header for smooth local triples."""
    return emit_runtime_aot_cpu(
        _smooth_triples_aot_functions(backend="cpu"),
        _smooth_triples_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.smooth_local_triples; do not edit.",
    )


def emit_smooth_local_triples_aot_cuda(
    namespace: str = "generativeqc::cc::smooth_local_triples_cuda_aot",
) -> str:
    """Emit dynamic-dimension CUDA/cuBLAS AOT header for smooth local triples."""
    return emit_runtime_aot_cuda(
        _smooth_triples_aot_functions(backend="cuda"),
        _smooth_triples_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.smooth_local_triples; do not edit.",
    )
