"""Energy-only Köhn extended-SP (T)-F12 closed-shell RHF singlet TensorIR & AOT (#3202).

Implements the explicit geminal-to-triples coupling contractions for closed-shell
RHF singlets following Köhn, J. Chem. Phys. 133, 174118 (2010) (DOI
10.1063/1.3496373). Both kernels stream per occupied triple ``(i, j, k)`` so
full ``O^3 V^3`` or ``O^3 V^2 X`` tensors are never materialized.

Contracts enforced by #3202:
- Strictly energy-only for closed-shell RHF singlets (no UHF or explicit (T)-F12
  nuclear forces are exposed here).
- Reduces identically to conventional closed-shell RCCSD(T) when the geminal
  coupling intermediates vanish.
"""

from __future__ import annotations

from functools import lru_cache

from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    divide,
    einsum,
    input_tensor,
    multiply,
    reduce_sum,
    transpose,
)
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)

_REP_VIR = 5
_REP_CABS = 4


@lru_cache(maxsize=16)
def build_kohn_tf12_vir_coupling_program(n_vir: int, n_cabs: int) -> Program:
    """Contract one CABS-mediated F12 geminal coupling block ``abx,xc->abc``.

    For a fixed occupied triple ``(i, j, k)``, summing the six simultaneous
    permutations of ``(i, j, k)`` and ``(a, b, c)`` over this contraction gives
    the explicit virtual-space triples residual shift ``Delta W^{abc}_{ijk}``.
    When ``f_virt_cabs`` or ``c_tilde_jk`` is zero, the output vanishes
    identically and the parent (T) energy reduces exactly to conventional (T).
    """
    if any(type(n) is not int or n < 1 for n in (n_vir, n_cabs)):
        raise ValueError("Köhn (T)-F12 requires positive n_vir and n_cabs")
    vir_space = IndexSpace("tf12_virtual", "virtual", n_vir)
    cabs_space = IndexSpace("tf12_cabs", "virtual", n_cabs)
    a, b, c = Index("a", vir_space), Index("b", vir_space), Index("c", vir_space)
    x = Index("x", cabs_space)

    f_virt_cabs = input_tensor("f_virt_cabs", TensorSpec((a, b, x), role="input"))
    c_tilde = input_tensor("c_tilde", TensorSpec((x, c), role="input"))
    delta_w = einsum("abx,xc->abc", f_virt_cabs, c_tilde)
    return Program(
        {"delta_w": delta_w},
        provenance={
            "method": "Köhn extended-SP (T)-F12 virtual coupling",
            "equation_doi": "10.1063/1.3496373",
            "spin": "closed_shell_rhf_singlet",
            "energy_only": True,
        },
    )


@lru_cache(maxsize=16)
def build_kohn_tf12_cabs_energy_program(n_vir: int, n_cabs: int) -> Program:
    """Evaluate one occupied triple's extended-SP CABS energy contribution.

    Computes the spin-free closed-shell contraction over ``(a, b, x)``:
    ``E_cabs_ijk = sum_{abx} (2 W^{abx}_{ijk} - W^{bax}_{ijk}) * V^{abx}_{ijk} / D^{abx}_{ijk}``
    where ``D^{abx}_{ijk} = eps_i + eps_j + eps_k - eps_a - eps_b - f_{xx}``.
    """
    if any(type(n) is not int or n < 1 for n in (n_vir, n_cabs)):
        raise ValueError("Köhn (T)-F12 CABS energy requires positive n_vir and n_cabs")
    vir_space = IndexSpace("tf12_virtual", "virtual", n_vir)
    cabs_space = IndexSpace("tf12_cabs", "virtual", n_cabs)
    a, b = Index("a", vir_space), Index("b", vir_space)
    x = Index("x", cabs_space)

    spec = TensorSpec((a, b, x), role="input")
    w_cabs = input_tensor("w_cabs", spec)
    v_cabs = input_tensor("v_cabs", spec)
    denom_cabs = input_tensor("denom_cabs", spec)

    w_swap = transpose(w_cabs, (1, 0, 2))
    w_spin = add(w_cabs, w_swap, coefficients=(2, -1))
    quotient = divide(multiply(w_spin, v_cabs), denom_cabs)
    energy = reduce_sum(quotient, (0, 1, 2))
    return Program(
        {"energy": energy},
        provenance={
            "method": "Köhn extended-SP (T)-F12 CABS triples energy",
            "equation_doi": "10.1063/1.3496373",
            "spin": "closed_shell_rhf_singlet",
            "energy_only": True,
        },
    )


def _kohn_tf12_shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        ("n_vir", "n_cabs"),
        simple_spaces={
            "tf12_virtual": "n_vir",
            "tf12_cabs": "n_cabs",
        },
    )


def _kohn_tf12_aot_functions() -> tuple[RuntimeAotFunction, ...]:
    return (
        RuntimeAotFunction(
            "kohn_tf12_vir_coupling",
            prepare_runtime_program(
                build_kohn_tf12_vir_coupling_program(_REP_VIR, _REP_CABS)
            ),
        ),
        RuntimeAotFunction(
            "kohn_tf12_cabs_energy",
            prepare_runtime_program(
                build_kohn_tf12_cabs_energy_program(_REP_VIR, _REP_CABS)
            ),
        ),
    )


def emit_kohn_tf12_aot_cpu(
    *, namespace: str = "generativeqc::cc::kohn_tf12_aot"
) -> str:
    """Emit dynamic-dimension FP64 C++/BLAS AOT header for Köhn (T)-F12."""
    return emit_runtime_aot_cpu(
        _kohn_tf12_aot_functions(),
        _kohn_tf12_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.tf12_kohn; do not edit.",
    )


def emit_kohn_tf12_aot_cuda(
    *, namespace: str = "generativeqc::cc::kohn_tf12_cuda_aot"
) -> str:
    """Emit dynamic-dimension FP64 CUDA/cuBLAS AOT header for Köhn (T)-F12."""
    return emit_runtime_aot_cuda(
        _kohn_tf12_aot_functions(),
        _kohn_tf12_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.tf12_kohn; do not edit.",
    )
