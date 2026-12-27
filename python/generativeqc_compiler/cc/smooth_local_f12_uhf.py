"""Compiler-owned open-shell UHF pair-local MP2-F12/3C(FIX) & local UCCSD-F12b kernels (#3621 §2c).

Lowers the spin-resolved off-diagonal occupied Fock-X couplings required for exact
active-occupied rotation invariance in UHF 3C(FIX) (same-spin ``aa``/``bb`` and
opposite-spin ``ab``) and the smooth pair/PNO virtual projectors for same-spin and
opposite-spin UCCSD-F12b geminal blocks — together with their exact compiler-transposed
reverse-mode VJPs — to dynamic-dimension FP64 C++/BLAS and CUDA/cuBLAS AOT headers.

Pure stdlib + ``generativeqc_compiler`` (runs under ``python -S`` at build time).
Every adjoint is derived automatically via ``transpose_program``.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.ir import Node, add, einsum, input_tensor
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

# Pairwise-distinct representative dimensions for unambiguous RuntimeShapeSpec lowering.
_REP_OBS = 7
_REP_OA = 2
_REP_OB = 3
_REP_CABS = 4
_REP_VA = 5
_REP_VB = 6


def _spaces(
    n_obs: int,
    n_oa: int,
    n_ob: int,
    n_cabs: int,
    n_va: int,
    n_vb: int,
) -> tuple[IndexSpace, IndexSpace, IndexSpace, IndexSpace, IndexSpace, IndexSpace]:
    for name, val in (
        ("n_obs", n_obs),
        ("n_oa", n_oa),
        ("n_ob", n_ob),
        ("n_cabs", n_cabs),
        ("n_va", n_va),
        ("n_vb", n_vb),
    ):
        if type(val) is not int or val < 1:
            raise ValueError(f"smooth_local_f12_uhf requires positive {name}")
    return (
        IndexSpace("smooth_uhf_f12_obs", "orbital", n_obs),
        IndexSpace("smooth_uhf_f12_oa", "occupied", n_oa, spin="alpha"),
        IndexSpace("smooth_uhf_f12_ob", "occupied", n_ob, spin="beta"),
        IndexSpace("smooth_uhf_f12_cabs", "orbital", n_cabs),
        IndexSpace("smooth_uhf_f12_va", "virtual", n_va, spin="alpha"),
        IndexSpace("smooth_uhf_f12_vb", "virtual", n_vb, spin="beta"),
    )


def _src(name: str, *axes: Index, differentiable: bool = True) -> Node:
    return input_tensor(
        name,
        TensorSpec(
            axes,
            role="input",
            differentiable=differentiable,
            representation="spin_orbital",
        ),
    )


@lru_cache(maxsize=16)
def build_uhf_f12_offdiag_fx_ss_program(n_obs: int, n_oa: int, n_cabs: int) -> Program:
    """Same-spin off-diagonal occupied Fock-X coupling for UHF 3C(FIX) (#3621 §2c).

    For unordered active same-spin orbitals ``i < k`` and active spectator ``j``
    (``j != i, k``), evaluates the exact non-canonical Fock-X contribution:

        E_fx_ss(i, k, j) = -1/8 * F_ik * w_ij * w_kj * (X_{kj,ij} - X_{kj,ji})

    where ``X`` uses the full occupied space (including frozen core) in Q_12.
    """
    obs, oa, _, cabs, _, _ = _spaces(n_obs, n_oa, _REP_OB, n_cabs, _REP_VA, _REP_VB)
    p, q = Index("p", obs), Index("q", obs)
    m = Index("m", oa)
    x = Index("x", cabs)

    f_ik = _src("f_ik")
    w_ij = _src("w_ij")
    w_kj = _src("w_kj")
    f2_dir = _src("f2_dir")
    f2_exch = _src("f2_exch")
    gem_kj_obs = _src("gem_kj_obs", p, q)
    gem_kj_oc = _src("gem_kj_oc", m, x)
    gem_kj_co = _src("gem_kj_co", x, m)
    gem_ij_obs = _src("gem_ij_obs", p, q)
    gem_ij_oc = _src("gem_ij_oc", m, x)
    gem_ij_co = _src("gem_ij_co", x, m)

    x_dir = add(
        f2_dir,
        einsum("pq,pq->", gem_kj_obs, gem_ij_obs),
        einsum("mx,mx->", gem_kj_oc, gem_ij_oc),
        einsum("xm,xm->", gem_kj_co, gem_ij_co),
        coefficients=(1, -1, -1, -1),
    )
    x_exch = add(
        f2_exch,
        einsum("pq,qp->", gem_kj_obs, gem_ij_obs),
        einsum("mx,xm->", gem_kj_oc, gem_ij_co),
        einsum("xm,mx->", gem_kj_co, gem_ij_oc),
        coefficients=(1, -1, -1, -1),
    )
    comb = add(x_dir, x_exch, coefficients=(Fraction(-1, 8), Fraction(1, 8)))
    scale = einsum(",->", f_ik, einsum(",->", w_ij, w_kj))
    energy = einsum(",->", scale, comb)
    return Program(
        {"energy": energy},
        provenance={
            "method": "UHF same-spin 3C(FIX) off-diagonal occupied Fock-X coupling",
        },
    )


@lru_cache(maxsize=16)
def build_uhf_f12_offdiag_fx_ss_vjp_program(
    n_obs: int, n_oa: int, n_cabs: int
) -> Program:
    """Derive exact reverse-mode VJP of same-spin off-diagonal Fock-X coupling."""
    primal = build_uhf_f12_offdiag_fx_ss_program(n_obs, n_oa, n_cabs)
    ins = (
        "f_ik",
        "w_ij",
        "w_kj",
        "f2_dir",
        "f2_exch",
        "gem_kj_obs",
        "gem_kj_oc",
        "gem_kj_co",
        "gem_ij_obs",
        "gem_ij_oc",
        "gem_ij_co",
    )
    vjp = transpose_program(primal, ("energy",), inputs=ins).program
    return Program(
        {f"bar_{name}": vjp.outputs[f"bar_{name}"] for name in ins},
        provenance={**vjp.provenance, "ad": "reverse_mode_uhf_f12_offdiag_fx_ss"},
    )


@lru_cache(maxsize=16)
def build_uhf_f12_offdiag_fx_ab_program(
    n_obs: int, n_oa: int, n_ob: int, n_cabs: int
) -> Program:
    """Opposite-spin off-diagonal occupied Fock-X coupling for UHF 3C(FIX) (#3621 §2c).

    Evaluates ``E_fx_ab = -2 * f_off * w_1 * w_2 * X_ab`` for either an unordered
    alpha pair ``i < k`` with beta spectator ``j`` (``f_off = F^alpha_ik``) or an
    unordered beta pair ``j < l`` with alpha spectator ``i`` (``f_off = F^beta_jl``),
    using spin-weighted geminal projections ``f_tilde = (3/8 + 1/8 P_12) F_12``.
    """
    obs, oa, ob, cabs, _, _ = _spaces(n_obs, n_oa, n_ob, n_cabs, _REP_VA, _REP_VB)
    p, q = Index("p", obs), Index("q", obs)
    ma = Index("ma", oa)
    mb = Index("mb", ob)
    x = Index("x", cabs)

    f_off = _src("f_off")
    w_1 = _src("w_1")
    w_2 = _src("w_2")
    f2_ab = _src("f2_ab")
    gem_1_obs = _src("gem_1_obs", p, q)
    gem_1_oc = _src("gem_1_oc", ma, x)
    gem_1_co = _src("gem_1_co", x, mb)
    gem_2_obs = _src("gem_2_obs", p, q)
    gem_2_oc = _src("gem_2_oc", ma, x)
    gem_2_co = _src("gem_2_co", x, mb)

    x_ab = add(
        f2_ab,
        einsum("pq,pq->", gem_1_obs, gem_2_obs),
        einsum("ax,ax->", gem_1_oc, gem_2_oc),
        einsum("xb,xb->", gem_1_co, gem_2_co),
        coefficients=(1, -1, -1, -1),
    )
    scale = einsum(",->", f_off, einsum(",->", w_1, w_2))
    energy = add(einsum(",->", scale, x_ab), coefficients=(-2,))
    return Program(
        {"energy": energy},
        provenance={
            "method": "UHF opposite-spin 3C(FIX) off-diagonal occupied Fock-X coupling",
        },
    )


@lru_cache(maxsize=16)
def build_uhf_f12_offdiag_fx_ab_vjp_program(
    n_obs: int, n_oa: int, n_ob: int, n_cabs: int
) -> Program:
    """Derive exact reverse-mode VJP of opposite-spin off-diagonal Fock-X coupling."""
    primal = build_uhf_f12_offdiag_fx_ab_program(n_obs, n_oa, n_ob, n_cabs)
    ins = (
        "f_off",
        "w_1",
        "w_2",
        "f2_ab",
        "gem_1_obs",
        "gem_1_oc",
        "gem_1_co",
        "gem_2_obs",
        "gem_2_oc",
        "gem_2_co",
    )
    vjp = transpose_program(primal, ("energy",), inputs=ins).program
    return Program(
        {f"bar_{name}": vjp.outputs[f"bar_{name}"] for name in ins},
        provenance={**vjp.provenance, "ad": "reverse_mode_uhf_f12_offdiag_fx_ab"},
    )


@lru_cache(maxsize=16)
def build_uhf_f12_pair_project_ss_program(n_oa: int, n_va: int) -> Program:
    """Apply smooth pair weight and symmetric PNO virtual projector to same-spin F12b blocks."""
    _, oa, _, _, va, _ = _spaces(_REP_OBS, n_oa, _REP_OB, _REP_CABS, n_va, _REP_VB)
    k = Index("k", oa)
    a, c, d = Index("a", va), Index("c", va), Index("d", va)

    w_pair = _src("w_pair")
    p_vir = _src("p_vir", a, c)
    v_vv = _src("v_vv", c, d)
    c_vv = _src("c_vv", c, d)
    v_vo = _src("v_vo", c, k)

    v_vv_p = einsum("ac,cb->ab", p_vir, einsum("cd,bd->cb", v_vv, p_vir))
    c_vv_p = einsum("ac,cb->ab", p_vir, einsum("cd,bd->cb", c_vv, p_vir))
    v_vo_p = einsum("ac,ck->ak", p_vir, v_vo)

    return Program(
        {
            "v_vv_eff": einsum(",ab->ab", w_pair, v_vv_p),
            "c_vv_eff": einsum(",ab->ab", w_pair, c_vv_p),
            "v_vo_eff": einsum(",ak->ak", w_pair, v_vo_p),
        },
        provenance={
            "method": "UHF same-spin smooth pair/PNO projector on UCCSD-F12b blocks",
        },
    )


@lru_cache(maxsize=16)
def build_uhf_f12_pair_project_ss_vjp_program(n_oa: int, n_va: int) -> Program:
    """Derive exact reverse-mode VJP of same-spin pair/PNO UCCSD-F12b block projection."""
    primal = build_uhf_f12_pair_project_ss_program(n_oa, n_va)
    outs = ("v_vv_eff", "c_vv_eff", "v_vo_eff")
    ins = ("w_pair", "p_vir", "v_vv", "c_vv", "v_vo")
    vjp = transpose_program(primal, outs, inputs=ins).program
    return Program(
        {f"bar_{name}": vjp.outputs[f"bar_{name}"] for name in ins},
        provenance={**vjp.provenance, "ad": "reverse_mode_uhf_f12_pair_project_ss"},
    )


@lru_cache(maxsize=16)
def build_uhf_f12_pair_project_ab_program(
    n_oa: int, n_ob: int, n_va: int, n_vb: int
) -> Program:
    """Apply smooth pair weight and asymmetric alpha/beta PNO projectors to opposite-spin F12b blocks."""
    _, oa, ob, _, va, vb = _spaces(_REP_OBS, n_oa, n_ob, _REP_CABS, n_va, n_vb)
    k = Index("k", oa)
    l_idx = Index("l", ob)
    a, c = Index("a", va), Index("c", va)
    b, d = Index("b", vb), Index("d", vb)

    w_pair = _src("w_pair")
    p_vir_a = _src("p_vir_a", a, c)
    p_vir_b = _src("p_vir_b", b, d)
    v_vv = _src("v_vv", c, d)
    c_vv = _src("c_vv", c, d)
    v_vo = _src("v_vo", c, l_idx)
    v_ov = _src("v_ov", k, d)

    v_vv_p = einsum("ac,cb->ab", p_vir_a, einsum("cd,bd->cb", v_vv, p_vir_b))
    c_vv_p = einsum("ac,cb->ab", p_vir_a, einsum("cd,bd->cb", c_vv, p_vir_b))
    v_vo_p = einsum("ac,cl->al", p_vir_a, v_vo)
    v_ov_p = einsum("kd,bd->kb", v_ov, p_vir_b)

    return Program(
        {
            "v_vv_eff": einsum(",ab->ab", w_pair, v_vv_p),
            "c_vv_eff": einsum(",ab->ab", w_pair, c_vv_p),
            "v_vo_eff": einsum(",al->al", w_pair, v_vo_p),
            "v_ov_eff": einsum(",kb->kb", w_pair, v_ov_p),
        },
        provenance={
            "method": "UHF opposite-spin smooth pair/PNO projector on UCCSD-F12b blocks",
        },
    )


@lru_cache(maxsize=16)
def build_uhf_f12_pair_project_ab_vjp_program(
    n_oa: int, n_ob: int, n_va: int, n_vb: int
) -> Program:
    """Derive exact reverse-mode VJP of opposite-spin pair/PNO UCCSD-F12b block projection."""
    primal = build_uhf_f12_pair_project_ab_program(n_oa, n_ob, n_va, n_vb)
    outs = ("v_vv_eff", "c_vv_eff", "v_vo_eff", "v_ov_eff")
    ins = ("w_pair", "p_vir_a", "p_vir_b", "v_vv", "c_vv", "v_vo", "v_ov")
    vjp = transpose_program(primal, outs, inputs=ins).program
    return Program(
        {f"bar_{name}": vjp.outputs[f"bar_{name}"] for name in ins},
        provenance={**vjp.provenance, "ad": "reverse_mode_uhf_f12_pair_project_ab"},
    )


def _shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        dimensions=("n_obs", "n_oa", "n_ob", "n_cabs", "n_va", "n_vb"),
        simple_spaces={
            "smooth_uhf_f12_obs": "n_obs",
            "smooth_uhf_f12_oa": "n_oa",
            "smooth_uhf_f12_ob": "n_ob",
            "smooth_uhf_f12_cabs": "n_cabs",
            "smooth_uhf_f12_va": "n_va",
            "smooth_uhf_f12_vb": "n_vb",
        },
    )


def _aot_functions(backend: str) -> tuple[RuntimeAotFunction, ...]:
    obs, oa, ob, cabs, va, vb = (
        _REP_OBS,
        _REP_OA,
        _REP_OB,
        _REP_CABS,
        _REP_VA,
        _REP_VB,
    )
    programs = (
        ("uhf_f12_offdiag_fx_ss", build_uhf_f12_offdiag_fx_ss_program(obs, oa, cabs)),
        (
            "uhf_f12_offdiag_fx_ss_vjp",
            build_uhf_f12_offdiag_fx_ss_vjp_program(obs, oa, cabs),
        ),
        (
            "uhf_f12_offdiag_fx_ab",
            build_uhf_f12_offdiag_fx_ab_program(obs, oa, ob, cabs),
        ),
        (
            "uhf_f12_offdiag_fx_ab_vjp",
            build_uhf_f12_offdiag_fx_ab_vjp_program(obs, oa, ob, cabs),
        ),
        ("uhf_f12_pair_project_ss", build_uhf_f12_pair_project_ss_program(oa, va)),
        (
            "uhf_f12_pair_project_ss_vjp",
            build_uhf_f12_pair_project_ss_vjp_program(oa, va),
        ),
        (
            "uhf_f12_pair_project_ab",
            build_uhf_f12_pair_project_ab_program(oa, ob, va, vb),
        ),
        (
            "uhf_f12_pair_project_ab_vjp",
            build_uhf_f12_pair_project_ab_vjp_program(oa, ob, va, vb),
        ),
    )
    return tuple(
        RuntimeAotFunction(name, prepare_runtime_program(prog, backend=backend))
        for name, prog in programs
    )


def emit_smooth_local_f12_uhf_aot_cpu(
    *, namespace: str = "generativeqc::local_cc::smooth_local_f12_uhf_aot"
) -> str:
    """Emit dynamic-dimension C++/BLAS AOT kernels for UHF pair-local F12/UCCSD-F12b."""
    return emit_runtime_aot_cpu(
        _aot_functions("cpu"),
        _shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.smooth_local_f12_uhf (#3621); do not edit.",
    )


def emit_smooth_local_f12_uhf_aot_cuda(
    *, namespace: str = "generativeqc::local_cc::smooth_local_f12_uhf_cuda_aot"
) -> str:
    """Emit dynamic-dimension CUDA/cuBLAS AOT kernels for UHF pair-local F12/UCCSD-F12b."""
    return emit_runtime_aot_cuda(
        _aot_functions("cuda"),
        _shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.smooth_local_f12_uhf (#3621); do not edit.",
    )
