"""Compiler-owned UHF CCSD-F12b residual, energy coupling, AD, and AOT lowering.

Complements :mod:`generativeqc_compiler.cc.f12_residual` (RHF) for spin-blocked
open-shell fixed-cusp UCCSD-F12b: expresses the exact same-spin (aa/bb) and
opposite-spin (ab) F12 singles/doubles residual additions and F12b energy
couplings in TensorIR, derives all Lambda-transpose and source-pullback VJPs
via :func:`transpose_program`, and lowers both CPU/BLAS and CUDA/cuBLAS AOT
headers for arbitrary runtime orbital dimensions.
"""

from __future__ import annotations

from fractions import Fraction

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

from .f12_residual import assert_virtual_bounded

_REP_OCC = 2
_REP_VIR = 3
_REP_OA = 2
_REP_OB = 3
_REP_VA = 5
_REP_VB = 4


def _src(name: str, *axes: Index) -> Node:
    return input_tensor(
        name,
        TensorSpec(
            axes, role="input", differentiable=True, representation="spin_orbital"
        ),
    )


def uccsd_f12_same_spin_residual(occ: int, vir: int) -> Program:
    """Same-spin (aa or bb) fixed-cusp F12b singles and doubles residual additions."""
    if any(type(n) is not int or n < 1 for n in (occ, vir)):
        raise ValueError("positive occupied and virtual spaces required")
    o = IndexSpace("occupied", "occupied", occ)
    v = IndexSpace("virtual", "virtual", vir)
    i, j, k = Index("i", o), Index("j", o), Index("k", o)
    a, b = Index("a", v), Index("b", v)
    t1 = _src("t1", k, a)
    c_ss = _src("c_ss", i, j, a, b)
    v_ss = _src("v_ss", i, j, a, b)
    v_vo_ss = _src("v_vo_ss", i, j, a, k)
    r1_f12 = einsum("ijaj->ia", v_vo_ss)
    r2_f12 = add(
        c_ss,
        v_ss,
        einsum("ijak,kb->ijab", v_vo_ss, t1),
        einsum("ijbk,ka->ijab", v_vo_ss, t1),
        coefficients=(1, 1, -1, 1),
    )
    return Program(
        {"r1_f12": r1_f12, "r2_f12": r2_f12},
        provenance={"operation": "UCCSD-F12b same-spin residual additions"},
    )


def uccsd_f12_same_spin_energy(occ: int, vir: int) -> Program:
    """Same-spin (aa or bb) F12b energy couplings (C, V_vv, singles)."""
    if any(type(n) is not int or n < 1 for n in (occ, vir)):
        raise ValueError("positive occupied and virtual spaces required")
    o = IndexSpace("occupied", "occupied", occ)
    v = IndexSpace("virtual", "virtual", vir)
    i, j, k = Index("i", o), Index("j", o), Index("k", o)
    a, b = Index("a", v), Index("b", v)
    t1 = _src("t1", i, a)
    t2 = _src("t2", i, j, a, b)
    c_ss = _src("c_ss", i, j, a, b)
    v_ss = _src("v_ss", i, j, a, b)
    v_vo_ss = _src("v_vo_ss", i, j, a, k)
    tau = add(
        t2,
        einsum("ia,jb->ijab", t1, t1),
        einsum("ib,ja->ijab", t1, t1),
        coefficients=(1, 1, -1),
    )
    r1_f12 = einsum("ijaj->ia", v_vo_ss)
    return Program(
        {
            "e_c": einsum("ijab,ijab->", t2, c_ss, coefficient=Fraction(1, 4)),
            "e_v": einsum("ijab,ijab->", tau, v_ss, coefficient=Fraction(1, 4)),
            "e_s": einsum("ia,ia->", r1_f12, t1),
        },
        provenance={"operation": "UCCSD-F12b same-spin energy couplings"},
    )


def uccsd_f12_opp_spin_residual(oa: int, ob: int, va: int, vb: int) -> Program:
    """Opposite-spin (ab) fixed-cusp F12b singles and doubles residual additions."""
    if any(type(n) is not int or n < 1 for n in (oa, ob, va, vb)):
        raise ValueError("positive alpha/beta occupied and virtual spaces required")
    sa = IndexSpace("oa", "occupied", oa, spin="alpha")
    sb = IndexSpace("ob", "occupied", ob, spin="beta")
    wa = IndexSpace("va", "virtual", va, spin="alpha")
    wb = IndexSpace("vb", "virtual", vb, spin="beta")
    i, k = Index("i", sa), Index("k", sa)
    j, l = Index("j", sb), Index("l", sb)
    a, b = Index("a", wa), Index("b", wb)
    t1a = _src("t1a", i, a)
    t1b = _src("t1b", j, b)
    c_ab = _src("c_ab", i, j, a, b)
    v_ab = _src("v_ab", i, j, a, b)
    v_vo_ab = _src("v_vo_ab", i, j, a, l)
    v_ov_ab = _src("v_ov_ab", i, j, k, b)
    r1a_f12 = einsum("ijaj->ia", v_vo_ab)
    r1b_f12 = einsum("ijib->jb", v_ov_ab)
    r2ab_f12 = add(
        c_ab,
        v_ab,
        einsum("ijal,lb->ijab", v_vo_ab, t1b),
        einsum("ijkb,ka->ijab", v_ov_ab, t1a),
        coefficients=(1, 1, -1, -1),
    )
    return Program(
        {"r1a_f12": r1a_f12, "r1b_f12": r1b_f12, "r2ab_f12": r2ab_f12},
        provenance={"operation": "UCCSD-F12b opposite-spin residual additions"},
    )


def uccsd_f12_opp_spin_energy(oa: int, ob: int, va: int, vb: int) -> Program:
    """Opposite-spin (ab) F12b energy couplings (C, V_vv, singles)."""
    if any(type(n) is not int or n < 1 for n in (oa, ob, va, vb)):
        raise ValueError("positive alpha/beta occupied and virtual spaces required")
    sa = IndexSpace("oa", "occupied", oa, spin="alpha")
    sb = IndexSpace("ob", "occupied", ob, spin="beta")
    wa = IndexSpace("va", "virtual", va, spin="alpha")
    wb = IndexSpace("vb", "virtual", vb, spin="beta")
    i, k = Index("i", sa), Index("k", sa)
    j, l = Index("j", sb), Index("l", sb)
    a, b = Index("a", wa), Index("b", wb)
    t1a = _src("t1a", i, a)
    t1b = _src("t1b", j, b)
    t2ab = _src("t2ab", i, j, a, b)
    c_ab = _src("c_ab", i, j, a, b)
    v_ab = _src("v_ab", i, j, a, b)
    v_vo_ab = _src("v_vo_ab", i, j, a, l)
    v_ov_ab = _src("v_ov_ab", i, j, k, b)
    tau_ab = add(t2ab, einsum("ia,jb->ijab", t1a, t1b))
    r1a_f12 = einsum("ijaj->ia", v_vo_ab)
    r1b_f12 = einsum("ijib->jb", v_ov_ab)
    return Program(
        {
            "e_c": einsum("ijab,ijab->", t2ab, c_ab),
            "e_v": einsum("ijab,ijab->", tau_ab, v_ab),
            "e_s": add(
                einsum("ia,ia->", r1a_f12, t1a), einsum("jb,jb->", r1b_f12, t1b)
            ),
        },
        provenance={"operation": "UCCSD-F12b opposite-spin energy couplings"},
    )


def _same_spin_functions(backend: str) -> tuple[RuntimeAotFunction, ...]:
    res = uccsd_f12_same_spin_residual(_REP_OCC, _REP_VIR)
    res_vjp = transpose_program(res, ("r1_f12", "r2_f12")).program
    ene = uccsd_f12_same_spin_energy(_REP_OCC, _REP_VIR)
    ene_vjp = transpose_program(ene, ("e_c", "e_v", "e_s")).program
    out = []
    for name, prog in (
        ("ucc_f12_ss_res", res),
        ("ucc_f12_ss_res_vjp", res_vjp),
        ("ucc_f12_ss_ene", ene),
        ("ucc_f12_ss_ene_vjp", ene_vjp),
    ):
        prep = prepare_runtime_program(prog, backend=backend)
        assert_virtual_bounded(prep)
        out.append(RuntimeAotFunction(name, prep))
    return tuple(out)


def _opp_spin_functions(backend: str) -> tuple[RuntimeAotFunction, ...]:
    res = uccsd_f12_opp_spin_residual(_REP_OA, _REP_OB, _REP_VA, _REP_VB)
    res_vjp = transpose_program(res, ("r1a_f12", "r1b_f12", "r2ab_f12")).program
    ene = uccsd_f12_opp_spin_energy(_REP_OA, _REP_OB, _REP_VA, _REP_VB)
    ene_vjp = transpose_program(ene, ("e_c", "e_v", "e_s")).program
    out = []
    for name, prog in (
        ("ucc_f12_ab_res", res),
        ("ucc_f12_ab_res_vjp", res_vjp),
        ("ucc_f12_ab_ene", ene),
        ("ucc_f12_ab_ene_vjp", ene_vjp),
    ):
        prep = prepare_runtime_program(prog, backend=backend)
        assert_virtual_bounded(prep)
        out.append(RuntimeAotFunction(name, prep))
    return tuple(out)


def emit_uccsd_f12_ss_aot_cpu(
    *, namespace: str = "generativeqc::f12::ucc_f12_ss_aot"
) -> str:
    """Emit dynamic-dimension CPU/BLAS AOT kernels for same-spin UCCSD-F12b residual/energy + VJP."""
    spec = RuntimeShapeSpec.from_spaces(
        dimensions=("occ", "vir"),
        simple_spaces={"occupied": "occ", "virtual": "vir"},
    )
    return emit_runtime_aot_cpu(
        _same_spin_functions("cpu"),
        spec,
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.uccsd_f12_residual; do not edit.",
    )


def emit_uccsd_f12_ss_aot_cuda(
    *, namespace: str = "generativeqc::f12::ucc_f12_ss_cuda_aot"
) -> str:
    """Emit dynamic-dimension CUDA/cuBLAS AOT kernels for same-spin UCCSD-F12b residual/energy + VJP."""
    spec = RuntimeShapeSpec.from_spaces(
        dimensions=("occ", "vir"),
        simple_spaces={"occupied": "occ", "virtual": "vir"},
    )
    return emit_runtime_aot_cuda(
        _same_spin_functions("cuda"),
        spec,
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.uccsd_f12_residual; do not edit.",
    )


def emit_uccsd_f12_ab_aot_cpu(
    *, namespace: str = "generativeqc::f12::ucc_f12_ab_aot"
) -> str:
    """Emit dynamic-dimension CPU/BLAS AOT kernels for opp-spin UCCSD-F12b residual/energy + VJP."""
    spec = RuntimeShapeSpec.from_spaces(
        dimensions=("oa", "ob", "va", "vb"),
        simple_spaces={"oa": "oa", "ob": "ob", "va": "va", "vb": "vb"},
    )
    return emit_runtime_aot_cpu(
        _opp_spin_functions("cpu"),
        spec,
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.uccsd_f12_residual; do not edit.",
    )


def emit_uccsd_f12_ab_aot_cuda(
    *, namespace: str = "generativeqc::f12::ucc_f12_ab_cuda_aot"
) -> str:
    """Emit dynamic-dimension CUDA/cuBLAS AOT kernels for opp-spin UCCSD-F12b residual/energy + VJP."""
    spec = RuntimeShapeSpec.from_spaces(
        dimensions=("oa", "ob", "va", "vb"),
        simple_spaces={"oa": "oa", "ob": "ob", "va": "va", "vb": "vb"},
    )
    return emit_runtime_aot_cuda(
        _opp_spin_functions("cuda"),
        spec,
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.uccsd_f12_residual; do not edit.",
    )
