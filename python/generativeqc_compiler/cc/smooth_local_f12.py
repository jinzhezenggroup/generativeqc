"""Compiler-owned pair-local MP2-F12/3C(FIX) & local CCSD-F12b TensorIR/AOT kernels (#3605 §6.6-§6.7).

Lowers the smooth pair-local correlation-fitting projection, basis-invariant
pair-local CABS+ projector application, smooth pair/PNO-weighted CCSD-F12b
residual additions, smooth pair/PNO-weighted F12b geminal back-coupling, and
pair-local C-coupling energy contractions — together with their exact
compiler-transposed reverse-mode VJPs — to dynamic-dimension FP64 C++/BLAS and
CUDA/cuBLAS AOT headers.

Pure stdlib + ``generativeqc_compiler`` (runs under ``python -S`` at build
time). Every adjoint is derived automatically via ``transpose_program``.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.ir import Node, add, einsum, input_tensor, transpose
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
_REP_AUX = 7
_REP_RI = 6
_REP_OBS = 5
_REP_CABS = 4
_REP_OCC = 2
_REP_VIR = 3


def _spaces(
    n_aux: int,
    n_ri: int,
    n_obs: int,
    n_cabs: int,
    n_occ: int,
    n_vir: int,
) -> tuple[IndexSpace, IndexSpace, IndexSpace, IndexSpace, IndexSpace, IndexSpace]:
    for name, val in (
        ("n_aux", n_aux),
        ("n_ri", n_ri),
        ("n_obs", n_obs),
        ("n_cabs", n_cabs),
        ("n_occ", n_occ),
        ("n_vir", n_vir),
    ):
        if type(val) is not int or val < 1:
            raise ValueError(f"smooth_local_f12 requires positive {name}")
    return (
        IndexSpace("smooth_f12_aux", "auxiliary", n_aux),
        IndexSpace("smooth_f12_ri", "orbital", n_ri),
        IndexSpace("smooth_f12_obs", "orbital", n_obs),
        IndexSpace("smooth_f12_cabs", "orbital", n_cabs),
        IndexSpace("smooth_f12_occ", "occupied", n_occ),
        IndexSpace("smooth_f12_vir", "virtual", n_vir),
    )


def _src(name: str, *axes: Index, differentiable: bool = True) -> Node:
    return input_tensor(
        name,
        TensorSpec(
            axes,
            role="input",
            differentiable=differentiable,
            representation="restricted_spatial",
        ),
    )


@lru_cache(maxsize=16)
def build_pair_local_f12_fit_apply_program(n_aux: int, n_ri: int) -> Program:
    """Apply embedded smooth pair-local correlation fit ``K_ij`` to raw 3c RI block.

    Computes ``fit_loc[p, r] = sum_q k_fit[p, q] * raw_coul[q, r]``.
    """
    aux, ri, _, _, _, _ = _spaces(n_aux, n_ri, _REP_OBS, _REP_CABS, _REP_OCC, _REP_VIR)
    p, q = Index("p", aux), Index("q", aux)
    r = Index("r", ri)
    k_fit = _src("k_fit", p, q)
    raw_coul = _src("raw_coul", q, r)
    fit_loc = einsum("pq,qr->pr", k_fit, raw_coul)
    return Program(
        {"fit_loc": fit_loc},
        provenance={"method": "smooth pair-local F12 correlation fitting apply"},
    )


@lru_cache(maxsize=16)
def build_pair_local_f12_fit_apply_vjp_program(n_aux: int, n_ri: int) -> Program:
    """Derive exact reverse-mode VJP ``(bar_k_fit, bar_raw_coul)`` via TensorIR AD."""
    primal = build_pair_local_f12_fit_apply_program(n_aux, n_ri)
    vjp = transpose_program(primal, ("fit_loc",), inputs=("k_fit", "raw_coul")).program
    return Program(
        {
            "bar_k_fit": vjp.outputs["bar_k_fit"],
            "bar_raw_coul": vjp.outputs["bar_raw_coul"],
        },
        provenance={**vjp.provenance, "ad": "reverse_mode_pair_local_f12_fit_apply"},
    )


@lru_cache(maxsize=16)
def build_pair_local_cabs_project_program(n_aux: int, n_cabs: int) -> Program:
    """Apply basis-invariant symmetric pair-local CABS+ projector ``M_cabs`` to CABS slice.

    Computes ``y_cabs[p, x] = sum_y x_cabs[p, y] * m_cabs[y, x]``.
    """
    aux, _, _, cabs, _, _ = _spaces(
        n_aux, _REP_RI, _REP_OBS, n_cabs, _REP_OCC, _REP_VIR
    )
    p = Index("p", aux)
    y, x = Index("y", cabs), Index("x", cabs)
    x_cabs = _src("x_cabs", p, y)
    m_cabs = _src("m_cabs", y, x)
    y_cabs = einsum("py,yx->px", x_cabs, m_cabs)
    return Program(
        {"y_cabs": y_cabs},
        provenance={"method": "smooth pair-local basis-invariant CABS+ projector"},
    )


@lru_cache(maxsize=16)
def build_pair_local_cabs_project_vjp_program(n_aux: int, n_cabs: int) -> Program:
    """Derive exact reverse-mode VJP ``(bar_x_cabs, bar_m_cabs)`` via TensorIR AD."""
    primal = build_pair_local_cabs_project_program(n_aux, n_cabs)
    vjp = transpose_program(primal, ("y_cabs",), inputs=("x_cabs", "m_cabs")).program
    return Program(
        {
            "bar_x_cabs": vjp.outputs["bar_x_cabs"],
            "bar_m_cabs": vjp.outputs["bar_m_cabs"],
        },
        provenance={**vjp.provenance, "ad": "reverse_mode_pair_local_cabs_project"},
    )


@lru_cache(maxsize=16)
def build_pair_local_f12_res_program(
    n_occ: int, n_vir: int, *, diagonal: bool
) -> Program:
    """Smooth pair/PNO-weighted CCSD-F12b residual additions (Knizia Eqs. 3.23, 4.123-4.124).

    Applies the smooth pair weight ``w_pair`` and symmetric virtual PNO projector
    ``p_vir[a, b]`` to the pair-local ``V_vv``, ``C_vv``, ``V_vo``, and ``V_ov``
    blocks before forming the fixed-cusp residual additions. Reduces identically
    to canonical ``fixed_pair_cc_residual`` when ``w_pair = 1`` and ``p_vir = I``.
    """
    if type(diagonal) is not bool:
        raise ValueError("diagonal must be a bool")
    _, _, _, _, occ, vir = _spaces(_REP_AUX, _REP_RI, _REP_OBS, _REP_CABS, n_occ, n_vir)
    k = Index("k", occ)
    a, c, d = Index("a", vir), Index("c", vir), Index("d", vir)
    w_pair = _src("w_pair")
    p_vir = _src("p_vir", a, c)
    t1 = _src("t1", k, a)
    vv = _src("v_vv", c, d)
    ov = _src("v_ov", k, c)
    vo = _src("v_vo", c, k)
    c_vv = _src("fock_coupling_vv", c, d)
    m = _src("select_m", k, differentiable=False)

    # Project pair-local virtual blocks through symmetric smooth PNO projector p_vir.
    vv_p = einsum("ac,cb->ab", p_vir, einsum("cd,bd->cb", vv, p_vir))
    c_p = einsum("ac,cb->ab", p_vir, einsum("cd,bd->cb", c_vv, p_vir))
    ov_p = einsum("kc,bc->kb", ov, p_vir)
    vo_p = einsum("ac,ck->ak", p_vir, vo)

    raw_src = add(
        vv_p,
        c_p,
        einsum("ak,kb->ab", vo_p, t1),
        einsum("ka,kb->ab", t1, ov_p),
        coefficients=(1, 1, -1, -1),
    )
    src = einsum(",ab->ab", w_pair, raw_src)
    vo_w = einsum(",ak->ak", w_pair, vo_p)
    ov_w = einsum(",kb->kb", w_pair, ov_p)

    if diagonal:
        outputs = {
            "doubles_mn": add(src, coefficients=(Fraction(1, 2),)),
            "singles_m": add(
                einsum("ak,k->a", vo_w, m), coefficients=(Fraction(1, 2),)
            ),
        }
    else:
        n = _src("select_n", k, differentiable=False)
        outputs = {
            "doubles_mn": add(
                src,
                transpose(src, (1, 0)),
                coefficients=(Fraction(3, 8), Fraction(1, 8)),
            ),
            "singles_m": add(
                einsum("ak,k->a", vo_w, n),
                einsum("ka,k->a", ov_w, n),
                coefficients=(Fraction(5, 8), Fraction(-1, 8)),
            ),
            "singles_n": add(
                einsum("ak,k->a", vo_w, m),
                einsum("ka,k->a", ov_w, m),
                coefficients=(Fraction(-1, 8), Fraction(5, 8)),
            ),
        }
    return Program(
        outputs,
        provenance={
            "method": "smooth pair-local CCSD-F12b residual additions",
            "diagonal": diagonal,
        },
    )


@lru_cache(maxsize=16)
def build_pair_local_f12_res_vjp_program(
    n_occ: int, n_vir: int, *, diagonal: bool
) -> Program:
    """Derive exact reverse-mode VJP of smooth pair-local CCSD-F12b residuals."""
    primal = build_pair_local_f12_res_program(n_occ, n_vir, diagonal=diagonal)
    outs = (
        ("doubles_mn", "singles_m")
        if diagonal
        else ("doubles_mn", "singles_m", "singles_n")
    )
    ins = ("w_pair", "p_vir", "t1", "v_vv", "v_ov", "v_vo", "fock_coupling_vv")
    vjp = transpose_program(primal, outs, inputs=ins).program
    return Program(
        {f"bar_{name}": vjp.outputs[f"bar_{name}"] for name in ins},
        provenance={**vjp.provenance, "ad": "reverse_mode_pair_local_f12_res"},
    )


@lru_cache(maxsize=16)
def build_pair_local_f12b_back_coupling_program(n_occ: int, n_vir: int) -> Program:
    """Smooth pair/PNO-weighted CCSD-F12b geminal back-coupling R_mn^ij (Knizia Eq. 4.127).

    Reduces identically to canonical ``f12b_geminal_back_coupling`` when
    ``w_pair = 1`` and ``p_vir = I``.
    """
    _, _, _, _, occ, vir = _spaces(_REP_AUX, _REP_RI, _REP_OBS, _REP_CABS, n_occ, n_vir)
    i, j = Index("i", occ), Index("j", occ)
    a, b, c, d = Index("a", vir), Index("b", vir), Index("c", vir), Index("d", vir)
    w_pair = _src("w_pair")
    p_vir = _src("p_vir", a, c)
    t1 = _src("t1", i, a)
    t2 = _src("t2", i, j, a, b)
    vv = _src("v_vv", c, d)
    ov = _src("v_ov", i, c)
    vo = _src("v_vo", c, j)

    vv_p = einsum("ac,cb->ab", p_vir, einsum("cd,bd->cb", vv, p_vir))
    ov_p = einsum("ic,bc->ib", ov, p_vir)
    vo_p = einsum("ac,cj->aj", p_vir, vo)

    connected = einsum("ab,ijab->ij", vv_p, t2)
    occupied_virtual = add(ov_p, einsum("ia,ab->ib", t1, vv_p))
    raw_bc = add(
        connected,
        einsum("ib,jb->ij", occupied_virtual, t1),
        einsum("ia,aj->ij", t1, vo_p),
    )
    bc = einsum(",ij->ij", w_pair, raw_bc)
    return Program(
        {"back_coupling": bc},
        provenance={"method": "smooth pair-local CCSD-F12b geminal back-coupling"},
    )


@lru_cache(maxsize=16)
def build_pair_local_f12b_back_coupling_vjp_program(n_occ: int, n_vir: int) -> Program:
    """Derive exact reverse-mode VJP of smooth pair-local F12b back-coupling."""
    primal = build_pair_local_f12b_back_coupling_program(n_occ, n_vir)
    ins = ("w_pair", "p_vir", "t1", "t2", "v_vv", "v_ov", "v_vo")
    vjp = transpose_program(primal, ("back_coupling",), inputs=ins).program
    return Program(
        {f"bar_{name}": vjp.outputs[f"bar_{name}"] for name in ins},
        provenance={
            **vjp.provenance,
            "ad": "reverse_mode_pair_local_f12b_back_coupling",
        },
    )


@lru_cache(maxsize=16)
def build_pair_local_f12_c_energy_program(n_vir: int, *, diagonal: bool) -> Program:
    """Smooth pair/PNO-weighted C_vv * t2 geminal coupling energy for one pair."""
    if type(diagonal) is not bool:
        raise ValueError("diagonal must be a bool")
    _, _, _, _, _, vir = _spaces(
        _REP_AUX, _REP_RI, _REP_OBS, _REP_CABS, _REP_OCC, n_vir
    )
    a, b, c, d = Index("a", vir), Index("b", vir), Index("c", vir), Index("d", vir)
    w_pair = _src("w_pair")
    p_vir = _src("p_vir", a, c)
    c_vv = _src("c_vv", c, d)
    t2_ij = _src("t2_ij", a, b)

    c_p = einsum("ac,cb->ab", p_vir, einsum("cd,bd->cb", c_vv, p_vir))
    if diagonal:
        raw_e = add(einsum("ab,ab->", c_p, t2_ij), coefficients=(Fraction(1, 2),))
    else:
        w_t2 = add(
            t2_ij,
            transpose(t2_ij, (1, 0)),
            coefficients=(Fraction(5, 4), Fraction(-1, 4)),
        )
        raw_e = einsum("ab,ab->", c_p, w_t2)
    energy = einsum(",->", w_pair, raw_e)
    return Program(
        {"energy": energy},
        provenance={
            "method": "smooth pair-local F12b C*t2 coupling energy",
            "diagonal": diagonal,
        },
    )


@lru_cache(maxsize=16)
def build_pair_local_f12_c_energy_vjp_program(n_vir: int, *, diagonal: bool) -> Program:
    """Derive exact reverse-mode VJP of smooth pair-local C*t2 coupling energy."""
    primal = build_pair_local_f12_c_energy_program(n_vir, diagonal=diagonal)
    ins = ("w_pair", "p_vir", "c_vv", "t2_ij")
    vjp = transpose_program(primal, ("energy",), inputs=ins).program
    return Program(
        {f"bar_{name}": vjp.outputs[f"bar_{name}"] for name in ins},
        provenance={**vjp.provenance, "ad": "reverse_mode_pair_local_f12_c_energy"},
    )


@lru_cache(maxsize=16)
def build_pair_local_f12_offdiag_fx_program(
    n_obs: int, n_occ: int, n_cabs: int
) -> Program:
    """Off-diagonal occupied Fock-X coupling for rotation-invariant 3C(FIX) (#3621 §2a).

    For an unordered pair ``i < k`` of active occupied orbitals and an active
    spectator orbital ``j``, evaluates the three-index off-diagonal Fock-X term
    missing from single-pair diagonal-Fock 3C(FIX) functionals:

        E_fx(i, k, j) = -F_ik * w_ij * w_kj * (7/8 * X_{kj,ij} + 1/8 * X_{kj,ji})

    where ``X_{kj,ij} = <kj|f^2|ij> - <gem_kj, gem_ij>_{OBS+OC+CO}`` and
    ``X_{kj,ji} = <kj|f^2|ji> - <gem_kj, gem_ij^T>_{OBS+OC+CO}`` use the full
    occupied space ``0..n_occ`` (including frozen core) in the RI projector Q_12.
    Restores exact active occupied-orbital rotation invariance in full support.
    """
    _, _, obs, cabs, occ, _ = _spaces(_REP_AUX, _REP_RI, n_obs, n_cabs, n_occ, _REP_VIR)
    p, q = Index("p", obs), Index("q", obs)
    m = Index("m", occ)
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
    comb = add(x_dir, x_exch, coefficients=(Fraction(-7, 8), Fraction(-1, 8)))
    scale = einsum(",->", f_ik, einsum(",->", w_ij, w_kj))
    energy = einsum(",->", scale, comb)
    return Program(
        {"energy": energy},
        provenance={
            "method": "smooth pair-local 3C(FIX) off-diagonal occupied Fock-X coupling",
        },
    )


@lru_cache(maxsize=16)
def build_pair_local_f12_offdiag_fx_vjp_program(
    n_obs: int, n_occ: int, n_cabs: int
) -> Program:
    """Derive exact reverse-mode VJP of the off-diagonal occupied Fock-X coupling."""
    primal = build_pair_local_f12_offdiag_fx_program(n_obs, n_occ, n_cabs)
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
        provenance={**vjp.provenance, "ad": "reverse_mode_pair_local_f12_offdiag_fx"},
    )


@lru_cache(maxsize=16)
def build_pair_local_f12_anchored_singles_program(n_vir: int) -> Program:
    """Dimensionally consistent anchored singles residual for one occupied orbital (#3621 §2b).

    Computes ``r1_loc[a] = (I - p_vir)[a, b] * (kappa * t1[b]) + p_vir[a, b] * r1_tot[b]``
    using positive energy scale ``kappa`` (Eh) matching the positive virtual-occupied gap
    sign convention of ``r1_tot`` (``+(eps_a - f_ii) * t1[a]``). Reduces identically to
    ``r1_tot`` at ``p_vir = I`` and enforces ``t1 = 0`` with Jacobian ``kappa * I`` at
    ``p_vir = 0``.
    """
    _, _, _, _, _, vir = _spaces(
        _REP_AUX, _REP_RI, _REP_OBS, _REP_CABS, _REP_OCC, n_vir
    )
    a, b = Index("a", vir), Index("b", vir)
    kappa = _src("kappa", differentiable=False)
    p_vir = _src("p_vir", a, b)
    t1_i = _src("t1_i", b)
    r1_tot_i = _src("r1_tot_i", b)

    kappa_t1 = einsum(",b->b", kappa, t1_i)
    diff = add(r1_tot_i, kappa_t1, coefficients=(1, -1))
    r1_loc = add(kappa_t1, einsum("ab,b->a", p_vir, diff))
    return Program(
        {"r1_loc": r1_loc},
        provenance={
            "method": "smooth pair-local CCSD-F12b dimensionally consistent anchored singles",
        },
    )


@lru_cache(maxsize=16)
def build_pair_local_f12_anchored_singles_vjp_program(n_vir: int) -> Program:
    """Derive exact reverse-mode VJP of the anchored singles residual."""
    primal = build_pair_local_f12_anchored_singles_program(n_vir)
    ins = ("p_vir", "t1_i", "r1_tot_i")
    vjp = transpose_program(primal, ("r1_loc",), inputs=ins).program
    return Program(
        {f"bar_{name}": vjp.outputs[f"bar_{name}"] for name in ins},
        provenance={
            **vjp.provenance,
            "ad": "reverse_mode_pair_local_f12_anchored_singles",
        },
    )


def _shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        dimensions=("n_aux", "n_ri", "n_obs", "n_cabs", "n_occ", "n_vir"),
        simple_spaces={
            "smooth_f12_aux": "n_aux",
            "smooth_f12_ri": "n_ri",
            "smooth_f12_obs": "n_obs",
            "smooth_f12_cabs": "n_cabs",
            "smooth_f12_occ": "n_occ",
            "smooth_f12_vir": "n_vir",
        },
    )


def _aot_functions(backend: str) -> tuple[RuntimeAotFunction, ...]:
    a, r, obs, c, o, v = (
        _REP_AUX,
        _REP_RI,
        _REP_OBS,
        _REP_CABS,
        _REP_OCC,
        _REP_VIR,
    )
    programs = (
        ("pair_local_f12_fit_apply", build_pair_local_f12_fit_apply_program(a, r)),
        (
            "pair_local_f12_fit_apply_vjp",
            build_pair_local_f12_fit_apply_vjp_program(a, r),
        ),
        ("pair_local_cabs_project", build_pair_local_cabs_project_program(a, c)),
        (
            "pair_local_cabs_project_vjp",
            build_pair_local_cabs_project_vjp_program(a, c),
        ),
        (
            "pair_local_f12_res_diag",
            build_pair_local_f12_res_program(o, v, diagonal=True),
        ),
        (
            "pair_local_f12_res_diag_vjp",
            build_pair_local_f12_res_vjp_program(o, v, diagonal=True),
        ),
        (
            "pair_local_f12_res_offdiag",
            build_pair_local_f12_res_program(o, v, diagonal=False),
        ),
        (
            "pair_local_f12_res_offdiag_vjp",
            build_pair_local_f12_res_vjp_program(o, v, diagonal=False),
        ),
        (
            "pair_local_f12b_back_coupling",
            build_pair_local_f12b_back_coupling_program(o, v),
        ),
        (
            "pair_local_f12b_back_coupling_vjp",
            build_pair_local_f12b_back_coupling_vjp_program(o, v),
        ),
        (
            "pair_local_f12_c_energy_diag",
            build_pair_local_f12_c_energy_program(v, diagonal=True),
        ),
        (
            "pair_local_f12_c_energy_diag_vjp",
            build_pair_local_f12_c_energy_vjp_program(v, diagonal=True),
        ),
        (
            "pair_local_f12_c_energy_offdiag",
            build_pair_local_f12_c_energy_program(v, diagonal=False),
        ),
        (
            "pair_local_f12_c_energy_offdiag_vjp",
            build_pair_local_f12_c_energy_vjp_program(v, diagonal=False),
        ),
        (
            "pair_local_f12_offdiag_fx",
            build_pair_local_f12_offdiag_fx_program(obs, o, c),
        ),
        (
            "pair_local_f12_offdiag_fx_vjp",
            build_pair_local_f12_offdiag_fx_vjp_program(obs, o, c),
        ),
        (
            "pair_local_f12_anchored_singles",
            build_pair_local_f12_anchored_singles_program(v),
        ),
        (
            "pair_local_f12_anchored_singles_vjp",
            build_pair_local_f12_anchored_singles_vjp_program(v),
        ),
    )
    return tuple(
        RuntimeAotFunction(name, prepare_runtime_program(prog, backend=backend))
        for name, prog in programs
    )


def emit_smooth_local_f12_aot_cpu(
    *, namespace: str = "generativeqc::local_cc::smooth_local_f12_aot"
) -> str:
    """Emit dynamic-dimension C++/BLAS AOT kernels for smooth pair-local F12/CCSD-F12b."""
    return emit_runtime_aot_cpu(
        _aot_functions("cpu"),
        _shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.smooth_local_f12 (#3605); do not edit.",
    )


def emit_smooth_local_f12_aot_cuda(
    *, namespace: str = "generativeqc::local_cc::smooth_local_f12_cuda_aot"
) -> str:
    """Emit dynamic-dimension CUDA/cuBLAS AOT kernels for smooth pair-local F12/CCSD-F12b."""
    return emit_runtime_aot_cuda(
        _aot_functions("cuda"),
        _shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.smooth_local_f12 (#3605); do not edit.",
    )
