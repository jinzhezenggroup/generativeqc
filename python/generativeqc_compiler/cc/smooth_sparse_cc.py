"""Compiler-owned localized sparse DLPNO-CCSD TensorIR & AOT kernels (#3605 §6.3-§6.5).

Lowers the localized pair/orbital-space DF-CCSD dressing, X-intermediate,
singles virtual dressing, F_vv update, PP ladder, Coulomb ring, cross-pair PNO
transfer, and exchange ring contractions — together with their exact
compiler-transposed reverse-mode VJPs — to dynamic-dimension FP64 C++/BLAS and
CUDA/cuBLAS AOT headers.

Pure stdlib + ``generativeqc_compiler`` (runs under ``python -S`` at build
time). Zero manual VJP hand-derivation: every adjoint is produced by
``transpose_program`` over the primal TensorIR graph.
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

# Pairwise-distinct representative dimensions for unambiguous RuntimeShapeSpec lowering.
_REP_AUX = 7
_REP_OCC_LOC = 3
_REP_PNO_P = 5
_REP_PNO_Q = 4


def _spaces(
    n_aux: int, n_occ_loc: int, n_pno_p: int, n_pno_q: int
) -> tuple[IndexSpace, IndexSpace, IndexSpace, IndexSpace]:
    for name, val in (
        ("n_aux", n_aux),
        ("n_occ_loc", n_occ_loc),
        ("n_pno_p", n_pno_p),
        ("n_pno_q", n_pno_q),
    ):
        if type(val) is not int or val < 1:
            raise ValueError(f"smooth_sparse_cc requires positive {name}")
    return (
        IndexSpace("sparse_cc_aux", "auxiliary", n_aux),
        IndexSpace("sparse_cc_occ_loc", "occupied", n_occ_loc),
        IndexSpace("sparse_cc_pno_p", "virtual", n_pno_p),
        IndexSpace("sparse_cc_pno_q", "virtual", n_pno_q),
    )


@lru_cache(maxsize=16)
def build_sparse_cc_pair_x_block_program(n_aux: int, n_pno_p: int) -> Program:
    """Build pair-local spin-adapted X intermediates in pair PNO basis.

    Given ``b_ov_q[p, b] = (B_ov[p, occ_b] Q_p)[b]`` and coupled doubles
    ``t_c[a, b]``, computes:
        ``u_c[a, b] = 2 t_c[a, b] - t_c[b, a]``
        ``x_dir[p, a] = sum_b b_ov_q[p, b] * u_c[a, b]``
        ``x_rev[p, a] = sum_b b_ov_q[p, b] * u_c[b, a]``
    """
    aux, _, pno_p, _ = _spaces(n_aux, _REP_OCC_LOC, n_pno_p, _REP_PNO_Q)
    p = Index("p", aux)
    a, b = Index("a", pno_p), Index("b", pno_p)
    b_ov_q = input_tensor(
        "b_ov_q", TensorSpec((p, b), role="input", differentiable=True)
    )
    t_c = input_tensor("t_c", TensorSpec((a, b), role="input", differentiable=True))

    u_c = add(t_c, transpose(t_c, (1, 0)), coefficients=(2, -1))
    x_dir = einsum("pb,ab->pa", b_ov_q, u_c)
    x_rev = einsum("pb,ba->pa", b_ov_q, u_c)
    return Program(
        {"x_dir": x_dir, "x_rev": x_rev},
        provenance={"method": "smooth sparse CCSD pair-local X intermediate"},
    )


@lru_cache(maxsize=16)
def build_sparse_cc_pair_x_block_vjp_program(n_aux: int, n_pno_p: int) -> Program:
    """Derive exact reverse-mode VJP ``(bar_b_ov_q, bar_t_c)`` via TensorIR AD."""
    primal = build_sparse_cc_pair_x_block_program(n_aux, n_pno_p)
    vjp = transpose_program(
        primal, ("x_dir", "x_rev"), inputs=("b_ov_q", "t_c")
    ).program
    return Program(
        {"bar_b_ov_q": vjp.outputs["bar_b_ov_q"], "bar_t_c": vjp.outputs["bar_t_c"]},
        provenance={**vjp.provenance, "ad": "reverse_mode_sparse_cc_pair_x_block"},
    )


@lru_cache(maxsize=16)
def build_sparse_cc_pair_dress_bvv_program(
    n_aux: int, n_occ_loc: int, n_pno_p: int
) -> Program:
    """Build T1-dressed pair-local 3-index VV block in pair PNO basis.

    Computes ``bt_vv[p, a, b] = b_vv0[p, a, b] - sum_k t1_q[k, a] * b_ov_q[p, k, b]``
    restricted strictly to active local auxiliaries and active neighbor orbitals.
    """
    aux, occ, pno_p, _ = _spaces(n_aux, n_occ_loc, n_pno_p, _REP_PNO_Q)
    p = Index("p", aux)
    k = Index("k", occ)
    a, b = Index("a", pno_p), Index("b", pno_p)
    b_vv0 = input_tensor(
        "b_vv0", TensorSpec((p, a, b), role="input", differentiable=True)
    )
    t1_q = input_tensor("t1_q", TensorSpec((k, a), role="input", differentiable=True))
    b_ov_q = input_tensor(
        "b_ov_q", TensorSpec((p, k, b), role="input", differentiable=True)
    )

    dress = einsum("ka,pkb->pab", t1_q, b_ov_q)
    bt_vv = add(b_vv0, dress, coefficients=(1, -1))
    return Program(
        {"bt_vv": bt_vv},
        provenance={"method": "smooth sparse CCSD pair-local T1-dressed B_vv"},
    )


@lru_cache(maxsize=16)
def build_sparse_cc_pair_dress_bvv_vjp_program(
    n_aux: int, n_occ_loc: int, n_pno_p: int
) -> Program:
    """Derive exact reverse-mode VJP ``(bar_b_vv0, bar_t1_q, bar_b_ov_q)``."""
    primal = build_sparse_cc_pair_dress_bvv_program(n_aux, n_occ_loc, n_pno_p)
    vjp = transpose_program(
        primal, ("bt_vv",), inputs=("b_vv0", "t1_q", "b_ov_q")
    ).program
    return Program(
        {
            "bar_b_vv0": vjp.outputs["bar_b_vv0"],
            "bar_t1_q": vjp.outputs["bar_t1_q"],
            "bar_b_ov_q": vjp.outputs["bar_b_ov_q"],
        },
        provenance={**vjp.provenance, "ad": "reverse_mode_sparse_cc_pair_dress_bvv"},
    )


@lru_cache(maxsize=16)
def build_sparse_cc_pair_pp_ladder_program(n_aux: int, n_pno_p: int) -> Program:
    """Build pair-local DF particle-particle ladder ``R_pp[a, b] = sum_p (bt_vv[p] T bt_vv[p]^T)``."""
    aux, _, pno_p, _ = _spaces(n_aux, _REP_OCC_LOC, n_pno_p, _REP_PNO_Q)
    p = Index("p", aux)
    a, b = Index("a", pno_p), Index("b", pno_p)
    bt_vv = input_tensor(
        "bt_vv", TensorSpec((p, a, b), role="input", differentiable=True)
    )
    t2 = input_tensor("t2", TensorSpec((a, b), role="input", differentiable=True))

    half = einsum("pac,cd->pad", bt_vv, t2)
    r_pp = einsum("pad,pbd->ab", half, bt_vv)
    return Program(
        {"r_pp": r_pp},
        provenance={"method": "smooth sparse CCSD pair-local DF PP ladder"},
    )


@lru_cache(maxsize=16)
def build_sparse_cc_pair_pp_ladder_vjp_program(n_aux: int, n_pno_p: int) -> Program:
    """Derive exact reverse-mode VJP ``(bar_bt_vv, bar_t2)`` via TensorIR AD."""
    primal = build_sparse_cc_pair_pp_ladder_program(n_aux, n_pno_p)
    vjp = transpose_program(primal, ("r_pp",), inputs=("bt_vv", "t2")).program
    return Program(
        {"bar_bt_vv": vjp.outputs["bar_bt_vv"], "bar_t2": vjp.outputs["bar_t2"]},
        provenance={**vjp.provenance, "ad": "reverse_mode_sparse_cc_pair_pp_ladder"},
    )


@lru_cache(maxsize=16)
def build_sparse_cc_pair_r1_dress_program(
    n_aux: int, n_pno_p: int, n_pno_q: int
) -> Program:
    """Project local X_pno[p, b] onto orbital diagonal PNO basis Q_ii via bt_vv_pi[p, b, u].

    Computes ``r1_i[u] = sum_{p, b} x_pno[p, b] * bt_vv_pi[p, b, u]`` in O(m_aux * r_p * r_i),
    eliminating global ``O(naux * O * V^2)`` R1 virtual-dressing GEMMs.
    """
    aux, _, pno_p, pno_q = _spaces(n_aux, _REP_OCC_LOC, n_pno_p, n_pno_q)
    p = Index("p", aux)
    b = Index("b", pno_p)
    u = Index("u", pno_q)
    x_pno = input_tensor("x_pno", TensorSpec((p, b), role="input", differentiable=True))
    bt_vv_pi = input_tensor(
        "bt_vv_pi", TensorSpec((p, b, u), role="input", differentiable=True)
    )
    r1_i = einsum("pb,pbu->u", x_pno, bt_vv_pi)
    return Program(
        {"r1_i": r1_i},
        provenance={"method": "smooth sparse CCSD pair-local R1 virtual dressing"},
    )


@lru_cache(maxsize=16)
def build_sparse_cc_pair_r1_dress_vjp_program(
    n_aux: int, n_pno_p: int, n_pno_q: int
) -> Program:
    """Derive exact reverse-mode VJP ``(bar_x_pno, bar_bt_vv_pi)``."""
    primal = build_sparse_cc_pair_r1_dress_program(n_aux, n_pno_p, n_pno_q)
    vjp = transpose_program(primal, ("r1_i",), inputs=("x_pno", "bt_vv_pi")).program
    return Program(
        {
            "bar_x_pno": vjp.outputs["bar_x_pno"],
            "bar_bt_vv_pi": vjp.outputs["bar_bt_vv_pi"],
        },
        provenance={**vjp.provenance, "ad": "reverse_mode_sparse_cc_pair_r1_dress"},
    )


@lru_cache(maxsize=16)
def build_sparse_cc_pair_coulomb_ring_program(n_aux: int, n_pno_p: int) -> Program:
    """Build pair-local Coulomb + g_voov ring ``H_coul[a, b] = sum_p xa_q[p, a] * (bvo_q[p, b] + 0.5 xb_q[p, b])``."""
    aux, _, pno_p, _ = _spaces(n_aux, _REP_OCC_LOC, n_pno_p, _REP_PNO_Q)
    p = Index("p", aux)
    a = Index("a", pno_p)
    xa_q = input_tensor("xa_q", TensorSpec((p, a), role="input", differentiable=True))
    xb_q = input_tensor("xb_q", TensorSpec((p, a), role="input", differentiable=True))
    bvo_q = input_tensor("bvo_q", TensorSpec((p, a), role="input", differentiable=True))

    y_q = add(bvo_q, xb_q, coefficients=(1, Fraction(1, 2)))
    h_coul = einsum("pa,pb->ab", xa_q, y_q)
    return Program(
        {"h_coul": h_coul},
        provenance={"method": "smooth sparse CCSD pair-local Coulomb ring"},
    )


@lru_cache(maxsize=16)
def build_sparse_cc_pair_coulomb_ring_vjp_program(n_aux: int, n_pno_p: int) -> Program:
    """Derive exact reverse-mode VJP ``(bar_xa_q, bar_xb_q, bar_bvo_q)``."""
    primal = build_sparse_cc_pair_coulomb_ring_program(n_aux, n_pno_p)
    vjp = transpose_program(
        primal, ("h_coul",), inputs=("xa_q", "xb_q", "bvo_q")
    ).program
    return Program(
        {
            "bar_xa_q": vjp.outputs["bar_xa_q"],
            "bar_xb_q": vjp.outputs["bar_xb_q"],
            "bar_bvo_q": vjp.outputs["bar_bvo_q"],
        },
        provenance={**vjp.provenance, "ad": "reverse_mode_sparse_cc_pair_coulomb_ring"},
    )


@lru_cache(maxsize=16)
def build_sparse_cc_pair_transfer_contract_program(
    n_pno_p: int, n_pno_q: int
) -> Program:
    """Build cross-pair PNO transfer contraction ``Y_p = S_{pq} M_q S_{pq}^T``."""
    _, _, pno_p, pno_q = _spaces(_REP_AUX, _REP_OCC_LOC, n_pno_p, n_pno_q)
    a = Index("a", pno_p)
    c, d = Index("c", pno_q), Index("d", pno_q)
    s_pq = input_tensor("s_pq", TensorSpec((a, c), role="input", differentiable=True))
    m_q = input_tensor("m_q", TensorSpec((c, d), role="input", differentiable=True))

    tmp = einsum("ac,cd->ad", s_pq, m_q)
    y_p = einsum("ad,bd->ab", tmp, s_pq)
    return Program(
        {"y_p": y_p},
        provenance={"method": "smooth sparse CCSD cross-pair PNO transfer contraction"},
    )


@lru_cache(maxsize=16)
def build_sparse_cc_pair_transfer_contract_vjp_program(
    n_pno_p: int, n_pno_q: int
) -> Program:
    """Derive exact reverse-mode VJP ``(bar_s_pq, bar_m_q)`` via TensorIR AD."""
    primal = build_sparse_cc_pair_transfer_contract_program(n_pno_p, n_pno_q)
    vjp = transpose_program(primal, ("y_p",), inputs=("s_pq", "m_q")).program
    return Program(
        {"bar_s_pq": vjp.outputs["bar_s_pq"], "bar_m_q": vjp.outputs["bar_m_q"]},
        provenance={
            **vjp.provenance,
            "ad": "reverse_mode_sparse_cc_pair_transfer_contract",
        },
    )


@lru_cache(maxsize=16)
def build_sparse_cc_pair_fvv_update_program(
    n_aux: int, n_pno_p: int, n_pno_q: int
) -> Program:
    """Build localized F_vv update ``dfvv_p[a, b] = -sum_{p, c} (x_q[p, c] s_qp[c, a]) b_ov_kp[p, b]``."""
    aux, _, pno_p, pno_q = _spaces(n_aux, _REP_OCC_LOC, n_pno_p, n_pno_q)
    p = Index("p", aux)
    a = Index("a", pno_p)
    c = Index("c", pno_q)
    x_q = input_tensor("x_q", TensorSpec((p, c), role="input", differentiable=True))
    s_qp = input_tensor("s_qp", TensorSpec((c, a), role="input", differentiable=True))
    b_ov_kp = input_tensor(
        "b_ov_kp", TensorSpec((p, a), role="input", differentiable=True)
    )

    x_proj = einsum("pc,ca->pa", x_q, s_qp)
    dfvv_p = einsum("pa,pb->ab", x_proj, b_ov_kp, coefficient=-1)
    return Program(
        {"dfvv_p": dfvv_p},
        provenance={"method": "smooth sparse CCSD pair-local F_vv update"},
    )


@lru_cache(maxsize=16)
def build_sparse_cc_pair_fvv_update_vjp_program(
    n_aux: int, n_pno_p: int, n_pno_q: int
) -> Program:
    """Derive exact reverse-mode VJP ``(bar_x_q, bar_s_qp, bar_b_ov_kp)``."""
    primal = build_sparse_cc_pair_fvv_update_program(n_aux, n_pno_p, n_pno_q)
    vjp = transpose_program(
        primal, ("dfvv_p",), inputs=("x_q", "s_qp", "b_ov_kp")
    ).program
    return Program(
        {
            "bar_x_q": vjp.outputs["bar_x_q"],
            "bar_s_qp": vjp.outputs["bar_s_qp"],
            "bar_b_ov_kp": vjp.outputs["bar_b_ov_kp"],
        },
        provenance={**vjp.provenance, "ad": "reverse_mode_sparse_cc_pair_fvv_update"},
    )


@lru_cache(maxsize=16)
def build_sparse_cc_pair_exchange_ring_program(n_pno_p: int, n_pno_q: int) -> Program:
    """Build cross-pair exchange ring1 (h_ij) and ring2 (h_ji) contributions in PNO bases.

    Given cross-pair transfer ``s_pq[a, c] = (Q_p^T Q_q)[a, c]``, neighbor coupled
    amplitude ``t_q[c, d]``, and projected ring kernels ``w1_qp[d, b]``, ``w2_qp[d, b]``:
        ``u_q = 2 t_q - t_q^T``
        ``h_ij[a, b] = sum_{c, d} s_pq[a, c] * (u_q[c, d] * w1_qp[d, b] - t_q[c, d] * w2_qp[d, b])``
        ``h_ji[a, b] = -sum_{c, d} s_pq[a, c] * t_q[d, c] * w2_qp[d, b]``
    """
    _, _, pno_p, pno_q = _spaces(_REP_AUX, _REP_OCC_LOC, n_pno_p, n_pno_q)
    a, b = Index("a", pno_p), Index("b", pno_p)
    c, d = Index("c", pno_q), Index("d", pno_q)
    s_pq = input_tensor("s_pq", TensorSpec((a, c), role="input", differentiable=True))
    t_q = input_tensor("t_q", TensorSpec((c, d), role="input", differentiable=True))
    w1_qp = input_tensor("w1_qp", TensorSpec((d, b), role="input", differentiable=True))
    w2_qp = input_tensor("w2_qp", TensorSpec((d, b), role="input", differentiable=True))

    t_qt = transpose(t_q, (1, 0))
    u_q = add(t_q, t_qt, coefficients=(2, -1))
    mid1 = add(
        einsum("cd,db->cb", u_q, w1_qp),
        einsum("cd,db->cb", t_q, w2_qp),
        coefficients=(1, -1),
    )
    h_ij = einsum("ac,cb->ab", s_pq, mid1)
    mid2 = einsum("cd,db->cb", t_qt, w2_qp)
    h_ji = einsum("ac,cb->ab", s_pq, mid2, coefficient=-1)
    return Program(
        {"h_ij": h_ij, "h_ji": h_ji},
        provenance={
            "method": "smooth sparse CCSD cross-pair exchange ring contraction"
        },
    )


@lru_cache(maxsize=16)
def build_sparse_cc_pair_exchange_ring_vjp_program(
    n_pno_p: int, n_pno_q: int
) -> Program:
    """Derive exact reverse-mode VJP ``(bar_s_pq, bar_t_q, bar_w1_qp, bar_w2_qp)``."""
    primal = build_sparse_cc_pair_exchange_ring_program(n_pno_p, n_pno_q)
    vjp = transpose_program(
        primal, ("h_ij", "h_ji"), inputs=("s_pq", "t_q", "w1_qp", "w2_qp")
    ).program
    return Program(
        {
            "bar_s_pq": vjp.outputs["bar_s_pq"],
            "bar_t_q": vjp.outputs["bar_t_q"],
            "bar_w1_qp": vjp.outputs["bar_w1_qp"],
            "bar_w2_qp": vjp.outputs["bar_w2_qp"],
        },
        provenance={
            **vjp.provenance,
            "ad": "reverse_mode_sparse_cc_pair_exchange_ring",
        },
    )


def _smooth_sparse_cc_shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        ("n_aux", "n_occ_loc", "n_pno_p", "n_pno_q"),
        simple_spaces={
            "sparse_cc_aux": "n_aux",
            "sparse_cc_occ_loc": "n_occ_loc",
            "sparse_cc_pno_p": "n_pno_p",
            "sparse_cc_pno_q": "n_pno_q",
        },
    )


def _smooth_sparse_cc_aot_functions(
    *, backend: str = "cpu"
) -> tuple[RuntimeAotFunction, ...]:
    return (
        RuntimeAotFunction(
            "sparse_cc_pair_x_block",
            prepare_runtime_program(
                build_sparse_cc_pair_x_block_program(_REP_AUX, _REP_PNO_P),
                backend=backend,
            ),
        ),
        RuntimeAotFunction(
            "sparse_cc_pair_x_block_vjp",
            prepare_runtime_program(
                build_sparse_cc_pair_x_block_vjp_program(_REP_AUX, _REP_PNO_P),
                backend=backend,
            ),
        ),
        RuntimeAotFunction(
            "sparse_cc_pair_dress_bvv",
            prepare_runtime_program(
                build_sparse_cc_pair_dress_bvv_program(
                    _REP_AUX, _REP_OCC_LOC, _REP_PNO_P
                ),
                backend=backend,
            ),
        ),
        RuntimeAotFunction(
            "sparse_cc_pair_dress_bvv_vjp",
            prepare_runtime_program(
                build_sparse_cc_pair_dress_bvv_vjp_program(
                    _REP_AUX, _REP_OCC_LOC, _REP_PNO_P
                ),
                backend=backend,
            ),
        ),
        RuntimeAotFunction(
            "sparse_cc_pair_pp_ladder",
            prepare_runtime_program(
                build_sparse_cc_pair_pp_ladder_program(_REP_AUX, _REP_PNO_P),
                backend=backend,
            ),
        ),
        RuntimeAotFunction(
            "sparse_cc_pair_pp_ladder_vjp",
            prepare_runtime_program(
                build_sparse_cc_pair_pp_ladder_vjp_program(_REP_AUX, _REP_PNO_P),
                backend=backend,
            ),
        ),
        RuntimeAotFunction(
            "sparse_cc_pair_r1_dress",
            prepare_runtime_program(
                build_sparse_cc_pair_r1_dress_program(_REP_AUX, _REP_PNO_P, _REP_PNO_Q),
                backend=backend,
            ),
        ),
        RuntimeAotFunction(
            "sparse_cc_pair_r1_dress_vjp",
            prepare_runtime_program(
                build_sparse_cc_pair_r1_dress_vjp_program(
                    _REP_AUX, _REP_PNO_P, _REP_PNO_Q
                ),
                backend=backend,
            ),
        ),
        RuntimeAotFunction(
            "sparse_cc_pair_coulomb_ring",
            prepare_runtime_program(
                build_sparse_cc_pair_coulomb_ring_program(_REP_AUX, _REP_PNO_P),
                backend=backend,
            ),
        ),
        RuntimeAotFunction(
            "sparse_cc_pair_coulomb_ring_vjp",
            prepare_runtime_program(
                build_sparse_cc_pair_coulomb_ring_vjp_program(_REP_AUX, _REP_PNO_P),
                backend=backend,
            ),
        ),
        RuntimeAotFunction(
            "sparse_cc_pair_transfer_contract",
            prepare_runtime_program(
                build_sparse_cc_pair_transfer_contract_program(_REP_PNO_P, _REP_PNO_Q),
                backend=backend,
            ),
        ),
        RuntimeAotFunction(
            "sparse_cc_pair_transfer_contract_vjp",
            prepare_runtime_program(
                build_sparse_cc_pair_transfer_contract_vjp_program(
                    _REP_PNO_P, _REP_PNO_Q
                ),
                backend=backend,
            ),
        ),
        RuntimeAotFunction(
            "sparse_cc_pair_fvv_update",
            prepare_runtime_program(
                build_sparse_cc_pair_fvv_update_program(
                    _REP_AUX, _REP_PNO_P, _REP_PNO_Q
                ),
                backend=backend,
            ),
        ),
        RuntimeAotFunction(
            "sparse_cc_pair_fvv_update_vjp",
            prepare_runtime_program(
                build_sparse_cc_pair_fvv_update_vjp_program(
                    _REP_AUX, _REP_PNO_P, _REP_PNO_Q
                ),
                backend=backend,
            ),
        ),
        RuntimeAotFunction(
            "sparse_cc_pair_exchange_ring",
            prepare_runtime_program(
                build_sparse_cc_pair_exchange_ring_program(_REP_PNO_P, _REP_PNO_Q),
                backend=backend,
            ),
        ),
        RuntimeAotFunction(
            "sparse_cc_pair_exchange_ring_vjp",
            prepare_runtime_program(
                build_sparse_cc_pair_exchange_ring_vjp_program(_REP_PNO_P, _REP_PNO_Q),
                backend=backend,
            ),
        ),
    )


def emit_smooth_sparse_cc_aot_cpu(
    *, namespace: str = "generativeqc::cc::smooth_sparse_cc_aot"
) -> str:
    """Emit dynamic-dimension FP64 C++/BLAS AOT header for localized sparse CCSD."""
    return emit_runtime_aot_cpu(
        _smooth_sparse_cc_aot_functions(backend="cpu"),
        _smooth_sparse_cc_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.smooth_sparse_cc; do not edit.",
    )


def emit_smooth_sparse_cc_aot_cuda(
    *, namespace: str = "generativeqc::cc::smooth_sparse_cc_cuda_aot"
) -> str:
    """Emit dynamic-dimension FP64 CUDA/cuBLAS AOT header for localized sparse CCSD."""
    return emit_runtime_aot_cuda(
        _smooth_sparse_cc_aot_functions(backend="cuda"),
        _smooth_sparse_cc_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.smooth_sparse_cc; do not edit.",
    )
