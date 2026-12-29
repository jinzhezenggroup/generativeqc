"""Dynamic-shape TensorIR AOT emitters for RHF and UHF perturbative (T) triples.

Every per-triple connected ``W``, disconnected ``V``, energy contraction, and
reverse-mode adjoint VJP is lowered from symbolic TensorIR + ``transpose_program``
through ``runtime_aot.py`` so all ``O(V^4)`` and ``O(O V^3)`` contractions execute
via BLAS/cuBLAS ``dgemm`` rather than hand-written C++ loops.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import product

from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Node,
    Program,
    TensorSpec,
    add,
    broadcast,
    divide,
    einsum,
    input_tensor,
    transpose,
    transpose_program,
)
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cuda,
    prepare_runtime_program,
)

_RHF_PERMS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)
_CYCLIC: tuple[tuple[int, int, int], ...] = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
_OCC_NAMES = ("i", "j", "k")


def _inv_perm(perm: tuple[int, int, int]) -> tuple[int, int, int]:
    return (perm.index(0), perm.index(1), perm.index(2))


def _in(name: str, *indices: Index) -> Node:
    return input_tensor(
        name, TensorSpec(tuple(indices), role="input", differentiable=True)
    )


def _broadcast_denom_3d(
    e_o_sum: Node,
    eps_0: Node,
    eps_1: Node,
    eps_2: Node,
    a: Index,
    b: Index,
    c: Index,
) -> Node:
    """Build ``denom[a, b, c] = e_o_sum - eps_0[a] - eps_1[b] - eps_2[c]``."""
    e_abc = broadcast(e_o_sum, (a, b, c), ())
    ea = broadcast(eps_0, (a, b, c), (0,))
    eb = broadcast(eps_1, (a, b, c), (1,))
    ec = broadcast(eps_2, (a, b, c), (2,))
    return add(e_abc, ea, eb, ec, coefficients=(1, -1, -1, -1))


def build_rhf_triple_ijk_program(n_occ: int, n_vir: int) -> Program:
    """Build canonical RHF (T) per-triple ``(i, j, k)`` TensorIR energy program.

    Inputs are contiguous occupied slices of canonical MO tensors:
    - ``v_{i,j,k}[a, b, d] = (b d | a p)`` (pre-transposed once from ``v_vvvo``)
    - ``t2_{pq}[d, c] = t2[p, q, d, c]`` for the 6 ordered pairs ``p != q``
    - ``t2_{i,j,k}[l, a, b] = t2[p, l, a, b]``
    - ``vo_{pq}[l, c] = v_ooov[l, p, q, c]`` for the 6 ordered pairs ``p != q``
    - ``ovov_{ij,ik,jk}[a, b] = (p a | q b)``
    - ``t1_{i,j,k}[a] = t1[p, a]``
    - ``eps_v[a]`` and scalar ``e_ijk = eps_o[i] + eps_o[j] + eps_o[k]``.

    All 12 connected contractions lower directly to BLAS/cuBLAS ``dgemm``.
    """
    if any(type(d) is not int or d <= 0 for d in (n_occ, n_vir)):
        raise ValueError("n_occ and n_vir must be positive integers")
    occ_sp = IndexSpace("rhf_occ", "occupied", n_occ)
    vir_sp = IndexSpace("rhf_vir", "virtual", n_vir)
    l_idx = Index("l", occ_sp)
    a, b, c, d = (Index(n, vir_sp) for n in ("a", "b", "c", "d"))

    v_occ = {p: _in(f"v_{p}", a, b, d) for p in _OCC_NAMES}
    t2_slice = {p: _in(f"t2_{p}", l_idx, a, b) for p in _OCC_NAMES}
    t2_pair = {
        (p, q): _in(f"t2_{p}{q}", d, c)
        for p in _OCC_NAMES
        for q in _OCC_NAMES
        if p != q
    }
    vo_pair = {
        (p, q): _in(f"vo_{p}{q}", l_idx, c)
        for p in _OCC_NAMES
        for q in _OCC_NAMES
        if p != q
    }
    ovov_ij = _in("ovov_ij", a, b)
    ovov_ik = _in("ovov_ik", a, c)
    ovov_jk = _in("ovov_jk", b, c)
    t1_i = _in("t1_i", a)
    t1_j = _in("t1_j", b)
    t1_k = _in("t1_k", c)
    eps_v = _in("eps_v", a)
    e_ijk = _in("e_ijk")

    w_terms: list[Node] = []
    for perm in _RHF_PERMS:
        pi, pj, pk = (_OCC_NAMES[idx] for idx in perm)
        # w_perm[ap, bp, cp] = sum_d v_pi[ap, bp, d] * t2_pjpk[d, cp]
        #                    - sum_l t2_pi[l, ap, bp] * vo_pjpk[l, cp]
        w_v = einsum("abd,dc->abc", v_occ[pi], t2_pair[(pj, pk)])
        w_o = einsum("lab,lc->abc", t2_slice[pi], vo_pair[(pj, pk)])
        w_perm = add(w_v, w_o, coefficients=(1, -1))
        inv = _inv_perm(perm)
        w_terms.append(w_perm if inv == (0, 1, 2) else transpose(w_perm, inv))

    w_abc = add(*w_terms)
    disc_ij = einsum("ab,c->abc", ovov_ij, t1_k)
    disc_ik = einsum("ac,b->abc", ovov_ik, t1_j)
    disc_jk = einsum("bc,a->abc", ovov_jk, t1_i)
    v_abc = add(w_abc, disc_ij, disc_ik, disc_jk)

    z_abc = add(
        w_abc,
        transpose(w_abc, (1, 2, 0)),
        transpose(w_abc, (2, 0, 1)),
        coefficients=(4, 1, 1),
    )
    # Symmetrize the exchange term over the 3 transpositions (cba, bac, acb) so the
    # per-triple kernel is strictly S3-invariant under all 6 permutations of (i, j, k),
    # permitting exact triangular i <= j <= k summation (with 1/3/6 multiplicity) for
    # both conventional (T) and orbital-weighted (T+) energies and VJPs.
    dv_abc = add(
        v_abc,
        transpose(v_abc, (2, 1, 0)),
        transpose(v_abc, (1, 0, 2)),
        transpose(v_abc, (0, 2, 1)),
        coefficients=(1, Fraction(-1, 3), Fraction(-1, 3), Fraction(-1, 3)),
    )
    denom = _broadcast_denom_3d(e_ijk, eps_v, eps_v, eps_v, a, b, c)
    e_triple = einsum(
        "abc,abc->", z_abc, divide(dv_abc, denom), coefficient=Fraction(1, 3)
    )
    return Program(
        {"e_triple": e_triple},
        provenance={"owner": "generativeqc_compiler.cc.f12_triples_aot.rhf"},
    )


def build_uhf_triple_same_spin_program(n_occ: int, n_vir: int) -> Program:
    """Build canonical UHF same-spin (``aaa`` or ``bbb``) per-triple ``i < j < k`` program.

    Matches the exact spin-orbital antisymmetrized definition in ``uccsd_triples.py``
    (weight ``1/6`` for ordered ``i < j < k`` over the full ``v^3`` cube).
    """
    if any(type(d) is not int or d <= 0 for d in (n_occ, n_vir)):
        raise ValueError("n_occ and n_vir must be positive integers")
    occ_sp = IndexSpace("uhf_ss_occ", "occupied", n_occ)
    vir_sp = IndexSpace("uhf_ss_vir", "virtual", n_vir)
    m = Index("m", occ_sp)
    a, b, c, e = (Index(n, vir_sp) for n in ("a", "b", "c", "e"))

    cyc_pairs = (("i", "jk"), ("j", "ki"), ("k", "ij"))
    w_cyc_terms: list[Node] = []
    v_cyc_terms: list[Node] = []
    for oi, pjk in cyc_pairs:
        t2_jk = _in(f"t2_{pjk}", a, e)
        govvv_i = _in(f"govvv_{oi}", e, c, b)
        gooov_jk = _in(f"gooov_{pjk}", m, a)
        t2_i = _in(f"t2_{oi}", m, b, c)
        goovv_jk = _in(f"goovv_{pjk}", b, c)
        t1_i = _in(f"t1_{oi}", a)
        fov_i = _in(f"fov_{oi}", a)

        w_e = einsum("ae,ecb->abc", t2_jk, govvv_i)
        w_m = einsum("ma,mbc->abc", gooov_jk, t2_i)
        w_cyc_terms.append(add(w_e, w_m, coefficients=(1, -1)))

        v_1 = einsum("a,bc->abc", t1_i, goovv_jk)
        v_2 = einsum("a,bc->abc", fov_i, t2_jk)
        v_cyc_terms.append(add(v_1, v_2))

    w_sum = add(*w_cyc_terms)
    v_sum = add(*v_cyc_terms)
    w_abc = add(w_sum, transpose(w_sum, (1, 2, 0)), transpose(w_sum, (2, 0, 1)))
    v_abc = add(v_sum, transpose(v_sum, (1, 2, 0)), transpose(v_sum, (2, 0, 1)))

    eps_v = _in("eps_v", a)
    e_o_sum = _in("e_o_sum")
    denom = _broadcast_denom_3d(e_o_sum, eps_v, eps_v, eps_v, a, b, c)
    w_plus_v = add(w_abc, v_abc)
    e_triple = einsum(
        "abc,abc->", w_abc, divide(w_plus_v, denom), coefficient=Fraction(1, 6)
    )
    return Program(
        {"e_triple": e_triple},
        provenance={"owner": "generativeqc_compiler.cc.f12_triples_aot.uhf_same_spin"},
    )


def build_uhf_triple_aab_program(oa: int, ob: int, va: int, vb: int) -> Program:
    """Build canonical UHF mixed-spin ``aab`` (and by spin-flip ``abb``) per-triple program.

    Uses the exact spin-orbital resolution rules from ``uccsd_triples.py`` for fixed
    ``i < j`` (majority spin ``a``), ``k`` (minority spin ``b``), and free virtual
    indices ``(a, b, c)`` with spins ``(a, a, b)``. Ordered ``i < j`` carries exact
    weight ``1/2`` over the full ``va * va * vb`` cube.

    Canonical slice inputs (all contiguous in the caller's spin-block arrays or a single
    O(O^2 V^2) pre-transpose of ``t2ab`` along the minority occupied axis):
    - ``t2aa_ij[va, va]``, ``t2ab_ik[va, vb]``, ``t2ab_jk[va, vb]``
    - ``t2aa_i[oa, va, va]``, ``t2aa_j[oa, va, va]``
    - ``t2ab_i[ob, va, vb]``, ``t2ab_j[ob, va, vb]``, ``t2ab_k[oa, va, vb]``
    - ``govvv_aa_i[va, va, va]``, ``govvv_aa_j[va, va, va]``
    - ``govvv_ab_i[vb, va, vb]``, ``govvv_ab_j[vb, va, vb]``, ``govvv_ba_k[va, vb, va]``
    - ``gooov_aa_ij[oa, va]``, ``gooov_ab_ik[oa, vb]``, ``gooov_ab_jk[oa, vb]``
    - ``gooov_ba_ki[ob, va]``, ``gooov_ba_kj[ob, va]``
    - ``goovv_aa_ij[va, va]``, ``goovv_ab_ik[va, vb]``, ``goovv_ab_jk[va, vb]``
    - ``t1a_i[va]``, ``t1a_j[va]``, ``t1b_k[vb]``
    - ``fov_a_i[va]``, ``fov_a_j[va]``, ``fov_b_k[vb]``
    - ``eps_va[va]``, ``eps_vb[vb]``, scalar ``e_o_sum``.
    """
    if any(type(d) is not int or d <= 0 for d in (oa, ob, va, vb)):
        raise ValueError("oa, ob, va, vb must be positive integers")
    oa_sp = IndexSpace("uhf_oa", "occupied", oa, "alpha")
    ob_sp = IndexSpace("uhf_ob", "occupied", ob, "beta")
    va_sp = IndexSpace("uhf_va", "virtual", va, "alpha")
    vb_sp = IndexSpace("uhf_vb", "virtual", vb, "beta")

    ma = Index("ma", oa_sp)
    mb = Index("mb", ob_sp)
    a0, a1, ea = Index("a0", va_sp), Index("a1", va_sp), Index("ea", va_sp)
    b0, eb = Index("b0", vb_sp), Index("eb", vb_sp)

    # Declare canonical contiguous input slices once (reuse across all 9 cyclic perms).
    inp: dict[str, Node] = {
        "t2aa_ij": _in("t2aa_ij", a0, a1),
        "t2ab_ik": _in("t2ab_ik", a0, b0),
        "t2ab_jk": _in("t2ab_jk", a0, b0),
        "t2aa_i": _in("t2aa_i", ma, a0, a1),
        "t2aa_j": _in("t2aa_j", ma, a0, a1),
        "t2ab_i": _in("t2ab_i", mb, a0, b0),
        "t2ab_j": _in("t2ab_j", mb, a0, b0),
        "t2ab_k": _in("t2ab_k", ma, a0, b0),
        "govvv_aa_i": _in("govvv_aa_i", ea, a0, a1),
        "govvv_aa_j": _in("govvv_aa_j", ea, a0, a1),
        "govvv_ab_i": _in("govvv_ab_i", eb, a0, b0),
        "govvv_ab_j": _in("govvv_ab_j", eb, a0, b0),
        "govvv_ba_k": _in("govvv_ba_k", ea, b0, a0),
        "gooov_aa_ij": _in("gooov_aa_ij", ma, a0),
        "gooov_ab_ik": _in("gooov_ab_ik", ma, b0),
        "gooov_ab_jk": _in("gooov_ab_jk", ma, b0),
        "gooov_ba_ki": _in("gooov_ba_ki", mb, a0),
        "gooov_ba_kj": _in("gooov_ba_kj", mb, a0),
        "goovv_aa_ij": _in("goovv_aa_ij", a0, a1),
        "goovv_ab_ik": _in("goovv_ab_ik", a0, b0),
        "goovv_ab_jk": _in("goovv_ab_jk", a0, b0),
        "t1a_i": _in("t1a_i", a0),
        "t1a_j": _in("t1a_j", a0),
        "t1b_k": _in("t1b_k", b0),
        "fov_a_i": _in("fov_a_i", a0),
        "fov_a_j": _in("fov_a_j", a0),
        "fov_b_k": _in("fov_b_k", b0),
        "eps_va": _in("eps_va", a0),
        "eps_vb": _in("eps_vb", b0),
        "e_o_sum": _in("e_o_sum"),
    }

    # Exact spin-orbital slice resolvers mirroring uccsd_triples.py _resolve() + antisymmetry:
    # Spins of (i, j, k) = (0, 0, 1) and (a, b, c) = (0, 0, 1), where 0=alpha, 1=beta.
    sp_occ = (0, 0, 1)
    sp_vir = (0, 0, 1)

    def resolve_t2_2d(
        oj_slot: int, ok_slot: int, sa: int, se: int
    ) -> tuple[Node, int, str] | None:
        """Return (node, sign, subscript_for_A_E) for t2(oj, ok, A, E)."""
        sj, sk = sp_occ[oj_slot], sp_occ[ok_slot]
        if (sj, sk, sa, se) == (0, 0, 0, 0):
            # Ordered (i, j) or (j, i) — antisymmetric in occupied pair!
            if (oj_slot, ok_slot) == (0, 1):
                return inp["t2aa_ij"], 1, "ae"
            return inp["t2aa_ij"], -1, "ae"
        if (sj, sk) == (0, 1):
            key = "t2ab_ik" if oj_slot == 0 else "t2ab_jk"
            if (sa, se) == (0, 1):
                return inp[key], 1, "ae"
            if (sa, se) == (1, 0):
                return inp[key], -1, "ea"
        if (sj, sk) == (1, 0):
            key = "t2ab_ik" if ok_slot == 0 else "t2ab_jk"
            if (sa, se) == (0, 1):
                return inp[key], -1, "ae"
            if (sa, se) == (1, 0):
                return inp[key], 1, "ea"
        return None

    def resolve_govvv(
        oi_slot: int, se: int, sc: int, sb: int
    ) -> tuple[Node, int, str] | None:
        """Return (node, sign, subscript_in_E_B_C) for <oi, E || C, B>."""
        si = sp_occ[oi_slot]
        if (si, se, sc, sb) == (0, 0, 0, 0):
            return inp[f"govvv_aa_{_OCC_NAMES[oi_slot]}"], 1, "ecb"
        if (si, se) == (0, 1):
            node = inp[f"govvv_ab_{_OCC_NAMES[oi_slot]}"]
            if (sc, sb) == (0, 1):
                return node, 1, "ecb"
            if (sc, sb) == (1, 0):
                return node, -1, "ebc"
        if (si, se) == (1, 0):
            node = inp["govvv_ba_k"]
            if (sc, sb) == (1, 0):
                return node, 1, "ecb"
            if (sc, sb) == (0, 1):
                return node, -1, "ebc"
        return None

    def resolve_gooov(
        oj_slot: int, ok_slot: int, sm: int, sa: int
    ) -> tuple[Node, int] | None:
        """Return (node[m, a], sign) for <oj, ok || m, A>."""
        sj, sk = sp_occ[oj_slot], sp_occ[ok_slot]
        if (sj, sk, sm, sa) == (0, 0, 0, 0):
            return inp["gooov_aa_ij"], (1 if (oj_slot, ok_slot) == (0, 1) else -1)
        if (sj, sk, sm, sa) == (0, 1, 0, 1):
            return inp["gooov_ab_ik" if oj_slot == 0 else "gooov_ab_jk"], 1
        if (sj, sk, sm, sa) == (1, 0, 0, 1):
            return inp["gooov_ab_ik" if ok_slot == 0 else "gooov_ab_jk"], -1
        if (sj, sk, sm, sa) == (1, 0, 1, 0):
            return inp["gooov_ba_ki" if ok_slot == 0 else "gooov_ba_kj"], 1
        if (sj, sk, sm, sa) == (0, 1, 1, 0):
            return inp["gooov_ba_ki" if oj_slot == 0 else "gooov_ba_kj"], -1
        return None

    def resolve_t2_3d(
        oi_slot: int, sm: int, sb: int, sc: int
    ) -> tuple[Node, int, str] | None:
        """Return (node, sign, subscript_in_m_B_C) for t2(oi, m, B, C)."""
        si = sp_occ[oi_slot]
        if (si, sm, sb, sc) == (0, 0, 0, 0):
            return inp[f"t2aa_{_OCC_NAMES[oi_slot]}"], 1, "mbc"
        if (si, sm) == (0, 1):
            node = inp[f"t2ab_{_OCC_NAMES[oi_slot]}"]
            if (sb, sc) == (0, 1):
                return node, 1, "mbc"
            if (sb, sc) == (1, 0):
                return node, -1, "mcb"
        if (si, sm) == (1, 0):
            # t2(k_b, m_a, B, C) = -t2ab(m_a, k_b, B, C) (for B=a,C=b) or +t2ab(m_a, k_b, C, B)
            node = inp["t2ab_k"]
            if (sb, sc) == (0, 1):
                return node, -1, "mbc"
            if (sb, sc) == (1, 0):
                return node, 1, "mcb"
        return None

    def resolve_goovv(
        oj_slot: int, ok_slot: int, sb: int, sc: int
    ) -> tuple[Node, int, str] | None:
        """Return (node, sign, subscript_in_B_C) for <oj, ok || B, C>."""
        sj, sk = sp_occ[oj_slot], sp_occ[ok_slot]
        if (sj, sk, sb, sc) == (0, 0, 0, 0):
            return inp["goovv_aa_ij"], (1 if (oj_slot, ok_slot) == (0, 1) else -1), "bc"
        if (sj, sk) == (0, 1):
            key = "goovv_ab_ik" if oj_slot == 0 else "goovv_ab_jk"
            if (sb, sc) == (0, 1):
                return inp[key], 1, "bc"
            if (sb, sc) == (1, 0):
                return inp[key], -1, "cb"
        if (sj, sk) == (1, 0):
            key = "goovv_ab_ik" if ok_slot == 0 else "goovv_ab_jk"
            if (sb, sc) == (0, 1):
                return inp[key], -1, "bc"
            if (sb, sc) == (1, 0):
                return inp[key], 1, "cb"
        return None

    w_terms: list[Node] = []
    v_terms: list[Node] = []
    for oc, vc in product(_CYCLIC, repeat=2):
        oi_s, oj_s, ok_s = oc
        va_s, vb_s, vc_s = vc
        si, sj, sk = sp_occ[oi_s], sp_occ[oj_s], sp_occ[ok_s]
        sa, sb, sc = sp_vir[va_s], sp_vir[vb_s], sp_vir[vc_s]
        inv_v = _inv_perm(vc)

        def to_abc(node: Node, inv: tuple[int, int, int] = inv_v) -> Node:
            return node if inv == (0, 1, 2) else transpose(node, inv)

        # Connected W_e: +sum_e t2(oj, ok, A, e) <oi, e || C, B>
        se = sj + sk - sa
        if se in (0, 1) and (si + se == sc + sb):
            r_t2 = resolve_t2_2d(oj_s, ok_s, sa, se)
            r_g = resolve_govvv(oi_s, se, sc, sb)
            assert r_t2 is not None and r_g is not None
            n_t2, s1, sub_t2 = r_t2
            n_g, s2, sub_g = r_g
            w_terms.append(
                to_abc(einsum(f"{sub_t2},{sub_g}->abc", n_t2, n_g, coefficient=s1 * s2))
            )

        # Connected W_m: -sum_m <oj, ok || m, A> t2(oi, m, B, C)
        sm = sb + sc - si
        if sm in (0, 1) and (sj + sk == sm + sa):
            r_go = resolve_gooov(oj_s, ok_s, sm, sa)
            r_t2m = resolve_t2_3d(oi_s, sm, sb, sc)
            assert r_go is not None and r_t2m is not None
            n_go, s1 = r_go
            n_t2m, s2, sub_t2m = r_t2m
            w_terms.append(
                to_abc(einsum(f"ma,{sub_t2m}->abc", n_go, n_t2m, coefficient=-s1 * s2))
            )

        # Disconnected V: t1(oi, A) <oj, ok || B, C> + fov(oi, A) t2(oj, ok, B, C)
        if si == sa and (sj + sk == sb + sc):
            t1_n = inp[f"t1{'a' if si == 0 else 'b'}_{_OCC_NAMES[oi_s]}"]
            fov_n = inp[f"fov_{'a' if si == 0 else 'b'}_{_OCC_NAMES[oi_s]}"]
            r_gv = resolve_goovv(oj_s, ok_s, sb, sc)
            r_t2v = resolve_t2_2d(oj_s, ok_s, sb, sc)
            assert r_gv is not None and r_t2v is not None
            n_gv, s_gv, sub_gv = r_gv
            n_t2v, s_t2v, sub_t2v = r_t2v
            # Map sub_t2v ('ae'/'ea') to ('bc'/'cb') for output axes (b, c)
            sub_t2_bc = "bc" if sub_t2v == "ae" else "cb"
            v_terms.append(
                to_abc(einsum(f"a,{sub_gv}->abc", t1_n, n_gv, coefficient=s_gv))
            )
            v_terms.append(
                to_abc(einsum(f"a,{sub_t2_bc}->abc", fov_n, n_t2v, coefficient=s_t2v))
            )

    w_abc = add(*w_terms)
    v_abc = add(*v_terms)
    denom = _broadcast_denom_3d(
        inp["e_o_sum"], inp["eps_va"], inp["eps_va"], inp["eps_vb"], a0, a1, b0
    )
    e_triple = einsum(
        "abc,abc->", w_abc, divide(add(w_abc, v_abc), denom), coefficient=Fraction(1, 2)
    )
    return Program(
        {"e_triple": e_triple},
        provenance={"owner": "generativeqc_compiler.cc.f12_triples_aot.uhf_aab"},
    )


def _rhf_triples_bundle(
    backend: str,
) -> tuple[tuple[RuntimeAotFunction, ...], RuntimeShapeSpec]:
    primal = build_rhf_triple_ijk_program(2, 3)
    vjp = transpose_program(primal, ("e_triple",)).program
    spec = RuntimeShapeSpec.from_spaces(
        ("n_occ", "n_vir"),
        simple_spaces={"rhf_occ": "n_occ", "rhf_vir": "n_vir"},
    )
    return (
        RuntimeAotFunction(
            "rhf_triple_primal", prepare_runtime_program(primal, backend=backend)
        ),
        RuntimeAotFunction(
            "rhf_triple_vjp", prepare_runtime_program(vjp, backend=backend)
        ),
    ), spec


def emit_rhf_triples_aot_cpu(
    *, namespace: str = "generativeqc::cc::rhf_triples_aot"
) -> str:
    """Emit dynamic-shape CPU/BLAS AOT header for RHF (T) per-triple primal + VJP."""
    functions, spec = _rhf_triples_bundle("cpu")
    return emit_runtime_aot_cpu(functions, spec, namespace=namespace)


def emit_rhf_triples_aot_cuda(
    *, namespace: str = "generativeqc::cc::rhf_triples_cuda_aot"
) -> str:
    """Emit dynamic-shape CUDA/cuBLAS AOT header for RHF (T) per-triple primal + VJP."""
    functions, spec = _rhf_triples_bundle("cuda")
    return emit_runtime_aot_cuda(functions, spec, namespace=namespace)


def _uhf_ss_triples_bundle(
    backend: str,
) -> tuple[tuple[RuntimeAotFunction, ...], RuntimeShapeSpec]:
    primal = build_uhf_triple_same_spin_program(2, 3)
    vjp = transpose_program(primal, ("e_triple",)).program
    vjp_with_energy = Program(
        {"e_triple": primal.outputs["e_triple"], **vjp.outputs},
        provenance=vjp.provenance,
    )
    spec = RuntimeShapeSpec.from_spaces(
        ("n_occ", "n_vir"),
        simple_spaces={"uhf_ss_occ": "n_occ", "uhf_ss_vir": "n_vir"},
    )
    return (
        RuntimeAotFunction(
            "uhf_triple_ss_primal", prepare_runtime_program(primal, backend=backend)
        ),
        RuntimeAotFunction(
            "uhf_triple_ss_vjp",
            prepare_runtime_program(vjp_with_energy, backend=backend),
        ),
    ), spec


def emit_uhf_triples_ss_aot_cpu(
    *, namespace: str = "generativeqc::cc::uhf_triples_ss_aot"
) -> str:
    """Emit dynamic-shape CPU/BLAS AOT header for UHF same-spin (aaa/bbb) triples + VJP."""
    functions, spec = _uhf_ss_triples_bundle("cpu")
    return emit_runtime_aot_cpu(functions, spec, namespace=namespace)


def emit_uhf_triples_ss_aot_cuda(
    *, namespace: str = "generativeqc::cc::uhf_triples_ss_cuda_aot"
) -> str:
    """Emit dynamic-shape CUDA/cuBLAS AOT header for UHF same-spin (aaa/bbb) triples + VJP."""
    functions, spec = _uhf_ss_triples_bundle("cuda")
    return emit_runtime_aot_cuda(functions, spec, namespace=namespace)


def _uhf_aab_triples_bundle(
    backend: str,
) -> tuple[tuple[RuntimeAotFunction, ...], RuntimeShapeSpec]:
    primal = build_uhf_triple_aab_program(2, 3, 4, 5)
    vjp = transpose_program(primal, ("e_triple",)).program
    vjp_with_energy = Program(
        {"e_triple": primal.outputs["e_triple"], **vjp.outputs},
        provenance=vjp.provenance,
    )
    spec = RuntimeShapeSpec.from_spaces(
        ("oa", "ob", "va", "vb"),
        simple_spaces={
            "uhf_oa": "oa",
            "uhf_ob": "ob",
            "uhf_va": "va",
            "uhf_vb": "vb",
        },
    )
    return (
        RuntimeAotFunction(
            "uhf_triple_aab_primal", prepare_runtime_program(primal, backend=backend)
        ),
        RuntimeAotFunction(
            "uhf_triple_aab_vjp",
            prepare_runtime_program(vjp_with_energy, backend=backend),
        ),
    ), spec


def emit_uhf_triples_aab_aot_cpu(
    *, namespace: str = "generativeqc::cc::uhf_triples_aab_aot"
) -> str:
    """Emit dynamic-shape CPU/BLAS AOT header for UHF mixed-spin (aab/abb) triples + VJP."""
    functions, spec = _uhf_aab_triples_bundle("cpu")
    return emit_runtime_aot_cpu(functions, spec, namespace=namespace)


def emit_uhf_triples_aab_aot_cuda(
    *, namespace: str = "generativeqc::cc::uhf_triples_aab_cuda_aot"
) -> str:
    """Emit dynamic-shape CUDA/cuBLAS AOT header for UHF mixed-spin (aab/abb) triples + VJP."""
    functions, spec = _uhf_aab_triples_bundle("cuda")
    return emit_runtime_aot_cuda(functions, spec, namespace=namespace)
