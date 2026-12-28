"""Memory-bounded DF-UCCSD core residual and reverse-mode response AOT lowering.

Derives the complete Stanton-Gauss UCCSD core equations directly from
:class:`uccsd_equations._SpinLowering` with ZERO O(V^4) and ZERO O(O V^3)
tensors:
- `build_df_uccsd_core_program` handles all non-`ovvv`/non-`vvvv` blocks
  (folding the `1/4 tau * goovv` piece of `Wvvvv` into `Woooo`), strictly
  bounded to `<= 2` virtual axes on every input and intermediate.
- `build_df_uccsd_ovvv_tile_program` handles all five `govvv` residual terms
  (`Fvv`, `r1`, `r2` linear `t1*govvv`, `Wovvo`, and `Xooov = 1/2 tau*govvv`)
  directly from an auxiliary tile of DF factors `(ba_ov, ba_vv, bb_ov, bb_vv)`,
  strictly bounded to `<= 2` virtual axes on every input and intermediate.
- The bare four-virtual `gvvvv` ladder remains in `uccsd_df_virtual_ladder`.

Canonical antisymmetry relations bind all mixed-spin integral permutations so
`transpose_program` automatically folds every cotangent back into the
canonical spin blocks and DF factors.
"""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from typing import TYPE_CHECKING

from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    einsum,
    input_tensor,
    transpose,
    transpose_program,
)
from generative_compiler.tensor.runtime_aot import (
    RuntimeAotFunction,
    RuntimeShapeSpec,
    emit_runtime_aot_cpu,
    emit_runtime_aot_cpu_split,
    emit_runtime_aot_cuda_split,
    prepare_runtime_program,
)

if TYPE_CHECKING:
    from generative_compiler.tensor.ir import Node

from .f12_residual import assert_virtual_bounded
from .f12_runtime_aot import emit_f12_runtime_aot_cuda
from .uccsd_equations import VERSION, Term, _permutations, _SpinLowering
from .uccsd_layout import BLOCK_NAMES, UCCSDLayout

_REP_OA = 2
_REP_OB = 3
_REP_VA = 5
_REP_VB = 4
_REP_AUX = 6

CANONICAL_CORE_PARAMETERS: tuple[str, ...] = (
    "foo_a",
    "foo_b",
    "fov_a",
    "fov_b",
    "fvv_a",
    "fvv_b",
    "goooo_aa",
    "goooo_bb",
    "goooo_ab",
    "gooov_aa",
    "gooov_bb",
    "gooov_ab",
    "gooov_ba",
    "goovv_aa",
    "goovv_bb",
    "goovv_ab",
    "govov_aa",
    "govov_bb",
    "govov_ab",
    "govov_ba",
)

OVVV_TILE_FACTOR_PARAMETERS: tuple[str, ...] = (
    "ba_ov",
    "ba_vv",
    "bb_ov",
    "bb_vv",
)


def _bind_canonical_integrals(lowering: _SpinLowering) -> None:
    """Bind the 17 canonical antisymmetrized spin-orbital integral blocks and their symmetries."""

    def inp(name: str, domains: str, spins: tuple[str, ...]) -> Node:
        return input_tensor(name, lowering.spec(domains, spins))

    def neg_t(node: Node, perm: tuple[int, ...]) -> Node:
        return add(transpose(node, perm), coefficients=(-1,))

    lowering.tensors["foo"] = {
        ("a", "a"): inp("foo_a", "oo", ("a", "a")),
        ("b", "b"): inp("foo_b", "oo", ("b", "b")),
    }
    lowering.tensors["fov"] = {
        ("a", "a"): inp("fov_a", "ov", ("a", "a")),
        ("b", "b"): inp("fov_b", "ov", ("b", "b")),
    }
    lowering.tensors["fvv"] = {
        ("a", "a"): inp("fvv_a", "vv", ("a", "a")),
        ("b", "b"): inp("fvv_b", "vv", ("b", "b")),
    }

    goooo_ab = inp("goooo_ab", "oooo", ("a", "b", "a", "b"))
    lowering.tensors["goooo"] = {
        ("a", "a", "a", "a"): inp("goooo_aa", "oooo", ("a", "a", "a", "a")),
        ("b", "b", "b", "b"): inp("goooo_bb", "oooo", ("b", "b", "b", "b")),
        ("a", "b", "a", "b"): goooo_ab,
        ("b", "a", "a", "b"): neg_t(goooo_ab, (1, 0, 2, 3)),
        ("a", "b", "b", "a"): neg_t(goooo_ab, (0, 1, 3, 2)),
        ("b", "a", "b", "a"): transpose(goooo_ab, (1, 0, 3, 2)),
    }

    gooov_ab = inp("gooov_ab", "ooov", ("a", "b", "a", "b"))
    gooov_ba = inp("gooov_ba", "ooov", ("b", "a", "b", "a"))
    lowering.tensors["gooov"] = {
        ("a", "a", "a", "a"): inp("gooov_aa", "ooov", ("a", "a", "a", "a")),
        ("b", "b", "b", "b"): inp("gooov_bb", "ooov", ("b", "b", "b", "b")),
        ("a", "b", "a", "b"): gooov_ab,
        ("b", "a", "a", "b"): neg_t(gooov_ab, (1, 0, 2, 3)),
        ("b", "a", "b", "a"): gooov_ba,
        ("a", "b", "b", "a"): neg_t(gooov_ba, (1, 0, 2, 3)),
    }

    goovv_ab = inp("goovv_ab", "oovv", ("a", "b", "a", "b"))
    lowering.tensors["goovv"] = {
        ("a", "a", "a", "a"): inp("goovv_aa", "oovv", ("a", "a", "a", "a")),
        ("b", "b", "b", "b"): inp("goovv_bb", "oovv", ("b", "b", "b", "b")),
        ("a", "b", "a", "b"): goovv_ab,
        ("b", "a", "a", "b"): neg_t(goovv_ab, (1, 0, 2, 3)),
        ("a", "b", "b", "a"): neg_t(goovv_ab, (0, 1, 3, 2)),
        ("b", "a", "b", "a"): transpose(goovv_ab, (1, 0, 3, 2)),
    }

    lowering.tensors["govov"] = {
        ("a", "a", "a", "a"): inp("govov_aa", "ovov", ("a", "a", "a", "a")),
        ("b", "b", "b", "b"): inp("govov_bb", "ovov", ("b", "b", "b", "b")),
        ("a", "b", "a", "b"): inp("govov_ab", "ovov", ("a", "b", "a", "b")),
        ("b", "a", "b", "a"): inp("govov_ba", "ovov", ("b", "a", "b", "a")),
        # <m_a b_b || j_b e_a> = -(m_a e_a | j_b b_b) = -goovv_ab[m_a, j_b, e_a, b_b]
        ("a", "b", "b", "a"): neg_t(goovv_ab, (0, 3, 1, 2)),
        # <m_b b_a || j_a e_b> = -(j_a b_a | m_b e_b) = -goovv_ab[j_a, m_b, b_a, e_b]
        ("b", "a", "a", "b"): neg_t(goovv_ab, (1, 2, 0, 3)),
    }


def build_df_uccsd_core_program(oa: int, ob: int, va: int, vb: int) -> Program:
    """Build O(O^2 V^2)-bounded DF-UCCSD core energy and residuals (no govvv or gvvvv)."""
    layout = UCCSDLayout(oa, ob, va, vb)
    lowering = _SpinLowering(layout)
    lowering.amplitudes(layout)
    _bind_canonical_integrals(lowering)

    half, quarter = Fraction(1, 2), Fraction(1, 4)
    disconnected: tuple[Term, ...] = (
        (1, "ia,jb->ijab", ("t1", "t1")),
        (-1, "ib,ja->ijab", ("t1", "t1")),
    )
    for name, factor in (("tau", 1), ("tau_half", half)):
        lowering.define(
            name,
            "oovv",
            ((1, "ijab->ijab", ("t2",)),)
            + tuple(
                (coefficient * factor, equation, operands)
                for coefficient, equation, operands in disconnected
            ),
        )
    lowering.define(
        "Fvv",
        "vv",
        (
            (1, "ae->ae", ("fvv",)),
            (-half, "me,ma->ae", ("fov", "t1")),
            (-half, "mnaf,mnef->ae", ("tau_half", "goovv")),
        ),
    )
    lowering.define(
        "Foo",
        "oo",
        (
            (1, "mi->mi", ("foo",)),
            (half, "me,ie->mi", ("fov", "t1")),
            (1, "ne,mnie->mi", ("t1", "gooov")),
            (half, "inef,mnef->mi", ("tau_half", "goovv")),
        ),
    )
    lowering.define(
        "Fov",
        "ov",
        (
            (1, "me->me", ("fov",)),
            (1, "nf,mnef->me", ("t1", "goovv")),
        ),
    )
    # Fold the (1/4 tau * goovv) piece of Wvvvv into Woooo (exact: 1/4 + 1/4 = 1/2)
    # so no four-virtual Wvvvv intermediate is ever constructed.
    lowering.define(
        "Woooo",
        "oooo",
        (
            (1, "mnij->mnij", ("goooo",)),
            (1, "je,mnie->mnij", ("t1", "gooov")),
            (-1, "ie,mnje->mnij", ("t1", "gooov")),
            (half, "ijef,mnef->mnij", ("tau", "goovv")),
        ),
    )
    lowering.define(
        "Wovvo",
        "ovvo",
        (
            (-1, "mbje->mbej", ("govov",)),
            (1, "nb,mnje->mbej", ("t1", "gooov")),
            (-half, "jnfb,mnef->mbej", ("t2", "goovv")),
            (-1, "jf,nb,mnef->mbej", ("t1", "t1", "goovv")),
        ),
    )
    lowering.define(
        "Fvv_doubles",
        "vv",
        (
            (1, "be->be", ("Fvv",)),
            (-half, "mb,me->be", ("t1", "Fov")),
        ),
    )
    lowering.define(
        "Foo_doubles",
        "oo",
        (
            (1, "mj->mj", ("Foo",)),
            (half, "je,me->mj", ("t1", "Fov")),
        ),
    )
    lowering.define(
        "r1",
        "ov",
        (
            (1, "ia->ia", ("fov",)),
            (1, "ie,ae->ia", ("t1", "Fvv")),
            (-1, "ma,mi->ia", ("t1", "Foo")),
            (1, "imae,me->ia", ("t2", "Fov")),
            (-1, "nf,naif->ia", ("t1", "govov")),
            (-half, "mnae,mnie->ia", ("t2", "gooov")),
        ),
    )
    doubles: tuple[Term, ...] = (
        (1, "ijab->ijab", ("goovv",)),
        (half, "mnab,mnij->ijab", ("tau", "Woooo")),
    )
    for term, occupied, virtual in (
        ((1, "ijae,be->ijab", ("t2", "Fvv_doubles")), False, True),
        ((-1, "imab,mj->ijab", ("t2", "Foo_doubles")), True, False),
        ((1, "imae,mbej->ijab", ("t2", "Wovvo")), True, True),
        ((1, "ie,ma,mbje->ijab", ("t1", "t1", "govov")), True, True),
        ((-1, "ma,ijmb->ijab", ("t1", "gooov")), False, True),
    ):
        doubles += _permutations(term, occupied=occupied, virtual=virtual)
    lowering.define("r2", "oovv", doubles)
    lowering.define(
        "energy",
        "",
        (
            (1, "ia,ia->", ("fov", "t1")),
            (quarter, "ijab,ijab->", ("goovv", "t2")),
            (half, "ijab,ia,jb->", ("goovv", "t1", "t1")),
        ),
    )
    outputs = {"correlation_energy": lowering.tensors["energy"][()]}
    for block in layout.blocks:
        spins = tuple(
            "a" if index.space.spin == "alpha" else "b" for index in block.spec.indices
        )
        outputs[block.name.replace("t", "r", 1)] = lowering.tensors[
            block.name[:2].replace("t", "r", 1)
        ][spins]
    program = Program(
        outputs,
        provenance={
            "method": "DF-UCCSD core (govvv and bare gvvvv externalized via DF tiles)",
            "version": VERSION,
        },
    )
    assert_virtual_bounded(program, max_virtual_rank=2)
    return program


def build_df_uccsd_ovvv_tile_program(
    oa: int, ob: int, va: int, vb: int, aux_slice: int
) -> Program:
    """Build all five DF-factorized `govvv` UCCSD residual terms for one auxiliary tile.

    Substitutes `<mb||ef> = sum_P (B_ov[P,m,e] B_vv[P,b,f] - B_ov[P,m,f] B_vv[P,b,e])`
    (same spin) and `<m_a b_b||e_a f_b> = sum_P B_ov_a[P,m,e] B_vv_b[P,b,f]` (opp spin)
    into the five `govvv` residual terms (`Fvv`, `r1`, `r2` linear `t1*govvv`, `Wovvo`,
    and `Xooov = 1/2 tau*govvv`), strictly bounded to `<= 2` virtual axes on every tensor.
    Summing outputs over disjoint auxiliary tiles covering `0..n_aux` reproduces the
    exact dense `govvv` contribution without ever forming an `O(O V^3)` tensor.
    """
    layout = UCCSDLayout(oa, ob, va, vb)
    aux = IndexSpace("df_ovvv_auxiliary", "auxiliary", aux_slice)
    if aux.size == 0:
        raise ValueError("DF-UCCSD ovvv tile requires a nonempty auxiliary slice")

    t1a = input_tensor(
        "t1a", replace(layout.blocks[0].spec, symmetries=(), differentiable=True)
    )
    t1b = input_tensor(
        "t1b", replace(layout.blocks[1].spec, symmetries=(), differentiable=True)
    )
    t2aa = input_tensor(
        "t2aa", replace(layout.blocks[2].spec, symmetries=(), differentiable=True)
    )
    t2ab = input_tensor(
        "t2ab", replace(layout.blocks[3].spec, symmetries=(), differentiable=True)
    )
    t2bb = input_tensor(
        "t2bb", replace(layout.blocks[4].spec, symmetries=(), differentiable=True)
    )

    oa_sp, va_sp = (idx.space for idx in t1a.spec.indices)
    ob_sp, vb_sp = (idx.space for idx in t1b.spec.indices)

    def _df_in(name: str, s1: IndexSpace, s2: IndexSpace) -> Node:
        return input_tensor(
            name,
            TensorSpec(
                (Index("P", aux), Index("p", s1), Index("q", s2)),
                representation="spin_orbital",
                role="parameter",
                differentiable=True,
            ),
        )

    ba_ov = _df_in("ba_ov", oa_sp, va_sp)
    ba_vv = _df_in("ba_vv", va_sp, va_sp)
    bb_ov = _df_in("bb_ov", ob_sp, vb_sp)
    bb_vv = _df_in("bb_vv", vb_sp, vb_sp)

    # Antisymmetrized same-spin tau and opposite-spin tau (all <= 2 virtual axes).
    half = Fraction(1, 2)
    tau_aa = add(
        t2aa,
        einsum("ia,jb->ijab", t1a, t1a),
        einsum("ib,ja->ijab", t1a, t1a),
        coefficients=(1, 1, -1),
    )
    tau_aa_asym = add(
        tau_aa, transpose(tau_aa, (0, 1, 3, 2)), coefficients=(half, -half)
    )
    tau_bb = add(
        t2bb,
        einsum("ia,jb->ijab", t1b, t1b),
        einsum("ib,ja->ijab", t1b, t1b),
        coefficients=(1, 1, -1),
    )
    tau_bb_asym = add(
        tau_bb, transpose(tau_bb, (0, 1, 3, 2)), coefficients=(half, -half)
    )
    tau_ab = add(t2ab, einsum("ia,jb->ijab", t1a, t1b), coefficients=(1, 1))

    # Shared DF intermediates (all <= 2 virtual axes):
    #   c_tot[P] = sum_{m,f} (t1a[m,f] ba_ov[P,m,f] + t1b[m,f] bb_ov[P,m,f])
    #   ya[P,i,a] = sum_e t1a[i,e] ba_vv[P,a,e]   (and yb for beta)
    #   ka[P,m,j] = sum_f t1a[j,f] ba_ov[P,m,f]   (and kb for beta)
    #   bt1_a[P,a,e] = sum_m t1a[m,a] ba_ov[P,m,e] (and bt1_b for beta)
    c_tot = add(
        einsum("mf,Pmf->P", t1a, ba_ov),
        einsum("mf,Pmf->P", t1b, bb_ov),
        coefficients=(1, 1),
    )
    ya = einsum("ie,Pae->Pia", t1a, ba_vv)
    yb = einsum("ie,Pae->Pia", t1b, bb_vv)
    ka = einsum("jf,Pmf->Pmj", t1a, ba_ov)
    kb = einsum("jf,Pmf->Pmj", t1b, bb_ov)
    bt1_a = einsum("ma,Pme->Pae", t1a, ba_ov)
    bt1_b = einsum("ma,Pme->Pae", t1b, bb_ov)

    # 1. Fvv_ovvv[a,e] = sum_{m,f} t1[m,f] <m a || f e>
    #    = sum_P c_tot[P] B_vv[P,a,e] - sum_{P,m} Y[P,m,a] B_ov[P,m,e]
    fvv_a = add(
        einsum("P,Pae->ae", c_tot, ba_vv),
        einsum("Pma,Pme->ae", ya, ba_ov),
        coefficients=(1, -1),
    )
    fvv_b = add(
        einsum("P,Pae->ae", c_tot, bb_vv),
        einsum("Pma,Pme->ae", yb, bb_ov),
        coefficients=(1, -1),
    )

    # 2. r1_ovvv[i,a] = sum_e t1[i,e] Fvv_ovvv[a,e] - 1/2 sum_{m,e,f} t2[i,m,e,f] <m a || e f>
    #    For t2*govvv:
    #      same spin: -sum_{P,f} (sum_{m,e} t2_aa[i,m,e,f] ba_ov[P,m,e]) ba_vv[P,a,f]
    #      opp spin (alpha): +sum_{P,e} (sum_{m,f} t2_ab[i,m,e,f] bb_ov[P,m,f]) ba_vv[P,a,e]
    #      opp spin (beta):  +sum_{P,e} (sum_{m,f} t2_ab[m,i,f,e] ba_ov[P,m,f]) bb_vv[P,a,e]
    u_aa = einsum("imef,Pme->Pif", t2aa, ba_ov)
    u_ab_a = einsum("imef,Pmf->Pie", t2ab, bb_ov)
    u_bb = einsum("imef,Pme->Pif", t2bb, bb_ov)
    u_ab_b = einsum("mife,Pmf->Pie", t2ab, ba_ov)

    r1a = add(
        einsum("ie,ae->ia", t1a, fvv_a),
        einsum("Pif,Paf->ia", u_aa, ba_vv),
        einsum("Pie,Pae->ia", u_ab_a, ba_vv),
        coefficients=(1, -1, 1),
    )
    r1b = add(
        einsum("ie,ae->ia", t1b, fvv_b),
        einsum("Pif,Paf->ia", u_bb, bb_vv),
        einsum("Pie,Pae->ia", u_ab_b, bb_vv),
        coefficients=(1, -1, 1),
    )

    # 3. Doubles terms:
    # (3a) Fvv_ovvv -> r2: P(ab) t2[i,j,a,e] Fvv_ovvv[b,e]
    def _p_ab(node: Node) -> Node:
        return add(node, transpose(node, (0, 1, 3, 2)), coefficients=(1, -1))

    def _p_ij(node: Node) -> Node:
        return add(node, transpose(node, (1, 0, 2, 3)), coefficients=(1, -1))

    def _p_ij_ab(node: Node) -> Node:
        return _p_ij(_p_ab(node))

    r2aa_fvv = _p_ab(einsum("ijae,be->ijab", t2aa, fvv_a))
    r2bb_fvv = _p_ab(einsum("ijae,be->ijab", t2bb, fvv_b))
    r2ab_fvv = add(
        einsum("ijae,be->ijab", t2ab, fvv_b),
        einsum("ijeb,ae->ijab", t2ab, fvv_a),
        coefficients=(1, 1),
    )

    # (3b) Linear t1 * govvv -> r2: P(ij) t1[i,e] <j e || b a>
    #      Note <j e || b a> = (jb|ea) - (ja|eb) = B_ov[P,j,b] B_vv[P,e,a] - B_ov[P,j,a] B_vv[P,e,b]
    r2aa_lin = _p_ij_ab(einsum("Pia,Pjb->ijab", ya, ba_ov))
    r2bb_lin = _p_ij_ab(einsum("Pia,Pjb->ijab", yb, bb_ov))
    r2ab_lin = add(
        einsum("Pia,Pjb->ijab", ya, bb_ov),
        einsum("Pia,Pjb->ijab", ba_ov, yb),
        coefficients=(1, 1),
    )

    # (3c) Wovvo_ovvv -> r2: P(ij) P(ab) sum_{m,e} t2[i,m,a,e] (sum_f t1[j,f] <m b || e f>)
    #      Split into Coulomb (B_ov[P,m,e] Y[P,j,b]) and Exchange (-K[P,m,j] B_vv[P,b,e]):
    #      In spin-orbitals, M_a[P,i,a] = sum_{m,e} t2[i_a,m,a_a,e] B_ov[P,m,e]
    #                                   = sum_{m,e} (t2aa[i,m,a,e] ba_ov[P,m,e] + t2ab[i,m,a,e] bb_ov[P,m,e])
    #                        M_b[P,i,a] = sum_{m,e} (t2bb[i,m,a,e] bb_ov[P,m,e] + t2ab[m,i,e,a] ba_ov[P,m,e])
    m_a = add(
        einsum("imae,Pme->Pia", t2aa, ba_ov),
        einsum("imae,Pme->Pia", t2ab, bb_ov),
        coefficients=(1, 1),
    )
    m_b = add(
        einsum("imae,Pme->Pia", t2bb, bb_ov),
        einsum("miea,Pme->Pia", t2ab, ba_ov),
        coefficients=(1, 1),
    )
    # Coulomb Wovvo_ovvv:
    r2aa_wc = _p_ij_ab(einsum("Pia,Pjb->ijab", m_a, ya))
    r2bb_wc = _p_ij_ab(einsum("Pia,Pjb->ijab", m_b, yb))
    # For r2ab[i_a, j_b, a_a, b_b], P(ij)P(ab) gives four terms (only same-spin pairs survive):
    #   (i_a, a_a, j_b, b_b): +M_a[P,i,a] Y_b[P,j,b]
    #   (j_b, b_b, i_a, a_a): +M_b[P,j,b] Y_a[P,i,a]
    #   (i_a, b_b, j_b, a_a) & (j_b, a_a, i_a, b_b): exchange only (below)
    r2ab_wc = add(
        einsum("Pia,Pjb->ijab", m_a, yb),
        einsum("Pia,Pjb->ijab", ya, m_b),
        coefficients=(1, 1),
    )
    # Exchange Wovvo_ovvv (-t2[i,m,a,e] K[P,m,j] B_vv[P,b,e]):
    #   aa: -P(ij)P(ab) sum_{P,e} (sum_m t2aa[i,m,a,e] ka[P,m,j]) ba_vv[P,b,e]
    #   bb: -P(ij)P(ab) sum_{P,e} (sum_m t2bb[i,m,a,e] kb[P,m,j]) bb_vv[P,b,e]
    #   ab has 4 spin-allowed contractions:
    #     1) (i_a, a_a, j_b, b_b), m=b, e=b: -t2[i_a,m_b,a_a,e_b] kb[P,m,j] bb_vv[P,b,e]
    #     2) (j_b, b_b, i_a, a_a), m=a, e=a: -t2[j_b,m_a,b_b,e_a] ka[P,m,i] ba_vv[P,a,e]
    #        note t2[j_b,m_a,b_b,e_a] = t2ab[m,j,e,b]
    #     3) -(i_a, b_b, j_b, a_a), m=b, e=a: -(-t2[i_a,m_b,b_b,e_a]) * (-kb[P,m,j] ba_vv[P,a,e])
    #        note t2[i_a,m_b,b_b,e_a] = -t2ab[i,m,e,b], and Wovvo(m_b,a_a,e_a,j_b) = -kb[P,m,j] ba_vv[P,a,e]
    #        so (-1 from P(ab)) * (-t2ab[i,m,e,b]) * (-kb[P,m,j] ba_vv[P,a,e]) = -t2ab[i,m,e,b] kb[P,m,j] ba_vv[P,a,e]
    #     4) -(j_b, a_a, i_a, b_b), m=a, e=b: -(-t2[j_b,m_a,a_a,e_b]) * (-ka[P,m,i] bb_vv[P,b,e])
    #        note t2[j_b,m_a,a_a,e_b] = -t2ab[m,j,a,e] -> -t2ab[m,j,a,e] ka[P,m,i] bb_vv[P,b,e]
    wx_aa = einsum("imae,Pmj->Pijae", t2aa, ka)
    r2aa_wx = _p_ij_ab(einsum("Pijae,Pbe->ijab", wx_aa, ba_vv))
    wx_bb = einsum("imae,Pmj->Pijae", t2bb, kb)
    r2bb_wx = _p_ij_ab(einsum("Pijae,Pbe->ijab", wx_bb, bb_vv))

    wx_ab_1 = einsum("imae,Pmj->Pijae", t2ab, kb)
    wx_ab_2 = einsum("mjeb,Pmi->Pijeb", t2ab, ka)
    wx_ab_3 = einsum("imeb,Pmj->Pijeb", t2ab, kb)
    wx_ab_4 = einsum("mjae,Pmi->Pijae", t2ab, ka)
    r2ab_wx = add(
        einsum("Pijae,Pbe->ijab", wx_ab_1, bb_vv),
        einsum("Pijeb,Pae->ijab", wx_ab_2, ba_vv),
        einsum("Pijeb,Pae->ijab", wx_ab_3, ba_vv),
        einsum("Pijae,Pbe->ijab", wx_ab_4, bb_vv),
        coefficients=(-1, -1, -1, -1),
    )

    # (3d) Xooov -> r2: -P(ab) sum_m t1[m,a] * 1/2 sum_{e,f} tau[i,j,e,f] <m b || e f>
    #      = -P(ab) sum_{P,e,f} tau[i,j,e,f] B_t1[P,a,e] B_vv[P,b,f]
    #      (same spin: tau_ss_asym absorbs the 1/2 and antisymmetry; opp spin: 1/2*2 = 1).
    xa_proj = einsum("Pae,ijef->Pijaf", bt1_a, tau_aa_asym)
    r2aa_x = _p_ab(einsum("Pijaf,Pbf->ijab", xa_proj, ba_vv))
    xb_proj = einsum("Pae,ijef->Pijaf", bt1_b, tau_bb_asym)
    r2bb_x = _p_ab(einsum("Pijaf,Pbf->ijab", xb_proj, bb_vv))

    xab_proj1 = einsum("Pae,ijef->Pijaf", bt1_a, tau_ab)
    xab_proj2 = einsum("Pae,ijef->Pijaf", ba_vv, tau_ab)
    r2ab_x = add(
        einsum("Pijaf,Pbf->ijab", xab_proj1, bb_vv),
        einsum("Pijaf,Pbf->ijab", xab_proj2, bt1_b),
        coefficients=(-1, -1),
    )

    r2aa = add(
        r2aa_fvv, r2aa_lin, r2aa_wc, r2aa_wx, r2aa_x, coefficients=(1, 1, 1, -1, -1)
    )
    r2bb = add(
        r2bb_fvv, r2bb_lin, r2bb_wc, r2bb_wx, r2bb_x, coefficients=(1, 1, 1, -1, -1)
    )
    r2ab = add(
        r2ab_fvv, r2ab_lin, r2ab_wc, r2ab_wx, r2ab_x, coefficients=(1, 1, 1, 1, 1)
    )

    program = Program(
        {
            "r1a": r1a,
            "r1b": r1b,
            "r2aa": r2aa,
            "r2ab": r2ab,
            "r2bb": r2bb,
        },
        provenance={
            "method": "DF-UCCSD auxiliary-tiled ovvv residual",
            "version": VERSION,
            "maximum_intermediate_virtual_axes": 2,
        },
    )
    assert_virtual_bounded(program, max_virtual_rank=2)
    return program


def _df_uccsd_core_shape_spec() -> RuntimeShapeSpec:
    return RuntimeShapeSpec.from_spaces(
        dimensions=("oa", "ob", "va", "vb", "aux_slice"),
        simple_spaces={
            "oa": "oa",
            "ob": "ob",
            "va": "va",
            "vb": "vb",
            "df_ovvv_auxiliary": "aux_slice",
        },
    )


def _build_df_uccsd_hoisted_programs(
    oa: int, ob: int, va: int, vb: int, aux_slice: int
) -> tuple[Program, Program]:
    """Build Q-tiled hoisted DF-UCCSD auxiliary cuts (ZERO O(Q O^2 V^3)) and once-per-iter core combine.

    Splits the ovvv residual into:
      1. `hoist_aux`: Q-tiled O(Q O^2 V^2) cuts (`fvv_a, fvv_b, r1a_ovvv, r1b_ovvv,
         r2aa_lin_wc, r2bb_lin_wc, r2ab_lin_wc, wex_aa, wex_bb, wex_ba_b, wex_ab_a`),
         omitting `Xooov` which is algebraically fused into the symmetric `M = B_vv - B_t1` ladder.
      2. `hoist_core`: once-per-iteration contraction of summed `fvv` and `wex` with `t1`/`t2`.
    """
    layout = UCCSDLayout(oa, ob, va, vb)
    aux = IndexSpace("df_ovvv_auxiliary", "auxiliary", aux_slice)

    t1a = input_tensor(
        "t1a", replace(layout.blocks[0].spec, symmetries=(), differentiable=True)
    )
    t1b = input_tensor(
        "t1b", replace(layout.blocks[1].spec, symmetries=(), differentiable=True)
    )
    t2aa = input_tensor(
        "t2aa", replace(layout.blocks[2].spec, symmetries=(), differentiable=True)
    )
    t2ab = input_tensor(
        "t2ab", replace(layout.blocks[3].spec, symmetries=(), differentiable=True)
    )
    t2bb = input_tensor(
        "t2bb", replace(layout.blocks[4].spec, symmetries=(), differentiable=True)
    )

    oa_sp, va_sp = (idx.space for idx in t1a.spec.indices)
    ob_sp, vb_sp = (idx.space for idx in t1b.spec.indices)

    def _df_in(name: str, s1: IndexSpace, s2: IndexSpace) -> Node:
        return input_tensor(
            name,
            TensorSpec(
                (Index("P", aux), Index("p", s1), Index("q", s2)),
                representation="spin_orbital",
                role="parameter",
                differentiable=True,
            ),
        )

    ba_ov = _df_in("ba_ov", oa_sp, va_sp)
    ba_vv = _df_in("ba_vv", va_sp, va_sp)
    bb_ov = _df_in("bb_ov", ob_sp, vb_sp)
    bb_vv = _df_in("bb_vv", vb_sp, vb_sp)

    c_tot = add(
        einsum("mf,Pmf->P", t1a, ba_ov),
        einsum("mf,Pmf->P", t1b, bb_ov),
        coefficients=(1, 1),
    )
    ya = einsum("ie,Pae->Pia", t1a, ba_vv)
    yb = einsum("ie,Pae->Pia", t1b, bb_vv)
    ka = einsum("jf,Pmf->Pmj", t1a, ba_ov)
    kb = einsum("jf,Pmf->Pmj", t1b, bb_ov)

    fvv_a = add(
        einsum("P,Pae->ae", c_tot, ba_vv),
        einsum("Pma,Pme->ae", ya, ba_ov),
        coefficients=(1, -1),
    )
    fvv_b = add(
        einsum("P,Pae->ae", c_tot, bb_vv),
        einsum("Pma,Pme->ae", yb, bb_ov),
        coefficients=(1, -1),
    )

    u_aa = einsum("imef,Pme->Pif", t2aa, ba_ov)
    u_ab_a = einsum("imef,Pmf->Pie", t2ab, bb_ov)
    u_bb = einsum("imef,Pme->Pif", t2bb, bb_ov)
    u_ab_b = einsum("mife,Pmf->Pie", t2ab, ba_ov)
    r1a_ovvv = add(
        einsum("Pif,Paf->ia", u_aa, ba_vv),
        einsum("Pie,Pae->ia", u_ab_a, ba_vv),
        coefficients=(-1, 1),
    )
    r1b_ovvv = add(
        einsum("Pif,Paf->ia", u_bb, bb_vv),
        einsum("Pie,Pae->ia", u_ab_b, bb_vv),
        coefficients=(-1, 1),
    )

    def _p_ab(node: Node) -> Node:
        return add(node, transpose(node, (0, 1, 3, 2)), coefficients=(1, -1))

    def _p_ij(node: Node) -> Node:
        return add(node, transpose(node, (1, 0, 2, 3)), coefficients=(1, -1))

    def _p_ij_ab(node: Node) -> Node:
        return _p_ij(_p_ab(node))

    m_a = add(
        einsum("imae,Pme->Pia", t2aa, ba_ov),
        einsum("imae,Pme->Pia", t2ab, bb_ov),
        coefficients=(1, 1),
    )
    m_b = add(
        einsum("imae,Pme->Pia", t2bb, bb_ov),
        einsum("miea,Pme->Pia", t2ab, ba_ov),
        coefficients=(1, 1),
    )
    ba_ov_plus_ma = add(ba_ov, m_a, coefficients=(1, 1))
    bb_ov_plus_mb = add(bb_ov, m_b, coefficients=(1, 1))
    r2aa_lin_wc = _p_ij_ab(einsum("Pia,Pjb->ijab", ya, ba_ov_plus_ma))
    r2bb_lin_wc = _p_ij_ab(einsum("Pia,Pjb->ijab", yb, bb_ov_plus_mb))
    r2ab_lin_wc = add(
        einsum("Pia,Pjb->ijab", ya, bb_ov_plus_mb),
        einsum("Pia,Pjb->ijab", ba_ov_plus_ma, yb),
        coefficients=(1, 1),
    )

    wex_aa = einsum("Pmj,Pbe->mjbe", ka, ba_vv)
    wex_bb = einsum("Pmj,Pbe->mjbe", kb, bb_vv)
    wex_ba_b = einsum("Pmj,Pae->mjae", kb, ba_vv)
    wex_ab_a = einsum("Pmi,Pbe->mibe", ka, bb_vv)

    hoist_aux = Program(
        {
            "fvv_a": fvv_a,
            "fvv_b": fvv_b,
            "r1a_ovvv": r1a_ovvv,
            "r1b_ovvv": r1b_ovvv,
            "r2aa_lin_wc": r2aa_lin_wc,
            "r2ab_lin_wc": r2ab_lin_wc,
            "r2bb_lin_wc": r2bb_lin_wc,
            "wex_aa": wex_aa,
            "wex_bb": wex_bb,
            "wex_ba_b": wex_ba_b,
            "wex_ab_a": wex_ab_a,
        },
        provenance={"method": "DF-UCCSD hoisted auxiliary cuts (zero O(Q O^2 V^3))"},
    )
    assert_virtual_bounded(hoist_aux, max_virtual_rank=2)

    def _cut_in(name: str, spaces: tuple[IndexSpace, ...]) -> Node:
        labels = ("p", "q", "r", "s")[: len(spaces)]
        return input_tensor(
            name,
            TensorSpec(
                tuple(Index(lbl, sp) for lbl, sp in zip(labels, spaces, strict=True)),
                representation="spin_orbital",
                role="parameter",
                differentiable=True,
            ),
        )

    fvv_a_in = _cut_in("fvv_a", (va_sp, va_sp))
    fvv_b_in = _cut_in("fvv_b", (vb_sp, vb_sp))
    wex_aa_in = _cut_in("wex_aa", (oa_sp, oa_sp, va_sp, va_sp))
    wex_bb_in = _cut_in("wex_bb", (ob_sp, ob_sp, vb_sp, vb_sp))
    wex_ba_b_in = _cut_in("wex_ba_b", (ob_sp, ob_sp, va_sp, va_sp))
    wex_ab_a_in = _cut_in("wex_ab_a", (oa_sp, oa_sp, vb_sp, vb_sp))

    r1a_h = einsum("ie,ae->ia", t1a, fvv_a_in)
    r1b_h = einsum("ie,ae->ia", t1b, fvv_b_in)
    r2aa_h = add(
        _p_ab(einsum("ijae,be->ijab", t2aa, fvv_a_in)),
        _p_ij_ab(einsum("imae,mjbe->ijab", t2aa, wex_aa_in)),
        coefficients=(1, -1),
    )
    r2bb_h = add(
        _p_ab(einsum("ijae,be->ijab", t2bb, fvv_b_in)),
        _p_ij_ab(einsum("imae,mjbe->ijab", t2bb, wex_bb_in)),
        coefficients=(1, -1),
    )
    r2ab_h = add(
        einsum("ijae,be->ijab", t2ab, fvv_b_in),
        einsum("ijeb,ae->ijab", t2ab, fvv_a_in),
        einsum("imae,mjbe->ijab", t2ab, wex_bb_in),
        einsum("mjeb,miae->ijab", t2ab, wex_aa_in),
        einsum("imeb,mjae->ijab", t2ab, wex_ba_b_in),
        einsum("mjae,mibe->ijab", t2ab, wex_ab_a_in),
        coefficients=(1, 1, -1, -1, -1, -1),
    )
    hoist_core = Program(
        {
            "r1a": r1a_h,
            "r1b": r1b_h,
            "r2aa": r2aa_h,
            "r2ab": r2ab_h,
            "r2bb": r2bb_h,
        },
        provenance={"method": "DF-UCCSD hoisted core combine (fvv + wex)"},
    )
    assert_virtual_bounded(hoist_core, max_virtual_rank=2)
    return hoist_aux, hoist_core


def _build_df_uccsd_sym_ladder_ss_programs(
    npair: int = 16, nocc: int = 8, nvir: int = 80, aux_slice: int = 16
) -> tuple[Program, Program, Program]:
    """Combined same-spin (aa/bb) ladder + Xooov on strict i < j pairs via M = B_vv - B_t1."""
    p_sp = IndexSpace("pair", "pair", npair)
    o_sp = IndexSpace("occupied", "occupied", nocc)
    v_sp = IndexSpace("virtual", "virtual", nvir)
    q_sp = IndexSpace("df_aux", "auxiliary", aux_slice)

    bov = input_tensor(
        "bov",
        TensorSpec(
            (Index("q", q_sp), Index("m", o_sp), Index("e", v_sp)),
            role="parameter",
            differentiable=True,
            representation="spin_orbital",
        ),
    )
    bvv = input_tensor(
        "bvv",
        TensorSpec(
            (Index("q", q_sp), Index("a", v_sp), Index("e", v_sp)),
            role="parameter",
            differentiable=True,
            representation="spin_orbital",
        ),
    )
    t1 = input_tensor(
        "t1",
        TensorSpec(
            (Index("m", o_sp), Index("a", v_sp)),
            role="parameter",
            differentiable=True,
            representation="spin_orbital",
        ),
    )
    tau_p = input_tensor(
        "tau_p",
        TensorSpec(
            (Index("p", p_sp), Index("e", v_sp), Index("f", v_sp)),
            role="parameter",
            differentiable=True,
            representation="spin_orbital",
        ),
    )
    bt1 = einsum("ma,qme->qae", t1, bov)
    m_eff = add(bvv, bt1, coefficients=(Fraction(1), Fraction(-1)))
    x_mid = einsum("qae,pef->paqf", m_eff, tau_p)
    y_p = einsum("paqf,qbf->pab", x_mid, m_eff)
    g_mid = einsum("qme,pef->pmqf", bov, tau_p)
    h_p = einsum("pmqf,qnf->pmn", g_mid, bov)
    tile_prog = Program(
        {"y_p": y_p, "h_p": h_p}, provenance={"method": "DF-UCCSD ss sym ladder tile"}
    )
    assert_virtual_bounded(tile_prog, max_virtual_rank=2)
    hp_prog = Program(
        {"h_p": h_p}, provenance={"method": "DF-UCCSD ss sym ladder hp-only"}
    )
    assert_virtual_bounded(hp_prog, max_virtual_rank=2)

    y_in = input_tensor(
        "y_p",
        TensorSpec(
            (Index("p", p_sp), Index("a", v_sp), Index("b", v_sp)),
            role="parameter",
            differentiable=True,
            representation="spin_orbital",
        ),
    )
    h_in = input_tensor(
        "h_p",
        TensorSpec(
            (Index("p", p_sp), Index("m", o_sp), Index("n", o_sp)),
            role="parameter",
            differentiable=True,
            representation="spin_orbital",
        ),
    )
    t1_f = input_tensor(
        "t1",
        TensorSpec(
            (Index("m", o_sp), Index("a", v_sp)),
            role="parameter",
            differentiable=True,
            representation="spin_orbital",
        ),
    )
    r2_p = add(
        y_in,
        einsum("ma,nb,pmn->pab", t1_f, t1_f, h_in),
        coefficients=(Fraction(1), Fraction(-1)),
    )
    fin_prog = Program(
        {"r2_p": r2_p}, provenance={"method": "DF-UCCSD ss sym ladder finalize"}
    )
    assert_virtual_bounded(fin_prog, max_virtual_rank=2)
    return tile_prog, fin_prog, hp_prog


def _build_df_uccsd_sym_ladder_ab_programs(
    npair: int = 16,
    oa: int = 8,
    ob: int = 7,
    va: int = 80,
    vb: int = 80,
    aux_slice: int = 16,
) -> tuple[Program, Program, Program]:
    """Combined opposite-spin (ab) ladder + Xooov tiled over pair chunks via Ma, Mb."""
    p_sp = IndexSpace("pair", "pair", npair)
    oa_sp = IndexSpace("oa", "occupied", oa, spin="alpha")
    ob_sp = IndexSpace("ob", "occupied", ob, spin="beta")
    va_sp = IndexSpace("va", "virtual", va, spin="alpha")
    vb_sp = IndexSpace("vb", "virtual", vb, spin="beta")
    q_sp = IndexSpace("df_aux", "auxiliary", aux_slice)

    def _in(name: str, spaces: tuple[IndexSpace, ...]) -> Node:
        labels = ("q", "p", "r")[: len(spaces)]
        return input_tensor(
            name,
            TensorSpec(
                tuple(Index(lbl, sp) for lbl, sp in zip(labels, spaces, strict=True)),
                role="parameter",
                differentiable=True,
                representation="spin_orbital",
            ),
        )

    ba_ov = _in("ba_ov", (q_sp, oa_sp, va_sp))
    ba_vv = _in("ba_vv", (q_sp, va_sp, va_sp))
    bb_ov = _in("bb_ov", (q_sp, ob_sp, vb_sp))
    bb_vv = _in("bb_vv", (q_sp, vb_sp, vb_sp))
    t1a = _in("t1a", (oa_sp, va_sp))
    t1b = _in("t1b", (ob_sp, vb_sp))
    tau_p = _in("tau_p", (p_sp, va_sp, vb_sp))

    bt1_a = einsum("ma,qme->qae", t1a, ba_ov)
    bt1_b = einsum("nb,qnf->qbf", t1b, bb_ov)
    ma_eff = add(ba_vv, bt1_a, coefficients=(Fraction(1), Fraction(-1)))
    mb_eff = add(bb_vv, bt1_b, coefficients=(Fraction(1), Fraction(-1)))
    x_mid = einsum("qae,pef->paqf", ma_eff, tau_p)
    y_p = einsum("paqf,qbf->pab", x_mid, mb_eff)
    g_mid = einsum("qme,pef->pmqf", ba_ov, tau_p)
    h_p = einsum("pmqf,qnf->pmn", g_mid, bb_ov)
    tile_prog = Program(
        {"y_p": y_p, "h_p": h_p}, provenance={"method": "DF-UCCSD ab sym ladder tile"}
    )
    assert_virtual_bounded(tile_prog, max_virtual_rank=2)
    hp_prog = Program(
        {"h_p": h_p}, provenance={"method": "DF-UCCSD ab sym ladder hp-only"}
    )
    assert_virtual_bounded(hp_prog, max_virtual_rank=2)

    y_in = _in("y_p", (p_sp, va_sp, vb_sp))
    h_in = _in("h_p", (p_sp, oa_sp, ob_sp))
    t1a_f = _in("t1a", (oa_sp, va_sp))
    t1b_f = _in("t1b", (ob_sp, vb_sp))
    r2_p = add(
        y_in,
        einsum("ma,nb,pmn->pab", t1a_f, t1b_f, h_in),
        coefficients=(Fraction(1), Fraction(-1)),
    )
    fin_prog = Program(
        {"r2_p": r2_p}, provenance={"method": "DF-UCCSD ab sym ladder finalize"}
    )
    assert_virtual_bounded(fin_prog, max_virtual_rank=2)
    return tile_prog, fin_prog, hp_prog


def _df_uccsd_core_aot_functions(backend: str) -> tuple[RuntimeAotFunction, ...]:
    core_primal = build_df_uccsd_core_program(_REP_OA, _REP_OB, _REP_VA, _REP_VB)
    core_outputs = ("correlation_energy", "r1a", "r1b", "r2aa", "r2ab", "r2bb")
    core_amp_vjp = transpose_program(
        core_primal, core_outputs, inputs=BLOCK_NAMES
    ).program
    core_param_vjp = transpose_program(
        core_primal, core_outputs, inputs=CANONICAL_CORE_PARAMETERS
    ).program

    ovvv_primal = build_df_uccsd_ovvv_tile_program(
        _REP_OA, _REP_OB, _REP_VA, _REP_VB, _REP_AUX
    )
    ovvv_outputs = ("r1a", "r1b", "r2aa", "r2ab", "r2bb")
    ovvv_amp_vjp = transpose_program(
        ovvv_primal, ovvv_outputs, inputs=BLOCK_NAMES
    ).program
    ovvv_factor_vjp = transpose_program(
        ovvv_primal, ovvv_outputs, inputs=OVVV_TILE_FACTOR_PARAMETERS
    ).program

    fns = []
    for name, prog in (
        ("df_uccsd_core_primal", core_primal),
        ("df_uccsd_core_amp_vjp", core_amp_vjp),
        ("df_uccsd_core_param_vjp", core_param_vjp),
        ("df_uccsd_ovvv_tile_primal", ovvv_primal),
        ("df_uccsd_ovvv_tile_amp_vjp", ovvv_amp_vjp),
        ("df_uccsd_ovvv_tile_factor_vjp", ovvv_factor_vjp),
    ):
        prep = prepare_runtime_program(
            prog, backend=backend, preserve_reduction_order=False
        )
        assert_virtual_bounded(prep, max_virtual_rank=2)
        fns.append(RuntimeAotFunction(name, prep))
    return tuple(fns)


def emit_df_uccsd_core_aot_cpu(
    *, namespace: str = "generativeqc::cc::df_uccsd_core_aot"
) -> str:
    """Emit dynamic-dimension BLAS-backed CPU AOT kernels for DF-UCCSD core + ovvv tiles."""
    return emit_runtime_aot_cpu(
        _df_uccsd_core_aot_functions("cpu"),
        _df_uccsd_core_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.uccsd_df_core; do not edit.",
    )


def _df_uccsd_cuda_extension_blocks(
    core_fns: tuple[RuntimeAotFunction, ...], namespace: str
) -> str:
    """Emit FP32, hoisted, and symmetric-ladder CUDA namespaces for DF-UCCSD."""
    core_amp_vjp_fn = next(fn for fn in core_fns if fn.name == "df_uccsd_core_amp_vjp")
    core_fp32_header = emit_f12_runtime_aot_cuda(
        (RuntimeAotFunction("df_uccsd_core_amp_vjp_fp32", core_amp_vjp_fn.program),),
        _df_uccsd_core_shape_spec(),
        namespace=f"{namespace}::fp32",
        scalar_type="float",
        include_header_preamble=False,
    )

    hoist_aux, hoist_core = _build_df_uccsd_hoisted_programs(8, 7, 80, 80, 16)
    hoist_aux_outs = tuple(hoist_aux.outputs.keys())
    hoist_core_outs = tuple(hoist_core.outputs.keys())
    hoist_core_inputs = (
        *BLOCK_NAMES,
        "fvv_a",
        "fvv_b",
        "wex_aa",
        "wex_bb",
        "wex_ba_b",
        "wex_ab_a",
    )
    hoist_aux_amp_vjp = transpose_program(
        hoist_aux, hoist_aux_outs, inputs=BLOCK_NAMES
    ).program
    hoist_aux_fac_vjp = transpose_program(
        hoist_aux, hoist_aux_outs, inputs=OVVV_TILE_FACTOR_PARAMETERS
    ).program
    hoist_core_vjp = transpose_program(
        hoist_core, hoist_core_outs, inputs=hoist_core_inputs
    ).program

    hoist_aux_prep = prepare_runtime_program(
        hoist_aux, backend="cuda", preserve_reduction_order=False
    )
    hoist_aux_amp_vjp_prep = prepare_runtime_program(
        hoist_aux_amp_vjp, backend="cuda", preserve_reduction_order=False
    )
    hoist_core_vjp_prep = prepare_runtime_program(
        hoist_core_vjp, backend="cuda", preserve_reduction_order=False
    )
    hoist_fns = (
        RuntimeAotFunction("df_uccsd_hoist_aux_tiled", hoist_aux_prep),
        RuntimeAotFunction("df_uccsd_hoist_aux_amp_vjp", hoist_aux_amp_vjp_prep),
        RuntimeAotFunction(
            "df_uccsd_hoist_aux_factor_vjp",
            prepare_runtime_program(
                hoist_aux_fac_vjp, backend="cuda", preserve_reduction_order=False
            ),
        ),
        RuntimeAotFunction(
            "df_uccsd_hoist_core_combine",
            prepare_runtime_program(
                hoist_core, backend="cuda", preserve_reduction_order=False
            ),
        ),
        RuntimeAotFunction("df_uccsd_hoist_core_combine_vjp", hoist_core_vjp_prep),
    )
    hoist_fp64_header = emit_f12_runtime_aot_cuda(
        hoist_fns,
        _df_uccsd_core_shape_spec(),
        namespace=f"{namespace}::hoist",
        include_header_preamble=False,
    )
    hoist_fp32_header = emit_f12_runtime_aot_cuda(
        (
            RuntimeAotFunction("df_uccsd_hoist_aux_tiled_fp32", hoist_aux_prep),
            RuntimeAotFunction(
                "df_uccsd_hoist_aux_amp_vjp_fp32", hoist_aux_amp_vjp_prep
            ),
            RuntimeAotFunction(
                "df_uccsd_hoist_core_combine_vjp_fp32", hoist_core_vjp_prep
            ),
        ),
        _df_uccsd_core_shape_spec(),
        namespace=f"{namespace}::hoist_fp32",
        scalar_type="float",
        include_header_preamble=False,
    )

    ss_tile, ss_fin, ss_hp = _build_df_uccsd_sym_ladder_ss_programs(16, 8, 80, 16)
    ss_tile_prep = prepare_runtime_program(
        ss_tile, backend="cuda", preserve_reduction_order=False
    )
    ss_fin_vjp = transpose_program(
        ss_fin, ("r2_p",), inputs=("y_p", "h_p", "t1")
    ).program
    ss_fin_vjp_prep = prepare_runtime_program(
        ss_fin_vjp, backend="cuda", preserve_reduction_order=False
    )
    ss_tile_amp_vjp = transpose_program(
        ss_tile, ("y_p", "h_p"), inputs=("tau_p", "t1")
    ).program
    ss_tile_fac_vjp = transpose_program(
        ss_tile, ("y_p", "h_p"), inputs=("bov", "bvv")
    ).program
    ss_shape = RuntimeShapeSpec.from_spaces(
        dimensions=("npair", "nocc", "nvir", "aux_slice"),
        simple_spaces={
            "pair": "npair",
            "occupied": "nocc",
            "virtual": "nvir",
            "df_aux": "aux_slice",
        },
    )
    ss_fp64_header = emit_f12_runtime_aot_cuda(
        (
            RuntimeAotFunction("df_uccsd_ladder_ss_tile", ss_tile_prep),
            RuntimeAotFunction(
                "df_uccsd_ladder_ss_hp_tile",
                prepare_runtime_program(
                    ss_hp, backend="cuda", preserve_reduction_order=False
                ),
            ),
            RuntimeAotFunction(
                "df_uccsd_ladder_ss_finalize",
                prepare_runtime_program(
                    ss_fin, backend="cuda", preserve_reduction_order=False
                ),
            ),
            RuntimeAotFunction("df_uccsd_ladder_ss_finalize_vjp", ss_fin_vjp_prep),
            RuntimeAotFunction(
                "df_uccsd_ladder_ss_tile_amp_vjp",
                prepare_runtime_program(
                    ss_tile_amp_vjp, backend="cuda", preserve_reduction_order=False
                ),
            ),
            RuntimeAotFunction(
                "df_uccsd_ladder_ss_tile_factor_vjp",
                prepare_runtime_program(
                    ss_tile_fac_vjp, backend="cuda", preserve_reduction_order=False
                ),
            ),
        ),
        ss_shape,
        namespace=f"{namespace}::ladder_ss",
        include_header_preamble=False,
    )
    ss_fp32_header = emit_f12_runtime_aot_cuda(
        (
            RuntimeAotFunction("df_uccsd_ladder_ss_tile_fp32", ss_tile_prep),
            RuntimeAotFunction("df_uccsd_ladder_ss_finalize_vjp_fp32", ss_fin_vjp_prep),
        ),
        ss_shape,
        namespace=f"{namespace}::ladder_ss_fp32",
        scalar_type="float",
        include_header_preamble=False,
    )

    ab_tile, ab_fin, ab_hp = _build_df_uccsd_sym_ladder_ab_programs(
        16, 8, 7, 80, 80, 16
    )
    ab_tile_prep = prepare_runtime_program(
        ab_tile, backend="cuda", preserve_reduction_order=False
    )
    ab_fin_vjp = transpose_program(
        ab_fin, ("r2_p",), inputs=("y_p", "h_p", "t1a", "t1b")
    ).program
    ab_fin_vjp_prep = prepare_runtime_program(
        ab_fin_vjp, backend="cuda", preserve_reduction_order=False
    )
    ab_tile_amp_vjp = transpose_program(
        ab_tile, ("y_p", "h_p"), inputs=("tau_p", "t1a", "t1b")
    ).program
    ab_tile_fac_vjp = transpose_program(
        ab_tile, ("y_p", "h_p"), inputs=("ba_ov", "ba_vv", "bb_ov", "bb_vv")
    ).program
    ab_shape = RuntimeShapeSpec.from_spaces(
        dimensions=("npair", "oa", "ob", "va", "vb", "aux_slice"),
        simple_spaces={
            "pair": "npair",
            "oa": "oa",
            "ob": "ob",
            "va": "va",
            "vb": "vb",
            "df_aux": "aux_slice",
        },
    )
    ab_fp64_header = emit_f12_runtime_aot_cuda(
        (
            RuntimeAotFunction("df_uccsd_ladder_ab_tile", ab_tile_prep),
            RuntimeAotFunction(
                "df_uccsd_ladder_ab_hp_tile",
                prepare_runtime_program(
                    ab_hp, backend="cuda", preserve_reduction_order=False
                ),
            ),
            RuntimeAotFunction(
                "df_uccsd_ladder_ab_finalize",
                prepare_runtime_program(
                    ab_fin, backend="cuda", preserve_reduction_order=False
                ),
            ),
            RuntimeAotFunction("df_uccsd_ladder_ab_finalize_vjp", ab_fin_vjp_prep),
            RuntimeAotFunction(
                "df_uccsd_ladder_ab_tile_amp_vjp",
                prepare_runtime_program(
                    ab_tile_amp_vjp, backend="cuda", preserve_reduction_order=False
                ),
            ),
            RuntimeAotFunction(
                "df_uccsd_ladder_ab_tile_factor_vjp",
                prepare_runtime_program(
                    ab_tile_fac_vjp, backend="cuda", preserve_reduction_order=False
                ),
            ),
        ),
        ab_shape,
        namespace=f"{namespace}::ladder_ab",
        include_header_preamble=False,
    )
    ab_fp32_header = emit_f12_runtime_aot_cuda(
        (
            RuntimeAotFunction("df_uccsd_ladder_ab_tile_fp32", ab_tile_prep),
            RuntimeAotFunction("df_uccsd_ladder_ab_finalize_vjp_fp32", ab_fin_vjp_prep),
        ),
        ab_shape,
        namespace=f"{namespace}::ladder_ab_fp32",
        scalar_type="float",
        include_header_preamble=False,
    )
    return (
        f"{core_fp32_header}\n{hoist_fp64_header}\n{hoist_fp32_header}\n"
        f"{ss_fp64_header}\n{ss_fp32_header}\n{ab_fp64_header}\n{ab_fp32_header}"
    )


def emit_df_uccsd_core_aot_cuda(
    *, namespace: str = "generativeqc::cc::df_uccsd_core_cuda_aot"
) -> str:
    """Emit dynamic-dimension cuBLAS-backed CUDA AOT kernels for DF-UCCSD core, hoisted cuts, and sym ladders."""
    core_fns = _df_uccsd_core_aot_functions("cuda")
    base_header = emit_f12_runtime_aot_cuda(
        core_fns,
        _df_uccsd_core_shape_spec(),
        namespace=namespace,
        banner="Generated by generativeqc_compiler.cc.uccsd_df_core; do not edit.",
    )
    ext_blocks = _df_uccsd_cuda_extension_blocks(core_fns, namespace)
    return f"{base_header}\n{ext_blocks}"


def emit_df_uccsd_core_aot_cpu_split(
    *,
    header_include: str,
    shard_count: int = 4,
    namespace: str = "generativeqc::cc::df_uccsd_core_aot",
) -> tuple[str, tuple[str, ...]]:
    """Emit compact declaration header + parallel CPU `.cpp` shards for DF-UCCSD core."""
    return emit_runtime_aot_cpu_split(
        _df_uccsd_core_aot_functions("cpu"),
        _df_uccsd_core_shape_spec(),
        namespace=namespace,
        header_include=header_include,
        shard_count=shard_count,
        banner="Generated by generativeqc_compiler.cc.uccsd_df_core; do not edit.",
    )


def emit_df_uccsd_core_aot_cuda_split(
    *,
    header_include: str,
    shard_count: int = 5,
    namespace: str = "generativeqc::cc::df_uccsd_core_cuda_aot",
) -> tuple[str, tuple[str, ...]]:
    """Emit compact declaration header + parallel CUDA `.cu` shards for DF-UCCSD core."""
    core_fns = _df_uccsd_core_aot_functions("cuda")
    hdr, shards = emit_runtime_aot_cuda_split(
        core_fns,
        _df_uccsd_core_shape_spec(),
        namespace=namespace,
        header_include=header_include,
        shard_count=shard_count,
        banner="Generated by generativeqc_compiler.cc.uccsd_df_core; do not edit.",
    )
    ext_blocks = _df_uccsd_cuda_extension_blocks(core_fns, namespace)
    full_hdr = (
        f"{hdr}\n"
        "#ifndef GENERATIVEQC_AOT_SHARD_IMPLEMENTATION\n"
        "#include <cmath>\n"
        "#include <string>\n"
        f"{ext_blocks}\n"
        "#endif  // GENERATIVEQC_AOT_SHARD_IMPLEMENTATION\n"
    )
    guarded_shards = tuple(
        f"#define GENERATIVEQC_AOT_SHARD_IMPLEMENTATION 1\n{shard}" for shard in shards
    )
    return full_hdr, guarded_shards
