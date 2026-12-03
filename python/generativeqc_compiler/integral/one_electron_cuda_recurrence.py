"""Declarative Recurrence IR builders for CUDA one-electron S/T/V values and gradients.

Replaces the symbolically unrolled CUDA scalar DAG headers
(``generated_one_electron_values.cuh``, ``generated_one_electron_derivatives.cuh``,
their through-f families, and COSX specializations — ~43.7 MB / 1.18M lines total)
with compact, GPU-friendly recurrences emitted via ``recurrence_cpp.py``:

- 1D Obara--Saika overlap tables ``s[L+2][L+2]`` (<= 36 doubles for values,
  <= 42 doubles for gradients) with symmetric kinetic energy ``T_{1D}``;
- 1D ping-pong Hermite row evaluation (<= 10 doubles, zero 3D Hermite arrays);
- Tetrahedral in-place 3D Coulomb recurrence ``r0[N_tet]`` derived automatically
  from ``prove_inplace_reverse_schedule(storage="tetrahedral", external_boys=True)``,
  reducing per-thread Coulomb scratch by ~4.4x relative to a cubic 3D table and
  sizing ``r0`` per shell-pair angular sum ``a + b`` (1 double for s/s up to
  165 doubles for g/g values and 220 doubles for g/g gradients).
"""

from __future__ import annotations

import math

from .recurrence_ir import (
    AccumScalar,
    CallStmt,
    CoulombRecurrence3D,
    ForLoop,
    IdxArrayLoad,
    IdxConst,
    IdxExpr,
    IdxVar,
    IfStmt,
    LocalArray,
    LocalIdx,
    LocalScalar,
    ParamSpec,
    RecurrenceFunc,
    RecurrenceModule,
    RecurrenceStmt,
    ReturnScalar,
    StaticIntTable,
    TableLoad,
    TableSliceRef,
    TableStore,
    ValConst,
    ValExpr,
    ValIdx,
    ValVar,
    prove_inplace_reverse_schedule,
    tetrahedral_index_expr,
    tetrahedral_index_tables,
)
from .shell_spec import AXES, cartesian_components


def _build_fill_overlap_1d(max_a_dim: int, max_b_dim: int) -> RecurrenceFunc:
    """1D Obara--Saika overlap table s[a][b] for 0 <= a <= max_a, 0 <= b <= max_b."""
    max_a = IdxVar("max_a")
    max_b = IdxVar("max_b")
    a = IdxVar("a")
    b = IdxVar("b")
    pa = ValVar("pa")
    pb = ValVar("pb")
    inv_2p = ValVar("inv_2p")

    body: tuple[RecurrenceStmt, ...] = (
        TableStore("s", (IdxConst(0), IdxConst(0)), ValConst(1.0)),
        ForLoop(
            "a",
            IdxConst(0),
            max_a,
            (
                LocalScalar("val", pa * TableLoad("s", (a, IdxConst(0)))),
                IfStmt(
                    a.gt(0),
                    (
                        AccumScalar(
                            "val",
                            ValIdx(a) * inv_2p * TableLoad("s", (a - 1, IdxConst(0))),
                        ),
                    ),
                ),
                TableStore("s", (a + 1, IdxConst(0)), ValVar("val")),
            ),
            inclusive=False,
        ),
        ForLoop(
            "b",
            IdxConst(0),
            max_b,
            (
                ForLoop(
                    "a",
                    IdxConst(0),
                    max_a,
                    (
                        LocalScalar("val", pb * TableLoad("s", (a, b))),
                        IfStmt(
                            a.gt(0),
                            (
                                AccumScalar(
                                    "val",
                                    ValIdx(a) * inv_2p * TableLoad("s", (a - 1, b)),
                                ),
                            ),
                        ),
                        IfStmt(
                            b.gt(0),
                            (
                                AccumScalar(
                                    "val",
                                    ValIdx(b) * inv_2p * TableLoad("s", (a, b - 1)),
                                ),
                            ),
                        ),
                        TableStore("s", (a, b + 1), ValVar("val")),
                    ),
                ),
            ),
            inclusive=False,
        ),
    )
    return RecurrenceFunc(
        name="fill_overlap_1d",
        return_type="void",
        params=(
            ParamSpec("max_a", "unsigned"),
            ParamSpec("max_b", "unsigned"),
            ParamSpec("pa", "double"),
            ParamSpec("pb", "double"),
            ParamSpec("inv_2p", "double"),
            ParamSpec("s", "table", (max_a_dim, max_b_dim)),
        ),
        body=body,
        detail=True,
    )


def _build_fill_hermite_row(max_len: int) -> RecurrenceFunc:
    """Compute single 1D Hermite row E(a, b, 0..a+b) via two 1D ping-pong rows."""
    a = IdxVar("a")
    b = IdxVar("b")
    i = IdxVar("i")
    j = IdxVar("j")
    t = IdxVar("t")
    pa = ValVar("pa")
    pb = ValVar("pb")
    inv_2p = ValVar("inv_2p")

    def _step_body(len_expr: IdxExpr, shift: ValExpr) -> tuple[RecurrenceStmt, ...]:
        return (
            ForLoop(
                "t",
                IdxConst(0),
                len_expr + 1,
                (
                    LocalScalar("val", ValConst(0.0)),
                    IfStmt(
                        t.gt(0),
                        (AccumScalar("val", inv_2p * TableLoad("out", (t - 1,))),),
                    ),
                    IfStmt(
                        t.le(len_expr),
                        (AccumScalar("val", shift * TableLoad("out", (t,))),),
                    ),
                    IfStmt(
                        (t + 1).le(len_expr),
                        (
                            AccumScalar(
                                "val", ValIdx(t + 1) * TableLoad("out", (t + 1,))
                            ),
                        ),
                    ),
                    TableStore("buf", (t,), ValVar("val")),
                ),
            ),
            ForLoop(
                "t",
                IdxConst(0),
                len_expr + 1,
                (TableStore("out", (t,), TableLoad("buf", (t,))),),
            ),
        )

    body: tuple[RecurrenceStmt, ...] = (
        LocalArray("buf", (max_len,)),
        TableStore("out", (IdxConst(0),), ValConst(1.0)),
        ForLoop("i", IdxConst(0), a, _step_body(i, pa), inclusive=False),
        ForLoop("j", IdxConst(0), b, _step_body(a + j, pb), inclusive=False),
    )
    return RecurrenceFunc(
        name="fill_hermite_row",
        return_type="void",
        params=(
            ParamSpec("a", "unsigned"),
            ParamSpec("b", "unsigned"),
            ParamSpec("pa", "double"),
            ParamSpec("pb", "double"),
            ParamSpec("inv_2p", "double"),
            ParamSpec("out", "double_ptr"),
        ),
        body=body,
        detail=True,
    )


def _build_eval_st(max_angular: int) -> RecurrenceFunc:
    """Evaluate overlap and kinetic energy for one Cartesian component pair."""
    dim = max_angular + 2
    ax = IdxVar("ax")
    c_a = IdxVar("c_a")
    c_b = IdxVar("c_b")
    ap = IdxVar("ap")
    bp = IdxVar("bp")

    # Inline symmetric kinetic_1d accumulation cleanly inside the 3-axis loop.
    t_val_stmts: tuple[RecurrenceStmt, ...] = (
        *_kinetic_1d_stmts("tv", ap, bp),
        TableStore("t_axis", (ax,), ValVar("tv")),
    )

    body: tuple[RecurrenceStmt, ...] = (
        LocalArray("s_axis", (3,)),
        LocalArray("t_axis", (3,)),
        LocalArray("s", (dim, dim)),
        ForLoop(
            "ax",
            IdxConst(0),
            IdxConst(3),
            (
                LocalIdx("ap", IdxArrayLoad("kComponentPowers", (c_a, ax))),
                LocalIdx("bp", IdxArrayLoad("kComponentPowers", (c_b, ax))),
                CallStmt(
                    "fill_overlap_1d",
                    (
                        ap + 1,
                        bp + 1,
                        TableLoad("pa_vec", (ax,)),
                        TableLoad("pb_vec", (ax,)),
                        ValVar("inv_2p"),
                        TableSliceRef("s"),
                    ),
                ),
                TableStore("s_axis", (ax,), TableLoad("s", (ap, bp))),
                *t_val_stmts,
            ),
            inclusive=False,
        ),
        LocalScalar("sx", TableLoad("s_axis", (IdxConst(0),)), const=True),
        LocalScalar("sy", TableLoad("s_axis", (IdxConst(1),)), const=True),
        LocalScalar("sz", TableLoad("s_axis", (IdxConst(2),)), const=True),
        TableStore(
            "out_st",
            (IdxConst(0),),
            ValVar("overlap_scale") * ValVar("sx") * ValVar("sy") * ValVar("sz"),
        ),
        TableStore(
            "out_st",
            (IdxConst(1),),
            ValVar("overlap_scale")
            * (
                TableLoad("t_axis", (IdxConst(0),)) * ValVar("sy") * ValVar("sz")
                + ValVar("sx") * TableLoad("t_axis", (IdxConst(1),)) * ValVar("sz")
                + ValVar("sx") * ValVar("sy") * TableLoad("t_axis", (IdxConst(2),))
            ),
        ),
    )
    return RecurrenceFunc(
        name="eval_st_pair",
        return_type="void",
        params=(
            ParamSpec("c_a", "unsigned"),
            ParamSpec("c_b", "unsigned"),
            ParamSpec("alpha", "double"),
            ParamSpec("beta", "double"),
            ParamSpec("inv_2p", "double"),
            ParamSpec("overlap_scale", "double"),
            ParamSpec("pa_vec", "const_double_ptr"),
            ParamSpec("pb_vec", "const_double_ptr"),
            ParamSpec("out_st", "double_ptr"),
        ),
        body=body,
        detail=True,
    )


def _shift_idx(base: IdxExpr, delta: int) -> IdxExpr:
    """Shift an index expression by an integer constant without nested +/-1."""
    if delta == 0:
        return base
    if delta > 0:
        return base + delta
    return base - (-delta)


def _kinetic_1d_stmts(
    out_var: str,
    a_base: IdxExpr,
    b_expr: IdxExpr,
    *,
    a_shift: int = 0,
) -> tuple[RecurrenceStmt, ...]:
    """Emit statements computing symmetric 1D kinetic T_1d(a_base + a_shift, b_expr).

    Folding ``a_shift`` directly into ``a_plus``/``a_minus`` and the positivity
    guard avoids nested unsigned expressions like ``(ax0 - 1U) + 1U`` that can
    trigger spurious GCC ``-Warray-bounds`` diagnostics under constant folding.
    """
    a_expr = _shift_idx(a_base, a_shift)
    a_plus = _shift_idx(a_base, a_shift + 1)
    a_minus = _shift_idx(a_base, a_shift - 1)
    a_pos_body: tuple[RecurrenceStmt, ...] = (
        AccumScalar(
            out_var,
            -(ValVar("beta") * ValIdx(a_expr) * TableLoad("s", (a_minus, b_expr + 1))),
        ),
        IfStmt(
            b_expr.gt(0),
            (
                AccumScalar(
                    out_var,
                    ValConst(0.5)
                    * ValIdx(a_expr)
                    * ValIdx(b_expr)
                    * TableLoad("s", (a_minus, b_expr - 1)),
                ),
            ),
        ),
    )
    stmts: list[RecurrenceStmt] = [
        LocalScalar(
            out_var,
            ValConst(2.0)
            * ValVar("alpha")
            * ValVar("beta")
            * TableLoad("s", (a_plus, b_expr + 1)),
        ),
        IfStmt(
            b_expr.gt(0),
            (
                AccumScalar(
                    out_var,
                    -(
                        ValVar("alpha")
                        * ValIdx(b_expr)
                        * TableLoad("s", (a_plus, b_expr - 1))
                    ),
                ),
            ),
        ),
    ]
    if a_shift > 0:
        # Unsigned a_base + a_shift is always strictly positive when a_shift > 0.
        stmts.extend(a_pos_body)
    else:
        stmts.append(IfStmt(a_base.gt(-a_shift), a_pos_body))
    return tuple(stmts)


def _build_eval_st_grad_x(max_angular: int) -> RecurrenceFunc:
    """Evaluate (dS/dA_x, dT/dA_x) for one Cartesian component pair."""
    a_dim = max_angular + 3
    b_dim = max_angular + 2
    c_a = IdxVar("c_a")
    c_b = IdxVar("c_b")
    ax0 = IdxVar("ax0")
    bx0 = IdxVar("bx0")
    ay = IdxVar("ay")
    by = IdxVar("by")
    az = IdxVar("az")
    bz = IdxVar("bz")
    two_alpha = ValConst(2.0) * ValVar("alpha")

    body: tuple[RecurrenceStmt, ...] = (
        LocalArray("s", (a_dim, b_dim)),
        # Axis x: compute dS_x / dA_x and dT_x / dA_x
        LocalIdx("ax0", IdxArrayLoad("kComponentPowers", (c_a, IdxConst(0)))),
        LocalIdx("bx0", IdxArrayLoad("kComponentPowers", (c_b, IdxConst(0)))),
        CallStmt(
            "fill_overlap_1d",
            (
                ax0 + 2,
                bx0 + 1,
                TableLoad("pa_vec", (IdxConst(0),)),
                TableLoad("pb_vec", (IdxConst(0),)),
                ValVar("inv_2p"),
                TableSliceRef("s"),
            ),
        ),
        LocalScalar("dsx", two_alpha * TableLoad("s", (ax0 + 1, bx0))),
        IfStmt(
            ax0.gt(0),
            (AccumScalar("dsx", -(ValIdx(ax0) * TableLoad("s", (ax0 - 1, bx0)))),),
        ),
        *_kinetic_1d_stmts("tx_plus", ax0, bx0, a_shift=1),
        LocalScalar("dtx", two_alpha * ValVar("tx_plus")),
        IfStmt(
            ax0.gt(0),
            (
                *_kinetic_1d_stmts("tx_minus", ax0, bx0, a_shift=-1),
                AccumScalar("dtx", -(ValIdx(ax0) * ValVar("tx_minus"))),
            ),
        ),
        # Axis y: compute (sy, ty)
        LocalIdx("ay", IdxArrayLoad("kComponentPowers", (c_a, IdxConst(1)))),
        LocalIdx("by", IdxArrayLoad("kComponentPowers", (c_b, IdxConst(1)))),
        CallStmt(
            "fill_overlap_1d",
            (
                ay + 1,
                by + 1,
                TableLoad("pa_vec", (IdxConst(1),)),
                TableLoad("pb_vec", (IdxConst(1),)),
                ValVar("inv_2p"),
                TableSliceRef("s"),
            ),
        ),
        LocalScalar("sy", TableLoad("s", (ay, by)), const=True),
        *_kinetic_1d_stmts("ty", ay, by),
        # Axis z: compute (sz, tz)
        LocalIdx("az", IdxArrayLoad("kComponentPowers", (c_a, IdxConst(2)))),
        LocalIdx("bz", IdxArrayLoad("kComponentPowers", (c_b, IdxConst(2)))),
        CallStmt(
            "fill_overlap_1d",
            (
                az + 1,
                bz + 1,
                TableLoad("pa_vec", (IdxConst(2),)),
                TableLoad("pb_vec", (IdxConst(2),)),
                ValVar("inv_2p"),
                TableSliceRef("s"),
            ),
        ),
        LocalScalar("sz", TableLoad("s", (az, bz)), const=True),
        *_kinetic_1d_stmts("tz", az, bz),
        TableStore(
            "out_grad",
            (IdxConst(0),),
            ValVar("overlap_scale") * ValVar("dsx") * ValVar("sy") * ValVar("sz"),
        ),
        TableStore(
            "out_grad",
            (IdxConst(1),),
            ValVar("overlap_scale")
            * (
                ValVar("dtx") * ValVar("sy") * ValVar("sz")
                + ValVar("dsx")
                * (ValVar("ty") * ValVar("sz") + ValVar("sy") * ValVar("tz"))
            ),
        ),
    )
    return RecurrenceFunc(
        name="eval_st_grad_x_pair",
        return_type="void",
        params=(
            ParamSpec("c_a", "unsigned"),
            ParamSpec("c_b", "unsigned"),
            ParamSpec("alpha", "double"),
            ParamSpec("beta", "double"),
            ParamSpec("inv_2p", "double"),
            ParamSpec("overlap_scale", "double"),
            ParamSpec("pa_vec", "const_double_ptr"),
            ParamSpec("pb_vec", "const_double_ptr"),
            ParamSpec("out_grad", "double_ptr"),
        ),
        body=body,
        detail=True,
    )


def _build_eval_v_tet(max_angular: int) -> RecurrenceFunc:
    """Evaluate unit-charge nuclear attraction using 1D Hermite rows + tetrahedral R."""
    max_len = 2 * max_angular + 1
    c_a = IdxVar("c_a")
    c_b = IdxVar("c_b")
    ax0, ay, az = IdxVar("ax0"), IdxVar("ay"), IdxVar("az")
    bx0, by, bz = IdxVar("bx0"), IdxVar("by"), IdxVar("bz")
    mt, mu, mv = IdxVar("mt"), IdxVar("mu"), IdxVar("mv")
    t, u, v = IdxVar("t"), IdxVar("u"), IdxVar("v")

    body: tuple[RecurrenceStmt, ...] = (
        LocalIdx("ax0", IdxArrayLoad("kComponentPowers", (c_a, IdxConst(0)))),
        LocalIdx("ay", IdxArrayLoad("kComponentPowers", (c_a, IdxConst(1)))),
        LocalIdx("az", IdxArrayLoad("kComponentPowers", (c_a, IdxConst(2)))),
        LocalIdx("bx0", IdxArrayLoad("kComponentPowers", (c_b, IdxConst(0)))),
        LocalIdx("by", IdxArrayLoad("kComponentPowers", (c_b, IdxConst(1)))),
        LocalIdx("bz", IdxArrayLoad("kComponentPowers", (c_b, IdxConst(2)))),
        LocalIdx("mt", ax0 + bx0),
        LocalIdx("mu", ay + by),
        LocalIdx("mv", az + bz),
        LocalArray("hx", (max_len,)),
        LocalArray("hy", (max_len,)),
        LocalArray("hz", (max_len,)),
        CallStmt(
            "fill_hermite_row",
            (
                ax0,
                bx0,
                TableLoad("pa_vec", (IdxConst(0),)),
                TableLoad("pb_vec", (IdxConst(0),)),
                ValVar("inv_2p"),
                TableSliceRef("hx"),
            ),
        ),
        CallStmt(
            "fill_hermite_row",
            (
                ay,
                by,
                TableLoad("pa_vec", (IdxConst(1),)),
                TableLoad("pb_vec", (IdxConst(1),)),
                ValVar("inv_2p"),
                TableSliceRef("hy"),
            ),
        ),
        CallStmt(
            "fill_hermite_row",
            (
                az,
                bz,
                TableLoad("pa_vec", (IdxConst(2),)),
                TableLoad("pb_vec", (IdxConst(2),)),
                ValVar("inv_2p"),
                TableSliceRef("hz"),
            ),
        ),
        CallStmt(
            "fill_coulomb_r0_tet",
            (
                mt,
                mu,
                mv,
                mt + mu + mv,
                ValVar("p"),
                ValVar("pc_x"),
                ValVar("pc_y"),
                ValVar("pc_z"),
                ValVar("boys"),
                ValVar("r0"),
            ),
        ),
        LocalScalar("total", ValConst(0.0)),
        ForLoop(
            "t",
            IdxConst(0),
            mt,
            (
                LocalScalar("su", ValConst(0.0)),
                ForLoop(
                    "u",
                    IdxConst(0),
                    mu,
                    (
                        LocalScalar("sv", ValConst(0.0)),
                        ForLoop(
                            "v",
                            IdxConst(0),
                            mv,
                            (
                                AccumScalar(
                                    "sv",
                                    TableLoad("hz", (v,))
                                    * TableLoad(
                                        "r0", (tetrahedral_index_expr(t, u, v),)
                                    ),
                                ),
                            ),
                        ),
                        AccumScalar("su", TableLoad("hy", (u,)) * ValVar("sv")),
                    ),
                ),
                AccumScalar("total", TableLoad("hx", (t,)) * ValVar("su")),
            ),
        ),
        ReturnScalar(ValVar("v_scale") * ValVar("total")),
    )
    return RecurrenceFunc(
        name="eval_v_pair",
        return_type="double",
        params=(
            ParamSpec("c_a", "unsigned"),
            ParamSpec("c_b", "unsigned"),
            ParamSpec("p", "double"),
            ParamSpec("inv_2p", "double"),
            ParamSpec("v_scale", "double"),
            ParamSpec("pc_x", "double"),
            ParamSpec("pc_y", "double"),
            ParamSpec("pc_z", "double"),
            ParamSpec("pa_vec", "const_double_ptr"),
            ParamSpec("pb_vec", "const_double_ptr"),
            ParamSpec("boys", "const_double_ptr"),
            ParamSpec("r0", "double_ptr"),
        ),
        body=body,
        detail=True,
    )


def _build_eval_v_grad_x_tet(max_angular: int) -> RecurrenceFunc:
    """Evaluate (dV/dA_x, dV/dB_x) sharing one tetrahedral R table and one y/z contraction."""
    max_len = 2 * max_angular + 2
    c_a = IdxVar("c_a")
    c_b = IdxVar("c_b")
    ax0, ay, az = IdxVar("ax0"), IdxVar("ay"), IdxVar("az")
    bx0, by, bz = IdxVar("bx0"), IdxVar("by"), IdxVar("bz")
    mt, mu, mv = IdxVar("mt"), IdxVar("mu"), IdxVar("mv")
    t, u, v = IdxVar("t"), IdxVar("u"), IdxVar("v")
    two_alpha = ValConst(2.0) * ValVar("alpha")
    two_beta = ValConst(2.0) * ValVar("beta")

    body: tuple[RecurrenceStmt, ...] = (
        LocalIdx("ax0", IdxArrayLoad("kComponentPowers", (c_a, IdxConst(0)))),
        LocalIdx("ay", IdxArrayLoad("kComponentPowers", (c_a, IdxConst(1)))),
        LocalIdx("az", IdxArrayLoad("kComponentPowers", (c_a, IdxConst(2)))),
        LocalIdx("bx0", IdxArrayLoad("kComponentPowers", (c_b, IdxConst(0)))),
        LocalIdx("by", IdxArrayLoad("kComponentPowers", (c_b, IdxConst(1)))),
        LocalIdx("bz", IdxArrayLoad("kComponentPowers", (c_b, IdxConst(2)))),
        LocalIdx("mt", ax0 + bx0 + 1),
        LocalIdx("mu", ay + by),
        LocalIdx("mv", az + bz),
        LocalArray("de_da", (max_len,)),
        LocalArray("de_db", (max_len,)),
        LocalArray("e_tmp", (max_len,)),
        LocalArray("hy", (max_len,)),
        LocalArray("hz", (max_len,)),
        # Build dE_x / dA_x = 2*alpha * E(ax+1, bx) - ax * E(ax-1, bx)
        CallStmt(
            "fill_hermite_row",
            (
                ax0 + 1,
                bx0,
                TableLoad("pa_vec", (IdxConst(0),)),
                TableLoad("pb_vec", (IdxConst(0),)),
                ValVar("inv_2p"),
                TableSliceRef("e_tmp"),
            ),
        ),
        ForLoop(
            "t",
            IdxConst(0),
            mt,
            (TableStore("de_da", (t,), two_alpha * TableLoad("e_tmp", (t,))),),
        ),
        IfStmt(
            ax0.gt(0),
            (
                CallStmt(
                    "fill_hermite_row",
                    (
                        ax0 - 1,
                        bx0,
                        TableLoad("pa_vec", (IdxConst(0),)),
                        TableLoad("pb_vec", (IdxConst(0),)),
                        ValVar("inv_2p"),
                        TableSliceRef("e_tmp"),
                    ),
                ),
                ForLoop(
                    "t",
                    IdxConst(0),
                    ax0 + bx0 - 1,
                    (
                        TableStore(
                            "de_da",
                            (t,),
                            TableLoad("de_da", (t,))
                            - ValIdx(ax0) * TableLoad("e_tmp", (t,)),
                        ),
                    ),
                ),
            ),
        ),
        # Build dE_x / dB_x = 2*beta * E(ax, bx+1) - bx * E(ax, bx-1)
        CallStmt(
            "fill_hermite_row",
            (
                ax0,
                bx0 + 1,
                TableLoad("pa_vec", (IdxConst(0),)),
                TableLoad("pb_vec", (IdxConst(0),)),
                ValVar("inv_2p"),
                TableSliceRef("e_tmp"),
            ),
        ),
        ForLoop(
            "t",
            IdxConst(0),
            mt,
            (TableStore("de_db", (t,), two_beta * TableLoad("e_tmp", (t,))),),
        ),
        IfStmt(
            bx0.gt(0),
            (
                CallStmt(
                    "fill_hermite_row",
                    (
                        ax0,
                        bx0 - 1,
                        TableLoad("pa_vec", (IdxConst(0),)),
                        TableLoad("pb_vec", (IdxConst(0),)),
                        ValVar("inv_2p"),
                        TableSliceRef("e_tmp"),
                    ),
                ),
                ForLoop(
                    "t",
                    IdxConst(0),
                    ax0 + bx0 - 1,
                    (
                        TableStore(
                            "de_db",
                            (t,),
                            TableLoad("de_db", (t,))
                            - ValIdx(bx0) * TableLoad("e_tmp", (t,)),
                        ),
                    ),
                ),
            ),
        ),
        # Shared y and z Hermite rows
        CallStmt(
            "fill_hermite_row",
            (
                ay,
                by,
                TableLoad("pa_vec", (IdxConst(1),)),
                TableLoad("pb_vec", (IdxConst(1),)),
                ValVar("inv_2p"),
                TableSliceRef("hy"),
            ),
        ),
        CallStmt(
            "fill_hermite_row",
            (
                az,
                bz,
                TableLoad("pa_vec", (IdxConst(2),)),
                TableLoad("pb_vec", (IdxConst(2),)),
                ValVar("inv_2p"),
                TableSliceRef("hz"),
            ),
        ),
        CallStmt(
            "fill_coulomb_r0_tet",
            (
                mt,
                mu,
                mv,
                mt + mu + mv,
                ValVar("p"),
                ValVar("pc_x"),
                ValVar("pc_y"),
                ValVar("pc_z"),
                ValVar("boys"),
                ValVar("r0"),
            ),
        ),
        # Fused dual-accumulator contraction reading tetrahedral r0 once.
        LocalScalar("acc_a", ValConst(0.0)),
        LocalScalar("acc_b", ValConst(0.0)),
        ForLoop(
            "t",
            IdxConst(0),
            mt,
            (
                LocalScalar("su", ValConst(0.0)),
                ForLoop(
                    "u",
                    IdxConst(0),
                    mu,
                    (
                        LocalScalar("sv", ValConst(0.0)),
                        ForLoop(
                            "v",
                            IdxConst(0),
                            mv,
                            (
                                AccumScalar(
                                    "sv",
                                    TableLoad("hz", (v,))
                                    * TableLoad(
                                        "r0", (tetrahedral_index_expr(t, u, v),)
                                    ),
                                ),
                            ),
                        ),
                        AccumScalar("su", TableLoad("hy", (u,)) * ValVar("sv")),
                    ),
                ),
                AccumScalar("acc_a", TableLoad("de_da", (t,)) * ValVar("su")),
                AccumScalar("acc_b", TableLoad("de_db", (t,)) * ValVar("su")),
            ),
        ),
        TableStore("out_grad", (IdxConst(0),), ValVar("v_scale") * ValVar("acc_a")),
        TableStore("out_grad", (IdxConst(1),), ValVar("v_scale") * ValVar("acc_b")),
    )
    return RecurrenceFunc(
        name="eval_v_grad_x_pair",
        return_type="void",
        params=(
            ParamSpec("c_a", "unsigned"),
            ParamSpec("c_b", "unsigned"),
            ParamSpec("alpha", "double"),
            ParamSpec("beta", "double"),
            ParamSpec("p", "double"),
            ParamSpec("inv_2p", "double"),
            ParamSpec("v_scale", "double"),
            ParamSpec("pc_x", "double"),
            ParamSpec("pc_y", "double"),
            ParamSpec("pc_z", "double"),
            ParamSpec("pa_vec", "const_double_ptr"),
            ParamSpec("pb_vec", "const_double_ptr"),
            ParamSpec("boys", "const_double_ptr"),
            ParamSpec("r0", "double_ptr"),
            ParamSpec("out_grad", "double_ptr"),
        ),
        body=body,
        detail=True,
    )


def _component_powers(max_angular: int) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(label.count(axis) for axis in AXES)
        for angular in range(max_angular + 1)
        for label in cartesian_components(angular)
    )


def build_one_electron_values_cuda_module(max_angular: int = 3) -> RecurrenceModule:
    """Build the CUDA RecurrenceModule for S/T/V values through ``max_angular``."""
    if (
        isinstance(max_angular, bool)
        or not isinstance(max_angular, int)
        or not 0 <= max_angular <= 4
    ):
        raise ValueError(f"max_angular must be in [0, 4], got {max_angular!r}")
    max_order = 2 * max_angular
    coulomb_fn, coulomb_diag = prove_inplace_reverse_schedule(
        CoulombRecurrence3D(max_boys_order=max_order, table_size=max_order + 1),
        storage="tetrahedral",
        external_boys=True,
        name="fill_coulomb_r0_tet",
    )
    tet_table, tri_table = tetrahedral_index_tables(max_order)
    return RecurrenceModule(
        name=f"one_electron_values_cuda_l{max_angular}",
        max_angular=max_angular,
        constants=(("kTwoPi", 2.0 * math.pi),),
        int_tables=(
            StaticIntTable("kComponentPowers", _component_powers(max_angular)),
            tet_table,
            tri_table,
        ),
        functions=(
            _build_fill_overlap_1d(max_angular + 2, max_angular + 2),
            _build_fill_hermite_row(max_order + 1),
            coulomb_fn,
            _build_eval_st(max_angular),
            _build_eval_v_tet(max_angular),
        ),
        pass_diagnostics={
            "max_angular": max_angular,
            "max_coulomb_order": max_order,
            "coulomb_schedule": coulomb_diag,
            "overlap_table_shape": [max_angular + 2, max_angular + 2],
            "hermite_row_length": max_order + 1,
        },
    )


def build_one_electron_derivatives_cuda_module(
    max_angular: int = 3,
) -> RecurrenceModule:
    """Build the CUDA RecurrenceModule for S/T/V first derivatives through ``max_angular``."""
    if (
        isinstance(max_angular, bool)
        or not isinstance(max_angular, int)
        or not 0 <= max_angular <= 4
    ):
        raise ValueError(f"max_angular must be in [0, 4], got {max_angular!r}")
    max_order = 2 * max_angular + 1
    coulomb_fn, coulomb_diag = prove_inplace_reverse_schedule(
        CoulombRecurrence3D(max_boys_order=max_order, table_size=max_order + 1),
        storage="tetrahedral",
        external_boys=True,
        name="fill_coulomb_r0_tet",
    )
    tet_table, tri_table = tetrahedral_index_tables(max_order)
    return RecurrenceModule(
        name=f"one_electron_derivatives_cuda_l{max_angular}",
        max_angular=max_angular,
        constants=(("kTwoPi", 2.0 * math.pi),),
        int_tables=(
            StaticIntTable("kComponentPowers", _component_powers(max_angular)),
            tet_table,
            tri_table,
        ),
        functions=(
            _build_fill_overlap_1d(max_angular + 3, max_angular + 2),
            _build_fill_hermite_row(max_order + 1),
            coulomb_fn,
            _build_eval_st_grad_x(max_angular),
            _build_eval_v_grad_x_tet(max_angular),
        ),
        pass_diagnostics={
            "max_angular": max_angular,
            "max_coulomb_order": max_order,
            "coulomb_schedule": coulomb_diag,
            "overlap_table_shape": [max_angular + 3, max_angular + 2],
            "hermite_row_length": max_order + 1,
        },
    )
