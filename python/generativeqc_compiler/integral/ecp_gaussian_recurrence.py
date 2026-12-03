"""Declarative Recurrence IR builder for closed Gaussian ECP projectors.

Lowers the factorized generating-function algorithm for local (``channel == -1``)
and nonlocal (``channel in {0, 1, 2}``) Gaussian ECP primitive blocks into a
backend-neutral ``RecurrenceModule``.

Key algebraic structure encoded in IR:
1. ``eval_local``: separable 1D Obara--Saika tables ``T[3][max_deg+1][max_deg+1]``
   contracted over canonical tetrahedral Cartesian components.
2. ``build_exp_poly3d`` & ``mul_poly3d_by_p``: 3D tetrahedral Taylor polynomials
   ``U[r](u)`` and ``V[c](v)`` built via 1D Hermite recurrences and sparse
   multiplication by ``p(u) = C·u/e + |u|^2 / (4 e^2)``.
3. Compile-time coordinate-specialized ``extract_mul_coord_{axis}`` and
   ``extract_mul_coord2_{j}{k}`` helpers eliminating runtime axis switches and
   folding diagonal ``j == k`` terms automatically.
4. ``eval_projector_{0,1,2}``: caller-owned flat scratch partitioning,
   ping-pong ``Q`` matrix accumulation into ``W[r, c]``, channel-specific
   angular-projector polynomial extraction, factorized 2-stage contraction
   ``contract_accumulate``, and final ``a! b!`` Taylor-to-derivative scaling.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from .recurrence_ir import (
    AccumScalar,
    AssignIdx,
    AssignScalar,
    BoolConst,
    BoolVar,
    CallStmt,
    ForLoop,
    IdxCastUnsigned,
    IdxConst,
    IdxExpr,
    IdxVar,
    IfStmt,
    LocalArray,
    LocalIdx,
    LocalScalar,
    ParamSpec,
    PtrOffsetRef,
    RecurrenceFunc,
    RecurrenceModule,
    RecurrenceStmt,
    StaticDoubleTable,
    TableAccum,
    TableLoad,
    TableStore,
    ValCall,
    ValCmp,
    ValConst,
    ValIdx,
    ValVar,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_PI = math.pi


def ecp_gaussian_scratch_layout(max_degree: int = 5) -> dict[str, int]:
    """Derive exact flat scratch offsets and total size from ``max_degree``."""
    stride = max_degree + 1
    poly_size = (max_degree + 1) * (max_degree + 2) * (max_degree + 3) // 6
    max_comp = (max_degree + 1) * (max_degree + 2) // 2
    stride2 = stride * stride
    u_off = 0
    v_off = u_off + stride * poly_size
    w_off = v_off + stride * poly_size
    q_off = w_off + stride2
    m_off = q_off + 2 * stride2
    u_sel_off = m_off + stride * max_comp
    v_sel_off = u_sel_off + stride * max_comp
    total = v_sel_off + stride * max_comp
    return {
        "max_degree": max_degree,
        "stride": stride,
        "stride2": stride2,
        "poly_size": poly_size,
        "max_comp": max_comp,
        "u_off": u_off,
        "v_off": v_off,
        "w_off": w_off,
        "q_off": q_off,
        "m_off": m_off,
        "u_sel_off": u_sel_off,
        "v_sel_off": v_sel_off,
        "total": total,
    }


def _deg_offset(deg: IdxExpr) -> IdxExpr:
    return (deg * (deg + 1) * (deg + 2)) // 6


def _comp_count(deg: IdxExpr) -> IdxExpr:
    return ((deg + 1) * (deg + 2)) // 2


def _mono_index(ux: IdxExpr, uy: IdxExpr, uz: IdxExpr) -> IdxExpr:
    deg = ux + uy + uz
    rem = uy + uz
    return _deg_offset(deg) + (rem * (rem + 1)) // 2 + uz


def _zero_fill_loop(
    table: str, base_offset: IdxExpr | None, count: IdxExpr, var_name: str = "zi"
) -> ForLoop:
    zi = IdxVar(var_name)
    idx = zi if base_offset is None else base_offset + zi
    return ForLoop(
        var_name,
        IdxConst(0),
        count,
        (TableStore(table, (idx,), ValConst(0.0)),),
        inclusive=False,
    )


def _build_eval_local(max_degree: int) -> RecurrenceFunc:
    stride = max_degree + 1
    first = IdxVar("first")
    second = IdxVar("second")
    alpha = ValVar("alpha")
    beta = ValVar("beta")
    zeta = ValVar("zeta")

    a0, a1, a2_c = (TableLoad("centers", (IdxConst(i),)) for i in range(3))
    b0, b1, b2_c = (TableLoad("centers", (IdxConst(3 + i),)) for i in range(3))

    axis = IdxVar("axis")
    a_idx = IdxVar("a")
    b_idx = IdxVar("b")
    ax = IdxVar("ax")
    ay = IdxVar("ay")
    bx = IdxVar("bx")
    by = IdxVar("by")
    ux = IdxCastUnsigned(ax)
    uy = IdxCastUnsigned(ay)
    vx = IdxCastUnsigned(bx)
    vy = IdxCastUnsigned(by)

    os_axis_loop = ForLoop(
        "axis",
        IdxConst(0),
        IdxConst(3),
        (
            LocalScalar(
                "P",
                (
                    alpha * TableLoad("centers", (axis,))
                    + beta * TableLoad("centers", (axis + 3,))
                )
                * ValVar("inv_total"),
                const=True,
            ),
            LocalScalar(
                "PA",
                ValVar("P") - TableLoad("centers", (axis,)),
                const=True,
            ),
            LocalScalar(
                "PB",
                ValVar("P") - TableLoad("centers", (axis + 3,)),
                const=True,
            ),
            TableStore("T", (axis, IdxConst(0), IdxConst(0)), ValConst(1.0)),
            ForLoop(
                "a",
                IdxConst(0),
                first,
                (
                    LocalScalar(
                        "val",
                        ValVar("PA") * TableLoad("T", (axis, a_idx, IdxConst(0))),
                    ),
                    IfStmt(
                        a_idx.gt(0),
                        (
                            AccumScalar(
                                "val",
                                ValIdx(a_idx)
                                * ValVar("inv_2t")
                                * TableLoad("T", (axis, a_idx - 1, IdxConst(0))),
                            ),
                        ),
                    ),
                    TableStore("T", (axis, a_idx + 1, IdxConst(0)), ValVar("val")),
                ),
                inclusive=False,
            ),
            ForLoop(
                "b",
                IdxConst(0),
                second,
                (
                    ForLoop(
                        "a",
                        IdxConst(0),
                        first,
                        (
                            LocalScalar(
                                "val",
                                ValVar("PB") * TableLoad("T", (axis, a_idx, b_idx)),
                            ),
                            IfStmt(
                                a_idx.gt(0),
                                (
                                    AccumScalar(
                                        "val",
                                        ValIdx(a_idx)
                                        * ValVar("inv_2t")
                                        * TableLoad("T", (axis, a_idx - 1, b_idx)),
                                    ),
                                ),
                            ),
                            IfStmt(
                                b_idx.gt(0),
                                (
                                    AccumScalar(
                                        "val",
                                        ValIdx(b_idx)
                                        * ValVar("inv_2t")
                                        * TableLoad("T", (axis, a_idx, b_idx - 1)),
                                    ),
                                ),
                            ),
                            TableStore("T", (axis, a_idx, b_idx + 1), ValVar("val")),
                        ),
                    ),
                ),
                inclusive=False,
            ),
        ),
        inclusive=False,
    )

    product_loop = ForLoop(
        "ax",
        first,
        IdxConst(0),
        (
            ForLoop(
                "ay",
                first - ux,
                IdxConst(0),
                (
                    LocalIdx("az", first - ux - uy),
                    ForLoop(
                        "bx",
                        second,
                        IdxConst(0),
                        (
                            ForLoop(
                                "by",
                                second - vx,
                                IdxConst(0),
                                (
                                    LocalIdx("bz", second - vx - vy),
                                    TableStore(
                                        "out",
                                        (IdxVar("idx"),),
                                        ValVar("base")
                                        * TableLoad("T", (IdxConst(0), ux, vx))
                                        * TableLoad("T", (IdxConst(1), uy, vy))
                                        * TableLoad(
                                            "T",
                                            (IdxConst(2), IdxVar("az"), IdxVar("bz")),
                                        ),
                                    ),
                                    AssignIdx("idx", IdxVar("idx") + 1),
                                ),
                                descending=True,
                                signed=True,
                            ),
                        ),
                        descending=True,
                        signed=True,
                    ),
                ),
                descending=True,
                signed=True,
            ),
        ),
        descending=True,
        signed=True,
    )

    body: tuple[RecurrenceStmt, ...] = (
        LocalScalar("a2", a0 * a0 + a1 * a1 + a2_c * a2_c, const=True),
        LocalScalar("b2", b0 * b0 + b1 * b1 + b2_c * b2_c, const=True),
        LocalScalar("dx", a0 - b0, const=True),
        LocalScalar("dy", a1 - b1, const=True),
        LocalScalar("dz", a2_c - b2_c, const=True),
        LocalScalar(
            "diff2",
            ValVar("dx") * ValVar("dx")
            + ValVar("dy") * ValVar("dy")
            + ValVar("dz") * ValVar("dz"),
            const=True,
        ),
        LocalScalar("total", alpha + beta + zeta, const=True),
        LocalScalar("inv_total", ValConst(1.0) / ValVar("total"), const=True),
        LocalScalar("ratio", ValVar("kPi") * ValVar("inv_total"), const=True),
        LocalScalar(
            "pref",
            ValVar("ratio") * ValCall("std::sqrt", (ValVar("ratio"),)),
            const=True,
        ),
        LocalScalar(
            "base",
            ValVar("pref")
            * ValCall(
                "std::exp",
                (
                    -(
                        alpha * beta * ValVar("diff2")
                        + alpha * zeta * ValVar("a2")
                        + beta * zeta * ValVar("b2")
                    )
                    * ValVar("inv_total"),
                ),
            ),
            const=True,
        ),
        LocalScalar("inv_2t", ValConst(0.5) * ValVar("inv_total"), const=True),
        LocalArray("T", (3, stride, stride)),
        os_axis_loop,
        LocalIdx("idx", IdxConst(0), const=False),
        product_loop,
    )
    return RecurrenceFunc(
        name="eval_local",
        return_type="void",
        params=(
            ParamSpec("first", "unsigned"),
            ParamSpec("second", "unsigned"),
            ParamSpec("alpha", "double"),
            ParamSpec("beta", "double"),
            ParamSpec("zeta", "double"),
            ParamSpec("centers", "const_double_ptr"),
            ParamSpec("out", "double_ptr"),
        ),
        body=body,
        detail=True,
    )


def _build_exp_poly3d(max_degree: int) -> RecurrenceFunc:
    stride = max_degree + 1
    max_deg = IdxVar("max_deg")
    axis = IdxVar("axis")
    n = IdxVar("n")
    deg = IdxVar("deg")
    ax = IdxVar("ax")
    ay = IdxVar("ay")
    ux = IdxCastUnsigned(ax)
    uy = IdxCastUnsigned(ay)

    body: tuple[RecurrenceStmt, ...] = (
        LocalArray("g", (3, stride)),
        ForLoop(
            "axis",
            IdxConst(0),
            IdxConst(3),
            (
                LocalScalar(
                    "c1",
                    -ValVar("c_over_exp") * TableLoad("C", (axis,)),
                    const=True,
                ),
                TableStore("g", (axis, IdxConst(0)), ValConst(1.0)),
                ForLoop(
                    "n",
                    IdxConst(0),
                    max_deg,
                    (
                        LocalScalar("val", ValVar("c1") * TableLoad("g", (axis, n))),
                        IfStmt(
                            n.ge(1),
                            (
                                AccumScalar(
                                    "val",
                                    ValConst(2.0)
                                    * ValVar("inv_4t")
                                    * TableLoad("g", (axis, n - 1)),
                                ),
                            ),
                        ),
                        TableStore("g", (axis, n + 1), ValVar("val") / ValIdx(n + 1)),
                    ),
                    inclusive=False,
                ),
            ),
            inclusive=False,
        ),
        LocalIdx("total_terms", _deg_offset(max_deg + 1)),
        _zero_fill_loop("poly", None, IdxVar("total_terms")),
        ForLoop(
            "deg",
            IdxConst(0),
            max_deg,
            (
                ForLoop(
                    "ax",
                    deg,
                    IdxConst(0),
                    (
                        ForLoop(
                            "ay",
                            deg - ux,
                            IdxConst(0),
                            (
                                LocalIdx("az", deg - ux - uy),
                                TableStore(
                                    "poly",
                                    (_mono_index(ux, uy, IdxVar("az")),),
                                    TableLoad("g", (IdxConst(0), ux))
                                    * TableLoad("g", (IdxConst(1), uy))
                                    * TableLoad("g", (IdxConst(2), IdxVar("az"))),
                                ),
                            ),
                            descending=True,
                            signed=True,
                        ),
                    ),
                    descending=True,
                    signed=True,
                ),
            ),
        ),
    )
    return RecurrenceFunc(
        name="build_exp_poly3d",
        return_type="void",
        params=(
            ParamSpec("c_over_exp", "double"),
            ParamSpec("C", "const_double_ptr"),
            ParamSpec("inv_4t", "double"),
            ParamSpec("max_deg", "unsigned"),
            ParamSpec("poly", "double_ptr"),
        ),
        body=body,
        detail=True,
    )


def _build_mul_poly3d_by_p() -> RecurrenceFunc:
    max_deg = IdxVar("max_deg")
    deg = IdxVar("deg")
    ax = IdxVar("ax")
    ay = IdxVar("ay")
    ux = IdxVar("ux")
    uy = IdxVar("uy")
    uz = IdxVar("uz")
    v = ValVar("v")

    body: tuple[RecurrenceStmt, ...] = (
        LocalIdx("total_terms", _deg_offset(max_deg + 1)),
        _zero_fill_loop("dst", None, IdxVar("total_terms")),
        LocalScalar("inv_e", ValConst(1.0) / ValVar("exp_val"), const=True),
        LocalScalar(
            "inv_4e2",
            ValConst(0.25) * ValVar("inv_e") * ValVar("inv_e"),
            const=True,
        ),
        LocalScalar(
            "lin0", TableLoad("C", (IdxConst(0),)) * ValVar("inv_e"), const=True
        ),
        LocalScalar(
            "lin1", TableLoad("C", (IdxConst(1),)) * ValVar("inv_e"), const=True
        ),
        LocalScalar(
            "lin2", TableLoad("C", (IdxConst(2),)) * ValVar("inv_e"), const=True
        ),
        ForLoop(
            "deg",
            IdxConst(0),
            max_deg,
            (
                ForLoop(
                    "ax",
                    deg,
                    IdxConst(0),
                    (
                        ForLoop(
                            "ay",
                            deg - IdxCastUnsigned(ax),
                            IdxConst(0),
                            (
                                LocalIdx("ux", IdxCastUnsigned(ax)),
                                LocalIdx("uy", IdxCastUnsigned(ay)),
                                LocalIdx("uz", deg - ux - uy),
                                LocalScalar(
                                    "v",
                                    TableLoad("src", (_mono_index(ux, uy, uz),)),
                                    const=True,
                                ),
                                IfStmt(
                                    ValCmp("!=", v, ValConst(0.0)),
                                    (
                                        TableAccum(
                                            "dst",
                                            (_mono_index(ux + 1, uy, uz),),
                                            v * ValVar("lin0"),
                                        ),
                                        TableAccum(
                                            "dst",
                                            (_mono_index(ux, uy + 1, uz),),
                                            v * ValVar("lin1"),
                                        ),
                                        TableAccum(
                                            "dst",
                                            (_mono_index(ux, uy, uz + 1),),
                                            v * ValVar("lin2"),
                                        ),
                                        IfStmt(
                                            (deg + 2).le(max_deg),
                                            (
                                                LocalScalar(
                                                    "qv",
                                                    v * ValVar("inv_4e2"),
                                                    const=True,
                                                ),
                                                TableAccum(
                                                    "dst",
                                                    (_mono_index(ux + 2, uy, uz),),
                                                    ValVar("qv"),
                                                ),
                                                TableAccum(
                                                    "dst",
                                                    (_mono_index(ux, uy + 2, uz),),
                                                    ValVar("qv"),
                                                ),
                                                TableAccum(
                                                    "dst",
                                                    (_mono_index(ux, uy, uz + 2),),
                                                    ValVar("qv"),
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                            descending=True,
                            signed=True,
                        ),
                    ),
                    descending=True,
                    signed=True,
                ),
            ),
            inclusive=False,
        ),
    )
    return RecurrenceFunc(
        name="mul_poly3d_by_p",
        return_type="void",
        params=(
            ParamSpec("src", "const_double_ptr"),
            ParamSpec("max_deg", "unsigned"),
            ParamSpec("C", "const_double_ptr"),
            ParamSpec("exp_val", "double"),
            ParamSpec("dst", "double_ptr"),
        ),
        body=body,
        detail=True,
    )


def _shifted_powers(
    ux: IdxExpr, uy: IdxExpr, uz: IdxExpr, shift: tuple[int, int, int]
) -> tuple[IdxExpr, IdxExpr, IdxExpr]:
    dx, dy, dz = shift
    return (
        ux - dx if dx else ux,
        uy - dy if dy else uy,
        uz - dz if dz else uz,
    )


def _build_extract_mul_coord_axis(axis_val: int) -> RecurrenceFunc:
    """Emit coordinate-specialized exact-degree slice of P * (C[axis] + u[axis]/(2e))."""
    deg = IdxVar("deg")
    ax = IdxVar("ax")
    ay = IdxVar("ay")
    ux = IdxVar("ux")
    uy = IdxVar("uy")
    uz = IdxVar("uz")
    p_axis = (ux, uy, uz)[axis_val]
    shift = (
        1 if axis_val == 0 else 0,
        1 if axis_val == 1 else 0,
        1 if axis_val == 2 else 0,
    )
    sx, sy, sz = _shifted_powers(ux, uy, uz, shift)

    body: tuple[RecurrenceStmt, ...] = (
        LocalScalar("c_ax", TableLoad("C", (IdxConst(axis_val),)), const=True),
        LocalIdx("idx", IdxConst(0), const=False),
        ForLoop(
            "ax",
            deg,
            IdxConst(0),
            (
                ForLoop(
                    "ay",
                    deg - IdxCastUnsigned(ax),
                    IdxConst(0),
                    (
                        LocalIdx("ux", IdxCastUnsigned(ax)),
                        LocalIdx("uy", IdxCastUnsigned(ay)),
                        LocalIdx("uz", deg - ux - uy),
                        LocalScalar(
                            "val",
                            ValVar("c_ax")
                            * TableLoad("poly", (_mono_index(ux, uy, uz),)),
                        ),
                        IfStmt(
                            p_axis.gt(0),
                            (
                                AccumScalar(
                                    "val",
                                    ValVar("inv_2e")
                                    * TableLoad("poly", (_mono_index(sx, sy, sz),)),
                                ),
                            ),
                        ),
                        TableStore("slice", (IdxVar("idx"),), ValVar("val")),
                        AssignIdx("idx", IdxVar("idx") + 1),
                    ),
                    descending=True,
                    signed=True,
                ),
            ),
            descending=True,
            signed=True,
        ),
    )
    return RecurrenceFunc(
        name=f"extract_mul_coord_{axis_val}",
        return_type="void",
        params=(
            ParamSpec("poly", "const_double_ptr"),
            ParamSpec("deg", "unsigned"),
            ParamSpec("C", "const_double_ptr"),
            ParamSpec("inv_2e", "double"),
            ParamSpec("slice", "double_ptr"),
        ),
        body=body,
        detail=True,
    )


def _build_extract_mul_coord2_pair(j_val: int, k_val: int) -> RecurrenceFunc:
    """Emit axis-pair specialized slice of P * (C[j] + u[j]/(2e)) * (C[k] + u[k]/(2e))."""
    deg = IdxVar("deg")
    ax = IdxVar("ax")
    ay = IdxVar("ay")
    ux = IdxVar("ux")
    uy = IdxVar("uy")
    uz = IdxVar("uz")
    powers = (ux, uy, uz)

    inner_stmts: list[RecurrenceStmt] = [
        LocalIdx("ux", IdxCastUnsigned(ax)),
        LocalIdx("uy", IdxCastUnsigned(ay)),
        LocalIdx("uz", deg - ux - uy),
        LocalScalar(
            "val",
            ValVar("cjk") * TableLoad("poly", (_mono_index(ux, uy, uz),)),
        ),
    ]
    if j_val == k_val:
        pj = powers[j_val]
        s1 = (
            1 if j_val == 0 else 0,
            1 if j_val == 1 else 0,
            1 if j_val == 2 else 0,
        )
        s2 = (2 * s1[0], 2 * s1[1], 2 * s1[2])
        sx1, sy1, sz1 = _shifted_powers(ux, uy, uz, s1)
        sx2, sy2, sz2 = _shifted_powers(ux, uy, uz, s2)
        inner_stmts.append(
            IfStmt(
                pj.gt(0),
                (
                    AccumScalar(
                        "val",
                        ValConst(2.0)
                        * ValVar("cj_inv")
                        * TableLoad("poly", (_mono_index(sx1, sy1, sz1),)),
                    ),
                ),
            )
        )
        inner_stmts.append(
            IfStmt(
                pj.gt(1),
                (
                    AccumScalar(
                        "val",
                        ValVar("inv2")
                        * TableLoad("poly", (_mono_index(sx2, sy2, sz2),)),
                    ),
                ),
            )
        )
        setup: list[RecurrenceStmt] = [
            LocalScalar("cj", TableLoad("C", (IdxConst(j_val),)), const=True),
            LocalScalar("cjk", ValVar("cj") * ValVar("cj"), const=True),
            LocalScalar("cj_inv", ValVar("cj") * ValVar("inv_2e"), const=True),
            LocalScalar("inv2", ValVar("inv_2e") * ValVar("inv_2e"), const=True),
        ]
    else:
        pj = powers[j_val]
        pk = powers[k_val]
        sj = (
            1 if j_val == 0 else 0,
            1 if j_val == 1 else 0,
            1 if j_val == 2 else 0,
        )
        sk = (
            1 if k_val == 0 else 0,
            1 if k_val == 1 else 0,
            1 if k_val == 2 else 0,
        )
        sjk = (sj[0] + sk[0], sj[1] + sk[1], sj[2] + sk[2])
        kx, ky, kz = _shifted_powers(ux, uy, uz, sk)
        jx, jy, jz = _shifted_powers(ux, uy, uz, sj)
        jkx, jky, jkz = _shifted_powers(ux, uy, uz, sjk)
        inner_stmts.append(
            IfStmt(
                pk.gt(0),
                (
                    AccumScalar(
                        "val",
                        ValVar("cj_inv")
                        * TableLoad("poly", (_mono_index(kx, ky, kz),)),
                    ),
                ),
            )
        )
        inner_stmts.append(
            IfStmt(
                pj.gt(0),
                (
                    AccumScalar(
                        "val",
                        ValVar("ck_inv")
                        * TableLoad("poly", (_mono_index(jx, jy, jz),)),
                    ),
                    IfStmt(
                        pk.gt(0),
                        (
                            AccumScalar(
                                "val",
                                ValVar("inv2")
                                * TableLoad("poly", (_mono_index(jkx, jky, jkz),)),
                            ),
                        ),
                    ),
                ),
            )
        )
        setup = [
            LocalScalar("cj", TableLoad("C", (IdxConst(j_val),)), const=True),
            LocalScalar("ck", TableLoad("C", (IdxConst(k_val),)), const=True),
            LocalScalar("cjk", ValVar("cj") * ValVar("ck"), const=True),
            LocalScalar("cj_inv", ValVar("cj") * ValVar("inv_2e"), const=True),
            LocalScalar("ck_inv", ValVar("ck") * ValVar("inv_2e"), const=True),
            LocalScalar("inv2", ValVar("inv_2e") * ValVar("inv_2e"), const=True),
        ]

    inner_stmts.extend(
        [
            TableStore("slice", (IdxVar("idx"),), ValVar("val")),
            AssignIdx("idx", IdxVar("idx") + 1),
        ]
    )

    body: tuple[RecurrenceStmt, ...] = (
        *setup,
        LocalIdx("idx", IdxConst(0), const=False),
        ForLoop(
            "ax",
            deg,
            IdxConst(0),
            (
                ForLoop(
                    "ay",
                    deg - IdxCastUnsigned(ax),
                    IdxConst(0),
                    tuple(inner_stmts),
                    descending=True,
                    signed=True,
                ),
            ),
            descending=True,
            signed=True,
        ),
    )
    return RecurrenceFunc(
        name=f"extract_mul_coord2_{j_val}{k_val}",
        return_type="void",
        params=(
            ParamSpec("poly", "const_double_ptr"),
            ParamSpec("deg", "unsigned"),
            ParamSpec("C", "const_double_ptr"),
            ParamSpec("inv_2e", "double"),
            ParamSpec("slice", "double_ptr"),
        ),
        body=body,
        detail=True,
    )


def _build_contract_accumulate(layout: dict[str, int]) -> RecurrenceFunc:
    stride = layout["stride"]
    max_comp = layout["max_comp"]
    first = IdxVar("first")
    second = IdxVar("second")
    nA = IdxVar("nA")
    nB = IdxVar("nB")
    r = IdxVar("r")
    c = IdxVar("c")
    ia = IdxVar("ia")
    ib = IdxVar("ib")

    stage1 = ForLoop(
        "r",
        IdxConst(0),
        first,
        (
            _zero_fill_loop("M", r * max_comp, nB, var_name="ib0"),
            ForLoop(
                "c",
                IdxConst(0),
                second,
                (
                    LocalScalar("w", TableLoad("W", (r * stride + c,)), const=True),
                    IfStmt(
                        ValCmp("!=", ValVar("w"), ValConst(0.0)),
                        (
                            ForLoop(
                                "ib",
                                IdxConst(0),
                                nB,
                                (
                                    TableAccum(
                                        "M",
                                        (r * max_comp + ib,),
                                        ValVar("w")
                                        * TableLoad("V_slices", (c * max_comp + ib,)),
                                    ),
                                ),
                                inclusive=False,
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )

    stage2 = ForLoop(
        "ia",
        IdxConst(0),
        nA,
        (
            ForLoop(
                "r",
                IdxConst(0),
                first,
                (
                    LocalScalar(
                        "ua",
                        ValVar("scale") * TableLoad("U_slices", (r * max_comp + ia,)),
                        const=True,
                    ),
                    IfStmt(
                        ValCmp("!=", ValVar("ua"), ValConst(0.0)),
                        (
                            ForLoop(
                                "ib",
                                IdxConst(0),
                                nB,
                                (
                                    TableAccum(
                                        "out",
                                        (ia * nB + ib,),
                                        ValVar("ua")
                                        * TableLoad("M", (r * max_comp + ib,)),
                                    ),
                                ),
                                inclusive=False,
                            ),
                        ),
                    ),
                ),
            ),
        ),
        inclusive=False,
    )

    body: tuple[RecurrenceStmt, ...] = (
        LocalIdx("nA", _comp_count(first)),
        LocalIdx("nB", _comp_count(second)),
        stage1,
        stage2,
    )
    return RecurrenceFunc(
        name="contract_accumulate",
        return_type="void",
        params=(
            ParamSpec("first", "unsigned"),
            ParamSpec("second", "unsigned"),
            ParamSpec("scale", "double"),
            ParamSpec("U_slices", "const_double_ptr"),
            ParamSpec("V_slices", "const_double_ptr"),
            ParamSpec("W", "const_double_ptr"),
            ParamSpec("M", "double_ptr"),
            ParamSpec("out", "double_ptr"),
        ),
        body=body,
        detail=True,
    )


def _build_eval_projector(channel: int, layout: dict[str, int]) -> RecurrenceFunc:
    stride = layout["stride"]
    stride2 = layout["stride2"]
    poly_size = layout["poly_size"]
    max_comp = layout["max_comp"]
    u_off = layout["u_off"]
    v_off = layout["v_off"]
    w_off = layout["w_off"]
    q_off = layout["q_off"]
    m_off = layout["m_off"]
    u_sel_off = layout["u_sel_off"]
    v_sel_off = layout["v_sel_off"]

    first = IdxVar("first")
    second = IdxVar("second")
    alpha = ValVar("alpha")
    beta = ValVar("beta")
    zeta = ValVar("zeta")

    a0, a1, a2_c = (TableLoad("centers", (IdxConst(i),)) for i in range(3))
    b0, b1, b2_c = (TableLoad("centers", (IdxConst(3 + i),)) for i in range(3))

    k = IdxVar("k")
    r = IdxVar("r")
    c = IdxVar("c")
    ia = IdxVar("ia")
    ib = IdxVar("ib")
    nA = IdxVar("nA")
    nB = IdxVar("nB")
    cur_off = IdxVar("cur_off")
    nxt_off = IdxVar("nxt_off")

    # Ping-pong Q evolution in scratch[q_off + 0..2*stride2-1]: zero std::swap needed.
    q_loop = ForLoop(
        "k",
        IdxConst(0),
        IdxVar("max_k"),
        (
            LocalIdx("cur_slot", k % 2),
            LocalIdx("cur_off", IdxConst(q_off) + IdxVar("cur_slot") * stride2),
            LocalScalar(
                "coeff",
                ValVar("f_base")
                * TableLoad("radial", (IdxConst(channel) + k,))
                / ValVar("denom"),
                const=True,
            ),
            ForLoop(
                "r",
                IdxConst(0),
                first,
                (
                    ForLoop(
                        "c",
                        IdxConst(0),
                        second,
                        (
                            LocalScalar(
                                "qv",
                                TableLoad("scratch", (cur_off + r * stride + c,)),
                                const=True,
                            ),
                            IfStmt(
                                ValCmp("!=", ValVar("qv"), ValConst(0.0)),
                                (
                                    TableAccum(
                                        "scratch",
                                        (IdxConst(w_off) + r * stride + c,),
                                        ValVar("coeff") * ValVar("qv"),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
            IfStmt(
                k.lt(IdxVar("max_k")),
                (
                    LocalIdx(
                        "nxt_off",
                        IdxConst(q_off) + (IdxConst(1) - IdxVar("cur_slot")) * stride2,
                    ),
                    _zero_fill_loop(
                        "scratch", nxt_off, IdxConst(stride2), var_name="qi"
                    ),
                    ForLoop(
                        "r",
                        IdxConst(0),
                        first,
                        (
                            ForLoop(
                                "c",
                                IdxConst(0),
                                second,
                                (
                                    LocalScalar(
                                        "qv",
                                        TableLoad(
                                            "scratch", (cur_off + r * stride + c,)
                                        ),
                                        const=True,
                                    ),
                                    IfStmt(
                                        ValCmp("!=", ValVar("qv"), ValConst(0.0)),
                                        (
                                            IfStmt(
                                                (r + 1).le(first),
                                                (
                                                    TableAccum(
                                                        "scratch",
                                                        (
                                                            nxt_off
                                                            + (r + 1) * stride
                                                            + c,
                                                        ),
                                                        ValVar("qv") * ValVar("c_p"),
                                                    ),
                                                ),
                                            ),
                                            IfStmt(
                                                (c + 1).le(second),
                                                (
                                                    TableAccum(
                                                        "scratch",
                                                        (
                                                            nxt_off
                                                            + r * stride
                                                            + (c + 1),
                                                        ),
                                                        ValVar("qv") * ValVar("c_q"),
                                                    ),
                                                ),
                                            ),
                                            IfStmt(
                                                (r + 1)
                                                .le(first)
                                                .and_((c + 1).le(second)),
                                                (
                                                    TableAccum(
                                                        "scratch",
                                                        (
                                                            nxt_off
                                                            + (r + 1) * stride
                                                            + (c + 1),
                                                        ),
                                                        ValVar("qv") * ValVar("s2"),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                    AssignScalar(
                        "denom", ValVar("denom") * ValConst(2.0) * ValIdx(k + 1)
                    ),
                ),
            ),
        ),
    )

    def u_ref(idx: IdxExpr) -> PtrOffsetRef:
        return PtrOffsetRef("scratch", IdxConst(u_off) + idx)

    def v_ref(idx: IdxExpr) -> PtrOffsetRef:
        return PtrOffsetRef("scratch", IdxConst(v_off) + idx)

    w_ref = PtrOffsetRef("scratch", IdxConst(w_off))
    m_ref = PtrOffsetRef("scratch", IdxConst(m_off))

    def u_sel_ref(idx: IdxExpr) -> PtrOffsetRef:
        return PtrOffsetRef("scratch", IdxConst(u_sel_off) + idx)

    def v_sel_ref(idx: IdxExpr) -> PtrOffsetRef:
        return PtrOffsetRef("scratch", IdxConst(v_sel_off) + idx)

    a_ptr = PtrOffsetRef("centers", IdxConst(0))
    b_ptr = PtrOffsetRef("centers", IdxConst(3))

    # Channel-specific angular polynomial extraction & contraction (specialized in Python IR!).
    channel_stmts: list[RecurrenceStmt] = []
    if channel == 0:
        channel_stmts.extend(
            [
                LocalIdx("offA", _deg_offset(first)),
                LocalIdx("offB", _deg_offset(second)),
                ForLoop(
                    "r",
                    IdxConst(0),
                    first,
                    (
                        ForLoop(
                            "ia",
                            IdxConst(0),
                            nA,
                            (
                                TableStore(
                                    "scratch",
                                    (IdxConst(u_sel_off) + r * max_comp + ia,),
                                    TableLoad(
                                        "scratch",
                                        (
                                            IdxConst(u_off)
                                            + r * poly_size
                                            + IdxVar("offA")
                                            + ia,
                                        ),
                                    ),
                                ),
                            ),
                            inclusive=False,
                        ),
                    ),
                ),
                ForLoop(
                    "c",
                    IdxConst(0),
                    second,
                    (
                        ForLoop(
                            "ib",
                            IdxConst(0),
                            nB,
                            (
                                TableStore(
                                    "scratch",
                                    (IdxConst(v_sel_off) + c * max_comp + ib,),
                                    TableLoad(
                                        "scratch",
                                        (
                                            IdxConst(v_off)
                                            + c * poly_size
                                            + IdxVar("offB")
                                            + ib,
                                        ),
                                    ),
                                ),
                            ),
                            inclusive=False,
                        ),
                    ),
                ),
                CallStmt(
                    "contract_accumulate",
                    (
                        first,
                        second,
                        ValConst(1.0),
                        u_sel_ref(IdxConst(0)),
                        v_sel_ref(IdxConst(0)),
                        w_ref,
                        m_ref,
                        PtrOffsetRef("out", IdxConst(0)),
                    ),
                ),
            ]
        )
    elif channel == 1:
        channel_stmts.extend(
            [
                LocalScalar("inv_2a", ValConst(0.5) / alpha, const=True),
                LocalScalar("inv_2b", ValConst(0.5) / beta, const=True),
                LocalScalar("scale1", ValConst(3.0) * ValVar("s"), const=True),
            ]
        )
        for axis_val in range(3):
            channel_stmts.extend(
                [
                    ForLoop(
                        "r",
                        IdxConst(0),
                        first,
                        (
                            CallStmt(
                                f"extract_mul_coord_{axis_val}",
                                (
                                    u_ref(r * poly_size),
                                    first,
                                    a_ptr,
                                    ValVar("inv_2a"),
                                    u_sel_ref(r * max_comp),
                                ),
                            ),
                        ),
                    ),
                    ForLoop(
                        "c",
                        IdxConst(0),
                        second,
                        (
                            CallStmt(
                                f"extract_mul_coord_{axis_val}",
                                (
                                    v_ref(c * poly_size),
                                    second,
                                    b_ptr,
                                    ValVar("inv_2b"),
                                    v_sel_ref(c * max_comp),
                                ),
                            ),
                        ),
                    ),
                    CallStmt(
                        "contract_accumulate",
                        (
                            first,
                            second,
                            ValVar("scale1"),
                            u_sel_ref(IdxConst(0)),
                            v_sel_ref(IdxConst(0)),
                            w_ref,
                            m_ref,
                            PtrOffsetRef("out", IdxConst(0)),
                        ),
                    ),
                ]
            )
    elif channel == 2:
        channel_stmts.extend(
            [
                LocalScalar("inv_2a", ValConst(0.5) / alpha, const=True),
                LocalScalar("inv_2b", ValConst(0.5) / beta, const=True),
                LocalScalar("pref2", ValConst(2.5) * ValVar("s2"), const=True),
            ]
        )
        for j_val in range(3):
            for k_val in range(j_val, 3):
                mult = 3.0 if j_val == k_val else 6.0
                channel_stmts.extend(
                    [
                        ForLoop(
                            "r",
                            IdxConst(0),
                            first,
                            (
                                CallStmt(
                                    f"extract_mul_coord2_{j_val}{k_val}",
                                    (
                                        u_ref(r * poly_size),
                                        first,
                                        a_ptr,
                                        ValVar("inv_2a"),
                                        u_sel_ref(r * max_comp),
                                    ),
                                ),
                            ),
                        ),
                        ForLoop(
                            "c",
                            IdxConst(0),
                            second,
                            (
                                CallStmt(
                                    f"extract_mul_coord2_{j_val}{k_val}",
                                    (
                                        v_ref(c * poly_size),
                                        second,
                                        b_ptr,
                                        ValVar("inv_2b"),
                                        v_sel_ref(c * max_comp),
                                    ),
                                ),
                            ),
                        ),
                        CallStmt(
                            "contract_accumulate",
                            (
                                first,
                                second,
                                ValVar("pref2") * ValConst(mult),
                                u_sel_ref(IdxConst(0)),
                                v_sel_ref(IdxConst(0)),
                                w_ref,
                                m_ref,
                                PtrOffsetRef("out", IdxConst(0)),
                            ),
                        ),
                    ]
                )
        # Subtract (5/2) s^2 |tilde_A|^2 |tilde_B|^2 using |tilde_A|^2 = A^2 + p(u).
        channel_stmts.extend(
            [
                LocalIdx("offA", _deg_offset(first)),
                LocalIdx("offB", _deg_offset(second)),
                ForLoop(
                    "r",
                    IdxConst(0),
                    first,
                    (
                        ForLoop(
                            "ia",
                            IdxConst(0),
                            nA,
                            (
                                LocalScalar(
                                    "val_u",
                                    ValVar("a2")
                                    * TableLoad(
                                        "scratch",
                                        (
                                            IdxConst(u_off)
                                            + r * poly_size
                                            + IdxVar("offA")
                                            + ia,
                                        ),
                                    ),
                                ),
                                IfStmt(
                                    r.lt(first),
                                    (
                                        AccumScalar(
                                            "val_u",
                                            TableLoad(
                                                "scratch",
                                                (
                                                    IdxConst(u_off)
                                                    + (r + 1) * poly_size
                                                    + IdxVar("offA")
                                                    + ia,
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                                TableStore(
                                    "scratch",
                                    (IdxConst(u_sel_off) + r * max_comp + ia,),
                                    ValVar("val_u"),
                                ),
                            ),
                            inclusive=False,
                        ),
                    ),
                ),
                ForLoop(
                    "c",
                    IdxConst(0),
                    second,
                    (
                        ForLoop(
                            "ib",
                            IdxConst(0),
                            nB,
                            (
                                LocalScalar(
                                    "val_v",
                                    ValVar("b2")
                                    * TableLoad(
                                        "scratch",
                                        (
                                            IdxConst(v_off)
                                            + c * poly_size
                                            + IdxVar("offB")
                                            + ib,
                                        ),
                                    ),
                                ),
                                IfStmt(
                                    c.lt(second),
                                    (
                                        AccumScalar(
                                            "val_v",
                                            TableLoad(
                                                "scratch",
                                                (
                                                    IdxConst(v_off)
                                                    + (c + 1) * poly_size
                                                    + IdxVar("offB")
                                                    + ib,
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                                TableStore(
                                    "scratch",
                                    (IdxConst(v_sel_off) + c * max_comp + ib,),
                                    ValVar("val_v"),
                                ),
                            ),
                            inclusive=False,
                        ),
                    ),
                ),
                CallStmt(
                    "contract_accumulate",
                    (
                        first,
                        second,
                        -ValVar("pref2"),
                        u_sel_ref(IdxConst(0)),
                        v_sel_ref(IdxConst(0)),
                        w_ref,
                        m_ref,
                        PtrOffsetRef("out", IdxConst(0)),
                    ),
                ),
            ]
        )
    else:
        raise ValueError(f"unsupported Gaussian ECP projector channel: {channel}")

    # Convert generating-function Taylor coefficients into Cartesian raising derivatives (a! b!).
    ax = IdxVar("ax")
    ay = IdxVar("ay")
    bx = IdxVar("bx")
    by = IdxVar("by")
    ux = IdxCastUnsigned(ax)
    uy = IdxCastUnsigned(ay)
    vx = IdxCastUnsigned(bx)
    vy = IdxCastUnsigned(by)
    factorial_loop = ForLoop(
        "ax",
        first,
        IdxConst(0),
        (
            ForLoop(
                "ay",
                first - ux,
                IdxConst(0),
                (
                    LocalIdx("az", first - ux - uy),
                    LocalScalar(
                        "fa",
                        TableLoad("kFactorial", (ux,))
                        * TableLoad("kFactorial", (uy,))
                        * TableLoad("kFactorial", (IdxVar("az"),)),
                        const=True,
                    ),
                    ForLoop(
                        "bx",
                        second,
                        IdxConst(0),
                        (
                            ForLoop(
                                "by",
                                second - vx,
                                IdxConst(0),
                                (
                                    LocalIdx("bz", second - vx - vy),
                                    LocalScalar(
                                        "fb",
                                        TableLoad("kFactorial", (vx,))
                                        * TableLoad("kFactorial", (vy,))
                                        * TableLoad("kFactorial", (IdxVar("bz"),)),
                                        const=True,
                                    ),
                                    TableAccum(
                                        "out",
                                        (IdxVar("idx"),),
                                        ValVar("fa") * ValVar("fb"),
                                        op="*=",
                                    ),
                                    AssignIdx("idx", IdxVar("idx") + 1),
                                ),
                                descending=True,
                                signed=True,
                            ),
                        ),
                        descending=True,
                        signed=True,
                    ),
                ),
                descending=True,
                signed=True,
            ),
        ),
        descending=True,
        signed=True,
    )

    body: tuple[RecurrenceStmt, ...] = (
        LocalScalar("a2", a0 * a0 + a1 * a1 + a2_c * a2_c, const=True),
        LocalScalar("b2", b0 * b0 + b1 * b1 + b2_c * b2_c, const=True),
        LocalScalar("total", alpha + beta + zeta, const=True),
        LocalScalar("inv_total", ValConst(1.0) / ValVar("total"), const=True),
        LocalScalar(
            "s", ValConst(2.0) * alpha * beta * ValVar("inv_total"), const=True
        ),
        LocalScalar("s2", ValVar("s") * ValVar("s"), const=True),
        LocalScalar("ratio", ValVar("kPi") * ValVar("inv_total"), const=True),
        LocalScalar(
            "pref",
            ValVar("ratio") * ValCall("std::sqrt", (ValVar("ratio"),)),
            const=True,
        ),
        LocalScalar("exp_arg", ValConst(0.0)),
        IfStmt(
            BoolVar("scaled"),
            (
                LocalScalar("rA", ValCall("std::sqrt", (ValVar("a2"),)), const=True),
                LocalScalar("rB", ValCall("std::sqrt", (ValVar("b2"),)), const=True),
                LocalScalar("dr", ValVar("rA") - ValVar("rB"), const=True),
                AssignScalar(
                    "exp_arg",
                    -(
                        alpha * zeta * ValVar("a2")
                        + beta * zeta * ValVar("b2")
                        + alpha * beta * ValVar("dr") * ValVar("dr")
                    )
                    * ValVar("inv_total"),
                ),
            ),
            (
                AssignScalar(
                    "exp_arg",
                    -(
                        alpha * (beta + zeta) * ValVar("a2")
                        + beta * (alpha + zeta) * ValVar("b2")
                    )
                    * ValVar("inv_total"),
                ),
            ),
        ),
        LocalScalar(
            "f_base",
            ValVar("pref") * ValCall("std::exp", (ValVar("exp_arg"),)),
            const=True,
        ),
        _zero_fill_loop("scratch", IdxConst(w_off), IdxConst(stride2), var_name="wi"),
        _zero_fill_loop("scratch", IdxConst(q_off), IdxConst(stride2), var_name="qi0"),
        TableStore("scratch", (IdxConst(q_off),), ValConst(1.0)),
        LocalIdx("max_k", first + second),
        LocalScalar("c_p", ValVar("s2") * ValVar("b2"), const=True),
        LocalScalar("c_q", ValVar("s2") * ValVar("a2"), const=True),
        LocalScalar("denom", ValConst(1.0)),
        q_loop,
        LocalScalar("cA_over_a", (beta + zeta) * ValVar("inv_total"), const=True),
        LocalScalar("cB_over_b", (alpha + zeta) * ValVar("inv_total"), const=True),
        LocalScalar("inv_4t", ValConst(0.25) * ValVar("inv_total"), const=True),
        CallStmt(
            "build_exp_poly3d",
            (ValVar("cA_over_a"), a_ptr, ValVar("inv_4t"), first, u_ref(IdxConst(0))),
        ),
        ForLoop(
            "r",
            IdxConst(0),
            first,
            (
                CallStmt(
                    "mul_poly3d_by_p",
                    (
                        u_ref(r * poly_size),
                        first,
                        a_ptr,
                        alpha,
                        u_ref((r + 1) * poly_size),
                    ),
                ),
            ),
            inclusive=False,
        ),
        CallStmt(
            "build_exp_poly3d",
            (ValVar("cB_over_b"), b_ptr, ValVar("inv_4t"), second, v_ref(IdxConst(0))),
        ),
        ForLoop(
            "c",
            IdxConst(0),
            second,
            (
                CallStmt(
                    "mul_poly3d_by_p",
                    (
                        v_ref(c * poly_size),
                        second,
                        b_ptr,
                        beta,
                        v_ref((c + 1) * poly_size),
                    ),
                ),
            ),
            inclusive=False,
        ),
        LocalIdx("nA", _comp_count(first)),
        LocalIdx("nB", _comp_count(second)),
        _zero_fill_loop("out", None, nA * nB, var_name="oi"),
        *channel_stmts,
        LocalIdx("idx", IdxConst(0), const=False),
        factorial_loop,
    )
    return RecurrenceFunc(
        name=f"eval_projector_{channel}",
        return_type="void",
        params=(
            ParamSpec("first", "unsigned"),
            ParamSpec("second", "unsigned"),
            ParamSpec("scaled", "bool"),
            ParamSpec("alpha", "double"),
            ParamSpec("beta", "double"),
            ParamSpec("zeta", "double"),
            ParamSpec("centers", "const_double_ptr"),
            ParamSpec("radial", "const_double_ptr"),
            ParamSpec("scratch", "double_ptr"),
            ParamSpec("out", "double_ptr"),
        ),
        body=body,
        detail=True,
    )


def build_ecp_gaussian_recurrence_module(
    specs: tuple[tuple[int, int, int, bool], ...],
    name_fn: Callable[[tuple[int, int, int, bool]], str],
    *,
    max_degree: int = 5,
) -> RecurrenceModule:
    """Build the complete RecurrenceModule for Gaussian ECP local & projector blocks."""
    layout = ecp_gaussian_scratch_layout(max_degree)
    detail_funcs: list[RecurrenceFunc] = [
        _build_eval_local(max_degree),
        _build_exp_poly3d(max_degree),
        _build_mul_poly3d_by_p(),
        *(_build_extract_mul_coord_axis(axis_val) for axis_val in range(3)),
        *(
            _build_extract_mul_coord2_pair(j_val, k_val)
            for j_val in range(3)
            for k_val in range(j_val, 3)
        ),
        _build_contract_accumulate(layout),
        *(_build_eval_projector(channel, layout) for channel in (0, 1, 2)),
    ]

    public_funcs: list[RecurrenceFunc] = []
    for spec in specs:
        first, second, channel, scaled = spec
        if not (0 <= first <= max_degree and 0 <= second <= max_degree):
            raise ValueError(
                f"Gaussian ECP spec {(first, second)} exceeds module max_degree={max_degree}"
            )
        symbol = name_fn(spec)
        if channel == -1:
            params = (
                ParamSpec("alpha", "double"),
                ParamSpec("beta", "double"),
                ParamSpec("zeta", "double"),
                ParamSpec("centers", "const_double_ptr"),
                ParamSpec("radial", "const_double_ptr", unused=True),
                ParamSpec("scratch", "double_ptr", unused=True),
                ParamSpec("out", "double_ptr"),
            )
            call_stmt = CallStmt(
                "detail::eval_local",
                (
                    IdxConst(first),
                    IdxConst(second),
                    ValVar("alpha"),
                    ValVar("beta"),
                    ValVar("zeta"),
                    PtrOffsetRef("centers", IdxConst(0)),
                    PtrOffsetRef("out", IdxConst(0)),
                ),
            )
        else:
            params = (
                ParamSpec("alpha", "double"),
                ParamSpec("beta", "double"),
                ParamSpec("zeta", "double"),
                ParamSpec("centers", "const_double_ptr"),
                ParamSpec("radial", "const_double_ptr"),
                ParamSpec("scratch", "double_ptr"),
                ParamSpec("out", "double_ptr"),
            )
            call_stmt = CallStmt(
                f"detail::eval_projector_{channel}",
                (
                    IdxConst(first),
                    IdxConst(second),
                    BoolConst(scaled),
                    ValVar("alpha"),
                    ValVar("beta"),
                    ValVar("zeta"),
                    PtrOffsetRef("centers", IdxConst(0)),
                    PtrOffsetRef("radial", IdxConst(0)),
                    PtrOffsetRef("scratch", IdxConst(0)),
                    PtrOffsetRef("out", IdxConst(0)),
                ),
            )
        public_funcs.append(
            RecurrenceFunc(
                name=symbol,
                return_type="void",
                params=params,
                body=(call_stmt,),
                detail=False,
            )
        )

    factorials = tuple(float(math.factorial(k)) for k in range(max_degree + 1))
    return RecurrenceModule(
        name="ecp_gaussian_cpu",
        max_angular=max_degree,
        constants=(("kPi", _PI),),
        int_tables=(),
        double_tables=(StaticDoubleTable("kFactorial", factorials),),
        functions=tuple(detail_funcs + public_funcs),
        pass_diagnostics={
            "max_degree": max_degree,
            "scratch_doubles": layout["total"],
            "specialized_coord1_helpers": 3,
            "specialized_coord2_helpers": 6,
            "projector_channels": [0, 1, 2],
            "kernel_count": len(specs),
        },
    )
