"""Declarative Recurrence IR builder for primitive GFN2 S/D/Q integrals (CPU & CUDA).

Lowers s/p/d overlap, ket-origin dipole, traceless quadrupole, and exact ket
coordinate gradients (including the moving multipole-origin derivative) into a
compact ``RecurrenceModule`` shared across host and CUDA backends.

Mathematical identity:
  With bra at origin ``A = 0`` and ket at ``B = vector``, every GFN2 dipole
  (``r = e_i``) and second moment (``r = e_i + e_j``) is a raised-ket overlap
  integral ``prefactor * S_0(a_x, b_x + r_x) * S_1(a_y, b_y + r_y) * S_2(a_z, b_z + r_z)``
  requiring 1D overlap entries through ket order ``k <= 4``.  Rather than
  evaluating the ket raising/lowering identity ``2*beta*s[a][k+1] - k*s[a][k-1]``
  (rejected because ``2 * ket_alpha`` can overflow and ``beta/p - 1`` suffers
  catastrophic cancellation when ``bra_alpha << ket_alpha``), ``fill_sdq_deriv_1d``
  differentiates the 1D Obara--Saika recurrence directly with respect to ``B``
  and adds the Gaussian prefactor derivative ``-2 * reduced * B_axis * s[a][k]``,
  giving exact ket gradients for overlap, dipole, and traceless quadrupole
  simultaneously via the same multilinear 10-component formula.
"""

from __future__ import annotations

import math

from .recurrence_ir import (
    AccumScalar,
    AssignScalar,
    BoolConst,
    CallStmt,
    CondCall,
    CondNot,
    ElemRef,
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
    PtrIsNull,
    RecurrenceFunc,
    RecurrenceModule,
    RecurrenceStmt,
    ReturnBool,
    StaticIntTable,
    TableFieldStore,
    TableLoad,
    TableSliceRef,
    TableStore,
    ValCall,
    ValCmp,
    ValConst,
    ValExpr,
    ValIdx,
    ValVar,
)
from .shell_spec import cartesian_components

_PI = math.pi
_MODES = (
    ("overlap", False, False),
    ("overlap_gradient", False, True),
    ("sdq_values", True, False),
    ("sdq", True, True),
)


def _component_power_table() -> tuple[tuple[int, int, int], ...]:
    rows: list[tuple[int, int, int]] = []
    for angular in range(3):
        for label in cartesian_components(angular):
            rows.append((label.count("x"), label.count("y"), label.count("z")))
    return tuple(rows)


def _build_fill_overlap_1d() -> RecurrenceFunc:
    """1D Obara--Saika overlap table s[0..max_a][0..max_b] for max_a <= 2, max_b <= 5."""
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
            "b",
            IdxConst(0),
            max_b,
            (
                LocalScalar("val", pb * TableLoad("s", (IdxConst(0), b))),
                IfStmt(
                    b.gt(0),
                    (
                        AccumScalar(
                            "val",
                            ValIdx(b) * inv_2p * TableLoad("s", (IdxConst(0), b - 1)),
                        ),
                    ),
                ),
                TableStore("s", (IdxConst(0), b + 1), ValVar("val")),
            ),
            inclusive=False,
        ),
        ForLoop(
            "a",
            IdxConst(0),
            max_a,
            (
                ForLoop(
                    "b",
                    IdxConst(0),
                    max_b,
                    (
                        LocalScalar("val", pa * TableLoad("s", (a, b))),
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
                        TableStore("s", (a + 1, b), ValVar("val")),
                    ),
                ),
            ),
            inclusive=False,
        ),
    )
    return RecurrenceFunc(
        name="fill_sdq_overlap_1d",
        return_type="void",
        params=(
            ParamSpec("max_a", "unsigned"),
            ParamSpec("max_b", "unsigned"),
            ParamSpec("pa", "double"),
            ParamSpec("pb", "double"),
            ParamSpec("inv_2p", "double"),
            ParamSpec("s", "table", (3, 6)),
        ),
        body=body,
        detail=True,
        noexcept=True,
    )


def _build_fill_deriv_1d() -> RecurrenceFunc:
    """1D ket-center derivative table differentiated directly from Obara--Saika.

    Computes ``g[a][b] = d(s[a][b]) / dB`` from the 1D overlap recurrence using
    ``d(PA)/dB = +beta/p`` and ``d(PB)/dB = -alpha/p``, then adds the Gaussian
    prefactor derivative ``pref_deriv * s[a][b]`` where
    ``pref_deriv = -2 * (alpha * (beta / p)) * (B - A)``.  This avoids both
    overflowing ``2 * ket_alpha`` and catastrophic ``beta/p - 1`` cancellation
    when ``bra_alpha << ket_alpha``.
    """
    max_a = IdxVar("max_a")
    max_k = IdxVar("max_k")
    a = IdxVar("a")
    b = IdxVar("b")
    pa = ValVar("pa")
    pb = ValVar("pb")
    inv_2p = ValVar("inv_2p")
    alpha_over_p = ValVar("alpha_over_p")
    beta_over_p = ValVar("beta_over_p")
    pref_deriv = ValVar("pref_deriv")

    body: tuple[RecurrenceStmt, ...] = (
        TableStore("ds", (IdxConst(0), IdxConst(0)), ValConst(0.0)),
        ForLoop(
            "b",
            IdxConst(0),
            max_k,
            (
                LocalScalar(
                    "val",
                    -(alpha_over_p * TableLoad("s", (IdxConst(0), b)))
                    + pb * TableLoad("ds", (IdxConst(0), b)),
                ),
                IfStmt(
                    b.gt(0),
                    (
                        AccumScalar(
                            "val",
                            ValIdx(b) * inv_2p * TableLoad("ds", (IdxConst(0), b - 1)),
                        ),
                    ),
                ),
                TableStore("ds", (IdxConst(0), b + 1), ValVar("val")),
            ),
            inclusive=False,
        ),
        ForLoop(
            "a",
            IdxConst(0),
            max_a,
            (
                ForLoop(
                    "b",
                    IdxConst(0),
                    max_k,
                    (
                        LocalScalar(
                            "val",
                            beta_over_p * TableLoad("s", (a, b))
                            + pa * TableLoad("ds", (a, b)),
                        ),
                        IfStmt(
                            a.gt(0),
                            (
                                AccumScalar(
                                    "val",
                                    ValIdx(a) * inv_2p * TableLoad("ds", (a - 1, b)),
                                ),
                            ),
                        ),
                        IfStmt(
                            b.gt(0),
                            (
                                AccumScalar(
                                    "val",
                                    ValIdx(b) * inv_2p * TableLoad("ds", (a, b - 1)),
                                ),
                            ),
                        ),
                        TableStore("ds", (a + 1, b), ValVar("val")),
                    ),
                ),
            ),
            inclusive=False,
        ),
        ForLoop(
            "a",
            IdxConst(0),
            max_a,
            (
                ForLoop(
                    "b",
                    IdxConst(0),
                    max_k,
                    (
                        TableStore(
                            "ds",
                            (a, b),
                            TableLoad("ds", (a, b))
                            + pref_deriv * TableLoad("s", (a, b)),
                        ),
                    ),
                ),
            ),
        ),
    )
    return RecurrenceFunc(
        name="fill_sdq_deriv_1d",
        return_type="void",
        params=(
            ParamSpec("max_a", "unsigned"),
            ParamSpec("max_k", "unsigned"),
            ParamSpec("pa", "double"),
            ParamSpec("pb", "double"),
            ParamSpec("inv_2p", "double"),
            ParamSpec("alpha_over_p", "double"),
            ParamSpec("beta_over_p", "double"),
            ParamSpec("pref_deriv", "double"),
            ParamSpec("s", "const_table", (3, 6)),
            ParamSpec("ds", "table", (3, 5)),
        ),
        body=body,
        detail=True,
        noexcept=True,
    )


def _sdq_10_stmts(
    pref: ValExpr,
    fx: tuple[ValExpr, ValExpr, ValExpr],
    fy: tuple[ValExpr, ValExpr, ValExpr],
    fz: tuple[ValExpr, ValExpr, ValExpr],
    target: str,
    prefix: str,
) -> tuple[RecurrenceStmt, ...]:
    """Emit the 10-component (S, D_x..z, Q_xx..zz) multilinear contraction."""
    mxx = ValVar(f"{prefix}_mxx")
    myy = ValVar(f"{prefix}_myy")
    mzz = ValVar(f"{prefix}_mzz")
    tr = ValVar(f"{prefix}_tr")
    return (
        TableFieldStore(target, IdxConst(0), pref * fx[0] * fy[0] * fz[0]),
        TableFieldStore(target, IdxConst(1), pref * fx[1] * fy[0] * fz[0]),
        TableFieldStore(target, IdxConst(2), pref * fx[0] * fy[1] * fz[0]),
        TableFieldStore(target, IdxConst(3), pref * fx[0] * fy[0] * fz[1]),
        LocalScalar(f"{prefix}_mxx", pref * fx[2] * fy[0] * fz[0], const=True),
        LocalScalar(f"{prefix}_myy", pref * fx[0] * fy[2] * fz[0], const=True),
        LocalScalar(f"{prefix}_mzz", pref * fx[0] * fy[0] * fz[2], const=True),
        LocalScalar(f"{prefix}_tr", mxx + myy + mzz, const=True),
        TableFieldStore(target, IdxConst(4), ValConst(1.5) * mxx - ValConst(0.5) * tr),
        TableFieldStore(
            target, IdxConst(5), (pref * fx[1] * fy[1] * fz[0]) * ValConst(1.5)
        ),
        TableFieldStore(target, IdxConst(6), ValConst(1.5) * myy - ValConst(0.5) * tr),
        TableFieldStore(
            target, IdxConst(7), (pref * fx[1] * fy[0] * fz[1]) * ValConst(1.5)
        ),
        TableFieldStore(
            target, IdxConst(8), (pref * fx[0] * fy[1] * fz[1]) * ValConst(1.5)
        ),
        TableFieldStore(target, IdxConst(9), ValConst(1.5) * mzz - ValConst(0.5) * tr),
    )


def _build_writer(tag: str, include_dq: bool, gradient: bool) -> RecurrenceFunc:
    ax, ay, az = IdxVar("ax"), IdxVar("ay"), IdxVar("az")
    bx, by, bz = IdxVar("bx"), IdxVar("by"), IdxVar("bz")
    pref = ValVar("prefactor")

    stmts: list[RecurrenceStmt] = []
    if not include_dq:
        sx0 = TableLoad("s", (IdxConst(0), ax, bx))
        sy0 = TableLoad("s", (IdxConst(1), ay, by))
        sz0 = TableLoad("s", (IdxConst(2), az, bz))
        stmts.append(
            TableFieldStore("result.values", IdxConst(0), pref * sx0 * sy0 * sz0)
        )
        if gradient:
            dsx0 = TableLoad("ds", (IdxConst(0), ax, bx))
            dsy0 = TableLoad("ds", (IdxConst(1), ay, by))
            dsz0 = TableLoad("ds", (IdxConst(2), az, bz))
            stmts.extend(
                (
                    TableFieldStore(
                        "result.ket_gradient[0]", IdxConst(0), pref * dsx0 * sy0 * sz0
                    ),
                    TableFieldStore(
                        "result.ket_gradient[1]", IdxConst(0), pref * sx0 * dsy0 * sz0
                    ),
                    TableFieldStore(
                        "result.ket_gradient[2]", IdxConst(0), pref * sx0 * sy0 * dsz0
                    ),
                )
            )
    else:
        sx = (
            ValVar("sx0"),
            ValVar("sx1"),
            ValVar("sx2"),
        )
        sy = (
            ValVar("sy0"),
            ValVar("sy1"),
            ValVar("sy2"),
        )
        sz = (
            ValVar("sz0"),
            ValVar("sz1"),
            ValVar("sz2"),
        )
        for k in range(3):
            stmts.extend(
                (
                    LocalScalar(
                        f"sx{k}", TableLoad("s", (IdxConst(0), ax, bx + k)), const=True
                    ),
                    LocalScalar(
                        f"sy{k}", TableLoad("s", (IdxConst(1), ay, by + k)), const=True
                    ),
                    LocalScalar(
                        f"sz{k}", TableLoad("s", (IdxConst(2), az, bz + k)), const=True
                    ),
                )
            )
        stmts.extend(_sdq_10_stmts(pref, sx, sy, sz, "result.values", "v"))
        if gradient:
            dsx = (ValVar("dsx0"), ValVar("dsx1"), ValVar("dsx2"))
            dsy = (ValVar("dsy0"), ValVar("dsy1"), ValVar("dsy2"))
            dsz = (ValVar("dsz0"), ValVar("dsz1"), ValVar("dsz2"))
            for k in range(3):
                stmts.extend(
                    (
                        LocalScalar(
                            f"dsx{k}",
                            TableLoad("ds", (IdxConst(0), ax, bx + k)),
                            const=True,
                        ),
                        LocalScalar(
                            f"dsy{k}",
                            TableLoad("ds", (IdxConst(1), ay, by + k)),
                            const=True,
                        ),
                        LocalScalar(
                            f"dsz{k}",
                            TableLoad("ds", (IdxConst(2), az, bz + k)),
                            const=True,
                        ),
                    )
                )
            stmts.extend(
                _sdq_10_stmts(pref, dsx, sy, sz, "result.ket_gradient[0]", "gx")
            )
            stmts.extend(
                _sdq_10_stmts(pref, sx, dsy, sz, "result.ket_gradient[1]", "gy")
            )
            stmts.extend(
                _sdq_10_stmts(pref, sx, sy, dsz, "result.ket_gradient[2]", "gz")
            )

    params: list[ParamSpec] = [
        ParamSpec("ax", "unsigned"),
        ParamSpec("ay", "unsigned"),
        ParamSpec("az", "unsigned"),
        ParamSpec("bx", "unsigned"),
        ParamSpec("by", "unsigned"),
        ParamSpec("bz", "unsigned"),
        ParamSpec("prefactor", "double"),
        ParamSpec("s", "const_table", (3, 3, 6)),
    ]
    if gradient:
        params.append(ParamSpec("ds", "const_table", (3, 3, 5)))
    params.append(ParamSpec("result", "struct_ref", type_name="Gfn2SdqPrimitive"))
    return RecurrenceFunc(
        name=f"write_gfn2_{tag}",
        return_type="void",
        params=tuple(params),
        body=tuple(stmts),
        detail=True,
        noexcept=True,
    )


def _prefactor_stmts(math_prefix: str) -> tuple[RecurrenceStmt, ...]:
    bra_alpha = ValVar("bra_alpha")
    ket_alpha = ValVar("ket_alpha")
    v0 = TableLoad("vector", (IdxConst(0),))
    v1 = TableLoad("vector", (IdxConst(1),))
    v2 = TableLoad("vector", (IdxConst(2),))
    return (
        LocalScalar("p", bra_alpha + ket_alpha, const=True),
        LocalScalar("inv_p", ValConst(1.0) / ValVar("p"), const=True),
        LocalScalar("inv_2p", ValConst(0.5) * ValVar("inv_p"), const=True),
        LocalScalar("alpha_over_p", bra_alpha * ValVar("inv_p"), const=True),
        LocalScalar("beta_over_p", ket_alpha * ValVar("inv_p"), const=True),
        # Multiply the smaller exponent by the O(1) ratio (>= 0.5) so reduced
        # neither overflows (unlike alpha * beta) nor underflows when one
        # exponent dominates the other by > 1000 binary orders of magnitude.
        LocalScalar("reduced", ket_alpha * ValVar("alpha_over_p")),
        IfStmt(
            ValCmp("<=", bra_alpha, ket_alpha),
            (AssignScalar("reduced", bra_alpha * ValVar("beta_over_p")),),
        ),
        LocalScalar("r2", v0 * v0 + v1 * v1 + v2 * v2, const=True),
        # Lower (pi / p)^(3/2) to (pi / p) * sqrt(pi / p), avoiding expensive
        # transcendental pow() across all 40 GFN2-xTB S/D/Q integral kernels.
        LocalScalar("pi_inv_p", ValVar("detail::kPi") * ValVar("inv_p"), const=True),
        LocalScalar(
            "prefactor",
            (ValVar("pi_inv_p") * ValCall(f"{math_prefix}sqrt", (ValVar("pi_inv_p"),)))
            * ValCall(
                f"{math_prefix}exp",
                (-(ValVar("reduced") * ValVar("r2")),),
            ),
            const=True,
        ),
    )


def _build_primitive_entry(
    tag: str, include_dq: bool, gradient: bool, math_prefix: str
) -> RecurrenceFunc:
    bra_l = IdxVar("bra_angular")
    ket_l = IdxVar("ket_angular")
    bra_c = IdxVar("bra_component")
    ket_c = IdxVar("ket_component")
    bra_alpha = ValVar("bra_alpha")
    ket_alpha = ValVar("ket_alpha")
    isfinite_fn = f"{math_prefix}isfinite"
    extra = 2 if include_dq else 0

    axis = IdxVar("axis")
    bra_idx = IdxVar("bra_idx")
    ket_idx = IdxVar("ket_idx")
    a_ax = IdxArrayLoad("detail::kComponentPowers", (bra_idx, axis))
    b_ax = IdxArrayLoad("detail::kComponentPowers", (ket_idx, axis))

    table_loop_body: list[RecurrenceStmt] = [
        LocalScalar("b_coord", TableLoad("vector", (axis,)), const=True),
        LocalScalar("pa", ValVar("beta_over_p") * ValVar("b_coord"), const=True),
        LocalScalar("pb", -(ValVar("alpha_over_p") * ValVar("b_coord")), const=True),
        LocalIdx("a_p", a_ax),
        LocalIdx("b_p", b_ax),
        CallStmt(
            "detail::fill_sdq_overlap_1d",
            (
                IdxVar("a_p"),
                IdxVar("b_p") + extra,
                ValVar("pa"),
                ValVar("pb"),
                ValVar("inv_2p"),
                TableSliceRef("s", (axis,)),
            ),
        ),
    ]
    if gradient:
        table_loop_body.append(
            CallStmt(
                "detail::fill_sdq_deriv_1d",
                (
                    IdxVar("a_p"),
                    IdxVar("b_p") + extra,
                    ValVar("pa"),
                    ValVar("pb"),
                    ValVar("inv_2p"),
                    ValVar("alpha_over_p"),
                    ValVar("beta_over_p"),
                    -(ValConst(2.0) * ValVar("reduced")) * ValVar("b_coord"),
                    TableSliceRef("s", (axis,)),
                    TableSliceRef("ds", (axis,)),
                ),
            )
        )

    write_args: list[ValExpr | IdxExpr | TableSliceRef] = [
        IdxArrayLoad("detail::kComponentPowers", (bra_idx, IdxConst(0))),
        IdxArrayLoad("detail::kComponentPowers", (bra_idx, IdxConst(1))),
        IdxArrayLoad("detail::kComponentPowers", (bra_idx, IdxConst(2))),
        IdxArrayLoad("detail::kComponentPowers", (ket_idx, IdxConst(0))),
        IdxArrayLoad("detail::kComponentPowers", (ket_idx, IdxConst(1))),
        IdxArrayLoad("detail::kComponentPowers", (ket_idx, IdxConst(2))),
        ValVar("prefactor"),
        TableSliceRef("s"),
    ]
    if gradient:
        write_args.append(TableSliceRef("ds"))
    write_args.append(ValVar("result"))

    stmts: list[RecurrenceStmt] = [
        IfStmt(bra_l.gt(2).or_(ket_l.gt(2)), (ReturnBool(BoolConst(False)),)),
        IfStmt(
            bra_c.ge(IdxArrayLoad("detail::kShellCounts", (bra_l, IdxConst(0)))).or_(
                ket_c.ge(IdxArrayLoad("detail::kShellCounts", (ket_l, IdxConst(0))))
            ),
            (ReturnBool(BoolConst(False)),),
        ),
        IfStmt(
            PtrIsNull("vector")
            .or_(CondNot(CondCall(isfinite_fn, (bra_alpha,))))
            .or_(CondNot(CondCall(isfinite_fn, (ket_alpha,))))
            .or_(ValCmp("<=", bra_alpha, ValConst(0.0)))
            .or_(ValCmp("<=", ket_alpha, ValConst(0.0))),
            (ReturnBool(BoolConst(False)),),
        ),
        ForLoop(
            "axis",
            IdxConst(0),
            IdxConst(3),
            (
                IfStmt(
                    CondNot(CondCall(isfinite_fn, (TableLoad("vector", (axis,)),))),
                    (ReturnBool(BoolConst(False)),),
                ),
            ),
            inclusive=False,
        ),
        LocalIdx(
            "bra_idx",
            IdxArrayLoad("detail::kShellOffsets", (bra_l, IdxConst(0))) + bra_c,
        ),
        LocalIdx(
            "ket_idx",
            IdxArrayLoad("detail::kShellOffsets", (ket_l, IdxConst(0))) + ket_c,
        ),
        *_prefactor_stmts(math_prefix),
        LocalArray("s", (3, 3, 6)),
    ]
    if gradient:
        stmts.append(LocalArray("ds", (3, 3, 5)))
    stmts.extend(
        (
            ForLoop(
                "axis",
                IdxConst(0),
                IdxConst(3),
                tuple(table_loop_body),
                inclusive=False,
            ),
            CallStmt(f"detail::write_gfn2_{tag}", tuple(write_args)),
            ReturnBool(BoolConst(True)),
        )
    )
    return RecurrenceFunc(
        name=f"evaluate_gfn2_{tag}_primitive",
        return_type="bool",
        params=(
            ParamSpec("bra_angular", "unsigned"),
            ParamSpec("ket_angular", "unsigned"),
            ParamSpec("bra_component", "unsigned"),
            ParamSpec("ket_component", "unsigned"),
            ParamSpec("bra_alpha", "double"),
            ParamSpec("ket_alpha", "double"),
            ParamSpec("vector", "const_double_ptr"),
            ParamSpec("result", "struct_ref", type_name="Gfn2SdqPrimitive"),
        ),
        body=tuple(stmts),
        detail=False,
        noexcept=True,
    )


def _build_shell_block_func(
    tag: str,
    bra: int,
    ket: int,
    include_dq: bool,
    gradient: bool,
    math_prefix: str,
) -> RecurrenceFunc:
    extra = 2 if include_dq else 0
    offsets = (0, 1, 4)
    counts = (1, 3, 6)
    bra_off = offsets[bra]
    ket_off = offsets[ket]
    n_bra = counts[bra]
    n_ket = counts[ket]

    axis = IdxVar("axis")
    ia = IdxVar("ia")
    ib = IdxVar("ib")
    bra_idx = IdxConst(bra_off) + ia
    ket_idx = IdxConst(ket_off) + ib

    axis_body: list[RecurrenceStmt] = [
        LocalScalar("b_coord", TableLoad("vector", (axis,)), const=True),
        LocalScalar("pa", ValVar("beta_over_p") * ValVar("b_coord"), const=True),
        LocalScalar("pb", -(ValVar("alpha_over_p") * ValVar("b_coord")), const=True),
        CallStmt(
            "detail::fill_sdq_overlap_1d",
            (
                IdxConst(bra),
                IdxConst(ket + extra),
                ValVar("pa"),
                ValVar("pb"),
                ValVar("inv_2p"),
                TableSliceRef("s", (axis,)),
            ),
        ),
    ]
    if gradient:
        axis_body.append(
            CallStmt(
                "detail::fill_sdq_deriv_1d",
                (
                    IdxConst(bra),
                    IdxConst(ket + extra),
                    ValVar("pa"),
                    ValVar("pb"),
                    ValVar("inv_2p"),
                    ValVar("alpha_over_p"),
                    ValVar("beta_over_p"),
                    -(ValConst(2.0) * ValVar("reduced")) * ValVar("b_coord"),
                    TableSliceRef("s", (axis,)),
                    TableSliceRef("ds", (axis,)),
                ),
            )
        )

    write_args: list[ValExpr | IdxExpr | TableSliceRef | ElemRef] = [
        IdxArrayLoad("detail::kComponentPowers", (bra_idx, IdxConst(0))),
        IdxArrayLoad("detail::kComponentPowers", (bra_idx, IdxConst(1))),
        IdxArrayLoad("detail::kComponentPowers", (bra_idx, IdxConst(2))),
        IdxArrayLoad("detail::kComponentPowers", (ket_idx, IdxConst(0))),
        IdxArrayLoad("detail::kComponentPowers", (ket_idx, IdxConst(1))),
        IdxArrayLoad("detail::kComponentPowers", (ket_idx, IdxConst(2))),
        ValVar("prefactor"),
        TableSliceRef("s"),
    ]
    if gradient:
        write_args.append(TableSliceRef("ds"))
    write_args.append(ElemRef("result", ia * n_ket + ib))

    stmts: list[RecurrenceStmt] = [
        *_prefactor_stmts(math_prefix),
        LocalArray("s", (3, 3, 6)),
    ]
    if gradient:
        stmts.append(LocalArray("ds", (3, 3, 5)))
    stmts.extend(
        (
            ForLoop(
                "axis", IdxConst(0), IdxConst(3), tuple(axis_body), inclusive=False
            ),
            ForLoop(
                "ia",
                IdxConst(0),
                IdxConst(n_bra),
                (
                    ForLoop(
                        "ib",
                        IdxConst(0),
                        IdxConst(n_ket),
                        (CallStmt(f"detail::write_gfn2_{tag}", tuple(write_args)),),
                        inclusive=False,
                    ),
                ),
                inclusive=False,
            ),
        )
    )
    return RecurrenceFunc(
        name=f"evaluate_gfn2_{tag}_block_{bra}{ket}",
        return_type="void",
        params=(
            ParamSpec("bra_alpha", "double"),
            ParamSpec("ket_alpha", "double"),
            ParamSpec("vector", "const_double_ptr"),
            ParamSpec("result", "struct_ptr", type_name="Gfn2SdqPrimitive"),
        ),
        body=tuple(stmts),
        detail=False,
        noexcept=True,
    )


def _build_shell_block_dispatch(tag: str, math_prefix: str) -> RecurrenceFunc:
    bra_l = IdxVar("bra_angular")
    ket_l = IdxVar("ket_angular")
    bra_alpha = ValVar("bra_alpha")
    ket_alpha = ValVar("ket_alpha")
    isfinite_fn = f"{math_prefix}isfinite"
    axis = IdxVar("axis")

    stmts: list[RecurrenceStmt] = [
        IfStmt(
            bra_l.gt(2)
            .or_(ket_l.gt(2))
            .or_(PtrIsNull("result"))
            .or_(PtrIsNull("vector")),
            (ReturnBool(BoolConst(False)),),
        ),
        IfStmt(
            CondNot(CondCall(isfinite_fn, (bra_alpha,)))
            .or_(CondNot(CondCall(isfinite_fn, (ket_alpha,))))
            .or_(ValCmp("<=", bra_alpha, ValConst(0.0)))
            .or_(ValCmp("<=", ket_alpha, ValConst(0.0))),
            (ReturnBool(BoolConst(False)),),
        ),
        ForLoop(
            "axis",
            IdxConst(0),
            IdxConst(3),
            (
                IfStmt(
                    CondNot(CondCall(isfinite_fn, (TableLoad("vector", (axis,)),))),
                    (ReturnBool(BoolConst(False)),),
                ),
            ),
            inclusive=False,
        ),
    ]
    for bra in range(3):
        for ket in range(3):
            stmts.append(
                IfStmt(
                    bra_l.eq(bra).and_(ket_l.eq(ket)),
                    (
                        CallStmt(
                            f"evaluate_gfn2_{tag}_block_{bra}{ket}",
                            (bra_alpha, ket_alpha, ValVar("vector"), ValVar("result")),
                        ),
                        ReturnBool(BoolConst(True)),
                    ),
                )
            )
    stmts.append(ReturnBool(BoolConst(False)))
    return RecurrenceFunc(
        name=f"evaluate_gfn2_{tag}_shell_block",
        return_type="bool",
        params=(
            ParamSpec("bra_angular", "unsigned"),
            ParamSpec("ket_angular", "unsigned"),
            ParamSpec("bra_alpha", "double"),
            ParamSpec("ket_alpha", "double"),
            ParamSpec("vector", "const_double_ptr"),
            ParamSpec("result", "struct_ptr", type_name="Gfn2SdqPrimitive"),
        ),
        body=tuple(stmts),
        detail=False,
        noexcept=True,
    )


def build_gfn2_sdq_recurrence_module(
    *, shell_blocks: bool = True, cuda: bool = False
) -> RecurrenceModule:
    """Build the complete backend-neutral RecurrenceModule for GFN2 S/D/Q."""
    math_prefix = "" if cuda else "std::"
    detail_funcs: list[RecurrenceFunc] = [
        _build_fill_overlap_1d(),
        _build_fill_deriv_1d(),
        *(
            _build_writer(tag, include_dq, gradient)
            for tag, include_dq, gradient in _MODES
        ),
    ]
    public_funcs: list[RecurrenceFunc] = []
    for tag, include_dq, gradient in _MODES:
        public_funcs.append(
            _build_primitive_entry(tag, include_dq, gradient, math_prefix)
        )
        if shell_blocks:
            for bra in range(3):
                for ket in range(3):
                    public_funcs.append(
                        _build_shell_block_func(
                            tag, bra, ket, include_dq, gradient, math_prefix
                        )
                    )
            public_funcs.append(_build_shell_block_dispatch(tag, math_prefix))

    int_tables = (
        StaticIntTable("kComponentPowers", _component_power_table()),
        StaticIntTable("kShellOffsets", ((0,), (1,), (4,))),
        StaticIntTable("kShellCounts", ((1,), (3,), (6,))),
    )
    return RecurrenceModule(
        name="gfn2_sdq_cuda" if cuda else "gfn2_sdq_cpu",
        max_angular=2,
        constants=(("kPi", _PI),),
        int_tables=int_tables,
        functions=tuple(detail_funcs + public_funcs),
        pass_diagnostics={
            "shell_blocks": shell_blocks,
            "cuda": cuda,
            "overlap_table_shape": [3, 3, 6],
            "deriv_table_shape": [3, 3, 5],
            "modes": [m[0] for m in _MODES],
        },
    )
