"""Declarative Recurrence IR builder for host mixed 4-field S/T/V jets.

Replaces 800 symbolically unrolled s/p/d/f mixed-derivative functions
(~300,000 lines / 13.4 MB) in ``host_ks_response/one_electron_mixed.cpp``
with compact 4-field mixed Jet (``{value, left, right, mixed}``) Obara--Saika
and McMurchie--Davidson recurrences emitted by ``recurrence_cpp.py``.

Key mathematical identities:
1. 1D Obara--Saika overlap ``S_1D(a, b)`` and 1D McMurchie--Davidson Hermite
   ``E(a, b, t)`` depend only on the affine displacement ``dx = A_i - B_i``,
   so propagating 4-field mixed Jets directly through the 1D recurrences
   requires only ``4 x 6 x 4`` (overlap/kinetic) and ``4 x 4 x 7 x 4``
   (Hermite) stack tables.
2. McMurchie--Davidson Coulomb integrals satisfy
   ``d/dDelta_x R^0_{t,u,v} = R^0_{t+1,u,v}`` and
   ``d^2/(dDelta_x dDelta_y) R^0_{t,u,v} = R^0_{t+1,u+1,v}``.
   A single in-place WAR-free ``fill_coulomb_r0`` call (proven by
   ``prove_inplace_reverse_schedule`` up to order ``mt + mu + mv + 2 <= 8``)
   therefore yields all values, left/right directional derivatives, and mixed
   second derivatives of ``R`` simultaneously.
"""

from __future__ import annotations

import math

from .recurrence_ir import (
    AccumScalar,
    AssignIdx,
    AssignScalar,
    CallStmt,
    CondBinOp,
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
    TableLoad,
    TableSliceRef,
    TableStore,
    ValCall,
    ValCmp,
    ValConst,
    ValExpr,
    ValIdx,
    ValVar,
    prove_inplace_reverse_schedule,
)

_PI = math.pi
_TWO_PI = 2.0 * math.pi


def _jet_mul_stmts(
    a: tuple[ValExpr, ValExpr, ValExpr, ValExpr],
    b: tuple[ValExpr, ValExpr, ValExpr, ValExpr],
    prefix: str,
) -> tuple[tuple[RecurrenceStmt, ...], tuple[ValVar, ValVar, ValVar, ValVar]]:
    """Expand 4-field mixed Jet multiplication into immutable scalar locals."""
    a0, al, ar, am = a
    b0, bl, br, bm = b
    stmts = (
        LocalScalar(f"{prefix}_0", a0 * b0, const=True),
        LocalScalar(f"{prefix}_l", a0 * bl + al * b0, const=True),
        LocalScalar(f"{prefix}_r", a0 * br + ar * b0, const=True),
        LocalScalar(f"{prefix}_m", a0 * bm + al * br + ar * bl + am * b0, const=True),
    )
    return stmts, (
        ValVar(f"{prefix}_0"),
        ValVar(f"{prefix}_l"),
        ValVar(f"{prefix}_r"),
        ValVar(f"{prefix}_m"),
    )


def _jet_load(
    table: str, prefix_indices: tuple[IdxExpr, ...]
) -> tuple[ValExpr, ValExpr, ValExpr, ValExpr]:
    return (
        TableLoad(table, (*prefix_indices, IdxConst(0))),
        TableLoad(table, (*prefix_indices, IdxConst(1))),
        TableLoad(table, (*prefix_indices, IdxConst(2))),
        TableLoad(table, (*prefix_indices, IdxConst(3))),
    )


def _jet_store(
    table: str,
    prefix_indices: tuple[IdxExpr, ...],
    jet: tuple[ValExpr, ValExpr, ValExpr, ValExpr],
) -> tuple[RecurrenceStmt, ...]:
    return tuple(
        TableStore(table, (*prefix_indices, IdxConst(slot)), jet[slot])
        for slot in range(4)
    )


def _build_fill_overlap_jet_1d(max_angular: int) -> RecurrenceFunc:
    """1D Obara--Saika overlap table propagated over 4-field mixed Jets."""
    a_dim = max_angular + 1
    b_dim = max_angular + 3
    max_a = IdxVar("max_a")
    max_b = IdxVar("max_b")
    a = IdxVar("a")
    b = IdxVar("b")
    pa0, pal, par = ValVar("pa0"), ValVar("pal"), ValVar("par")
    pb0, pbl, pbr = ValVar("pb0"), ValVar("pbl"), ValVar("pbr")
    inv_2p = ValVar("inv_2p")

    def affine_step(
        c0: ValExpr,
        cl: ValExpr,
        cr: ValExpr,
        src: tuple[ValExpr, ValExpr, ValExpr, ValExpr],
        terms: list[tuple[IdxExpr, tuple[ValExpr, ValExpr, ValExpr, ValExpr]]],
        dst_indices: tuple[IdxExpr, IdxExpr],
    ) -> tuple[RecurrenceStmt, ...]:
        v0, vl, vr, vm = src
        stmts: list[RecurrenceStmt] = [
            LocalScalar("j0", c0 * v0),
            LocalScalar("jl", c0 * vl + cl * v0),
            LocalScalar("jr", c0 * vr + cr * v0),
            LocalScalar("jm", c0 * vm + cl * vr + cr * vl),
        ]
        for idx_var, prev in terms:
            scale = ValIdx(idx_var) * inv_2p
            stmts.append(
                IfStmt(
                    idx_var.gt(0),
                    (
                        AccumScalar("j0", scale * prev[0]),
                        AccumScalar("jl", scale * prev[1]),
                        AccumScalar("jr", scale * prev[2]),
                        AccumScalar("jm", scale * prev[3]),
                    ),
                )
            )
        stmts.extend(
            _jet_store(
                "s",
                dst_indices,
                (ValVar("j0"), ValVar("jl"), ValVar("jr"), ValVar("jm")),
            )
        )
        return tuple(stmts)

    body: tuple[RecurrenceStmt, ...] = (
        *_jet_store(
            "s",
            (IdxConst(0), IdxConst(0)),
            (ValConst(1.0), ValConst(0.0), ValConst(0.0), ValConst(0.0)),
        ),
        ForLoop(
            "b",
            IdxConst(0),
            max_b,
            affine_step(
                pb0,
                pbl,
                pbr,
                _jet_load("s", (IdxConst(0), b)),
                [(b, _jet_load("s", (IdxConst(0), b - 1)))],
                (IdxConst(0), b + 1),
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
                    affine_step(
                        pa0,
                        pal,
                        par,
                        _jet_load("s", (a, b)),
                        [
                            (a, _jet_load("s", (a - 1, b))),
                            (b, _jet_load("s", (a, b - 1))),
                        ],
                        (a + 1, b),
                    ),
                ),
            ),
            inclusive=False,
        ),
    )
    return RecurrenceFunc(
        name="fill_overlap_jet_1d",
        return_type="void",
        params=(
            ParamSpec("max_a", "unsigned"),
            ParamSpec("max_b", "unsigned"),
            ParamSpec("pa0", "double"),
            ParamSpec("pal", "double"),
            ParamSpec("par", "double"),
            ParamSpec("pb0", "double"),
            ParamSpec("pbl", "double"),
            ParamSpec("pbr", "double"),
            ParamSpec("inv_2p", "double"),
            ParamSpec("s", "table", (a_dim, b_dim, 4)),
        ),
        body=body,
        detail=True,
    )


def _build_fill_hermite_jet_1d(max_angular: int) -> RecurrenceFunc:
    """1D McMurchie--Davidson Hermite coefficients propagated over 4-field mixed Jets."""
    a_dim = max_angular + 1
    b_dim = max_angular + 1
    t_dim = 2 * max_angular + 1
    max_a = IdxVar("max_a")
    max_b = IdxVar("max_b")
    a = IdxVar("a")
    b = IdxVar("b")
    t = IdxVar("t")
    pa0, pal, par = ValVar("pa0"), ValVar("pal"), ValVar("par")
    pb0, pbl, pbr = ValVar("pb0"), ValVar("pbl"), ValVar("pbr")
    inv_2p = ValVar("inv_2p")

    def hermite_step(
        c0: ValExpr,
        cl: ValExpr,
        cr: ValExpr,
        src_row: tuple[IdxExpr, IdxExpr],
        dst_row: tuple[IdxExpr, IdxExpr],
        prev_max_t: IdxExpr,
    ) -> tuple[RecurrenceStmt, ...]:
        cur = _jet_load("e", (*src_row, t))
        prev = _jet_load("e", (*src_row, t - 1))
        nxt = _jet_load("e", (*src_row, t + 1))
        stmts: list[RecurrenceStmt] = [
            LocalScalar("j0", ValConst(0.0)),
            LocalScalar("jl", ValConst(0.0)),
            LocalScalar("jr", ValConst(0.0)),
            LocalScalar("jm", ValConst(0.0)),
            IfStmt(
                t.gt(0),
                (
                    AccumScalar("j0", inv_2p * prev[0]),
                    AccumScalar("jl", inv_2p * prev[1]),
                    AccumScalar("jr", inv_2p * prev[2]),
                    AccumScalar("jm", inv_2p * prev[3]),
                ),
            ),
            IfStmt(
                t.le(prev_max_t),
                (
                    AccumScalar("j0", c0 * cur[0]),
                    AccumScalar("jl", c0 * cur[1] + cl * cur[0]),
                    AccumScalar("jr", c0 * cur[2] + cr * cur[0]),
                    AccumScalar("jm", c0 * cur[3] + cl * cur[2] + cr * cur[1]),
                ),
            ),
            IfStmt(
                (t + 1).le(prev_max_t),
                (
                    AccumScalar("j0", ValIdx(t + 1) * nxt[0]),
                    AccumScalar("jl", ValIdx(t + 1) * nxt[1]),
                    AccumScalar("jr", ValIdx(t + 1) * nxt[2]),
                    AccumScalar("jm", ValIdx(t + 1) * nxt[3]),
                ),
            ),
            *_jet_store(
                "e",
                (*dst_row, t),
                (ValVar("j0"), ValVar("jl"), ValVar("jr"), ValVar("jm")),
            ),
        ]
        return tuple(stmts)

    body: tuple[RecurrenceStmt, ...] = (
        *_jet_store(
            "e",
            (IdxConst(0), IdxConst(0), IdxConst(0)),
            (ValConst(1.0), ValConst(0.0), ValConst(0.0), ValConst(0.0)),
        ),
        ForLoop(
            "a",
            IdxConst(0),
            max_a,
            (
                ForLoop(
                    "t",
                    IdxConst(0),
                    a + 1,
                    hermite_step(
                        pa0, pal, par, (a, IdxConst(0)), (a + 1, IdxConst(0)), a
                    ),
                ),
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
                        ForLoop(
                            "t",
                            IdxConst(0),
                            a + b + 1,
                            hermite_step(pb0, pbl, pbr, (a, b), (a, b + 1), a + b),
                        ),
                    ),
                ),
            ),
            inclusive=False,
        ),
    )
    return RecurrenceFunc(
        name="fill_hermite_jet_1d",
        return_type="void",
        params=(
            ParamSpec("max_a", "unsigned"),
            ParamSpec("max_b", "unsigned"),
            ParamSpec("pa0", "double"),
            ParamSpec("pal", "double"),
            ParamSpec("par", "double"),
            ParamSpec("pb0", "double"),
            ParamSpec("pbl", "double"),
            ParamSpec("pbr", "double"),
            ParamSpec("inv_2p", "double"),
            ParamSpec("e", "table", (a_dim, b_dim, t_dim, 4)),
        ),
        body=body,
        detail=True,
    )


def _build_eval_overlap_kinetic_mixed(max_angular: int) -> RecurrenceFunc:
    a_dim = max_angular + 1
    b_dim = max_angular + 3
    alpha = ValVar("alpha")
    beta = ValVar("beta")
    p = ValVar("p")
    inv_p = ValVar("inv_p")
    inv_2p = ValVar("inv_2p")
    mu = ValVar("mu")
    sqrt_pi_p = ValVar("sqrt_pi_p")

    axis = IdxVar("axis")
    a_p = IdxVar("a_p")
    b_p = IdxVar("b_p")
    dx = ValVar("dx")
    ldx = ValVar("ldx")
    rdx = ValVar("rdx")
    g0 = ValVar("g0")
    dg = ValVar("dg")
    d2g = ValVar("d2g")

    s_cur = _jet_load("s", (a_p, b_p))
    s_p2 = _jet_load("s", (a_p, b_p + 2))
    s_m2 = _jet_load("s", (a_p, b_p - 2))
    # Apply one factor of beta directly to the raised overlap s_p2 before
    # multiplying by -2*beta so extreme small/large exponents (e.g. 1e-170 or
    # 1e160) neither underflow nor overflow an intermediate beta*beta product.
    neg_two_beta = ValConst(-2.0) * beta
    c_0 = beta * (ValConst(2.0) * ValIdx(b_p) + ValConst(1.0))
    c_m2 = ValConst(-0.5) * ValIdx(b_p) * ValIdx(b_p - 1)

    g_jet = (ValVar("g0"), ValVar("gl"), ValVar("gr"), ValVar("gm"))
    ov_mul_stmts, ov_jet = _jet_mul_stmts(g_jet, s_cur, "ov")
    kin_mul_stmts, kin_jet = _jet_mul_stmts(
        g_jet, (ValVar("t0"), ValVar("tl"), ValVar("tr"), ValVar("tm")), "kin"
    )

    axis_loop = ForLoop(
        "axis",
        IdxConst(0),
        IdxConst(3),
        (
            LocalIdx("a_p", IdxArrayLoad("powers", (axis,))),
            LocalIdx("b_p", IdxArrayLoad("powers", (axis + 3,))),
            LocalScalar("dx", TableLoad("coords", (axis,)), const=True),
            LocalScalar("ldx", TableLoad("left", (axis,)), const=True),
            LocalScalar("rdx", TableLoad("right", (axis,)), const=True),
            LocalScalar(
                "g0",
                sqrt_pi_p * ValCall("std::exp", (-(mu * dx * dx),)),
                const=True,
            ),
            LocalScalar("dg", ValConst(-2.0) * mu * dx * g0, const=True),
            LocalScalar(
                "d2g",
                ValConst(2.0)
                * mu
                * (ValConst(2.0) * mu * dx * dx - ValConst(1.0))
                * g0,
                const=True,
            ),
            LocalScalar("gl", dg * ldx, const=True),
            LocalScalar("gr", dg * rdx, const=True),
            LocalScalar("gm", d2g * ldx * rdx, const=True),
            LocalScalar("pa_scale", -(beta / p), const=True),
            LocalScalar("pb_scale", alpha / p, const=True),
            CallStmt(
                "fill_overlap_jet_1d",
                (
                    a_p,
                    b_p + 2,
                    ValVar("pa_scale") * dx,
                    ValVar("pa_scale") * ldx,
                    ValVar("pa_scale") * rdx,
                    ValVar("pb_scale") * dx,
                    ValVar("pb_scale") * ldx,
                    ValVar("pb_scale") * rdx,
                    inv_2p,
                    TableSliceRef("s"),
                ),
            ),
            *ov_mul_stmts,
            *_jet_store("ov_ax", (axis,), ov_jet),
            LocalScalar("t0", neg_two_beta * (beta * s_p2[0]) + c_0 * s_cur[0]),
            LocalScalar("tl", neg_two_beta * (beta * s_p2[1]) + c_0 * s_cur[1]),
            LocalScalar("tr", neg_two_beta * (beta * s_p2[2]) + c_0 * s_cur[2]),
            LocalScalar("tm", neg_two_beta * (beta * s_p2[3]) + c_0 * s_cur[3]),
            IfStmt(
                b_p.ge(2),
                (
                    AccumScalar("t0", c_m2 * s_m2[0]),
                    AccumScalar("tl", c_m2 * s_m2[1]),
                    AccumScalar("tr", c_m2 * s_m2[2]),
                    AccumScalar("tm", c_m2 * s_m2[3]),
                ),
            ),
            *kin_mul_stmts,
            *_jet_store("kin_ax", (axis,), kin_jet),
        ),
        inclusive=False,
    )

    ovx = _jet_load("ov_ax", (IdxConst(0),))
    ovy = _jet_load("ov_ax", (IdxConst(1),))
    ovz = _jet_load("ov_ax", (IdxConst(2),))
    kx = _jet_load("kin_ax", (IdxConst(0),))
    ky = _jet_load("kin_ax", (IdxConst(1),))
    kz = _jet_load("kin_ax", (IdxConst(2),))

    s_xy_stmts, s_xy = _jet_mul_stmts(ovx, ovy, "sxy")
    s_xyz_stmts, s_xyz = _jet_mul_stmts(s_xy, ovz, "sxyz")

    tx_xy_stmts, tx_xy = _jet_mul_stmts(kx, ovy, "tx_xy")
    tx_stmts, tx = _jet_mul_stmts(tx_xy, ovz, "tx")

    ty_xy_stmts, ty_xy = _jet_mul_stmts(ovx, ky, "ty_xy")
    ty_stmts, ty = _jet_mul_stmts(ty_xy, ovz, "ty")

    tz_stmts, tz = _jet_mul_stmts(s_xy, kz, "tz")

    body: tuple[RecurrenceStmt, ...] = (
        LocalScalar("p", alpha + beta, const=True),
        LocalScalar("inv_p", ValConst(1.0) / p, const=True),
        LocalScalar("inv_2p", ValConst(0.5) * inv_p, const=True),
        # Compute min(alpha, beta) * (max(alpha, beta) / p) so the ratio stays
        # in [0.5, 1.0] and alpha*beta never overflows or underflows prematurely.
        LocalScalar(
            "mu",
            ValCall("std::min", (alpha, beta))
            * (ValCall("std::max", (alpha, beta)) / p),
            const=True,
        ),
        LocalScalar(
            "sqrt_pi_p", ValCall("std::sqrt", (ValVar("kPi") * inv_p,)), const=True
        ),
        LocalArray("s", (a_dim, b_dim, 4)),
        LocalArray("ov_ax", (3, 4)),
        LocalArray("kin_ax", (3, 4)),
        axis_loop,
        *s_xy_stmts,
        *s_xyz_stmts,
        *tx_xy_stmts,
        *tx_stmts,
        *ty_xy_stmts,
        *ty_stmts,
        *tz_stmts,
        *(TableStore("out", (IdxConst(slot),), s_xyz[slot]) for slot in range(4)),
        *(
            TableStore("out", (IdxConst(4 + slot),), tx[slot] + ty[slot] + tz[slot])
            for slot in range(4)
        ),
    )
    return RecurrenceFunc(
        name="eval_overlap_kinetic_mixed",
        return_type="void",
        params=(
            ParamSpec("alpha", "double"),
            ParamSpec("beta", "double"),
            ParamSpec(
                "powers", "const_table", ()
            ),  # emitted via unsigned* below? Wait: use IdxArrayLoad on unsigned*!
            ParamSpec("coords", "const_double_ptr"),
            ParamSpec("left", "const_double_ptr"),
            ParamSpec("right", "const_double_ptr"),
            ParamSpec("out", "double_ptr"),
        ),
        body=body,
        detail=True,
    )


def _build_eval_attraction_mixed(max_angular: int) -> RecurrenceFunc:
    a_dim = max_angular + 1
    b_dim = max_angular + 1
    t_dim = 2 * max_angular + 1
    r_dim = 2 * max_angular + 3  # 9 for max_angular=3

    alpha = ValVar("alpha")
    beta = ValVar("beta")
    p = ValVar("p")
    inv_p = ValVar("inv_p")
    inv_2p = ValVar("inv_2p")
    mu = ValVar("mu")

    axis = IdxVar("axis")
    a_p = IdxVar("a_p")
    b_p = IdxVar("b_p")
    t = IdxVar("t")
    u = IdxVar("u")
    v = IdxVar("v")
    dx = ValVar("dx")
    ldx = ValVar("ldx")
    rdx = ValVar("rdx")
    e0 = ValVar("e0")
    de = ValVar("de")
    d2e = ValVar("d2e")

    exp_jet = (ValVar("e0"), ValVar("el"), ValVar("er"), ValVar("em"))
    eh_mul_stmts, eh_jet = _jet_mul_stmts(exp_jet, _jet_load("e", (a_p, b_p, t)), "eh")

    axis_loop = ForLoop(
        "axis",
        IdxConst(0),
        IdxConst(3),
        (
            LocalIdx("a_p", IdxArrayLoad("powers", (axis,))),
            LocalIdx("b_p", IdxArrayLoad("powers", (axis + 3,))),
            # Use direct A - B differences (not (A - C) - (B - C)) so a distant
            # nuclear center C does not cancel out the Gaussian pair separation.
            LocalScalar("dx", TableLoad("ab", (axis,)), const=True),
            LocalScalar("ldx", TableLoad("left_ab", (axis,)), const=True),
            LocalScalar("rdx", TableLoad("right_ab", (axis,)), const=True),
            LocalScalar("e0", ValCall("std::exp", (-(mu * dx * dx),)), const=True),
            LocalScalar("de", ValConst(-2.0) * mu * dx * e0, const=True),
            LocalScalar(
                "d2e",
                ValConst(2.0)
                * mu
                * (ValConst(2.0) * mu * dx * dx - ValConst(1.0))
                * e0,
                const=True,
            ),
            LocalScalar("el", de * ldx, const=True),
            LocalScalar("er", de * rdx, const=True),
            LocalScalar("em", d2e * ldx * rdx, const=True),
            LocalScalar("pa_scale", -(beta / p), const=True),
            LocalScalar("pb_scale", alpha / p, const=True),
            CallStmt(
                "fill_hermite_jet_1d",
                (
                    a_p,
                    b_p,
                    ValVar("pa_scale") * dx,
                    ValVar("pa_scale") * ldx,
                    ValVar("pa_scale") * rdx,
                    ValVar("pb_scale") * dx,
                    ValVar("pb_scale") * ldx,
                    ValVar("pb_scale") * rdx,
                    inv_2p,
                    TableSliceRef("e"),
                ),
            ),
            ForLoop(
                "t",
                IdxConst(0),
                a_p + b_p,
                (
                    *eh_mul_stmts,
                    *_jet_store("h_ax", (axis, t), eh_jet),
                ),
            ),
        ),
        inclusive=False,
    )

    lpc_x, lpc_y, lpc_z = ValVar("lpc_x"), ValVar("lpc_y"), ValVar("lpc_z")
    rpc_x, rpc_y, rpc_z = ValVar("rpc_x"), ValVar("rpc_y"), ValVar("rpc_z")
    has_l = CondBinOp(
        "||",
        CondBinOp(
            "||",
            ValCmp("!=", lpc_x, ValConst(0.0)),
            ValCmp("!=", lpc_y, ValConst(0.0)),
        ),
        ValCmp("!=", lpc_z, ValConst(0.0)),
    )
    has_r = CondBinOp(
        "||",
        CondBinOp(
            "||",
            ValCmp("!=", rpc_x, ValConst(0.0)),
            ValCmp("!=", rpc_y, ValConst(0.0)),
        ),
        ValCmp("!=", rpc_z, ValConst(0.0)),
    )
    has_lr = CondBinOp("&&", has_l, has_r)

    r_jet_stmts: tuple[RecurrenceStmt, ...] = (
        LocalScalar("rj0", TableLoad("r0", (t, u, v)), const=True),
        LocalScalar("rjl", ValConst(0.0)),
        LocalScalar("rjr", ValConst(0.0)),
        LocalScalar("rjm", ValConst(0.0)),
        IfStmt(
            has_l,
            (
                AssignScalar(
                    "rjl",
                    lpc_x * TableLoad("r0", (t + 1, u, v))
                    + lpc_y * TableLoad("r0", (t, u + 1, v))
                    + lpc_z * TableLoad("r0", (t, u, v + 1)),
                ),
            ),
        ),
        IfStmt(
            has_r,
            (
                AssignScalar(
                    "rjr",
                    rpc_x * TableLoad("r0", (t + 1, u, v))
                    + rpc_y * TableLoad("r0", (t, u + 1, v))
                    + rpc_z * TableLoad("r0", (t, u, v + 1)),
                ),
            ),
        ),
        IfStmt(
            has_lr,
            (
                AssignScalar(
                    "rjm",
                    lpc_x
                    * (
                        rpc_x * TableLoad("r0", (t + 2, u, v))
                        + rpc_y * TableLoad("r0", (t + 1, u + 1, v))
                        + rpc_z * TableLoad("r0", (t + 1, u, v + 1))
                    )
                    + lpc_y
                    * (
                        rpc_x * TableLoad("r0", (t + 1, u + 1, v))
                        + rpc_y * TableLoad("r0", (t, u + 2, v))
                        + rpc_z * TableLoad("r0", (t, u + 1, v + 1))
                    )
                    + lpc_z
                    * (
                        rpc_x * TableLoad("r0", (t + 1, u, v + 1))
                        + rpc_y * TableLoad("r0", (t, u + 1, v + 1))
                        + rpc_z * TableLoad("r0", (t, u, v + 2))
                    ),
                ),
            ),
        ),
    )
    r_jet = (ValVar("rj0"), ValVar("rjl"), ValVar("rjr"), ValVar("rjm"))

    vz_mul_stmts, vz_jet = _jet_mul_stmts(
        _jet_load("h_ax", (IdxConst(2), v)), r_jet, "vz"
    )
    uy_mul_stmts, uy_jet = _jet_mul_stmts(
        _jet_load("h_ax", (IdxConst(1), u)),
        (ValVar("sv0"), ValVar("svl"), ValVar("svr"), ValVar("svm")),
        "uy",
    )
    tx_mul_stmts, tx_jet = _jet_mul_stmts(
        _jet_load("h_ax", (IdxConst(0), t)),
        (ValVar("su0"), ValVar("sul"), ValVar("sur"), ValVar("sum_m")),
        "tx",
    )

    mt = IdxVar("mt")
    mu_idx = IdxVar("mu_idx")
    mv = IdxVar("mv")

    contract_loop = ForLoop(
        "t",
        IdxConst(0),
        mt,
        (
            LocalScalar("su0", ValConst(0.0)),
            LocalScalar("sul", ValConst(0.0)),
            LocalScalar("sur", ValConst(0.0)),
            LocalScalar("sum_m", ValConst(0.0)),
            ForLoop(
                "u",
                IdxConst(0),
                mu_idx,
                (
                    LocalScalar("sv0", ValConst(0.0)),
                    LocalScalar("svl", ValConst(0.0)),
                    LocalScalar("svr", ValConst(0.0)),
                    LocalScalar("svm", ValConst(0.0)),
                    ForLoop(
                        "v",
                        IdxConst(0),
                        mv,
                        (
                            *r_jet_stmts,
                            *vz_mul_stmts,
                            AccumScalar("sv0", vz_jet[0]),
                            AccumScalar("svl", vz_jet[1]),
                            AccumScalar("svr", vz_jet[2]),
                            AccumScalar("svm", vz_jet[3]),
                        ),
                    ),
                    *uy_mul_stmts,
                    AccumScalar("su0", uy_jet[0]),
                    AccumScalar("sul", uy_jet[1]),
                    AccumScalar("sur", uy_jet[2]),
                    AccumScalar("sum_m", uy_jet[3]),
                ),
            ),
            *tx_mul_stmts,
            AccumScalar("acc0", tx_jet[0]),
            AccumScalar("accl", tx_jet[1]),
            AccumScalar("accr", tx_jet[2]),
            AccumScalar("accm", tx_jet[3]),
        ),
    )

    body: tuple[RecurrenceStmt, ...] = (
        LocalScalar("p", alpha + beta, const=True),
        LocalScalar("inv_p", ValConst(1.0) / p, const=True),
        LocalScalar("inv_2p", ValConst(0.5) * inv_p, const=True),
        # Compute min(alpha, beta) * (max(alpha, beta) / p) so the ratio stays
        # in [0.5, 1.0] and alpha*beta never overflows or underflows prematurely.
        LocalScalar(
            "mu",
            ValCall("std::min", (alpha, beta))
            * (ValCall("std::max", (alpha, beta)) / p),
            const=True,
        ),
        LocalArray("e", (a_dim, b_dim, t_dim, 4)),
        LocalArray("h_ax", (3, t_dim, 4)),
        axis_loop,
        LocalScalar("a_over_p", alpha / p, const=True),
        LocalScalar("b_over_p", beta / p, const=True),
        LocalScalar(
            "pc_x",
            ValVar("a_over_p") * TableLoad("coords", (IdxConst(0),))
            + ValVar("b_over_p") * TableLoad("coords", (IdxConst(3),)),
            const=True,
        ),
        LocalScalar(
            "pc_y",
            ValVar("a_over_p") * TableLoad("coords", (IdxConst(1),))
            + ValVar("b_over_p") * TableLoad("coords", (IdxConst(4),)),
            const=True,
        ),
        LocalScalar(
            "pc_z",
            ValVar("a_over_p") * TableLoad("coords", (IdxConst(2),))
            + ValVar("b_over_p") * TableLoad("coords", (IdxConst(5),)),
            const=True,
        ),
        LocalScalar(
            "lpc_x",
            ValVar("a_over_p") * TableLoad("left", (IdxConst(0),))
            + ValVar("b_over_p") * TableLoad("left", (IdxConst(3),)),
            const=True,
        ),
        LocalScalar(
            "lpc_y",
            ValVar("a_over_p") * TableLoad("left", (IdxConst(1),))
            + ValVar("b_over_p") * TableLoad("left", (IdxConst(4),)),
            const=True,
        ),
        LocalScalar(
            "lpc_z",
            ValVar("a_over_p") * TableLoad("left", (IdxConst(2),))
            + ValVar("b_over_p") * TableLoad("left", (IdxConst(5),)),
            const=True,
        ),
        LocalScalar(
            "rpc_x",
            ValVar("a_over_p") * TableLoad("right", (IdxConst(0),))
            + ValVar("b_over_p") * TableLoad("right", (IdxConst(3),)),
            const=True,
        ),
        LocalScalar(
            "rpc_y",
            ValVar("a_over_p") * TableLoad("right", (IdxConst(1),))
            + ValVar("b_over_p") * TableLoad("right", (IdxConst(4),)),
            const=True,
        ),
        LocalScalar(
            "rpc_z",
            ValVar("a_over_p") * TableLoad("right", (IdxConst(2),))
            + ValVar("b_over_p") * TableLoad("right", (IdxConst(5),)),
            const=True,
        ),
        LocalIdx(
            "mt",
            IdxArrayLoad("powers", (IdxConst(0),))
            + IdxArrayLoad("powers", (IdxConst(3),)),
        ),
        LocalIdx(
            "mu_idx",
            IdxArrayLoad("powers", (IdxConst(1),))
            + IdxArrayLoad("powers", (IdxConst(4),)),
        ),
        LocalIdx(
            "mv",
            IdxArrayLoad("powers", (IdxConst(2),))
            + IdxArrayLoad("powers", (IdxConst(5),)),
        ),
        # Only request the Coulomb derivative orders actually multiplied by
        # non-zero lpc/rpc components; this avoids unnecessary (-2p)^2 scaling
        # overflow for extreme exponents when directional displacements vanish.
        LocalIdx("deriv_order", IdxConst(0), const=False),
        IfStmt(has_l, (AssignIdx("deriv_order", IdxVar("deriv_order") + 1),)),
        IfStmt(has_r, (AssignIdx("deriv_order", IdxVar("deriv_order") + 1),)),
        LocalArray("r0", (r_dim, r_dim, r_dim)),
        CallStmt(
            "fill_coulomb_r0",
            (
                mt + IdxVar("deriv_order"),
                mu_idx + IdxVar("deriv_order"),
                mv + IdxVar("deriv_order"),
                mt + mu_idx + mv + IdxVar("deriv_order"),
                p,
                ValVar("pc_x"),
                ValVar("pc_y"),
                ValVar("pc_z"),
                TableSliceRef("r0"),
            ),
        ),
        LocalScalar("acc0", ValConst(0.0)),
        LocalScalar("accl", ValConst(0.0)),
        LocalScalar("accr", ValConst(0.0)),
        LocalScalar("accm", ValConst(0.0)),
        contract_loop,
        LocalScalar("pref", -(ValVar("kTwoPi") * inv_p), const=True),
        TableStore("out", (IdxConst(0),), ValVar("pref") * ValVar("acc0")),
        TableStore("out", (IdxConst(1),), ValVar("pref") * ValVar("accl")),
        TableStore("out", (IdxConst(2),), ValVar("pref") * ValVar("accr")),
        TableStore("out", (IdxConst(3),), ValVar("pref") * ValVar("accm")),
    )
    return RecurrenceFunc(
        name="eval_attraction_mixed",
        return_type="void",
        params=(
            ParamSpec("alpha", "double"),
            ParamSpec("beta", "double"),
            ParamSpec("powers", "const_unsigned_ptr"),
            ParamSpec("coords", "const_double_ptr"),
            ParamSpec("left", "const_double_ptr"),
            ParamSpec("right", "const_double_ptr"),
            ParamSpec("ab", "const_double_ptr"),
            ParamSpec("left_ab", "const_double_ptr"),
            ParamSpec("right_ab", "const_double_ptr"),
            ParamSpec("out", "double_ptr"),
        ),
        body=body,
        detail=True,
    )


def build_one_electron_mixed_recurrence_module(
    *, max_angular: int = 3
) -> RecurrenceModule:
    """Build the RecurrenceModule for host s/p/d/f mixed 4-field S/T/V jets."""
    r_dim = 2 * max_angular + 3  # 9 for max_angular=3 (max_boys_order = 8)
    coulomb_spec = CoulombRecurrence3D(
        max_boys_order=2 * max_angular + 2,
        table_size=r_dim,
    )
    fill_coulomb_fn, coulomb_diag = prove_inplace_reverse_schedule(coulomb_spec)

    # Fix powers param kind in eval_overlap_kinetic_mixed to const_unsigned_ptr too!
    st_fn = _build_eval_overlap_kinetic_mixed(max_angular)
    st_fn = RecurrenceFunc(
        name=st_fn.name,
        return_type=st_fn.return_type,
        params=tuple(
            ParamSpec(p.name, "const_unsigned_ptr") if p.name == "powers" else p
            for p in st_fn.params
        ),
        body=st_fn.body,
        detail=st_fn.detail,
    )

    return RecurrenceModule(
        name="one_electron_mixed_cpu",
        max_angular=max_angular,
        constants=(("kPi", _PI), ("kTwoPi", _TWO_PI)),
        int_tables=(),
        functions=(
            _build_fill_overlap_jet_1d(max_angular),
            _build_fill_hermite_jet_1d(max_angular),
            fill_coulomb_fn,
            st_fn,
            _build_eval_attraction_mixed(max_angular),
        ),
        pass_diagnostics={
            "max_angular": max_angular,
            "coulomb_schedule": coulomb_diag,
            "overlap_jet_shape": [max_angular + 1, max_angular + 3, 4],
            "hermite_jet_shape": [
                max_angular + 1,
                max_angular + 1,
                2 * max_angular + 1,
                4,
            ],
            "r_table_shape": [r_dim, r_dim, r_dim],
        },
    )
