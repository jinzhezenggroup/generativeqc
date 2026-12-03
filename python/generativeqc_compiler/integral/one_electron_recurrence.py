"""Declarative Recurrence IR builder for one-electron S/T/V values and gradients.

Constructs a backend-neutral ``RecurrenceModule`` directly from mathematical
specifications parameterized by ``max_angular`` (supporting s/p/d/f at
``max_angular=3`` and arbitrary higher shells such as g at ``max_angular=4``):

- Cartesian component power table derived from ``shell_spec.cartesian_components``.
- Obara--Saika 1D overlap recurrence ``S[a][b]`` and kinetic operator ``T[a][b]``.
- McMurchie--Davidson 1D Hermite recurrence ``E[a][b][t]``.
- 3D Coulomb recurrence ``R[0][t][u][v]`` lowered through
  ``prove_inplace_reverse_schedule``.
- Universal Gaussian center derivative rule
  ``d/dA_i f(a, b) = 2*alpha*f(a+1, b) - a*f(a-1, b)``.
- Nuclear attraction value and 6-component gradient contractions lowered
  through ``factor_shared_axis_contractions`` (automatically extracting the
  shared ``gz[t][u]`` partial contraction and dual-accumulator loops).
"""

from __future__ import annotations

import math

from .recurrence_ir import (
    AccumScalar,
    CallStmt,
    Contraction3DSpec,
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
    LocalStruct,
    ParamSpec,
    RecurrenceFunc,
    RecurrenceModule,
    RecurrenceStmt,
    ReturnScalar,
    ReturnStruct,
    StaticIntTable,
    SwitchBoysDispatch,
    TableFieldStore,
    TableLoad,
    TableSliceRef,
    TableStore,
    ValCall,
    ValConst,
    ValExpr,
    ValIdx,
    ValVar,
    factor_shared_axis_contractions,
    prove_inplace_reverse_schedule,
)
from .shell_spec import AXES, cartesian_components


def _component_power_rows(max_angular: int) -> tuple[tuple[int, int, int], ...]:
    """Derive the inverse Cartesian power table directly from CCA shell ordering."""
    rows: list[tuple[int, int, int]] = []
    for angular in range(max_angular + 1):
        for label in cartesian_components(angular):
            rows.append((label.count("x"), label.count("y"), label.count("z")))
    return tuple(rows)


def _build_overlap_1d_func(s_rows: int, s_cols: int) -> RecurrenceFunc:
    """Build the 1D Obara--Saika overlap recurrence S[a][b]."""
    a = IdxVar("a")
    b = IdxVar("b")
    max_a = IdxVar("max_a")
    max_b = IdxVar("max_b")
    pa = ValVar("pa")
    pb = ValVar("pb")
    inv_2p = ValVar("inv_2p")
    val = ValVar("val")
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
                TableStore("s", (a + 1, IdxConst(0)), val),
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
                        TableStore("s", (a, b + 1), val),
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
            ParamSpec("s", "table", (s_rows, s_cols)),
        ),
        body=body,
        detail=True,
    )


def _build_kinetic_1d_func(s_rows: int, s_cols: int) -> RecurrenceFunc:
    """Build the 1D kinetic-energy operator from the overlap table S[a][b]."""
    a = IdxVar("a")
    b = IdxVar("b")
    beta = ValVar("beta")
    base = beta * ValIdx(IdxConst(2) * b + 1) * TableLoad("s", (a, b)) - ValConst(
        2.0
    ) * beta * beta * TableLoad("s", (a, b + 2))
    lower = ValConst(-0.5) * ValIdx(b * (b - 1)) * TableLoad("s", (a, b - 2))
    return RecurrenceFunc(
        name="kinetic_1d",
        return_type="double",
        params=(
            ParamSpec("s", "const_table", (s_rows, s_cols)),
            ParamSpec("a", "unsigned"),
            ParamSpec("b", "unsigned"),
            ParamSpec("beta", "double"),
        ),
        body=(
            LocalScalar("val", base),
            IfStmt(b.ge(2), (AccumScalar("val", lower),)),
            ReturnScalar(ValVar("val")),
        ),
        detail=True,
    )


def _build_hermite_1d_func(e_rows: int, e_cols: int, e_depth: int) -> RecurrenceFunc:
    """Build the 1D McMurchie--Davidson Hermite expansion recurrence E[a][b][t]."""
    a = IdxVar("a")
    b = IdxVar("b")
    t = IdxVar("t")
    ab = IdxVar("ab")
    max_a = IdxVar("max_a")
    max_b = IdxVar("max_b")
    pa = ValVar("pa")
    pb = ValVar("pb")
    inv_2p = ValVar("inv_2p")
    val = ValVar("val")

    def step_terms(
        row: IdxExpr, col: IdxExpr, limit: IdxExpr, shift: ValExpr
    ) -> tuple[RecurrenceStmt, ...]:
        return (
            LocalScalar("val", ValConst(0.0)),
            IfStmt(
                t.gt(0),
                (AccumScalar("val", inv_2p * TableLoad("e", (row, col, t - 1))),),
            ),
            IfStmt(
                t.le(limit),
                (AccumScalar("val", shift * TableLoad("e", (row, col, t))),),
            ),
            IfStmt(
                (t + 1).le(limit),
                (
                    AccumScalar(
                        "val",
                        ValIdx(t + 1) * TableLoad("e", (row, col, t + 1)),
                    ),
                ),
            ),
        )

    body: tuple[RecurrenceStmt, ...] = (
        TableStore("e", (IdxConst(0), IdxConst(0), IdxConst(0)), ValConst(1.0)),
        ForLoop(
            "a",
            IdxConst(0),
            max_a,
            (
                ForLoop(
                    "t",
                    IdxConst(0),
                    a + 1,
                    (
                        *step_terms(a, IdxConst(0), a, pa),
                        TableStore("e", (a + 1, IdxConst(0), t), val),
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
                        LocalIdx("ab", a + b),
                        ForLoop(
                            "t",
                            IdxConst(0),
                            ab + 1,
                            (
                                *step_terms(a, b, ab, pb),
                                TableStore("e", (a, b + 1, t), val),
                            ),
                        ),
                    ),
                ),
            ),
            inclusive=False,
        ),
    )
    return RecurrenceFunc(
        name="fill_hermite_1d",
        return_type="void",
        params=(
            ParamSpec("max_a", "unsigned"),
            ParamSpec("max_b", "unsigned"),
            ParamSpec("pa", "double"),
            ParamSpec("pb", "double"),
            ParamSpec("inv_2p", "double"),
            ParamSpec("e", "table", (e_rows, e_cols, e_depth)),
        ),
        body=body,
        detail=True,
    )


def _build_overlap_kinetic_func(
    num_components: int, s_rows: int, s_cols: int
) -> RecurrenceFunc:
    """Build ``overlap_kinetic`` from 1D overlap and kinetic recurrence helpers."""
    first = IdxVar("first")
    second = IdxVar("second")
    a = [
        IdxArrayLoad("detail::kComponentPowers", (first, IdxConst(k))) for k in range(3)
    ]
    b = [
        IdxArrayLoad("detail::kComponentPowers", (second, IdxConst(k)))
        for k in range(3)
    ]
    stmts: list[RecurrenceStmt] = [
        IfStmt(
            first.ge(num_components).or_(second.ge(num_components)),
            (ReturnStruct("ST", (ValConst(math.nan), ValConst(math.nan))),),
        ),
        LocalScalar("inv_2p", ValConst(0.5) * ValVar("pair.inverse_p"), const=True),
        LocalArray("s", (3, s_rows, s_cols)),
    ]
    for axis_idx, axis in enumerate(AXES):
        stmts.append(
            CallStmt(
                "detail::fill_overlap_1d",
                (
                    a[axis_idx],
                    b[axis_idx] + 2,
                    ValVar(f"pair.pa_{axis}"),
                    ValVar(f"pair.pb_{axis}"),
                    ValVar("inv_2p"),
                    TableSliceRef("s", (IdxConst(axis_idx),)),
                ),
            )
        )
    o = [ValVar(f"o_{axis}") for axis in AXES]
    t = [ValVar(f"t_{axis}") for axis in AXES]
    for axis_idx, axis in enumerate(AXES):
        stmts.append(
            LocalScalar(
                f"o_{axis}",
                TableLoad("s", (IdxConst(axis_idx), a[axis_idx], b[axis_idx])),
                const=True,
            )
        )
        stmts.append(
            LocalScalar(
                f"t_{axis}",
                ValCall(
                    "detail::kinetic_1d",
                    (
                        TableSliceRef("s", (IdxConst(axis_idx),)),
                        a[axis_idx],
                        b[axis_idx],
                        ValVar("pair.beta"),
                    ),
                ),
                const=True,
            )
        )
    scale = ValVar("pair.overlap_scale")
    overlap_val = scale * o[0] * o[1] * o[2]
    kinetic_val = scale * (t[0] * o[1] * o[2] + o[0] * t[1] * o[2] + o[0] * o[1] * t[2])
    stmts.append(ReturnStruct("ST", (overlap_val, kinetic_val)))
    return RecurrenceFunc(
        name="overlap_kinetic",
        return_type="ST",
        params=(
            ParamSpec("pair", "const_pair"),
            ParamSpec("first", "unsigned"),
            ParamSpec("second", "unsigned"),
        ),
        body=tuple(stmts),
        detail=False,
    )


def _build_overlap_kinetic_gradient_func(
    num_components: int, s_rows: int, s_cols: int
) -> RecurrenceFunc:
    """Build ``overlap_kinetic_gradient`` via the Gaussian center derivative rule."""
    first = IdxVar("first")
    second = IdxVar("second")
    axis_v = IdxVar("axis")
    ai = IdxVar("ai")
    bi = IdxVar("bi")
    a = [
        IdxArrayLoad("detail::kComponentPowers", (first, IdxConst(k))) for k in range(3)
    ]
    b = [
        IdxArrayLoad("detail::kComponentPowers", (second, IdxConst(k)))
        for k in range(3)
    ]

    stmts: list[RecurrenceStmt] = [
        LocalStruct("GradientPair", "result"),
        IfStmt(
            first.ge(num_components).or_(second.ge(num_components)),
            (
                ForLoop(
                    "axis",
                    IdxConst(0),
                    IdxConst(3),
                    (
                        TableFieldStore("result.first", axis_v, ValConst(math.nan)),
                        TableFieldStore("result.second", axis_v, ValConst(math.nan)),
                    ),
                    inclusive=False,
                ),
                ReturnStruct("GradientPair", "result"),
            ),
        ),
        LocalScalar("inv_2p", ValConst(0.5) * ValVar("pair.inverse_p"), const=True),
        LocalArray("s", (3, s_rows, s_cols)),
    ]
    for axis_idx, axis in enumerate(AXES):
        stmts.append(
            CallStmt(
                "detail::fill_overlap_1d",
                (
                    a[axis_idx] + 1,
                    b[axis_idx] + 2,
                    ValVar(f"pair.pa_{axis}"),
                    ValVar(f"pair.pb_{axis}"),
                    ValVar("inv_2p"),
                    TableSliceRef("s", (IdxConst(axis_idx),)),
                ),
            )
        )

    stmts.extend(
        (
            LocalArray("o", (3,)),
            LocalArray("t", (3,)),
            LocalArray("do_da", (3,)),
            LocalArray("dt_da", (3,)),
            LocalScalar("two_alpha", ValConst(2.0) * ValVar("pair.alpha"), const=True),
            ForLoop(
                "axis",
                IdxConst(0),
                IdxConst(3),
                (
                    LocalIdx(
                        "ai", IdxArrayLoad("detail::kComponentPowers", (first, axis_v))
                    ),
                    LocalIdx(
                        "bi", IdxArrayLoad("detail::kComponentPowers", (second, axis_v))
                    ),
                    TableStore("o", (axis_v,), TableLoad("s", (axis_v, ai, bi))),
                    TableStore(
                        "t",
                        (axis_v,),
                        ValCall(
                            "detail::kinetic_1d",
                            (
                                TableSliceRef("s", (axis_v,)),
                                ai,
                                bi,
                                ValVar("pair.beta"),
                            ),
                        ),
                    ),
                    LocalScalar(
                        "do_val",
                        ValVar("two_alpha") * TableLoad("s", (axis_v, ai + 1, bi)),
                    ),
                    LocalScalar(
                        "dt_val",
                        ValVar("two_alpha")
                        * ValCall(
                            "detail::kinetic_1d",
                            (
                                TableSliceRef("s", (axis_v,)),
                                ai + 1,
                                bi,
                                ValVar("pair.beta"),
                            ),
                        ),
                    ),
                    IfStmt(
                        ai.gt(0),
                        (
                            AccumScalar(
                                "do_val",
                                -ValIdx(ai) * TableLoad("s", (axis_v, ai - 1, bi)),
                            ),
                            AccumScalar(
                                "dt_val",
                                -ValIdx(ai)
                                * ValCall(
                                    "detail::kinetic_1d",
                                    (
                                        TableSliceRef("s", (axis_v,)),
                                        ai - 1,
                                        bi,
                                        ValVar("pair.beta"),
                                    ),
                                ),
                            ),
                        ),
                    ),
                    TableStore("do_da", (axis_v,), ValVar("do_val")),
                    TableStore("dt_da", (axis_v,), ValVar("dt_val")),
                ),
                inclusive=False,
            ),
        )
    )

    scale = ValVar("pair.overlap_scale")
    o = [TableLoad("o", (IdxConst(k),)) for k in range(3)]
    t = [TableLoad("t", (IdxConst(k),)) for k in range(3)]
    do = [TableLoad("do_da", (IdxConst(k),)) for k in range(3)]
    dt = [TableLoad("dt_da", (IdxConst(k),)) for k in range(3)]
    # Product rule over the three Cartesian axes.
    for axis_idx in range(3):
        o_factors = [do[k] if k == axis_idx else o[k] for k in range(3)]
        stmts.append(
            TableFieldStore(
                "result.first",
                IdxConst(axis_idx),
                scale * o_factors[0] * o_factors[1] * o_factors[2],
            )
        )
        t_terms: list[ValExpr] = []
        for k_axis in range(3):
            factors: list[ValExpr] = []
            for j in range(3):
                if j == k_axis and j == axis_idx:
                    factors.append(dt[j])
                elif j == k_axis:
                    factors.append(t[j])
                elif j == axis_idx:
                    factors.append(do[j])
                else:
                    factors.append(o[j])
            t_terms.append(factors[0] * factors[1] * factors[2])
        stmts.append(
            TableFieldStore(
                "result.second",
                IdxConst(axis_idx),
                scale * (t_terms[0] + t_terms[1] + t_terms[2]),
            )
        )
    stmts.append(ReturnStruct("GradientPair", "result"))
    return RecurrenceFunc(
        name="overlap_kinetic_gradient",
        return_type="GradientPair",
        params=(
            ParamSpec("pair", "const_pair"),
            ParamSpec("first", "unsigned"),
            ParamSpec("second", "unsigned"),
        ),
        body=tuple(stmts),
        detail=False,
    )


def _build_attraction_func(
    num_components: int, e_rows: int, e_cols: int, e_depth: int, r_size: int
) -> tuple[RecurrenceFunc, dict[str, object]]:
    """Build ``attraction`` using Hermite 1D + in-place Coulomb 3D + contraction pass."""
    first = IdxVar("first")
    second = IdxVar("second")
    a = [
        IdxArrayLoad("detail::kComponentPowers", (first, IdxConst(k))) for k in range(3)
    ]
    b = [
        IdxArrayLoad("detail::kComponentPowers", (second, IdxConst(k)))
        for k in range(3)
    ]
    mt, mu, mv = IdxVar("mt"), IdxVar("mu"), IdxVar("mv")

    contract_stmts, contract_diag = factor_shared_axis_contractions(
        (
            Contraction3DSpec(
                output_var="sum",
                x_table="e",
                x_prefix=(IdxConst(0), a[0], b[0]),
                x_max=mt,
                y_table="e",
                y_prefix=(IdxConst(1), a[1], b[1]),
                y_max=mu,
                z_table="e",
                z_prefix=(IdxConst(2), a[2], b[2]),
                z_max=mv,
            ),
        ),
        table_size=r_size,
    )

    stmts: list[RecurrenceStmt] = [
        IfStmt(
            first.ge(num_components).or_(second.ge(num_components)),
            (ReturnScalar(ValConst(math.nan)),),
        ),
        LocalScalar("inv_2p", ValConst(0.5) * ValVar("pair.inverse_p"), const=True),
        LocalArray("e", (3, e_rows, e_cols, e_depth)),
    ]
    for axis_idx, axis in enumerate(AXES):
        stmts.append(
            CallStmt(
                "detail::fill_hermite_1d",
                (
                    a[axis_idx],
                    b[axis_idx],
                    ValVar(f"pair.pa_{axis}"),
                    ValVar(f"pair.pb_{axis}"),
                    ValVar("inv_2p"),
                    TableSliceRef("e", (IdxConst(axis_idx),)),
                ),
            )
        )
    # Subtract absolute centers before adding relative product shift (preserves
    # translation precision on large molecular coordinates, matching one_electron_values.py).
    stmts.extend(
        (
            LocalIdx("mt", a[0] + b[0]),
            LocalIdx("mu", a[1] + b[1]),
            LocalIdx("mv", a[2] + b[2]),
            LocalArray("r0", (r_size, r_size, r_size)),
            CallStmt(
                "detail::fill_coulomb_r0",
                (
                    mt,
                    mu,
                    mv,
                    mt + mu + mv,
                    ValVar("pair.p"),
                    (ValVar("pair.a_x") + ValVar("pair.pa_x")) - ValVar("c_x"),
                    (ValVar("pair.a_y") + ValVar("pair.pa_y")) - ValVar("c_y"),
                    (ValVar("pair.a_z") + ValVar("pair.pa_z")) - ValVar("c_z"),
                    TableSliceRef("r0"),
                ),
            ),
            *contract_stmts,
            LocalScalar(
                "prefactor",
                -(ValVar("detail::kTwoPi") * ValVar("pair.inverse_p"))
                * ValVar("pair.decay"),
                const=True,
            ),
            ReturnScalar(ValVar("prefactor") * ValVar("sum")),
        )
    )
    func = RecurrenceFunc(
        name="attraction",
        return_type="double",
        params=(
            ParamSpec("pair", "const_pair"),
            ParamSpec("first", "unsigned"),
            ParamSpec("second", "unsigned"),
            ParamSpec("c_x", "double"),
            ParamSpec("c_y", "double"),
            ParamSpec("c_z", "double"),
        ),
        body=tuple(stmts),
        detail=False,
    )
    return func, contract_diag


def _build_attraction_gradient_func(
    num_components: int, e_rows: int, e_cols: int, e_depth: int, r_size: int
) -> tuple[RecurrenceFunc, dict[str, object]]:
    """Build ``attraction_gradient`` via Gaussian derivatives + shared-axis contraction pass."""
    first = IdxVar("first")
    second = IdxVar("second")
    axis_v = IdxVar("axis")
    ai = IdxVar("ai")
    bi = IdxVar("bi")
    ab = IdxVar("ab")
    t = IdxVar("t")
    a = [
        IdxArrayLoad("detail::kComponentPowers", (first, IdxConst(k))) for k in range(3)
    ]
    b = [
        IdxArrayLoad("detail::kComponentPowers", (second, IdxConst(k)))
        for k in range(3)
    ]
    mt, mu, mv = IdxVar("mt"), IdxVar("mu"), IdxVar("mv")

    # Declare all 6 gradient contractions purely mathematically; the compiler's
    # factor_shared_axis_contractions pass automatically discovers the shared
    # z-contraction gz[t][u] across x/y and fuses the dual-accumulator loops.
    grad_contractions = (
        Contraction3DSpec(
            "fax",
            "dea",
            (IdxConst(0),),
            mt + 1,
            "e",
            (IdxConst(1), a[1], b[1]),
            mu,
            "e",
            (IdxConst(2), a[2], b[2]),
            mv,
        ),
        Contraction3DSpec(
            "fbx",
            "deb",
            (IdxConst(0),),
            mt + 1,
            "e",
            (IdxConst(1), a[1], b[1]),
            mu,
            "e",
            (IdxConst(2), a[2], b[2]),
            mv,
        ),
        Contraction3DSpec(
            "fay",
            "e",
            (IdxConst(0), a[0], b[0]),
            mt,
            "dea",
            (IdxConst(1),),
            mu + 1,
            "e",
            (IdxConst(2), a[2], b[2]),
            mv,
        ),
        Contraction3DSpec(
            "fby",
            "e",
            (IdxConst(0), a[0], b[0]),
            mt,
            "deb",
            (IdxConst(1),),
            mu + 1,
            "e",
            (IdxConst(2), a[2], b[2]),
            mv,
        ),
        Contraction3DSpec(
            "faz",
            "e",
            (IdxConst(0), a[0], b[0]),
            mt,
            "e",
            (IdxConst(1), a[1], b[1]),
            mu,
            "dea",
            (IdxConst(2),),
            mv + 1,
        ),
        Contraction3DSpec(
            "fbz",
            "e",
            (IdxConst(0), a[0], b[0]),
            mt,
            "e",
            (IdxConst(1), a[1], b[1]),
            mu,
            "deb",
            (IdxConst(2),),
            mv + 1,
        ),
    )
    contract_stmts, contract_diag = factor_shared_axis_contractions(
        grad_contractions, table_size=r_size, shared_z_table_name="gz"
    )

    stmts: list[RecurrenceStmt] = [
        LocalStruct("GradientPair", "result"),
        IfStmt(
            first.ge(num_components).or_(second.ge(num_components)),
            (
                ForLoop(
                    "axis",
                    IdxConst(0),
                    IdxConst(3),
                    (
                        TableFieldStore("result.first", axis_v, ValConst(math.nan)),
                        TableFieldStore("result.second", axis_v, ValConst(math.nan)),
                    ),
                    inclusive=False,
                ),
                ReturnStruct("GradientPair", "result"),
            ),
        ),
        LocalScalar("inv_2p", ValConst(0.5) * ValVar("pair.inverse_p"), const=True),
        LocalArray("e", (3, e_rows, e_cols, e_depth)),
    ]
    for axis_idx, axis in enumerate(AXES):
        stmts.append(
            CallStmt(
                "detail::fill_hermite_1d",
                (
                    a[axis_idx] + 1,
                    b[axis_idx] + 1,
                    ValVar(f"pair.pa_{axis}"),
                    ValVar(f"pair.pb_{axis}"),
                    ValVar("inv_2p"),
                    TableSliceRef("e", (IdxConst(axis_idx),)),
                ),
            )
        )
    stmts.extend(
        (
            LocalIdx("mt", a[0] + b[0]),
            LocalIdx("mu", a[1] + b[1]),
            LocalIdx("mv", a[2] + b[2]),
            LocalArray("r0", (r_size, r_size, r_size)),
            CallStmt(
                "detail::fill_coulomb_r0",
                (
                    mt + 1,
                    mu + 1,
                    mv + 1,
                    mt + mu + mv + 1,
                    ValVar("pair.p"),
                    (ValVar("pair.a_x") + ValVar("pair.pa_x")) - ValVar("c_x"),
                    (ValVar("pair.a_y") + ValVar("pair.pa_y")) - ValVar("c_y"),
                    (ValVar("pair.a_z") + ValVar("pair.pa_z")) - ValVar("c_z"),
                    TableSliceRef("r0"),
                ),
            ),
            LocalArray("dea", (3, r_size)),
            LocalArray("deb", (3, r_size)),
            LocalScalar("two_alpha", ValConst(2.0) * ValVar("pair.alpha"), const=True),
            LocalScalar("two_beta", ValConst(2.0) * ValVar("pair.beta"), const=True),
            ForLoop(
                "axis",
                IdxConst(0),
                IdxConst(3),
                (
                    LocalIdx(
                        "ai", IdxArrayLoad("detail::kComponentPowers", (first, axis_v))
                    ),
                    LocalIdx(
                        "bi", IdxArrayLoad("detail::kComponentPowers", (second, axis_v))
                    ),
                    LocalIdx("ab", ai + bi),
                    ForLoop(
                        "t",
                        IdxConst(0),
                        ab + 1,
                        (
                            LocalScalar(
                                "va",
                                ValVar("two_alpha")
                                * TableLoad("e", (axis_v, ai + 1, bi, t)),
                            ),
                            IfStmt(
                                ai.gt(0).and_(t.le(ab - 1)),
                                (
                                    AccumScalar(
                                        "va",
                                        -ValIdx(ai)
                                        * TableLoad("e", (axis_v, ai - 1, bi, t)),
                                    ),
                                ),
                            ),
                            TableStore("dea", (axis_v, t), ValVar("va")),
                            LocalScalar(
                                "vb",
                                ValVar("two_beta")
                                * TableLoad("e", (axis_v, ai, bi + 1, t)),
                            ),
                            IfStmt(
                                bi.gt(0).and_(t.le(ab - 1)),
                                (
                                    AccumScalar(
                                        "vb",
                                        -ValIdx(bi)
                                        * TableLoad("e", (axis_v, ai, bi - 1, t)),
                                    ),
                                ),
                            ),
                            TableStore("deb", (axis_v, t), ValVar("vb")),
                        ),
                    ),
                ),
                inclusive=False,
            ),
            *contract_stmts,
            LocalScalar(
                "prefactor",
                -(ValVar("detail::kTwoPi") * ValVar("pair.inverse_p"))
                * ValVar("pair.decay"),
                const=True,
            ),
            TableFieldStore(
                "result.first", IdxConst(0), ValVar("prefactor") * ValVar("fax")
            ),
            TableFieldStore(
                "result.second", IdxConst(0), ValVar("prefactor") * ValVar("fbx")
            ),
            TableFieldStore(
                "result.first", IdxConst(1), ValVar("prefactor") * ValVar("fay")
            ),
            TableFieldStore(
                "result.second", IdxConst(1), ValVar("prefactor") * ValVar("fby")
            ),
            TableFieldStore(
                "result.first", IdxConst(2), ValVar("prefactor") * ValVar("faz")
            ),
            TableFieldStore(
                "result.second", IdxConst(2), ValVar("prefactor") * ValVar("fbz")
            ),
            ReturnStruct("GradientPair", "result"),
        )
    )
    func = RecurrenceFunc(
        name="attraction_gradient",
        return_type="GradientPair",
        params=(
            ParamSpec("pair", "const_pair"),
            ParamSpec("first", "unsigned"),
            ParamSpec("second", "unsigned"),
            ParamSpec("c_x", "double"),
            ParamSpec("c_y", "double"),
            ParamSpec("c_z", "double"),
        ),
        body=tuple(stmts),
        detail=False,
    )
    return func, contract_diag


def build_one_electron_recurrence_module(*, max_angular: int = 3) -> RecurrenceModule:
    """Build the complete S/T/V value + gradient RecurrenceModule for ``0..max_angular``.

    Table bounds are derived symbolically from ``max_angular``:
      - ``s_rows = max_angular + 2`` (bra raising by +1 for derivatives)
      - ``s_cols = max_angular + 3`` (ket raising by +2 for kinetic energy)
      - ``e_rows = e_cols = max_angular + 2`` (bra/ket raising by +1 for derivatives)
      - ``e_depth = 2 * max_angular + 3`` (max Hermite order ``(L+1) + (L+1)``)
      - ``max_boys_order = 2 * max_angular + 1``
      - ``r_size = max_boys_order + 1``
    """
    if isinstance(max_angular, bool) or type(max_angular) is not int or max_angular < 0:
        raise ValueError("max_angular must be a non-negative integer")

    power_rows = _component_power_rows(max_angular)
    num_components = len(power_rows)
    s_rows = max_angular + 2
    s_cols = max_angular + 3
    e_rows = max_angular + 2
    e_cols = max_angular + 2
    e_depth = 2 * max_angular + 3
    max_boys_order = 2 * max_angular + 1
    r_size = max_boys_order + 1

    boys_dispatch = RecurrenceFunc(
        name="boys_values_order",
        return_type="void",
        params=(
            ParamSpec("order", "unsigned"),
            ParamSpec("argument", "double"),
            ParamSpec("values", "double_ptr"),
        ),
        body=(SwitchBoysDispatch("order", "argument", "values", max_boys_order),),
        detail=True,
    )

    coulomb_func, coulomb_diag = prove_inplace_reverse_schedule(
        CoulombRecurrence3D(table_size=r_size, max_boys_order=max_boys_order)
    )
    attraction_func, attraction_diag = _build_attraction_func(
        num_components, e_rows, e_cols, e_depth, r_size
    )
    attraction_grad_func, grad_diag = _build_attraction_gradient_func(
        num_components, e_rows, e_cols, e_depth, r_size
    )

    return RecurrenceModule(
        name="one_electron_stv",
        max_angular=max_angular,
        constants=(("kTwoPi", 2.0 * math.pi),),
        int_tables=(StaticIntTable("kComponentPowers", power_rows),),
        functions=(
            _build_overlap_1d_func(s_rows, s_cols),
            _build_kinetic_1d_func(s_rows, s_cols),
            _build_hermite_1d_func(e_rows, e_cols, e_depth),
            boys_dispatch,
            coulomb_func,
            _build_overlap_kinetic_func(num_components, s_rows, s_cols),
            _build_overlap_kinetic_gradient_func(num_components, s_rows, s_cols),
            attraction_func,
            attraction_grad_func,
        ),
        pass_diagnostics={
            "num_components": num_components,
            "s_table_shape": [s_rows, s_cols],
            "e_table_shape": [e_rows, e_cols, e_depth],
            "r_table_shape": [r_size, r_size, r_size],
            "max_boys_order": max_boys_order,
            "coulomb_inplace": coulomb_diag,
            "attraction_contraction": attraction_diag,
            "attraction_gradient_contraction": grad_diag,
        },
    )
