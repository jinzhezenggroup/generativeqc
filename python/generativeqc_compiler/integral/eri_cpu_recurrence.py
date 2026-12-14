"""Declarative Recurrence IR builder for value-only CPU s/p/d 4-center ERIs.

Replaces the 116,000-line (4.84 MB) unrolled scalar DAG in ``generated_eri_cpu.hpp``
with compact, high-throughput Recurrence IR lowering via ``recurrence_cpp.py``:

1. ``fill_coulomb_order_0..8`` / ``fill_coulomb_prefix``: compiler-unrolled
   WAR-free in-place descending Coulomb updates writing directly into the
   caller's graded ``CoulombValues::values[165]`` prefix (zero 3D scratch,
   zero copy loop, trailing sentinel slots untouched).
2. ``fill_coulomb_r0_from_boys`` & ``eval_eri_local``: compact loop-based
   component-local fallback derived from
   ``prove_inplace_reverse_schedule(CoulombRecurrence3D(max_boys_order=8, table_size=9), external_boys=True)``
   (eliminates the 67,683-line unrolled local-Coulomb duplication).
3. ``eval_eri_shared_order_0..8``: compiler-derived separable 1D-Hermite +
   nested 3D contraction for all 313 symmetry representatives grouped by total
   angular momentum ``0..8``. Uses ``difference_sign^{t+u+v} = s^t s^u s^v``
   sign absorption, direct compile-time ``coulomb_order[CONST]`` indices (zero
   extra LUTs, zero dynamic loops, zero stack arrays), and O(1) ``switch``
   dispatch—matching or beating the unrolled DAG at ~15x smaller size and
   ~3-6x faster compilation.
"""

from __future__ import annotations

from .recurrence_ir import (
    AccumScalar,
    CallStmt,
    CoulombRecurrence3D,
    ForLoop,
    IdxArrayLoad,
    IdxConst,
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
    SwitchStmt,
    TableLoad,
    TableSliceRef,
    TableStore,
    ValConst,
    ValExpr,
    ValVar,
    prove_inplace_reverse_schedule,
)
from .shell_spec import AXES


def _emit_hermite_1d_step_stmts(
    prev_vars: list[str],
    shift: ValExpr,
    inv_2p: ValExpr,
    prefix: str,
) -> tuple[list[RecurrenceStmt], list[str]]:
    """Apply one McMurchie--Davidson 1D Hermite step into named SSA scalars."""
    stmts: list[RecurrenceStmt] = []
    next_vars: list[str] = []
    n_prev = len(prev_vars)
    for t in range(n_prev + 1):
        terms: list[ValExpr] = []
        if t > 0:
            terms.append(inv_2p * ValVar(prev_vars[t - 1]))
        if t < n_prev:
            terms.append(shift * ValVar(prev_vars[t]))
        if t + 1 < n_prev:
            coeff = float(t + 1)
            term = (
                ValVar(prev_vars[t + 1])
                if t + 1 == 1
                else ValConst(coeff) * ValVar(prev_vars[t + 1])
            )
            terms.append(term)
        expr = terms[0]
        for extra in terms[1:]:
            expr = expr + extra
        name = f"{prefix}_{t}"
        stmts.append(LocalScalar(name, expr, const=True))
        next_vars.append(name)
    return stmts, next_vars


def _emit_hermite_1d_scalars(
    a: int,
    b: int,
    pa: ValExpr,
    pb: ValExpr,
    inv_2p: ValExpr,
    prefix: str,
) -> tuple[list[RecurrenceStmt], list[ValExpr]]:
    """Return statements and ValExprs for 1D Hermite row E(a, b, 0..a+b)."""
    if a == 0 and b == 0:
        return [], [ValConst(1.0)]
    if a == 1 and b == 0:
        return [], [pa, inv_2p]
    if a == 0 and b == 1:
        return [], [pb, inv_2p]
    stmts: list[RecurrenceStmt] = [
        LocalScalar(f"{prefix}0_0", ValConst(1.0), const=True)
    ]
    cur = [f"{prefix}0_0"]
    step_id = 0
    for _ in range(a):
        step_id += 1
        step_stmts, cur = _emit_hermite_1d_step_stmts(
            cur, pa, inv_2p, f"{prefix}{step_id}"
        )
        stmts.extend(step_stmts)
    for _ in range(b):
        step_id += 1
        step_stmts, cur = _emit_hermite_1d_step_stmts(
            cur, pb, inv_2p, f"{prefix}{step_id}"
        )
        stmts.extend(step_stmts)
    return stmts, [ValVar(v) for v in cur]


def _build_fill_hermite_1d_closed(max_angular: int) -> RecurrenceFunc:
    """Switch-dispatched loop-free 1D Hermite row for the local fallback path."""
    a_p = IdxVar("a_p")
    b_p = IdxVar("b_p")
    pa = ValVar("pa")
    pb = ValVar("pb")
    inv_2p = ValVar("inv_2p")
    stride = max_angular + 1

    cases: list[tuple[int, tuple[RecurrenceStmt, ...]]] = []
    for a in range(max_angular + 1):
        for b in range(max_angular + 1):
            stmts, vals = _emit_hermite_1d_scalars(a, b, pa, pb, inv_2p, "e")
            for t, expr in enumerate(vals):
                stmts.append(TableStore("out", (IdxConst(t),), expr))
            cases.append((a * stride + b, tuple(stmts)))

    return RecurrenceFunc(
        name="fill_hermite_1d_closed",
        return_type="void",
        params=(
            ParamSpec("a_p", "unsigned"),
            ParamSpec("b_p", "unsigned"),
            ParamSpec("pa", "double"),
            ParamSpec("pb", "double"),
            ParamSpec("inv_2p", "double"),
            ParamSpec("out", "double_ptr"),
        ),
        body=(SwitchStmt(a_p * stride + b_p, tuple(cases)),),
        detail=True,
    )


def _build_axis_hermite_conv_local(max_angular: int) -> RecurrenceFunc:
    """1D Hermite convolution for the component-local fallback path."""
    t_dim = 2 * max_angular + 1
    a_p = IdxVar("a_p")
    b_p = IdxVar("b_p")
    c_p = IdxVar("c_p")
    d_p = IdxVar("d_p")
    ab_max = IdxVar("ab_max")
    cd_max = IdxVar("cd_max")
    t = IdxVar("t")
    tp = IdxVar("tp")
    k = IdxVar("k")

    body: tuple[RecurrenceStmt, ...] = (
        # Zero-init tiny 1D Hermite rows (<= 2*L+1 doubles) so GCC never sees
        # an uninitialized fallback path from switch-dispatched fill_hermite_1d_closed,
        # without forcing zero-initialization on hot 3D recurrence scratch like r0[9][9][9].
        LocalArray("e_ab", (t_dim,), zero_init=True),
        LocalArray("e_cd", (t_dim,), zero_init=True),
        CallStmt(
            "fill_hermite_1d_closed",
            (
                a_p,
                b_p,
                ValVar("pa"),
                ValVar("pb"),
                ValVar("inv_2p"),
                TableSliceRef("e_ab"),
            ),
        ),
        CallStmt(
            "fill_hermite_1d_closed",
            (
                c_p,
                d_p,
                ValVar("qc"),
                ValVar("qd"),
                ValVar("inv_2q"),
                TableSliceRef("e_cd"),
            ),
        ),
        LocalIdx("ab_max", a_p + b_p),
        LocalIdx("cd_max", c_p + d_p),
        ForLoop(
            "k",
            IdxConst(0),
            ab_max + cd_max,
            (TableStore("h", (k,), ValConst(0.0)),),
        ),
        ForLoop(
            "t",
            IdxConst(0),
            ab_max,
            (
                LocalScalar("eab", TableLoad("e_ab", (t,)), const=True),
                ForLoop(
                    "tp",
                    IdxConst(0),
                    cd_max,
                    (
                        LocalScalar("ecd", TableLoad("e_cd", (tp,)), const=True),
                        IfStmt(
                            (tp % 2).eq(0),
                            (
                                TableStore(
                                    "h",
                                    (t + tp,),
                                    TableLoad("h", (t + tp,))
                                    + ValVar("eab") * ValVar("ecd"),
                                ),
                            ),
                            (
                                TableStore(
                                    "h",
                                    (t + tp,),
                                    TableLoad("h", (t + tp,))
                                    - ValVar("eab") * ValVar("ecd"),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    return RecurrenceFunc(
        name="build_axis_hermite_conv_local",
        return_type="void",
        params=(
            ParamSpec("a_p", "unsigned"),
            ParamSpec("b_p", "unsigned"),
            ParamSpec("c_p", "unsigned"),
            ParamSpec("d_p", "unsigned"),
            ParamSpec("pa", "double"),
            ParamSpec("pb", "double"),
            ParamSpec("inv_2p", "double"),
            ParamSpec("qc", "double"),
            ParamSpec("qd", "double"),
            ParamSpec("inv_2q", "double"),
            ParamSpec("h", "double_ptr"),
        ),
        body=body,
        detail=True,
    )


def _build_fill_coulomb_from_boys(
    max_order: int,
) -> tuple[RecurrenceFunc, dict[str, object]]:
    """Derive in-place Coulomb R[0][t][u][v] from caller-supplied Boys array."""
    n_slots = max_order + 1
    spec = CoulombRecurrence3D(max_boys_order=max_order, table_size=n_slots)
    return prove_inplace_reverse_schedule(
        spec, external_boys=True, name="fill_coulomb_r0_from_boys"
    )


def _build_unrolled_coulomb_order_func(
    order: int, idx_map: dict[tuple[int, int, int], int]
) -> RecurrenceFunc:
    """Compile-time unrolled SSA Coulomb R^0 writing each out[0..prefix-1] once.

    Keeps all intermediate ``n > 0`` levels in SSA scalar locals (zero memory
    reloads, zero pointer-aliasing hazards) and emits exactly one store per
    graded output at ``n == 0``.
    """
    rho = ValVar("rho")
    dx = ValVar("dx")
    dy = ValVar("dy")
    dz = ValVar("dz")

    stmts: list[RecurrenceStmt] = []
    if order == 0:
        stmts.append(
            TableStore("out", (IdxConst(0),), TableLoad("boys", (IdxConst(0),)))
        )
    else:
        for k in range(order + 1):
            stmts.append(
                LocalScalar(f"b{k}", TableLoad("boys", (IdxConst(k),)), const=True)
            )
        stmts.append(LocalScalar("s1", ValConst(-2.0) * rho, const=True))
        for k in range(2, order + 1):
            stmts.append(
                LocalScalar(f"s{k}", ValVar(f"s{k - 1}") * ValVar("s1"), const=True)
            )
        # Track current level's SSA variable names per (t, u, v).
        prev: dict[tuple[int, int, int], ValExpr] = {
            (0, 0, 0): ValVar(f"s{order}") * ValVar(f"b{order}")
        }
        stmts.append(LocalScalar(f"r{order}_0", prev[(0, 0, 0)], const=True))
        prev[(0, 0, 0)] = ValVar(f"r{order}_0")

        for n in range(order - 1, -1, -1):
            max_d = order - n
            cur: dict[tuple[int, int, int], ValExpr] = {}

            def _emit_slot(
                t_i: int,
                u_i: int,
                v_i: int,
                expr: ValExpr,
                *,
                level: int = n,
                dest: dict[tuple[int, int, int], ValExpr] = cur,
            ) -> None:
                c_idx = idx_map[(t_i, u_i, v_i)]
                if level == 0:
                    stmts.append(TableStore("out", (IdxConst(c_idx),), expr))
                else:
                    vname = f"r{level}_{c_idx}"
                    stmts.append(LocalScalar(vname, expr, const=True))
                    dest[(t_i, u_i, v_i)] = ValVar(vname)

            base_val = ValVar("b0") if n == 0 else ValVar(f"s{n}") * ValVar(f"b{n}")
            _emit_slot(0, 0, 0, base_val)

            for t in range(1, max_d + 1):
                tm1 = float(t - 1)
                for u in range(max_d - t + 1):
                    for v in range(max_d - t - u + 1):
                        expr = dx * prev[(t - 1, u, v)]
                        if t >= 2:
                            t2 = (
                                prev[(t - 2, u, v)]
                                if t == 2
                                else ValConst(tm1) * prev[(t - 2, u, v)]
                            )
                            expr = expr + t2
                        _emit_slot(t, u, v, expr)
            for u in range(1, max_d + 1):
                um1 = float(u - 1)
                for v in range(max_d - u + 1):
                    expr = dy * prev[(0, u - 1, v)]
                    if u >= 2:
                        u2 = (
                            prev[(0, u - 2, v)]
                            if u == 2
                            else ValConst(um1) * prev[(0, u - 2, v)]
                        )
                        expr = expr + u2
                    _emit_slot(0, u, v, expr)
            for v in range(1, max_d + 1):
                vm1 = float(v - 1)
                expr = dz * prev[(0, 0, v - 1)]
                if v >= 2:
                    v2 = (
                        prev[(0, 0, v - 2)]
                        if v == 2
                        else ValConst(vm1) * prev[(0, 0, v - 2)]
                    )
                    expr = expr + v2
                _emit_slot(0, 0, v, expr)
            prev = cur

    return RecurrenceFunc(
        name=f"fill_coulomb_order_{order}",
        return_type="void",
        params=(
            ParamSpec("rho", "double"),
            ParamSpec("dx", "double"),
            ParamSpec("dy", "double"),
            ParamSpec("dz", "double"),
            ParamSpec("boys", "const_double_ptr"),
            ParamSpec("out", "double_ptr"),
        ),
        body=tuple(stmts),
        detail=True,
    )


def _build_fill_coulomb_prefix(max_order: int) -> RecurrenceFunc:
    """Switch-dispatch exact graded Coulomb prefix 0..order_prefix[max_order]-1."""
    max_ord = IdxVar("max_order")
    cases: list[tuple[int, tuple[RecurrenceStmt, ...]]] = [
        (0, (TableStore("out", (IdxConst(0),), TableLoad("boys", (IdxConst(0),))),))
    ]
    for k in range(1, max_order + 1):
        cases.append(
            (
                k,
                (
                    CallStmt(
                        f"fill_coulomb_order_{k}",
                        (
                            ValVar("rho"),
                            ValVar("dx"),
                            ValVar("dy"),
                            ValVar("dz"),
                            ValVar("boys"),
                            ValVar("out"),
                        ),
                    ),
                ),
            )
        )
    return RecurrenceFunc(
        name="fill_coulomb_prefix",
        return_type="void",
        params=(
            ParamSpec("max_order", "unsigned"),
            ParamSpec("rho", "double"),
            ParamSpec("dx", "double"),
            ParamSpec("dy", "double"),
            ParamSpec("dz", "double"),
            ParamSpec("boys", "const_double_ptr"),
            ParamSpec("out", "double_ptr"),
        ),
        body=(SwitchStmt(max_ord, tuple(cases)),),
        detail=True,
    )


def _build_factorized_shared_case(
    powers_3axes: tuple[tuple[int, int, int, int], ...],
    idx_map: dict[tuple[int, int, int], int],
) -> tuple[RecurrenceStmt, ...]:
    """Emit a loop-free separable 1D-Hermite + 3D contraction for one representative.

    Reads ``coulomb_vals[coulomb_order[CONST]]`` directly with compile-time
    graded Coulomb indices and folds ``difference_sign^{t+u+v} = s^t s^u s^v``
    into the 1D axis weights so the 3D sum has zero branches and zero loops.
    """
    inv_2p = ValVar("inv_2p")
    inv_2q = ValVar("inv_2q")
    diff_sign = ValVar("diff_sign")

    stmts: list[RecurrenceStmt] = []
    axis_vars: list[list[ValExpr]] = []
    for ax_idx, (ap, bp, cp, dp) in enumerate(powers_3axes):
        ab = ap + bp
        cd = cp + dp
        if ab == 0 and cd == 0:
            axis_vars.append([ValConst(1.0)])
            continue
        pa_ax = TableLoad("pa_phys", (IdxArrayLoad("axis_order", (IdxConst(ax_idx),)),))
        pb_ax = TableLoad("pb_phys", (IdxArrayLoad("axis_order", (IdxConst(ax_idx),)),))
        qc_ax = TableLoad("qc_phys", (IdxArrayLoad("axis_order", (IdxConst(ax_idx),)),))
        qd_ax = TableLoad("qd_phys", (IdxArrayLoad("axis_order", (IdxConst(ax_idx),)),))
        ab_stmts, e_ab = _emit_hermite_1d_scalars(
            ap, bp, pa_ax, pb_ax, inv_2p, f"a{ax_idx}_"
        )
        cd_stmts, e_cd = _emit_hermite_1d_scalars(
            cp, dp, qc_ax, qd_ax, inv_2q, f"c{ax_idx}_"
        )
        stmts.extend(ab_stmts)
        stmts.extend(cd_stmts)
        e_cd_signed = [(-val if tp % 2 == 1 else val) for tp, val in enumerate(e_cd)]
        h_exprs: list[ValExpr] = []
        for total_k in range(ab + cd + 1):
            t_lo = max(0, total_k - cd)
            t_hi = min(ab, total_k)
            terms = []
            for t_i in range(t_lo, t_hi + 1):
                lhs = e_ab[t_i]
                rhs = e_cd_signed[total_k - t_i]
                if isinstance(lhs, ValConst) and lhs.value == 1.0:
                    terms.append(rhs)
                elif isinstance(rhs, ValConst) and rhs.value == 1.0:
                    terms.append(lhs)
                else:
                    terms.append(lhs * rhs)
            expr = terms[0]
            for extra in terms[1:]:
                expr = expr + extra
            if total_k % 2 == 1:
                expr = diff_sign * expr
            h_name = f"h{ax_idx}_{total_k}"
            stmts.append(LocalScalar(h_name, expr, const=True))
            h_exprs.append(ValVar(h_name))
        axis_vars.append(h_exprs)

    hx, hy, hz = axis_vars
    t_terms: list[ValExpr] = []
    for t_i, hx_v in enumerate(hx):
        u_terms: list[ValExpr] = []
        for u_i, hy_v in enumerate(hy):
            v_terms: list[ValExpr] = []
            for v_i, hz_v in enumerate(hz):
                c_idx = idx_map[(t_i, u_i, v_i)]
                r_load = TableLoad(
                    "coulomb_vals", (IdxArrayLoad("coulomb_order", (IdxConst(c_idx),)),)
                )
                if isinstance(hz_v, ValConst) and hz_v.value == 1.0:
                    v_terms.append(r_load)
                else:
                    v_terms.append(hz_v * r_load)
            v_sum = v_terms[0]
            for extra in v_terms[1:]:
                v_sum = v_sum + extra
            if isinstance(hy_v, ValConst) and hy_v.value == 1.0:
                u_terms.append(v_sum)
            else:
                u_terms.append(hy_v * v_sum)
        u_sum = u_terms[0]
        for extra in u_terms[1:]:
            u_sum = u_sum + extra
        if isinstance(hx_v, ValConst) and hx_v.value == 1.0:
            t_terms.append(u_sum)
        else:
            t_terms.append(hx_v * u_sum)
    total_expr = t_terms[0]
    for extra in t_terms[1:]:
        total_expr = total_expr + extra
    stmts.append(ReturnScalar(ValVar("prefactor") * total_expr))
    return tuple(stmts)


def _build_eval_eri_shared_order_funcs(
    reps_by_order: dict[int, list[tuple[int, tuple[tuple[int, int, int, int], ...]]]],
    idx_map: dict[tuple[int, int, int], int],
) -> tuple[RecurrenceFunc, ...]:
    """Emit compact shared ERI dispatchers: one combined low-order (L<=4) + one per L=5..8."""
    rep = IdxVar("rep")
    params = (
        ParamSpec("rep", "unsigned"),
        ParamSpec("prefactor", "double"),
        ParamSpec("inv_2p", "double"),
        ParamSpec("inv_2q", "double"),
        ParamSpec("pa_phys", "const_double_ptr"),
        ParamSpec("pb_phys", "const_double_ptr"),
        ParamSpec("qc_phys", "const_double_ptr"),
        ParamSpec("qd_phys", "const_double_ptr"),
        ParamSpec("axis_order", "const_unsigned_ptr"),
        ParamSpec("coulomb_vals", "const_double_ptr"),
        ParamSpec("coulomb_order", "const_uint8_ptr"),
        ParamSpec("diff_sign", "double"),
    )
    low_cases = tuple(
        (rep_idx, _build_factorized_shared_case(axes_powers, idx_map))
        for order in sorted(reps_by_order)
        if order <= 4
        for rep_idx, axes_powers in reps_by_order[order]
    )
    funcs: list[RecurrenceFunc] = [
        RecurrenceFunc(
            name="eval_eri_shared_low",
            return_type="double",
            params=params,
            body=(
                SwitchStmt(rep, low_cases),
                ReturnScalar(ValConst(float("nan"))),
            ),
            detail=True,
        )
    ]
    for order in sorted(reps_by_order):
        if order <= 4:
            continue
        cases = tuple(
            (rep_idx, _build_factorized_shared_case(axes_powers, idx_map))
            for rep_idx, axes_powers in reps_by_order[order]
        )
        funcs.append(
            RecurrenceFunc(
                name=f"eval_eri_shared_order_{order}",
                return_type="double",
                params=params,
                body=(
                    SwitchStmt(rep, cases),
                    ReturnScalar(ValConst(float("nan"))),
                ),
                detail=True,
            )
        )
    return tuple(funcs)


def _build_eval_eri_local(max_angular: int) -> RecurrenceFunc:
    """Compact loop-based component-local fallback (no shared CoulombValues)."""
    max_order = 4 * max_angular
    n_slots = max_order + 1
    rep = IdxVar("rep")
    mt, mu_i, mv = IdxVar("mt"), IdxVar("mu"), IdxVar("mv")
    t, u, v = IdxVar("t"), IdxVar("u"), IdxVar("v")

    setup_stmts: list[RecurrenceStmt] = [
        LocalIdx("mt", IdxArrayLoad("kRepPowers", (rep, IdxConst(4)))),
        LocalIdx("mu", IdxArrayLoad("kRepPowers", (rep, IdxConst(9)))),
        LocalIdx("mv", IdxArrayLoad("kRepPowers", (rep, IdxConst(14)))),
        LocalArray("hx", (n_slots,)),
        LocalArray("hy", (n_slots,)),
        LocalArray("hz", (n_slots,)),
    ]
    for ax_idx, (arr_name, m_var, base) in enumerate(
        (("hx", mt, 0), ("hy", mu_i, 5), ("hz", mv, 10))
    ):
        setup_stmts.append(
            IfStmt(
                m_var.eq(0),
                (TableStore(arr_name, (IdxConst(0),), ValConst(1.0)),),
                (
                    CallStmt(
                        "build_axis_hermite_conv_local",
                        (
                            IdxArrayLoad("kRepPowers", (rep, IdxConst(base + 0))),
                            IdxArrayLoad("kRepPowers", (rep, IdxConst(base + 1))),
                            IdxArrayLoad("kRepPowers", (rep, IdxConst(base + 2))),
                            IdxArrayLoad("kRepPowers", (rep, IdxConst(base + 3))),
                            TableLoad("pa_vec", (IdxConst(ax_idx),)),
                            TableLoad("pb_vec", (IdxConst(ax_idx),)),
                            ValVar("inv_2p"),
                            TableLoad("qc_vec", (IdxConst(ax_idx),)),
                            TableLoad("qd_vec", (IdxConst(ax_idx),)),
                            ValVar("inv_2q"),
                            TableSliceRef(arr_name),
                        ),
                    ),
                ),
            )
        )

    body: tuple[RecurrenceStmt, ...] = (
        *setup_stmts,
        LocalArray("r0", (n_slots, n_slots, n_slots)),
        CallStmt(
            "fill_coulomb_r0_from_boys",
            (
                mt,
                mu_i,
                mv,
                mt + mu_i + mv,
                ValVar("rho"),
                ValVar("dx"),
                ValVar("dy"),
                ValVar("dz"),
                ValVar("boys"),
                TableSliceRef("r0"),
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
                    mu_i,
                    (
                        LocalScalar(
                            "sv",
                            TableLoad("hz", (IdxConst(0),))
                            * TableLoad("r0", (t, u, IdxConst(0))),
                        ),
                        ForLoop(
                            "v",
                            IdxConst(1),
                            mv,
                            (
                                AccumScalar(
                                    "sv",
                                    TableLoad("hz", (v,)) * TableLoad("r0", (t, u, v)),
                                ),
                            ),
                        ),
                        AccumScalar("su", TableLoad("hy", (u,)) * ValVar("sv")),
                    ),
                ),
                AccumScalar("total", TableLoad("hx", (t,)) * ValVar("su")),
            ),
        ),
        ReturnScalar(ValVar("prefactor") * ValVar("total")),
    )
    return RecurrenceFunc(
        name="eval_eri_local",
        return_type="double",
        params=(
            ParamSpec("rep", "unsigned"),
            ParamSpec("prefactor", "double"),
            ParamSpec("inv_2p", "double"),
            ParamSpec("inv_2q", "double"),
            ParamSpec("pa_vec", "const_double_ptr"),
            ParamSpec("pb_vec", "const_double_ptr"),
            ParamSpec("qc_vec", "const_double_ptr"),
            ParamSpec("qd_vec", "const_double_ptr"),
            ParamSpec("rho", "double"),
            ParamSpec("dx", "double"),
            ParamSpec("dy", "double"),
            ParamSpec("dz", "double"),
            ParamSpec("boys", "const_double_ptr"),
        ),
        body=body,
        detail=True,
    )


def build_eri_cpu_recurrence_module(
    components: tuple[str, ...],
    representatives: tuple[tuple[int, ...], ...],
    coulomb_orders: tuple[tuple[int, int, int], ...],
    *,
    max_angular: int = 2,
) -> RecurrenceModule:
    """Build the RecurrenceModule for value-only CPU s/p/d 4-center ERIs."""
    if (
        isinstance(max_angular, bool)
        or not isinstance(max_angular, int)
        or max_angular < 0
    ):
        raise ValueError(f"max_angular must be a non-negative int, got {max_angular!r}")
    max_order = 4 * max_angular
    n_slots = max_order + 1
    comp_powers = tuple(
        tuple(label.count(axis) for axis in AXES) for label in components
    )
    rep_powers: list[tuple[int, ...]] = []
    reps_by_order: dict[
        int, list[tuple[int, tuple[tuple[int, int, int, int], ...]]]
    ] = {k: [] for k in range(max_order + 1)}
    for rep_idx, (c0, c1, c2, c3) in enumerate(representatives):
        row: list[int] = []
        axes_4: list[tuple[int, int, int, int]] = []
        total_ord = 0
        for ax in range(3):
            ap, bp, cp, dp = (
                comp_powers[c0][ax],
                comp_powers[c1][ax],
                comp_powers[c2][ax],
                comp_powers[c3][ax],
            )
            m = ap + bp + cp + dp
            total_ord += m
            row.extend((ap, bp, cp, dp, m))
            axes_4.append((ap, bp, cp, dp))
        rep_powers.append(tuple(row))
        reps_by_order[total_ord].append((rep_idx, tuple(axes_4)))

    idx_map = {order: index for index, order in enumerate(coulomb_orders)}
    coulomb_fn, coulomb_diag = _build_fill_coulomb_from_boys(max_order)
    order_funcs = tuple(
        _build_unrolled_coulomb_order_func(k, idx_map) for k in range(1, max_order + 1)
    )
    shared_funcs = _build_eval_eri_shared_order_funcs(reps_by_order, idx_map)

    return RecurrenceModule(
        name="eri_cpu_spd",
        max_angular=max_angular,
        constants=(),
        int_tables=(StaticIntTable("kRepPowers", tuple(rep_powers)),),
        functions=(
            _build_fill_hermite_1d_closed(max_angular),
            coulomb_fn,
            *order_funcs,
            _build_axis_hermite_conv_local(max_angular),
            _build_fill_coulomb_prefix(max_order),
            *shared_funcs,
            _build_eval_eri_local(max_angular),
        ),
        pass_diagnostics={
            "max_angular": max_angular,
            "max_coulomb_order": max_order,
            "coulomb_schedule": coulomb_diag,
            "unrolled_coulomb_orders": list(range(max_order + 1)),
            "shared_order_dispatch": True,
            "conv_table_shape": [3, n_slots],
            "r_table_shape": [n_slots, n_slots, n_slots],
        },
    )
