"""Backend-neutral Recurrence & Structured Loop IR for Gaussian integral lowering.

The existing scalar DAG IR in ``integral/expr.py`` fully unrolls Cartesian
recurrences for fixed shell-pair components, which produces hundreds of
thousands of lines of straight-line code on CPU for s/p/d/f families.

This module adds a compact, typed, backend-neutral Recurrence & Structured
Loop IR with two compiler passes:
1. ``prove_inplace_reverse_schedule``: verifies strictly negative dependency
   offsets on 3D McMurchie--Davidson Coulomb recurrences ``R[n][t][u][v]`` and
   lowers them into branch-split, WAR-free descending-index in-place updates
   (eliminating double-buffered 3D scratch tables).
2. ``factor_shared_axis_contractions``: analyzes sets of 3D separable
   contractions ``sum_{t,u,v} X[t] * Y[u] * Z[v] * R[t][u][v]`` and
   automatically factors shared inner-axis partial contractions (e.g. shared
   ``gz[t][u]`` across x/y attraction gradients) and dual-accumulator outer
   contractions reading ``R`` once.

No C++/CUDA syntax or method policy belongs in this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, is_dataclass
from typing import TYPE_CHECKING, Any

from generativeqc_compiler.common.provenance import canonical_hash

if TYPE_CHECKING:
    from collections.abc import Sequence


# ---------------------------------------------------------------------------
# Typed integer index expressions
# ---------------------------------------------------------------------------


class IdxExpr:
    """Base class for integer index expressions in Recurrence IR."""

    def __add__(self, other: IdxExpr | int) -> IdxBinOp:
        return IdxBinOp("+", self, _as_idx(other))

    def __radd__(self, other: IdxExpr | int) -> IdxBinOp:
        return IdxBinOp("+", _as_idx(other), self)

    def __sub__(self, other: IdxExpr | int) -> IdxBinOp:
        return IdxBinOp("-", self, _as_idx(other))

    def __rsub__(self, other: IdxExpr | int) -> IdxBinOp:
        return IdxBinOp("-", _as_idx(other), self)

    def __mul__(self, other: IdxExpr | int) -> IdxBinOp:
        return IdxBinOp("*", self, _as_idx(other))

    def __rmul__(self, other: IdxExpr | int) -> IdxBinOp:
        return IdxBinOp("*", _as_idx(other), self)

    def __floordiv__(self, other: IdxExpr | int) -> IdxBinOp:
        return IdxBinOp("/", self, _as_idx(other))

    def __mod__(self, other: IdxExpr | int) -> IdxBinOp:
        return IdxBinOp("%", self, _as_idx(other))

    def lt(self, other: IdxExpr | int) -> IdxCmp:
        return IdxCmp("<", self, _as_idx(other))

    def le(self, other: IdxExpr | int) -> IdxCmp:
        return IdxCmp("<=", self, _as_idx(other))

    def gt(self, other: IdxExpr | int) -> IdxCmp:
        return IdxCmp(">", self, _as_idx(other))

    def ge(self, other: IdxExpr | int) -> IdxCmp:
        return IdxCmp(">=", self, _as_idx(other))

    def eq(self, other: IdxExpr | int) -> IdxCmp:
        return IdxCmp("==", self, _as_idx(other))


def _as_idx(value: IdxExpr | int) -> IdxExpr:
    if isinstance(value, IdxExpr):
        return value
    if type(value) is int:
        return IdxConst(value)
    raise TypeError(f"expected IdxExpr or int, got {type(value).__name__}")


@dataclass(frozen=True)
class IdxConst(IdxExpr):
    """Non-negative or signed integer constant."""

    value: int


@dataclass(frozen=True)
class IdxVar(IdxExpr):
    """Integer scalar variable or parameter."""

    name: str


@dataclass(frozen=True)
class IdxArrayLoad(IdxExpr):
    """Read an integer lookup table element (e.g. Cartesian power table)."""

    table: str
    indices: tuple[IdxExpr, ...]


@dataclass(frozen=True)
class IdxBinOp(IdxExpr):
    """Binary integer arithmetic (+, -, *)."""

    op: str
    left: IdxExpr
    right: IdxExpr


@dataclass(frozen=True)
class IdxMin(IdxExpr):
    """Minimum of two integer index expressions."""

    left: IdxExpr
    right: IdxExpr


@dataclass(frozen=True)
class IdxCastUnsigned(IdxExpr):
    """Explicit unsigned conversion of a signed loop/index expression."""

    expr: IdxExpr


# ---------------------------------------------------------------------------
# Boolean condition expressions
# ---------------------------------------------------------------------------


class CondExpr:
    """Base class for boolean conditions in Recurrence IR."""

    def and_(self, other: CondExpr) -> CondBinOp:
        return CondBinOp("&&", self, other)

    def or_(self, other: CondExpr) -> CondBinOp:
        return CondBinOp("||", self, other)


@dataclass(frozen=True)
class IdxCmp(CondExpr):
    """Integer comparison."""

    op: str
    left: IdxExpr
    right: IdxExpr


@dataclass(frozen=True)
class CondBinOp(CondExpr):
    """Logical conjunction or disjunction."""

    op: str
    left: CondExpr
    right: CondExpr


@dataclass(frozen=True)
class BoolVar(CondExpr):
    """Boolean parameter or local variable."""

    name: str


@dataclass(frozen=True)
class BoolConst(CondExpr):
    """Compile-time boolean literal."""

    value: bool


@dataclass(frozen=True)
class CondNot(CondExpr):
    """Logical negation of a boolean condition."""

    operand: CondExpr


@dataclass(frozen=True)
class CondCall(CondExpr):
    """Boolean-returning pure predicate call (e.g. ``std::isfinite(x)``)."""

    callee: str
    args: tuple[ValExpr | IdxExpr, ...]


@dataclass(frozen=True)
class PtrIsNull(CondExpr):
    """Pointer null check (``!ptr``)."""

    name: str


@dataclass(frozen=True)
class ValCmp(CondExpr):
    """FP64 comparison condition (e.g. ``v != 0.0``)."""

    op: str
    left: ValExpr
    right: ValExpr


# ---------------------------------------------------------------------------
# Typed FP64 value expressions
# ---------------------------------------------------------------------------


class ValExpr:
    """Base class for FP64 scalar expressions in Recurrence IR."""

    def __add__(self, other: ValExpr | float) -> ValBinOp:
        return ValBinOp("+", self, _as_val(other))

    def __radd__(self, other: ValExpr | float) -> ValBinOp:
        return ValBinOp("+", _as_val(other), self)

    def __sub__(self, other: ValExpr | float) -> ValBinOp:
        return ValBinOp("-", self, _as_val(other))

    def __rsub__(self, other: ValExpr | float) -> ValBinOp:
        return ValBinOp("-", _as_val(other), self)

    def __mul__(self, other: ValExpr | float) -> ValBinOp:
        return ValBinOp("*", self, _as_val(other))

    def __rmul__(self, other: ValExpr | float) -> ValBinOp:
        return ValBinOp("*", _as_val(other), self)

    def __truediv__(self, other: ValExpr | float) -> ValBinOp:
        return ValBinOp("/", self, _as_val(other))

    def __rtruediv__(self, other: ValExpr | float) -> ValBinOp:
        return ValBinOp("/", _as_val(other), self)

    def __neg__(self) -> ValUnary:
        return ValUnary("-", self)


def _as_val(value: ValExpr | float) -> ValExpr:
    if isinstance(value, ValExpr):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return ValConst(float(value))
    raise TypeError(f"expected ValExpr or real number, got {type(value).__name__}")


@dataclass(frozen=True)
class ValConst(ValExpr):
    """Exact FP64 constant (including NaN for out-of-range sentinel returns)."""

    value: float


@dataclass(frozen=True)
class ValVar(ValExpr):
    """FP64 scalar variable or struct member reference."""

    name: str


@dataclass(frozen=True)
class ValIdx(ValExpr):
    """Exact conversion of an integer index expression to FP64."""

    expr: IdxExpr


@dataclass(frozen=True)
class TableLoad(ValExpr):
    """Read an FP64 element from a local or parameter multi-dimensional table."""

    table: str
    indices: tuple[IdxExpr, ...]


@dataclass(frozen=True)
class ValUnary(ValExpr):
    """Unary FP64 operation."""

    op: str
    operand: ValExpr


@dataclass(frozen=True)
class ValBinOp(ValExpr):
    """Binary FP64 operation (+, -, *, /)."""

    op: str
    left: ValExpr
    right: ValExpr


@dataclass(frozen=True)
class ValSelect(ValExpr):
    """Conditional FP64 selection (cond ? when_true : when_false)."""

    cond: CondExpr
    when_true: ValExpr
    when_false: ValExpr


@dataclass(frozen=True)
class ValCall(ValExpr):
    """Call a pure FP64 helper function returning double."""

    callee: str
    args: tuple[ValExpr | IdxExpr | TableSliceRef, ...]


@dataclass(frozen=True)
class TableSliceRef:
    """Pointer/slice reference to a table or sub-array passed into a helper call."""

    table: str
    indices: tuple[IdxExpr, ...] = ()


@dataclass(frozen=True)
class PtrOffsetRef:
    """Pointer expression ``base + offset`` passed into a helper call."""

    base: str
    offset: IdxExpr


@dataclass(frozen=True)
class ElemRef:
    """Reference to an element ``base[index]`` passed by reference into a helper call."""

    base: str
    index: IdxExpr


# ---------------------------------------------------------------------------
# Structured statements, functions, and module IR
# ---------------------------------------------------------------------------


class RecurrenceStmt:
    """Base class for structured statements in Recurrence IR."""


@dataclass(frozen=True)
class LocalIdx(RecurrenceStmt):
    """Declare a local unsigned integer variable."""

    name: str
    value: IdxExpr
    const: bool = True


@dataclass(frozen=True)
class LocalScalar(RecurrenceStmt):
    """Declare a local FP64 scalar variable."""

    name: str
    value: ValExpr
    const: bool = False


@dataclass(frozen=True)
class LocalArray(RecurrenceStmt):
    """Declare a stack-allocated FP64 multi-dimensional table."""

    name: str
    shape: tuple[int, ...]
    zero_init: bool = False


@dataclass(frozen=True)
class LocalStruct(RecurrenceStmt):
    """Declare a zero-initialized value struct (e.g. GradientPair)."""

    type_name: str
    name: str


@dataclass(frozen=True)
class AssignScalar(RecurrenceStmt):
    """Assign an FP64 scalar variable or struct field."""

    target: str
    value: ValExpr


@dataclass(frozen=True)
class AssignIdx(RecurrenceStmt):
    """Assign a mutable unsigned index variable."""

    target: str
    value: IdxExpr


@dataclass(frozen=True)
class AccumScalar(RecurrenceStmt):
    """Add an FP64 increment to a scalar variable (target += value)."""

    target: str
    value: ValExpr


@dataclass(frozen=True)
class TableStore(RecurrenceStmt):
    """Store an FP64 value into a table element."""

    table: str
    indices: tuple[IdxExpr, ...]
    value: ValExpr


@dataclass(frozen=True)
class TableAccum(RecurrenceStmt):
    """Accumulate (``+=`` or ``*=``) an FP64 value into a table element."""

    table: str
    indices: tuple[IdxExpr, ...]
    value: ValExpr
    op: str = "+="


@dataclass(frozen=True)
class TableFieldStore(RecurrenceStmt):
    """Store an FP64 value into a 1D array field on a struct (e.g. result.first[axis])."""

    target: str
    index: IdxExpr
    value: ValExpr


@dataclass(frozen=True)
class IfStmt(RecurrenceStmt):
    """Conditional statement with optional else branch."""

    cond: CondExpr
    then_body: tuple[RecurrenceStmt, ...]
    else_body: tuple[RecurrenceStmt, ...] = ()


@dataclass(frozen=True)
class SwitchStmt(RecurrenceStmt):
    """Multi-way unsigned integer dispatch lowered to a C++ ``switch`` statement."""

    expr: IdxExpr
    cases: tuple[tuple[int, tuple[RecurrenceStmt, ...]], ...]
    default_body: tuple[RecurrenceStmt, ...] = ()


@dataclass(frozen=True)
class ForLoop(RecurrenceStmt):
    """Bounded integer loop (ascending or descending, inclusive or exclusive)."""

    var: str
    start: IdxExpr
    stop: IdxExpr
    body: tuple[RecurrenceStmt, ...]
    descending: bool = False
    inclusive: bool = True
    signed: bool = False


@dataclass(frozen=True)
class CallStmt(RecurrenceStmt):
    """Call a void helper function."""

    callee: str
    args: tuple[
        ValExpr | IdxExpr | CondExpr | TableSliceRef | PtrOffsetRef | ElemRef, ...
    ]


@dataclass(frozen=True)
class ReturnBool(RecurrenceStmt):
    """Return a boolean condition or literal."""

    value: CondExpr


@dataclass(frozen=True)
class SwitchBoysDispatch(RecurrenceStmt):
    """Dispatch ``boys_values<Order>`` for runtime order 0..max_order."""

    order_var: str
    arg_var: str
    out_var: str
    max_order: int


@dataclass(frozen=True)
class ReturnScalar(RecurrenceStmt):
    """Return a single FP64 value."""

    value: ValExpr


@dataclass(frozen=True)
class ReturnStruct(RecurrenceStmt):
    """Return a struct constructed from positional FP64 expressions or a local name."""

    type_name: str
    values: tuple[ValExpr, ...] | str


@dataclass(frozen=True)
class ParamSpec:
    """Typed parameter of a Recurrence IR function."""

    name: str
    kind: str  # "unsigned", "double", "bool", "const_pair", "table", "const_table", "double_ptr", "const_double_ptr", "double_ref", "struct_ref", "const_struct_ref", "struct_ptr"
    shape: tuple[int, ...] = ()
    unused: bool = False
    type_name: str = ""


@dataclass(frozen=True)
class StaticIntTable:
    """Compile-time integer lookup table (e.g. Cartesian powers)."""

    name: str
    rows: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class StaticDoubleTable:
    """Compile-time 1D FP64 lookup table (e.g. factorials)."""

    name: str
    values: tuple[float, ...]


@dataclass(frozen=True)
class RecurrenceFunc:
    """One pure or table-filling function in Recurrence IR."""

    name: str
    return_type: str
    params: tuple[ParamSpec, ...]
    body: tuple[RecurrenceStmt, ...]
    detail: bool = True
    noexcept: bool = False


def _serialize_ir(obj: Any) -> Any:
    """Recursively serialize Recurrence IR nodes into JSON-compatible data."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {
            "__type__": type(obj).__name__,
            **{f.name: _serialize_ir(getattr(obj, f.name)) for f in fields(obj)},
        }
    if isinstance(obj, float):
        if math.isnan(obj):
            return {"__float__": "nan"}
        if math.isinf(obj):
            return {"__float__": "+inf" if obj > 0 else "-inf"}
        return obj
    if isinstance(obj, (tuple, list)):
        return [_serialize_ir(item) for item in obj]
    if isinstance(obj, dict):
        return {str(k): _serialize_ir(v) for k, v in sorted(obj.items())}
    return obj


@dataclass(frozen=True)
class RecurrenceModule:
    """Complete backend-neutral recurrence module ready for code emission."""

    name: str
    max_angular: int
    constants: tuple[tuple[str, float], ...]
    int_tables: tuple[StaticIntTable, ...]
    functions: tuple[RecurrenceFunc, ...]
    double_tables: tuple[StaticDoubleTable, ...] = ()
    pass_diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def identity(self) -> str:
        """Deterministic SHA-256 identity of this RecurrenceModule (full AST)."""
        return canonical_hash(
            {
                "schema": "generativeqc.integral.recurrence-module.v2",
                "name": self.name,
                "max_angular": self.max_angular,
                "constants": list(self.constants),
                "tables": [(t.name, list(t.rows)) for t in self.int_tables],
                "double_tables": [(t.name, list(t.values)) for t in self.double_tables],
                "functions": _serialize_ir(self.functions),
                "diagnostics": self.pass_diagnostics,
            }
        )


# ---------------------------------------------------------------------------
# High-level mathematical recurrence & contraction specifications + Passes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoulombRecurrence3D:
    """Declarative 3D McMurchie--Davidson Hermite Coulomb recurrence R[n][t][u][v].

    Base case at ``n = max_order``: ``R[max_order][0][0][0] = (-2p)^max_order F_max_order(T)``.
    Downward shift equations for ``n = max_order - 1 .. 0``:
      - ``R[n][t][u][v] = pc_x * R[n+1][t-1][u][v] + (t-1) * R[n+1][t-2][u][v]``  (t >= 1)
      - ``R[n][0][u][v] = pc_y * R[n+1][0][u-1][v] + (u-1) * R[n+1][0][u-2][v]``  (u >= 1)
      - ``R[n][0][0][v] = pc_z * R[n+1][0][0][v-1] + (v-1) * R[n+1][0][0][v-2]``  (v >= 1)
      - ``R[n][0][0][0] = (-2p)^n * F_n(T)``
    """

    table_size: int
    max_boys_order: int
    dependency_offsets: tuple[tuple[int, int, int], ...] = (
        (-1, 0, 0),
        (-2, 0, 0),
        (0, -1, 0),
        (0, -2, 0),
        (0, 0, -1),
        (0, 0, -2),
    )


def tetrahedral_count(max_order: int) -> int:
    """Number of 3D non-negative integer triples (t, u, v) with t + u + v <= max_order."""
    if isinstance(max_order, bool) or not isinstance(max_order, int) or max_order < 0:
        raise ValueError(f"max_order must be a non-negative int, got {max_order!r}")
    return (max_order + 1) * (max_order + 2) * (max_order + 3) // 6


def tetrahedral_index_tables(
    max_order: int,
) -> tuple[StaticIntTable, StaticIntTable]:
    """Static lookup tables for division-free tetrahedral indexing of (t, u, v)."""
    if isinstance(max_order, bool) or not isinstance(max_order, int) or max_order < 0:
        raise ValueError(f"max_order must be a non-negative int, got {max_order!r}")
    tet_base = tuple(((s * (s + 1) * (s + 2)) // 6,) for s in range(max_order + 1))
    tri_base = tuple(((w * (w + 1)) // 2,) for w in range(max_order + 1))
    return (
        StaticIntTable("kTetBase", tet_base),
        StaticIntTable("kTriBase", tri_base),
    )


def tetrahedral_index_expr(
    t: IdxExpr,
    u: IdxExpr,
    v: IdxExpr,
    *,
    tet_table: str = "kTetBase",
    tri_table: str = "kTriBase",
) -> IdxExpr:
    """Bijective 1D index for (t, u, v) with t + u + v <= max_order."""
    if isinstance(t, IdxConst) and isinstance(u, IdxConst) and isinstance(v, IdxConst):
        s = t.value + u.value + v.value
        w = u.value + v.value
        return IdxConst((s * (s + 1) * (s + 2)) // 6 + (w * (w + 1)) // 2 + v.value)
    if isinstance(u, IdxConst) and u.value == 0:
        w_expr: IdxExpr = v
    elif isinstance(v, IdxConst) and v.value == 0:
        w_expr = u
    else:
        w_expr = u + v
    if isinstance(t, IdxConst) and t.value == 0:
        s_expr = w_expr
    elif isinstance(w_expr, IdxConst) and w_expr.value == 0:
        s_expr = t
    else:
        s_expr = t + w_expr
    tet_off: IdxExpr = IdxArrayLoad(tet_table, (s_expr, IdxConst(0)))
    tri_off: IdxExpr = IdxArrayLoad(tri_table, (w_expr, IdxConst(0)))
    if isinstance(v, IdxConst) and v.value == 0:
        return tet_off + tri_off
    return tet_off + tri_off + v


def prove_inplace_reverse_schedule(
    spec: CoulombRecurrence3D,
    *,
    storage: str = "cube",
    external_boys: bool = False,
    name: str = "fill_coulomb_r0",
) -> tuple[RecurrenceFunc, dict[str, Any]]:
    """Verify strictly negative dependency offsets and lower R[0][t][u][v] in-place.

    Every shift equation reads strictly smaller indices ``(t', u', v') < (t, u, v)``
    from level ``n + 1``. Updating ``t`` descending (``t_lim..2``, then ``t=1``),
    then ``t=0, u`` descending (``u_lim..2``, then ``u=1``), then ``t=0, u=0, v``
    descending (``v_lim..2``, then ``v=1``), and finally writing ``R[0][0][0]``
    is therefore provably free of write-after-read hazards and eliminates the
    second 3D buffer entirely.

    Two storage layouts are supported over the exact same proved schedule:
    - ``"cube"``: 3D ``r0[M+1][M+1][M+1]`` table (fast fixed-stride CPU indexing).
    - ``"tetrahedral"``: 1D ``r0[N_tet]`` flat pointer indexed by the bijective
      graded tetrahedral map ``kTetBase[t+u+v] + kTriBase[u+v] + v`` (~4.4x
      smaller scratch footprint for GPU register/local-memory pressure).
    """
    if storage not in ("cube", "tetrahedral"):
        raise ValueError(f"storage must be 'cube' or 'tetrahedral', got {storage!r}")
    expected_stencil = {
        (-1, 0, 0),
        (-2, 0, 0),
        (0, -1, 0),
        (0, -2, 0),
        (0, 0, -1),
        (0, 0, -2),
    }
    if not spec.dependency_offsets:
        raise ValueError("CoulombRecurrence3D requires non-empty dependency_offsets")
    for dt, du, dv in spec.dependency_offsets:
        if dt > 0 or du > 0 or dv > 0 or (dt == 0 and du == 0 and dv == 0):
            raise ValueError(
                f"in-place descending Coulomb schedule requires strictly negative "
                f"offsets, got {(dt, du, dv)}"
            )
    if set(spec.dependency_offsets) != expected_stencil:
        raise ValueError(
            "CoulombRecurrence3D lowering requires the standard 6-point "
            f"McMurchie-Davidson stencil {sorted(expected_stencil)}, "
            f"got {sorted(set(spec.dependency_offsets))}"
        )

    n_slots = spec.table_size
    max_t = IdxVar("max_t")
    max_u = IdxVar("max_u")
    max_v = IdxVar("max_v")
    max_order = IdxVar("max_order")
    p = ValVar("p")
    pc_x = ValVar("pc_x")
    pc_y = ValVar("pc_y")
    pc_z = ValVar("pc_z")

    t = IdxVar("t")
    u = IdxVar("u")
    v = IdxVar("v")
    k = IdxVar("k")
    n = IdxVar("n")
    max_d = IdxVar("max_d")
    t_lim = IdxVar("t_lim")
    u_lim = IdxVar("u_lim")
    v_lim = IdxVar("v_lim")
    rem_u = IdxVar("rem_u")
    rem_v = IdxVar("rem_v")

    def r_idx(ti: IdxExpr, ui: IdxExpr, vi: IdxExpr) -> tuple[IdxExpr, ...]:
        if storage == "cube":
            return (ti, ui, vi)
        return (tetrahedral_index_expr(ti, ui, vi),)

    prelude: list[RecurrenceStmt] = []
    if not external_boys:
        prelude = [
            LocalArray("boys", (n_slots,)),
            LocalScalar(
                "arg", p * (pc_x * pc_x + pc_y * pc_y + pc_z * pc_z), const=True
            ),
            CallStmt(
                "boys_values_order", (max_order, ValVar("arg"), TableSliceRef("boys"))
            ),
        ]

    body: list[RecurrenceStmt] = [
        *prelude,
        IfStmt(
            max_order.eq(0),
            (
                TableStore(
                    "r0",
                    r_idx(IdxConst(0), IdxConst(0), IdxConst(0)),
                    TableLoad("boys", (IdxConst(0),)),
                ),
                ReturnScalar(ValConst(0.0)),  # void return sentinel handled by emitter
            ),
        ),
        LocalScalar("neg_2p", ValConst(-2.0) * p, const=True),
        LocalArray("scales", (n_slots,)),
        TableStore("scales", (IdxConst(0),), ValConst(1.0)),
        ForLoop(
            "k",
            IdxConst(1),
            max_order,
            (
                TableStore(
                    "scales",
                    (k,),
                    TableLoad("scales", (k - 1,)) * ValVar("neg_2p"),
                ),
            ),
        ),
        TableStore(
            "r0",
            r_idx(IdxConst(0), IdxConst(0), IdxConst(0)),
            TableLoad("scales", (max_order,)) * TableLoad("boys", (max_order,)),
        ),
        # Descending n loop overwriting R[n+1] -> R[n] in place.
        ForLoop(
            "n",
            max_order - 1,
            IdxConst(0),
            (
                LocalIdx("max_d", max_order - n),
                LocalIdx("t_lim", IdxMin(max_t, max_d)),
                # Branch-free t >= 2 descending update
                ForLoop(
                    "t",
                    t_lim,
                    IdxConst(2),
                    (
                        LocalScalar("tm1", ValIdx(t - 1), const=True),
                        LocalIdx("rem_u", IdxMin(max_d - t, max_u)),
                        ForLoop(
                            "u",
                            IdxConst(0),
                            rem_u,
                            (
                                LocalIdx("rem_v", IdxMin(max_d - t - u, max_v)),
                                ForLoop(
                                    "v",
                                    IdxConst(0),
                                    rem_v,
                                    (
                                        TableStore(
                                            "r0",
                                            r_idx(t, u, v),
                                            pc_x * TableLoad("r0", r_idx(t - 1, u, v))
                                            + ValVar("tm1")
                                            * TableLoad("r0", r_idx(t - 2, u, v)),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                    descending=True,
                ),
                # Specialized t == 1 boundary (eliminates t-2 guard)
                IfStmt(
                    t_lim.ge(1),
                    (
                        LocalIdx("rem_u", IdxMin(max_d - 1, max_u)),
                        ForLoop(
                            "u",
                            IdxConst(0),
                            rem_u,
                            (
                                LocalIdx("rem_v", IdxMin(max_d - 1 - u, max_v)),
                                ForLoop(
                                    "v",
                                    IdxConst(0),
                                    rem_v,
                                    (
                                        TableStore(
                                            "r0",
                                            r_idx(IdxConst(1), u, v),
                                            pc_x
                                            * TableLoad("r0", r_idx(IdxConst(0), u, v)),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
                # Branch-free t == 0, u >= 2 descending update
                LocalIdx("u_lim", IdxMin(max_u, max_d)),
                ForLoop(
                    "u",
                    u_lim,
                    IdxConst(2),
                    (
                        LocalScalar("um1", ValIdx(u - 1), const=True),
                        LocalIdx("rem_v", IdxMin(max_d - u, max_v)),
                        ForLoop(
                            "v",
                            IdxConst(0),
                            rem_v,
                            (
                                TableStore(
                                    "r0",
                                    r_idx(IdxConst(0), u, v),
                                    pc_y * TableLoad("r0", r_idx(IdxConst(0), u - 1, v))
                                    + ValVar("um1")
                                    * TableLoad("r0", r_idx(IdxConst(0), u - 2, v)),
                                ),
                            ),
                        ),
                    ),
                    descending=True,
                ),
                # Specialized t == 0, u == 1 boundary
                IfStmt(
                    u_lim.ge(1),
                    (
                        LocalIdx("rem_v", IdxMin(max_d - 1, max_v)),
                        ForLoop(
                            "v",
                            IdxConst(0),
                            rem_v,
                            (
                                TableStore(
                                    "r0",
                                    r_idx(IdxConst(0), IdxConst(1), v),
                                    pc_y
                                    * TableLoad(
                                        "r0", r_idx(IdxConst(0), IdxConst(0), v)
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
                # Branch-free t == 0, u == 0, v >= 2 descending update
                LocalIdx("v_lim", IdxMin(max_v, max_d)),
                ForLoop(
                    "v",
                    v_lim,
                    IdxConst(2),
                    (
                        TableStore(
                            "r0",
                            r_idx(IdxConst(0), IdxConst(0), v),
                            pc_z
                            * TableLoad("r0", r_idx(IdxConst(0), IdxConst(0), v - 1))
                            + ValIdx(v - 1)
                            * TableLoad("r0", r_idx(IdxConst(0), IdxConst(0), v - 2)),
                        ),
                    ),
                    descending=True,
                ),
                # Specialized t == 0, u == 0, v == 1 boundary
                IfStmt(
                    v_lim.ge(1),
                    (
                        TableStore(
                            "r0",
                            r_idx(IdxConst(0), IdxConst(0), IdxConst(1)),
                            pc_z
                            * TableLoad(
                                "r0", r_idx(IdxConst(0), IdxConst(0), IdxConst(0))
                            ),
                        ),
                    ),
                ),
                # Overwrite (0, 0, 0) last after all higher indices consumed R[n+1][0][0][0]
                TableStore(
                    "r0",
                    r_idx(IdxConst(0), IdxConst(0), IdxConst(0)),
                    TableLoad("scales", (n,)) * TableLoad("boys", (n,)),
                ),
            ),
            descending=True,
            signed=True,
        ),
    ]

    r0_param = (
        ParamSpec("r0", "table", (n_slots, n_slots, n_slots))
        if storage == "cube"
        else ParamSpec("r0", "double_ptr")
    )
    boys_params = (ParamSpec("boys", "const_double_ptr"),) if external_boys else ()
    func = RecurrenceFunc(
        name=name,
        return_type="void",
        params=(
            ParamSpec("max_t", "unsigned"),
            ParamSpec("max_u", "unsigned"),
            ParamSpec("max_v", "unsigned"),
            ParamSpec("max_order", "unsigned"),
            ParamSpec("p", "double"),
            ParamSpec("pc_x", "double"),
            ParamSpec("pc_y", "double"),
            ParamSpec("pc_z", "double"),
            *boys_params,
            r0_param,
        ),
        body=tuple(body),
        detail=True,
    )
    diagnostics: dict[str, Any] = {
        "inplace_proven": True,
        "buffer_count": 1,
        "storage": storage,
        "table_slots": (
            n_slots if storage == "cube" else tetrahedral_count(spec.max_boys_order)
        ),
        "dependency_offsets": [list(o) for o in spec.dependency_offsets],
    }
    return func, diagnostics


@dataclass(frozen=True)
class Contraction3DSpec:
    """Declarative 3D separable Hermite contraction: sum_{t,u,v} X[t]*Y[u]*Z[v]*R[t][u][v]."""

    output_var: str
    x_table: str
    x_prefix: tuple[IdxExpr, ...]
    x_max: IdxExpr
    y_table: str
    y_prefix: tuple[IdxExpr, ...]
    y_max: IdxExpr
    z_table: str
    z_prefix: tuple[IdxExpr, ...]
    z_max: IdxExpr
    r_table: str = "r0"


def factor_shared_axis_contractions(
    contractions: Sequence[Contraction3DSpec],
    *,
    table_size: int,
    shared_z_table_name: str = "gz",
) -> tuple[tuple[RecurrenceStmt, ...], dict[str, Any]]:
    """Factor shared inner-axis (z) and outer-axis ((x, y)) contractions automatically.

    Given a list of 3D separable contractions ``sum_{t,u,v} X[t] * Y[u] * Z[v] * R[t][u][v]``:
    - Any set of >= 2 contractions sharing the same ``(z_table, z_prefix, z_max)``
      is factored through a single pre-contracted 2D table ``gz[t][u] = sum_v Z[v] * R[t][u][v]``
      over the exact union of their ``(t, u)`` domains; pairs within that group
      that also share ``y`` (or ``x``) fuse their ``t``/``u`` outer loops so the
      inner sum runs once.
    - Remaining contractions sharing ``(x_table, x_prefix, x_max, y_table, y_prefix, y_max, z_max)``
      are fused into a single dual/multi-accumulator 3D pass reading ``R[t][u][v]`` once.
    """
    stmts: list[RecurrenceStmt] = []
    # Group by identical (r_table, z-axis factor).
    z_groups: dict[
        tuple[str, str, tuple[IdxExpr, ...], IdxExpr], list[Contraction3DSpec]
    ] = {}
    for c in contractions:
        z_groups.setdefault((c.r_table, c.z_table, c.z_prefix, c.z_max), []).append(c)

    factored_z_groups = 0
    fused_outer_pairs = 0
    fused_3d_groups = 0
    handled: set[str] = set()

    t = IdxVar("t")
    u = IdxVar("u")
    v = IdxVar("v")

    for (r_table, z_table, z_prefix, z_max), members in z_groups.items():
        if len(members) < 2:
            continue
        unique_t = list(dict.fromkeys(m.x_max for m in members))
        unique_u = list(dict.fromkeys(m.y_max for m in members))
        gz_name = (
            shared_z_table_name
            if factored_z_groups == 0
            else f"{shared_z_table_name}_{factored_z_groups}"
        )
        z_inner = ForLoop(
            "v",
            IdxConst(0),
            z_max,
            (
                AccumScalar(
                    "s",
                    TableLoad(z_table, (*z_prefix, v)) * TableLoad(r_table, (t, u, v)),
                ),
            ),
        )
        u_body = (
            LocalScalar("s", ValConst(0.0)),
            z_inner,
            TableStore(gz_name, (t, u), ValVar("s")),
        )
        if len(unique_t) == 1 and len(unique_u) == 1:
            factored_z_groups += 1
            stmts.append(LocalArray(gz_name, (table_size, table_size)))
            stmts.append(
                ForLoop(
                    "t",
                    IdxConst(0),
                    unique_t[0],
                    (ForLoop("u", IdxConst(0), unique_u[0], u_body),),
                )
            )
        elif len(unique_t) == 2 and len(unique_u) == 2:
            # Verify the exact 2-domain L-shaped union {(t_small+k, u_small), (t_small, u_small+k)}
            # so every consumer's reads are provably covered by the gz fill.
            t_large = next(
                (
                    expr
                    for expr in unique_t
                    if isinstance(expr, IdxBinOp)
                    and expr.op == "+"
                    and expr.left in unique_t
                    and isinstance(expr.right, IdxConst)
                    and expr.right.value > 0
                ),
                None,
            )
            u_large = next(
                (
                    expr
                    for expr in unique_u
                    if isinstance(expr, IdxBinOp)
                    and expr.op == "+"
                    and expr.left in unique_u
                    and isinstance(expr.right, IdxConst)
                    and expr.right.value > 0
                ),
                None,
            )
            if t_large is None or u_large is None:
                continue
            t_small = t_large.left
            u_small = u_large.left
            if any(
                (m.x_max, m.y_max) not in {(t_large, u_small), (t_small, u_large)}
                for m in members
            ):
                continue
            factored_z_groups += 1
            stmts.append(LocalArray(gz_name, (table_size, table_size)))
            stmts.append(
                ForLoop(
                    "t",
                    IdxConst(0),
                    t_large,
                    (
                        IfStmt(
                            t.le(t_small),
                            (ForLoop("u", IdxConst(0), u_large, u_body),),
                            (ForLoop("u", IdxConst(0), u_small, u_body),),
                        ),
                    ),
                )
            )
        else:
            # Irregular multi-domain bounds fall through to direct 3D lowering.
            continue

        # Within this shared-z group, fuse pairs sharing (y_table, y_prefix, y_max, x_max)
        # or sharing (x_table, x_prefix, x_max, y_max).
        by_y: dict[
            tuple[str, tuple[IdxExpr, ...], IdxExpr, IdxExpr], list[Contraction3DSpec]
        ] = {}
        for m in members:
            by_y.setdefault((m.y_table, m.y_prefix, m.y_max, m.x_max), []).append(m)

        rem_after_y: list[Contraction3DSpec] = []
        for (y_table, y_prefix, y_max, x_max), grp in by_y.items():
            if len(grp) >= 2:
                fused_outer_pairs += 1
                for m in grp:
                    stmts.append(LocalScalar(m.output_var, ValConst(0.0)))
                    handled.add(m.output_var)
                accum_stmts = tuple(
                    AccumScalar(
                        m.output_var,
                        TableLoad(m.x_table, (*m.x_prefix, t)) * ValVar("su"),
                    )
                    for m in grp
                )
                stmts.append(
                    ForLoop(
                        "t",
                        IdxConst(0),
                        x_max,
                        (
                            LocalScalar("su", ValConst(0.0)),
                            ForLoop(
                                "u",
                                IdxConst(0),
                                y_max,
                                (
                                    AccumScalar(
                                        "su",
                                        TableLoad(y_table, (*y_prefix, u))
                                        * TableLoad(gz_name, (t, u)),
                                    ),
                                ),
                            ),
                            *accum_stmts,
                        ),
                    )
                )
            else:
                rem_after_y.extend(grp)

        by_x: dict[
            tuple[str, tuple[IdxExpr, ...], IdxExpr, IdxExpr], list[Contraction3DSpec]
        ] = {}
        for m in rem_after_y:
            by_x.setdefault((m.x_table, m.x_prefix, m.x_max, m.y_max), []).append(m)

        for (x_table, x_prefix, x_max, y_max), grp in by_x.items():
            if len(grp) >= 2:
                fused_outer_pairs += 1
            for m in grp:
                stmts.append(LocalScalar(m.output_var, ValConst(0.0)))
                handled.add(m.output_var)
            u_inits = tuple(
                LocalScalar(f"u_{i}", ValConst(0.0)) for i in range(len(grp))
            )
            u_accums = tuple(
                AccumScalar(
                    f"u_{i}",
                    TableLoad(m.y_table, (*m.y_prefix, u)) * ValVar("g"),
                )
                for i, m in enumerate(grp)
            )
            t_accums = tuple(
                AccumScalar(m.output_var, ValVar("ext") * ValVar(f"u_{i}"))
                for i, m in enumerate(grp)
            )
            stmts.append(
                ForLoop(
                    "t",
                    IdxConst(0),
                    x_max,
                    (
                        LocalScalar(
                            "ext", TableLoad(x_table, (*x_prefix, t)), const=True
                        ),
                        *u_inits,
                        ForLoop(
                            "u",
                            IdxConst(0),
                            y_max,
                            (
                                LocalScalar(
                                    "g",
                                    TableLoad(gz_name, (t, u)),
                                    const=True,
                                ),
                                *u_accums,
                            ),
                        ),
                        *t_accums,
                    ),
                )
            )

    # Fuse remaining unhandled 3D contractions sharing (x, y, z_max, r_table).
    remaining = [c for c in contractions if c.output_var not in handled]
    xy_groups: dict[
        tuple[
            str,
            tuple[IdxExpr, ...],
            IdxExpr,
            str,
            tuple[IdxExpr, ...],
            IdxExpr,
            IdxExpr,
            str,
        ],
        list[Contraction3DSpec],
    ] = {}
    for c in remaining:
        key = (
            c.x_table,
            c.x_prefix,
            c.x_max,
            c.y_table,
            c.y_prefix,
            c.y_max,
            c.z_max,
            c.r_table,
        )
        xy_groups.setdefault(key, []).append(c)

    for (
        x_table,
        x_prefix,
        x_max,
        y_table,
        y_prefix,
        y_max,
        z_max,
        r_table,
    ), grp in xy_groups.items():
        if len(grp) >= 2:
            fused_3d_groups += 1
        for m in grp:
            stmts.append(LocalScalar(m.output_var, ValConst(0.0)))
        u_inits = tuple(LocalScalar(f"u_{i}", ValConst(0.0)) for i in range(len(grp)))
        v_inits = tuple(LocalScalar(f"v_{i}", ValConst(0.0)) for i in range(len(grp)))
        v_accums = tuple(
            AccumScalar(
                f"v_{i}",
                TableLoad(m.z_table, (*m.z_prefix, v)) * ValVar("rv"),
            )
            for i, m in enumerate(grp)
        )
        u_accums = tuple(
            AccumScalar(f"u_{i}", ValVar("eyu") * ValVar(f"v_{i}"))
            for i in range(len(grp))
        )
        t_accums = tuple(
            AccumScalar(m.output_var, ValVar("ext") * ValVar(f"u_{i}"))
            for i, m in enumerate(grp)
        )
        stmts.append(
            ForLoop(
                "t",
                IdxConst(0),
                x_max,
                (
                    LocalScalar("ext", TableLoad(x_table, (*x_prefix, t)), const=True),
                    *u_inits,
                    ForLoop(
                        "u",
                        IdxConst(0),
                        y_max,
                        (
                            LocalScalar(
                                "eyu", TableLoad(y_table, (*y_prefix, u)), const=True
                            ),
                            *v_inits,
                            ForLoop(
                                "v",
                                IdxConst(0),
                                z_max,
                                (
                                    LocalScalar(
                                        "rv", TableLoad(r_table, (t, u, v)), const=True
                                    ),
                                    *v_accums,
                                ),
                            ),
                            *u_accums,
                        ),
                    ),
                    *t_accums,
                ),
            )
        )

    diagnostics = {
        "input_contractions": len(contractions),
        "factored_shared_z_groups": factored_z_groups,
        "fused_outer_pairs": fused_outer_pairs,
        "fused_3d_groups": fused_3d_groups,
    }
    return tuple(stmts), diagnostics
