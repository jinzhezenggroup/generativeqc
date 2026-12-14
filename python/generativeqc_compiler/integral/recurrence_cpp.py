"""Generic C++/CUDA code emitter for ``integral.recurrence_ir.RecurrenceModule``.

Contains zero integral mathematics: translates typed ``RecurrenceModule`` AST
nodes (expressions, tables, loops, conditionals, switches, functions) directly
into warning-free C++ (or CUDA device functions when given a device qualifier).
"""

from __future__ import annotations

import math

from .recurrence_ir import (
    AccumScalar,
    AssignIdx,
    AssignScalar,
    BoolConst,
    BoolVar,
    CallStmt,
    CondBinOp,
    CondCall,
    CondExpr,
    CondNot,
    ElemRef,
    ForLoop,
    IdxArrayLoad,
    IdxBinOp,
    IdxCastUnsigned,
    IdxCmp,
    IdxConst,
    IdxExpr,
    IdxMin,
    IdxVar,
    IfStmt,
    LocalArray,
    LocalIdx,
    LocalScalar,
    LocalStruct,
    ParamSpec,
    PtrIsNull,
    PtrOffsetRef,
    RecurrenceFunc,
    RecurrenceModule,
    RecurrenceStmt,
    ReturnBool,
    ReturnScalar,
    ReturnStruct,
    SwitchBoysDispatch,
    SwitchStmt,
    TableAccum,
    TableFieldStore,
    TableLoad,
    TableSliceRef,
    TableStore,
    ValBinOp,
    ValCall,
    ValCmp,
    ValConst,
    ValExpr,
    ValIdx,
    ValSelect,
    ValUnary,
    ValVar,
)


def _expr_uses_signed(expr: IdxExpr, signed_vars: frozenset[str]) -> bool:
    if isinstance(expr, IdxVar):
        return expr.name in signed_vars
    if isinstance(expr, IdxBinOp):
        return _expr_uses_signed(expr.left, signed_vars) or _expr_uses_signed(
            expr.right, signed_vars
        )
    if isinstance(expr, IdxMin):
        return _expr_uses_signed(expr.left, signed_vars) or _expr_uses_signed(
            expr.right, signed_vars
        )
    return False


def _emit_idx(expr: IdxExpr, *, signed_context: bool = False) -> str:
    if isinstance(expr, IdxConst):
        if signed_context or expr.value < 0:
            return str(expr.value)
        return f"{expr.value}U"
    if isinstance(expr, IdxVar):
        return expr.name
    if isinstance(expr, IdxArrayLoad):
        suffix = "".join(f"[{_emit_idx(i)}]" for i in expr.indices)
        return f"{expr.table}{suffix}"
    if isinstance(expr, IdxBinOp):
        return (
            f"({_emit_idx(expr.left, signed_context=signed_context)} "
            f"{expr.op} {_emit_idx(expr.right, signed_context=signed_context)})"
        )
    if isinstance(expr, IdxMin):
        lhs = _emit_idx(expr.left, signed_context=signed_context)
        rhs = _emit_idx(expr.right, signed_context=signed_context)
        return f"({lhs} < {rhs} ? {lhs} : {rhs})"
    if isinstance(expr, IdxCastUnsigned):
        return f"static_cast<unsigned>({_emit_idx(expr.expr)})"
    raise TypeError(f"unsupported IdxExpr: {type(expr).__name__}")


def _emit_cond(expr: CondExpr, *, signed_vars: frozenset[str] = frozenset()) -> str:
    if isinstance(expr, IdxCmp):
        use_signed = _expr_uses_signed(expr.left, signed_vars) or _expr_uses_signed(
            expr.right, signed_vars
        )
        return (
            f"({_emit_idx(expr.left, signed_context=use_signed)} "
            f"{expr.op} {_emit_idx(expr.right, signed_context=use_signed)})"
        )
    if isinstance(expr, ValCmp):
        return f"({_emit_val(expr.left, signed_vars=signed_vars)} {expr.op} {_emit_val(expr.right, signed_vars=signed_vars)})"
    if isinstance(expr, BoolVar):
        return expr.name
    if isinstance(expr, BoolConst):
        return "true" if expr.value else "false"
    if isinstance(expr, CondNot):
        return f"(!{_emit_cond(expr.operand, signed_vars=signed_vars)})"
    if isinstance(expr, CondCall):
        args = ", ".join(_emit_arg(a, signed_vars=signed_vars) for a in expr.args)
        return f"{expr.callee}({args})"
    if isinstance(expr, PtrIsNull):
        return f"(!{expr.name})"
    if isinstance(expr, CondBinOp):
        return (
            f"({_emit_cond(expr.left, signed_vars=signed_vars)} "
            f"{expr.op} {_emit_cond(expr.right, signed_vars=signed_vars)})"
        )
    raise TypeError(f"unsupported CondExpr: {type(expr).__name__}")


def _emit_float(value: float) -> str:
    if math.isnan(value):
        return "NAN"
    if math.isinf(value):
        return "INFINITY" if value > 0 else "(-INFINITY)"
    rendered = f"{value:.17g}"
    return rendered if "." in rendered or "e" in rendered else f"{value:.1f}"


def _emit_val(expr: ValExpr, *, signed_vars: frozenset[str] = frozenset()) -> str:
    if isinstance(expr, ValConst):
        return _emit_float(expr.value)
    if isinstance(expr, ValVar):
        return expr.name
    if isinstance(expr, ValIdx):
        return f"static_cast<double>({_emit_idx(expr.expr)})"
    if isinstance(expr, TableLoad):
        suffix = "".join(f"[{_emit_idx(i)}]" for i in expr.indices)
        return f"{expr.table}{suffix}"
    if isinstance(expr, ValUnary):
        return f"({expr.op}({_emit_val(expr.operand, signed_vars=signed_vars)}))"
    if isinstance(expr, ValBinOp):
        return (
            f"({_emit_val(expr.left, signed_vars=signed_vars)} "
            f"{expr.op} {_emit_val(expr.right, signed_vars=signed_vars)})"
        )
    if isinstance(expr, ValSelect):
        return (
            f"({_emit_cond(expr.cond, signed_vars=signed_vars)} "
            f"? {_emit_val(expr.when_true, signed_vars=signed_vars)} "
            f": {_emit_val(expr.when_false, signed_vars=signed_vars)})"
        )
    if isinstance(expr, ValCall):
        args = ", ".join(_emit_arg(a, signed_vars=signed_vars) for a in expr.args)
        return f"{expr.callee}({args})"
    raise TypeError(f"unsupported ValExpr: {type(expr).__name__}")


def _emit_arg(
    arg: ValExpr | IdxExpr | CondExpr | TableSliceRef | PtrOffsetRef | ElemRef,
    *,
    signed_vars: frozenset[str] = frozenset(),
) -> str:
    if isinstance(arg, ValExpr):
        return _emit_val(arg, signed_vars=signed_vars)
    if isinstance(arg, IdxExpr):
        return _emit_idx(arg, signed_context=_expr_uses_signed(arg, signed_vars))
    if isinstance(arg, CondExpr):
        return _emit_cond(arg, signed_vars=signed_vars)
    if isinstance(arg, TableSliceRef):
        suffix = "".join(f"[{_emit_idx(i)}]" for i in arg.indices)
        return f"{arg.table}{suffix}"
    if isinstance(arg, PtrOffsetRef):
        return f"({arg.base} + {_emit_idx(arg.offset)})"
    if isinstance(arg, ElemRef):
        return f"{arg.base}[{_emit_idx(arg.index)}]"
    raise TypeError(f"unsupported call argument: {type(arg).__name__}")


def _emit_param(param: ParamSpec) -> str:
    dims = "".join(f"[{d}]" for d in param.shape)
    pname = f"/*{param.name}*/" if param.unused else param.name
    if param.kind == "unsigned":
        return f"unsigned {pname}"
    if param.kind == "double":
        return f"double {pname}"
    if param.kind == "bool":
        return f"bool {pname}"
    if param.kind == "const_pair":
        return f"const PairGeometry& {pname}"
    if param.kind == "struct_ref":
        return f"{param.type_name}& {pname}"
    if param.kind == "const_struct_ref":
        return f"const {param.type_name}& {pname}"
    if param.kind == "struct_ptr":
        return f"{param.type_name}* {pname}"
    if param.kind == "table":
        return f"double {pname}{dims}"
    if param.kind == "const_table":
        return f"const double {pname}{dims}"
    if param.kind == "double_ptr":
        return f"double* {pname}"
    if param.kind == "const_double_ptr":
        return f"const double* {pname}"
    if param.kind == "const_unsigned_ptr":
        return f"const unsigned* {pname}"
    if param.kind == "const_uint8_ptr":
        return f"const std::uint8_t* {pname}"
    if param.kind == "double_ref":
        return f"double& {pname}"
    raise ValueError(f"unsupported ParamSpec kind: {param.kind!r}")


def _emit_stmt(
    stmt: RecurrenceStmt,
    indent: int,
    *,
    return_type: str,
    signed_vars: frozenset[str] = frozenset(),
) -> list[str]:
    pad = " " * indent
    if isinstance(stmt, LocalIdx):
        qual = "const " if stmt.const else ""
        return [f"{pad}{qual}unsigned {stmt.name} = {_emit_idx(stmt.value)};"]
    if isinstance(stmt, LocalScalar):
        qual = "const " if stmt.const else ""
        return [
            f"{pad}{qual}double {stmt.name} = {_emit_val(stmt.value, signed_vars=signed_vars)};"
        ]
    if isinstance(stmt, LocalArray):
        dims = "".join(f"[{d}]" for d in stmt.shape)
        init = "{}" if stmt.zero_init else ""
        return [f"{pad}double {stmt.name}{dims}{init};"]
    if isinstance(stmt, LocalStruct):
        return [f"{pad}{stmt.type_name} {stmt.name}{{}};"]
    if isinstance(stmt, AssignScalar):
        return [
            f"{pad}{stmt.target} = {_emit_val(stmt.value, signed_vars=signed_vars)};"
        ]
    if isinstance(stmt, AssignIdx):
        return [f"{pad}{stmt.target} = {_emit_idx(stmt.value)};"]
    if isinstance(stmt, AccumScalar):
        return [
            f"{pad}{stmt.target} += {_emit_val(stmt.value, signed_vars=signed_vars)};"
        ]
    if isinstance(stmt, TableStore):
        suffix = "".join(f"[{_emit_idx(i)}]" for i in stmt.indices)
        return [
            f"{pad}{stmt.table}{suffix} = {_emit_val(stmt.value, signed_vars=signed_vars)};"
        ]
    if isinstance(stmt, TableAccum):
        suffix = "".join(f"[{_emit_idx(i)}]" for i in stmt.indices)
        return [
            f"{pad}{stmt.table}{suffix} {stmt.op} {_emit_val(stmt.value, signed_vars=signed_vars)};"
        ]
    if isinstance(stmt, TableFieldStore):
        return [
            f"{pad}{stmt.target}[{_emit_idx(stmt.index)}] = {_emit_val(stmt.value, signed_vars=signed_vars)};"
        ]
    if isinstance(stmt, CallStmt):
        args = ", ".join(_emit_arg(a, signed_vars=signed_vars) for a in stmt.args)
        return [f"{pad}{stmt.callee}({args});"]
    if isinstance(stmt, SwitchBoysDispatch):
        lines = [f"{pad}switch ({stmt.order_var}) {{"]
        for order in range(stmt.max_order):
            lines.append(
                f"{pad}  case {order}U: boys_values<{order}>({stmt.arg_var}, {stmt.out_var}); return;"
            )
        lines.append(
            f"{pad}  default: boys_values<{stmt.max_order}>({stmt.arg_var}, {stmt.out_var}); return;"
        )
        lines.append(f"{pad}}}")
        return lines
    if isinstance(stmt, ReturnBool):
        return [f"{pad}return {_emit_cond(stmt.value, signed_vars=signed_vars)};"]
    if isinstance(stmt, ReturnScalar):
        if return_type == "void":
            return [f"{pad}return;"]
        return [f"{pad}return {_emit_val(stmt.value, signed_vars=signed_vars)};"]
    if isinstance(stmt, ReturnStruct):
        if isinstance(stmt.values, str):
            return [f"{pad}return {stmt.values};"]
        fields = ", ".join(_emit_val(v, signed_vars=signed_vars) for v in stmt.values)
        return [f"{pad}return {stmt.type_name}{{{fields}}};"]
    if isinstance(stmt, IfStmt):
        lines = [f"{pad}if ({_emit_cond(stmt.cond, signed_vars=signed_vars)}) {{"]
        for child in stmt.then_body:
            lines.extend(
                _emit_stmt(
                    child,
                    indent + 2,
                    return_type=return_type,
                    signed_vars=signed_vars,
                )
            )
        if stmt.else_body:
            lines.append(f"{pad}}} else {{")
            for child in stmt.else_body:
                lines.extend(
                    _emit_stmt(
                        child,
                        indent + 2,
                        return_type=return_type,
                        signed_vars=signed_vars,
                    )
                )
        lines.append(f"{pad}}}")
        return lines
    if isinstance(stmt, SwitchStmt):
        lines = [f"{pad}switch ({_emit_idx(stmt.expr)}) {{"]
        for case_val, case_body in stmt.cases:
            lines.append(f"{pad}  case {case_val}U: {{")
            for child in case_body:
                lines.extend(
                    _emit_stmt(
                        child,
                        indent + 4,
                        return_type=return_type,
                        signed_vars=signed_vars,
                    )
                )
            lines.append(f"{pad}    break;")
            lines.append(f"{pad}  }}")
        if stmt.default_body:
            lines.append(f"{pad}  default: {{")
            for child in stmt.default_body:
                lines.extend(
                    _emit_stmt(
                        child,
                        indent + 4,
                        return_type=return_type,
                        signed_vars=signed_vars,
                    )
                )
            lines.append(f"{pad}    break;")
            lines.append(f"{pad}  }}")
        lines.append(f"{pad}}}")
        return lines
    if isinstance(stmt, ForLoop):
        var = stmt.var
        start = _emit_idx(stmt.start)
        stop = _emit_idx(stmt.stop)
        inner_signed = signed_vars | {var} if stmt.signed else signed_vars - {var}
        if stmt.signed:
            init = f"int {var} = static_cast<int>({start})"
            cmp_op = (
                (">=" if stmt.inclusive else ">")
                if stmt.descending
                else ("<=" if stmt.inclusive else "<")
            )
            cond = f"{var} {cmp_op} static_cast<int>({stop})"
            step = f"--{var}" if stmt.descending else f"++{var}"
            lines = [f"{pad}for ({init}; {cond}; {step}) {{"]
            for child in stmt.body:
                lines.extend(
                    _emit_stmt(
                        child,
                        indent + 2,
                        return_type=return_type,
                        signed_vars=inner_signed,
                    )
                )
            lines.append(f"{pad}}}")
            return lines
        if stmt.descending and stmt.inclusive:
            # Guard against unsigned wraparound when stop == 0U while keeping
            # the loop empty when start < stop.
            stop_var = f"_{var}_stop"
            lines = [
                f"{pad}const unsigned {stop_var} = {stop};",
                f"{pad}for (unsigned {var} = {start}; {var} >= {stop_var}; --{var}) {{",
            ]
            for child in stmt.body:
                lines.extend(
                    _emit_stmt(
                        child,
                        indent + 2,
                        return_type=return_type,
                        signed_vars=inner_signed,
                    )
                )
            lines.append(f"{pad}  if ({var} == {stop_var}) break;")
            lines.append(f"{pad}}}")
            return lines
        init = f"unsigned {var} = {start}"
        cmp_op = ">" if stmt.descending else ("<=" if stmt.inclusive else "<")
        cond = f"{var} {cmp_op} {stop}"
        step = f"--{var}" if stmt.descending else f"++{var}"
        lines = [f"{pad}for ({init}; {cond}; {step}) {{"]
        for child in stmt.body:
            lines.extend(
                _emit_stmt(
                    child,
                    indent + 2,
                    return_type=return_type,
                    signed_vars=inner_signed,
                )
            )
        lines.append(f"{pad}}}")
        return lines
    raise TypeError(f"unsupported RecurrenceStmt: {type(stmt).__name__}")


def _emit_func(func: RecurrenceFunc, qualifier: str) -> list[str]:
    params = ", ".join(_emit_param(p) for p in func.params)
    prefix = f"{qualifier} " if qualifier else ""
    noexcept_suffix = " noexcept" if func.noexcept else ""
    lines = [f"{prefix}{func.return_type} {func.name}({params}){noexcept_suffix} {{"]
    for stmt in func.body:
        lines.extend(_emit_stmt(stmt, 2, return_type=func.return_type))
    lines.append("}")
    return lines


def _ensure_internal_linkage(qualifier: str) -> str:
    """Give CUDA functions internal linkage when paired with ``static`` tables."""
    tokens = qualifier.split()
    return qualifier if "static" in tokens else f"static {qualifier}"


def emit_recurrence_module_cpp(
    module: RecurrenceModule,
    *,
    device_qualifier: str = "inline",
    public_qualifier: str | None = None,
) -> str:
    """Lower a ``RecurrenceModule`` AST into clean C++ or CUDA source text."""
    pub_qual = device_qualifier if public_qualifier is None else public_qualifier
    is_cuda = "__device__" in device_qualifier
    # NVCC 12.9 on Blackwell (sm_120) miscompiles `static __device__ constexpr`
    # arrays when accessed from `__noinline__` device functions, silently
    # returning corrupted table entries. Place CUDA lookup tables in explicit
    # constant memory (`static __device__ __constant__`) under `__CUDACC__`
    # while keeping `static constexpr` for host-C++ compilation tests.
    has_tables = bool(module.int_tables or module.double_tables)
    detail_qual = (
        _ensure_internal_linkage(device_qualifier)
        if is_cuda and has_tables
        else device_qualifier
    )
    if is_cuda and has_tables:
        pub_qual = _ensure_internal_linkage(pub_qual)
    lines: list[str] = ["namespace detail {"]
    for name, value in module.constants:
        lines.append(f"inline constexpr double {name} = {_emit_float(value)};")
    if is_cuda and has_tables:
        lines.extend(
            [
                "#ifdef __CUDACC__",
                "#define GENERATIVEQC_RECURRENCE_TABLE static __device__ __constant__",
                "#else",
                "#define GENERATIVEQC_RECURRENCE_TABLE static constexpr",
                "#endif",
            ]
        )
    table_qual = "GENERATIVEQC_RECURRENCE_TABLE" if is_cuda else "inline constexpr"
    for table in module.int_tables:
        cols = len(table.rows[0])
        lines.append(
            f"{table_qual} unsigned {table.name}[{len(table.rows)}][{cols}] = {{"
        )
        for row in table.rows:
            for v in row:
                if v < 0:
                    raise ValueError(
                        f"StaticIntTable {table.name!r} requires non-negative "
                        f"unsigned entries, got {v}"
                    )
            entries = ", ".join(f"{v}U" for v in row)
            lines.append(f"    {{{entries}}},")
        lines.append("};")
    for dtable in module.double_tables:
        entries = ", ".join(_emit_float(v) for v in dtable.values)
        lines.append(
            f"{table_qual} double {dtable.name}[{len(dtable.values)}] = {{{entries}}};"
        )
    if is_cuda and has_tables:
        lines.append("#undef GENERATIVEQC_RECURRENCE_TABLE")
    for func in module.functions:
        if func.detail:
            lines.extend(_emit_func(func, detail_qual))
    lines.append("}  // namespace detail")
    for func in module.functions:
        if not func.detail:
            lines.extend(_emit_func(func, pub_qual))
    return "\n".join(lines)
