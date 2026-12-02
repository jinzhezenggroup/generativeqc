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
    CondExpr,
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
    PtrOffsetRef,
    RecurrenceFunc,
    RecurrenceModule,
    RecurrenceStmt,
    ReturnScalar,
    ReturnStruct,
    SwitchBoysDispatch,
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


def _emit_idx(expr: IdxExpr) -> str:
    if isinstance(expr, IdxConst):
        return f"{expr.value}U" if expr.value >= 0 else str(expr.value)
    if isinstance(expr, IdxVar):
        return expr.name
    if isinstance(expr, IdxArrayLoad):
        suffix = "".join(f"[{_emit_idx(i)}]" for i in expr.indices)
        return f"{expr.table}{suffix}"
    if isinstance(expr, IdxBinOp):
        return f"({_emit_idx(expr.left)} {expr.op} {_emit_idx(expr.right)})"
    if isinstance(expr, IdxMin):
        lhs = _emit_idx(expr.left)
        rhs = _emit_idx(expr.right)
        return f"({lhs} < {rhs} ? {lhs} : {rhs})"
    if isinstance(expr, IdxCastUnsigned):
        return f"static_cast<unsigned>({_emit_idx(expr.expr)})"
    raise TypeError(f"unsupported IdxExpr: {type(expr).__name__}")


def _emit_cond(expr: CondExpr) -> str:
    if isinstance(expr, IdxCmp):
        return f"({_emit_idx(expr.left)} {expr.op} {_emit_idx(expr.right)})"
    if isinstance(expr, ValCmp):
        return f"({_emit_val(expr.left)} {expr.op} {_emit_val(expr.right)})"
    if isinstance(expr, BoolVar):
        return expr.name
    if isinstance(expr, BoolConst):
        return "true" if expr.value else "false"
    if isinstance(expr, CondBinOp):
        return f"({_emit_cond(expr.left)} {expr.op} {_emit_cond(expr.right)})"
    raise TypeError(f"unsupported CondExpr: {type(expr).__name__}")


def _emit_float(value: float) -> str:
    if math.isnan(value):
        return "NAN"
    return (
        f"{value:.17g}"
        if "." in f"{value:.17g}" or "e" in f"{value:.17g}"
        else f"{value:.1f}"
    )


def _emit_val(expr: ValExpr) -> str:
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
        return f"({expr.op}{_emit_val(expr.operand)})"
    if isinstance(expr, ValBinOp):
        return f"({_emit_val(expr.left)} {expr.op} {_emit_val(expr.right)})"
    if isinstance(expr, ValSelect):
        return (
            f"({_emit_cond(expr.cond)} ? {_emit_val(expr.when_true)} "
            f": {_emit_val(expr.when_false)})"
        )
    if isinstance(expr, ValCall):
        args = ", ".join(_emit_arg(a) for a in expr.args)
        return f"{expr.callee}({args})"
    raise TypeError(f"unsupported ValExpr: {type(expr).__name__}")


def _emit_arg(
    arg: ValExpr | IdxExpr | CondExpr | TableSliceRef | PtrOffsetRef,
) -> str:
    if isinstance(arg, ValExpr):
        return _emit_val(arg)
    if isinstance(arg, IdxExpr):
        return _emit_idx(arg)
    if isinstance(arg, CondExpr):
        return _emit_cond(arg)
    if isinstance(arg, TableSliceRef):
        suffix = "".join(f"[{_emit_idx(i)}]" for i in arg.indices)
        return f"{arg.table}{suffix}"
    if isinstance(arg, PtrOffsetRef):
        return f"({arg.base} + {_emit_idx(arg.offset)})"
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
    if param.kind == "table":
        return f"double {pname}{dims}"
    if param.kind == "const_table":
        return f"const double {pname}{dims}"
    if param.kind == "double_ptr":
        return f"double* {pname}"
    if param.kind == "const_double_ptr":
        return f"const double* {pname}"
    if param.kind == "double_ref":
        return f"double& {pname}"
    raise ValueError(f"unsupported ParamSpec kind: {param.kind!r}")


def _emit_stmt(
    stmt: RecurrenceStmt,
    indent: int,
    *,
    return_type: str,
) -> list[str]:
    pad = " " * indent
    if isinstance(stmt, LocalIdx):
        qual = "const " if stmt.const else ""
        return [f"{pad}{qual}unsigned {stmt.name} = {_emit_idx(stmt.value)};"]
    if isinstance(stmt, LocalScalar):
        qual = "const " if stmt.const else ""
        return [f"{pad}{qual}double {stmt.name} = {_emit_val(stmt.value)};"]
    if isinstance(stmt, LocalArray):
        dims = "".join(f"[{d}]" for d in stmt.shape)
        return [f"{pad}double {stmt.name}{dims};"]
    if isinstance(stmt, LocalStruct):
        return [f"{pad}{stmt.type_name} {stmt.name}{{}};"]
    if isinstance(stmt, AssignScalar):
        return [f"{pad}{stmt.target} = {_emit_val(stmt.value)};"]
    if isinstance(stmt, AssignIdx):
        return [f"{pad}{stmt.target} = {_emit_idx(stmt.value)};"]
    if isinstance(stmt, AccumScalar):
        return [f"{pad}{stmt.target} += {_emit_val(stmt.value)};"]
    if isinstance(stmt, TableStore):
        suffix = "".join(f"[{_emit_idx(i)}]" for i in stmt.indices)
        return [f"{pad}{stmt.table}{suffix} = {_emit_val(stmt.value)};"]
    if isinstance(stmt, TableAccum):
        suffix = "".join(f"[{_emit_idx(i)}]" for i in stmt.indices)
        return [f"{pad}{stmt.table}{suffix} {stmt.op} {_emit_val(stmt.value)};"]
    if isinstance(stmt, TableFieldStore):
        return [
            f"{pad}{stmt.target}[{_emit_idx(stmt.index)}] = {_emit_val(stmt.value)};"
        ]
    if isinstance(stmt, CallStmt):
        args = ", ".join(_emit_arg(a) for a in stmt.args)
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
    if isinstance(stmt, ReturnScalar):
        if return_type == "void":
            return [f"{pad}return;"]
        return [f"{pad}return {_emit_val(stmt.value)};"]
    if isinstance(stmt, ReturnStruct):
        if isinstance(stmt.values, str):
            return [f"{pad}return {stmt.values};"]
        fields = ", ".join(_emit_val(v) for v in stmt.values)
        return [f"{pad}return {stmt.type_name}{{{fields}}};"]
    if isinstance(stmt, IfStmt):
        lines = [f"{pad}if ({_emit_cond(stmt.cond)}) {{"]
        for child in stmt.then_body:
            lines.extend(_emit_stmt(child, indent + 2, return_type=return_type))
        if stmt.else_body:
            lines.append(f"{pad}}} else {{")
            for child in stmt.else_body:
                lines.extend(_emit_stmt(child, indent + 2, return_type=return_type))
        lines.append(f"{pad}}}")
        return lines
    if isinstance(stmt, ForLoop):
        var = stmt.var
        start = _emit_idx(stmt.start)
        stop = _emit_idx(stmt.stop)
        if stmt.signed:
            init = f"int {var} = static_cast<int>({start})"
            cmp_op = (
                (">=" if stmt.inclusive else ">")
                if stmt.descending
                else ("<=" if stmt.inclusive else "<")
            )
            cond = f"{var} {cmp_op} static_cast<int>({stop})"
            step = f"--{var}" if stmt.descending else f"++{var}"
        else:
            init = f"unsigned {var} = {start}"
            cmp_op = (
                (">=" if stmt.inclusive else ">")
                if stmt.descending
                else ("<=" if stmt.inclusive else "<")
            )
            cond = f"{var} {cmp_op} {stop}"
            step = f"--{var}" if stmt.descending else f"++{var}"
        lines = [f"{pad}for ({init}; {cond}; {step}) {{"]
        for child in stmt.body:
            lines.extend(_emit_stmt(child, indent + 2, return_type=return_type))
        lines.append(f"{pad}}}")
        return lines
    raise TypeError(f"unsupported RecurrenceStmt: {type(stmt).__name__}")


def _emit_func(func: RecurrenceFunc, qualifier: str) -> list[str]:
    params = ", ".join(_emit_param(p) for p in func.params)
    prefix = f"{qualifier} " if qualifier else ""
    lines = [f"{prefix}{func.return_type} {func.name}({params}) {{"]
    for stmt in func.body:
        lines.extend(_emit_stmt(stmt, 2, return_type=func.return_type))
    lines.append("}")
    return lines


def emit_recurrence_module_cpp(
    module: RecurrenceModule,
    *,
    device_qualifier: str = "inline",
    public_qualifier: str | None = None,
) -> str:
    """Lower a ``RecurrenceModule`` AST into clean C++ or CUDA source text."""
    pub_qual = device_qualifier if public_qualifier is None else public_qualifier
    lines: list[str] = ["namespace detail {"]
    for name, value in module.constants:
        lines.append(f"inline constexpr double {name} = {_emit_float(value)};")
    for table in module.int_tables:
        cols = len(table.rows[0])
        lines.append(
            f"inline constexpr unsigned {table.name}[{len(table.rows)}][{cols}] = {{"
        )
        for row in table.rows:
            entries = ", ".join(f"{v}U" for v in row)
            lines.append(f"    {{{entries}}},")
        lines.append("};")
    for dtable in module.double_tables:
        entries = ", ".join(_emit_float(v) for v in dtable.values)
        lines.append(
            f"inline constexpr double {dtable.name}[{len(dtable.values)}] = {{{entries}}};"
        )
    for func in module.functions:
        if func.detail:
            lines.extend(_emit_func(func, device_qualifier))
    lines.append("}  // namespace detail")
    for func in module.functions:
        if not func.detail:
            lines.extend(_emit_func(func, pub_qual))
    return "\n".join(lines)
