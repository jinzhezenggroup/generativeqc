"""Fail-closed extraction of pinned Libxc C registration/default parameters.

This is not a C interpreter. Parameters come from the upstream copy-setter
contract or the audited constant initializer for Slater exchange. Parameter
layout, not external parameter display names, determines Maple binding names.
"""

from __future__ import annotations

import ast
import math
import re
import sys
from typing import Any, cast

C_BINDING_SEMANTICS = "libxc-c-copy-parameters/v1"
LDA_X_INITIALIZER_SEMANTICS = "libxc-c-lda-x-initializer/v1"
_IDENTIFIER = r"[A-Za-z_]\w*"


class CMetadataError(ValueError):
    """A registration needs semantics outside the audited extraction subset."""


def strip_c_comments(text: str) -> str:
    """Remove comments while preserving string literals and line boundaries."""
    return re.sub(
        r'"(?:\\.|[^"\\])*"|/\*.*?\*/|//[^\n]*',
        lambda match: (
            match[0] if match[0].startswith('"') else " " + "\n" * match[0].count("\n")
        ),
        text,
        flags=re.DOTALL,
    )


def split_fields(text: str) -> list[str]:
    """Split a C initializer at top-level commas; reject malformed nesting."""
    fields: list[str] = []
    stack: list[str] = []
    quote = escape = False
    start = 0
    for index, char in enumerate(text):
        if quote:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                quote = False
        elif char == '"':
            quote = True
        elif char in "([{":
            stack.append(char)
        elif char in ")]}":
            if not stack or stack.pop() != dict(zip(")]}", "([{", strict=True))[char]:
                raise CMetadataError("unbalanced C initializer")
        elif char == "," and not stack:
            field = text[start:index].strip()
            if not field:
                raise CMetadataError("empty C initializer field")
            fields.append(field)
            start = index + 1
    if quote or stack:
        raise CMetadataError("unterminated C initializer")
    if text[start:].strip():
        fields.append(text[start:].strip())
    return fields


def brace_body(text: str, start: int) -> tuple[str, int]:
    """Read a balanced brace group, returning its body and following offset."""
    if start >= len(text) or text[start] != "{":
        raise CMetadataError("expected C initializer brace")
    depth = 0
    quote = escape = False
    for index in range(start, len(text)):
        char = text[index]
        if quote:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                quote = False
        elif char == '"':
            quote = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if not depth:
                return text[start + 1 : index], index + 1
    raise CMetadataError("unterminated C brace group")


def constant_definitions(*sources: str) -> dict[str, str | None]:
    """Keep object macros only; conflicting definitions remain unresolved."""
    definitions: dict[str, str | None] = {}
    for raw_source in sources:
        source = raw_source.replace("\\\n", "")
        for name, raw_expression in re.findall(
            rf"^\s*#\s*define[ \t]+({_IDENTIFIER})[ \t]+([^\n]+)",
            source,
            flags=re.MULTILINE,
        ):
            expression = raw_expression.strip()
            if name in definitions and definitions[name] != expression:
                definitions[name] = None
            else:
                definitions[name] = expression
    return definitions


def constant_value(
    expression: str,
    definitions: dict[str, str | None],
    seen: tuple[str, ...] = (),
) -> int | float:
    """Evaluate bounded numeric C constants without eval or executing C.

    Integer division retains C truncation semantics. Numeric suffixes are
    removed only from decimal tokens, never from hexadecimal digits or names.
    """
    if len(expression) > 4096 or len(seen) > 32:
        raise CMetadataError("C constant exceeds the bounded expression limit")
    expression = re.sub(
        r"(?<![\w.])((?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)[lLfF]\b",
        r"\1",
        expression.strip(),
    )
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise CMetadataError(f"unsupported C constant: {expression}") from error
    if sum(1 for _ in ast.walk(tree)) > 128:
        raise CMetadataError("C constant exceeds the bounded AST limit")

    def visit(node: ast.AST) -> int | float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return cast("int | float", node.value)
        if isinstance(node, ast.Name):
            value = definitions.get(node.id)
            if node.id in seen or value is None:
                raise CMetadataError(
                    f"unknown, ambiguous or cyclic C constant: {node.id}"
                )
            return constant_value(value, definitions, (*seen, node.id))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if isinstance(left, int) and isinstance(right, int):
                    sign = -1 if (left < 0) != (right < 0) else 1
                    return sign * (abs(left) // abs(right))
                return left / right
        raise CMetadataError(f"unsupported C constant: {expression}")

    try:
        result = visit(tree.body)
        if not math.isfinite(result):
            raise CMetadataError("nonfinite C parameter")
    except (OverflowError, ZeroDivisionError) as error:
        raise CMetadataError("nonfinite or singular C parameter") from error
    return result


def array_values(text: str, name: str) -> list[str]:
    if not re.fullmatch(_IDENTIFIER, name):
        raise CMetadataError("parameter table is not a named array")
    matches = list(
        re.finditer(rf"\b{re.escape(name)}\s*(?:\[[^\]]*\])+\s*=\s*\{{", text)
    )
    if len(matches) != 1:
        raise CMetadataError(f"missing or ambiguous parameter array: {name}")
    body, _ = brace_body(text, matches[0].end() - 1)
    return split_fields(body)


def parameter_layout(
    text: str,
    type_name: str,
    definitions: dict[str, str | None],
    *,
    max_array_size: int = 32,
    allow_const_double: bool = True,
) -> list[tuple[str, int]]:
    """Extract scalar/double-array layout; reject mixed types and partial arrays."""
    if (
        isinstance(max_array_size, bool)
        or not isinstance(max_array_size, int)
        or max_array_size < 1
    ):
        raise ValueError("max_array_size must be a positive integer")
    layouts: list[list[tuple[str, int]]] = []
    for match in re.finditer(r"\btypedef\s+struct\s*\{", text):
        body, end = brace_body(text, match.end() - 1)
        declaration = re.match(rf"\s*({_IDENTIFIER})\s*;", text[end:])
        if declaration is None or declaration[1] != type_name:
            continue
        fields: list[tuple[str, int]] = []
        for raw_statement in body.split(";"):
            statement = raw_statement.strip()
            if not statement:
                continue
            declaration = re.fullmatch(
                (
                    r"(?:const\s+)?double\s+(.+)"
                    if allow_const_double
                    else r"double\s+(.+)"
                ),
                statement,
                re.DOTALL,
            )
            if declaration is None:
                raise CMetadataError("non-double parameter layout")
            for field in split_fields(declaration[1]):
                entry = re.fullmatch(rf"({_IDENTIFIER})\s*((?:\[[^\]]+\])*)", field)
                if entry is None:
                    raise CMetadataError("unsupported parameter field declaration")
                dimensions = [
                    constant_value(size, definitions)
                    for size in re.findall(r"\[([^\]]+)\]", entry[2])
                ]
                if len(dimensions) > 1 or any(
                    type(size) is not int or not 1 <= size <= max_array_size
                    for size in dimensions
                ):
                    raise CMetadataError("parameter array exceeds supported dimensions")
                fields.append(
                    (entry[1], cast("int", dimensions[0]) if dimensions else 0)
                )
        if len({name for name, _ in fields}) != len(fields):
            raise CMetadataError("duplicate parameter field")
        layouts.append(fields)
    if len(layouts) != 1:
        raise CMetadataError(f"missing or ambiguous parameter struct: {type_name}")
    return layouts[0]


def _lda_x_default(
    text: str, initializer: str, definitions: dict[str, str | None]
) -> str:
    """Bind the fixed Slater exchange coefficient, not the Xalpha variant.

    Recognize the complete straight-line initializer so changes to its control
    flow, storage or parameter assignments do not silently change the import.
    """
    if initializer != "lda_x_init" or parameter_layout(
        text, "lda_x_params", definitions
    ) != [("alpha", 0)]:
        raise CMetadataError("unsupported Slater exchange initializer contract")
    matches = list(
        re.finditer(
            r"\bstatic\s+void\s+lda_x_init\s*\(\s*xc_func_type\s*\*\s*p\s*\)\s*\{",
            text,
        )
    )
    if len(matches) != 1:
        raise CMetadataError("missing or ambiguous Slater exchange initializer")
    body, _ = brace_body(text, matches[0].end() - 1)
    pattern = (
        r"lda_x_params\*params;assert\(p!=NULL&&p->params==NULL\);"
        r"p->params=libxc_malloc\(sizeof\(lda_x_params\)\);"
        r"params=\(lda_x_params\*\)\(p->params\);"
        r"params->alpha=([^;{}]+);"
    )
    match = re.fullmatch(pattern, re.sub(r"\s+", "", body))
    if match is None:
        raise CMetadataError("unsupported Slater exchange initializer body")
    return repr(float(constant_value(match[1], definitions)))


def extract_registrations(
    c_source: str,
    maple_source: str,
    header_source: str,
    *,
    allow_hybrid_exchange: bool = False,
    allow_direct_cam: bool = False,
    allow_const_double: bool = True,
) -> list[dict[str, Any]]:
    """Extract each registration independently, retaining every rejection.

    Hybrid exchange owners remain blocked by default.  Build-time split-hybrid
    lowering may opt in only to global HYB_*_X owners whose exact-exchange
    coefficient is defined by Libxc's set_ext_params_*_exx contract.
    A separate named MethodIR point can opt in to the copy-CAM setter;
    this imports only semilocal energy, not the external exchange operators.
    """
    if type(allow_hybrid_exchange) is not bool:
        raise TypeError("allow_hybrid_exchange must be bool")
    if type(allow_direct_cam) is not bool:
        raise TypeError("allow_direct_cam must be bool")
    text, header = strip_c_comments(c_source), strip_c_comments(header_source)
    definitions = constant_definitions(header, text)
    prefixes = set(re.findall(rf"\b({_IDENTIFIER})\s*\*\s*params\s*;", maple_source))
    records: list[dict[str, Any]] = []
    for match in re.finditer(
        rf"\bconst\s+xc_func_info_type\s+xc_func_info_({_IDENTIFIER})\s*=\s*\{{", text
    ):
        record: dict[str, Any] = {
            "name": match[1].upper(),
            "binding_semantics": C_BINDING_SEMANTICS,
        }
        try:
            body, _ = brace_body(text, match.end() - 1)
            fields = split_fields(body)
            if len(fields) != 13:
                raise CMetadataError("unsupported xc_func_info_type layout")
            record["id"] = constant_value(fields[0], definitions)
            if type(record["id"]) is not int or record["id"] <= 0:
                raise CMetadataError("functional ID must be a positive integer")
            raw_family = fields[3]
            hybrid_exchange = (
                allow_hybrid_exchange
                and raw_family in ("XC_FAMILY_HYB_GGA", "XC_FAMILY_HYB_MGGA")
                and fields[1] == "XC_EXCHANGE"
            )
            direct_cam = (
                allow_direct_cam
                and raw_family in ("XC_FAMILY_HYB_GGA", "XC_FAMILY_HYB_MGGA")
                and fields[1] == "XC_EXCHANGE_CORRELATION"
                and "XC_FLAGS_HYB_CAM" in re.split(r"\s*\|\s*", fields[5])
            )
            if (
                raw_family not in ("XC_FAMILY_LDA", "XC_FAMILY_GGA", "XC_FAMILY_MGGA")
                and not hybrid_exchange
                and not direct_cam
            ):
                raise CMetadataError(
                    "non-semilocal family requires MethodIR composition"
                )
            # Match flag tokens rather than similarly named substrings.
            if "XC_FLAGS_3D" not in re.split(r"\s*\|\s*", fields[5]):
                raise CMetadataError("non-3D functional")
            if fields[1] not in (
                "XC_EXCHANGE",
                "XC_CORRELATION",
                "XC_EXCHANGE_CORRELATION",
            ):
                raise CMetadataError("non-XC functional (e.g. kinetic)")
            family = raw_family.removeprefix("XC_FAMILY_").lower()
            if hybrid_exchange or direct_cam:
                family = family.removeprefix("hyb_")
            record.update(
                family=family, kind=fields[1].removeprefix("XC_"), flags=fields[5]
            )
            workers = ["NULL", "NULL", "NULL"]
            workers[("lda", "gga", "mgga").index(family)] = f"&work_{family}"
            if fields[10:] != workers:
                raise CMetadataError("custom or absent Libxc worker")
            if not fields[7].startswith("{") or not fields[7].endswith("}"):
                raise CMetadataError(
                    "external parameter contract is not an initializer"
                )
            params = split_fields(fields[7][1:-1])
            if len(params) != 5:
                raise CMetadataError("unsupported external parameter contract")
            count = constant_value(params[0], definitions)
            if type(count) is not int or not 0 <= count <= 256:
                raise CMetadataError("external parameter count exceeds supported bound")
            threshold = float(constant_value(fields[6], definitions))
            if threshold < 0:
                raise CMetadataError("negative density threshold")
            bindings: dict[str, Any] = {
                "p_a_dens_threshold": repr(threshold),
                "p_a_zeta_threshold": repr(sys.float_info.epsilon),
            }
            record["parameter_setter"] = params[4]
            if count:
                setter = params[4]
                if hybrid_exchange:
                    if setter not in ("set_ext_params_exx", "set_ext_params_cpy_exx"):
                        raise CMetadataError(
                            f"split hybrid exchange requires global exact-exchange setter: {setter}"
                        )
                elif direct_cam:
                    if setter != "set_ext_params_cpy_cam":
                        raise CMetadataError(
                            f"direct CAM requires the copy-CAM setter: {setter}"
                        )
                elif setter != "set_ext_params_cpy":
                    raise CMetadataError(f"custom parameter setter: {setter}")
                if len(prefixes) != 1:
                    raise CMetadataError("missing or ambiguous Maple parameter prefix")
                names = array_values(text, params[1])
                values = [
                    constant_value(item, definitions)
                    for item in array_values(text, params[3])
                ]
                if len(names) != count or len(values) != count:
                    raise CMetadataError(
                        "parameter array length does not match registration"
                    )
                copy_count = count - 1 if hybrid_exchange else count
                if hybrid_exchange:
                    record["exact_exchange_parameter"] = repr(float(values[-1]))
                if direct_cam:
                    if names[-3:] != ['"_alpha"', '"_beta"', '"_omega"']:
                        raise CMetadataError(
                            "copy-CAM requires the alpha/beta/omega suffix"
                        )
                    copy_count = count - 3
                    for name, value in zip(
                        ("alpha", "beta", "omega"), values[-3:], strict=True
                    ):
                        bindings[f"p_a_cam_{name}"] = repr(float(value))
                layout = parameter_layout(
                    text + "\n" + header,
                    next(iter(prefixes)),
                    definitions,
                    max_array_size=copy_count if hybrid_exchange else 32,
                    allow_const_double=allow_const_double,
                )
                offset = 0
                for field, size in layout:
                    if offset == copy_count:
                        break
                    width = size or 1
                    if offset + width > copy_count:
                        raise CMetadataError("partial parameter array copy")
                    packed = [
                        repr(float(value)) for value in values[offset : offset + width]
                    ]
                    bindings[f"params_a_{field}"] = packed if size else packed[0]
                    if size:
                        # Libxc Maple supports both array and flattened C-field spellings.
                        for index, value in enumerate(packed):
                            bindings[f"params_a_{field}_{index}_"] = value
                    offset += width
                if offset != copy_count:
                    raise CMetadataError("parameter struct is smaller than copy count")
            elif direct_cam or any(value != "NULL" for value in params[1:]):
                raise CMetadataError("nonempty zero-parameter contract")
            elif record["name"] == "LDA_X" and prefixes == {"lda_x_params"}:
                bindings["params_a_alpha"] = _lda_x_default(
                    text, fields[8], definitions
                )
                record["binding_semantics"] = LDA_X_INITIALIZER_SEMANTICS
            record.update(bindings=bindings, metadata_status="bound")
        except CMetadataError as error:
            record.update(metadata_status="blocked", reason=str(error))
        records.append(record)
    return records
