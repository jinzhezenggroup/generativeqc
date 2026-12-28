"""Audit native source for avoidable high-order scalar contraction patterns."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

SOURCE_SUFFIXES = frozenset(
    {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".cu", ".cuh"}
)
DEFAULT_EXCLUDES = ("src/xtb/native",)
_TYPE = (
    r"(?:const\s+)?(?:"
    r"(?:std::)?(?:size_t|u?int(?:8|16|32|64)_t)|"
    r"unsigned(?:\s+\w+)?|int|long(?:\s+\w+)?|auto)"
)
_FOR = re.compile(r"\bfor\s*\(")
_LOOP_VAR = re.compile(_TYPE + r"\s+([A-Za-z_]\w*)\s*=")
_CONSTANT_BOUND = re.compile(
    r"\b(?P<variable>[A-Za-z_]\w*)\s*(?P<op><=|<)\s*(?P<bound>\d+)\b"
)
_ALIAS = re.compile(_TYPE + r"\s+([A-Za-z_]\w*)\s*=\s*([^;]+);")
_ACCESS = re.compile(r"[A-Za-z_]\w*(?:(?:\.|->)[A-Za-z_]\w*)*\s*\[([^\[\]]+)\]")
_REDUCTION = re.compile(
    r"(?P<lhs>[A-Za-z_][^;=\n]*?)\s*(?P<op>\+=|-=)\s*(?P<rhs>[^;]+);"
)
_CALL = re.compile(r"\b[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*\s*\(")


@dataclass(frozen=True)
class LoopSpan:
    start: int
    end: int
    body_start: int
    body_end: int
    variable: str | None
    constant_extent: int | None = None
    depth: int = 1


@dataclass(frozen=True)
class LoopFinding:
    path: str
    line: int
    depth: int
    variables: tuple[str, ...]
    effective_depth: int
    constant_variables: tuple[str, ...]
    classification: str
    recommendation: str
    lhs: str | None = None


def _mask_comments_and_literals(text: str, *, literal_mask: str = " ") -> str:
    """Keep offsets intact; callers may mark literals to preserve their identity."""
    chars = list(text)
    out = list(text)
    index = 0
    state = "normal"
    quote = ""
    while index < len(chars):
        char = chars[index]
        following = chars[index + 1] if index + 1 < len(chars) else ""
        if state == "normal":
            if char == "/" and following == "/":
                out[index] = out[index + 1] = " "
                index += 2
                state = "line-comment"
                continue
            if char == "/" and following == "*":
                out[index] = out[index + 1] = " "
                index += 2
                state = "block-comment"
                continue
            if char in {'"', "'"}:
                quote = char
                out[index] = literal_mask
                index += 1
                state = "literal"
                continue
            index += 1
            continue
        if state == "line-comment":
            if char == "\n":
                state = "normal"
            else:
                out[index] = " "
            index += 1
            continue
        if state == "block-comment":
            if char == "*" and following == "/":
                out[index] = out[index + 1] = " "
                index += 2
                state = "normal"
            else:
                if char != "\n":
                    out[index] = " "
                index += 1
            continue
        if char == "\\":
            out[index] = literal_mask
            if index + 1 < len(chars) and chars[index + 1] != "\n":
                out[index + 1] = literal_mask
            index += 2
        elif char == quote:
            out[index] = literal_mask
            index += 1
            state = "normal"
        else:
            if char != "\n":
                out[index] = literal_mask
            index += 1
    return "".join(out)


def _matching(text: str, opening: int, left: str, right: str) -> int:
    depth = 0
    for index in range(opening, len(text)):
        if text[index] == left:
            depth += 1
        elif text[index] == right:
            depth -= 1
            if depth == 0:
                return index
    return -1


def _skip_space(text: str, index: int) -> int:
    while index < len(text) and text[index].isspace():
        index += 1
    return index


def _keyword_at(text: str, index: int, keyword: str) -> bool:
    if not text.startswith(keyword, index):
        return False
    following = index + len(keyword)
    return following >= len(text) or not (
        text[following].isalnum() or text[following] == "_"
    )


def _statement_end(text: str, index: int) -> int:
    index = _skip_space(text, index)
    if index >= len(text):
        return len(text)
    if text[index] == "{":
        closing = _matching(text, index, "{", "}")
        return len(text) if closing < 0 else closing + 1
    for keyword in ("for", "while", "if", "switch"):
        if not _keyword_at(text, index, keyword):
            continue
        opening = text.find("(", index)
        closing = _matching(text, opening, "(", ")")
        if closing < 0:
            return len(text)
        end = _statement_end(text, closing + 1)
        if keyword == "if":
            alternative = _skip_space(text, end)
            if _keyword_at(text, alternative, "else"):
                end = _statement_end(text, alternative + len("else"))
        return end
    parentheses = brackets = braces = 0
    for position in range(index, len(text)):
        char = text[position]
        if char == "(":
            parentheses += 1
        elif char == ")":
            parentheses -= 1
        elif char == "[":
            brackets += 1
        elif char == "]":
            brackets -= 1
        elif char == "{":
            braces += 1
        elif char == "}":
            if braces == 0:
                return position
            braces -= 1
        elif char == ";" and parentheses == brackets == braces == 0:
            return position + 1
    return len(text)


def _constant_extent(header: str, variable: str | None) -> int | None:
    if variable is None:
        return None
    init = re.search(rf"\b{re.escape(variable)}\s*=\s*(\d+)\b", header)
    condition = _CONSTANT_BOUND.search(header)
    if init is None or condition is None or condition.group("variable") != variable:
        return None
    start = int(init.group(1))
    bound = int(condition.group("bound"))
    extent = bound - start + (1 if condition.group("op") == "<=" else 0)
    return extent if 0 <= extent <= 64 else None


def _loop_spans(text: str) -> tuple[str, list[LoopSpan]]:
    clean = _mask_comments_and_literals(text)
    loops: list[LoopSpan] = []
    for match in _FOR.finditer(clean):
        opening = clean.find("(", match.start())
        closing = _matching(clean, opening, "(", ")")
        if closing < 0:
            continue
        body_start = _skip_space(clean, closing + 1)
        body_end = _statement_end(clean, body_start)
        header = clean[opening + 1 : closing]
        variable_match = _LOOP_VAR.search(header)
        variable = variable_match.group(1) if variable_match else None
        loops.append(
            LoopSpan(
                match.start(),
                body_end,
                body_start,
                body_end,
                variable,
                _constant_extent(header, variable),
            )
        )
    resolved: list[LoopSpan] = []
    for loop in loops:
        depth = 1 + sum(
            parent.start < loop.start
            and parent.body_start <= loop.start < parent.body_end
            for parent in loops
        )
        resolved.append(
            LoopSpan(
                loop.start,
                loop.end,
                loop.body_start,
                loop.body_end,
                loop.variable,
                loop.constant_extent,
                depth,
            )
        )
    return clean, resolved


def _dependencies(
    expression: str,
    loop_variables: tuple[str, ...],
    aliases: dict[str, str],
    seen: frozenset[str] = frozenset(),
) -> frozenset[str]:
    result = {
        variable
        for variable in loop_variables
        if re.search(rf"\b{re.escape(variable)}\b", expression)
    }
    for name in set(re.findall(r"\b[A-Za-z_]\w*\b", expression)):
        if name in aliases and name not in seen:
            result.update(
                _dependencies(
                    expression=aliases[name],
                    loop_variables=loop_variables,
                    aliases=aliases,
                    seen=seen | {name},
                )
            )
    return frozenset(result)


def _access_indices(
    expression: str,
    aliases: dict[str, str],
    seen: frozenset[str] = frozenset(),
) -> list[str]:
    result = [match.group(1) for match in _ACCESS.finditer(expression)]
    for name in set(re.findall(r"\b[A-Za-z_]\w*\b", expression)):
        if name in aliases and name not in seen:
            result.extend(_access_indices(aliases[name], aliases, seen | {name}))
    return result


def _call_dependencies(
    expression: str,
    loop_variables: tuple[str, ...],
    aliases: dict[str, str],
) -> list[frozenset[str]]:
    """Return loop-index dependencies carried through opaque helper calls."""

    result: list[frozenset[str]] = []
    for match in _CALL.finditer(expression):
        opening = match.end() - 1
        closing = _matching(expression, opening, "(", ")")
        if closing < 0:
            continue
        dependencies = _dependencies(
            expression[opening + 1 : closing], loop_variables, aliases
        )
        if dependencies:
            result.append(dependencies)
    return result


def _pure_product(
    expression: str,
    aliases: dict[str, str],
    seen: frozenset[str] = frozenset(),
) -> bool:
    """Admit only products; coupled denominators and opaque aliases stay reports."""
    if _CALL.search(expression):
        return False
    # Arithmetic inside one tensor index does not change the product algebra.
    scalar = _ACCESS.sub("value", expression)
    if re.fullmatch(r"[\w\s.*()]+", scalar) is None:
        return False
    for name in set(re.findall(r"\b[A-Za-z_]\w*\b", scalar)):
        if name in aliases and (
            name in seen or not _pure_product(aliases[name], aliases, seen | {name})
        ):
            return False
    return True


def _matrix_chain_lhs(
    body: str,
    context: str,
    loop_variables: tuple[str, ...],
) -> str | None:
    # Conditional/coupled iteration domains are not an ordinary matrix chain.
    if re.search(r"\b(if|while|switch|do|break|continue|return|goto)\b", context):
        return None
    for loop in _FOR.finditer(context):
        opening = context.find("(", loop.start())
        closing = _matching(context, opening, "(", ")")
        header = context[opening + 1 : closing]
        variable = _LOOP_VAR.search(header)
        if closing < 0 or variable is None:
            return None
        if any(
            name != variable.group(1) and re.search(rf"\b{re.escape(name)}\b", header)
            for name in loop_variables
        ):
            return None
    aliases = {match.group(1): match.group(2) for match in _ALIAS.finditer(context)}
    for reduction in _REDUCTION.finditer(body):
        lhs = reduction.group("lhs").strip()
        rhs = reduction.group("rhs")
        if not _pure_product(rhs, aliases):
            continue
        lhs_dependencies = _dependencies(lhs, loop_variables, aliases)
        rhs_dependencies = _dependencies(rhs, loop_variables, aliases)
        access_dependencies = [
            _dependencies(index, loop_variables, aliases)
            for index in _access_indices(rhs, aliases)
        ]
        access_dependencies = [item for item in access_dependencies if item]
        rank2_accesses = [item for item in access_dependencies if len(item) <= 2]
        if (
            len(lhs_dependencies) == 2
            and len(rhs_dependencies) >= 4
            and len(rank2_accesses) >= 3
            and set().union(*rank2_accesses) >= set(loop_variables[-4:])
            and not any(len(item) >= 3 for item in access_dependencies)
        ):
            return lhs
    return None


def _classify_high_order(
    body: str,
    context: str,
    variables: tuple[str, ...],
    dynamic_variables: tuple[str, ...],
    constant_variables: tuple[str, ...],
    minimum_depth: int,
) -> tuple[str, str, str | None]:
    matrix_lhs = _matrix_chain_lhs(body, context, dynamic_variables)
    if matrix_lhs is not None:
        return (
            "matrix-chain-candidate",
            "rewrite through TensorIR or shared dense linear algebra; symbolic degree is reducible",
            matrix_lhs,
        )

    aliases = {match.group(1): match.group(2) for match in _ALIAS.finditer(context)}
    for reduction in _REDUCTION.finditer(body):
        lhs = reduction.group("lhs").strip()
        rhs = reduction.group("rhs")
        lhs_dependencies = _dependencies(lhs, dynamic_variables, aliases)
        rhs_dependencies = _dependencies(rhs, dynamic_variables, aliases)
        access_dependencies = [
            _dependencies(index, dynamic_variables, aliases)
            for index in _access_indices(rhs, aliases)
        ]
        access_dependencies = [item for item in access_dependencies if item]
        call_dependencies = _call_dependencies(rhs, dynamic_variables, aliases)
        if len(lhs_dependencies) >= 4 and (
            any(len(item) >= 4 for item in access_dependencies)
            or any(len(item) >= 4 for item in call_dependencies)
        ):
            return (
                "high-rank-output-materialization",
                "inspect whether producer/consumer fusion can remove a full high-rank permutation or symmetrization pass",
                lhs,
            )
        if len(rhs_dependencies) >= 4 and any(
            len(item) >= 3 for item in access_dependencies
        ):
            return (
                "high-rank-source-contraction",
                "inspect provider/factorization or fuse-consume ownership; formal scaling is not assumed reducible",
                lhs,
            )

    if constant_variables and len(set(dynamic_variables)) < minimum_depth:
        return (
            "fixed-extent-inner-loop",
            "treat fixed small dimensions as constant factors; consider unrolling/fusion before calling this a scaling hotspot",
            None,
        )
    return (
        "high-order-loop",
        "profile and inspect algebra before choosing a rewrite; no reducibility proof is available",
        None,
    )


def audit_text(
    text: str,
    *,
    path: str = "<memory>",
    minimum_depth: int = 4,
) -> tuple[LoopFinding, ...]:
    """Return leaf high-order loop nests and classify avoidable matrix chains."""

    if minimum_depth < 2:
        raise ValueError("minimum_depth must be at least two")
    clean, loops = _loop_spans(text)
    leaves = [
        loop
        for loop in loops
        if loop.depth >= minimum_depth
        and not any(
            child.start > loop.start and child.end <= loop.end for child in loops
        )
    ]
    findings: list[LoopFinding] = []
    for inner in leaves:
        parents = sorted(
            (
                loop
                for loop in loops
                if loop.start < inner.start
                and loop.body_start <= inner.start < loop.body_end
            ),
            key=lambda loop: loop.start,
        )
        chain = parents + [inner]
        variables = tuple(loop.variable for loop in chain if loop.variable is not None)
        constant_variables = tuple(
            loop.variable
            for loop in chain
            if loop.variable is not None and loop.constant_extent is not None
        )
        dynamic_variables = tuple(
            loop.variable
            for loop in chain
            if loop.variable is not None and loop.constant_extent is None
        )
        body = clean[inner.body_start : inner.body_end]
        context = clean[chain[-minimum_depth].start : inner.body_end]
        classification, recommendation, lhs = _classify_high_order(
            body,
            context,
            variables,
            dynamic_variables,
            constant_variables,
            minimum_depth,
        )
        findings.append(
            LoopFinding(
                path=path,
                line=text.count("\n", 0, inner.start) + 1,
                depth=inner.depth,
                variables=variables,
                effective_depth=len(set(dynamic_variables)),
                constant_variables=constant_variables,
                classification=classification,
                recommendation=recommendation,
                lhs=lhs,
            )
        )
    return tuple(findings)


def audit_tree(
    source_root: Path,
    *,
    minimum_depth: int = 4,
    excludes: tuple[str, ...] = (),
) -> tuple[int, tuple[LoopFinding, ...]]:
    root = source_root.resolve()
    scanned = 0
    findings: list[LoopFinding] = []
    paths = sorted(
        candidate
        for candidate in root.rglob("*")
        if candidate.suffix in SOURCE_SUFFIXES
    )
    for path in paths:
        relative = path.relative_to(root.parent).as_posix()
        if any(
            relative == prefix or relative.startswith(prefix + "/")
            for prefix in excludes
        ):
            continue
        scanned += 1
        findings.extend(
            audit_text(
                path.read_text(errors="replace"),
                path=relative,
                minimum_depth=minimum_depth,
            )
        )
    return scanned, tuple(findings)


def audit_tensor_ir_contractions() -> list[dict[str, object]]:
    """Collect exact algebraic work & canonicalization metrics from canonical TensorIRs.

    Unlike lexical C++ loop scanning, these counts come directly from the
    compiler's exact TensorIR graphs and complexity analyzer.
    """
    python_dir = str(Path(__file__).resolve().parents[1] / "python")
    if python_dir not in sys.path:
        sys.path.insert(0, python_dir)

    import generativeqc_compiler  # noqa: F401
    from generative_compiler.tensor import reassociate_einsums, transpose_program
    from generative_compiler.tensor.complexity import analyze_complexity
    from generative_compiler.tensor.optimize import optimize, rewrite
    from generativeqc_compiler.cc import (
        doubles,
        lambda_equations,
        uccsd_equations,
    )
    from generativeqc_compiler.cc import equations as rccsd_equations

    lams = lambda_equations.build_lambda_programs(2, 3)
    # Audit the pre-optimize DF-Lambda transpose IR (matching the other unoptimized
    # inputs) rather than retained_response_programs()["transpose"], which already
    # runs optimize(..., allow_algebraic_contraction_rewrites=True) to a fixed point.
    dfl_primal = doubles.build_ccsd_program(
        2,
        3,
        form="shared",
        diagnostics=False,
        external_virtual_correction=True,
    )
    dfl_transpose = reassociate_einsums(
        transpose_program(
            dfl_primal,
            lambda_equations.RESIDUALS,
            inputs=lambda_equations.AMPLITUDES,
        ).program,
        max_intermediate_axes={"virtual": 2},
    )
    programs = (
        ("rccsd", rccsd_equations.build_program(2, 3)),
        ("lambda_primal", lams.primal),
        ("lambda_residual_vjp", lams.residual_vjp.program),
        ("lambda_residual_jvp", lams.residual_jvp.program),
        ("df_lambda_transpose", dfl_transpose),
        ("uccsd", uccsd_equations.build_program(2, 1, 3, 4)),
    )
    rows: list[dict[str, object]] = []
    for name, program in programs:
        without_canon = rewrite(
            optimize(
                program,
                reassociate_contractions=True,
                disabled_passes=("contraction_canonicalization",),
            ),
            "exact_cse",
        )
        optimized = optimize(program, reassociate_contractions=True)
        before_einsums = sum(1 for n in without_canon.live_nodes if n.op == "einsum")
        after_einsums = sum(1 for n in optimized.live_nodes if n.op == "einsum")
        before_transposes = sum(
            1 for n in without_canon.live_nodes if n.op == "transpose"
        )
        after_transposes = sum(1 for n in optimized.live_nodes if n.op == "transpose")
        complexity = analyze_complexity(optimized).summary_payload()
        rows.append(
            {
                "program": name,
                "einsums_before": before_einsums,
                "einsums_after": after_einsums,
                "einsums_eliminated": before_einsums - after_einsums,
                "transposes_before": before_transposes,
                "transposes_after": after_transposes,
                "max_work_degree": complexity["max_work_degree"],
                "max_storage_degree": complexity["max_storage_degree"],
            }
        )
    return rows


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path("src"))
    parser.add_argument("--minimum-depth", type=int, default=4)
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--include-vendored", action="store_true")
    parser.add_argument("--include-tensor-ir", action="store_true")
    parser.add_argument("--fail-on-matrix-chain", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument(
        "--json-output",
        type=Path,
        help="Also save the complete JSON report without repeating the scan.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    excludes = () if args.include_vendored else DEFAULT_EXCLUDES
    scanned, findings = audit_tree(
        args.source_root,
        minimum_depth=args.minimum_depth,
        excludes=excludes,
    )
    candidates = tuple(
        item for item in findings if item.classification == "matrix-chain-candidate"
    )
    classification_counts = dict(
        sorted(Counter(item.classification for item in findings).items())
    )
    tensor_ir_rows = audit_tensor_ir_contractions() if args.include_tensor_ir else None
    payload: dict[str, object] = {
        "schema": "generativeqc.native-complexity-audit.v2",
        "scanned_files": scanned,
        "classification_counts": classification_counts,
        "high_order_loops": [asdict(item) for item in findings],
        "matrix_chain_candidates": [asdict(item) for item in candidates],
    }
    if tensor_ir_rows is not None:
        payload["tensor_ir_contractions"] = tensor_ir_rows
    if args.json_output is not None or args.format == "json":
        serialized = json.dumps(payload, indent=2, sort_keys=True)
        if args.json_output is not None:
            args.json_output.write_text(serialized + "\n", encoding="utf-8")
        if args.format == "json":
            print(serialized)
    if args.format == "text":
        counts = ", ".join(
            f"{name}={count}" for name, count in classification_counts.items()
        )
        print(
            f"native complexity audit: {scanned} files, "
            f"{len(findings)} high-order loop nests" + (f"; {counts}" if counts else "")
        )
        if tensor_ir_rows is not None:
            saved = sum(int(row["einsums_eliminated"]) for row in tensor_ir_rows)
            print(
                f"tensor IR contraction audit: {len(tensor_ir_rows)} canonical programs, "
                f"{saved} duplicate contractions eliminated by contraction_canonicalization"
            )
        if not args.summary_only:
            for item in findings:
                suffix = f" -> {item.lhs}" if item.lhs is not None else ""
                print(
                    f"{item.path}:{item.line}: depth={item.depth} "
                    f"effective_depth={item.effective_depth} "
                    f"{item.classification}{suffix}"
                )
        if not findings:
            print("no high-order native loop nests found")
    if args.fail_on_matrix_chain and candidates:
        print(
            "avoidable rank-2 matrix-chain scalar reductions detected; "
            "use TensorIR/shared dense-linalg lowering",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
