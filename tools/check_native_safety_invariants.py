#!/usr/bin/env python3
"""Static safety-invariant ratchet for recurring native C++/CUDA defect classes.

Prevents regressions of three high-frequency defect patterns by enforcing use of
shared safety primitives in all new/modified native code under ``src/`` while
ratcheting pre-existing debt recorded in ``tools/native_safety_baseline.json``:

1. ``nan-max-abs``: ``acc = std::max(acc, std::abs(...))`` without a nearby
   finiteness check (``std::max(0.0, NaN) == 0.0`` silently defeats residual,
   replay, and stationarity gates). Use ``core::finite_max_abs`` or
   ``core::update_finite_max_abs`` from ``src/core/finite_reductions.hpp``.
2. ``gmres-default-budget``: local ``GmresOptions`` declarations in ``.cpp`` /
   ``.cu`` files that never bind ``max_workspace_bytes`` (silently capping at
   64 MiB). Use ``response::gmres_options_for_budget`` or ``.with_budget(...)``
   from ``src/response/native_gmres.hpp``.
3. ``undrained-cuda-async-stack-copy``: ``cudaMemcpyAsync`` referencing the
   address of a stack local (``&scalar``) without an unwind stream-drain RAII
   guard in scope. Use ``runtime::CudaAsyncCopyScope`` or
   ``runtime::CudaStreamDrainGuard`` from ``src/runtime/cuda_resources.cuh``.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import defaultdict
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = ROOT / "tools" / "native_safety_baseline.json"

SCAN_EXTENSIONS = {".hpp", ".cpp", ".cuh", ".cu"}
SKIP_DIR_FRAGMENTS = ("xtb/native/", "runtime/nvidia_host_api/")
PRIMITIVE_IMPL_FILES = {
    "src/core/finite_reductions.hpp",
    "src/runtime/cuda_resources.cuh",
    "src/response/native_gmres.hpp",
}

RULE_GUIDANCE = {
    "nan-max-abs": (
        "Use core::finite_max_abs / core::update_finite_max_abs "
        "(src/core/finite_reductions.hpp) instead of raw std::max(acc, std::abs(...))."
    ),
    "gmres-default-budget": (
        "Bind the caller memory budget with response::gmres_options_for_budget(...) "
        "or options.with_budget(...) (src/response/native_gmres.hpp)."
    ),
    "undrained-cuda-async-stack-copy": (
        "Use runtime::CudaAsyncCopyScope or declare runtime::CudaStreamDrainGuard "
        "(src/runtime/cuda_resources.cuh) after local host targets before cudaMemcpyAsync."
    ),
}

_NAN_MAX_ABS_RE = re.compile(
    r"(\b[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)?)\s*=\s*std::max\s*\(\s*\1\s*,\s*std::f?abs\("
)
_FINITE_GUARD_RE = re.compile(
    r"\b(?:std::)?isfinite\b|\bfinite\s*\(|\bfinite_max_abs\b|\bupdate_finite_max_abs\b"
)
_GMRES_DECL_RE = re.compile(r"\bGmresOptions\s+([a-zA-Z_]\w*)\s*(?:\{\s*\})?\s*;")
_STACK_ADDR_MEMCPY_RE = re.compile(r"cudaMemcpyAsync\s*\([^;]*&[a-zA-Z_]\w*")
_DRAIN_GUARD_RE = re.compile(
    r"\b(?:CudaStreamDrainGuard|CudaAsyncCopyScope|StreamSyncGuard|FailureDrain|"
    r"StreamDrainGuard|DrainGuard)\b"
)
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")


@dataclass(frozen=True)
class Finding:
    rule: str
    path: str
    line: int
    snippet: str


def strip_comments_preserve_lines(source: str) -> str:
    """Strip C/C++ comments while preserving exact 1-based line numbering."""

    def _replace_block(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    no_blocks = _BLOCK_COMMENT_RE.sub(_replace_block, source)
    return _LINE_COMMENT_RE.sub("", no_blocks)


def scan_source(rel_path: str, source: str) -> list[Finding]:
    """Scan a single C++/CUDA source string and return all safety findings."""
    findings: list[Finding] = []
    if rel_path in PRIMITIVE_IMPL_FILES:
        return findings

    cleaned = strip_comments_preserve_lines(source)
    lines = cleaned.splitlines()
    suffix = pathlib.Path(rel_path).suffix

    # 1. NaN-swallowing std::max(acc, std::abs/fabs(...)) reductions (including
    #    clang-format-wrapped multi-line assignments). Only a preceding finiteness
    #    check guards the input; a post-reduction isfinite(acc) check cannot
    #    detect NaNs already swallowed by std::max(0.0, NaN) == 0.0.
    for match in _NAN_MAX_ABS_RE.finditer(cleaned):
        idx = cleaned.count("\n", 0, match.start())
        window = "\n".join(lines[max(0, idx - 4) : idx + 1])
        if not _FINITE_GUARD_RE.search(window):
            findings.append(
                Finding("nan-max-abs", rel_path, idx + 1, lines[idx].strip())
            )

    # 2. Local GmresOptions without explicit budget binding (.cpp / .cu).
    if suffix in {".cpp", ".cu"}:
        for idx, line in enumerate(lines):
            match = _GMRES_DECL_RE.search(line)
            if match:
                var = match.group(1)
                window = "\n".join(lines[idx : min(len(lines), idx + 25)])
                if (
                    f"{var}.max_workspace_bytes" not in window
                    and f"{var}.with_budget" not in window
                    and "gmres_options_for_budget" not in window
                ):
                    findings.append(
                        Finding("gmres-default-budget", rel_path, idx + 1, line.strip())
                    )

    # 3. cudaMemcpyAsync taking address of a local without a drain guard in scope.
    if suffix in {".cu", ".cuh", ".cpp"}:
        for idx, line in enumerate(lines):
            if "cudaMemcpyAsync" in line:
                stmt = " ".join(lines[idx : min(len(lines), idx + 4)])
                if _STACK_ADDR_MEMCPY_RE.search(stmt):
                    window = "\n".join(lines[max(0, idx - 80) : idx + 1])
                    if not _DRAIN_GUARD_RE.search(window):
                        findings.append(
                            Finding(
                                "undrained-cuda-async-stack-copy",
                                rel_path,
                                idx + 1,
                                line.strip(),
                            )
                        )

    return findings


def iter_source_files(repo_root: pathlib.Path) -> list[pathlib.Path]:
    """Return sorted native C++/CUDA files under ``src/`` eligible for scanning."""
    src_root = repo_root / "src"
    if not src_root.is_dir():
        return []
    result: list[pathlib.Path] = []
    for path in sorted(src_root.rglob("*")):
        if path.suffix not in SCAN_EXTENSIONS or not path.is_file():
            continue
        rel_src = path.relative_to(src_root).as_posix()
        if any(fragment in rel_src for fragment in SKIP_DIR_FRAGMENTS):
            continue
        if path.name.startswith("generated_"):
            continue
        result.append(path)
    return result


def scan_repository(repo_root: pathlib.Path) -> list[Finding]:
    """Scan all eligible files under ``repo_root/src``."""
    all_findings: list[Finding] = []
    for path in iter_source_files(repo_root):
        rel = path.relative_to(repo_root).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        all_findings.extend(scan_source(rel, text))
    return all_findings


def summarize_counts(findings: list[Finding]) -> dict[str, dict[str, int]]:
    """Aggregate findings into deterministic ``{rule: {path: count}}`` maps."""
    counts: dict[str, dict[str, int]] = {
        rule: defaultdict(int) for rule in RULE_GUIDANCE
    }
    for item in findings:
        counts[item.rule][item.path] += 1
    return {
        rule: dict(sorted(path_counts.items()))
        for rule, path_counts in sorted(counts.items())
    }


def evaluate_ratchet(
    findings: list[Finding],
    baseline: dict[str, dict[str, int]],
    *,
    strict: bool = False,
    check_tight: bool = False,
) -> tuple[list[str], list[str]]:
    """Compare observed counts against a shrink-only per-file baseline.

    Returns ``(errors, info_messages)``. Any new file or count increase above
    the baseline produces an error; count decreases pass (and emit an info note,
    or an error when ``check_tight=True``).
    """
    observed = summarize_counts(findings)
    by_rule_path: dict[tuple[str, str], list[Finding]] = defaultdict(list)
    for item in findings:
        by_rule_path[(item.rule, item.path)].append(item)

    errors: list[str] = []
    notes: list[str] = []

    if strict:
        for item in findings:
            errors.append(
                f"[{item.rule}] {item.path}:{item.line}: {item.snippet}\n"
                f"  -> {RULE_GUIDANCE[item.rule]}"
            )
        return errors, notes

    for rule in sorted(RULE_GUIDANCE):
        obs_map = observed.get(rule, {})
        base_map = baseline.get(rule, {})
        for path in sorted(set(obs_map) | set(base_map)):
            obs_count = obs_map.get(path, 0)
            base_count = base_map.get(path, 0)
            if obs_count > base_count:
                examples = by_rule_path[(rule, path)]
                lines_str = ", ".join(str(e.line) for e in examples[:5])
                errors.append(
                    f"[{rule}] {path}: {obs_count} > baseline {base_count} "
                    f"(lines: {lines_str})\n  -> {RULE_GUIDANCE[rule]}"
                )
            elif obs_count < base_count:
                msg = (
                    f"[{rule}] {path}: reduced from baseline {base_count} -> {obs_count} "
                    f"(run tools/check_native_safety_invariants.py --update-baseline to tighten)"
                )
                if check_tight:
                    errors.append(msg)
                else:
                    notes.append(msg)
    return errors, notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=ROOT)
    parser.add_argument("--baseline", type=pathlib.Path, default=DEFAULT_BASELINE)
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Write the current observed per-file counts to the baseline JSON file.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on every finding without consulting the baseline.",
    )
    parser.add_argument(
        "--check-tight",
        action="store_true",
        help="Fail if baseline counts exceed observed counts.",
    )
    args = parser.parse_args(argv)

    findings = scan_repository(args.root)
    if args.update_baseline:
        payload = {
            "schema_version": 1,
            "rules": summarize_counts(findings),
        }
        args.baseline.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        totals = {r: sum(m.values()) for r, m in payload["rules"].items()}
        print(f"Updated {args.baseline}: {totals}")
        return 0

    baseline: dict[str, dict[str, int]] = {}
    if not args.strict:
        if not args.baseline.is_file():
            print(f"ERROR: baseline file not found: {args.baseline}", file=sys.stderr)
            return 2
        data = json.loads(args.baseline.read_text(encoding="utf-8"))
        baseline = data.get("rules", {})

    errors, notes = evaluate_ratchet(
        findings, baseline, strict=args.strict, check_tight=args.check_tight
    )
    for note in notes:
        print(f"INFO: {note}")
    if errors:
        print("Native safety invariant regressions detected:", file=sys.stderr)
        for err in errors:
            print(f"  {err}", file=sys.stderr)
        return 1

    totals = {r: sum(m.values()) for r, m in summarize_counts(findings).items()}
    print(f"Native safety invariants passed (ratcheted counts: {totals})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
