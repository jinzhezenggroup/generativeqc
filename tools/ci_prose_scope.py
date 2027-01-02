"""Admit verified non-impacting edits to the fast-skip CI tier.

Scope modes:
- ``prose`` (default, used by Python CI): only ordinary ``README.md`` edits,
  preserving Python tests that validate ``docs/`` and ``.agents/`` references.
- ``native`` (used by C++ and CUDA compile/resource CI): ordinary Markdown
  prose and agent notes (``README.md``, ``CHANGELOG.md``, ``AGENTS.md``,
  ``docs/**/*.md``, ``.agents/**/*.md``) that cannot affect native builds.
- ``cumetal`` (used by macOS CuMetal CUDA CI): any change strictly outside
  the native/CUDA/compiler closure checked by CuMetal.

Master cache producers, nightly/manual qualification and uncertain ranges
always retain full coverage.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

from native_cli_ci_scope import _git, _merge_group_base

_SHA = re.compile(r"[0-9a-f]{40}\Z")
_README_LIMIT = 1024 * 1024
_NATIVE_PROSE_FILES = frozenset({"README.md", "CHANGELOG.md", "AGENTS.md"})
_CUMETAL_NATIVE_FILES = frozenset(
    {
        "CMakeLists.txt",
        "CMakePresets.json",
        "manifests/xtbloom-d3.json",
        "data/parameters/d3_production.bin",
        ".github/workflows/cumetal-cuda.yml",
        "tools/ci_prose_scope.py",
        "tools/native_cli_ci_scope.py",
    }
)
_CUMETAL_NATIVE_PREFIXES = (
    "cmake/",
    "include/",
    "src/",
    "python/generativeqc_compiler/",
    "tests/native/",
)


def _pr_base(base: str, head: str, pr_head: str) -> str:
    """Use the actual tested base of a verified two-parent PR test merge."""
    if not _SHA.fullmatch(pr_head):
        raise ValueError("missing PR source head")
    parents = _git("rev-list", "--parents", "-n", "1", head).decode().split()
    if len(parents) != 3 or parents[0] != head or parents[2] != pr_head:
        raise ValueError("checkout is not the requested two-parent PR test merge")
    tested_base = parents[1]
    if not _SHA.fullmatch(tested_base):
        raise ValueError("invalid tested base")
    # A newer tested target may include unrelated master work. It must still
    # descend from the event's declared base; unrelated or rewound refs fail full.
    _git("merge-base", "--is-ancestor", base, tested_base)
    return tested_base


def _iter_raw_diff(base: str, head: str) -> list[tuple[list[str], str]] | None:
    """Parse NUL-delimited ``git diff --raw --no-renames`` entries fail-closed."""
    diff = _git(
        "diff",
        "--raw",
        "--no-abbrev",
        "--no-renames",
        "--no-ext-diff",
        "--no-textconv",
        "-z",
        base,
        head,
        "--",
    )
    parts = diff.split(b"\0")
    if len(parts) < 3 or parts[-1] != b"" or (len(parts) - 1) % 2 != 0:
        return None
    entries: list[tuple[list[str], str]] = []
    for index in range(0, len(parts) - 1, 2):
        fields = parts[index].decode("ascii").split()
        if len(fields) != 5:
            return None
        path = os.fsdecode(parts[index + 1])
        if not path or "\n" in path or "\r" in path:
            return None
        entries.append((fields, path))
    return entries


def _valid_text_blob(oid: str) -> bool:
    """Verify a regular UTF-8 text blob without control characters."""
    if not _SHA.fullmatch(oid):
        return False
    size = int(_git("cat-file", "-s", oid))
    if not 0 < size <= _README_LIMIT:
        return False
    text = _git("cat-file", "blob", oid).decode("utf-8")
    return bool(text.strip()) and not any(
        ord(c) < 32 and c not in "\t\r\n" for c in text
    )


def _is_native_prose_path(path: str) -> bool:
    """Return True only for ordinary Markdown documentation/agent-note paths."""
    if path in _NATIVE_PROSE_FILES or path.endswith("/AGENTS.md"):
        return True
    if not path.endswith(".md"):
        return False
    return path.startswith(("docs/", ".agents/"))


def _is_cumetal_native_path(path: str) -> bool:
    """Return True when a path is inside CuMetal's native/CUDA/compiler closure."""
    return path in _CUMETAL_NATIVE_FILES or path.startswith(_CUMETAL_NATIVE_PREFIXES)


def _readme_change(base: str, head: str) -> bool:
    """Accept one modified regular UTF-8 README, including both rename sides."""
    entries = _iter_raw_diff(base, head)
    if entries is None or len(entries) != 1:
        return False
    fields, path = entries[0]
    if path != "README.md":
        return False
    if fields[:2] != [":100644", "100644"] or fields[4] != "M":
        return False
    return all(_valid_text_blob(oid) for oid in fields[2:4])


def _native_prose_change(base: str, head: str) -> bool:
    """Accept modified/added/deleted regular UTF-8 docs/agent Markdown only."""
    entries = _iter_raw_diff(base, head)
    if not entries:
        return False
    for fields, path in entries:
        if not _is_native_prose_path(path):
            return False
        status = fields[4]
        if status == "M":
            if fields[:2] != [":100644", "100644"]:
                return False
            if not all(_valid_text_blob(oid) for oid in fields[2:4]):
                return False
        elif status == "A":
            if fields[:2] != [":000000", "100644"] or not _valid_text_blob(fields[3]):
                return False
        elif status == "D":
            if fields[:2] != [":100644", "000000"] or not _valid_text_blob(fields[2]):
                return False
        else:
            return False
    return True


def _non_cumetal_change(base: str, head: str) -> bool:
    """Accept any verified diff with zero paths in CuMetal's native closure."""
    entries = _iter_raw_diff(base, head)
    if not entries:
        return False
    return not any(_is_cumetal_native_path(path) for _, path in entries)


def _matches_scope(scope_mode: str, base: str, head: str) -> bool:
    if scope_mode == "prose":
        return _readme_change(base, head)
    if scope_mode == "native":
        return _native_prose_change(base, head)
    if scope_mode == "cumetal":
        return _non_cumetal_change(base, head)
    raise ValueError(f"unknown scope mode: {scope_mode}")


def select_scope(
    event: str,
    base: str,
    head: str,
    target_ref: str = "",
    pr_head: str = "",
    scope_mode: str = "prose",
) -> str:
    """Return prose only on positive proof; all uncertainty returns full."""
    if event not in {"pull_request", "merge_group"}:
        return "full"
    if not _SHA.fullmatch(base) or not _SHA.fullmatch(head):
        return "full"
    try:
        if _git("rev-parse", "--verify", "HEAD").decode().strip() != head:
            raise ValueError("head does not match checkout")
        if event == "merge_group":
            # A non-matching immediate tail can only require full CI. Resolve
            # the remote target only for potential skips, never use this cheap
            # rejection to approve a skip across earlier queued changes.
            if not _matches_scope(scope_mode, base, head):
                return "full"
            base = _merge_group_base(base, head, target_ref)
        else:
            base = _pr_base(base, head, pr_head)
        return "prose" if _matches_scope(scope_mode, base, head) else "full"
    except (OSError, subprocess.SubprocessError, ValueError, UnicodeError):
        print("Prose-only comparison unavailable; requiring full CI", file=sys.stderr)
        return "full"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", required=True)
    parser.add_argument("--base-sha", default="")
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--target-ref", default="")
    parser.add_argument("--pr-head-sha", default="")
    parser.add_argument(
        "--scope-mode",
        choices=("prose", "native", "cumetal"),
        default="prose",
    )
    args = parser.parse_args()
    print(
        select_scope(
            args.event,
            args.base_sha,
            args.head_sha,
            args.target_ref,
            args.pr_head_sha,
            args.scope_mode,
        )
    )


if __name__ == "__main__":
    main()
