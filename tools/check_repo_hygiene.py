#!/usr/bin/env python3
"""Check tracked repository files for machine-local paths and raw GPU UUIDs.

This lightweight repository-hygiene checker enforces the environment-neutrality
rules in ``AGENTS.md`` by scanning tracked plain-text files and compressed
text/tar archives (``.gz``, ``.xz``, ``.tar.gz``, ``.tgz``, ``.tar.xz``) for:

1. Machine-local home directory paths (``/home/<user>/``, ``/Users/<user>/``,
   and ``<Drive>:\\Users\\<user>\\``) that do not use a generic documentation
   placeholder username.
2. Raw NVIDIA GPU hardware UUIDs (``GPU-<hex>-...``) other than synthetic
   zero-prefix test placeholders (``GPU-00000000-0000-0000-0000-...``).

Run with no path arguments to audit every Git-tracked file in the repository,
or pass explicit paths (for example from pre-commit) to check a subset.
"""

from __future__ import annotations

import argparse
import gzip
import io
import lzma
import re
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]

# Vendored third-party sources and frozen pre-change reference fixtures are
# excluded to match the repository-wide pre-commit boundary.
EXCLUDED_PREFIXES = (
    "upstream/",
    "src/xtb/native/",
    "cmake/3rdparty/implib/",
    "tests/native/fixtures/johnson_prechange_3b97c234/",
    "tests/native/fixtures/spectral_prechange_5c02b1ba/",
)

# Generic usernames allowed in documentation examples and unit tests.
PLACEHOLDER_USERS = frozenset(
    {
        "alice",
        "bob",
        "ci",
        "dev",
        "example",
        "name",
        "owner",
        "private",
        "runner",
        "someone",
        "test",
        "user",
        "username",
        "you",
        "yourname",
    }
)

# Cap per-member decompressed reads to avoid unbounded memory expansion on
# unexpected archives while covering normal logs and JSON payloads.
MAX_DECOMPRESSED_BYTES = 32 * 1024 * 1024

POSIX_HOME_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:home|Users)/([A-Za-z0-9._-]+)/")
WINDOWS_HOME_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z]:\\{1,2}Users\\{1,2}([A-Za-z0-9._-]+)\\{1,2}"
)
RAW_GPU_UUID_RE = re.compile(
    r"\bGPU-(?!00000000-0000-0000-0000-)"
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)


@dataclass(frozen=True)
class Finding:
    """Single repository-hygiene violation in a tracked file or archive member."""

    location: str
    line: int
    rule: str
    match: str

    def format(self) -> str:
        """Render a concise diagnostic line."""
        return f"{self.location}:{self.line}: [{self.rule}] {self.match}"


def _is_excluded(rel_posix: str) -> bool:
    """Return True when a repository-relative POSIX path is outside audit scope."""
    return any(rel_posix.startswith(prefix) for prefix in EXCLUDED_PREFIXES)


def _is_binary_bytes(sample: bytes) -> bool:
    """Heuristically distinguish binary blobs from UTF-8/ASCII text payloads."""
    return b"\x00" in sample[:8192]


def _scan_text(location: str, text: str) -> list[Finding]:
    """Scan decoded text line-by-line for machine-local paths and raw GPU UUIDs."""
    findings: list[Finding] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for match in POSIX_HOME_RE.finditer(line):
            user = match.group(1)
            if user.lower() not in PLACEHOLDER_USERS:
                findings.append(
                    Finding(
                        location=location,
                        line=lineno,
                        rule="local-home-path",
                        match=match.group(0),
                    )
                )
        for match in WINDOWS_HOME_RE.finditer(line):
            user = match.group(1)
            if user.lower() not in PLACEHOLDER_USERS:
                findings.append(
                    Finding(
                        location=location,
                        line=lineno,
                        rule="local-home-path",
                        match=match.group(0),
                    )
                )
        for match in RAW_GPU_UUID_RE.finditer(line):
            findings.append(
                Finding(
                    location=location,
                    line=lineno,
                    rule="raw-gpu-uuid",
                    match=match.group(0),
                )
            )
    return findings


def _scan_payload(location: str, payload: bytes) -> list[Finding]:
    """Scan raw bytes if they appear to be text rather than binary data."""
    if not payload or _is_binary_bytes(payload):
        return []
    return _scan_text(location, payload.decode("utf-8", errors="replace"))


def _scan_tar_stream(archive_location: str, raw_tar: bytes) -> list[Finding]:
    """Inspect regular text members inside a decompressed tar archive."""
    findings: list[Finding] = []
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            member_bytes = extracted.read(MAX_DECOMPRESSED_BYTES)
            findings.extend(
                _scan_payload(f"{archive_location}:{member.name}", member_bytes)
            )
    return findings


def scan_file(path: Path, *, root: Path = ROOT) -> list[Finding]:
    """Scan a single file (plain text or supported compressed archive)."""
    try:
        rel_posix = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel_posix = path.as_posix()

    if _is_excluded(rel_posix) or not path.is_file() or path.is_symlink():
        return []

    lower = path.name.lower()
    if lower.endswith((".tar.gz", ".tgz")):
        try:
            with gzip.open(path, "rb") as fh:
                raw_tar = fh.read(MAX_DECOMPRESSED_BYTES)
            return _scan_tar_stream(rel_posix, raw_tar)
        except (OSError, EOFError, tarfile.TarError):
            return []

    if lower.endswith(".tar.xz"):
        try:
            with lzma.open(path, "rb") as fh:
                raw_tar = fh.read(MAX_DECOMPRESSED_BYTES)
            return _scan_tar_stream(rel_posix, raw_tar)
        except (OSError, EOFError, lzma.LZMAError, tarfile.TarError):
            return []

    if lower.endswith(".gz"):
        try:
            with gzip.open(path, "rb") as fh:
                payload = fh.read(MAX_DECOMPRESSED_BYTES)
            return _scan_payload(rel_posix, payload)
        except (OSError, EOFError):
            return []

    if lower.endswith(".xz"):
        try:
            with lzma.open(path, "rb") as fh:
                payload = fh.read(MAX_DECOMPRESSED_BYTES)
            return _scan_payload(rel_posix, payload)
        except (OSError, EOFError, lzma.LZMAError):
            return []

    try:
        payload = path.read_bytes()
    except OSError:
        return []
    return _scan_payload(rel_posix, payload)


def _git_tracked_files(root: Path) -> list[Path]:
    """Return all currently tracked files in the Git repository at ``root``."""
    proc = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    entries = [
        part.decode("utf-8", errors="surrogateescape")
        for part in proc.stdout.split(b"\x00")
        if part
    ]
    return [root / entry for entry in entries]


def scan_paths(paths: Iterable[Path], *, root: Path = ROOT) -> list[Finding]:
    """Scan an iterable of file paths and return all findings in sorted order."""
    findings: list[Finding] = []
    for path in paths:
        findings.extend(scan_file(path, root=root))
    return sorted(
        findings, key=lambda item: (item.location, item.line, item.rule, item.match)
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for repository-hygiene checks."""
    parser = argparse.ArgumentParser(
        description=(
            "Audit tracked files and compressed archives for machine-local "
            "home directory paths and raw NVIDIA GPU UUIDs."
        )
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Optional paths to scan (defaults to all Git-tracked files).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Repository root directory (defaults to this repository).",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()

    if args.paths:
        targets = [
            (root / p if not Path(p).is_absolute() else Path(p)) for p in args.paths
        ]
    else:
        targets = _git_tracked_files(root)

    findings = scan_paths(targets, root=root)
    if findings:
        for finding in findings:
            print(finding.format(), file=sys.stderr)
        print(
            f"Repository hygiene check failed with {len(findings)} finding(s). "
            "Replace machine-local paths with generic placeholders and raw GPU UUIDs "
            "with synthetic GPU-00000000-0000-0000-0000-... values.",
            file=sys.stderr,
        )
        return 1

    print(f"Repository hygiene check passed ({len(targets)} file(s) scanned).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
