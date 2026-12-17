"""Check tracked repository files for machine-local paths and hardware UUIDs.

This stdlib-only portability and privacy check guards against accidentally
committing contributor home-directory paths or raw GPU hardware UUIDs into
source files, documentation, or retained benchmark archives.
"""

from __future__ import annotations

import argparse
import gzip
import lzma
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Placeholder home directory names commonly used in synthetic unit tests and docs.
_PLACEHOLDER_USERS = frozenset(
    {"ci", "example", "private", "runner", "user", "username", "you"}
)

# Match machine-local user home paths while avoiding relative repository paths.
_HOME_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])"
    r"(?:(?:/home|/Users)/(?P<unix_user>[A-Za-z0-9._-]+)/"
    r"|[A-Za-z]:[/\\]Users[/\\](?P<win_user>[A-Za-z0-9._-]+)[/\\])"
)

# Match standard NVIDIA GPU hardware UUIDs while allowing synthetic zero-prefix
# placeholders (GPU-00000000-0000-0000-0000-...) used in unit tests and
# anonymized historical records.
_GPU_UUID_RE = re.compile(
    r"\bGPU-(?!00000000-0000-0000-0000-)"
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)

_SKIP_PREFIXES = ("upstream/", "cmake/3rdparty/")
_BINARY_SUFFIXES = (
    ".ico",
    ".jpg",
    ".npy",
    ".npz",
    ".pdf",
    ".png",
    ".svg",
    ".webp",
    ".woff2",
    ".zip",
)


def scan_text(text: str, label: str) -> list[str]:
    """Return hygiene violation messages for a single decoded text payload."""
    findings: list[str] = []
    for match in _HOME_PATH_RE.finditer(text):
        user = match.group("unix_user") or match.group("win_user") or ""
        if user.lower() not in _PLACEHOLDER_USERS:
            findings.append(f"{label}: machine-local user path {match.group(0)!r}")
            break
    uuid_match = _GPU_UUID_RE.search(text)
    if uuid_match is not None:
        findings.append(
            f"{label}: raw hardware GPU UUID {uuid_match.group(0)!r} "
            "(use a synthetic GPU-00000000-0000-0000-0000-... placeholder)"
        )
    return findings


def scan_path(path: Path, label: str) -> list[str]:
    """Inspect a plain text or compressed (.gz, .xz, .tar.xz) repository file."""
    name = path.name.lower()
    if name.endswith(_BINARY_SUFFIXES):
        return []
    if name.endswith(".tar.xz"):
        findings: list[str] = []
        with tarfile.open(path, "r:xz") as archive:
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                extracted = archive.extractfile(member)
                if extracted is None:
                    continue
                raw = extracted.read()
                if b"\x00" in raw:
                    continue
                findings.extend(
                    scan_text(
                        raw.decode("utf-8", errors="ignore"),
                        f"{label}:{member.name}",
                    )
                )
        return findings
    data = path.read_bytes()
    if name.endswith(".gz"):
        raw = gzip.decompress(data)
        return scan_text(raw.decode("utf-8", errors="ignore"), label)
    if name.endswith(".xz"):
        raw = lzma.decompress(data)
        return scan_text(raw.decode("utf-8", errors="ignore"), label)
    if b"\x00" in data:
        return []
    return scan_text(data.decode("utf-8", errors="ignore"), label)


def tracked_files(root: Path) -> list[str]:
    """List tracked repository paths via Git."""
    output = subprocess.check_output(
        ["git", "-C", str(root), "ls-files"],
        text=True,
    )
    return output.splitlines()


def check_repository(root: Path = ROOT, paths: list[str] | None = None) -> list[str]:
    """Scan all tracked (or explicitly provided) repository files for violations."""
    candidates = paths if paths is not None else tracked_files(root)
    violations: list[str] = []
    for rel in candidates:
        normalized = Path(rel).as_posix()
        if normalized.startswith(_SKIP_PREFIXES):
            continue
        full = root / normalized
        if not full.is_file() or full.is_symlink():
            continue
        violations.extend(scan_path(full, normalized))
    return violations


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for pre-commit and CI hygiene validation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("paths", nargs="*")
    args = parser.parse_args(argv)
    violations = check_repository(args.root, args.paths or None)
    if violations:
        for line in violations:
            print(line, file=sys.stderr)
        return 1
    print("Repository path and device-identifier hygiene check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
