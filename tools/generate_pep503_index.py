"""Generate a static PEP 503 Simple Repository HTML index for CUDA wheels.

Enables PyTorch-style one-line CUDA wheel installation::

    pip install generativeqc --extra-index-url https://jinzhezenggroup.github.io/generativeqc/whl/cu129/

The generated HTML index is completely static, carries ``#sha256=<digest>``
integrity anchors and ``data-requires-python`` attributes per PEP 503, and can
point wheel ``href`` targets directly to immutable GitHub Release asset URLs
without duplicating gigabyte wheel payloads onto GitHub Pages.
"""

from __future__ import annotations

import argparse
import email.parser
import hashlib
import html
import re
import urllib.parse
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

_NORMALIZE_RE = re.compile(r"[-_.]+")


def normalize_project_name(name: str) -> str:
    """Normalize a Python distribution name per PEP 503."""
    return _NORMALIZE_RE.sub("-", name).lower()


@dataclass(frozen=True)
class WheelIndexEntry:
    """One wheel link entry inside a PEP 503 project index page."""

    project: str
    filename: str
    href: str
    sha256: str
    requires_python: str | None = None


def inspect_wheel_file(
    wheel_path: Path,
    *,
    base_url: str | None = None,
) -> WheelIndexEntry:
    """Extract PEP 503 project name, ``Requires-Python``, and SHA-256 from a wheel."""
    hasher = hashlib.sha256()
    with wheel_path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            hasher.update(chunk)
    digest = hasher.hexdigest()

    project_name = wheel_path.name.split("-", 1)[0]
    requires_python: str | None = None
    with zipfile.ZipFile(wheel_path) as archive:
        metadata_names = sorted(
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        )
        if metadata_names:
            message = email.parser.Parser().parsestr(
                archive.read(metadata_names[0]).decode("utf-8")
            )
            if raw_name := (message.get("Name") or "").strip():
                project_name = raw_name
            if raw_req := (message.get("Requires-Python") or "").strip():
                requires_python = raw_req

    quoted_name = urllib.parse.quote(wheel_path.name)
    href = (
        f"{base_url.rstrip('/')}/{quoted_name}#sha256={digest}"
        if base_url
        else f"{quoted_name}#sha256={digest}"
    )
    return WheelIndexEntry(
        project=normalize_project_name(project_name),
        filename=wheel_path.name,
        href=href,
        sha256=digest,
        requires_python=requires_python,
    )


def render_root_index(projects: Sequence[str], *, title: str = "Simple Index") -> str:
    """Render the root PEP 503 ``index.html`` listing normalized project directories."""
    escaped_title = html.escape(title)
    links = "\n".join(
        f'    <a href="{html.escape(project)}/">{html.escape(project)}</a><br>'
        for project in sorted(set(projects))
    )
    return (
        "<!DOCTYPE html>\n"
        "<html>\n"
        "  <head>\n"
        '    <meta name="pypi:repository-version" content="1.0">\n'
        f"    <title>{escaped_title}</title>\n"
        "  </head>\n"
        "  <body>\n"
        f"    <h1>{escaped_title}</h1>\n"
        f"{links}\n"
        "  </body>\n"
        "</html>\n"
    )


def render_project_index(
    project: str,
    entries: Sequence[WheelIndexEntry],
) -> str:
    """Render a per-project PEP 503 ``<project>/index.html`` with SHA-256 anchors."""
    escaped_project = html.escape(project)
    link_lines: list[str] = []
    for entry in sorted(entries, key=lambda item: item.filename):
        attrs = f'href="{html.escape(entry.href, quote=True)}"'
        if entry.requires_python:
            attrs += f' data-requires-python="{html.escape(entry.requires_python, quote=True)}"'
        link_lines.append(f"    <a {attrs}>{html.escape(entry.filename)}</a><br>")
    body = "\n".join(link_lines)
    return (
        "<!DOCTYPE html>\n"
        "<html>\n"
        "  <head>\n"
        '    <meta name="pypi:repository-version" content="1.0">\n'
        f"    <title>Links for {escaped_project}</title>\n"
        "  </head>\n"
        "  <body>\n"
        f"    <h1>Links for {escaped_project}</h1>\n"
        f"{body}\n"
        "  </body>\n"
        "</html>\n"
    )


def generate_pep503_index(
    *,
    wheel_paths: Sequence[Path],
    output_dir: Path,
    base_url: str | None = None,
    title: str = "GenerativeQC CUDA Wheel Index",
) -> list[Path]:
    """Generate root and per-project PEP 503 HTML files in ``output_dir``."""
    if not wheel_paths:
        msg = "At least one wheel file is required to generate a PEP 503 index"
        raise ValueError(msg)

    grouped: dict[str, list[WheelIndexEntry]] = {}
    for wheel_path in sorted(wheel_paths):
        entry = inspect_wheel_file(wheel_path, base_url=base_url)
        grouped.setdefault(entry.project, []).append(entry)

    resolved_out = output_dir.expanduser().resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    root_html = resolved_out / "index.html"
    root_html.write_text(
        render_root_index(sorted(grouped), title=title),
        encoding="utf-8",
    )
    written.append(root_html)

    for project, entries in sorted(grouped.items()):
        project_dir = resolved_out / project
        project_dir.mkdir(parents=True, exist_ok=True)
        project_html = project_dir / "index.html"
        project_html.write_text(
            render_project_index(project, entries),
            encoding="utf-8",
        )
        written.append(project_html)

    return written


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a static PEP 503 Simple Repository index for GenerativeQC wheels."
    )
    parser.add_argument(
        "--wheel-dir",
        type=Path,
        default=None,
        help="Directory containing .whl files to index.",
    )
    parser.add_argument(
        "--wheel",
        type=Path,
        action="append",
        default=[],
        help="Explicit .whl file path (repeatable).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Destination directory for generated PEP 503 HTML files.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional immutable base URL prefix (e.g. GitHub Release download URL).",
    )
    parser.add_argument(
        "--title",
        default="GenerativeQC CUDA Wheel Index",
        help="HTML title for the root simple index page.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for generating a PEP 503 Simple Repository index."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    wheel_paths = list(args.wheel)
    if args.wheel_dir is not None:
        wheel_paths.extend(sorted(args.wheel_dir.glob("*.whl")))
    written = generate_pep503_index(
        wheel_paths=wheel_paths,
        output_dir=args.output_dir,
        base_url=args.base_url,
        title=args.title,
    )
    print(f"Generated PEP 503 index ({len(written)} file(s)) in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
