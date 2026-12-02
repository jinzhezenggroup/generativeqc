"""Render bundled Gaussian basis coverage directly from the shared pack."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PACK = Path(__file__).resolve().parents[1] / "data/basis_pack.json"
MARKER = "<!-- bundled-basis-table -->"


def render_basis_catalog_markdown(path: Path = PACK) -> str:
    """Report canonical names, aliases, element coverage and maximum shell l."""
    pack = json.loads(path.read_text(encoding="utf-8"))
    aliases = pack.get("aliases", {})
    rows = [
        f"Data source: {pack['source']}.",
        "",
        "| Basis selector | Aliases | Atomic numbers (Z) | Highest angular momentum (ℓ) |",
        "| --- | --- | --- | --- |",
    ]
    for name, basis in sorted(pack["bases"].items()):
        elements = basis["elements"]
        numbers = sorted(map(int, elements))
        if len(numbers) > 1 and numbers == list(range(numbers[0], numbers[-1] + 1)):
            coverage = f"{numbers[0]}–{numbers[-1]}"
        else:
            coverage = ", ".join(map(str, numbers))
        selectors = ", ".join(
            f"`{alias}`" for alias, target in sorted(aliases.items()) if target == name
        )
        max_l = max(
            shell["angular_momentum"]
            for shells in elements.values()
            for shell in shells
        )
        rows.append(f"| `{name}` | {selectors or '—'} | {coverage} | {max_l} |")
    return "\n".join(rows)


def render_basis_catalog_source(app: Any, docname: str, source: list[str]) -> None:
    """Populate the reference page and invalidate it when the catalog changes."""
    if docname == "reference/basis_catalog":
        app.env.note_dependency(str(PACK))
        app.env.note_dependency(str(Path(__file__).resolve()))
        source[0] = source[0].replace(MARKER, render_basis_catalog_markdown())
