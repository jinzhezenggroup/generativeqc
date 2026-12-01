from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from generativeqc.ks import resolve_ks_method
from generativeqc_compiler.xc import libxc_blacklist
from generativeqc_compiler.xc.spec import POINTWISE_BULK_COMPONENTS

from tools.render_public_methods_doc import (
    _automatic_libxc_rows,
    _compiler_dft_rows,
    render_public_methods_markdown,
)

if TYPE_CHECKING:
    import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_sphinx_public_method_catalog_covers_all_public_entry_classes() -> None:
    rendered = render_public_methods_markdown()

    assert "## Registered native methods" in rendered
    assert "`rhf`" in rendered
    assert "## Compiler-discovered DFT selectors" in rendered
    for selector, _, _ in _compiler_dft_rows():
        assert f"`{selector}`" in rendered
    assert "## Public composite selectors" in rendered
    assert "`r2scan-3c`" in rendered
    assert "`r2scan-3c-rks`" in rendered
    assert "`r2scan-3c-uks`" in rendered
    assert "## Automatic Libxc semilocal MethodIR registrations" in rendered
    assert "`GGA_X_APBE`" in rendered
    blacklist = rendered.split("## Explicit Libxc blacklist", 1)[1]
    _, blocked = _automatic_libxc_rows()
    assert f"**{len(blocked)}**" in blacklist
    for name, _, reason in blocked:
        assert f"`{name}`" in blacklist
        assert reason in blacklist


def test_public_methods_source_is_a_sphinx_shell_not_a_stale_table() -> None:
    source = (ROOT / "docs/public_methods.md").read_text(encoding="utf-8")

    assert "populated at Sphinx build time" in source
    assert "| Method | Family |" not in source


def test_libxc_inventory_renders_public_selectors_not_an_endpoint_matrix() -> None:
    section = (
        render_public_methods_markdown()
        .split("## Automatic Libxc semilocal MethodIR registrations", 1)[1]
        .split("## Explicit Libxc blacklist", 1)[0]
    )
    rows = [line for line in section.splitlines() if line.startswith("|`")]
    selectors = {row.split("`", 2)[1] for row in rows}
    assert (
        selectors
        == set(POINTWISE_BULK_COMPONENTS)
        - libxc_blacklist.LIBXC_SEMILOCAL_BLACKLIST.keys()
    )
    assert len(rows) == len(selectors)
    # Atomic GGA_X_PBE is public even though curated methods also use it.
    for name in ("GGA_X_PBE", "GGA_X_APBE", "LDA_C_BR78", "MGGA_X_LTA"):
        assert name in selectors
        for spin in ("rks", "uks"):
            method, _ = resolve_ks_method(f"libxc-{spin}:{name}")
            assert method.identifier == f"LIBXC:{name}"
    assert "| Backend |" not in section
    assert "| Properties |" not in section
    assert "CPU and CUDA energy/SCF" in section
    assert "`forces` on admitted CPU and CUDA configurations" in section
    assert "Calculator.capabilities" in section


def test_blacklisted_atomic_registration_is_listed_only_as_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        libxc_blacklist, "LIBXC_SEMILOCAL_BLACKLIST", {"GGA_X_PBE": "test defect"}
    )
    available, blocked = render_public_methods_markdown().split(
        "## Explicit Libxc blacklist", 1
    )
    assert "|`GGA_X_PBE` |" not in available
    assert "|`GGA_X_PBE` | gga | test defect |" in blocked
