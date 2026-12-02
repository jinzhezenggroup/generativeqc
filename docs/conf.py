from __future__ import annotations

import sys
import typing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "python"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tools.render_basis_catalog_doc import render_basis_catalog_source
from tools.render_public_methods_doc import render_public_methods_source
from tools.render_python_api_doc import render_python_api_source
from tools.sphinx_repository_links import setup_repository_links

project = "GenerativeQC"
author = "GenerativeQC contributors"
language = "en"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_book_theme",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}
root_doc = "index"

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "AGENTS.md",
    "superpowers/**",
]

html_theme = "sphinx_book_theme"
html_title = "GenerativeQC documentation"
html_logo = "../assets/generativeqc-logo.svg"
html_favicon = "../assets/generativeqc-icon.svg"
html_theme_options = {
    "logo": {
        "image_light": "../assets/generativeqc-logo.svg",
        "image_dark": "../assets/generativeqc-logo-dark.svg",
        "alt_text": "GenerativeQC - Home",
    },
}

myst_enable_extensions = [
    "amsmath",
    "dollarmath",
]
myst_heading_anchors = 3

autosummary_generate = True
autodoc_member_order = "bysource"
autodoc_preserve_defaults = True
autodoc_typehints_format = "fully-qualified"
# Optional integration modules may still be part of the public API reference.
autodoc_mock_imports = ["torch"]


def _render_generated_sources(app: typing.Any, docname: str, source: list[str]) -> None:
    render_basis_catalog_source(app, docname, source)
    render_public_methods_source(app, docname, source)
    render_python_api_source(app, docname, source)


def setup(app: typing.Any) -> dict[str, bool]:
    app.connect("source-read", _render_generated_sources)
    setup_repository_links(app)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
