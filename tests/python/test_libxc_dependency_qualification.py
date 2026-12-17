"""Dependency deltas invalidate only their measured backend/product contexts."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_libxc_native_catalog import recorded_contract
from test_libxc_resource_acceptance import retained as retained  # noqa: PLC0414

from tools.generativeqc_validation import libxc_catalog as catalog
from tools.generativeqc_validation.libxc_dependencies import (
    changed_inputs,
)

ROOT = Path(__file__).resolve().parents[2]
NAME = "LDA_C_VWN_4"


@pytest.fixture(scope="module")
def inputs() -> dict:
    return catalog.load_json(
        ROOT / "manifests/libxc/native-qualification-inputs.json.xz"
    )


def replay(inputs: dict, monkeypatch: pytest.MonkeyPatch, changes: dict) -> dict:
    """Replay immutable measured semantics, varying actual source inventory inputs."""
    with recorded_contract() as bundle:
        sources = {**inputs["sources"], **changes}
        native = {**inputs["native_sources"], **inputs["generator_sources"], **changes}
        monkeypatch.setattr(catalog, "source_inventory", lambda root: sources)
        monkeypatch.setattr(catalog, "native_inventory", lambda root: native)
        return catalog.ingest(bundle, ROOT, measured_inputs=inputs)


@pytest.mark.parametrize("operation", ["added", "removed", "modified"])
def test_dependency_census_includes_additions_removals_and_edits(
    operation: str,
) -> None:
    path = "src/dft/kernel.cu"
    before = {} if operation == "added" else {path: "0" * 64}
    after = {} if operation == "removed" else {path: "1" * 64}
    assert changed_inputs(before, after, backend="cuda", product="energy") == [path]
    assert not changed_inputs(before, after, backend="cpu", product="energy")


def test_checker_ignores_only_unrelated_whole_tree_provenance() -> None:
    from tools.check_libxc_native_catalog import acceptance_view

    before = {
        "source_identity": "old",
        "native_source_identity": "old",
        "source_changed": False,
        "endpoints": ["measured"],
    }
    after = {
        **before,
        "source_identity": "new",
        "native_source_identity": "new",
        "source_changed": True,
    }
    assert acceptance_view(before) == acceptance_view(after)
    after["endpoints"] = []
    assert acceptance_view(before) != acceptance_view(after)


def test_documentation_edits_do_not_enter_the_execution_census(tmp_path: Path) -> None:
    (tmp_path / "CMakeLists.txt").write_text("project(example)\n")
    (tmp_path / "docs").mkdir()
    document = tmp_path / "docs/contract.md"
    document.write_text("original\n")
    before = catalog.source_inventory(tmp_path)
    document.write_text("clarified\n")
    assert catalog.source_inventory(tmp_path) == before


def test_retained_qualification_page_does_not_report_selector_availability() -> None:
    from tools.check_libxc_native_catalog import MANIFEST, render

    manifest = catalog.load_json(MANIFEST)
    report = catalog.load_json(ROOT / manifest["snapshot"])
    previous = catalog.load_json(ROOT / manifest["previous"]["path"])
    rendered = render(report, previous)

    assert rendered == (ROOT / manifest["report"]).read_text(encoding="utf-8")
    assert "[Public methods](../public_methods.md)" in rendered
    assert "public DFT:" not in rendered
    if not report["endpoints"]:
        assert "No energy or force endpoints" in rendered
        assert "Qualified spin layouts" not in rendered


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
@pytest.mark.parametrize("product", ["energy", "forces"])
@pytest.mark.parametrize(
    "path",
    ["tools/generate_nuclear_repulsion.py", "tools/generate_solver_lowering.py"],
)
def test_unmeasured_shared_build_generators_require_scoped_revalidation(
    backend: str, product: str, path: str
) -> None:
    from tools.generativeqc_validation.libxc_dependencies import native_inventory

    live = native_inventory(ROOT)
    assert path in live
    # A newly inventoried input is unknown, not retrospectively authenticated.
    measured = {name: digest for name, digest in live.items() if name != path}
    assert changed_inputs(measured, live, backend=backend, product=product) == [path]
    # Once actually measured, subsequent scientific edits also expire reuse.
    changed = {**live, path: "0" * 64}
    assert changed_inputs(live, changed, backend=backend, product=product) == [path]


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
@pytest.mark.parametrize("product", ["compiled", "energy", "forces"])
def test_unknown_df_generator_is_not_exempted_by_posthf_ownership(
    backend: str, product: str
) -> None:
    path = "tools/generate_df_new_shared_owner.py"
    assert changed_inputs({}, {path: "0" * 64}, backend=backend, product=product) == [
        path
    ]
    assert changed_inputs({path: "0" * 64}, {}, backend=backend, product=product) == [
        path
    ]
