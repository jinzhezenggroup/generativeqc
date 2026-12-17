"""Real retained native receipts, stale-input gates and exact context isolation."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from tools import check_libxc_native_catalog as presentation_checker
from tools.generativeqc_validation import libxc_catalog as catalog

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[2]
NAME = "LDA_C_VWN_4"


@pytest.fixture(scope="module")
def bundle() -> dict:
    manifest = catalog.load_json(ROOT / "manifests/libxc/native-qualification.json")
    return catalog.load_json(ROOT / manifest["campaign"]["path"])


@contextmanager
def recorded_contract() -> Iterator[dict]:
    """Isolate historical source contracts, never current-source admission.

    The manifest authenticates the unmodified campaign before this seam is
    installed. Expected identities/contracts come from that immutable receipt,
    not the test's possibly corrupted copy. Numerical values, context/ELF/work
    validation, profile/cases and exact corruption rejection are not stubbed.
    Current source identity and demotion are tested separately without this seam.
    """
    from generativeqc_compiler.common.provenance import file_hash
    from generativeqc_compiler.xc import libxc_bulk_capabilities as capabilities

    from tools import qualify_libxc_forces as force
    from tools.generativeqc_validation import libxc_native_domain as domain

    manifest = catalog.load_json(ROOT / "manifests/libxc/native-qualification.json")
    path = ROOT / manifest["campaign"]["path"]
    assert file_hash(path) == manifest["campaign"]["sha256"]
    original = catalog.load_json(path)
    original_identity = capabilities._capability_identity
    original_point = domain._point

    def identity(record: dict, source_identity: str) -> str:
        retained = original["functionals"].get(record["name"])
        return (
            retained["subject_identity"]
            if retained
            else original_identity(record, source_identity)
        )

    def point(name: str, family: str, spin: str) -> SimpleNamespace:
        retained = original["functionals"].get(name)
        if retained is None:
            return original_point(name, family, spin)
        row = next(
            r for r in retained["production-domain"]["records"] if r["spin"] == spin
        )
        return SimpleNamespace(
            source_identity=row["point_source_identity"],
            mathematical_contract=row["mathematics"],
        )

    def resolution(name: str, *, backend: str, spin: str) -> SimpleNamespace:
        assert backend == "cpu"
        rows = original["functionals"][name]["cpu"]["result"]["rows"]
        row = next(r for r in rows if r["spin"] == spin)
        state = row["state_identity"]
        return SimpleNamespace(
            to_payload=lambda: deepcopy(row["resolution"]),
            method=SimpleNamespace(spin=spin),
            required_ingredients=tuple(state["ingredients"]),
            plan=SimpleNamespace(
                semilocal=SimpleNamespace(
                    functional=SimpleNamespace(identity=state["functional_identity"])
                )
            ),
        )

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(capabilities, "_capability_identity", identity)
        patch.setattr(domain, "_point", point)
        patch.setattr(force, "resolve_bulk_ks", resolution)
        yield original


@pytest.fixture
def historical_contract() -> Iterator[None]:
    with recorded_contract():
        yield


def replay_recorded_source(bundle: dict) -> dict:
    """Replay authenticated historical receipts, not live-source qualification."""
    with recorded_contract() as original:
        recorded_inputs = dict.fromkeys(
            range(original["source_input_count"]), "recorded"
        )
        actual_hash = catalog.canonical_hash
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(catalog, "source_inventory", lambda root: recorded_inputs)
            patch.setattr(
                catalog,
                "canonical_hash",
                lambda value: (
                    original["source_identity"]
                    if value is recorded_inputs
                    else actual_hash(value)
                ),
            )
            patch.setattr(
                catalog,
                "_source_identity",
                lambda root, inventory: original["native_build_verification"][
                    "measured_input_identity"
                ],
            )
            return catalog.ingest(bundle, ROOT)


@pytest.fixture(scope="module")
def report(bundle: dict) -> dict:
    return replay_recorded_source(bundle)


@pytest.mark.parametrize(
    "corruption", ["three-ulps", "zero", "sign", "shape", "nan", "boundary"]
)
def test_fixture_rounding_allowance_does_not_relax_domain(corruption: str) -> None:
    import numpy as np

    from tools.generativeqc_validation.libxc_native_domain import same_fixture_inputs

    expected = np.array([[0.0, -0.2, 0.013005319148936172]])
    changed = expected.copy()
    changed[0, 2] = np.nextafter(changed[0, 2], np.inf)
    assert same_fixture_inputs(changed, expected)
    if corruption == "three-ulps":
        changed[0, 2] = np.nextafter(np.nextafter(changed[0, 2], np.inf), np.inf)
    elif corruption == "zero":
        changed[0, 0] = np.nextafter(0.0, 1.0)
    elif corruption == "sign":
        changed[0, 1] *= -1
    elif corruption == "shape":
        changed = changed.flatten()
    elif corruption == "nan":
        changed[0, 1] = np.nan
    else:
        changed[0, 2] = expected[0, 2] * (1 + 1e-12)
    assert not same_fixture_inputs(changed, expected)


def test_generated_view_drift_is_advisory_only_when_requested(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(presentation_checker, "capability_regressions", lambda *_: ())
    current = {"summary": {}, "stale": True, "endpoints": []}
    retained = {"summary": {}, "stale": False, "endpoints": ["old"]}
    with pytest.raises(ValueError, match="differs from retained snapshot"):
        presentation_checker.check_generated_views(current, retained, "live", "old")
    presentation_checker.check_generated_views(
        current, retained, "live", "old", allow_stale=True
    )
    output = capsys.readouterr().out
    assert "historical" in output and "not a current qualification" in output
    assert current["stale"] is True and current["endpoints"] == []


def test_markdown_drift_remains_strict_by_default() -> None:
    with pytest.raises(ValueError, match="rendered native catalog is stale"):
        presentation_checker.check_generated_views({}, {}, "live", "old")


@pytest.mark.parametrize("mode", ["write", "require_current"])
def test_presentation_option_cannot_relax_explicit_claim_modes(mode: str) -> None:
    with pytest.raises(ValueError, match="cannot be combined"):
        presentation_checker.check(
            presentation_checker.MANIFEST,
            allow_stale_generated_views=True,
            **{mode: True},
        )


def test_presentation_option_still_checks_evidence_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(presentation_checker, "file_hash", lambda _: "incorrect")
    with pytest.raises(ValueError, match="campaign evidence bytes changed"):
        presentation_checker.check(
            presentation_checker.MANIFEST, allow_stale_generated_views=True
        )
