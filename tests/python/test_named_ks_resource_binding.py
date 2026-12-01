"""Standalone KS resource quotes share the selected native graph and policy."""

import json
import os
from typing import Any, NoReturn

import pytest
from generativeqc import (
    Calculator,
    GridSpec,
    KsOptions,
    _native,
    estimate_ks_resources,
    ks,
)
from generativeqc.resources_ks import ks_resource_request
from generativeqc_compiler.dft.grid import GridPolicy
from generativeqc_compiler.method import resolve_method

H2 = [("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))]


@pytest.fixture
def library() -> Any:
    """Use the linked CPU product and its production catalog/policy ABIs."""
    return _native.load_library(device="cpu")


def _forbidden(*_args: Any, **_kwargs: Any) -> NoReturn:
    pytest.fail("an authenticated KS resource quote entered offline resolution")


@pytest.mark.parametrize(
    "options",
    [None, KsOptions(grid_accuracy="tight"), KsOptions(grid=GridSpec(8, 4, 8))],
    ids=("default", "tight", "explicit"),
)
def test_standalone_native_quote_matches_calculator(
    library: Any, monkeypatch: pytest.MonkeyPatch, options: KsOptions | None
) -> None:
    tolerances = {"energy_tolerance": 1e-10, "density_tolerance": 1e-8}
    calculator = Calculator(
        method="pbe-rks", ks_options=options, initial_guess=None, **tolerances
    )

    monkeypatch.setattr(ks, "resolve_ks_method", _forbidden)
    monkeypatch.setattr(ks, "functional", _forbidden)
    monkeypatch.setattr(GridPolicy, "resolve", _forbidden)
    expected = calculator.estimate_resources([H2], properties=("energy",))
    actual = estimate_ks_resources(
        [H2], library=library, ks_options=options, **tolerances
    )
    assert actual.status == expected.status == "feasible"
    assert actual.requests == expected.requests


def test_registered_libxc_quote_avoids_offline_alias_classification(
    library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    method = "libxc-rks:PBE0"
    options = KsOptions(grid=GridSpec(8, 4, 8))
    offline = ks_resource_request([H2], method=method, ks_options=options)

    monkeypatch.setattr(ks, "resolve_ks_method", _forbidden)
    monkeypatch.setattr(ks, "parse_automatic_libxc_selector", _forbidden)
    monkeypatch.setattr(ks, "functional", _forbidden)
    actual = ks_resource_request(
        [H2], method=method, ks_options=options, library=library
    )
    assert actual.unsupported_reason is None
    assert actual.identity.topology == offline.identity.topology
    assert (
        json.loads(actual.identity.schedule)["ks_options"]
        == json.loads(offline.identity.schedule)["ks_options"]
    )


def test_native_catalog_error_does_not_retry_offline_planning(
    library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    class RefusingLibrary:
        def __getattr__(self, name: str) -> Any:
            if name == "generativeqc_ks_catalog_lookup_v3":

                def refuse(*_args: Any) -> int:
                    return _native.STATUS_NUMERICAL_FAILURE

                return refuse
            return getattr(library, name)

    monkeypatch.setattr(ks, "resolve_ks_method", _forbidden)
    with pytest.raises(RuntimeError, match="error 5"):
        ks_resource_request([H2], library=RefusingLibrary())


def test_cuda_standalone_quote_uses_selected_policy(
    library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1":
        pytest.skip("requires an explicitly Slurm-allocated CUDA product")
    assert os.environ.get("SLURM_JOB_ID")
    options = KsOptions(grid_accuracy="tight")
    monkeypatch.setattr(ks, "resolve_ks_method", _forbidden)
    monkeypatch.setattr(ks, "functional", _forbidden)
    monkeypatch.setattr(GridPolicy, "resolve", _forbidden)
    request = ks_resource_request(
        [H2], backend="cuda", library=library, ks_options=options
    )
    assert request.unsupported_reason is None
    assert request.identity.backend == "cuda"
    grid = json.loads(request.identity.schedule)["ks_options"]["grid"]
    assert GridSpec(**grid).level == 4


def test_explicit_composition_and_dynamic_libxc_keep_their_models(library: Any) -> None:
    composition = resolve_method("PBE0")
    for options in (
        {"method": "pbe-rks", "ks_options": KsOptions(composition=composition)},
        {"method": "libxc:GGA_X_APBE"},
    ):
        offline = ks_resource_request([H2], **options)
        selected = ks_resource_request([H2], library=library, **options)
        assert selected.unsupported_reason is None
        assert selected.identity.topology == offline.identity.topology
        assert (
            json.loads(selected.identity.schedule)["ks_options"]
            == json.loads(offline.identity.schedule)["ks_options"]
        )
