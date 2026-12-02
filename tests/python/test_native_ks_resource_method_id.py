from __future__ import annotations

import ctypes
from types import SimpleNamespace
from typing import Any

import pytest
from generativeqc import GridSpec, KsOptions, _native
from generativeqc._generated_methods import METHOD_NAME_TO_ID
from generativeqc.ks import native_dft_carrier_for_ir, resolve_ks_options
from generativeqc.resources_ks import (
    _cuda_stationary_descriptor,
    _stationary_method_id,
)


@pytest.fixture
def library() -> ctypes.CDLL:
    return _native.load_library(device="cpu", device_id=0)


def test_resource_descriptor_uses_selected_native_method_id(
    library: ctypes.CDLL, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = resolve_ks_options("pbe0-rks", KsOptions(grid=GridSpec(16, 8, 16)))
    carrier = native_dft_carrier_for_ir(model.method_ir)
    expected = METHOD_NAME_TO_ID[carrier]
    query = library.generativeqc_method_from_name
    query.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32)]
    query.restype = ctypes.c_int
    observed_names: list[bytes] = []

    def observed_query(name: bytes, output: Any) -> int:
        observed_names.append(name)
        return query(name, output)

    monkeypatch.setattr(library, "generativeqc_method_from_name", observed_query)
    descriptor = _cuda_stationary_descriptor(
        model,
        precision="fp64",
        max_iterations=100,
        diis_history=8,
        energy_tolerance=1e-10,
        density_tolerance=1e-8,
        screening_tolerance=1e-12,
        library=library,
    )

    assert observed_names == [carrier.encode("ascii")]
    assert descriptor.method == expected


def test_selected_native_rejection_does_not_fall_back_to_python_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from generativeqc import _generated_methods

    def rejected(_name: bytes, _output: Any) -> int:
        return _native.STATUS_INVALID_ARGUMENT

    class ForbiddenMethodMap:
        def get(self, *_args: Any, **_kwargs: Any) -> Any:
            pytest.fail("selected native rejection retried the Python method map")

        def __getitem__(self, _name: str) -> Any:
            pytest.fail("selected native rejection retried the Python method map")

    monkeypatch.setattr(_generated_methods, "METHOD_NAME_TO_ID", ForbiddenMethodMap())
    with pytest.raises(RuntimeError, match="selected native method registry rejected"):
        _stationary_method_id(
            "pbe-rks", SimpleNamespace(generativeqc_method_from_name=rejected)
        )


def test_native_method_identity_mismatch_fails_closed() -> None:
    def wrong_id(_name: bytes, output: Any) -> int:
        ctypes.cast(output, ctypes.POINTER(ctypes.c_int32))[0] = METHOD_NAME_TO_ID[
            "lda-rks"
        ]
        return _native.STATUS_SUCCESS

    library = SimpleNamespace(generativeqc_method_from_name=wrong_id)
    with pytest.raises(RuntimeError, match="disagrees with packaged method identity"):
        _stationary_method_id("pbe-rks", library)


def test_selected_library_without_method_registry_fails_closed() -> None:
    with pytest.raises(RuntimeError, match="generativeqc_method_from_name"):
        _stationary_method_id("pbe-rks", SimpleNamespace())


def test_library_free_descriptor_keeps_manifest_mapping() -> None:
    expected = METHOD_NAME_TO_ID["pbe-rks"]
    assert _stationary_method_id("pbe-rks", None) == expected
