"""CUDA R2SCAN admission compares full graphs against selected catalog identity."""

from __future__ import annotations

import ctypes
import os
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from generativeqc import _native
from generativeqc._named_ks import CorrectionRole, _CatalogBindingV2
from generativeqc.calculator import _cuda_r2scan_stationary_catalog_matches
from generativeqc_compiler.method import (
    D4Spec,
    DispersionCorrectionPrimitive,
    resolve_method,
)


def _catalog_library(entries: dict[str, Any]) -> Any:
    def lookup(selector: bytes, size: int, backend: int, output: Any) -> int:
        assert backend == _native.BACKEND_CUDA
        graph = entries.get(selector[:size].decode("utf-8"))
        if graph is None:
            return _native.STATUS_SUCCESS
        binding = ctypes.cast(output, ctypes.POINTER(_CatalogBindingV2)).contents
        binding.identifier = graph.identifier.encode("utf-8")
        binding.identity = graph.identity.encode("ascii")
        binding.spin = 2 if graph.spin == "polarized" else 1
        binding.correction_role = (
            CorrectionRole.BOUND
            if graph.identifier.casefold().startswith("r2scan-3c")
            else CorrectionRole.NONE
        )
        return _native.STATUS_SUCCESS

    return SimpleNamespace(generativeqc_ks_catalog_lookup_v2=lookup)


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_DFT_CUDA_TEST") != "1",
    reason="explicit linked CUDA catalog gate",
)
@pytest.mark.parametrize("spin", ("unpolarized", "polarized"))
def test_cuda_r2scan_admission_matches_linked_catalog(spin: str) -> None:
    library = _native.load_library(device="cuda")
    electronic = resolve_method("R2SCAN", spin=spin)
    composite = resolve_method("R2SCAN-3c", spin=spin)
    assert _cuda_r2scan_stationary_catalog_matches(library, composite, electronic) == (
        True,
        True,
    )


@pytest.mark.parametrize(
    ("spin", "suffix", "composite_selector"),
    (
        ("unpolarized", "rks", "r2scan-3c"),
        ("polarized", "uks", "r2scan-3c-uks"),
    ),
)
def test_cuda_r2scan_admission_matches_catalog_without_compiler_resolution(
    monkeypatch: pytest.MonkeyPatch,
    spin: str,
    suffix: str,
    composite_selector: str,
) -> None:
    electronic = resolve_method("R2SCAN", spin=spin)
    composite = resolve_method("R2SCAN-3c", spin=spin)
    library = _catalog_library(
        {
            f"r2scan-{suffix}": electronic,
            composite_selector: composite,
        }
    )

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("CUDA R2SCAN admission fell back to Python method resolution")

    monkeypatch.setattr("generativeqc_compiler.method.resolve_method", forbidden)
    assert _cuda_r2scan_stationary_catalog_matches(library, composite, electronic) == (
        True,
        True,
    )


@pytest.mark.parametrize(
    ("spin", "suffix", "composite_selector"),
    (
        ("unpolarized", "rks", "r2scan-3c"),
        ("polarized", "uks", "r2scan-3c-uks"),
    ),
)
def test_cuda_r2scan_admission_rejects_custom_electronic_and_correction_graphs(
    monkeypatch: pytest.MonkeyPatch,
    spin: str,
    suffix: str,
    composite_selector: str,
) -> None:
    electronic = resolve_method("R2SCAN", spin=spin)
    composite = resolve_method("R2SCAN-3c", spin=spin)
    library = _catalog_library(
        {
            f"r2scan-{suffix}": electronic,
            composite_selector: composite,
        }
    )
    semilocal = electronic.primitives[0]
    custom_functional = replace(
        semilocal.functional,
        components=tuple(
            (name, coefficient / 2)
            for name, coefficient in semilocal.functional.components
        ),
    )
    custom_electronic = replace(
        electronic,
        primitives=(replace(semilocal, functional=custom_functional),),
    )
    custom_primitives = tuple(
        replace(
            primitive,
            specification=replace(
                primitive.specification,
                profile="standard",
                ga=3.0,
                gc=2.0,
            ),
        )
        if isinstance(primitive, DispersionCorrectionPrimitive)
        and isinstance(primitive.specification, D4Spec)
        else primitive
        for primitive in composite.primitives
    )
    custom_composite = replace(
        composite,
        identifier="r2scan-3c",
        primitives=custom_primitives,
    )

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("CUDA R2SCAN rejection fell back to Python method resolution")

    monkeypatch.setattr("generativeqc_compiler.method.resolve_method", forbidden)
    assert custom_electronic.identity != electronic.identity
    assert custom_composite.identity != composite.identity
    assert _cuda_r2scan_stationary_catalog_matches(
        library, custom_composite, custom_electronic
    ) == (False, False)
