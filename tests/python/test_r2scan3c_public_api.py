"""Public named r2SCAN-3c selectors preserve the canonical MethodIR contract."""

import ctypes
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from generativeqc import (
    Calculator,
    GridSpec,
    KsOptions,
    _native,
    load_r2scan3c_basis,
    method_capabilities,
    r2scan3c,
)
from generativeqc_compiler.method import resolve_method

H2 = [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))]
GRID = GridSpec(radial_points=12, angular_polar=4, angular_azimuth=8)


@pytest.mark.parametrize(
    ("name", "spin", "electronic"),
    [
        ("r2scan-3c", "unpolarized", "r2scan-rks"),
        ("r2scan-3c-rks", "unpolarized", "r2scan-rks"),
        ("r2scan-3c-uks", "polarized", "r2scan-uks"),
    ],
)
def test_named_selector_resolves_canonical_graph_and_basis(
    name: str, spin: str, electronic: str
) -> None:
    calculator = Calculator(method=name, ks_options=KsOptions(grid=GRID))
    expected = resolve_method("R2SCAN-3c", spin=spin)
    assert calculator.method_ir == expected
    assert calculator._method_name == electronic
    assert calculator._basis.identity == load_r2scan3c_basis().identity
    assert calculator._basis.representation == "spherical"


def test_native_fixed_basis_query_returns_the_canonical_source_dto() -> None:
    library = _native.load_library(device="cpu")
    query = library.generativeqc_r2scan3c_basis_record_v1
    query.argtypes = []
    query.restype = ctypes.c_char_p

    source = (
        Path(__file__).resolve().parents[2]
        / "python/generativeqc/data/r2scan3c/def2-mtzvpp-h-ar.json"
    ).read_bytes()
    assert query() == source

    basis = load_r2scan3c_basis(library=library)
    binding = resolve_method("R2SCAN-3c").basis
    assert basis.identity == binding.basis_identity
    assert basis.representation == "spherical"
    assert tuple(item.atomic_number for item in basis.elements) == tuple(range(1, 19))
    binding.require_atomic_numbers((1, 18))
    with pytest.raises(ValueError, match="does not support atomic numbers"):
        binding.require_atomic_numbers((19,))


def test_default_canonical_admission_uses_native_basis_without_reading_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_file_load(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("canonical admission attempted to read package JSON")

    monkeypatch.setattr(r2scan3c, "load_basis", reject_file_load)
    method_ir = resolve_method("R2SCAN-3c", spin="polarized")
    cases = (
        ("r2scan-3c-rks", "unpolarized"),
        (method_ir, "polarized"),
    )
    for method, spin in cases:
        calculator = Calculator(method=method, ks_options=KsOptions(grid=GRID))
        expected = resolve_method("R2SCAN-3c", spin=spin).basis
        assert calculator._basis.identity == expected.basis_identity
        assert calculator._basis.representation == "spherical"


def test_selected_native_basis_rejection_never_falls_back_to_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_file_load(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("native refusal must not retry the package JSON")

    monkeypatch.setattr(r2scan3c, "load_basis", reject_file_load)
    with pytest.raises(RuntimeError, match="lacks the r2SCAN-3c basis record protocol"):
        load_r2scan3c_basis(library=SimpleNamespace())
    with pytest.raises(RuntimeError, match="catalog rejected its fixed-basis record"):
        load_r2scan3c_basis(
            library=SimpleNamespace(generativeqc_r2scan3c_basis_record_v1=lambda: None)
        )


@pytest.mark.parametrize("name", ["r2scan-3c", "r2scan-3c-rks", "r2scan-3c-uks"])
def test_named_selector_has_conservative_public_capabilities(name: str) -> None:
    capabilities = method_capabilities(name)
    assert capabilities.method == name
    assert capabilities.family == "density_functional"
    assert capabilities.available
    assert capabilities.supports_batch
    assert capabilities.supported_properties == frozenset({"energy"})


def test_named_selector_rejects_changed_defining_basis() -> None:
    with pytest.raises(ValueError, match="expected basis"):
        Calculator(
            method="r2scan-3c-rks",
            basis="sto-3g",
            ks_options=KsOptions(grid=GRID),
        )


def test_named_selector_energy_batch_and_changed_geometry_match_fresh_execution() -> (
    None
):
    calculator = Calculator(
        method="r2scan-3c-rks",
        device="cpu",
        ks_options=KsOptions(grid=GRID),
        max_iterations=200,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    direct = calculator.singlepoint(H2, properties=("energy",))
    moved = np.asarray([atom[1] for atom in H2], dtype=np.float64)
    moved[1] += [0.02, -0.03, 0.06]
    moved_atoms = [
        (symbol, tuple(xyz)) for (symbol, _), xyz in zip(H2, moved, strict=True)
    ]
    fresh = calculator.singlepoint(moved_atoms, properties=("energy",))

    with calculator.prepare_batch([H2, H2], warm_start=False) as batch:
        first = batch.execute(strict=True, properties=("energy",))
        replay = batch.execute(
            coordinates=[moved, None], strict=True, properties=("energy",)
        )

    assert first.items[0].energy == pytest.approx(direct.energy, abs=2e-10)
    assert replay.items[0].energy == pytest.approx(fresh.energy, abs=2e-10)
    assert replay.items[1].energy == pytest.approx(direct.energy, abs=2e-10)
