"""CPU stationary forces stay native and isolate failed batch items."""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions, _native
from generativeqc._ks_snapshot import NativeKsSnapshot

H2 = [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))]
PROPERTIES = ("energy", "forces")


def calculator(method: str = "pbe-rks", fitting: str = "none") -> Calculator:
    """Use a small fixed grid to exercise routing independently of grid policy."""
    return Calculator(
        method=method,
        device="cpu",
        density_fitting=fitting,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )


@pytest.mark.parametrize("method", ["pbe-rks", "pbe0-rks"])
@pytest.mark.parametrize("fitting", ["none", "cpu"])
def test_cpu_native_force_fleet_survives_replay_and_item_failure(
    method: str, fitting: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calc = calculator(method, fitting)
    with calc.prepare_batch([H2, H2]) as batch:
        assert batch._native_dft_force_eligible()

        def forbidden(*_args: object, **_kwargs: object) -> None:
            pytest.fail("public CPU force execution entered the retired controller")

        monkeypatch.setattr(batch, "_public_dft_cpu_force", forbidden)
        moved = np.array([[0.0, 0.0, -0.72], [0.0, 0.0, 0.75]])
        for coordinates in (None, None, [moved, moved]):
            result = batch.execute(coordinates, properties=PROPERTIES, strict=True)
            assert result.succeeded
            np.testing.assert_allclose(
                result.items[0].energy, result.items[1].energy, atol=2e-10
            )
            np.testing.assert_allclose(
                result.items[0].forces, result.items[1].forces, atol=2e-8, rtol=0
            )
        energy = batch.execute(properties=("energy",), strict=True)
        assert all(item.forces is None for item in energy.items)
        failed = batch.execute([np.full((2, 3), np.nan), None], properties=PROPERTIES)
        assert failed.failure_indices == (0,)
        assert failed.items[0].forces is None and failed.items[1].forces is not None
        recovered = batch.execute(properties=PROPERTIES, strict=True)
        assert recovered.succeeded


def test_former_size_ceiling_keeps_native_force_and_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The former fixture-sized primitive-work ceiling must not push this fleet
    # into a compatibility consumer with its own diagnostic admission limit.
    # Mixed-route ownership is exercised separately by narrowing one slot.
    large = [("He", (float(i % 4) * 4, float(i // 4) * 4, 0.0)) for i in range(13)]
    calc = calculator()
    reference = calc.singlepoint(H2, properties=PROPERTIES)
    with calc.prepare_batch([H2, large]) as batch:
        assert batch._native_dft_force_eligible(0)
        assert batch._native_dft_force_eligible(1)

        def force(index: int, atoms: object) -> tuple:
            pytest.fail("size-only ceiling diverted a qualified native force")

        monkeypatch.setattr(batch, "_public_dft_cpu_force", force)
        result = batch.execute(properties=PROPERTIES)
        assert result.succeeded
        assert np.isfinite(result.items[1].forces).all()
        np.testing.assert_allclose(
            result.items[0].forces, reference.forces, atol=2e-9, rtol=0
        )
        snapshot = NativeKsSnapshot(batch, 0)
        try:
            selected = batch._library.generativeqc_ks_batch_execute_selected_forces_v1
            assert (
                selected(batch._batch, None, 0, None, 0)
                == _native.STATUS_INVALID_ARGUMENT
            )
            with pytest.raises((RuntimeError, ValueError)):
                snapshot.check_current()
        finally:
            snapshot.close()
        recovered = batch.execute(properties=PROPERTIES)
        assert recovered.succeeded
        np.testing.assert_allclose(
            recovered.items[0].forces, reference.forces, atol=2e-9, rtol=0
        )


@pytest.mark.parametrize("strict", [False, True])
def test_incomplete_force_routing_rejects_before_replay(
    strict: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    with calculator().prepare_batch([H2, H2]) as batch:
        monkeypatch.setattr(
            batch._library, "generativeqc_ks_batch_supported_properties_v1", None
        )

        def forbidden(*_args: object) -> None:
            pytest.fail("incomplete force routing must not execute SCF or derivatives")

        monkeypatch.setattr(batch, "_public_dft_cpu_force", forbidden)
        with monkeypatch.context() as patch:
            patch.setattr(batch._library, "generativeqc_batch_execute", forbidden)
            with pytest.raises(
                NotImplementedError, match="prepared KS batch property query"
            ):
                batch.execute(properties=PROPERTIES, strict=strict)

        energy = batch.execute(properties=("energy",), strict=True)
        assert energy.succeeded and all(item.forces is None for item in energy.items)


def test_native_batch_execution_error_never_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with calculator().prepare_batch([H2, H2]) as batch:
        monkeypatch.setattr(
            batch._library,
            "generativeqc_batch_execute",
            lambda *args: _native.STATUS_OUT_OF_MEMORY,
        )

        def forbidden(*args: object) -> None:
            pytest.fail("a native execution error was treated as a capability miss")

        monkeypatch.setattr(batch, "_public_dft_cpu_force", forbidden)
        with pytest.raises(RuntimeError, match="out of memory"):
            batch.execute(properties=PROPERTIES)


@pytest.mark.parametrize("method,xc", [("pbe-uks", "PBE"), ("pbe0-uks", "PBE0")])
@pytest.mark.parametrize("fitting", ["none", "cpu"])
def test_cpu_force_fleet_and_final_state_match_independent_oracle(
    method: str, xc: str, fitting: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The selected native consumer preserves independent E/F/D/W acceptance."""
    pytest.importorskip("pyscf")
    from generativeqc._dft_gradient import StationaryKsState
    from generativeqc_compiler.dft import NativeAO
    from test_dft_complete_cpu import independent_global_hybrid_gradient
    from test_native_uks_forces import assert_reference_state

    calc = calculator(method, fitting)
    with (
        calc.prepare_batch([H2, H2], charges=[1, 1], multiplicities=[2, 2]) as batch,
        NativeAO(H2, charge=1, multiplicity=2) as basis,
    ):
        assert batch._native_dft_force_eligible()

        def forbidden(*_args: object, **_kwargs: object) -> None:
            pytest.fail("public CPU force execution entered the retired controller")

        monkeypatch.setattr(batch, "_public_dft_cpu_force", forbidden)
        results = batch.execute(properties=PROPERTIES, strict=True).items
        state = StationaryKsState.from_native(batch, basis)
        try:
            energy, gradient, reference = independent_global_hybrid_gradient(
                basis,
                state,
                method,
                xc=xc,
                density_fitting=fitting == "cpu",
                return_mean_field=True,
            )
            for result in results:
                assert result.energy == pytest.approx(energy, abs=2e-9)
                np.testing.assert_allclose(result.forces, -gradient, atol=2e-7, rtol=0)
            assert_reference_state(basis, state, reference)
        finally:
            state._source.close()
