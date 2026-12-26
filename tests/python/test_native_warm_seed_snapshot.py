"""Native snapshot lifetime, scientific replay and authoritative transport errors."""

from __future__ import annotations

import ctypes as ct
import os
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from generativeqc import (
    Calculator,
    GridSpec,
    KsOptions,
    PrecisionCalculator,
    PrecisionPolicy,
    ResourceBudget,
    _native,
)
from generativeqc import _warm_seed_native as native
from generativeqc._precision_batch import _SeedHistory
from generativeqc.accuracy import ObservableTarget, TargetAccuracy

SYSTEMS = [
    [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))],
    [("He", (0.0, 0.0, 0.0))],
]


def forbidden(*args: Any, **kwargs: Any) -> None:
    """Current-library audit staging must never reconstruct descriptor arrays."""
    raise AssertionError("native snapshot delegated to descriptor compatibility")


@pytest.fixture(params=("cpu", "cuda"))
def backend(request: pytest.FixtureRequest) -> str:
    """Require an explicitly scheduled device for the actual CUDA variants."""
    if request.param == "cuda":
        if os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1":
            pytest.skip("requires explicit CUDA qualification")
        assert os.environ.get("SLURM_JOB_ID"), "real CUDA tests require Slurm"
    return request.param


@pytest.mark.parametrize("method", ("rhf", "uhf", "pbe-rks", "pbe-uks"))
def test_snapshot_outlives_source_and_replays_moved_frozen_seeds(
    method: str, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    options = (
        {"ks_options": KsOptions(grid=GridSpec(12, 6, 12))} if "pbe" in method else {}
    )
    calculator = Calculator(
        method=method, device=backend, initial_guess=None, **options
    )
    assert hasattr(calculator._library, "generativeqc_batch_capture_warm_seeds_v1")
    for symbol in (
        "generativeqc_batch_get_hf_warm_state",
        "generativeqc_batch_restore_hf_warm_states",
    ):
        monkeypatch.setattr(calculator._library, symbol, forbidden)
    moved = np.array([[0, 0, -0.7], [0.1, 0, 0.7]])
    with calculator.prepare_batch(SYSTEMS) as source:
        bound, largest = native.seed_capacity(source)
        cold = native.capture_snapshot(source, bound)
        assert cold.numeric_bytes == 0 and cold.diagnostic_arrays() == []
        cold.close()
        wide_limit = native.capture_snapshot(source, 1 << 40)
        assert wide_limit.numeric_bytes == 0
        wide_limit.close()
        expected = source.execute(
            [moved, None], properties=("energy", "forces"), strict=True
        )
        snapshot = native.capture_snapshot(source, bound)
        assert (
            snapshot.numeric_bytes == bound
            and snapshot.largest_density_bytes == largest
        )
        arrays = snapshot.diagnostic_arrays()
        assert all(not value.flags.writeable for value in arrays)
        source.clear_warm_starts()
    calculator.clear_cache()
    # A fresh facade/context has the same model. The lease contains no source
    # handles and retains frozen source coordinates through repeated restores.
    target_calculator = Calculator(
        method=method, device=backend, initial_guess=None, **options
    )
    for symbol in (
        "generativeqc_batch_get_hf_warm_state",
        "generativeqc_batch_restore_hf_warm_states",
    ):
        monkeypatch.setattr(target_calculator._library, symbol, forbidden)
    with target_calculator.prepare_batch(SYSTEMS) as target:
        for _ in range(2):
            target.set_warm_start_updates(False)
            snapshot.restore(target)
            actual = target.execute(
                [moved, None], properties=("energy", "forces"), strict=True
            )
            for result, reference in zip(actual.items, expected.items, strict=True):
                if backend == "cuda":
                    assert result.executed_backend == "cuda"
                assert result.energy == pytest.approx(reference.energy, abs=2e-10)
                np.testing.assert_allclose(
                    result.forces, reference.forces, atol=2e-9, rtol=0
                )
            for retained, original in zip(
                snapshot.diagnostic_arrays(), arrays, strict=True
            ):
                np.testing.assert_array_equal(retained, original)
            target.clear_warm_starts()
    target_calculator.clear_cache()
    with pytest.raises(ValueError, match="different native library"):
        snapshot.restore(SimpleNamespace(_library=SimpleNamespace(_handle=-1)))
    snapshot.close()
    snapshot.close()
    with pytest.raises(RuntimeError, match="closed"):
        snapshot.diagnostic_arrays()
    # Diagnostic copies remain valid after their native storage is destroyed.
    assert arrays[0].shape == ((8,) if method in ("uhf", "pbe-uks") else (4,))


def test_missing_snapshot_protocol_rejects_the_selected_installation() -> None:
    with pytest.raises(RuntimeError, match="required warm-seed protocol"):
        native.capture_snapshot(SimpleNamespace(_library=SimpleNamespace()), 0)
    library = SimpleNamespace(generativeqc_batch_capture_warm_seeds_v1=lambda *args: 0)
    with pytest.raises(RuntimeError, match="required warm-seed protocol"):
        native.capture_snapshot(SimpleNamespace(_library=library), 0)


def test_budgeted_snapshot_restore_retains_resource_diagnostics(backend: str) -> None:
    calculator = Calculator(
        method="rhf",
        device=backend,
        initial_guess=None,
        resource_budget=ResourceBudget(host_bytes=256 << 20),
    )
    assert hasattr(calculator._library, "generativeqc_batch_capture_warm_seeds_v1")
    with calculator.prepare_batch(SYSTEMS) as source:
        source.execute(properties=("energy",), strict=True)
        lease = _SeedHistory(
            source._library, source.system_count, native.seed_capacity(source)[0]
        )
        lease.capture(0, source)
    with calculator.prepare_batch(SYSTEMS) as target:
        lease.restore(0, target, updates=False)
        observation = target.resource_diagnostics["warm_restore"]
        assert target.resource_diagnostics["phase"] == "warm_restore"
        # CPU restore does not run an SCF iteration, so its iteration-boundary
        # sampler may honestly report unavailable. CUDA retains its device ledger.
        assert observation["complete_plan_peak"] is False
        assert observation["status"] in ("observed", "unavailable")
        if backend == "cuda":
            assert observation["scope_owner"] == "native-prepared-owner"
            assert observation["status"] == "observed"
            assert observation["device_ledger"] is not None
        result = target.execute(properties=("energy",), strict=True)
        assert all(item.converged for item in result.items)
    calculator.clear_cache()


def test_selected_capture_refusal_is_authoritative() -> None:
    library = SimpleNamespace(
        generativeqc_batch_capture_warm_seeds_v1=lambda *args: (
            _native.STATUS_NOT_IMPLEMENTED
        ),
        generativeqc_batch_restore_warm_seeds_v1=forbidden,
        generativeqc_warm_seed_snapshot_read_v1=forbidden,
        generativeqc_warm_seed_snapshot_destroy=forbidden,
        generativeqc_status_message=lambda status: b"snapshot owner unavailable",
    )
    with pytest.raises(NotImplementedError):
        native.capture_snapshot(
            SimpleNamespace(_library=library, _batch=None, _context=None), 0
        )


def test_cpu_precision_history_complete_audits_match_pyscf() -> None:
    """Keep both same-model histories separate from fresh audit work."""
    pyscf = pytest.importorskip("pyscf")
    atoms = SYSTEMS[0]
    xyz = np.asarray([position for _, position in atoms])
    moved = xyz + [[0.0, 0.0, 0.0], [0.01, 0.0, 0.02]]
    references = []
    for coordinates in (xyz, moved):
        molecule = pyscf.gto.M(
            atom=[("H", tuple(row)) for row in coordinates],
            unit="Bohr",
            basis="sto-3g",
            verbose=0,
        )
        reference = pyscf.scf.RHF(molecule)
        reference.conv_tol = 1e-13
        energy = reference.kernel()
        assert reference.converged
        references.append((energy, -reference.nuc_grad_method().kernel()))

    target = TargetAccuracy(
        (ObservableTarget("energy", "absolute", "Eh", absolute=1e-8),)
    )
    calculator = PrecisionCalculator(
        method="rhf", initial_guess=None, policy=PrecisionPolicy("fp64", target=target)
    )
    try:
        with calculator.prepare_batch([atoms]) as batch:
            for index, coordinates in enumerate((None, None, [moved], [moved])):
                result = batch.execute(
                    coordinates, strict=True, properties=("energy", "forces")
                )
                item = result.items[0]
                energy, forces = references[index >= 2]
                assert item.energy == pytest.approx(energy, abs=1e-8)
                np.testing.assert_allclose(item.forces, forces, atol=1e-7, rtol=0)
                assert item.precision_validation.solve_count == 2
                audit = result.precision_validation["audit_calls"][0]
                assert audit["completed"] and audit["warm_start_used"] == (index == 1)
                assert item.warm_start_used == (index > 0)
                batch.set_warm_start_updates(False)
    finally:
        calculator.clear_cache()


@pytest.mark.parametrize("clear", (False, True))
def test_ks_candidate_replays_without_python_preparation(
    backend: str, clear: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An aborted reconstruction keeps the original recipe and independent seeds."""
    target = TargetAccuracy(
        (ObservableTarget("energy", "absolute", "Eh", absolute=1e-8),)
    )
    calculator = PrecisionCalculator(
        method="pbe-rks",
        device=backend,
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12), tile_points=31),
        policy=PrecisionPolicy("fp64", target=target),
    )
    try:
        with calculator.prepare_batch(SYSTEMS) as batch:
            cold = batch.execute(strict=True, properties=("energy",))
            assert all(
                item.precision_validation.solve_count == 2 for item in cold.items
            )
            assert batch._owner is None
            dormant = batch._replay_owner
            assert dormant is not None and not dormant._batch.value
            recipe_bytes = batch._history.replay_bytes
            assert 0 < recipe_bytes < batch._history.host_bytes[0]

            if clear:
                batch.clear_warm_starts()
                assert batch._history.host_bytes[0] == recipe_bytes
            batch.set_warm_start_updates(False)
            monkeypatch.setattr(batch._calculator, "prepare_batch", forbidden)
            with pytest.raises(RuntimeError, match="GENERATIVEQC error"):
                batch._history.snapshots.resume(
                    dormant, b"stale-model", present=not clear, updates=False
                )
            assert not dormant._batch.value

            symbol = "generativeqc_internal_precision_seed_history_resume_v1"
            with monkeypatch.context() as failure:
                failure.setattr(
                    dormant._library, symbol, lambda *_: _native.STATUS_OUT_OF_MEMORY
                )
                with pytest.raises(MemoryError, match="resource capacity"):
                    batch.execute(strict=True, properties=("energy",))
                assert batch._owner is None and not dormant._batch.value
                assert batch._history.replay_bytes == recipe_bytes

            replayed = batch.execute(strict=True, properties=("energy",))
            for first, second in zip(cold.items, replayed.items, strict=True):
                assert second.warm_start_used is not clear
                assert second.energy == pytest.approx(first.energy, abs=1e-10)
                assert second.precision_validation.solve_count == 2

            # Verify resumed batches resize per-item gfn2_scc_states (returns
            # NOT_IMPLEMENTED rather than INVALID_ARGUMENT for item 0).
            if dormant._batch.value:
                get_gfn2 = (
                    dormant._library.generativeqc_internal_batch_get_gfn2_scc_state_v1
                )
                get_gfn2.argtypes = [
                    ct.c_void_p,
                    ct.c_size_t,
                    ct.POINTER(ct.c_double),
                    ct.c_size_t,
                ]
                get_gfn2.restype = ct.c_int
                buf = (ct.c_double * 4)()
                assert (
                    get_gfn2(dormant._batch, 0, buf, 4)
                    == _native.STATUS_NOT_IMPLEMENTED
                )
    finally:
        calculator.clear_cache()


def test_malformed_capture_receipt_releases_native_handle() -> None:
    released = []

    def capture(batch: Any, maximum: int, info: Any, handle: Any) -> int:
        ct.cast(handle, ct.POINTER(ct.c_void_p))[0] = ct.c_void_p(1)
        ct.cast(info, ct.POINTER(native._SnapshotInfo)).contents.numeric_bytes = (
            maximum + 1
        )
        return 0

    library = SimpleNamespace(
        generativeqc_batch_capture_warm_seeds_v1=capture,
        generativeqc_batch_restore_warm_seeds_v1=forbidden,
        generativeqc_warm_seed_snapshot_read_v1=forbidden,
        generativeqc_warm_seed_snapshot_destroy=lambda handle: released.append(
            handle.value
        ),
    )
    batch = SimpleNamespace(
        _library=library, _batch=None, _context=None, system_count=0
    )
    with pytest.raises(RuntimeError, match="invalid receipt"):
        native.capture_snapshot(batch, 0)
    assert released == [1]
