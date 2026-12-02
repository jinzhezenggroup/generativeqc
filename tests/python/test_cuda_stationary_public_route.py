"""Public CUDA stationary forces stay native, including strict-refined AUTO and per-slot refusal."""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions, _native
from generativeqc._dft_gradient import StationaryKsState
from generativeqc.batch import PreparedBatch

H2 = [("H", (0.12, -0.09, -0.71)), ("H", (-0.08, 0.13, 0.79))]
HEH = [("He", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))]
O2 = [("O", (0.0, 0.0, -1.1)), ("O", (0.0, 0.0, 1.1))]
WATER = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.43, 1.11)),
    ("H", (0.0, -1.43, 1.11)),
]
GRID = GridSpec(radial_points=24, angular_polar=8, angular_azimuth=16)


def _require_slurm_cuda() -> None:
    if os.environ.get("GENERATIVEQC_DFT_CUDA_TEST") != "1":
        pytest.skip("set GENERATIVEQC_DFT_CUDA_TEST=1 inside a Slurm GPU allocation")
    assert os.environ.get("SLURM_JOB_ID"), "real GPU tests require Slurm"


def _forbid_python_force_and_compiler(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail(
            "public CUDA force execution entered retired Python/compiler orchestration"
        )

    monkeypatch.setattr(PreparedBatch, "_public_dft_cuda_force", forbidden)
    monkeypatch.setattr(PreparedBatch, "_public_dft_cpu_force", forbidden)
    monkeypatch.setattr(PreparedBatch, "_stationary_cuda_compiler", forbidden)


@pytest.mark.parametrize(
    ("method", "atoms", "charge", "multiplicity", "reference_xc"),
    [
        ("lda-rks", WATER, 0, 1, "LDA_X,LDA_C_PW"),
        ("pbe-rks", WATER, 0, 1, "PBE"),
        ("pbe-uks", HEH, 0, 2, "PBE"),
        ("pbe0-rks", WATER, 0, 1, "PBE0"),
        ("pbe0-uks", HEH, 0, 2, "PBE0"),
        ("b3lyp-rks", WATER, 0, 1, "B3LYP"),
        ("r2scan-rks", WATER, 0, 1, "R2SCAN"),
        ("wb97m-v-rks", H2, 0, 1, None),
    ],
)
def test_cuda_precision_auto_native_forces_match_independent_oracle(
    method: str,
    atoms: list[tuple[str, tuple[float, float, float]]],
    charge: int,
    multiplicity: int,
    reference_xc: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ordinary precision='auto' CUDA forces use the native owner with strict FP64 closure."""
    _require_slurm_cuda()
    if reference_xc is not None:
        pytest.importorskip("pyscf")

    calc = Calculator(
        method=method,
        basis="sto-3g",
        basis_representation="spherical",
        device="cuda",
        precision="auto",
        ks_options=KsOptions(grid=GRID),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
        max_iterations=200,
    )
    assert "forces" in calc.capabilities.supported_properties

    with calc.prepare_batch(
        [atoms], charges=[charge], multiplicities=[multiplicity], warm_start=True
    ) as energy_batch:
        energy_baseline = energy_batch.execute(
            strict=True, properties=("energy",)
        ).items[0]
        energy_d2h = energy_batch.ks_transport_diagnostics[0].matrix_d2h_bytes

    moved = np.asarray([pos for _, pos in atoms], dtype=np.float64)
    moved[0, 2] -= 0.05
    moved[1, 2] += 0.05
    moved_atoms = [
        (sym, tuple(map(float, pos)))
        for (sym, _), pos in zip(atoms, moved, strict=True)
    ]

    with calc.prepare_batch(
        [atoms], charges=[charge], multiplicities=[multiplicity], warm_start=True
    ) as batch:
        assert batch._native_dft_force_eligible(0)
        with monkeypatch.context() as guard:
            _forbid_python_force_and_compiler(guard)
            guard.setattr(
                StationaryKsState,
                "from_native",
                staticmethod(
                    lambda *a, **kw: pytest.fail(
                        "native CUDA AUTO force exported final state to Python"
                    )
                ),
            )
            cold = batch.execute(strict=True, properties=("energy", "forces")).items[0]
            cold_d2h = batch.ks_transport_diagnostics[0].matrix_d2h_bytes
            warm = batch.execute(strict=True, properties=("energy", "forces")).items[0]
            displaced = batch.execute(
                [moved], strict=True, properties=("energy", "forces")
            ).items[0]
        assert batch._stationary_cuda_execution is None
        assert batch._snapshot_grid_cache is None
        assert cold.executed_backend == "cuda" and cold.converged
        assert warm.converged and warm.warm_start_used
        assert displaced.converged
        assert cold_d2h == energy_d2h
        assert cold.energy == pytest.approx(energy_baseline.energy, abs=2e-9)
        np.testing.assert_allclose(warm.forces, cold.forces, atol=2e-8, rtol=0)
        np.testing.assert_allclose(cold.forces.sum(axis=0), 0.0, atol=1e-9, rtol=0)

    # Compare against strict FP64 native singlepoint on both original and moved geometry.
    fp64_calc = Calculator(
        method=method,
        basis="sto-3g",
        basis_representation="spherical",
        device="cuda",
        precision="fp64",
        ks_options=KsOptions(grid=GRID),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
        max_iterations=200,
    )
    fp64_orig = fp64_calc.singlepoint(
        atoms, charge=charge, multiplicity=multiplicity, properties=("energy", "forces")
    )
    fp64_moved = fp64_calc.singlepoint(
        moved_atoms,
        charge=charge,
        multiplicity=multiplicity,
        properties=("energy", "forces"),
    )
    assert cold.energy == pytest.approx(fp64_orig.energy, abs=2e-9)
    np.testing.assert_allclose(cold.forces, fp64_orig.forces, atol=2e-8, rtol=0)
    assert displaced.energy == pytest.approx(fp64_moved.energy, abs=2e-9)
    np.testing.assert_allclose(displaced.forces, fp64_moved.forces, atol=2e-8, rtol=0)

    if reference_xc is not None:
        from generativeqc_compiler.dft import NativeAO
        from test_dft_complete_cpu import independent_global_hybrid_gradient

        with (
            calc.prepare_batch(
                [atoms], charges=[charge], multiplicities=[multiplicity]
            ) as ref_batch,
            NativeAO(
                atoms,
                basis=calc._basis,
                representation="spherical",
                charge=charge,
                multiplicity=multiplicity,
            ) as basis,
        ):
            ref_batch.execute(strict=True, properties=("energy",))
            state = StationaryKsState.from_native(
                ref_batch, basis, allow_reference_domain=True
            )
            try:
                ref_energy, ref_grad = independent_global_hybrid_gradient(
                    basis, state, method, xc=reference_xc
                )
            finally:
                state._source.close()
        assert cold.energy == pytest.approx(ref_energy, abs=2e-8)
        np.testing.assert_allclose(cold.forces, -ref_grad, atol=2e-7, rtol=0)


def test_cuda_mixed_batch_per_slot_force_refusal_and_neighbor_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In a mixed CUDA fleet, admitted slots run natively while unqualified slots fail per-slot."""
    _require_slurm_cuda()
    _forbid_python_force_and_compiler(monkeypatch)

    # Under def2-tzvp, H2 has max angular momentum 1 (admitted for Direct FP64
    # CUDA PBE0) while O2 has f-shells (angular momentum 3, unqualified for
    # Direct PBE0 native CUDA forces).
    calc = Calculator(
        method="pbe0-rks",
        basis="def2-tzvp",
        basis_representation="spherical",
        device="cuda",
        precision="fp64",
        ks_options=KsOptions(grid=GridSpec(12, 4, 8)),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
        max_iterations=200,
    )
    h2_ref = calc.singlepoint(H2, properties=("energy", "forces"))

    with calc.prepare_batch([H2, O2], warm_start=True) as batch:
        assert batch._native_dft_force_eligible(0)
        assert not batch._native_dft_force_eligible(1)

        # Prime warm energy on both slots first; a subsequent refused force on
        # slot 1 must preserve slot 1's state and isolate slot 0.
        warm_energy = batch.execute(strict=True, properties=("energy",))
        assert warm_energy.succeeded

        mixed = batch.execute(properties=("energy", "forces"))
        assert mixed.failure_indices == (1,)
        assert mixed.items[0].succeeded and mixed.items[0].converged
        assert mixed.items[0].forces is not None
        np.testing.assert_allclose(
            mixed.items[0].forces, h2_ref.forces, atol=2e-8, rtol=0
        )
        assert mixed.items[1].status == _native.STATUS_NOT_IMPLEMENTED
        assert mixed.items[1].forces is None
        assert batch._stationary_cuda_execution is None
        assert batch._snapshot_grid_cache is None

        with pytest.raises(RuntimeError, match="batched item failures: 1:"):
            batch.execute(strict=True, properties=("energy", "forces"))

        # Energy-only replay still succeeds on both items.
        replay = batch.execute(strict=True, properties=("energy",))
        assert replay.succeeded
        assert all(item.forces is None for item in replay.items)


def test_cuda_all_refused_force_batch_keeps_native_disposition_and_energy_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When all CUDA slots refuse forces, native per-slot refusal applies without Python fallback."""
    _require_slurm_cuda()
    _forbid_python_force_and_compiler(monkeypatch)

    calc = Calculator(
        method="pbe0-rks",
        basis="def2-tzvp",
        basis_representation="spherical",
        device="cuda",
        precision="fp64",
        ks_options=KsOptions(grid=GridSpec(12, 4, 8)),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
        max_iterations=200,
    )
    monkeypatch.setattr(
        calc,
        "_capabilities",
        replace(
            calc._capabilities,
            supported_properties=frozenset(("energy", "forces")),
        ),
    )
    with calc.prepare_batch([O2], warm_start=True) as batch:
        assert not batch._native_dft_force_eligible(0)
        refused = batch.execute(properties=("energy", "forces")).items[0]
        assert refused.status == _native.STATUS_NOT_IMPLEMENTED
        assert refused.forces is None
        assert batch._stationary_cuda_execution is None

        energy = batch.execute(strict=True, properties=("energy",)).items[0]
        assert energy.converged and np.isfinite(energy.energy)
