"""Native fitted WB97X force capacity and geometry replay on CUDA."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest


def test_fitted_wb97x_spherical_d_force_at_minimum_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not os.environ.get("GENERATIVEQC_LIBXC_RANGE_FORCE_CUDA"):
        pytest.skip("opt-in native range analytic force gate")

    from generativeqc import (
        BasisProvenance,
        BasisSet,
        BasisShell,
        Calculator,
        ElementBasis,
        GridSpec,
        KsOptions,
        ResourceBudget,
    )
    from generativeqc.profiles import canonical_hash
    from test_r1_native_forces import forbid_python_force

    pyscf = pytest.importorskip("pyscf")
    from pyscf import gto

    def spherical_basis(name: str, pyscf_name: str) -> BasisSet:
        raw = {symbol: gto.basis.load(pyscf_name, symbol) for symbol in ("H", "O")}
        return BasisSet(
            name,
            tuple(
                ElementBasis(
                    number,
                    tuple(
                        BasisShell(
                            shell[0],
                            tuple(str(row[0]) for row in shell[1:]),
                            tuple(
                                tuple(str(value) for value in column)
                                for column in list(zip(*shell[1:], strict=True))[1:]
                            ),
                        )
                        for shell in raw[symbol]
                    ),
                )
                for number, symbol in ((1, "H"), (8, "O"))
            ),
            BasisProvenance(
                "PySCF installed basis",
                pyscf.__version__,
                "Apache-2.0",
                canonical_hash(raw),
            ),
            representation="spherical",
        )

    orbital = spherical_basis("6-31G(d)", "6-31g*")
    auxiliary = spherical_basis("def2-universal-JKFIT", "def2-universal-jkfit")
    assert max(shell.angular_momentum for shell in orbital.by_element[8].shells) == 2
    assert max(shell.angular_momentum for shell in auxiliary.by_element[8].shells) == 4
    forbid_python_force(monkeypatch)
    # This environment control belongs to the legacy radial routes.
    monkeypatch.setenv("GENERATIVEQC_DF_RANGE_EXCHANGE", "direct")
    calculator = Calculator(
        method="wb97x-rks",
        basis=orbital,
        auxiliary_basis=auxiliary,
        basis_representation="spherical",
        device="cuda",
        density_fitting="cuda",
        precision="fp64",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec.treutler(2)),
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        screening_tolerance=1e-14,
        max_iterations=200,
    )
    atoms = (
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.16, -0.24, 1.82)),
        ("H", (1.66, 0.31, -0.56)),
    )
    assert "forces" in calculator.capabilities.supported_properties
    properties = ("energy", "forces")
    cached = calculator.estimate_resources(
        [atoms], properties=properties
    ).require_feasible()
    assert (
        json.loads(cached.requests[0].identity.schedule)["wb97x_range_exchange"] == "df"
    )
    stationary = {
        dict(candidate.decisions)["cuda_stationary_cache"]: next(
            estimate.bytes
            for estimate in candidate.estimates
            if estimate.name == "all native KS stationary CUDA consumers"
        )
        for candidate in cached.requests[0].candidates
    }
    assert 0 < stationary["minimum"] < stationary["cached"]
    minimum = cached.peak_bytes["device"] - stationary["cached"] + stationary["minimum"]
    rejected = calculator.estimate_resources(
        [atoms], properties=properties, budget=ResourceBudget(device_bytes=minimum - 1)
    )
    assert rejected.status == "infeasible"
    capped = calculator.estimate_resources(
        [atoms], properties=properties, budget=ResourceBudget(device_bytes=minimum)
    ).require_feasible()
    assert capped.peak_bytes["device"] == minimum
    moved_positions = np.array([xyz for _, xyz in atoms])
    moved_positions[2, 0] += 0.025
    moved_atoms = tuple(
        (symbol, xyz) for (symbol, _), xyz in zip(atoms, moved_positions, strict=True)
    )

    with calculator.prepare_batch([atoms], resource_plan=capped) as batch:
        assert batch._native_dft_force_eligible()
        (cold,) = batch.execute(properties=properties, strict=True).items
        (warm,) = batch.execute(properties=properties, strict=True).items
        (moved,) = batch.execute(
            [moved_positions], properties=properties, strict=True
        ).items
        assert batch._native_dft_force_eligible()
        receipt = batch.resource_diagnostics["observation"]["device_ledger"]
        assert receipt["admission"]["combined_peak_bytes"] <= minimum

    fresh = calculator.singlepoint(moved_atoms, properties=properties)
    for result in (cold, warm, moved, fresh):
        assert result.executed_backend == "cuda" and result.converged
        assert result.forces is not None
        assert np.isfinite(result.forces).all()
        np.testing.assert_allclose(result.forces.sum(axis=0), 0, atol=2e-8, rtol=0)
    assert warm.warm_start_used
    for replay, reference in ((warm, cold), (moved, fresh)):
        assert replay.energy == pytest.approx(reference.energy, abs=1e-9, rel=0)
        np.testing.assert_allclose(replay.forces, reference.forces, atol=1e-7, rtol=0)
