"""CPU public force admission and refusal use the same prepared endpoint."""

from dataclasses import replace

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions, _native
from generativeqc.batch import PreparedBatch


@pytest.mark.parametrize("fitting", ["cpu", "auto"])
def test_cpu_range_force_keeps_the_prepared_disposition(
    fitting: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Do not export a CPU snapshot when the actual fit declines force work."""
    atoms = [("H", (0.0, 0.0, 0.0)), ("H", (0.15, 0.13, 1.5))]
    calculator = Calculator(
        method="cam-b3lyp-rks",
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        density_fitting=fitting,
        device="cpu",
        ks_options=KsOptions(grid=GridSpec(12, 4, 8)),
    )
    # Conservative method metadata may stop an unsupported request before the
    # dispatch under test. Make it optimistic without changing native admission.
    monkeypatch.setattr(
        calculator,
        "_capabilities",
        replace(
            calculator._capabilities,
            supported_properties=frozenset(("energy", "forces")),
        ),
    )

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("public CPU force dispatch entered the compatibility controller")

    monkeypatch.setattr(PreparedBatch, "_public_dft_cpu_force", forbidden)
    with calculator.prepare_batch([atoms], warm_start=True) as batch:
        admitted = batch._native_dft_force_eligible(0)
        force = batch.execute(properties=("energy", "forces")).items[0]
        if admitted:
            assert force.converged and force.forces is not None
            assert np.isfinite(force.forces).all()
        else:
            assert force.status == _native.STATUS_NOT_IMPLEMENTED
            assert force.forces is None
        energy = batch.execute(strict=True, properties=("energy",)).items[0]
        assert energy.converged and np.isfinite(energy.energy)


def test_unmocked_cpu_fitted_rsh_force_uses_the_prepared_native_owner() -> None:
    """A publicly supported CPU fitted range-separated force avoids Python replay."""
    atoms = [("H", (0.0, 0.0, 0.0)), ("H", (0.15, 0.13, 1.5))]
    calculator = Calculator(
        method="wb97m-v-rks",
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        density_fitting="auto",
        device="cpu",
        ks_options=KsOptions(grid=GridSpec(12, 4, 8)),
    )

    assert "forces" in calculator.capabilities.supported_properties
    with calculator.prepare_batch([atoms], warm_start=True) as batch:
        assert batch._native_dft_force_eligible(0)
        result = batch.execute(strict=True, properties=("energy", "forces")).items[0]

    assert result.converged and result.forces is not None
    assert np.isfinite(result.forces).all()
