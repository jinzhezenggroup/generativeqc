"""CPU density-fitted CCSD(T) with an exact RHF reference and analytic force."""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc import Calculator


@pytest.mark.parametrize("auxiliary", ("sto-3g", "def2-svp"))
def test_closed_shell_df_ccsdt_energy_and_force(auxiliary: str) -> None:
    """Compare correlation/triples and independently reconverged displaced energies."""
    pyscf = pytest.importorskip("pyscf")
    dfccsd = pytest.importorskip("pyscf.cc.dfccsd")
    pyscf.lib.num_threads(1)
    distance = 3.05
    step = 2.0e-4

    def geometry(bond: float) -> tuple:
        return (("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, bond)))

    def oracle(bond: float) -> tuple[float, float, float]:
        molecule = pyscf.gto.M(
            atom=geometry(bond), basis="sto-3g", unit="bohr", verbose=0
        )
        reference = pyscf.scf.RHF(molecule).run(conv_tol=1.0e-13)
        assert reference.converged
        fitted = dfccsd.RCCSD(reference)
        fitted.with_df.auxbasis = auxiliary
        fitted.max_cycle = 200
        fitted.conv_tol = 1.0e-11
        fitted.conv_tol_normt = 1.0e-8
        fitted.kernel()
        assert fitted.converged
        triples = fitted.ccsd_t()
        return fitted.e_tot + triples, reference.e_tot, triples

    calculator = Calculator(
        method="df-ccsd(t)", basis="sto-3g", auxiliary_basis=auxiliary, device="cpu"
    )
    result = calculator.singlepoint(geometry(distance), properties=("energy", "forces"))
    expected, rhf, triples = oracle(distance)
    assert result.energy == pytest.approx(expected, abs=5.0e-8, rel=0)
    assert result.correlation is not None
    assert result.correlation.reference_energy == pytest.approx(rhf, abs=5.0e-8, rel=0)
    assert result.correlation.ccsd_t_triples_energy == pytest.approx(triples, abs=1e-9)
    analytic = result.forces
    assert analytic is not None
    np.testing.assert_allclose(analytic.sum(axis=0), 0, atol=2e-10, rtol=0)
    minus, *_ = oracle(distance - step)
    plus, *_ = oracle(distance + step)
    assert analytic[1, 2] == pytest.approx(
        -(plus - minus) / (2 * step), abs=4e-7, rel=0
    )
    native_minus = calculator.singlepoint(geometry(distance - step)).energy
    native_plus = calculator.singlepoint(geometry(distance + step)).energy
    assert analytic[1, 2] == pytest.approx(
        -(native_plus - native_minus) / (2 * step), abs=4e-7, rel=0
    )
