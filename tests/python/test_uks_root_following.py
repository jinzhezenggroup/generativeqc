"""The LANL2DZ halogen pi holes remain integer stationary determinants."""

import os
import typing

import numpy as np
import pytest
from generativeqc import Calculator, KsOptions
from generativeqc._dft_gradient import StationaryKsState
from generativeqc_compiler.dft import NativeAO
from test_ecp_heavy import heavy_fixture
from test_ecp_stationary_cpu import GRID


def same_state_reference(molecule: typing.Any, state: StationaryKsState) -> float:
    """Rebuild the unshifted ECP UKS operator with independent PySCF integrals/XC."""
    from pyscf import dft, lib, scf

    lib.num_threads(1)
    reference = dft.UKS(molecule)
    reference.xc = "LDA_X,LDA_C_PW"
    reference.grids.coords = np.array(state.grid.points)
    reference.grids.weights = np.array(state.grid.weights)
    reference.small_rho_cutoff = 0
    overlap = reference.get_ovlp()
    np.testing.assert_allclose(overlap, state.overlap, atol=2e-12, rtol=0)
    core = reference.get_hcore()
    potential = reference.get_veff(molecule, state.density)
    fock = core + potential
    np.testing.assert_allclose(state.fock, fock, atol=2e-10, rtol=0)
    np.testing.assert_allclose(
        fock @ state.density @ overlap - overlap @ state.density @ fock,
        0,
        atol=1e-10,
        rtol=0,
    )

    # Start PySCF in the same basin, but solve its own physical KS equations.
    # Default Aufbau cannot serve as an oracle for the inverted beta frontier.
    reference.conv_tol, reference.conv_tol_grad = 1e-13, 1e-10
    reference.max_cycle = 50
    scf.addons.mom_occ_(reference, state.coefficients, state.occupations)
    energy = reference.kernel(dm0=state.density)
    assert reference.converged
    np.testing.assert_allclose(reference.make_rdm1(), state.density, atol=1e-8, rtol=0)
    return float(energy)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                os.environ.get("GENERATIVEQC_ECP_CUDA_TEST") != "1",
                reason="explicit real-device ECP gate",
            ),
        ),
    ],
)
@pytest.mark.parametrize("symbol,charge", [("Br", 1), ("I", 1), ("Br", -1)])
def test_lda_uks_integer_root_survives_physical_closure_and_replay(
    device: str, symbol: str, charge: int
) -> None:
    atoms, record, molecule = heavy_fixture(symbol, spin=0)
    molecule.charge, molecule.spin = charge, 1
    molecule.build(False, False)
    calc = Calculator(
        basis=record,
        method="lda-uks",
        device=device,
        initial_guess=None,
        ks_options=KsOptions(grid=GRID),
        max_iterations=200,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    with (
        calc.prepare_batch([atoms], charges=[charge], multiplicities=[2]) as batch,
        NativeAO(
            atoms,
            basis=record,
            representation="spherical",
            charge=charge,
            multiplicity=2,
        ) as basis,
    ):
        energies = []
        density = None
        for replay in (False, True):
            result = batch.execute(properties=("energy",)).items[0]
            assert result.succeeded and result.converged, result.status_detail
            assert result.executed_backend == (
                "cuda" if device == "cuda" else "cpu_reference"
            )
            assert result.warm_start_used == replay and not result.warm_start_fallback
            assert result.energy_change < 1e-12
            assert result.density_rms < 1e-10
            assert result.physical_residual_rms < 1e-10
            state = StationaryKsState.from_native(batch, basis)
            try:
                assert np.all(np.isin(state.occupations, (0, 1)))
                np.testing.assert_array_equal(
                    state.occupations.sum(axis=1), molecule.nelec
                )
                np.testing.assert_allclose(
                    state.density @ state.overlap @ state.density,
                    state.density,
                    atol=2e-10,
                    rtol=0,
                )
                beta_occupied = state.occupations[1] != 0
                beta_energy = state.orbital_energies[1]
                beta_gap = (
                    beta_energy[~beta_occupied].min() - beta_energy[beta_occupied].max()
                )
                if charge > 0:
                    assert beta_gap < -1e-3, "the stationary beta pi hole is non-Aufbau"
                else:
                    assert beta_gap > 1e-2, "the ordinary anion is not near a root flip"
                if density is None:
                    density = state.density.copy()
                    assert (
                        abs(same_state_reference(molecule, state) - result.energy)
                        < 2e-9
                    )
                else:
                    np.testing.assert_allclose(
                        state.density, density, atol=2e-10, rtol=0
                    )
                energies.append(result.energy)
            finally:
                state._source.close()
            if not replay and charge > 0:
                # A failed trial must not evict the last accepted root or
                # cause the replay to fall back to an Aufbau cold solve.
                failed_geometry = np.asarray([position for _, position in atoms]).copy()
                failed_geometry[0, 0] = np.nan
                failed = batch.execute([failed_geometry], properties=("energy",)).items[
                    0
                ]
                assert not failed.succeeded
        assert abs(energies[0] - energies[1]) < 1e-10
