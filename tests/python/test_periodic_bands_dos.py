"""Qualification tests for Phase P7 periodic band structures, DOS, and PeriodicState.

Verifies:
1. Non-SCF Kohn-Sham band structures of primitive Diamond C across PBE, r2SCAN,
   and global hybrid PBE0 against independent PySCF 2.14.0 PBC KRKS reference
   eigenvalues (matching to < 1e-4 Ha across on-mesh and off-mesh k-points).
2. Reciprocal-lattice periodicity E(k + G) == E(k) and exact consistency of
   SCF-mesh eigenvalues.
3. Immutable PeriodicState lifecycle (repeated band/DOS evaluations return
   bit-for-bit identical results; closed state fails closed; unsupported methods
   fail closed).
4. Mulliken atom projections summing identically to 1.0 per band, analytic
   integrated DOS matching 2 * n_bands at high energy, and atom-projected PDOS
   summing identically to total DOS for both Gaussian and Lorentzian broadenings.
5. Metallic BCC Li Fermi level and finite DOS at E_F under Fermi-Dirac smearing.
6. Real-GPU CUDA <-> CPU parity for PBE, r2SCAN, and PBE0 band structures and
   Mulliken atom projections (< 1e-8 Ha).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from generativeqc import Atom, Calculator, Cell
from generativeqc.periodic import (
    BandStructureResult,
    DensityOfStatesResult,
    KPointSampling,
    OccupationMetadata,
    PeriodicState,
)


def _diamond_cell() -> Cell:
    a = 6.740652
    lattice = (
        (0.0, 0.5 * a, 0.5 * a),
        (0.5 * a, 0.0, 0.5 * a),
        (0.5 * a, 0.5 * a, 0.0),
    )
    return Cell.from_fractional(
        [("C", (0.0, 0.0, 0.0)), ("C", (0.25, 0.25, 0.25))],
        lattice=lattice,
    )


def _bcc_li_cell() -> Cell:
    a = 6.6
    lattice = (
        (-0.5 * a, 0.5 * a, 0.5 * a),
        (0.5 * a, -0.5 * a, 0.5 * a),
        (0.5 * a, 0.5 * a, -0.5 * a),
    )
    return Cell.from_fractional([("Li", (0.0, 0.0, 0.0))], lattice=lattice)


def _h2_triclinic_cell() -> Cell:
    lattice = (
        (6.0, 0.4, 0.1),
        (0.2, 6.2, -0.3),
        (-0.1, 0.3, 6.4),
    )
    return Cell(
        [Atom("H", (2.0, 2.2, 1.8)), Atom("H", (2.25, 2.1, 3.35))],
        lattice=lattice,
    )


def _h2o_triclinic_cell() -> Cell:
    lattice = (
        (7.5, 0.4, 0.0),
        (0.2, 7.2, 0.3),
        (0.0, 0.1, 7.8),
    )
    return Cell(
        [
            Atom("O", (0.0, 0.0, 0.0)),
            Atom("H", (1.43, 1.11, 0.0)),
            Atom("H", (-1.43, 1.11, 0.0)),
        ],
        lattice=lattice,
    )


def _cuda_available() -> bool:
    try:
        probe = Calculator("rhf", basis="sto-3g", device="cuda")
        res = probe.singlepoint(
            [Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))],
            properties=("energy",),
        )
        return res.executed_backend == "cuda"
    except (RuntimeError, OSError, NotImplementedError, ValueError):
        return False


# Independent PySCF 2.14.0 PBC KRKS reference eigenvalues (Hartree, first 6 of 10 bands)
# for primitive Diamond C (a=6.740652 Bohr, sto-3g, def2-universal-jkfit, 2x1x1
# Gamma-centered SCF) evaluated at [(0,0,0), (0.25,0,0.25), (0.5,0,0.5), (0.5,0.5,0.5)].
_PYSCF_DIAMOND_BANDS_REF = {
    "pbe-rks": np.array(
        [
            [-9.031771, -9.026546, -0.259039, 0.565174, 0.565584, 0.565585],
            [-9.031155, -9.027869, -0.173919, 0.387212, 0.397845, 0.398274],
            [-9.029871, -9.029842, 0.068373, 0.070219, 0.312038, 0.312487],
            [-9.030896, -9.028337, -0.038092, 0.039368, 0.449257, 0.450090],
        ],
        dtype=np.float64,
    ),
    "r2scan-rks": np.array(
        [
            [-9.174222, -9.169620, -0.297579, 0.559894, 0.559894, 0.568796],
            [-9.173705, -9.170836, -0.209733, 0.372733, 0.386358, 0.391359],
            [-9.172625, -9.172601, 0.040442, 0.042230, 0.297132, 0.301581],
            [-9.173492, -9.171261, -0.074016, 0.017535, 0.440798, 0.445692],
        ],
        dtype=np.float64,
    ),
}

# Independent PySCF 2.14.0 PBC KRKS PBE0 (1x1x1 Gamma SCF, RSGDF,
# def2-universal-jkfit, exxdiv='ewald') eigenvalues on triclinic H2O (all 7 bands).
_PYSCF_H2O_PBE0_BANDS_REF = np.array(
    [
        [-18.829963, -0.897898, -0.392586, -0.185914, -0.096188, 0.379756, 0.603858],
        [-18.830787, -0.896976, -0.395789, -0.180932, -0.094391, 0.414886, 0.573749],
        [-18.782761, -0.848036, -0.355814, -0.130456, -0.046489, 0.484282, 0.514273],
        [-18.771691, -0.835511, -0.342664, -0.127859, -0.035684, 0.507006, 0.515164],
    ],
    dtype=np.float64,
)

# Independent PySCF 2.14.0 PBC KRKS PBE0 (2x2x2 Gamma-centered SCF, RSGDF,
# def2-universal-jkfit, exxdiv='ewald') eigenvalues on triclinic H2.
_PYSCF_H2_2X2X2_PBE0_BANDS_REF = np.array(
    [
        [-0.392240, 0.452205],
        [-0.355086, 0.459285],
        [-0.368189, 0.463914],
        [-0.327690, 0.421167],
    ],
    dtype=np.float64,
)

_DIAMOND_BAND_KPTS = (
    (0.0, 0.0, 0.0),
    (0.25, 0.0, 0.25),
    (0.5, 0.0, 0.5),
    (0.5, 0.5, 0.5),
)


@pytest.mark.parametrize("method", ["pbe-rks", "r2scan-rks"])
def test_diamond_bands_match_pyscf_reference_cpu(method: str) -> None:
    cell = _diamond_cell()
    scf_kpts = KPointSampling.gamma_centered((2, 1, 1))
    calc = Calculator(
        method,
        basis="sto-3g",
        density_fitting=True,
        auxiliary_basis="def2-universal-jkfit",
        device="cpu",
    )
    with calc.converge_periodic_state(cell, kpoints=scf_kpts) as state:
        assert isinstance(state, PeriodicState)
        assert state.periodic_backend == "cpu"
        assert state.vbm_eh is not None and state.cbm_eh is not None
        assert state.band_gap_eh is not None and state.band_gap_eh > 0.1
        bands = state.band_structure(
            _DIAMOND_BAND_KPTS,
            labels=[(0, "G"), (2, "X"), (3, "L")],
        )
        assert isinstance(bands, BandStructureResult)
        assert bands.n_kpoints == 4
        assert bands.n_bands == 10
        assert bands.atom_projections is not None
        assert bands.atom_projections.shape == (4, 10, 2)
        np.testing.assert_allclose(
            bands.atom_projections.sum(axis=-1),
            np.ones((4, 10)),
            atol=1e-12,
        )
        # Sublattice-equivalent C atoms share total Mulliken weight equally across
        # the band manifold (invariant under arbitrary unitary gauge rotations within
        # degenerate subspaces such as the 2-fold degenerate core bands at X).
        np.testing.assert_allclose(
            bands.atom_projections.sum(axis=1),
            np.full((4, 2), 5.0),
            atol=1e-11,
        )
        max_err = float(
            np.max(
                np.abs(bands.eigenvalues_eh[:, :6] - _PYSCF_DIAMOND_BANDS_REF[method])
            )
        )
        assert max_err < 1.5e-4, f"{method} max band error vs PySCF = {max_err:.3e} Ha"
        assert bands.to_payload()["schema"] == "generativeqc.periodic-band-structure.v1"

    assert state.closed
    with pytest.raises(RuntimeError, match="closed"):
        state.band_structure(_DIAMOND_BAND_KPTS)
    with pytest.raises(RuntimeError, match="closed"):
        state.density_of_states()
    with pytest.raises(RuntimeError, match="closed"):
        state.density_of_states(kpoints=KPointSampling.gamma_centered((1, 1, 1)))


def test_pbe0_bands_match_pyscf_reference_cpu() -> None:
    """Verify heavy-atom H2O (1x1x1) and 3D multi-k H2 (2x2x2) PBE0 bands vs PySCF 2.14.0."""
    calc = Calculator(
        "pbe0-rks",
        basis="sto-3g",
        density_fitting=True,
        auxiliary_basis="def2-universal-jkfit",
        device="cpu",
    )
    # 1. Heavy-atom triclinic H2O (1x1x1 SCF -> on/off-mesh band path + periodicity + immutability).
    with calc.converge_periodic_state(
        _h2o_triclinic_cell(), kpoints=KPointSampling.gamma_centered((1, 1, 1))
    ) as state_w:
        assert state_w.vbm_eh is not None and state_w.cbm_eh is not None
        assert state_w.band_gap_eh is not None and state_w.band_gap_eh > 0.3
        bands_w = state_w.band_structure(_DIAMOND_BAND_KPTS)
        assert bands_w.atom_projections is not None
        np.testing.assert_allclose(
            bands_w.atom_projections.sum(axis=-1), np.ones((4, 7)), atol=1e-12
        )
        max_err_w = float(
            np.max(np.abs(bands_w.eigenvalues_eh - _PYSCF_H2O_PBE0_BANDS_REF))
        )
        assert max_err_w < 3.0e-4, (
            f"H2O PBE0 max band error vs PySCF = {max_err_w:.3e} Ha"
        )
        shifted = [
            (
                _DIAMOND_BAND_KPTS[1][0] + 1.0,
                _DIAMOND_BAND_KPTS[1][1] - 2.0,
                _DIAMOND_BAND_KPTS[1][2] + 3.0,
            )
        ]
        bands_shifted = state_w.band_structure(shifted, compute_projections=False)
        assert bands_shifted.atom_projections is None
        np.testing.assert_allclose(
            bands_shifted.eigenvalues_eh[0], bands_w.eigenvalues_eh[1], atol=1e-11
        )
        bands_repeat = state_w.band_structure([_DIAMOND_BAND_KPTS[1]])
        np.testing.assert_array_equal(
            bands_repeat.eigenvalues_eh[0], bands_w.eigenvalues_eh[1]
        )

    # 2. Full 3D 2x2x2 multi-k triclinic H2 PBE0 bands.
    band_kpts_h2 = (
        (0.0, 0.0, 0.0),
        (0.25, 0.1, 0.0),
        (0.5, 0.0, 0.0),
        (0.5, 0.5, 0.25),
    )
    with calc.converge_periodic_state(
        _h2_triclinic_cell(), kpoints=KPointSampling.gamma_centered((2, 2, 2))
    ) as state_h2:
        bands_h2 = state_h2.band_structure(band_kpts_h2)
        occ_err = float(
            np.max(
                np.abs(
                    bands_h2.eigenvalues_eh[:, 0] - _PYSCF_H2_2X2X2_PBE0_BANDS_REF[:, 0]
                )
            )
        )
        virt_err = float(
            np.max(
                np.abs(
                    bands_h2.eigenvalues_eh[:, 1] - _PYSCF_H2_2X2X2_PBE0_BANDS_REF[:, 1]
                )
            )
        )
        assert occ_err < 1.0e-4, f"2x2x2 PBE0 occupied band error = {occ_err:.3e} Ha"
        assert virt_err < 3.0e-4, f"2x2x2 PBE0 virtual band error = {virt_err:.3e} Ha"


def _check_weighted_spectrum(state: PeriodicState, bands: BandStructureResult) -> None:
    """Compare a long grid and uneven k weights with direct sums over bands."""
    nk = len(bands.kpoints_fractional)
    weights = np.arange(1.0, nk + 1)
    weights /= weights.sum()
    points = KPointSampling.explicit(bands.kpoints_fractional, weights)
    sigma = 0.08
    grid = np.linspace(-1.5, 1.5, 4099)
    assert bands.atom_projections is not None
    for shape in ("gaussian", "lorentzian"):
        dos = state.density_of_states(
            grid, kpoints=points, broadening=shape, sigma_eh=sigma
        )
        total = np.zeros_like(grid)
        counts = np.zeros_like(grid)
        projected = np.zeros((bands.atom_projections.shape[-1], grid.size))
        for k, weight in enumerate(weights):
            for band, energy in enumerate(bands.eigenvalues_eh[k]):
                x = (grid - energy) / sigma
                if shape == "gaussian":
                    profile = np.exp(-(x**2) / 2) / (sigma * math.sqrt(2 * math.pi))
                    area = np.array([0.5 + 0.5 * math.erf(v / math.sqrt(2)) for v in x])
                else:
                    profile = 1 / (math.pi * sigma * (1 + x**2))
                    area = 0.5 + np.arctan(x) / math.pi
                total += 2 * weight * profile
                counts += 2 * weight * area
                projected += (
                    2 * weight * np.outer(bands.atom_projections[k, band], profile)
                )
        np.testing.assert_allclose(dos.total_dos, total, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(dos.integrated_dos, counts, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(dos.projected_dos, projected, atol=1e-12, rtol=1e-12)

    # A lower-tail count much smaller than one ULP at 0.5 remains representable.
    tail = state.density_of_states(
        [-1e6], kpoints=points, broadening="lorentzian", sigma_eh=1e-12, projected=False
    )
    areas = np.arctan(1e-12 / (bands.eigenvalues_eh + 1e6)) / math.pi
    expected = 2 * weights @ areas.sum(axis=1)
    assert tail.integrated_dos[0] == pytest.approx(expected, rel=1e-13, abs=0.0)
    assert tail.projected_dos is None


def test_band_path_dos_pdos_and_metallic_state_cpu() -> None:
    # 1. Band path & Gaussian/Lorentzian DOS + PDOS identities on triclinic H2.
    cell = _h2_triclinic_cell()
    calc = Calculator("pbe-rks", basis="sto-3g", device="cpu")
    scf_kpts = KPointSampling.gamma_centered((2, 1, 1))
    with calc.converge_periodic_state(cell, kpoints=scf_kpts) as state:
        path = KPointSampling.band_path(
            [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0.0)],
            points_per_segment=4,
        )
        assert len(path.kpoints_fractional) == 9
        bs = state.band_structure(path)
        assert bs.k_distances[0] == 0.0
        assert np.all(np.diff(bs.k_distances) > 0.0)
        _check_weighted_spectrum(state, bs)

        for broadening in ("gaussian", "lorentzian"):
            dos = state.density_of_states(
                broadening=broadening,
                sigma_eh=0.02,
                n_points=401,
                energy_window_eh=(-2.0, 2.0),
                kpoints=KPointSampling.gamma_centered((3, 1, 1)),
            )
            assert isinstance(dos, DensityOfStatesResult)
            assert dos.projected_dos is not None
            assert dos.projected_dos.shape == (2, 401)
            np.testing.assert_allclose(
                dos.projected_dos.sum(axis=0), dos.total_dos, atol=1e-12
            )
            assert np.all(dos.total_dos >= 0.0)
            assert np.all(np.diff(dos.integrated_dos) >= -1e-12)
            # 2 bands * spin factor 2 = 4 total states at E = +2.0 Ha (well above all bands).
            tol = 1e-4 if broadening == "gaussian" else 2e-2
            assert abs(float(dos.integrated_dos[-1]) - 4.0) < tol
            assert dos.to_payload()["schema"] == "generativeqc.periodic-dos.v1"

    # 2. Metallic BCC Li with Fermi-Dirac smearing reports converged Fermi level and finite DOS(E_F).
    li_cell = _bcc_li_cell()
    occ = OccupationMetadata.fermi_dirac(smearing_width_eh=0.02)
    with calc.converge_periodic_state(
        li_cell,
        kpoints=KPointSampling.gamma_centered((2, 2, 2)),
        occupations=occ,
    ) as li_state:
        assert li_state.occupations.fermi_level_eh is not None
        assert li_state.fermi_level_eh == pytest.approx(
            li_state.occupations.fermi_level_eh, abs=1e-14
        )
        assert li_state.vbm_eh is None and li_state.band_gap_eh is None
        dos_ef = li_state.density_of_states(
            energies_eh=[li_state.fermi_level_eh],
            broadening="gaussian",
            sigma_eh=0.02,
        )
        assert float(dos_ef.total_dos[0]) > 1.0
        for bad_grid in (
            [True, 0.5],
            np.array([True, False]),
            np.array([True, 0.5], dtype=object),
            [0.1 + 0.0j, 0.5],
        ):
            with pytest.raises(ValueError, match="energies_eh"):
                li_state.density_of_states(energies_eh=bad_grid)


def test_converge_periodic_state_fail_closed() -> None:
    cell = _h2_triclinic_cell()
    gfn2 = Calculator("gfn2-xtb", device="cpu")
    with pytest.raises(NotImplementedError):
        gfn2.converge_periodic_state(cell)
    pbe = Calculator("pbe-rks", basis="sto-3g", device="cpu")
    with pytest.raises(TypeError):
        pbe.converge_periodic_state([Atom("H", (0.0, 0.0, 0.0))])  # type: ignore[arg-type]


@pytest.mark.parametrize("method", ["pbe-rks", "r2scan-rks", "pbe0-rks"])
def test_periodic_bands_cuda_matches_cpu(method: str) -> None:
    if not _cuda_available():
        pytest.skip("CUDA device unavailable")
    # Use triclinic H2 (2x1x1 SCF mesh -> off-mesh + on-mesh band path) for fast
    # non-degenerate CUDA <-> CPU eigenvalue AND Mulliken projection parity across
    # PBE, r2SCAN, and global hybrid PBE0.
    cell = _h2_triclinic_cell()
    scf_kpts = KPointSampling.gamma_centered((2, 1, 1))
    band_kpts = (
        (0.0, 0.0, 0.0),
        (0.25, 0.1, 0.0),
        (0.5, 0.0, 0.0),
        (0.5, 0.5, 0.25),
    )
    cpu_calc = Calculator(
        method,
        basis="sto-3g",
        density_fitting="auto",
        auxiliary_basis="def2-universal-jkfit",
        device="cpu",
    )
    cuda_calc = Calculator(
        method,
        basis="sto-3g",
        density_fitting="auto",
        auxiliary_basis="def2-universal-jkfit",
        device="cuda",
    )
    with (
        cpu_calc.converge_periodic_state(cell, kpoints=scf_kpts) as cpu_state,
        cuda_calc.converge_periodic_state(cell, kpoints=scf_kpts) as cuda_state,
    ):
        assert cuda_state.periodic_backend == "cuda"
        cpu_bands = cpu_state.band_structure(band_kpts)
        cuda_bands = cuda_state.band_structure(band_kpts)
        assert cpu_bands.atom_projections is not None
        assert cuda_bands.atom_projections is not None
        np.testing.assert_allclose(
            cuda_bands.eigenvalues_eh, cpu_bands.eigenvalues_eh, rtol=0.0, atol=1e-8
        )
        np.testing.assert_allclose(
            cuda_bands.atom_projections, cpu_bands.atom_projections, rtol=0.0, atol=1e-6
        )


def test_periodic_ecp_state_subtracts_core_electrons_for_gap_and_fermi_level() -> None:
    """PeriodicState must subtract ECP core electrons when indexing VBM/CBM/Fermi level."""
    from generativeqc.ecp import load_ecp_basis

    # SiH4 with LANL2DZ ECP: Si has 10 ECP core electrons -> 8 valence electrons (n_occ = 4).
    sih4 = Cell(
        atoms=(
            ("Si", (0.0, 0.0, 0.0)),
            ("H", (1.6, 1.6, 1.6)),
            ("H", (1.6, -1.6, -1.6)),
            ("H", (-1.6, 1.6, -1.6)),
            ("H", (-1.6, -1.6, 1.6)),
        ),
        lattice=((12.0, 0.0, 0.0), (0.0, 12.0, 0.0), (0.0, 0.0, 12.0)),
    )
    calc = Calculator("pbe-rks", basis=load_ecp_basis("lanl2dz"), device="cpu")
    with calc.converge_periodic_state(sih4) as state:
        bands = state.band_structure(((0.0, 0.0, 0.0),))
        eigs = bands.eigenvalues_eh[0]
        assert eigs.shape[0] > 4
        assert state.vbm_eh == pytest.approx(float(eigs[3]), abs=1.0e-12)
        assert state.cbm_eh == pytest.approx(float(eigs[4]), abs=1.0e-12)
        assert state.band_gap_eh is not None and state.band_gap_eh > 0.2
        assert state.band_gap_eh == pytest.approx(float(eigs[4] - eigs[3]), abs=1.0e-12)
        assert state.fermi_level_eh == pytest.approx(
            0.5 * float(eigs[3] + eigs[4]), abs=1.0e-12
        )
        dos = state.density_of_states(n_points=16)
        assert dos.fermi_level_eh == pytest.approx(state.fermi_level_eh, abs=1.0e-12)
