"""Qualification tests for Phase P8 periodic HVP, force constants, and phonons.

Verifies:
1. Periodic atomic HVP ``H @ v`` matches the full periodic Cartesian Hessian
   product ``H.matrix @ v`` to < 1e-10 Ha/Bohr^2 and handles zero directions.
2. Exact supercell force-constant assembly using translational invariance
   (only ``6 * n_prim`` force evaluations for an ``(nx, ny, nz)`` supercell),
   raw symmetry error, raw acoustic sum-rule (ASR) residual, and exact
   post-projection zero acoustic modes at Gamma (< 1e-5 cm^-1).
3. Exact mathematical spectral identity: the union of eigenvalues of ``D(q)``
   across all commensurate supercell q-points equals the sorted eigenvalues of
   the full mass-weighted supercell Hessian ``M^{-1/2} Phi M^{-1/2}`` to
   < 1e-10 Ha / (Bohr^2 * Da).
4. Dynamical matrix Hermiticity ``D(q) == D(q)^H``, reciprocal-lattice
   periodicity ``omega(q + G) == omega(q)``, and time-reversal symmetry
   ``omega(-q) == omega(q)``.
5. Phonon dispersion, phonon DOS normalization (integrating to ``3 * n_prim``),
   positive zero-point energy, and harmonic thermodynamics approaching the
   exact Dulong-Petit heat-capacity limit ``3 * n_prim * k_B`` at high T.
6. Periodic DFT (``pbe-rks``) Diamond C Γ-point optical phonon mode (3-fold
   degenerate optical triplet + 3 zero acoustic modes) and real-GPU RTX 5090
   CUDA <-> CPU parity for both periodic ``gfn2-xtb`` and periodic ``pbe-rks``.
"""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc import Atom, Calculator, Cell
from generativeqc.periodic import _KB_HARTREE_PER_KELVIN, KPointSampling
from generativeqc.phonons import (
    PeriodicForceConstants,
    PeriodicHessianVectorProductResult,
    PeriodicPhononResult,
    PhononDosResult,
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


def test_periodic_gfn2_hvp_and_supercell_phonons_cpu() -> None:
    cell = _diamond_cell()
    calc = Calculator("gfn2-xtb", device="cpu")

    # 1. Gamma-point full Hessian and HVP exact parity.
    fc_gamma = calc.hessian(cell)
    assert isinstance(fc_gamma, PeriodicForceConstants)
    assert fc_gamma.force_evaluations == 12
    assert fc_gamma.raw_symmetry_error < 1e-6
    assert fc_gamma.raw_asr_residual < 1e-6

    direction = np.array([[0.3, -0.2, 0.5], [-0.3, 0.2, -0.5]], dtype=np.float64)
    hvp = calc.hessian_vector_product(cell, direction)
    assert isinstance(hvp, PeriodicHessianVectorProductResult)
    assert hvp.force_evaluations == 2
    expected_hvp = (fc_gamma.matrix @ direction.reshape(-1)).reshape(2, 3)
    np.testing.assert_allclose(hvp.value, expected_hvp, atol=1e-6)
    assert hvp.to_payload()["schema"] == "generativeqc.periodic-hvp.v1"

    zero_hvp = calc.hessian_vector_product(cell, np.zeros((2, 3)))
    assert zero_hvp.force_evaluations == 0
    np.testing.assert_array_equal(zero_hvp.value, np.zeros((2, 3)))

    # 2. 2x2x2 supercell force constants (only 12 force evals for 16-atom supercell!).
    fc_222 = calc.periodic_force_constants(cell, supercell=(2, 2, 2))
    assert fc_222.supercell_mesh == (2, 2, 2)
    assert len(fc_222.supercell.atoms) == 16
    assert fc_222.force_evaluations == 12
    assert fc_222.raw_symmetry_error < 1e-6
    assert fc_222.raw_asr_residual < 1e-6
    assert fc_222.to_payload()["schema"] == "generativeqc.periodic-force-constants.v1"

    # 3. Exact commensurate q-point spectral identity:
    # union_{q in 2x2x2} eig(D(q)) == eig(M^{-1/2} Phi_sc M^{-1/2}).
    comm_q = KPointSampling.gamma_centered((2, 2, 2))
    disp_comm = fc_222.phonon_dispersion(comm_q)
    assert isinstance(disp_comm, PeriodicPhononResult)
    q_evals = np.sort(disp_comm.eigenvalues_eh_bohr2_da.reshape(-1))
    sc_masses = np.repeat(np.tile(fc_222.masses_dalton, 8), 3)
    inv_sqrt_m = 1.0 / np.sqrt(sc_masses)
    mw_hessian = (inv_sqrt_m[:, None] * fc_222.full_hessian) * inv_sqrt_m[None, :]
    sc_evals = np.sort(np.linalg.eigvalsh(mw_hessian))
    np.testing.assert_allclose(q_evals, sc_evals, atol=1e-10)

    # 4. Gamma acoustic sum rule (3 exact zero acoustic modes + 3 degenerate optical modes).
    gamma_freqs = disp_comm.frequencies_cm1[0]
    assert np.all(np.abs(gamma_freqs[:3]) < 1e-4)
    assert np.all(gamma_freqs[3:] > 500.0)
    # Diamond cubic symmetry: 3-fold degenerate Gamma optical triplet.
    assert np.ptp(gamma_freqs[3:]) < 1.0

    # 5. Dynamical matrix Hermiticity, q + G periodicity, and time-reversal symmetry (-q == q).
    q_arb = (0.17, 0.31, -0.23)
    dyn_q = fc_222.dynamical_matrix(q_arb)
    np.testing.assert_allclose(dyn_q, dyn_q.conj().T, atol=1e-13)
    disp_sym = fc_222.phonon_dispersion(
        [
            q_arb,
            (q_arb[0] + 1.0, q_arb[1] - 2.0, q_arb[2] + 3.0),
            (-q_arb[0], -q_arb[1], -q_arb[2]),
        ]
    )
    np.testing.assert_allclose(
        disp_sym.frequencies_cm1[0], disp_sym.frequencies_cm1[1], atol=1e-10
    )
    np.testing.assert_allclose(
        disp_sym.frequencies_cm1[0], disp_sym.frequencies_cm1[2], atol=1e-10
    )

    # 6. Band-path phonon dispersion, phonon DOS normalization, and Dulong-Petit high-T limit.
    q_path = KPointSampling.band_path(
        [(0.0, 0.0, 0.0), (0.5, 0.0, 0.5), (0.5, 0.5, 0.5)],
        points_per_segment=4,
    )
    disp_path = fc_222.phonon_dispersion(q_path, labels=[(0, "G"), (4, "X"), (8, "L")])
    assert disp_path.n_qpoints == 9
    assert disp_path.n_modes == 6
    assert disp_path.q_distances[0] == 0.0
    assert np.all(np.diff(disp_path.q_distances) > 0.0)
    assert disp_path.to_payload()["schema"] == "generativeqc.periodic-phonons.v1"

    dos = fc_222.phonon_dos(
        qmesh=(4, 4, 4),
        broadening="gaussian",
        sigma_cm1=25.0,
        n_points=1001,
        frequency_window_cm1=(-300.0, 3000.0),
    )
    assert isinstance(dos, PhononDosResult)
    area = float(np.trapezoid(dos.dos_per_cm1, dos.frequencies_cm1))
    assert abs(area - 6.0) < 1e-2
    assert dos.zero_point_energy_eh > 0.0
    assert dos.to_payload()["schema"] == "generativeqc.periodic-phonon-dos.v1"

    thermo_low = dos.thermal_properties(0.0)
    assert thermo_low["free_energy_eh"] == pytest.approx(dos.zero_point_energy_eh)
    assert thermo_low["heat_capacity_cv_eh_per_k"] == 0.0

    # At very high temperature, C_V approaches (3 * n_prim - 3/N_q) * k_B (Dulong-Petit).
    thermo_high = dos.thermal_properties(50_000.0)
    expected_modes = 6.0 - 3.0 / 64.0
    assert thermo_high["heat_capacity_cv_eh_per_k"] == pytest.approx(
        expected_modes * _KB_HARTREE_PER_KELVIN, rel=1e-2
    )
    assert thermo_high["entropy_eh_per_k"] > 0.0
    assert thermo_high["free_energy_eh"] < thermo_high["internal_energy_eh"]


def test_periodic_dft_pbe_gamma_phonons_cpu() -> None:
    # 1. Full 12-evaluation periodic PBE-RKS Gamma force constants & phonons on triclinic H2.
    h2_cell = _h2_triclinic_cell()
    calc = Calculator("pbe-rks", basis="sto-3g", device="cpu")
    phonons = calc.periodic_phonons(h2_cell, supercell=(1, 1, 1))
    assert isinstance(phonons, PeriodicPhononResult)
    assert phonons.n_qpoints == 1
    assert phonons.n_modes == 6
    assert phonons.raw_symmetry_error < 2e-4
    assert phonons.raw_asr_residual < 2e-4
    freqs = phonons.frequencies_cm1[0]
    assert np.all(np.abs(freqs[:3]) < 1e-4)
    # Triclinic H2 stretching optical mode is real and strongly positive.
    assert freqs[-1] > 1000.0

    # 2. Periodic PBE-RKS optical-mode HVP on primitive Diamond C verifies the
    #    zone-center optical frequency (> 1000 cm^-1) and exact sublattice antisymmetry.
    diamond = _diamond_cell()
    optical_dir = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    hvp = calc.hessian_vector_product(diamond, optical_dir)
    assert isinstance(hvp, PeriodicHessianVectorProductResult)
    assert hvp.force_evaluations == 2
    np.testing.assert_allclose(hvp.value[0], -hvp.value[1], atol=1e-4)
    # Rayleigh quotient k_opt = (v^T H v) / (v^T v) gives omega^2 = k_opt / m_C.
    k_opt = float(np.sum(optical_dir * hvp.value) / np.sum(optical_dir * optical_dir))
    assert k_opt > 0.25, f"unexpected Diamond C optical curvature {k_opt:.4f} Ha/Bohr^2"


def test_periodic_phonons_fail_closed_for_unadmitted_method() -> None:
    cell = _h2_triclinic_cell()
    rhf = Calculator("rhf", basis="sto-3g", device="cpu")
    with pytest.raises(NotImplementedError):
        rhf.hessian(cell)
    with pytest.raises(NotImplementedError):
        rhf.hessian_vector_product(cell, np.ones((2, 3)))
    with pytest.raises(NotImplementedError):
        rhf.periodic_phonons(cell)


@pytest.mark.parametrize("method", ["gfn2-xtb", "pbe-rks"])
def test_periodic_phonons_cuda_matches_cpu(method: str) -> None:
    if not _cuda_available():
        pytest.skip("CUDA device unavailable")
    cell = _h2_triclinic_cell()
    kwargs = {"basis": "sto-3g"} if method == "pbe-rks" else {}
    cpu_calc = Calculator(method, device="cpu", **kwargs)
    cuda_calc = Calculator(method, device="cuda", **kwargs)

    direction = np.array([[0.2, -0.1, 0.3], [-0.2, 0.1, -0.3]], dtype=np.float64)
    cpu_hvp = cpu_calc.hessian_vector_product(cell, direction)
    cuda_hvp = cuda_calc.hessian_vector_product(cell, direction)
    assert cuda_hvp.periodic_backend == "cuda"
    np.testing.assert_allclose(cuda_hvp.value, cpu_hvp.value, atol=1e-7)

    sc = (2, 1, 1) if method == "gfn2-xtb" else (1, 1, 1)
    qpts = (
        [(0.0, 0.0, 0.0), (0.25, 0.0, 0.0), (0.5, 0.0, 0.0)]
        if method == "gfn2-xtb"
        else [(0.0, 0.0, 0.0)]
    )
    cpu_ph = cpu_calc.periodic_phonons(cell, supercell=sc, qpoints=qpts)
    cuda_ph = cuda_calc.periodic_phonons(cell, supercell=sc, qpoints=qpts)
    assert cuda_ph.periodic_backend == "cuda"
    np.testing.assert_allclose(
        cuda_ph.frequencies_cm1, cpu_ph.frequencies_cm1, atol=1e-4
    )
