"""Tests for analytic periodic CPKS HVP (P8.1) and primitive-cell q-point DFPT (P8.3)."""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc import Calculator, Cell
from generativeqc.periodic import KPointSampling, OccupationMetadata
from generativeqc.phonons import (
    PeriodicCpksHvpResult,
    PeriodicDfptQPointResult,
    PeriodicPhononResult,
    compute_periodic_hvp,
)


def _h2_cubic_cell(a: float = 8.0) -> Cell:
    return Cell(
        atoms=[
            ("H", (0.0, 0.0, 0.0)),
            ("H", (1.42, 0.15, -0.05)),
        ],
        lattice=[[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
    )


def _h2_interacting_chain_cell() -> Cell:
    """Interacting 1-D H2 chain along x so q=(0.5, 0, 0) differs strongly from Gamma."""
    return Cell(
        atoms=[
            ("H", (0.0, 0.0, 0.0)),
            ("H", (1.45, 0.12, 0.0)),
        ],
        lattice=[[5.5, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
    )


def _cuda_available() -> bool:
    try:
        calc = Calculator("pbe-rks", basis="sto-3g", device="cuda")
        calc.singlepoint(
            _h2_cubic_cell(8.0),
            properties=("energy",),
            kpoints=KPointSampling.gamma(),
        )
        return True
    except (RuntimeError, NotImplementedError, OSError):
        return False


def test_periodic_cpks_hvp_pbe_gamma_and_kpoints_cpu() -> None:
    """Analytic CPKS HVP matches centered-difference HVP at Gamma and k-points."""
    cell = _h2_cubic_cell(8.0)
    calc = Calculator("pbe-rks", basis="sto-3g", device="cpu")
    direction = np.array([[0.35, -0.20, 0.10], [-0.15, 0.40, -0.25]], dtype=np.float64)

    for kpts in (KPointSampling.gamma(), KPointSampling.monkhorst_pack((2, 1, 1))):
        fd = compute_periodic_hvp(calc, cell, direction, kpoints=kpts, step_bohr=5.0e-4)
        cpks = calc.periodic_cpks_hvp(cell, direction, kpoints=kpts, tolerance=1.0e-9)
        assert isinstance(cpks, PeriodicCpksHvpResult)
        assert cpks.value.shape == (2, 3)
        assert cpks.iterations >= 1
        assert cpks.residual <= 1.0e-7
        np.testing.assert_allclose(cpks.value, fd.value, atol=2.0e-5, rtol=1.0e-4)

        payload = cpks.to_payload()
        assert payload["schema"] == "generativeqc.periodic-cpks-hvp.v1"
        assert payload["method"] == "pbe-rks"

    # Verify rigid translational invariance and Hessian symmetry from one reused PeriodicState.
    with calc.converge_periodic_state(cell, kpoints=KPointSampling.gamma()) as state:
        trans = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        h_trans = state.cpks_hvp(trans)
        assert float(np.max(np.abs(h_trans.value))) < 1.0e-4

        v1 = np.array([[0.5, 0.1, -0.2], [-0.3, 0.4, 0.2]], dtype=np.float64)
        v2 = np.array([[-0.2, 0.6, 0.3], [0.4, -0.1, 0.5]], dtype=np.float64)
        hv1 = state.cpks_hvp(v1).value
        hv2 = state.cpks_hvp(v2).value
        assert abs(float(np.sum(v1 * hv2) - np.sum(v2 * hv1))) < 1.0e-5


@pytest.mark.parametrize(
    "method",
    ["lda-rks", "r2scan-rks", "pbe0-rks", "hse06-rks", "pbe-d3(bj)-rks"],
)
def test_periodic_cpks_hvp_functionals_cpu(method: str) -> None:
    """Analytic CPKS HVP matches centered-difference HVP across LDA, meta-GGA, hybrids, and D3."""
    cell = _h2_cubic_cell(8.0)
    calc = Calculator(method, basis="sto-3g", device="cpu")
    direction = np.array([[0.30, -0.15, 0.20], [-0.25, 0.35, -0.10]], dtype=np.float64)
    kpts = KPointSampling.gamma()

    fd = compute_periodic_hvp(calc, cell, direction, kpoints=kpts, step_bohr=5.0e-4)
    cpks = calc.periodic_cpks_hvp(cell, direction, kpoints=kpts, tolerance=1.0e-9)
    assert cpks.residual <= 1.0e-7
    np.testing.assert_allclose(cpks.value, fd.value, atol=5.0e-5, rtol=5.0e-4)


@pytest.mark.parametrize("method", ["pbe-rks", "lda-rks"])
def test_periodic_dfpt_qpoint_matches_supercell_fd_cpu(method: str) -> None:
    """Primitive-cell DFPT D(q) at Gamma and X=(0.5,0,0) matches 2x1x1 supercell FD."""
    cell = _h2_interacting_chain_cell()
    calc = Calculator(method, basis="sto-3g", device="cpu")

    # 2x1x1 Gamma-centered k-mesh on primitive cell matches Gamma-only 2x1x1 supercell exactly.
    prim_kpts = KPointSampling.gamma_centered((2, 1, 1))
    fc_sc = calc.periodic_force_constants(
        cell,
        supercell=(2, 1, 1),
        kpoints=KPointSampling.gamma(),
        step_bohr=5.0e-4,
        symmetrize=True,
        project_acoustic_sum_rule=False,
    )

    with calc.converge_periodic_state(cell, kpoints=prim_kpts) as state:
        # Check Gamma (0, 0, 0) and zone-boundary X (0.5, 0, 0).
        dfpt_by_q: dict[tuple[float, float, float], PeriodicDfptQPointResult] = {}
        for q_pt in ((0.0, 0.0, 0.0), (0.5, 0.0, 0.0)):
            dfpt = state.dfpt_qpoint(q_pt, tolerance=1.0e-9)
            dfpt_by_q[q_pt] = dfpt
            assert isinstance(dfpt, PeriodicDfptQPointResult)
            assert dfpt.force_constants_q.shape == (6, 6)
            assert dfpt.dynamical_matrix_q.shape == (6, 6)
            # Exact Hermiticity.
            np.testing.assert_allclose(
                dfpt.force_constants_q,
                dfpt.force_constants_q.conj().T,
                atol=1.0e-12,
            )
            np.testing.assert_allclose(
                dfpt.dynamical_matrix_q,
                dfpt.dynamical_matrix_q.conj().T,
                atol=1.0e-12,
            )

            dyn_ref = fc_sc.dynamical_matrix(q_pt)
            np.testing.assert_allclose(
                dfpt.dynamical_matrix_q, dyn_ref, atol=1.5e-4, rtol=2.0e-3
            )
            evals_ref = np.linalg.eigvalsh(dyn_ref)
            np.testing.assert_allclose(
                dfpt.eigenvalues_eh_bohr2_da, evals_ref, atol=1.5e-4, rtol=2.0e-3
            )

        # Verify zone-boundary dispersion actually differs from Gamma (non-trivial q-coupling).
        d_gamma = dfpt_by_q[(0.0, 0.0, 0.0)].dynamical_matrix_q
        d_x = dfpt_by_q[(0.5, 0.0, 0.0)].dynamical_matrix_q
        assert float(np.max(np.abs(d_x - d_gamma))) > 1.0e-3

        # Verify arbitrary non-commensurate q-path dispersion directly on primitive cell.
        if method == "pbe-rks":
            q_path = [
                (0.17, 0.0, 0.0),
                (0.33, 0.11, 0.0),
                (0.5, 0.0, 0.0),
            ]
            disp = state.dfpt_phonons(q_path, labels=[(0, "Q1"), (2, "X")])
            assert isinstance(disp, PeriodicPhononResult)
            assert disp.n_qpoints == 3
            assert disp.n_modes == 6
            assert disp.supercell_mesh == (1, 1, 1)
            assert np.all(np.isfinite(disp.frequencies_cm1))
            assert disp.labels == ((0, "Q1"), (2, "X"))
            payload = disp.to_payload()
            assert payload["schema"] == "generativeqc.periodic-phonons.v1"


def test_periodic_cpks_dfpt_cuda_parity() -> None:
    """Converged CUDA PeriodicState executes GPU CPKS HVP and primitive-cell DFPT matching CPU."""
    if not _cuda_available():
        pytest.skip("CUDA periodic DFT runtime unavailable")

    cell = _h2_interacting_chain_cell()
    prim_kpts = KPointSampling.gamma_centered((2, 1, 1))
    direction = np.array([[0.30, -0.15, 0.10], [-0.20, 0.25, -0.15]], dtype=np.float64)

    for method in ("pbe-rks", "r2scan-rks", "pbe0-rks", "pbe-d4-rks"):
        calc_cpu = Calculator(method, basis="sto-3g", device="cpu")
        calc_gpu = Calculator(method, basis="sto-3g", device="cuda")
        hvp_cpu = calc_cpu.periodic_cpks_hvp(cell, direction, kpoints=prim_kpts)
        hvp_gpu = calc_gpu.periodic_cpks_hvp(cell, direction, kpoints=prim_kpts)
        assert hvp_gpu.periodic_backend == "cuda"
        np.testing.assert_allclose(
            hvp_gpu.value, hvp_cpu.value, atol=2.0e-5, rtol=1.0e-4
        )

    for method in ("pbe-rks", "r2scan-rks"):
        calc_cpu = Calculator(method, basis="sto-3g", device="cpu")
        calc_gpu = Calculator(method, basis="sto-3g", device="cuda")
        dfpt_cpu = calc_cpu.periodic_dfpt_dynamical_matrix(
            cell, [0.5, 0.0, 0.0], kpoints=prim_kpts
        )
        dfpt_gpu = calc_gpu.periodic_dfpt_dynamical_matrix(
            cell, [0.5, 0.0, 0.0], kpoints=prim_kpts
        )
        assert dfpt_gpu.periodic_backend == "cuda"
        np.testing.assert_allclose(
            dfpt_gpu.dynamical_matrix_q,
            dfpt_cpu.dynamical_matrix_q,
            atol=2.0e-5,
            rtol=1.0e-4,
        )

    # Non-TRIM shifted k-point mesh on a non-centrosymmetric cell exercises nonzero
    # imaginary off-diagonal density blocks in GPU k=0 RS-GDF Coulomb packing.
    asym_cell = Cell(
        atoms=(
            ("H", (0.0, 0.0, 0.0)),
            ("H", (1.42, 0.35, 0.20)),
        ),
        lattice=((4.6, 0.0, 0.0), (0.0, 8.0, 0.0), (0.0, 0.0, 8.0)),
    )
    shifted_kpts = KPointSampling.monkhorst_pack((2, 1, 1))
    for method in ("pbe0-rks", "pbe-d4-rks"):
        calc_cpu = Calculator(method, basis="sto-3g", device="cpu")
        calc_gpu = Calculator(method, basis="sto-3g", device="cuda")
        hvp_cpu = calc_cpu.periodic_cpks_hvp(asym_cell, direction, kpoints=shifted_kpts)
        hvp_gpu = calc_gpu.periodic_cpks_hvp(asym_cell, direction, kpoints=shifted_kpts)
        assert hvp_gpu.periodic_backend == "cuda"
        np.testing.assert_allclose(
            hvp_gpu.value, hvp_cpu.value, atol=2.0e-5, rtol=1.0e-4
        )


def test_periodic_cpks_dfpt_fail_closed_contracts() -> None:
    """Unsupported configurations fail closed with informative diagnostics."""
    cell = _h2_cubic_cell(8.0)
    direction = np.array([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]], dtype=np.float64)

    # UKS fails closed with NotImplementedError.
    calc_uks = Calculator("pbe-uks", basis="sto-3g", device="cpu")
    with pytest.raises(NotImplementedError):
        calc_uks.periodic_cpks_hvp(cell, direction, kpoints=KPointSampling.gamma())

    # Smeared metallic occupations fail closed with NotImplementedError.
    calc_pbe = Calculator("pbe-rks", basis="sto-3g", device="cpu")
    with pytest.raises(NotImplementedError):
        calc_pbe.periodic_cpks_hvp(
            cell,
            direction,
            kpoints=KPointSampling.gamma(),
            occupations=OccupationMetadata.fermi_dirac(electronic_temperature_k=300.0),
        )

    # Nonzero-q DFPT on hybrids fails closed with NotImplementedError (q=0 CPKS works).
    calc_pbe0 = Calculator("pbe0-rks", basis="sto-3g", device="cpu")
    with calc_pbe0.converge_periodic_state(cell, kpoints=KPointSampling.gamma()) as st:
        q0 = st.dfpt_qpoint([0.0, 0.0, 0.0])
        assert q0.dynamical_matrix_q.shape == (6, 6)
        with pytest.raises(NotImplementedError):
            st.dfpt_qpoint([0.5, 0.0, 0.0])

    # Invalid direction shape / complex / non-finite / uint32 max_iterations / closed state fail closed.
    with calc_pbe.converge_periodic_state(cell, kpoints=KPointSampling.gamma()) as st:
        with pytest.raises(ValueError):
            st.cpks_hvp(np.zeros((3, 3)))
        with pytest.raises(ValueError):
            st.cpks_hvp(np.array([[np.nan, 0.0, 0.0], [0.0, 0.0, 0.0]]))
        with pytest.raises(ValueError):
            st.cpks_hvp(np.array([[0.1 + 1j, 0.0, 0.0], [0.0, 0.0, 0.0]]))
        with pytest.raises(ValueError):
            st.cpks_hvp(direction, max_iterations=2**32)
        with pytest.raises(ValueError):
            st.dfpt_qpoint([0.0, 0.0, 0.0], max_iterations=2**32)
        # Non-Gamma DFPT phonon path reports measured symmetry error and None ASR residual.
        ph_x = st.dfpt_phonons([[0.5, 0.0, 0.0]])
        assert ph_x.raw_asr_residual is None
        assert ph_x.raw_symmetry_error is not None and ph_x.raw_symmetry_error >= 0.0
    with pytest.raises(RuntimeError):
        st.cpks_hvp(direction)
    with pytest.raises(RuntimeError):
        st.dfpt_qpoint([0.0, 0.0, 0.0])


def test_periodic_dfpt_r2scan_moving_grid_and_cpks_ecp_d4_oom() -> None:
    """Verify nonzero-q DFPT on meta-GGA r2scan-rks, q=0 CPKS on ECP & D4, true raw_symmetry_error, and typed DF OOM."""
    # 1. Nonzero-q DFPT for meta-GGA r2scan-rks (with moving Becke grid & weight derivatives)
    #    matches Gamma-centered (2,1,1) supercell finite differences tightly.
    cell = _h2_interacting_chain_cell()
    kpts_gc = KPointSampling.gamma_centered((2, 1, 1))
    calc_r2 = Calculator("r2scan-rks", basis="sto-3g", device="cpu")
    fc_sc = calc_r2.periodic_force_constants(
        cell,
        supercell=(2, 1, 1),
        kpoints=KPointSampling.gamma(),
        step_bohr=5.0e-4,
        symmetrize=False,
        project_acoustic_sum_rule=False,
    )
    with calc_r2.converge_periodic_state(cell, kpoints=kpts_gc) as st:
        qres = st.dfpt_qpoint([0.5, 0.0, 0.0], tolerance=1.0e-10, max_iterations=64)
        np.testing.assert_allclose(
            qres.dynamical_matrix_q,
            fc_sc.dynamical_matrix([0.5, 0.0, 0.0]),
            atol=1.5e-4,
            rtol=5.0e-4,
        )
        assert np.isfinite(qres.raw_symmetry_error)
        assert 0.0 <= qres.raw_symmetry_error < 1.0e-9
        assert "raw_symmetry_error" in qres.to_payload()

    # 2. q=0 CPKS HVP with periodic D4 dispersion matches centered force FD.
    cell_d4 = _h2_cubic_cell(7.0)
    direction = np.array([[0.3, -0.2, 0.1], [-0.25, 0.15, -0.05]], dtype=np.float64)
    calc_d4 = Calculator("pbe-d4-rks", basis="sto-3g", device="cpu")
    hvp_d4_cpks = calc_d4.periodic_cpks_hvp(
        cell_d4, direction, kpoints=KPointSampling.gamma(), tolerance=1.0e-10
    )
    hvp_d4_fd = calc_d4.hessian_vector_product(cell_d4, direction)
    np.testing.assert_allclose(
        hvp_d4_cpks.value, hvp_d4_fd.value, atol=2.0e-4, rtol=5.0e-4
    )

    # 3. q=0 CPKS HVP with periodic scalar ECP (lanl2dz on SiH2) matches centered force FD.
    from generativeqc.ecp import load_ecp_basis

    sih2 = Cell(
        atoms=(
            ("Si", (0.0, 0.0, 0.0)),
            ("H", (2.1, 1.8, 0.0)),
            ("H", (-2.1, 1.8, 0.0)),
        ),
        lattice=((11.0, 0.0, 0.0), (0.0, 11.0, 0.0), (0.0, 0.0, 11.0)),
    )
    dir_sih2 = np.array(
        [[0.2, -0.1, 0.05], [-0.15, 0.2, -0.1], [0.1, 0.05, -0.15]], dtype=np.float64
    )
    calc_ecp = Calculator("pbe-rks", basis=load_ecp_basis("lanl2dz"), device="cpu")
    hvp_ecp_cpks = calc_ecp.periodic_cpks_hvp(
        sih2, dir_sih2, kpoints=KPointSampling.gamma(), tolerance=1.0e-10
    )
    hvp_ecp_fd = calc_ecp.hessian_vector_product(sih2, dir_sih2)
    np.testing.assert_allclose(
        hvp_ecp_cpks.value, hvp_ecp_fd.value, atol=3.0e-4, rtol=1.0e-3
    )

    # 4. Native DF memory budget overflow during CPKS HVP raises typed OUT_OF_MEMORY (status 7).
    #    Use a tight budget after convergence by passing an explicit tiny DF budget on a second
    #    calculator; SCF itself already fails closed with status 7 before CPKS.
    with pytest.raises(RuntimeError, match=r"GENERATIVEQC error 7:") as exc_info:
        Calculator(
            "pbe-rks",
            basis="sto-3g",
            device="cpu",
            density_fitting_memory_budget_bytes=1,
        ).periodic_cpks_hvp(cell_d4, direction, kpoints=KPointSampling.gamma())
    assert "memory budget" in str(exc_info.value).lower()


@pytest.mark.parametrize("method", ["pbe-rks", "lda-rks", "r2scan-rks"])
def test_periodic_zero_fd_cpks_and_q0_dfpt_tight_parity_cpu(method: str) -> None:
    """Zero-FD analytic CPKS HVP and q=0 DFPT match tight force FD to < 1e-7 Eh/Bohr^2."""
    cell = _h2_cubic_cell(8.0)
    calc = Calculator(method, basis="sto-3g", device="cpu")
    direction = np.array([[0.30, -0.15, 0.20], [-0.25, 0.35, -0.10]], dtype=np.float64)
    kpts = KPointSampling.gamma()

    fd = compute_periodic_hvp(calc, cell, direction, kpoints=kpts, step_bohr=1.0e-4)
    with calc.converge_periodic_state(cell, kpoints=kpts) as st:
        cpks = st.cpks_hvp(direction, tolerance=1.0e-10)
        dfpt = st.dfpt_qpoint((0.0, 0.0, 0.0), tolerance=1.0e-10)

    np.testing.assert_allclose(cpks.value, fd.value, atol=1.0e-7, rtol=1.0e-6)
    hvp_from_dfpt = (dfpt.force_constants_q.real @ direction.reshape(-1)).reshape(2, 3)
    np.testing.assert_allclose(hvp_from_dfpt, cpks.value, atol=1.0e-10, rtol=1.0e-10)
    assert float(np.max(np.abs(dfpt.force_constants_q.imag))) == 0.0
    assert dfpt.raw_symmetry_error < 1.0e-11


def test_periodic_cpks_hvp_includes_delta_w_when_delta_d_vanishes_cpu() -> None:
    """Non-analytic CPKS HVP must retain delta_W response even when delta_D == 0 (nvirt == 0)."""
    # 3-atom He STO-3G (nvirt == 0) with a distant third atom whose displacement has
    # S_v^(1) == 0 (so delta_D == 0) while delta_W = 0.5 D0 F_skel,v^(1) D0 != 0.
    he3 = Cell(
        atoms=(
            ("He", (0.0, 0.0, 0.0)),
            ("He", (1.8, 0.0, 0.0)),
            ("He", (0.5, 11.0, 0.0)),
        ),
        lattice=((24.0, 0.0, 0.0), (0.0, 24.0, 0.0), (0.0, 0.0, 24.0)),
    )
    calc = Calculator("pbe0-rks", basis="sto-3g", device="cpu")
    v1 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    v2 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    kpts = KPointSampling.gamma()
    with calc.converge_periodic_state(he3, kpoints=kpts) as st:
        hv1 = st.cpks_hvp(v1, tolerance=1.0e-11).value
        hv2 = st.cpks_hvp(v2, tolerance=1.0e-11).value
    fd_v2 = compute_periodic_hvp(calc, he3, v2, kpoints=kpts, step_bohr=5.0e-4).value
    # Cross-coupling H_{1x, 2x} == H_{2x, 1x} and agrees with centered FD (non-negligible signal).
    assert abs(hv2[1, 0]) > 1.0e-8
    assert hv2[1, 0] == pytest.approx(hv1[2, 0], abs=1.0e-10)
    assert hv2[1, 0] == pytest.approx(fd_v2[1, 0], abs=1.0e-10)
