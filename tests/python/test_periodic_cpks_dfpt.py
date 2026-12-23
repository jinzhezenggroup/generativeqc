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
    """Converged CUDA PeriodicState drives CPKS HVP and primitive-cell DFPT matching CPU."""
    if not _cuda_available():
        pytest.skip("CUDA periodic DFT runtime unavailable")

    cell = _h2_interacting_chain_cell()
    prim_kpts = KPointSampling.gamma_centered((2, 1, 1))
    direction = np.array([[0.30, -0.15, 0.10], [-0.20, 0.25, -0.15]], dtype=np.float64)

    for method in ("pbe-rks", "pbe0-rks"):
        calc_cpu = Calculator(method, basis="sto-3g", device="cpu")
        calc_gpu = Calculator(method, basis="sto-3g", device="cuda")
        hvp_cpu = calc_cpu.periodic_cpks_hvp(cell, direction, kpoints=prim_kpts)
        hvp_gpu = calc_gpu.periodic_cpks_hvp(cell, direction, kpoints=prim_kpts)
        assert hvp_gpu.periodic_backend == "cpu"
        np.testing.assert_allclose(
            hvp_gpu.value, hvp_cpu.value, atol=2.0e-5, rtol=1.0e-4
        )

    calc_cpu = Calculator("pbe-rks", basis="sto-3g", device="cpu")
    calc_gpu = Calculator("pbe-rks", basis="sto-3g", device="cuda")
    dfpt_cpu = calc_cpu.periodic_dfpt_dynamical_matrix(
        cell, [0.5, 0.0, 0.0], kpoints=prim_kpts
    )
    dfpt_gpu = calc_gpu.periodic_dfpt_dynamical_matrix(
        cell, [0.5, 0.0, 0.0], kpoints=prim_kpts
    )
    assert dfpt_gpu.periodic_backend == "cpu"
    np.testing.assert_allclose(
        dfpt_gpu.dynamical_matrix_q,
        dfpt_cpu.dynamical_matrix_q,
        atol=2.0e-5,
        rtol=1.0e-4,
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
