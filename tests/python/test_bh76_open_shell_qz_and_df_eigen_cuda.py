"""Real-GPU regression checks for #3168: open-shell QZ full-DF and DF eigensolve symmetry."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest
from generativeqc import Calculator, CBSBasis, CCSDTCBSCalculator

BOHR_PER_ANGSTROM = 1.0 / 0.529177210903

# BH76 (HTBH38/08) geometries from #3168/#3175 in Bohr.
HTBH38_OH = (
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 0.9689 * BOHR_PER_ANGSTROM)),
)
HTBH38_TS7 = (
    ("C", tuple(c * BOHR_PER_ANGSTROM for c in (0.24412, 0.59992, 1.70242))),
    ("H", tuple(c * BOHR_PER_ANGSTROM for c in (-0.6756, 0.27848, 2.17294))),
    ("H", tuple(c * BOHR_PER_ANGSTROM for c in (0.35191, 1.66379, 1.53767))),
    ("H", tuple(c * BOHR_PER_ANGSTROM for c in (1.14069, 0.06579, 1.98782))),
    ("H", tuple(c * BOHR_PER_ANGSTROM for c in (0.05716, 0.13997, 0.39711))),
    ("Cl", tuple(c * BOHR_PER_ANGSTROM for c in (-0.13758, -0.33809, -0.95942))),
)
HTBH38_TS13 = (
    ("H", tuple(c * BOHR_PER_ANGSTROM for c in (1.2621, -0.2201, 0.0))),
    ("S", tuple(c * BOHR_PER_ANGSTROM for c in (0.0, 0.22315, 0.0))),
    ("H", tuple(c * BOHR_PER_ANGSTROM for c in (-0.50058, -1.11545, 0.0))),
    ("H", tuple(c * BOHR_PER_ANGSTROM for c in (-0.76152, -2.23491, 0.0))),
)


def _require_slurm_cuda() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        pytest.skip("real GPU tests must run through srun")


def _pyscf_df_uhf_ump2(
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    basis_name: str,
    aux_name: str,
    *,
    charge: int = 0,
    multiplicity: int = 2,
) -> tuple[float, float]:
    from pyscf import gto, mp, scf

    mol = gto.M(
        atom=list(atoms),
        unit="Bohr",
        basis=basis_name,
        charge=charge,
        spin=multiplicity - 1,
        verbose=0,
    )
    mf = scf.UHF(mol).density_fit(auxbasis=aux_name)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 200
    e_uhf = float(mf.kernel())
    assert mf.converged
    mp2_solver = mp.UMP2(mf).density_fit(auxbasis=aux_name)
    e_corr, _ = mp2_solver.kernel()
    return e_uhf, float(e_uhf + e_corr)


@pytest.mark.parametrize(
    "atoms,elements,expect_converged",
    (
        (HTBH38_TS7, (1, 6, 17), False),
        (HTBH38_TS13, (1, 16), True),
    ),
    ids=("htbh38_ts7", "htbh38_ts13"),
)
def test_cuda_df_uhf_ts7_ts13_no_eigensolve_input_refusal(
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    elements: tuple[int, ...],
    expect_converged: bool,
) -> None:
    """BH76 TS7/TS13 must not trip ordinary CUDA DF eigensolve symmetry refusal (#3168)."""
    _require_slurm_cuda()
    from tools.generativeqc_validation.correlation_df_oracle import basis_snapshot

    orbital = basis_snapshot("cc-pvdz", elements)
    auxiliary = basis_snapshot("cc-pvdz-jkfit", elements)
    calc = Calculator(
        method="uhf",
        basis=orbital,
        auxiliary_basis=auxiliary,
        device="cuda",
        density_fitting="cuda",
        precision="fp64",
        max_iterations=200,
    )
    try:
        try:
            result = calc.singlepoint(
                atoms, charge=0, multiplicity=2, properties=("energy",)
            )
        except RuntimeError as exc:
            message = str(exc)
            assert "finite symmetric AO inputs" not in message
            assert "violates AO symmetry" not in message
            assert not expect_converged, f"unexpected UHF failure: {message}"
            return
    finally:
        calc.clear_cache()
    assert result.converged
    assert result.executed_backend == "cuda"
    assert abs(result.energy) > 0.0


@pytest.mark.parametrize(
    "basis_name,aux_name",
    (
        ("cc-pvqz", "cc-pvqz-jkfit"),
        ("aug-cc-pvqz", "aug-cc-pvqz-jkfit"),
    ),
)
def test_open_shell_qz_full_df_uhf_ump2_parity(basis_name: str, aux_name: str) -> None:
    """All-electron real-spherical QZ (g orbital + h aux) DF-UHF/UMP2 parity (#3168)."""
    _require_slurm_cuda()
    from tools.generativeqc_validation.correlation_df_oracle import basis_snapshot

    orbital = basis_snapshot(basis_name, (1, 8))
    auxiliary = basis_snapshot(aux_name, (1, 8))
    assert max(s.angular_momentum for s in orbital.by_element[8].shells) == 4
    assert max(s.angular_momentum for s in auxiliary.by_element[8].shells) == 5

    ref_uhf, ref_ump2 = _pyscf_df_uhf_ump2(HTBH38_OH, basis_name, aux_name)

    uhf_calc = Calculator(
        method="uhf",
        basis=orbital,
        auxiliary_basis=auxiliary,
        device="cuda",
        density_fitting="cuda",
        precision="fp64",
    )
    try:
        assert uhf_calc.basis_capability_report(HTBH38_OH, compute_forces=False)[
            "eligible"
        ]
        uhf_res = uhf_calc.singlepoint(
            HTBH38_OH, charge=0, multiplicity=2, properties=("energy",)
        )
    finally:
        uhf_calc.clear_cache()
    assert uhf_res.converged
    assert uhf_res.executed_backend == "cuda"
    assert uhf_res.energy == pytest.approx(ref_uhf, abs=1e-8)

    ump2_calc = Calculator(
        method="ump2",
        basis=orbital,
        auxiliary_basis=auxiliary,
        device="cuda",
        density_fitting="full_cuda",
        precision="fp64",
        correlation_memory_budget_bytes=8 << 30,
    )
    try:
        assert ump2_calc.basis_capability_report(HTBH38_OH, compute_forces=False)[
            "eligible"
        ]
        assert not ump2_calc.basis_capability_report(HTBH38_OH, compute_forces=True)[
            "eligible"
        ]
        ump2_res = ump2_calc.singlepoint(
            HTBH38_OH, charge=0, multiplicity=2, properties=("energy",)
        )
        with pytest.raises(NotImplementedError):
            ump2_calc.singlepoint(
                HTBH38_OH, charge=0, multiplicity=2, properties=("energy", "forces")
            )
    finally:
        ump2_calc.clear_cache()
    assert ump2_res.converged
    assert ump2_res.executed_backend == "cuda"
    assert ump2_res.energy == pytest.approx(ref_ump2, abs=1e-8)

    # Cartesian orbital g remains explicitly rejected for unrestricted full-DF UMP2.
    cartesian_orbital = replace(orbital, representation="cartesian")
    cartesian_calc = Calculator(
        method="ump2",
        basis=cartesian_orbital,
        auxiliary_basis=replace(auxiliary, representation="cartesian"),
        device="cuda",
        density_fitting="full_cuda",
        precision="fp64",
        correlation_memory_budget_bytes=8 << 30,
    )
    assert not cartesian_calc.basis_capability_report(HTBH38_OH, compute_forces=False)[
        "eligible"
    ]


def test_open_shell_tq_full_df_cbs_parity() -> None:
    """Open-shell T/Q CCSDTCBSCalculator (cc-pVTZ/cc-pVQZ g/h) matches PySCF (#3168)."""
    _require_slurm_cuda()
    import math

    from pyscf import cc, gto, mp, scf

    from tools.generativeqc_validation.correlation_df_oracle import basis_snapshot

    # Keep the batch (g orbital / h auxiliary) CBS extrapolation full-sized while
    # using a compact correction basis so UCCSD(T) stays fast in CI builds.
    orb_c = basis_snapshot("sto-3g", (1, 8))
    aux_c = basis_snapshot("cc-pvdz-jkfit", (1, 8))
    orb_t = basis_snapshot("cc-pvtz", (1, 8))
    aux_t = basis_snapshot("cc-pvtz-jkfit", (1, 8))
    orb_q = basis_snapshot("cc-pvqz", (1, 8))
    aux_q = basis_snapshot("cc-pvqz-jkfit", (1, 8))

    cbs = CCSDTCBSCalculator(
        (CBSBasis(orb_t, 3), CBSBasis(orb_q, 4)),
        correction_basis=orb_c,
        auxiliary_bases=(aux_t, aux_q),
        correction_auxiliary_basis=aux_c,
        hf_reference="df",
        device="cuda",
        policy="fp64",
        calculator_options={"correlation_memory_budget_bytes": 8 << 30},
    )
    res = cbs.singlepoint(HTBH38_OH, charge=0, multiplicity=2, properties=("energy",))

    e_hf_t, e_mp2_t = _pyscf_df_uhf_ump2(HTBH38_OH, "cc-pvtz", "cc-pvtz-jkfit")
    e_hf_q, e_mp2_q = _pyscf_df_uhf_ump2(HTBH38_OH, "cc-pvqz", "cc-pvqz-jkfit")
    mol_c = gto.M(
        atom=list(HTBH38_OH), unit="Bohr", basis="sto-3g", charge=0, spin=1, verbose=0
    )
    mf_c = scf.UHF(mol_c).density_fit(auxbasis="cc-pvdz-jkfit")
    mf_c.conv_tol = 1e-12
    mf_c.conv_tol_grad = 1e-9
    mf_c.kernel()
    assert mf_c.converged
    e_mp2_c_corr, _ = mp.UMP2(mf_c).density_fit(auxbasis="cc-pvdz-jkfit").kernel()
    cc_c = cc.UCCSD(mf_c).density_fit(auxbasis="cc-pvdz-jkfit")
    cc_c.conv_tol = 1e-10
    cc_c.conv_tol_normt = 1e-8
    e_ccsd_c_corr, _, _ = cc_c.kernel()
    e_t_c = float(cc_c.ccsd_t())
    delta_cc = float(e_ccsd_c_corr + e_t_c - e_mp2_c_corr)

    # Exponential HF extrapolation (alpha=1.63) + X^-3 MP2 correlation extrapolation.
    alpha = 1.63
    w_hf_q = math.exp(alpha * 4) / (math.exp(alpha * 4) - math.exp(alpha * 3))
    w_hf_t = 1.0 - w_hf_q
    e_hf_cbs = w_hf_t * e_hf_t + w_hf_q * e_hf_q
    w_mp2_q = (4.0**3) / (4.0**3 - 3.0**3)
    w_mp2_t = 1.0 - w_mp2_q
    e_mp2_cbs = w_mp2_t * (e_mp2_t - e_hf_t) + w_mp2_q * (e_mp2_q - e_hf_q)
    expected = e_hf_cbs + e_mp2_cbs + delta_cc

    assert res.energy == pytest.approx(expected, abs=1e-8)
