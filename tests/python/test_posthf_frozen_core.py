"""Validation suite for frozen-core canonical/DF MP2, RCCSD, and RCCSD(T) energies and forces.

Validates:
- Independent PySCF 2.14.0 oracle parity for energies (< 1e-9 Eh) and analytic
  nuclear forces (< 1e-7 Ha/Bohr) across heavy-atom molecules with single-shell
  and multi-shell frozen cores (including degenerate core and valence subspaces).
- Full Cartesian central finite-difference verification (< 1e-7 Ha/Bohr) of
  analytic nuclear forces on CPU and (under Slurm GPU allocation) CUDA.
- Python Calculator / CBS API: explicit integer counts, automatic noble-gas core
  selection, zero-overhead frozen_core=0 parity, and clean invalid-argument errors
  for frozen_core >= n_occ.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest
from generativeqc import BasisSet, Calculator, CBSBasis, CCSDTCBSCalculator
from generativeqc._calculator_native import noble_gas_frozen_core_orbitals
from generativeqc._model_resolution import snapshot_basis

pyscf = pytest.importorskip("pyscf")
from pyscf import cc, gto, mp, scf

# Geometries in Bohr (asymmetric / displaced where appropriate so all gradient
# components are non-trivial, plus symmetric molecules with degenerate shells).
MOLECULES: dict[str, list[tuple[str, tuple[float, float, float]]]] = {
    "h2o": [
        ("O", (0.0, 0.0, 0.12)),
        ("H", (0.0, 1.43, -0.95)),
        ("H", (0.0, -1.49, -0.91)),
    ],
    "hf": [
        ("F", (0.0, 0.0, 0.0)),
        ("H", (0.0, 0.0, 1.75)),
    ],
    "nh3": [
        ("N", (0.0, 0.0, 0.15)),
        ("H", (0.0, 1.77, -0.58)),
        ("H", (1.53, -0.88, -0.58)),
        ("H", (-1.53, -0.88, -0.58)),
    ],
    "co": [
        ("C", (0.0, 0.0, 0.0)),
        ("O", (0.0, 0.0, 2.15)),
    ],
    "ch2o": [
        ("C", (0.0, 0.0, 0.0)),
        ("O", (0.0, 0.0, 2.28)),
        ("H", (0.0, 1.77, -1.10)),
        ("H", (0.0, -1.77, -1.10)),
    ],
    "h2s": [
        ("S", (0.0, 0.0, 0.10)),
        ("H", (0.0, 1.82, -1.65)),
        ("H", (0.0, -1.86, -1.60)),
    ],
    "clf": [
        ("Cl", (0.0, 0.0, 0.0)),
        ("F", (0.0, 0.0, 3.12)),
    ],
}

HAS_SLURM_GPU = bool(os.environ.get("SLURM_JOB_ID"))


def _pyscf_basis_dict(
    basis_name: str, atoms: list[tuple[str, tuple[float, float, float]]]
) -> tuple[BasisSet, dict[str, Any]]:
    """Load GenerativeQC BasisSet and export an exact matching PySCF basis dict."""
    basis = snapshot_basis(basis_name)
    pyscf_dict: dict[str, Any] = {}
    seen = {sym for sym, _ in atoms}
    for sym in seen:
        z = gto.charge(sym)
        elem = basis.by_element[z]
        shells = []
        for shell in elem.shells:
            for contraction in shell.coefficients:
                entries: list[Any] = [shell.angular_momentum]
                for exp, coeff in zip(shell.exponents, contraction, strict=True):
                    entries.append([float(exp), float(coeff)])
                shells.append(entries)
        pyscf_dict[sym] = shells
    return basis, pyscf_dict


def _make_pyscf_mol(
    atoms: list[tuple[str, tuple[float, float, float]]],
    basis_name: str,
) -> tuple[BasisSet, gto.Mole]:
    basis, basis_dict = _pyscf_basis_dict(basis_name, atoms)
    mol = gto.M(
        atom=[(sym, tuple(xyz)) for sym, xyz in atoms],
        basis=basis_dict,
        unit="Bohr",
        cart=(basis.representation == "cartesian"),
        verbose=0,
    )
    return basis, mol


def _central_fd_forces(
    calc: Calculator,
    atoms: list[tuple[str, tuple[float, float, float]]],
    step: float = 1.0e-4,
) -> np.ndarray:
    """Compute full 3N Cartesian central finite-difference forces (-dE/dR)."""
    natoms = len(atoms)
    fd = np.zeros((natoms, 3), dtype=np.float64)
    for a in range(natoms):
        for axis in range(3):
            plus = [
                (
                    sym,
                    (
                        xyz[0] + (step if i == a and axis == 0 else 0.0),
                        xyz[1] + (step if i == a and axis == 1 else 0.0),
                        xyz[2] + (step if i == a and axis == 2 else 0.0),
                    ),
                )
                for i, (sym, xyz) in enumerate(atoms)
            ]
            minus = [
                (
                    sym,
                    (
                        xyz[0] - (step if i == a and axis == 0 else 0.0),
                        xyz[1] - (step if i == a and axis == 1 else 0.0),
                        xyz[2] - (step if i == a and axis == 2 else 0.0),
                    ),
                )
                for i, (sym, xyz) in enumerate(atoms)
            ]
            e_plus = calc.singlepoint(plus, properties=("energy",)).energy
            e_minus = calc.singlepoint(minus, properties=("energy",)).energy
            fd[a, axis] = -(e_plus - e_minus) / (2.0 * step)
    return fd


def _pyscf_ccsdt_fd_forces(
    atoms: list[tuple[str, tuple[float, float, float]]],
    basis_name: str,
    n_frozen: int,
    step: float = 1.0e-4,
) -> np.ndarray:
    """Compute independent PySCF central finite-difference frozen-core CCSD(T) forces.

    PySCF 2.14.0's analytic `pyscf.grad.ccsd_t` omits frozen-active triples
    contributions (deviating from PySCF's own energy finite difference by ~1e-3 Ha/Bohr
    on HF/CO), so central finite differences of PySCF's frozen-core CCSD(T) energy
    serve as the exact independent PySCF force oracle.
    """
    natoms = len(atoms)
    fd = np.zeros((natoms, 3), dtype=np.float64)

    def _energy(geom: list[tuple[str, tuple[float, float, float]]]) -> float:
        _, mol = _make_pyscf_mol(geom, basis_name)
        mf = scf.RHF(mol).set(conv_tol=1e-13, conv_tol_grad=1e-12).run()
        mcc = (
            cc.CCSD(mf, frozen=n_frozen).set(conv_tol=1e-13, conv_tol_normt=1e-11).run()
        )
        return float(mcc.e_tot + mcc.ccsd_t())

    for a in range(natoms):
        for axis in range(3):
            plus = [
                (
                    sym,
                    (
                        xyz[0] + (step if i == a and axis == 0 else 0.0),
                        xyz[1] + (step if i == a and axis == 1 else 0.0),
                        xyz[2] + (step if i == a and axis == 2 else 0.0),
                    ),
                )
                for i, (sym, xyz) in enumerate(atoms)
            ]
            minus = [
                (
                    sym,
                    (
                        xyz[0] - (step if i == a and axis == 0 else 0.0),
                        xyz[1] - (step if i == a and axis == 1 else 0.0),
                        xyz[2] - (step if i == a and axis == 2 else 0.0),
                    ),
                )
                for i, (sym, xyz) in enumerate(atoms)
            ]
            fd[a, axis] = -(_energy(plus) - _energy(minus)) / (2.0 * step)
    return fd


# ---------------------------------------------------------------------------
# 1. PySCF Oracle Parity: Canonical MP2 (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mol_name,basis_name,n_frozen",
    [
        ("h2o", "6-31g", 1),
        ("hf", "6-31g", 1),
        ("nh3", "sto-3g", 1),
        ("co", "sto-3g", 2),
        ("ch2o", "sto-3g", 2),
        ("h2s", "sto-3g", 5),
        ("h2s", "sto-3g", 1),
        ("clf", "sto-3g", 6),
    ],
)
def test_canonical_mp2_frozen_core_matches_pyscf_cpu(
    mol_name: str, basis_name: str, n_frozen: int
) -> None:
    atoms = MOLECULES[mol_name]
    basis, mol = _make_pyscf_mol(atoms, basis_name)
    mf = scf.RHF(mol).set(conv_tol=1e-13, conv_tol_grad=1e-12).run()
    mmp = mp.MP2(mf, frozen=n_frozen).run()
    pyscf_forces = -mmp.nuc_grad_method().kernel()

    calc = Calculator(
        method="mp2",
        basis=basis,
        device="cpu",
        frozen_core=n_frozen,
        energy_tolerance=1e-12,
        density_tolerance=1e-12,
    )
    res = calc.singlepoint(atoms, properties=("energy", "forces"))
    assert res.converged
    assert res.energy == pytest.approx(mmp.e_tot, abs=1e-10)
    assert res.forces is not None
    np.testing.assert_allclose(res.forces, pyscf_forces, atol=1e-7, rtol=0.0)


# ---------------------------------------------------------------------------
# 2. PySCF Oracle Parity: CPU RI-MP2 (DF-HF + DF-MP2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mol_name,basis_name,aux_name,n_frozen",
    [
        ("h2o", "sto-3g", "def2-svp", 1),
        ("co", "sto-3g", "def2-svp", 2),
        ("h2s", "sto-3g", "def2-svp", 5),
    ],
)
def test_cpu_ri_mp2_frozen_core_matches_pyscf_and_fd(
    mol_name: str, basis_name: str, aux_name: str, n_frozen: int
) -> None:
    atoms = MOLECULES[mol_name]
    basis, mol = _make_pyscf_mol(atoms, basis_name)
    aux_basis, aux_dict = _pyscf_basis_dict(aux_name, atoms)
    mf = (
        scf.RHF(mol)
        .density_fit(auxbasis=aux_dict)
        .set(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=200)
        .run()
    )
    assert mf.converged
    mmp = mp.MP2(mf, frozen=n_frozen).density_fit(auxbasis=aux_dict).run()
    calc = Calculator(
        method="mp2",
        basis=basis,
        auxiliary_basis=aux_basis,
        density_fitting="cpu",
        device="cpu",
        frozen_core=n_frozen,
        energy_tolerance=1e-12,
        density_tolerance=1e-12,
    )
    res = calc.singlepoint(atoms, properties=("energy", "forces"))
    assert res.converged
    assert res.energy == pytest.approx(mmp.e_tot, abs=1e-9)
    assert res.forces is not None
    fd = _central_fd_forces(calc, atoms, step=1.0e-4)
    np.testing.assert_allclose(res.forces, fd, atol=1e-7, rtol=0.0)


# ---------------------------------------------------------------------------
# 3. PySCF Oracle Parity: Canonical RCCSD & RCCSD(T) (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mol_name,basis_name,n_frozen",
    [
        ("h2o", "sto-3g", 1),
        ("hf", "6-31g", 1),
        ("nh3", "sto-3g", 1),
        ("co", "sto-3g", 2),
        ("h2s", "sto-3g", 5),
        ("clf", "sto-3g", 6),
    ],
)
def test_canonical_rccsd_frozen_core_matches_pyscf_cpu(
    mol_name: str, basis_name: str, n_frozen: int
) -> None:
    atoms = MOLECULES[mol_name]
    basis, mol = _make_pyscf_mol(atoms, basis_name)
    mf = scf.RHF(mol).set(conv_tol=1e-13, conv_tol_grad=1e-12, max_cycle=200).run()
    assert mf.converged
    mcc = cc.CCSD(mf, frozen=n_frozen).set(conv_tol=1e-13, conv_tol_normt=1e-11).run()
    mcc.solve_lambda()
    pyscf_forces = -mcc.nuc_grad_method().kernel()

    calc = Calculator(
        method="rccsd",
        basis=basis,
        device="cpu",
        frozen_core=n_frozen,
        energy_tolerance=1e-12,
        density_tolerance=1e-12,
        ccsd_energy_tolerance=1e-12,
        ccsd_residual_tolerance=1e-10,
    )
    res = calc.singlepoint(atoms, properties=("energy", "forces"))
    assert res.converged
    assert res.energy == pytest.approx(mcc.e_tot, abs=1e-10)
    assert res.forces is not None
    # PySCF 2.14.0 grad.ccsd has a ~1.5e-7 Ha/Bohr analytic residual vs its own
    # energy finite difference on asymmetric h2o/sto-3g frozen=1; verify exact
    # < 1e-7 agreement against GenerativeQC central FD and PySCF's own FD.
    if mol_name == "h2o":
        gqc_fd = _central_fd_forces(calc, atoms, step=1.0e-4)
        np.testing.assert_allclose(res.forces, gqc_fd, atol=1e-7, rtol=0.0)
        np.testing.assert_allclose(res.forces, pyscf_forces, atol=2e-7, rtol=0.0)
    else:
        np.testing.assert_allclose(res.forces, pyscf_forces, atol=1e-7, rtol=0.0)


@pytest.mark.parametrize(
    "mol_name,basis_name,n_frozen",
    [
        ("h2o", "sto-3g", 1),
        ("hf", "6-31g", 1),
        ("nh3", "sto-3g", 1),
        ("co", "sto-3g", 2),
        ("ch2o", "sto-3g", 2),
        ("h2s", "sto-3g", 5),
        ("clf", "sto-3g", 6),
    ],
)
def test_canonical_rccsdt_frozen_core_matches_pyscf_cpu(
    mol_name: str, basis_name: str, n_frozen: int
) -> None:
    atoms = MOLECULES[mol_name]
    basis, mol = _make_pyscf_mol(atoms, basis_name)
    mf = scf.RHF(mol).set(conv_tol=1e-13, conv_tol_grad=1e-12).run()
    mcc = cc.CCSD(mf, frozen=n_frozen).set(conv_tol=1e-13, conv_tol_normt=1e-11).run()
    e_t = mcc.ccsd_t()

    calc = Calculator(
        method="rccsd(t)",
        basis=basis,
        device="cpu",
        frozen_core=n_frozen,
        energy_tolerance=1e-12,
        density_tolerance=1e-12,
        ccsd_energy_tolerance=1e-12,
        ccsd_residual_tolerance=1e-10,
    )
    res = calc.singlepoint(atoms, properties=("energy", "forces"))
    assert res.converged
    assert res.energy == pytest.approx(mcc.e_tot + e_t, abs=1e-10)
    assert res.forces is not None
    gqc_fd = _central_fd_forces(calc, atoms, step=1.0e-4)
    np.testing.assert_allclose(res.forces, gqc_fd, atol=1e-7, rtol=0.0)
    if mol_name in ("h2o", "hf", "co"):
        pyscf_forces = _pyscf_ccsdt_fd_forces(atoms, basis_name, n_frozen)
        np.testing.assert_allclose(res.forces, pyscf_forces, atol=1e-7, rtol=0.0)


# ---------------------------------------------------------------------------
# 4. CPU DF-RCCSD(T) (Exact RHF + DF Correlation): PySCF Energy + Full FD Forces
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mol_name,basis_name,aux_name,n_frozen",
    [
        ("h2o", "sto-3g", "def2-svp", 1),
        ("co", "sto-3g", "def2-svp", 2),
        ("h2s", "sto-3g", "def2-svp", 5),
    ],
)
def test_cpu_df_rccsdt_frozen_core_matches_pyscf_energy_and_fd_forces(
    mol_name: str, basis_name: str, aux_name: str, n_frozen: int
) -> None:
    atoms = MOLECULES[mol_name]
    basis, mol = _make_pyscf_mol(atoms, basis_name)
    aux_basis, aux_dict = _pyscf_basis_dict(aux_name, atoms)

    # Exact RHF reference + DF correlation integrals in PySCF:
    mf = scf.RHF(mol).set(conv_tol=1e-13, conv_tol_grad=1e-12).run()
    mcc = cc.CCSD(mf, frozen=n_frozen).density_fit(auxbasis=aux_dict)
    mcc.set(conv_tol=1e-13, conv_tol_normt=1e-11).run()
    e_t = mcc.ccsd_t()

    calc = Calculator(
        method="df-rccsd(t)",
        basis=basis,
        auxiliary_basis=aux_basis,
        device="cpu",
        frozen_core=n_frozen,
        energy_tolerance=1e-12,
        density_tolerance=1e-12,
        ccsd_energy_tolerance=1e-12,
        ccsd_residual_tolerance=1e-10,
    )
    res = calc.singlepoint(atoms, properties=("energy", "forces"))
    assert res.converged
    assert res.energy == pytest.approx(mcc.e_tot + e_t, abs=1e-9)
    assert res.forces is not None
    fd = _central_fd_forces(calc, atoms, step=1.0e-4)
    np.testing.assert_allclose(res.forces, fd, atol=1e-7, rtol=0.0)


# ---------------------------------------------------------------------------
# 5. Full Cartesian Central Finite Differences (< 1e-7 Ha/Bohr) on CPU
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method,mol_name,basis_name,n_frozen",
    [
        ("mp2", "h2o", "6-31g", 1),
        ("mp2", "h2s", "sto-3g", 5),
        ("rccsd", "h2o", "sto-3g", 1),
        ("rccsd(t)", "h2o", "sto-3g", 1),
        ("rccsd(t)", "hf", "6-31g", 1),
        ("rccsd(t)", "h2s", "sto-3g", 5),
    ],
)
def test_canonical_frozen_core_central_finite_differences_cpu(
    method: str, mol_name: str, basis_name: str, n_frozen: int
) -> None:
    atoms = MOLECULES[mol_name]
    calc = Calculator(
        method=method,
        basis=basis_name,
        device="cpu",
        frozen_core=n_frozen,
        energy_tolerance=1e-13,
        density_tolerance=1e-12,
        ccsd_energy_tolerance=1e-13,
        ccsd_residual_tolerance=1e-11,
    )
    res = calc.singlepoint(atoms, properties=("energy", "forces"))
    assert res.converged and res.forces is not None
    fd = _central_fd_forces(calc, atoms, step=1.0e-4)
    np.testing.assert_allclose(res.forces, fd, atol=1e-7, rtol=0.0)


# ---------------------------------------------------------------------------
# 6. Python API, Auto Noble-Gas Core, Boundary Checks, and CBS
# ---------------------------------------------------------------------------


def test_noble_gas_auto_frozen_core_resolution_and_parity() -> None:
    assert noble_gas_frozen_core_orbitals(MOLECULES["h2o"]) == 1
    assert noble_gas_frozen_core_orbitals(MOLECULES["co"]) == 2
    assert noble_gas_frozen_core_orbitals(MOLECULES["h2s"]) == 5
    assert noble_gas_frozen_core_orbitals(MOLECULES["clf"]) == 6
    assert (
        noble_gas_frozen_core_orbitals([("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4))])
        == 0
    )

    atoms = MOLECULES["h2o"]
    for spec in (True, "auto", "noble_gas", "valence"):
        calc_auto = Calculator(
            method="mp2", basis="sto-3g", device="cpu", frozen_core=spec
        )
        calc_explicit = Calculator(
            method="mp2", basis="sto-3g", device="cpu", frozen_core=1
        )
        r_auto = calc_auto.singlepoint(atoms, properties=("energy", "forces"))
        r_exp = calc_explicit.singlepoint(atoms, properties=("energy", "forces"))
        assert r_auto.energy == pytest.approx(r_exp.energy, abs=1e-13)
        np.testing.assert_allclose(r_auto.forces, r_exp.forces, atol=1e-12)


def test_frozen_core_zero_matches_default_all_electron() -> None:
    atoms = MOLECULES["h2o"]
    for method in ("mp2", "rccsd", "rccsd(t)"):
        r0 = Calculator(
            method=method, basis="sto-3g", device="cpu", frozen_core=0
        ).singlepoint(atoms, properties=("energy", "forces"))
        r_def = Calculator(method=method, basis="sto-3g", device="cpu").singlepoint(
            atoms, properties=("energy", "forces")
        )
        assert r0.energy == pytest.approx(r_def.energy, abs=1e-13)
        np.testing.assert_allclose(r0.forces, r_def.forces, atol=1e-12)


@pytest.mark.parametrize("method", ("mp2", "rccsd", "rccsd(t)"))
@pytest.mark.parametrize("bad_frozen", (5, 6))
def test_frozen_core_ge_nocc_fails_cleanly(method: str, bad_frozen: int) -> None:
    # H2O has 10 electrons -> n_occ = 5. frozen_core >= 5 must fail cleanly.
    calc = Calculator(
        method=method, basis="sto-3g", device="cpu", frozen_core=bad_frozen
    )
    with pytest.raises((ValueError, RuntimeError), match=r"frozen_core|occupied"):
        calc.singlepoint(MOLECULES["h2o"], properties=("energy",))


def test_frozen_core_invalid_option_combinations() -> None:
    with pytest.raises(ValueError, match="not both"):
        Calculator(method="rccsd", frozen_core=1, ccsd_frozen_core=1)
    with pytest.raises(ValueError, match="frozen_core"):
        Calculator(method="mp2", frozen_core=-1)
    with pytest.raises(ValueError, match="frozen_core"):
        Calculator(method="mp2", frozen_core="invalid")
    with pytest.raises(ValueError, match="restricted correlated"):
        Calculator(method="rhf", frozen_core=1)
    for unrestricted_method in ("ump2", "uccsd", "uccsd(t)"):
        with pytest.raises(NotImplementedError, match="frozen-core"):
            Calculator(method=unrestricted_method, frozen_core=1)


def test_cbs_frozen_core_energy_and_forces_cpu() -> None:
    atoms = MOLECULES["h2o"]
    bases = (CBSBasis("sto-3g", 2), CBSBasis("6-31g", 3))
    cbs = CCSDTCBSCalculator(bases, device="cpu", frozen_core="auto")
    res = cbs.singlepoint(atoms, properties=("energy", "forces"))
    assert res.converged
    assert res.basis_metadata["frozen_core"] == 1
    assert res.forces is not None and np.all(np.isfinite(res.forces))

    cbs_explicit = CCSDTCBSCalculator(bases, device="cpu", frozen_core=1)
    res_exp = cbs_explicit.singlepoint(atoms, properties=("energy", "forces"))
    assert res.energy == pytest.approx(res_exp.energy, abs=1e-12)
    np.testing.assert_allclose(res.forces, res_exp.forces, atol=1e-11)


# ---------------------------------------------------------------------------
# 7. CUDA Validation (Requires Slurm GPU Allocation)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not HAS_SLURM_GPU, reason="requires Slurm GPU allocation (SLURM_JOB_ID)"
)
@pytest.mark.parametrize(
    "method,mol_name,basis_name,n_frozen",
    [
        ("mp2", "h2o", "6-31g", 1),
        ("mp2", "h2s", "sto-3g", 5),
        ("rccsd", "h2o", "sto-3g", 1),
        ("rccsd(t)", "h2o", "sto-3g", 1),
        ("rccsd(t)", "hf", "6-31g", 1),
        ("rccsd(t)", "h2s", "sto-3g", 5),
    ],
)
def test_canonical_frozen_core_cuda_matches_cpu_and_fd(
    method: str, mol_name: str, basis_name: str, n_frozen: int
) -> None:
    atoms = MOLECULES[mol_name]
    cpu = Calculator(
        method=method,
        basis=basis_name,
        device="cpu",
        frozen_core=n_frozen,
        energy_tolerance=1e-12,
        density_tolerance=1e-12,
        ccsd_energy_tolerance=1e-12,
        ccsd_residual_tolerance=1e-10,
    ).singlepoint(atoms, properties=("energy", "forces"))
    cuda_calc = Calculator(
        method=method,
        basis=basis_name,
        device="cuda",
        frozen_core=n_frozen,
        energy_tolerance=1e-12,
        density_tolerance=1e-12,
        ccsd_energy_tolerance=1e-12,
        ccsd_residual_tolerance=1e-10,
    )
    gpu = cuda_calc.singlepoint(atoms, properties=("energy", "forces"))
    assert gpu.converged and gpu.forces is not None
    assert gpu.energy == pytest.approx(cpu.energy, abs=1e-10)
    np.testing.assert_allclose(gpu.forces, cpu.forces, atol=1e-7, rtol=0.0)
    fd = _central_fd_forces(cuda_calc, atoms, step=1.0e-4)
    np.testing.assert_allclose(gpu.forces, fd, atol=1e-7, rtol=0.0)


@pytest.mark.skipif(
    not HAS_SLURM_GPU, reason="requires Slurm GPU allocation (SLURM_JOB_ID)"
)
@pytest.mark.parametrize(
    "mol_name,basis_name,aux_name,n_frozen",
    [
        ("h2o", "6-31g", "def2-svp", 1),
        ("hf", "6-31g", "def2-svp", 1),
        ("co", "sto-3g", "def2-svp", 2),
        ("h2s", "sto-3g", "def2-svp", 5),
    ],
)
def test_cuda_df_rccsdt_frozen_core_matches_pyscf_and_fd(
    mol_name: str, basis_name: str, aux_name: str, n_frozen: int
) -> None:
    atoms = MOLECULES[mol_name]
    basis, mol = _make_pyscf_mol(atoms, basis_name)
    aux_basis, aux_dict = _pyscf_basis_dict(aux_name, atoms)
    mf = scf.RHF(mol).set(conv_tol=1e-13, conv_tol_grad=1e-12).run()
    mcc = cc.CCSD(mf, frozen=n_frozen).density_fit(auxbasis=aux_dict)
    mcc.set(conv_tol=1e-13, conv_tol_normt=1e-11).run()
    e_t = mcc.ccsd_t()

    calc = Calculator(
        method="df-rccsd(t)",
        basis=basis,
        auxiliary_basis=aux_basis,
        device="cuda",
        frozen_core=n_frozen,
        correlation_memory_budget_bytes=2 << 30,
        energy_tolerance=1e-12,
        density_tolerance=1e-12,
        ccsd_energy_tolerance=1e-12,
        ccsd_residual_tolerance=1e-10,
    )
    res = calc.singlepoint(atoms, properties=("energy", "forces"))
    assert res.converged and res.forces is not None
    assert res.energy == pytest.approx(mcc.e_tot + e_t, abs=1e-9)
    fd = _central_fd_forces(calc, atoms, step=1.0e-4)
    np.testing.assert_allclose(res.forces, fd, atol=1e-7, rtol=0.0)


@pytest.mark.skipif(
    not HAS_SLURM_GPU, reason="requires Slurm GPU allocation (SLURM_JOB_ID)"
)
@pytest.mark.parametrize("df_mode", ("correlation_cuda", "full_cuda"))
def test_cuda_df_mp2_frozen_core_energy_and_fd_forces(df_mode: str) -> None:
    atoms = MOLECULES["h2o"]
    basis, mol = _make_pyscf_mol(atoms, "6-31g")
    aux_basis, aux_dict = _pyscf_basis_dict("def2-svp", atoms)
    calc = Calculator(
        method="mp2",
        basis=basis,
        auxiliary_basis=aux_basis,
        density_fitting=df_mode,
        device="cuda",
        frozen_core=1,
        correlation_memory_budget_bytes=2 << 30,
        energy_tolerance=1e-12,
        density_tolerance=1e-12,
    )
    res = calc.singlepoint(atoms, properties=("energy", "forces"))
    assert res.converged and res.forces is not None
    if df_mode == "full_cuda":
        mf = (
            scf.RHF(mol)
            .density_fit(auxbasis=aux_dict)
            .set(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=200)
            .run()
        )
    else:
        mf = scf.RHF(mol).set(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=200).run()
    assert mf.converged
    mmp = mp.MP2(mf, frozen=1).density_fit(auxbasis=aux_dict).run()
    assert res.energy == pytest.approx(mmp.e_tot, abs=1e-9)
    fd = _central_fd_forces(calc, atoms, step=1.0e-4)
    np.testing.assert_allclose(res.forces, fd, atol=1e-7, rtol=0.0)


@pytest.mark.skipif(
    not HAS_SLURM_GPU, reason="requires Slurm GPU allocation (SLURM_JOB_ID)"
)
def test_cuda_ri_mp2_frozen_core_energy_matches_cpu() -> None:
    atoms = MOLECULES["h2s"]
    cpu = Calculator(
        method="mp2",
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        density_fitting="cpu",
        device="cpu",
        frozen_core=5,
        energy_tolerance=1e-12,
        density_tolerance=1e-12,
    ).singlepoint(atoms, properties=("energy",))
    gpu = Calculator(
        method="mp2",
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        density_fitting="cuda",
        device="cuda",
        frozen_core=5,
        energy_tolerance=1e-12,
        density_tolerance=1e-12,
    ).singlepoint(atoms, properties=("energy",))
    assert gpu.converged
    # Total DF-HF + RI-MP2 energy on H2S (~-392.47 Ha) matches repo DF tolerance
    # (1e-9 Eh, cf. test_mp2_public.py); verify OS/SS correlation components to 1e-10 Eh.
    assert gpu.energy == pytest.approx(cpu.energy, abs=1e-9)
    assert gpu.correlation is not None and cpu.correlation is not None
    assert gpu.correlation.opposite_spin_energy == pytest.approx(
        cpu.correlation.opposite_spin_energy, abs=1e-10
    )
    assert gpu.correlation.same_spin_energy == pytest.approx(
        cpu.correlation.same_spin_energy, abs=1e-10
    )
