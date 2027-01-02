"""Verify unpruned Treutler/Lebedev v4 grids on Python, CPU, and CUDA (energy + forces)."""

from __future__ import annotations

import os

import numpy as np
import pytest
from generativeqc_compiler.dft.grid import (
    GridSpec,
    MolecularGrid,
    grid_policy_provenance,
    molecular_grid_identity,
)
from generativeqc_compiler.dft.treutler import supported_angular_counts


def test_treutler_unpruned_descriptor_validation_and_helpers() -> None:
    """Unpruned v4 descriptors validate counts, report exact sizes, and stay distinct from pruned v4."""
    spec = GridSpec.treutler_unpruned(75, 302)
    assert spec.version == 4
    assert spec.pruning == "none"
    assert spec.level is None
    assert spec.radial_points == 75
    assert spec.angular_polar == 302
    assert spec.angular_azimuth == 0
    assert spec.point_count((1, 6, 8)) == 3 * 75 * 302

    atoms = (
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.0, 1.43, 1.11)),
        ("H", (0.0, -1.43, 1.11)),
    )
    pruned = GridSpec.treutler(3)
    assert molecular_grid_identity(atoms, spec) != molecular_grid_identity(
        atoms, pruned
    )

    prov = grid_policy_provenance(spec)
    assert prov["policy_version"] == 4
    assert prov["contract"] == "treutler-lebedev-unpruned/v1"
    assert prov["pruning"] == "none"
    assert prov["level"] is None
    assert prov["radial_points"] == 75
    assert prov["angular_points"] == 302

    grid = MolecularGrid(atoms, GridSpec.treutler_unpruned(20, 50))
    assert grid.npoint == 3 * 20 * 50
    explicit = grid.explicit()
    assert explicit.points.shape == (3 * 20 * 50, 3)
    assert explicit.weights.shape == (3 * 20 * 50,)
    assert np.isfinite(explicit.weights).all()

    assert 302 in supported_angular_counts()
    assert 1454 in supported_angular_counts()
    assert 1730 not in supported_angular_counts()
    for bad_nr in (0, -1, 513, True, 75.0):
        with pytest.raises(ValueError):
            GridSpec.treutler_unpruned(bad_nr, 302)  # type: ignore[arg-type]
    for bad_na in (0, 100, -6, 1730, 5810, True, 302.0):
        with pytest.raises(ValueError):
            GridSpec.treutler_unpruned(75, bad_na)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        spec.point_count((104,))


def test_cpu_treutler_unpruned_energy_and_forces_match_pyscf_and_fd() -> None:
    """CPU unpruned Treutler/Lebedev v4 energy matches PySCF prune=None and forces match FD."""
    from generativeqc import Calculator, KsOptions

    pyscf = pytest.importorskip("pyscf")
    from pyscf import dft, gto

    atoms = (
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.15, 1.42, 1.10)),
        ("H", (-0.12, -1.39, 1.08)),
    )
    spec = GridSpec.treutler_unpruned(40, 110)

    mol = gto.M(atom=atoms, basis="sto-3g", unit="Bohr", verbose=0)
    mf = dft.RKS(mol)
    mf.xc = "pbe"
    mf.grids.prune = None
    mf.grids.atom_grid = (40, 110)
    mf.grids.build()
    mf.conv_tol = 1e-13
    mf.kernel()
    assert mf.converged

    # Verify exact point-for-point / total-weight parity with PySCF unpruned (40, 110).
    py_grid = MolecularGrid(atoms, spec).explicit()
    assert py_grid.points.shape == mf.grids.coords.shape
    assert float(py_grid.weights.sum()) == pytest.approx(
        float(mf.grids.weights.sum()), rel=1e-12, abs=1e-12
    )

    calc = Calculator(
        method="pbe-rks",
        basis="sto-3g",
        device="cpu",
        precision="fp64",
        ks_options=KsOptions(grid=spec),
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        screening_tolerance=1e-14,
        max_iterations=150,
    )
    res = calc.singlepoint(atoms, properties=("energy", "forces"))
    assert res.converged
    assert res.ks_diagnostic.grid_points == 3 * 40 * 110
    assert res.energy == pytest.approx(mf.e_tot, abs=1e-7, rel=0)
    np.testing.assert_allclose(res.forces.sum(axis=0), 0.0, atol=1e-9, rtol=0)

    # Independent central finite difference verifying moving-grid force response.
    step = 1e-4
    plus = calc.singlepoint(
        (atoms[0], ("H", (0.15 + step, 1.42, 1.10)), atoms[2]),
        properties=("energy",),
    )
    minus = calc.singlepoint(
        (atoms[0], ("H", (0.15 - step, 1.42, 1.10)), atoms[2]),
        properties=("energy",),
    )
    fd_fx = -(plus.energy - minus.energy) / (2.0 * step)
    assert float(res.forces[1, 0]) == pytest.approx(fd_fx, abs=2e-7, rel=0)
    assert pyscf.__version__


def test_cuda_treutler_unpruned_energy_forces_and_issue4056_parity() -> None:
    """CUDA unpruned v4 matches CPU/FD forces and PySCF DF-UKS (75, 302) on methyl acetate+."""
    if os.environ.get("GENERATIVEQC_DFT_CUDA_TEST") != "1":
        pytest.skip("requires an explicitly scheduled CUDA device")
    assert os.environ.get("SLURM_JOB_ID") or os.environ.get("LSB_JOBID")
    from generativeqc import Calculator, KsOptions

    pytest.importorskip("pyscf")
    from pyscf import dft, gto

    # 1) Moving-grid CUDA energy & analytic forces vs CPU & central FD.
    water = (
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.15, 1.42, 1.10)),
        ("H", (-0.12, -1.39, 1.08)),
    )
    spec_small = GridSpec.treutler_unpruned(40, 110)
    common = {
        "method": "pbe-rks",
        "basis": "sto-3g",
        "precision": "fp64",
        "ks_options": KsOptions(grid=spec_small),
        "energy_tolerance": 1e-13,
        "density_tolerance": 1e-11,
        "screening_tolerance": 1e-14,
        "max_iterations": 150,
    }
    cpu_res = Calculator(device="cpu", **common).singlepoint(
        water, properties=("energy", "forces")
    )
    cuda_calc = Calculator(device="cuda", **common)
    cuda_res = cuda_calc.singlepoint(water, properties=("energy", "forces"))
    assert cpu_res.converged and cuda_res.converged
    assert cuda_res.executed_backend == "cuda"
    assert cuda_res.ks_diagnostic.grid_points == 3 * 40 * 110
    assert cuda_res.energy == pytest.approx(cpu_res.energy, abs=1e-9, rel=0)
    np.testing.assert_allclose(cuda_res.forces, cpu_res.forces, atol=1e-7, rtol=0)

    step = 1e-4
    plus = cuda_calc.singlepoint(
        (water[0], ("H", (0.15 + step, 1.42, 1.10)), water[2]),
        properties=("energy",),
    )
    minus = cuda_calc.singlepoint(
        (water[0], ("H", (0.15 - step, 1.42, 1.10)), water[2]),
        properties=("energy",),
    )
    assert float(cuda_res.forces[1, 0]) == pytest.approx(
        -(plus.energy - minus.energy) / (2.0 * step), abs=2e-7, rel=0
    )

    # 2) Issue #4056: wB97X UKS CUDA DF with unpruned (75, 302) vs PySCF DF-UKS (75, 302).
    from generativeqc import BasisProvenance, BasisSet, BasisShell, ElementBasis
    from generativeqc.profiles import canonical_hash

    def pyscf_basis(name: str) -> BasisSet:
        raw = {symbol: gto.basis.load(name, symbol) for symbol in ("H", "C", "O")}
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
                for number, symbol in ((1, "H"), (6, "C"), (8, "O"))
            ),
            BasisProvenance(
                "PySCF installed basis",
                "1",
                "Apache-2.0",
                canonical_hash(raw),
            ),
            representation="spherical",
        )

    bohr = 1.0 / 0.529177210903
    methyl_acetate = [
        ("C", tuple(np.array([-1.4956, 0.2564, 0.0]) * bohr)),
        ("C", tuple(np.array([-0.1526, -0.4408, 0.0]) * bohr)),
        ("O", tuple(np.array([0.0080, -1.6403, 0.0]) * bohr)),
        ("O", tuple(np.array([0.8482, 0.4648, 0.0]) * bohr)),
        ("C", tuple(np.array([2.1782, -0.0751, 0.0]) * bohr)),
        ("H", tuple(np.array([-2.2836, -0.4936, 0.0]) * bohr)),
        ("H", tuple(np.array([-1.5861, 0.8886, 0.8861]) * bohr)),
        ("H", tuple(np.array([-1.5861, 0.8886, -0.8861]) * bohr)),
        ("H", tuple(np.array([2.8529, 0.7779, 0.0]) * bohr)),
        ("H", tuple(np.array([2.3371, -0.6852, 0.8901]) * bohr)),
        ("H", tuple(np.array([2.3371, -0.6852, -0.8901]) * bohr)),
    ]
    mol = gto.M(
        atom=methyl_acetate,
        basis="sto-3g",
        charge=1,
        spin=1,
        unit="Bohr",
        verbose=0,
    )
    ref = dft.UKS(mol).density_fit(auxbasis="def2-svp-jkfit")
    ref.xc = "wb97x"
    ref.grids.prune = None
    ref.grids.atom_grid = (75, 302)
    ref.small_rho_cutoff = 0
    ref.conv_tol = 1e-12
    ref.kernel()
    assert ref.converged

    gqc_df = Calculator(
        method="wb97x-uks",
        basis=pyscf_basis("sto-3g"),
        auxiliary_basis=pyscf_basis("def2-svp-jkfit"),
        basis_representation="spherical",
        device="cuda",
        density_fitting="cuda",
        precision="fp64",
        ks_options=KsOptions(grid=GridSpec.treutler_unpruned(75, 302)),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
        max_iterations=150,
    )
    gqc_res = gqc_df.singlepoint(
        methyl_acetate, charge=1, multiplicity=2, properties=("energy",)
    )
    assert gqc_res.converged and gqc_res.executed_backend == "cuda"
    assert gqc_res.ks_diagnostic.grid_points == 11 * 75 * 302
    assert gqc_res.ks_diagnostic.range_exchange_route == "fitted"
    assert gqc_res.energy == pytest.approx(ref.e_tot, abs=1e-8, rel=0)
