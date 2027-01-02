"""Verify unified CUDA host-range RSH DF analytic forces across RKS/UKS, Cartesian/spherical, and f shells."""

from __future__ import annotations

import os

import numpy as np
import pytest


def _check_cuda_df_force_vs_fd(
    *,
    method: str,
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    charge: int,
    multiplicity: int,
    basis: object,
    auxiliary_basis: object,
    basis_representation: str,
    expected_route: str,
    grid_level: int = 2,
) -> None:
    """Assert CUDA DF analytic forces match independent central FD of total energy."""
    from generativeqc import Calculator, GridSpec, KsOptions

    calc = Calculator(
        method=method,
        basis=basis,
        auxiliary_basis=auxiliary_basis,
        basis_representation=basis_representation,
        device="cuda",
        density_fitting="cuda",
        precision="fp64",
        ks_options=KsOptions(grid=GridSpec.treutler(grid_level)),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
        max_iterations=150,
    )
    assert "forces" in calc.capabilities.supported_properties
    plan = calc.estimate_resources(
        [atoms],
        charges=[charge],
        multiplicities=[multiplicity],
        properties=("energy", "forces"),
    ).require_feasible()
    assert plan.peak_bytes["device"] > 0

    res = calc.singlepoint(
        atoms,
        charge=charge,
        multiplicity=multiplicity,
        properties=("energy", "forces"),
    )
    assert res.converged and res.executed_backend == "cuda"
    assert res.forces is not None and np.isfinite(res.forces).all()
    if expected_route:
        assert res.ks_diagnostic.range_exchange_route == expected_route
    np.testing.assert_allclose(res.forces.sum(axis=0), 0.0, atol=5e-8, rtol=0)

    # Independent central finite difference on atom 1, z coordinate.
    step = 1e-4
    sym, (x, y, z) = atoms[1]
    plus = calc.singlepoint(
        (atoms[0], (sym, (x, y, z + step)), *atoms[2:]),
        charge=charge,
        multiplicity=multiplicity,
        properties=("energy",),
    )
    minus = calc.singlepoint(
        (atoms[0], (sym, (x, y, z - step)), *atoms[2:]),
        charge=charge,
        multiplicity=multiplicity,
        properties=("energy",),
    )
    assert plus.converged and minus.converged
    fd_fz = -(plus.energy - minus.energy) / (2.0 * step)
    assert float(res.forces[1, 2]) == pytest.approx(fd_fz, abs=2e-6, rel=0)


@pytest.mark.parametrize(
    ("method", "charge", "multiplicity", "representation", "lr_env", "expected_route"),
    (
        ("wb97x-uks", 1, 2, "spherical", "df", "fitted"),
        ("wb97x-uks", 1, 2, "spherical", "direct", "exact"),
        ("wb97x-rks", 0, 1, "cartesian", "df", "fitted"),
        ("cam-b3lyp-rks", 0, 1, "cartesian", "df", "fitted"),
        ("cam-b3lyp-uks", 1, 2, "spherical", "df", "fitted"),
    ),
)
def test_cuda_host_range_df_forces_match_fd_across_methods_and_routes(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    charge: int,
    multiplicity: int,
    representation: str,
    lr_env: str,
    expected_route: str,
) -> None:
    """CUDA host-range DF forces cover RKS/UKS, Cartesian/spherical, and fitted/exact LR."""
    if os.environ.get("GENERATIVEQC_DFT_CUDA_TEST") != "1":
        pytest.skip("requires an explicitly scheduled CUDA device")
    assert os.environ.get("SLURM_JOB_ID") or os.environ.get("LSB_JOBID")
    monkeypatch.setenv("GENERATIVEQC_DF_RANGE_EXCHANGE", lr_env)
    atoms = (
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.14, -0.22, 1.81)),
        ("H", (1.63, 0.29, -0.54)),
    )
    _check_cuda_df_force_vs_fd(
        method=method,
        atoms=atoms,
        charge=charge,
        multiplicity=multiplicity,
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        basis_representation=representation,
        expected_route=expected_route,
    )


def test_cuda_host_range_df_forces_admit_f_orbital_and_g_auxiliary() -> None:
    """CUDA host-range DF forces admit orbital shells through f (l=3) with auxiliary through g (l=4)."""
    if os.environ.get("GENERATIVEQC_DFT_CUDA_TEST") != "1":
        pytest.skip("requires an explicitly scheduled CUDA device")
    assert os.environ.get("SLURM_JOB_ID") or os.environ.get("LSB_JOBID")
    from generativeqc import BasisProvenance, BasisSet, BasisShell, ElementBasis
    from generativeqc.profiles import canonical_hash

    pyscf = pytest.importorskip("pyscf")
    from pyscf import gto

    def load_basis(name: str, extra_f_on_o: bool = False) -> BasisSet:
        raw = {sym: gto.basis.load(name, sym) for sym in ("H", "O")}
        elements = []
        for z, sym in ((1, "H"), (8, "O")):
            shells = [
                BasisShell(
                    sh[0],
                    tuple(str(r[0]) for r in sh[1:]),
                    tuple(
                        tuple(str(v) for v in col)
                        for col in list(zip(*sh[1:], strict=True))[1:]
                    ),
                )
                for sh in raw[sym]
            ]
            if extra_f_on_o and z == 8:
                shells.append(BasisShell(3, ("1.4",), (("1.0",),)))
            elements.append(ElementBasis(z, tuple(shells)))
        return BasisSet(
            f"{name}{'+f' if extra_f_on_o else ''}",
            tuple(elements),
            BasisProvenance(
                "PySCF installed basis",
                pyscf.__version__,
                "Apache-2.0",
                canonical_hash((raw, extra_f_on_o)),
            ),
            representation="spherical",
        )

    orbital_f = load_basis("sto-3g", extra_f_on_o=True)
    auxiliary_g = load_basis("def2-universal-jkfit")
    assert max(s.angular_momentum for s in orbital_f.by_element[8].shells) == 3
    assert max(s.angular_momentum for s in auxiliary_g.by_element[8].shells) == 4
    atoms = (
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.14, -0.22, 1.81)),
        ("H", (1.63, 0.29, -0.54)),
    )
    _check_cuda_df_force_vs_fd(
        method="wb97x-uks",
        atoms=atoms,
        charge=1,
        multiplicity=2,
        basis=orbital_f,
        auxiliary_basis=auxiliary_g,
        basis_representation="spherical",
        expected_route="fitted",
    )
