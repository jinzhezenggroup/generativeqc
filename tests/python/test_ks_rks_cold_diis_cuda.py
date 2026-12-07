"""Opt-in CUDA qualification for strict-FP64 RKS orthonormal DIIS and cold-seed skip."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest

BOHR_ANGSTROM = 0.529177210903

# Closed-shell C6H8O geometry (Angstrom) whose unrelaxed native cold guess sits
# ~3.1 Eh above the ground state and previously trapped AO-basis Pulay DIIS in a
# +0.16 Eh higher-energy stationary state.
C6H8O_ANGSTROM = (
    ("C", (1.9915529374319063, 0.23419056518725306, -0.13683045219142057)),
    ("C", (0.4868738703441729, 0.2864243849810347, -0.22726131526328114)),
    ("O", (0.047156861259202716, 1.1704838757570917, -1.2344644677095118)),
    ("C", (-1.74834966770754, 0.45211782482330626, 0.8121930534565915)),
    ("C", (-1.7411278231205052, -0.6440299628663637, -0.28485175477540947)),
    ("C", (-0.3058297819455221, -0.9177820180501455, 0.0814066470478314)),
    ("C", (-0.3164114523597399, 0.35569604688632817, 1.0520543251013024)),
    ("H", (2.403943285123216, 1.2273551936430473, 0.06618638836298839)),
    ("H", (2.315311710252751, -0.44946602337360614, 0.6549554807850679)),
    ("H", (2.397997463590019, -0.11644791658698916, -1.0899625526921917)),
    ("H", (-0.6823033799649221, 1.6763208876433802, -0.8698224759423157)),
    ("H", (-2.477978638414924, -1.3648855576641632, 0.09251484286377065)),
    ("H", (-1.9829987101689572, -0.4131391009211512, -1.3260297499734217)),
    ("H", (0.11342222917209385, -1.8817548340048644, 0.3709060649761352)),
    ("H", (0.12833226394759467, 0.5522592461787426, 2.0291157625075185)),
)


def _spherical_pyscf_basis(pyscf_mod: Any, name: str, pyscf_name: str) -> Any:
    from generativeqc import BasisProvenance, BasisSet, BasisShell, ElementBasis
    from generativeqc.profiles import canonical_hash
    from pyscf import gto

    elements = ((1, "H"), (6, "C"), (8, "O"))
    raw = {symbol: gto.basis.load(pyscf_name, symbol) for _, symbol in elements}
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
            for number, symbol in elements
        ),
        BasisProvenance(
            "PySCF installed basis",
            str(pyscf_mod.__version__),
            "Apache-2.0",
            canonical_hash(raw),
        ),
        representation="spherical",
    )


def _pyscf_df_wb97x_reference(
    atoms_bohr: tuple[tuple[str, tuple[float, float, float]], ...],
) -> tuple[float, np.ndarray]:
    from pyscf import dft, gto

    mol = gto.M(
        atom=[(s, xyz) for s, xyz in atoms_bohr],
        basis="6-31g*",
        unit="Bohr",
        cart=False,
        charge=0,
        spin=0,
        verbose=0,
    )
    mf = dft.RKS(mol, xc="wb97x").density_fit(auxbasis="def2-universal-jkfit")
    mf.grids.level = 3
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 100
    energy = float(mf.kernel())
    assert mf.converged
    grad_scanner = mf.nuc_grad_method()
    grad_scanner.grid_response = True
    grad = np.asarray(grad_scanner.kernel(), dtype=np.float64)
    return energy, -grad


def test_rks_cold_start_converges_to_ground_state_against_pyscf() -> None:
    """Native cold-start strict-FP64 RKS must reach the ground state, not an excited root."""
    if os.environ.get("GENERATIVEQC_RKS_COLD_DIIS_CUDA_TEST") != "1":
        pytest.skip("opt-in CUDA RKS cold-start orthonormal DIIS gate")

    pyscf = pytest.importorskip("pyscf")
    from generativeqc import GridSpec, KsOptions, PrecisionCalculator

    orbital = _spherical_pyscf_basis(pyscf, "6-31G(d)", "6-31g*")
    auxiliary = _spherical_pyscf_basis(
        pyscf, "def2-universal-JKFIT", "def2-universal-jkfit"
    )
    atoms_bohr = tuple(
        (sym, tuple(coord / BOHR_ANGSTROM for coord in xyz))
        for sym, xyz in C6H8O_ANGSTROM
    )
    moved_bohr = tuple(
        (sym, (xyz[0] + (0.02 if i == 0 else 0.0), xyz[1], xyz[2]))
        for i, (sym, xyz) in enumerate(atoms_bohr)
    )

    calc = PrecisionCalculator(
        method="wb97x-rks",
        device="cuda",
        basis=orbital,
        auxiliary_basis=auxiliary,
        basis_representation="spherical",
        density_fitting="cuda",
        ks_options=KsOptions(grid=GridSpec.treutler(3)),
    )
    for atoms in (atoms_bohr, moved_bohr):
        ref_energy, ref_forces = _pyscf_df_wb97x_reference(atoms)
        res = calc.singlepoint(
            atoms, charge=0, multiplicity=1, properties=("energy", "forces")
        )
        assert res.converged
        assert abs(float(res.energy) - ref_energy) <= 4e-8
        np.testing.assert_allclose(
            np.asarray(res.forces), ref_forces, atol=5e-5, rtol=0.0
        )
