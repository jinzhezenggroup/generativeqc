"""Regression coverage for streamed open-shell CUDA DF derivatives and capacity (#3620)."""

from __future__ import annotations

import hashlib
import os

import pytest
from generativeqc import Calculator
from generativeqc.basis import BasisProvenance, BasisSet, BasisShell, ElementBasis

pytestmark = pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1",
    reason="requires an explicitly Slurm-allocated GPU",
)

ANGSTROM_TO_BOHR = 1.0 / 0.529177210903
CH2O_ATOMS = (
    (
        "C",
        (0.000 * ANGSTROM_TO_BOHR, 0.000 * ANGSTROM_TO_BOHR, -0.530 * ANGSTROM_TO_BOHR),
    ),
    (
        "O",
        (0.000 * ANGSTROM_TO_BOHR, 0.020 * ANGSTROM_TO_BOHR, 0.680 * ANGSTROM_TO_BOHR),
    ),
    (
        "H",
        (
            0.940 * ANGSTROM_TO_BOHR,
            -0.015 * ANGSTROM_TO_BOHR,
            -1.110 * ANGSTROM_TO_BOHR,
        ),
    ),
    (
        "H",
        (
            -0.930 * ANGSTROM_TO_BOHR,
            0.030 * ANGSTROM_TO_BOHR,
            -1.130 * ANGSTROM_TO_BOHR,
        ),
    ),
)
_Z = {"H": 1, "C": 6, "O": 8}


def _pyscf_basis(name: str) -> BasisSet:
    pyscf_gto = pytest.importorskip("pyscf.gto")
    elements = []
    for symbol in ("C", "O", "H"):
        shells = []
        for idx, entry in enumerate(pyscf_gto.basis.load(name, symbol)):
            angular = int(entry[0])
            exponents = tuple(str(row[0]) for row in entry[1:])
            n_contractions = len(entry[1]) - 1
            coefficients = tuple(
                tuple(str(row[1 + col]) for row in entry[1:])
                for col in range(n_contractions)
            )
            shells.append(
                BasisShell(
                    angular_momentum=angular,
                    exponents=exponents,
                    coefficients=coefficients,
                    source_group=idx,
                )
            )
        elements.append(ElementBasis(atomic_number=_Z[symbol], shells=tuple(shells)))
    return BasisSet(
        name=name,
        elements=tuple(elements),
        provenance=BasisProvenance(
            source="pyscf",
            version="test",
            license="Apache-2.0",
            checksum=hashlib.sha256(name.encode()).hexdigest(),
        ),
        representation="spherical",
    )


def test_ump2_full_cuda_streamed_df_gradient_matches_fd() -> None:
    """Streamed CUDA DF-UMP2 nuclear derivatives must match central finite differences."""
    calc = Calculator(
        method="ump2",
        basis=_pyscf_basis("cc-pvdz"),
        auxiliary_basis=_pyscf_basis("cc-pvdz-jkfit"),
        density_fitting="full_cuda",
        device="cuda",
        correlation_memory_budget_bytes=24 << 30,
        max_iterations=150,
    )
    ref = calc.singlepoint(
        CH2O_ATOMS, charge=1, multiplicity=2, properties=("energy", "forces")
    )
    step = 1.0e-4
    for atom_index, axis in ((0, 2), (1, 1)):
        energies = []
        for sign in (1.0, -1.0):
            displaced = tuple(
                (
                    symbol,
                    tuple(
                        coord + (sign * step if i == atom_index and j == axis else 0.0)
                        for j, coord in enumerate(xyz)
                    ),
                )
                for i, (symbol, xyz) in enumerate(CH2O_ATOMS)
            )
            energies.append(
                calc.singlepoint(
                    displaced, charge=1, multiplicity=2, properties=("energy",)
                ).energy
            )
        fd_force = -(energies[0] - energies[1]) / (2.0 * step)
        assert abs(ref.forces[atom_index, axis] - fd_force) < 1.0e-6


def test_ump2_aug_cc_pvtz_full_cuda_forces_fit_within_24_gib_budget() -> None:
    """CH2O+ UMP2/aug-cc-pVTZ full_cuda E+F must not exceed the 24 GiB budget."""
    calc = Calculator(
        method="ump2",
        basis=_pyscf_basis("aug-cc-pvtz"),
        auxiliary_basis=_pyscf_basis("aug-cc-pvtz-jkfit"),
        density_fitting="full_cuda",
        device="cuda",
        correlation_memory_budget_bytes=24 << 30,
        max_iterations=150,
    )
    result = calc.singlepoint(
        CH2O_ATOMS, charge=1, multiplicity=2, properties=("energy", "forces")
    )
    assert result.converged
    assert result.forces is not None
    assert result.forces.shape == (4, 3)
