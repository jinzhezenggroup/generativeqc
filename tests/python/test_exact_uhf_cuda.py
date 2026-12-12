"""Regression coverage for exact (non-DF) CUDA unrestricted SCF, UMP2, and UCCSD (#3622)."""

from __future__ import annotations

import os

import pytest
from generativeqc import Calculator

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
OH_ATOMS = (
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 0.97 * ANGSTROM_TO_BOHR)),
)


@pytest.mark.parametrize(
    ("atoms", "charge", "multiplicity", "method", "basis"),
    (
        (CH2O_ATOMS, 1, 2, "uhf", "sto-3g"),
        (CH2O_ATOMS, 1, 2, "ump2", "sto-3g"),
        (CH2O_ATOMS, 1, 2, "uccsd", "sto-3g"),
        (CH2O_ATOMS, 1, 2, "uhf", "cc-pvdz"),
        (OH_ATOMS, 0, 2, "ump2", "cc-pvdz"),
    ),
)
def test_exact_cuda_unrestricted_matches_cpu_reference(
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    charge: int,
    multiplicity: int,
    method: str,
    basis: str,
) -> None:
    """Exact (density_fitting='none') CUDA UHF/UMP2/UCCSD must finish cleanly and match CPU."""
    options = {
        "method": method,
        "basis": basis,
        "density_fitting": "none",
        "correlation_memory_budget_bytes": 24 << 30,
        "max_iterations": 150,
    }
    cuda_result = Calculator(device="cuda", **options).singlepoint(
        atoms, charge=charge, multiplicity=multiplicity, properties=("energy",)
    )
    cpu_result = Calculator(device="cpu", **options).singlepoint(
        atoms, charge=charge, multiplicity=multiplicity, properties=("energy",)
    )
    assert cuda_result.converged and cpu_result.converged
    assert abs(cuda_result.energy - cpu_result.energy) < 1.0e-8
