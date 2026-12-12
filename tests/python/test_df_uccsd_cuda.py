"""Regression coverage for device-resident CUDA DF-UCCSD / DF-UCCSD(T) and CBS (#3620)."""

from __future__ import annotations

import hashlib
import os

import numpy as np
import pytest
from generativeqc import Calculator, CBSBasis, CCSDTCBSCalculator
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
OH_ATOMS = (
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 1.83)),
)
_Z = {"H": 1, "C": 6, "O": 8}
BUDGET_24G = 24 * 1024**3


def _pyscf_basis(name: str, symbols: tuple[str, ...] = ("C", "O", "H")) -> BasisSet:
    pyscf_gto = pytest.importorskip("pyscf.gto")
    elements = []
    for symbol in symbols:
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


def _displace(
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    atom_index: int,
    axis: int,
    delta: float,
) -> list[tuple[str, tuple[float, float, float]]]:
    moved = [list(pos) for _, pos in atoms]
    moved[atom_index][axis] += delta
    return [(sym, tuple(pos)) for (sym, _), pos in zip(atoms, moved, strict=True)]


def test_ch2o_cation_full_cuda_df_uccsd_and_triples_match_pyscf_and_fd() -> None:
    """CH2O+/cc-pVDZ full_cuda DF-UCCSD and DF-UCCSD(T) match PySCF and central FD."""
    pyscf_gto = pytest.importorskip("pyscf.gto")
    pyscf_scf = pytest.importorskip("pyscf.scf")
    pyscf_cc = pytest.importorskip("pyscf.cc")

    mol = pyscf_gto.M(
        atom=[
            (sym, tuple(coord / ANGSTROM_TO_BOHR for coord in pos))
            for sym, pos in CH2O_ATOMS
        ],
        basis="cc-pvdz",
        charge=1,
        spin=1,
        unit="Angstrom",
        verbose=0,
    )
    mf = pyscf_scf.UHF(mol).density_fit(auxbasis="cc-pvdz-jkfit")
    mf.conv_tol = 1e-13
    mf.kernel()
    mycc = pyscf_cc.UCCSD(mf)
    mycc.conv_tol = 1e-11
    mycc.conv_tol_normt = 1e-10
    mycc.kernel()
    et_ref = float(mycc.ccsd_t())

    basis = _pyscf_basis("cc-pvdz")
    aux = _pyscf_basis("cc-pvdz-jkfit")
    step = 1e-4

    for method, ref_energy, expect_triples in (
        ("uccsd", float(mycc.e_tot), False),
        ("uccsd(t)", float(mycc.e_tot) + et_ref, True),
    ):
        calc = Calculator(
            method=method,
            basis=basis,
            auxiliary_basis=aux,
            density_fitting="full_cuda",
            device="cuda",
            correlation_memory_budget_bytes=BUDGET_24G,
        )
        res = calc.singlepoint(
            CH2O_ATOMS, properties=("energy", "forces"), charge=1, multiplicity=2
        )
        assert res.converged and res.forces is not None and res.correlation is not None
        assert res.correlation.mo_host_staging is False
        assert res.correlation.force_provenance_flags == 0x7
        assert abs(res.energy - ref_energy) < 1e-7
        if expect_triples:
            # Spin-blocked occupied triples (455 for CH2O+) rather than 33.8M singleton tiles.
            assert 0 < res.correlation.ccsd_t_virtual_triples < 1000
        ep = calc.singlepoint(
            _displace(CH2O_ATOMS, 1, 2, step),
            properties=("energy",),
            charge=1,
            multiplicity=2,
        ).energy
        em = calc.singlepoint(
            _displace(CH2O_ATOMS, 1, 2, -step),
            properties=("energy",),
            charge=1,
            multiplicity=2,
        ).energy
        fd_force = -(ep - em) / (2.0 * step)
        assert abs(float(res.forces[1, 2]) - fd_force) < 1e-6


def test_oh_correlation_cuda_df_uccsdt_matches_cpu_and_fd() -> None:
    """Exact-UHF + DF-correlation CUDA DF-UCCSD(T) matches CPU and central FD."""
    basis = _pyscf_basis("cc-pvdz", ("O", "H"))
    aux = _pyscf_basis("cc-pvdz-jkfit", ("O", "H"))

    calc_cuda = Calculator(
        method="uccsd(t)",
        basis=basis,
        auxiliary_basis=aux,
        density_fitting="correlation_cuda",
        device="cuda",
        correlation_memory_budget_bytes=BUDGET_24G,
    )
    calc_cpu = Calculator(
        method="uccsd(t)",
        basis=basis,
        auxiliary_basis=aux,
        density_fitting="cpu_reference",
        device="cpu",
        correlation_memory_budget_bytes=BUDGET_24G,
    )
    r_cuda = calc_cuda.singlepoint(
        OH_ATOMS, properties=("energy", "forces"), charge=0, multiplicity=2
    )
    r_cpu = calc_cpu.singlepoint(
        OH_ATOMS, properties=("energy", "forces"), charge=0, multiplicity=2
    )
    assert abs(r_cuda.energy - r_cpu.energy) < 1e-10
    np.testing.assert_allclose(r_cuda.forces, r_cpu.forces, atol=1e-9, rtol=0.0)

    step = 1e-4
    ep = calc_cuda.singlepoint(
        _displace(OH_ATOMS, 1, 2, step),
        properties=("energy",),
        charge=0,
        multiplicity=2,
    ).energy
    em = calc_cuda.singlepoint(
        _displace(OH_ATOMS, 1, 2, -step),
        properties=("energy",),
        charge=0,
        multiplicity=2,
    ).energy
    fd_force = -(ep - em) / (2.0 * step)
    assert abs(float(r_cuda.forces[1, 2]) - fd_force) < 1e-6


def test_ch2o_cation_df_cbs_dz_tz_forces_match_fd() -> None:
    """Open-shell CCSDTCBSCalculator (cc-pVDZ/cc-pVTZ with f-shells, hf_reference='df') matches FD."""
    b_dz = _pyscf_basis("cc-pvdz")
    a_dz = _pyscf_basis("cc-pvdz-jkfit")
    b_tz = _pyscf_basis("cc-pvtz")
    a_tz = _pyscf_basis("cc-pvtz-jkfit")

    cbs = CCSDTCBSCalculator(
        mp2_bases=(CBSBasis(b_dz, 2), CBSBasis(b_tz, 3)),
        auxiliary_bases=(a_dz, a_tz),
        hf_reference="df",
        device="cuda",
        calculator_options={"correlation_memory_budget_bytes": BUDGET_24G},
    )
    res = cbs.singlepoint(
        CH2O_ATOMS, properties=("energy", "forces"), charge=1, multiplicity=2
    )
    assert res.forces is not None
    assert np.all(np.isfinite(res.forces))

    step = 1e-4
    ep = cbs.singlepoint(
        _displace(CH2O_ATOMS, 1, 2, step),
        properties=("energy",),
        charge=1,
        multiplicity=2,
    ).energy
    em = cbs.singlepoint(
        _displace(CH2O_ATOMS, 1, 2, -step),
        properties=("energy",),
        charge=1,
        multiplicity=2,
    ).energy
    fd_force = -(ep - em) / (2.0 * step)
    assert abs(float(res.forces[1, 2]) - fd_force) < 1e-6
