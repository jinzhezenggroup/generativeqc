"""Regression coverage for open-shell frozen-core UMP2, DF-UCCSD(T), and CBS (#3620)."""

from __future__ import annotations

import hashlib
import os

import pytest
from generativeqc import Calculator, CBSBasis, CCSDTCBSCalculator
from generativeqc.basis import BasisProvenance, BasisSet, BasisShell, ElementBasis

ANGSTROM_TO_BOHR = 1.0 / 0.529177210903
OH_ATOMS = (
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 1.83)),
)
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


def _displace(
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    atom_index: int,
    axis: int,
    delta: float,
) -> list[tuple[str, tuple[float, float, float]]]:
    moved = [list(pos) for _, pos in atoms]
    moved[atom_index][axis] += delta
    return [(sym, tuple(pos)) for (sym, _), pos in zip(atoms, moved, strict=True)]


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


def test_cpu_exact_ump2_frozen_core_energy_and_fd_forces() -> None:
    """CPU exact UMP2 frozen-core analytic forces match central finite differences."""
    calc_fc = Calculator(
        method="ump2",
        basis="sto-3g",
        device="cpu",
        ccsd_frozen_core=1,
        initial_guess=None,
    )
    calc_ae = Calculator(
        method="ump2",
        basis="sto-3g",
        device="cpu",
        ccsd_frozen_core=0,
        initial_guess=None,
    )
    res_fc = calc_fc.singlepoint(
        OH_ATOMS, properties=("energy", "forces"), charge=0, multiplicity=2
    )
    res_ae = calc_ae.singlepoint(
        OH_ATOMS, properties=("energy",), charge=0, multiplicity=2
    )
    assert res_fc.converged and res_fc.forces is not None
    assert abs(res_fc.energy - res_ae.energy) > 1e-6

    model_ae = calc_ae.resolved_model(OH_ATOMS, charge=0, multiplicity=2)
    model_fc = calc_fc.resolved_model(OH_ATOMS, charge=0, multiplicity=2)
    assert model_ae.identity != model_fc.identity
    assert "frozen_core" not in model_ae.to_dict()
    assert model_fc.to_dict()["frozen_core"] == 1
    assert type(model_fc).from_dict(model_fc.to_dict()) == model_fc

    step = 1e-4
    ep = calc_fc.singlepoint(
        _displace(OH_ATOMS, 1, 2, step),
        properties=("energy",),
        charge=0,
        multiplicity=2,
    ).energy
    em = calc_fc.singlepoint(
        _displace(OH_ATOMS, 1, 2, -step),
        properties=("energy",),
        charge=0,
        multiplicity=2,
    ).energy
    fd_force = -(ep - em) / (2.0 * step)
    assert abs(float(res_fc.forces[1, 2]) - fd_force) < 1e-6


@pytest.mark.parametrize("method", ("uccsd", "uccsd(t)"))
def test_cpu_df_uccsd_frozen_core_energy_and_fd_forces(method: str) -> None:
    """CPU DF-UCCSD and DF-UCCSD(T) frozen-core analytic forces match central FD."""
    calc_fc = Calculator(
        method=method,
        basis="sto-3g",
        auxiliary_basis="sto-3g",
        density_fitting="cpu_reference",
        device="cpu",
        ccsd_frozen_core=1,
        initial_guess=None,
    )
    res_fc = calc_fc.singlepoint(
        OH_ATOMS, properties=("energy", "forces"), charge=0, multiplicity=2
    )
    assert res_fc.converged and res_fc.forces is not None
    calc_ae = Calculator(
        method=method,
        basis="sto-3g",
        auxiliary_basis="sto-3g",
        density_fitting="cpu_reference",
        device="cpu",
        ccsd_frozen_core=0,
        initial_guess=None,
    )
    assert (
        calc_fc.resolved_model(OH_ATOMS, charge=0, multiplicity=2).identity
        != calc_ae.resolved_model(OH_ATOMS, charge=0, multiplicity=2).identity
    )

    step = 1e-4
    ep = calc_fc.singlepoint(
        _displace(OH_ATOMS, 1, 2, step),
        properties=("energy",),
        charge=0,
        multiplicity=2,
    ).energy
    em = calc_fc.singlepoint(
        _displace(OH_ATOMS, 1, 2, -step),
        properties=("energy",),
        charge=0,
        multiplicity=2,
    ).energy
    fd_force = -(ep - em) / (2.0 * step)
    assert abs(float(res_fc.forces[1, 2]) - fd_force) < 1e-6


def test_cpu_open_shell_cbs_frozen_core_metadata_and_fd_forces() -> None:
    """Open-shell CCSDTCBSCalculator propagates frozen_core and matches central FD."""
    cbs = CCSDTCBSCalculator(
        mp2_bases=(CBSBasis("sto-3g", 2), CBSBasis("6-31g", 3)),
        auxiliary_bases=("sto-3g", "6-31g"),
        hf_reference="exact",
        device="cpu",
        calculator_options={"ccsd_frozen_core": 1, "initial_guess": None},
    )
    res = cbs.singlepoint(
        OH_ATOMS, properties=("energy", "forces"), charge=0, multiplicity=2
    )
    assert res.forces is not None
    assert res.basis_metadata["frozen_core"] == 1

    step = 1e-4
    ep = cbs.singlepoint(
        _displace(OH_ATOMS, 1, 2, step),
        properties=("energy",),
        charge=0,
        multiplicity=2,
    ).energy
    em = cbs.singlepoint(
        _displace(OH_ATOMS, 1, 2, -step),
        properties=("energy",),
        charge=0,
        multiplicity=2,
    ).energy
    fd_force = -(ep - em) / (2.0 * step)
    assert abs(float(res.forces[1, 2]) - fd_force) < 1e-6


def test_open_shell_frozen_core_validation_rejections() -> None:
    """Invalid or unsupported frozen-core requests fail closed."""
    for bad_value in (-1, True, 2**32):
        with pytest.raises(ValueError, match="ccsd_frozen_core"):
            Calculator(
                method="ump2", basis="sto-3g", device="cpu", ccsd_frozen_core=bad_value
            )
        with pytest.raises(ValueError, match="ccsd_frozen_core"):
            Calculator(
                method="uccsd(t)",
                basis="sto-3g",
                auxiliary_basis="sto-3g",
                density_fitting="cpu_reference",
                device="cpu",
                ccsd_frozen_core=bad_value,
            )
        with pytest.raises(ValueError, match="ccsd_frozen_core"):
            CCSDTCBSCalculator(
                mp2_bases=(CBSBasis("sto-3g", 2), CBSBasis("6-31g", 3)),
                auxiliary_bases=("sto-3g", "6-31g"),
                hf_reference="exact",
                device="cpu",
                calculator_options={"ccsd_frozen_core": bad_value},
            )
    with pytest.raises(NotImplementedError, match="non-DF unrestricted CC frozen-core"):
        Calculator(
            method="uccsd(t)",
            basis="sto-3g",
            device="cpu",
            ccsd_frozen_core=1,
            initial_guess=None,
        ).singlepoint(OH_ATOMS, properties=("energy",), charge=0, multiplicity=2)
    with pytest.raises(Exception, match="frozen-core"):
        Calculator(
            method="uccsd(t)",
            basis="sto-3g",
            auxiliary_basis="sto-3g",
            density_fitting="cpu_reference",
            device="cpu",
            ccsd_frozen_core=5,
            initial_guess=None,
        ).singlepoint(OH_ATOMS, properties=("energy",), charge=0, multiplicity=2)


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1",
    reason="requires an explicitly Slurm-allocated GPU",
)
def test_cuda_ch2o_cation_frozen_core_matches_pyscf_and_fd() -> None:
    """CH2O+ frozen_core=2 CUDA full_cuda UMP2, UCCSD(T), and CBS match PySCF and FD."""
    pyscf_gto = pytest.importorskip("pyscf.gto")
    pyscf_scf = pytest.importorskip("pyscf.scf")
    pyscf_mp = pytest.importorskip("pyscf.mp")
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
    mp2_ref = float(pyscf_mp.UMP2(mf, frozen=2).kernel()[0] + mf.e_tot)
    mycc = pyscf_cc.UCCSD(mf, frozen=2)
    mycc.conv_tol = 1e-11
    mycc.conv_tol_normt = 1e-10
    mycc.kernel()
    ccsdt_ref = float(mycc.e_tot + mycc.ccsd_t())

    b_dz = _pyscf_basis("cc-pvdz")
    a_dz = _pyscf_basis("cc-pvdz-jkfit")
    b_tz = _pyscf_basis("cc-pvtz")
    a_tz = _pyscf_basis("cc-pvtz-jkfit")
    budget = 24 * 1024**3
    step = 1e-4

    for method, ref_e in (("ump2", mp2_ref), ("uccsd(t)", ccsdt_ref)):
        calc = Calculator(
            method=method,
            basis=b_dz,
            auxiliary_basis=a_dz,
            density_fitting="full_cuda",
            device="cuda",
            ccsd_frozen_core=2,
            correlation_memory_budget_bytes=budget,
        )
        res = calc.singlepoint(
            CH2O_ATOMS, properties=("energy", "forces"), charge=1, multiplicity=2
        )
        assert abs(res.energy - ref_e) < 1e-7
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
        assert abs(float(res.forces[1, 2]) - (-(ep - em) / (2.0 * step))) < 1e-6

    cbs = CCSDTCBSCalculator(
        mp2_bases=(CBSBasis(b_dz, 2), CBSBasis(b_tz, 3)),
        auxiliary_bases=(a_dz, a_tz),
        hf_reference="df",
        device="cuda",
        calculator_options={
            "correlation_memory_budget_bytes": budget,
            "ccsd_frozen_core": 2,
        },
    )
    r_cbs = cbs.singlepoint(
        CH2O_ATOMS, properties=("energy", "forces"), charge=1, multiplicity=2
    )
    assert r_cbs.basis_metadata["frozen_core"] == 2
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
    assert abs(float(r_cbs.forces[1, 2]) - (-(ep - em) / (2.0 * step))) < 1e-6
