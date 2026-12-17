"""Opt-in CUDA qualification for the closed-shell frontier stability probe (#3606)."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest

BOHR_ANGSTROM = 0.529177210903

# Transition1x C3H3NO3/rxn6966 configuration 201 (Angstrom). Cold strict-FP64
# CUDA wB97X/6-31G(d) at Treutler level 5 converged to an aufbau internal
# saddle 0.1098 Eh above the ground state; its HOMO->LUMO rotation is downhill.
RXN6966_201_ANGSTROM = (
    ("C", (-1.7844966128958606, 0.23718757683963582, 0.08393944333324052)),
    ("C", (-0.340047611922868, 0.04861746858209246, 0.421420466430537)),
    ("N", (0.1113689893098506, -1.4017809706320394, 0.12872278300345602)),
    ("O", (1.2089944668510368, -1.5947452532702346, 0.5611023107815846)),
    ("C", (3.1092989135475633, 0.4268938938622711, -0.1313450384592406)),
    ("O", (3.686021229147341, 0.6156897790394771, 0.8272932764551164)),
    ("O", (0.4336923439859676, 0.8571355861359877, 0.8379491274097202)),
    ("H", (-1.9117582971448344, 0.1649363958072998, -1.0025314497917055)),
    ("H", (-2.3780494309206315, -0.5696650799860805, 0.5257339665051781)),
    ("H", (-2.134770089582738, 1.2088443673315803, 0.4327682779778518)),
)
ELEMENTS = ((1, "H"), (6, "C"), (7, "N"), (8, "O"))


def _spherical_pyscf_basis(pyscf_mod: Any, name: str, pyscf_name: str) -> Any:
    from generativeqc import BasisProvenance, BasisSet, BasisShell, ElementBasis
    from generativeqc.profiles import canonical_hash
    from pyscf import gto

    raw = {symbol: gto.basis.load(pyscf_name, symbol) for _, symbol in ELEMENTS}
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
            for number, symbol in ELEMENTS
        ),
        BasisProvenance(
            "PySCF installed basis",
            str(pyscf_mod.__version__),
            "Apache-2.0",
            canonical_hash(raw),
        ),
        representation="spherical",
    )


def _pyscf_wb97x(
    atoms_bohr: tuple[tuple[str, tuple[float, float, float]], ...],
    level: int,
    fitted: bool,
) -> tuple[float, np.ndarray]:
    from pyscf import dft, gto

    mol = gto.M(
        atom=[(s, xyz) for s, xyz in atoms_bohr],
        basis="6-31g*",
        unit="Bohr",
        cart=False,
        verbose=0,
    )
    mf = dft.RKS(mol, xc="wb97x")
    if fitted:
        mf = mf.density_fit(auxbasis="def2-universal-jkfit")
    mf.grids.level = level
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 100
    energy = float(mf.kernel())
    assert mf.converged
    # The independent reference must itself be a stable RKS minimum.
    _, _, stable, _ = mf.stability(return_status=True)
    assert stable
    grad = mf.nuc_grad_method()
    grad.grid_response = True
    return energy, -np.asarray(grad.kernel(), dtype=np.float64)


def _calculator(fitted: bool, level: int) -> Any:
    pyscf = pytest.importorskip("pyscf")
    from generativeqc import GridSpec, KsOptions, PrecisionCalculator

    options: dict[str, Any] = {}
    if fitted:
        options["auxiliary_basis"] = _spherical_pyscf_basis(
            pyscf, "def2-universal-JKFIT", "def2-universal-jkfit"
        )
        options["density_fitting"] = "cuda"
    return PrecisionCalculator(
        method="wb97x-rks",
        device="cuda",
        basis=_spherical_pyscf_basis(pyscf, "6-31G(d)", "6-31g*"),
        basis_representation="spherical",
        ks_options=KsOptions(grid=GridSpec.treutler(level)),
        **options,
    )


def _atoms_bohr() -> tuple[tuple[str, tuple[float, float, float]], ...]:
    return tuple(
        (symbol, tuple(value / BOHR_ANGSTROM for value in xyz))
        for symbol, xyz in RXN6966_201_ANGSTROM
    )


@pytest.mark.parametrize("fitted", [True, False], ids=["df", "direct"])
def test_frontier_saddle_restarts_to_the_stable_ground_state(
    fitted: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cold L5 saddle is detected, discarded and replaced by the ground state."""
    if os.environ.get("GENERATIVEQC_KS_FRONTIER_CUDA_TEST") != "1":
        pytest.skip("opt-in CUDA closed-shell frontier stability gate")
    atoms = _atoms_bohr()
    reference, forces = _pyscf_wb97x(atoms, 5, fitted)

    monkeypatch.setenv("GENERATIVEQC_CUDA_KS_FRONTIER_PROBE", "0")
    unchecked = _calculator(fitted, 5).singlepoint(
        atoms, charge=0, multiplicity=1, properties=("energy",)
    )
    # Without the probe the stationary saddle is published as converged.
    assert unchecked.converged
    assert float(unchecked.energy) > reference + 0.05
    assert unchecked.ks_diagnostic.execution_selection["frontier_outcome"] == 0

    monkeypatch.delenv("GENERATIVEQC_CUDA_KS_FRONTIER_PROBE")
    result = _calculator(fitted, 5).singlepoint(
        atoms, charge=0, multiplicity=1, properties=("energy", "forces")
    )
    selection = result.ks_diagnostic.execution_selection
    assert result.converged
    assert selection["frontier_outcome"] == 2
    assert selection["frontier_restarts"] >= 1
    assert selection["frontier_discarded_iterations"] >= unchecked.iterations
    assert selection["frontier_probe_energies"] >= 5
    assert abs(float(result.energy) - reference) <= 4e-8
    np.testing.assert_allclose(np.asarray(result.forces), forces, atol=5e-5, rtol=0.0)


def test_stable_state_is_unchanged_by_the_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stable minimum keeps its unprobed energy, forces and later requests.

    Energy and forces are final before the probe runs. Separate cold solves of
    the same input differ at the solver's run-to-run reproducibility: over 666
    Transition1x configurations on sm_90, two probe-off solves differed by up to
    5.1e-13 Eh and 2.6e-10 Eh/Bohr, and probe-on vs probe-off by up to 4.5e-13 Eh
    and 7.0e-10 Eh/Bohr with the same median. The comparison allows ten times that.
    """
    if os.environ.get("GENERATIVEQC_KS_FRONTIER_CUDA_TEST") != "1":
        pytest.skip("opt-in CUDA closed-shell frontier stability gate")
    atoms = _atoms_bohr()
    outputs = {}
    for probe in ("0", "1"):
        monkeypatch.setenv("GENERATIVEQC_CUDA_KS_FRONTIER_PROBE", probe)
        # Level 3 reaches the ground state directly from the cold guess.
        calculator = _calculator(True, 3)
        result = calculator.singlepoint(
            atoms, charge=0, multiplicity=1, properties=("energy", "forces")
        )
        # The probed owner must still serve a later same-geometry request.
        repeat = calculator.singlepoint(
            atoms, charge=0, multiplicity=1, properties=("energy", "forces")
        )
        outputs[probe] = (result, repeat)
    (plain, plain_repeat), (probed, probed_repeat) = outputs["0"], outputs["1"]
    selection = probed.ks_diagnostic.execution_selection
    assert selection["frontier_outcome"] == 1
    assert selection["frontier_probe_energies"] == 1
    assert selection["frontier_restarts"] == 0
    assert probed.iterations == plain.iterations
    assert probed_repeat.ks_diagnostic.execution_selection["frontier_outcome"] == 1
    for checked, reference in ((probed, plain), (probed_repeat, plain_repeat)):
        assert abs(float(checked.energy) - float(reference.energy)) <= 5e-12
        np.testing.assert_allclose(
            np.asarray(checked.forces),
            np.asarray(reference.forces),
            atol=7e-9,
            rtol=0.0,
        )
