"""End-to-end public Python qualification for production GFN1-xTB (#837)."""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc import Atom, Calculator, method_capabilities

# mstore MB16-43 structure 01 with pinned independent tblite/xtb GFN1 energy golden
# (tblite fa8a4416 test/unit/test_gfn1_xtb.f90:test_e_mb01).
_MB01_ATOMS = (
    Atom(11, (-1.85528263484662, 3.58670515364616, -2.41763729306344)),
    Atom(1, (4.40178023537845, 0.02338844412653, -4.95457749372945)),
    Atom(8, (-2.98706033463438, 4.76252065456814, 1.27043301573532)),
    Atom(1, (0.79980886075526, 1.41103455609189, -5.04655321620119)),
    Atom(9, (-4.20647469409936, 1.84275767548460, 4.55038084858449)),
    Atom(1, (-3.54356121843970, -3.18835665176557, 1.46240021785588)),
    Atom(1, (2.70032160109941, 1.06818452504054, -1.73234650374438)),
    Atom(8, (3.73114088824361, -2.07001543363453, 2.23160937604731)),
    Atom(7, (-1.75306819230397, 0.35951417150421, 1.05323406177129)),
    Atom(1, (5.41755788583825, -1.57881830078929, 1.75394002750038)),
    Atom(1, (-2.23462868255966, -2.13856505054269, 4.10922285746451)),
    Atom(17, (1.01565866207568, -3.21952154552768, -3.36050963020778)),
    Atom(5, (2.42119255723593, 0.26626435093114, -3.91862474360560)),
    Atom(5, (-3.02526098819107, 2.53667889095925, 2.31664984740423)),
    Atom(7, (-2.00438948664892, -2.29235136977220, 2.19782807357059)),
    Atom(13, (1.12226554109716, -1.36942007032045, 0.48455055461782)),
)
_MB01_TBLITE_GFN1_ENERGY = -33.040345115781506
_BR2_OCH2_TBLITE_GFN1_ENERGY = -15.606233901837934
_H3O_PLUS_TBLITE_GFN1_ENERGY = -5.7454489902548
_OH_DOUBLET_TBLITE_GFN1_ENERGY = -5.068652161562067
_CE_DOUBLET_TBLITE_GFN1_ENERGY = -0.6485304191793623

_BR2_OCH2_ATOMS = (
    Atom(35, (-1.785333747, -3.126082999, 0.0)),
    Atom(35, (0.0, 0.816042264, 0.0)),
    Atom(8, (2.658286999, 5.297075806, 0.0)),
    Atom(6, (4.885971586, 4.861161373, 0.0)),
    Atom(1, (5.615509753, 2.908222159, 0.0)),
    Atom(1, (6.289076126, 6.399636435, 0.0)),
)

_WATER_ATOMS = (
    Atom(8, (0.0, 0.0, 0.0)),
    Atom(1, (0.0, 1.430, 1.107)),
    Atom(1, (0.0, -1.430, 1.107)),
)


def test_gfn1_public_capability_and_intrinsic_basis() -> None:
    capability = method_capabilities("gfn1-xtb")
    assert capability.family == "semiempirical"
    assert capability.available
    assert capability.supports_batch
    assert capability.supported_properties == frozenset(("energy", "forces"))

    calc = Calculator(method="gfn1-xtb", device="cpu")
    alias = Calculator(method="gfn1", device="cpu")
    assert alias.capabilities.family == "semiempirical"
    meta = calc.basis_metadata(_WATER_ATOMS)
    assert meta["intrinsic_basis"]["name"] == "GFN1-xTB intrinsic minimal basis"
    assert meta["intrinsic_basis"]["element_domain"] == [1, 86]


def test_gfn1_mb01_matches_independent_tblite_oracle() -> None:
    calc = Calculator(
        method="gfn1-xtb",
        device="cpu",
        energy_tolerance=1e-11,
        density_tolerance=1e-9,
    )
    res = calc.singlepoint(_MB01_ATOMS, properties=("energy", "forces"))
    assert res.converged
    assert abs(res.energy - _MB01_TBLITE_GFN1_ENERGY) < 1e-7
    forces = np.asarray(res.forces, dtype=np.float64)
    assert forces.shape == (16, 3)
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-10)
    assert res.executed_backend == "cpu_reference"


def test_gfn1_halogen_and_open_shell_forces_match_central_fd() -> None:
    calc = Calculator(
        method="gfn1-xtb",
        device="cpu",
        energy_tolerance=1e-11,
        density_tolerance=1e-9,
    )
    cases = (
        ("Br2-OCH2", _BR2_OCH2_ATOMS, 0, 1, _BR2_OCH2_TBLITE_GFN1_ENERGY),
        (
            "OH-doublet",
            (Atom(8, (0.0, 0.0, 0.0)), Atom(1, (0.0, 0.0, 1.84))),
            0,
            2,
            _OH_DOUBLET_TBLITE_GFN1_ENERGY,
        ),
        (
            "H3O+",
            (
                Atom(8, (0.0, 0.0, 0.15)),
                Atom(1, (1.55, 0.0, -0.45)),
                Atom(1, (-0.775, 1.342, -0.45)),
                Atom(1, (-0.775, -1.342, -0.45)),
            ),
            1,
            1,
            _H3O_PLUS_TBLITE_GFN1_ENERGY,
        ),
    )
    step = 1e-5
    for name, atoms, charge, multiplicity, ref_energy in cases:
        base = calc.singlepoint(
            atoms,
            charge=charge,
            multiplicity=multiplicity,
            properties=("energy", "forces"),
        )
        assert abs(base.energy - ref_energy) < 1e-8, f"{name} tblite oracle mismatch"
        analytic = np.asarray(base.forces, dtype=np.float64)
        coords = np.asarray([a.position for a in atoms], dtype=np.float64)
        fd = np.zeros_like(coords)
        for i in range(len(atoms)):
            for axis in range(3):
                plus = coords.copy()
                minus = coords.copy()
                plus[i, axis] += step
                minus[i, axis] -= step
                a_plus = tuple(
                    Atom(a.atomic_number, tuple(plus[k])) for k, a in enumerate(atoms)
                )
                a_minus = tuple(
                    Atom(a.atomic_number, tuple(minus[k])) for k, a in enumerate(atoms)
                )
                e_plus = calc.singlepoint(
                    a_plus,
                    charge=charge,
                    multiplicity=multiplicity,
                    properties=("energy",),
                ).energy
                e_minus = calc.singlepoint(
                    a_minus,
                    charge=charge,
                    multiplicity=multiplicity,
                    properties=("energy",),
                ).energy
                fd[i, axis] = -(e_plus - e_minus) / (2.0 * step)
        np.testing.assert_allclose(analytic, fd, atol=1e-6, rtol=1e-5, err_msg=name)


def test_gfn1_batch_isolation_and_fail_closed_contracts() -> None:
    with pytest.raises(ValueError, match="intrinsic minimal basis"):
        Calculator(method="gfn1-xtb", basis="sto-3g", device="cpu")

    calc_cuda = Calculator(method="gfn1-xtb", device="cuda")
    with pytest.raises((NotImplementedError, RuntimeError)):
        calc_cuda.singlepoint(_WATER_ATOMS, properties=("energy",))

    calc_short = Calculator(method="gfn1-xtb", device="cpu", max_iterations=1)
    with pytest.raises(RuntimeError):
        calc_short.singlepoint(_MB01_ATOMS, properties=("energy",))

    calc = Calculator(method="gfn1-xtb", device="cpu")
    batch = calc.prepare_batch([_WATER_ATOMS, _BR2_OCH2_ATOMS], warm_start=True)
    res1 = batch.execute(properties=("energy", "forces"))
    assert len(res1.items) == 2
    assert all(item.converged for item in res1.items)
    res2 = batch.execute(properties=("energy", "forces"))
    assert abs(res2.items[0].energy - res1.items[0].energy) < 1e-12
    assert abs(res2.items[1].energy - res1.items[1].energy) < 1e-12
