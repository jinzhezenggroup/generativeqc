"""Check complete generated range/VV10 recipes and sample CUDA KS energies."""

from __future__ import annotations

import os
import re

import pytest
from generativeqc_compiler.method.host_range_point import points
from generativeqc_compiler.xc.host_range_point import emit_point

from tools.generate_cli_method_catalog import _row
from tools.generate_libxc_semilocal_cuda_registry import emit_shard


@pytest.mark.parametrize(
    ("suffix", "spin"), (("rks", "unpolarized"), ("uks", "polarized"))
)
def test_wb97x_short_selector_matches_libxc_registration(
    suffix: str, spin: str
) -> None:
    """Short names and upstream registrations resolve the same spin-bound graph."""
    from generativeqc.ks import resolve_ks_method

    short, _ = resolve_ks_method(f"wb97x-{suffix}")
    upstream, _ = resolve_ks_method(f"libxc-{suffix}:HYB_GGA_XC_WB97X")
    assert short == upstream and short.spin == spin


def test_range_package_uses_the_same_point_science_as_host() -> None:
    """Check package parity for every executable recipe without a GPU fixture list."""
    entries = points()
    assert {entry.plan.method.identifier for entry in entries} >= {
        "CAM-B3LYP",
        "LC-QTP",
        "WB97",
        "WB97X",
        "WB97X-D",
        "WB97X-D3",
        "WB97X-V",
        "B97M-V",
        "GAS22",
    }
    assert len({entry.code for entry in entries}) == len(entries)
    for index, entry in enumerate(entries):
        spec = entry.plan.semilocal.functional
        source = emit_point(spec, entry.code, direct_libxc=entry.uses_direct_libxc)
        digest = re.search(r'"([a-f0-9]{64})"', source)
        assert digest is not None
        shard = emit_shard(index, (), range_points=entries)
        assert digest[0] in shard
        assert f"case 0x{entry.code:x}U:" in shard
        assert f"case 0x{entry.code:x}U:" not in emit_shard(index, ())
        for spin in ("unpolarized", "polarized"):
            row = _row(entry.plan.method.identifier, spin)
            assert row.cpu and row.cuda, row.reason


@pytest.mark.parametrize(
    ("name", "registration", "libxc_id", "charge"),
    (
        ("WB97", "HYB_GGA_XC_WB97", 463, 0),
        ("LC-QTP", "HYB_GGA_XC_LC_QTP", 492, 1),
        ("WB97X-V", "HYB_GGA_XC_WB97X_V", 466, 0),
        ("B97M-V", "MGGA_XC_B97M_V", 254, 1),
    ),
)
def test_range_cuda_energy_against_libxc(
    name: str, registration: str, libxc_id: int, charge: int
) -> None:
    """Exercise SR/LR, pure LR, range+VV10, and VV10-only without CPU fallback."""
    if not os.environ.get("GENERATIVEQC_LIBXC_RANGE_CUDA"):
        pytest.skip("opt-in native range/VV10 CUDA molecular gate")
    assert os.environ.get("SLURM_JOB_ID") and os.environ.get("CUDA_VISIBLE_DEVICES")
    from generativeqc import Calculator, GridSpec, KsOptions
    from pyscf import dft, gto, lib

    lib.num_threads(1)
    atoms = (("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 3.05)))
    molecule = gto.M(
        atom=atoms, basis="sto-3g", charge=charge, spin=charge, unit="bohr", verbose=0
    )
    reference = (dft.UKS if charge else dft.RKS)(molecule)
    reference.xc = str(libxc_id)
    reference.grids.level = 4
    reference.nlcgrids.level = 1
    reference.conv_tol = 1e-12
    reference.kernel()
    assert reference.converged
    options = KsOptions(
        grid=GridSpec.treutler(4),
        nonlocal_grid=GridSpec.treutler(1) if reference.do_nlc() else None,
    )
    prefix = "libxc-uks:" if charge else "libxc-rks:"
    result = Calculator(
        method=prefix + registration,
        basis="sto-3g",
        device="cuda",
        ks_options=options,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    ).singlepoint(atoms, charge=charge, multiplicity=charge + 1, properties=("energy",))
    assert result.energy == pytest.approx(reference.e_tot, abs=2e-6, rel=0), name
