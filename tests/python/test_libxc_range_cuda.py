"""Check complete generated range/VV10 recipes and sample CUDA KS energies."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from generativeqc_compiler.method.host_range_point import points
from generativeqc_compiler.method.stationary_native_cuda import (
    emit_native_stationary_profile_cpp,
    native_stationary_profile,
)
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
            assert row.cpu, row.reason
            # The electronic point is portable, but the published WB97X-D
            # graph includes a CPU-only CHG correction.
            if entry.plan.method.identifier == "WB97X-D":
                assert entry.code == 0x4000F
                assert not row.cuda
            else:
                assert row.cuda, row.reason


def test_default_range_force_package_has_both_spin_bindings() -> None:
    """Generation admits every recipe without a method-specific numerical fixture."""
    generator = (
        Path(__file__).resolve().parents[2] / "tools/generate_native_stationary_cuda.py"
    )
    profiles = set(
        subprocess.check_output(
            [sys.executable, str(generator), "--list-automatic-aot-profiles"], text=True
        )
        .strip()
        .split(";")
    )
    for entry in points():
        for spin in ("rks", "uks"):
            profile = f"libxc_{entry.code}_{spin}"
            assert profile in profiles
            binding = emit_native_stationary_profile_cpp(profile)
            assert f"{entry.code}U" in binding
            plan = native_stationary_profile(profile).plan
            assert ("nonlocal_ao" in plan.external_source_names) == (
                entry.plan.nonlocal_correlation is not None
            )
            for operator, source in (
                ("short-range", "exchange_short_range"),
                ("long-range", "exchange_long_range"),
            ):
                assert (source in plan.external_source_names) == any(
                    term.operator == operator for term in entry.plan.exchange
                )


@pytest.mark.parametrize(
    ("method", "charge", "nonlocal_grid"),
    (
        ("wb97x-rks", 0, False),
        ("wb97x-uks", 1, False),
        ("libxc-rks:HYB_GGA_XC_WB97", 0, False),
        ("libxc-uks:HYB_GGA_XC_LC_QTP", 1, False),
        ("libxc-rks:HYB_GGA_XC_WB97X_V", 0, True),
        ("libxc-uks:MGGA_XC_B97M_V", 1, True),
    ),
)
def test_native_range_cuda_force_matches_reconverged_energy(
    method: str, charge: int, nonlocal_grid: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recover the moving-grid force independently from displaced energy solves."""
    if not os.environ.get("GENERATIVEQC_LIBXC_RANGE_FORCE_CUDA"):
        pytest.skip("opt-in native range/VV10 analytic force gate")
    assert os.environ.get("SLURM_JOB_ID") and os.environ.get("CUDA_VISIBLE_DEVICES")
    from generativeqc import Calculator, GridSpec, KsOptions
    from test_r1_native_forces import forbid_python_force

    forbid_python_force(monkeypatch)
    calculator = Calculator(
        method=method,
        basis="sto-3g",
        device="cuda",
        initial_guess=None,
        ks_options=KsOptions(
            grid=GridSpec.treutler(2),
            nonlocal_grid=GridSpec.treutler(0) if nonlocal_grid else None,
        ),
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        max_iterations=200,
    )
    assert "forces" in calculator.capabilities.supported_properties
    atoms = (("Li", (0.0, 0.0, 0.0)), ("H", (0.1, 0.2, 3.05)))
    assert calculator._default_properties() == {"energy"}
    plan = calculator.estimate_resources(
        [atoms],
        charges=[charge],
        multiplicities=[charge + 1],
        properties=("energy", "forces"),
    ).require_feasible()
    assert plan.peak_bytes["device"] > 0
    central = calculator.singlepoint(
        atoms, charge=charge, multiplicity=charge + 1, properties=("energy", "forces")
    )
    assert central.converged and central.forces is not None
    step = 1e-4
    energies = []
    for direction in (-1, 1):
        displaced = (atoms[0], ("H", (0.1, 0.2, 3.05 + direction * step)))
        result = calculator.singlepoint(
            displaced, charge=charge, multiplicity=charge + 1, properties=("energy",)
        )
        assert result.converged and result.forces is None
        energies.append(result.energy)
    assert central.forces[1, 2] == pytest.approx(
        -(energies[1] - energies[0]) / (2 * step), abs=2e-6, rel=0
    )
    np.testing.assert_allclose(np.sum(central.forces, axis=0), 0, atol=2e-8, rtol=0)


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
