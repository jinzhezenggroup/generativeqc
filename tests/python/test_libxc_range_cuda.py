"""Check complete generated range/VV10 recipes and sample CUDA KS energies."""

from __future__ import annotations

import json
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


@pytest.mark.parametrize(
    ("method", "basis", "representation", "expect_forces"),
    (
        ("wb97x-rks", "sto-3g", "spherical", True),
        ("wb97x-rks", "sto-3g", "cartesian", True),
        ("wb97x-rks", "def2-svp", "spherical", True),
        ("wb97x-rks", "def2-svp", "cartesian", True),
        ("wb97x-rks", "def2-tzvp", "spherical", True),
        ("wb97x-rks", "def2-tzvp", "cartesian", True),
        ("wb97x-uks", "sto-3g", "spherical", True),
        ("wb97x-uks", "sto-3g", "cartesian", True),
        ("wb97x-uks", "def2-svp", "spherical", True),
        ("wb97x-uks", "def2-svp", "cartesian", True),
        ("wb97x-uks", "def2-tzvp", "spherical", True),
        ("wb97x-uks", "def2-tzvp", "cartesian", True),
        ("wb97x-d3-rks", "def2-svp", "spherical", True),
        ("wb97x-v-uks", "def2-svp", "spherical", True),
        ("wb97x-v-uks", "def2-tzvp", "spherical", True),
    ),
)
def test_cuda_host_range_capabilities_gate_forces_by_basis_angular_limit(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    basis: str,
    representation: str,
    expect_forces: bool,
) -> None:
    """Direct CUDA host-range recipes admit forces through f shells and reject g shells / unlinked profiles."""
    from generativeqc import (
        BasisSet,
        BasisShell,
        Calculator,
        ElementBasis,
        _native,
        resources_ks,
    )
    from generativeqc.basis import BasisProvenance

    # Isolate capability-only construction from CUDA backend discovery on
    # CPU-only installations by reusing the local CPU native library.
    cpu_library = _native.load_library(device="cpu")
    monkeypatch.setattr(_native, "load_library", lambda **_kwargs: cpu_library)
    # Simulate a wheel with all automatic CUDA stationary profiles linked.
    monkeypatch.setattr(
        resources_ks,
        "native_cuda_stationary_model_available",
        lambda *args, **kwargs: True,
    )
    calc = Calculator(
        method=method,
        basis=basis,
        basis_representation=representation,
        device="cuda",
    )
    assert ("forces" in calc.capabilities.supported_properties) is expect_forces

    # Bases with g shells (l=4) must not advertise Direct CUDA forces.
    g_basis = BasisSet(
        "synthetic-g",
        (
            ElementBasis(
                1,
                (
                    BasisShell(0, ("1.0",), (("1.0",),)),
                    BasisShell(4, ("1.0",), (("1.0",),)),
                ),
            ),
        ),
        BasisProvenance("unit-test", "1", "MIT", "0" * 64),
        representation=representation,
    )
    calc_g = Calculator(
        method=method,
        basis=g_basis,
        basis_representation=representation,
        device="cuda",
    )
    assert "forces" not in calc_g.capabilities.supported_properties

    # Unlinked stationary profiles must never advertise forces.
    monkeypatch.setattr(
        resources_ks,
        "native_cuda_stationary_model_available",
        lambda *args, **kwargs: False,
    )
    calc_unlinked = Calculator(
        method=method,
        basis=basis,
        basis_representation=representation,
        device="cuda",
    )
    assert "forces" not in calc_unlinked.capabilities.supported_properties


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


def test_wb97x_rks_spherical_d_direct_force(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Check bounded native replay and the D-shell force against PySCF and FD."""
    if not os.environ.get("GENERATIVEQC_LIBXC_RANGE_FORCE_CUDA"):
        pytest.skip("opt-in native range analytic force gate")
    from contextlib import closing
    from dataclasses import replace

    from generativeqc import (
        BasisProvenance,
        BasisSet,
        BasisShell,
        Calculator,
        ElementBasis,
        GridSpec,
        KsOptions,
        ResourceBudget,
    )
    from generativeqc._ks_snapshot import NativeKsSnapshot
    from generativeqc.profiles import canonical_hash
    from pyscf import __version__ as pyscf_version
    from pyscf import dft, gto, lib
    from test_r1_native_forces import forbid_python_force

    forbid_python_force(monkeypatch)
    lib.num_threads(1)
    atoms = (
        ("O", (0.0, 0.0, 0.0)),
        ("H", (0.16, -0.24, 1.82)),
        ("H", (1.66, 0.31, -0.56)),
    )
    raw = {symbol: gto.basis.load("6-31g*", symbol) for symbol in ("H", "O")}
    basis = BasisSet(
        "6-31G(d)",
        tuple(
            ElementBasis(
                number,
                tuple(
                    BasisShell(
                        shell[0],
                        tuple(str(row[0]) for row in shell[1:]),
                        (tuple(str(row[1]) for row in shell[1:]),),
                    )
                    for shell in raw[symbol]
                ),
            )
            for number, symbol in ((1, "H"), (8, "O"))
        ),
        BasisProvenance(
            "PySCF installed basis", pyscf_version, "Apache-2.0", canonical_hash(raw)
        ),
        representation="spherical",
    )
    assert max(shell.angular_momentum for shell in basis.by_element[8].shells) == 2
    controls = {
        "device": "cuda",
        "density_fitting": "none",
        "precision": "fp64",
        "initial_guess": None,
        "ks_options": KsOptions(grid=GridSpec.treutler(4)),
        "energy_tolerance": 1e-13,
        "density_tolerance": 1e-11,
        "screening_tolerance": 1e-14,
        "max_iterations": 200,
    }
    calculator = Calculator(method="wb97x-rks", basis=basis, **controls)
    properties = ("energy", "forces")

    endpoints = []
    for canonical in (False, True):
        path = tmp_path / f"erf-actions-{canonical}.jsonl"
        with monkeypatch.context() as env:
            env.setenv("GENERATIVEQC_DF_TRACE", str(path))
            if canonical:
                env.setenv("GENERATIVEQC_DISABLE_DIRECT_RYS_VALUES", "1")
            else:
                env.delenv("GENERATIVEQC_DISABLE_DIRECT_RYS_VALUES", raising=False)
            endpoint = Calculator(
                method="wb97x-rks", basis=basis, **controls
            ).singlepoint(atoms, properties=properties)
        records = [
            row
            for line in path.read_text().splitlines()
            if (row := json.loads(line)).get("operation") == "cuda_lr_eri_action"
        ]
        assert (
            endpoint.converged
            and endpoint.ks_diagnostic.range_exchange_route == "exact"
        )
        assert endpoint.fock_builds and len(records) == endpoint.fock_builds
        for row in records:
            assert row["valid"]
            assert (
                bool(row["counters"].get("geometry_rys_recompute_actions"))
                is not canonical
            )
            assert all("replay" not in region["name"] for region in row["regions"])
        endpoints.append(endpoint)
    rys, scalar = endpoints
    assert rys.iterations == scalar.iterations
    assert rys.fock_builds == scalar.fock_builds
    assert rys.energy == pytest.approx(scalar.energy, abs=1e-10, rel=0)
    np.testing.assert_allclose(rys.forces, scalar.forces, atol=1e-7, rtol=0)

    progress_path = tmp_path / "erf-geometry-owner.jsonl"
    warm_trace = tmp_path / "erf-opt-out-after-prepare.jsonl"
    with (
        monkeypatch.context() as env,
        calculator.prepare_batch([atoms], warm_start=True) as batch,
    ):
        env.delenv("GENERATIVEQC_DISABLE_DIRECT_RYS_VALUES", raising=False)
        env.setenv("GENERATIVEQC_DF_PROGRESS_TRACE", str(progress_path))
        (energy_only,) = batch.execute(properties=("energy",), strict=True).items
        assert energy_only.converged
        (geometry_bytes,) = [
            event["value"]
            for line in progress_path.read_text().splitlines()
            if (event := json.loads(line)).get("key") == "geometry_lr_device_bytes"
        ]
        assert geometry_bytes > 0
        env.setenv("GENERATIVEQC_DISABLE_DIRECT_RYS_VALUES", "1")
        env.setenv("GENERATIVEQC_DF_TRACE", str(warm_trace))
        (opted_out,) = batch.execute(properties=("energy",), strict=True).items
        assert opted_out.converged
        assert opted_out.energy == pytest.approx(energy_only.energy, abs=1e-10, rel=0)
        warm_actions = [
            action
            for line in warm_trace.read_text().splitlines()
            if (action := json.loads(line)).get("operation") == "cuda_lr_eri_action"
        ]
        assert warm_actions and all(
            not action["counters"].get("geometry_rys_recompute_actions")
            and action["counters"]["canonical_values_visited"] > 0
            for action in warm_actions
        )
        with closing(NativeKsSnapshot(batch, 0)) as snapshot:
            # The handoff quotes and reclaims optional owners without a
            # physical force allocation. Force pressure even on an idle GPU.
            handoff = snapshot.cuda_prepare_force_memory(1 << 40)
            assert handoff["reclaimed_device_bytes"] >= geometry_bytes
            snapshot.check_current()
        reclaimed = [
            event["value"]
            for line in progress_path.read_text().splitlines()
            if (event := json.loads(line)).get("key") == "geometry_lr_reclaimed_bytes"
        ]
        assert reclaimed == [geometry_bytes]

    peak = (
        calculator.estimate_resources([atoms], properties=properties)
        .require_feasible()
        .peak_bytes["device"]
    )
    capped = calculator.estimate_resources(
        [atoms], properties=properties, budget=ResourceBudget(device_bytes=peak)
    ).require_feasible()
    with calculator.prepare_batch([atoms], resource_plan=capped) as batch:
        assert batch._native_dft_force_eligible()
        (cold,) = batch.execute(properties=properties, strict=True).items
        (warm,) = batch.execute(properties=properties, strict=True).items
    assert cold.executed_backend == warm.executed_backend == "cuda"
    assert cold.converged and cold.forces is not None
    assert warm.converged and warm.forces is not None
    np.testing.assert_allclose(warm.forces, cold.forces, atol=1e-9, rtol=0)

    molecule = gto.M(atom=atoms, basis=raw, unit="bohr", cart=False, verbose=0)
    assert molecule.nao_nr() == 18
    reference = dft.RKS(molecule)
    reference.xc = "WB97X"
    reference.grids.level = 4
    reference.small_rho_cutoff = 0
    reference.init_guess = "hcore"
    reference.direct_scf_tol = 1e-14
    reference.conv_tol = 1e-13
    reference.conv_tol_grad = 1e-10
    reference.kernel()
    assert reference.converged
    gradient = reference.nuc_grad_method()
    gradient.grid_response = True
    assert cold.energy == pytest.approx(reference.e_tot, abs=1e-9, rel=0)
    np.testing.assert_allclose(cold.forces, -gradient.kernel(), atol=1e-7, rtol=0)
    np.testing.assert_allclose(cold.forces.sum(axis=0), 0, atol=2e-8, rtol=0)

    step = 1e-4
    energies = []
    for sign in (-1, 1):
        symbol, (x, y, z) = atoms[2]
        displaced = (*atoms[:2], (symbol, (x + sign * step, y, z)))
        result = calculator.singlepoint(displaced, properties=("energy",))
        assert result.converged and result.executed_backend == "cuda"
        energies.append(result.energy)
    assert cold.forces[2, 0] == pytest.approx(
        -(energies[1] - energies[0]) / (2 * step), abs=1e-7, rel=0
    )

    # Both Cartesian WB97X RKS and open-shell WB97X UKS are admitted through f shells
    # on Direct all-electron FP64 CUDA, while g-shell (l=4) bases remain rejected.
    for method, admitted_basis, charge, mult in (
        ("wb97x-rks", replace(basis, representation="cartesian"), 0, 1),
        ("wb97x-uks", basis, 1, 2),
    ):
        admitted = Calculator(method=method, basis=admitted_basis, **controls)
        assert "forces" in admitted.capabilities.supported_properties
        admitted_plan = admitted.estimate_resources(
            [atoms],
            charges=[charge],
            multiplicities=[mult],
            properties=properties,
        ).require_feasible()
        assert admitted_plan.peak_bytes["device"] > 0
        admitted_res = admitted.singlepoint(
            atoms, charge=charge, multiplicity=mult, properties=properties
        )
        assert admitted_res.converged and admitted_res.forces is not None
        np.testing.assert_allclose(
            admitted_res.forces.sum(axis=0), 0, atol=2e-8, rtol=0
        )

    g_basis = replace(
        basis,
        elements=(
            basis.elements[0],
            replace(
                basis.elements[1],
                shells=(
                    *basis.elements[1].shells,
                    BasisShell(4, ("1.0",), (("1.0",),)),
                ),
            ),
        ),
    )
    unsupported = Calculator(method="wb97x-uks", basis=g_basis, **controls)
    assert "forces" not in unsupported.capabilities.supported_properties
    with pytest.raises(
        NotImplementedError,
        match=r"l<=3|all-electron shells through f|linked stationary binding",
    ):
        unsupported.estimate_resources(
            [atoms], charges=[1], multiplicities=[2], properties=properties
        )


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
