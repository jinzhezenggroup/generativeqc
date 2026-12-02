"""Installed CPU SDK, Python-free CLI, and Python parity for Hessian, HVP, resources, and progressive HF.

When GENERATIVEQC_NATIVE_SDK_PREFIX is set, compiles the probe strictly against
the installed public headers under ``${PREFIX}/include``, links the installed
DSO (verifying Python loads that same installed DSO), and invokes the installed
``${PREFIX}/bin/generativeqc`` binary with Python and compilers stripped from
``PATH``. When the environment variable is unset (for example in standard CI
build-tree jobs), uses the repository's public ``include/`` directory alongside
the active native library and its sibling ``generativeqc`` binary so the public
header surface and parity invariants stay continuously verified.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions, _native
from generativeqc.accuracy import ObservableTarget, TargetAccuracy
from generativeqc.progressive_controller import (
    ProgressiveBudget,
    TargetProblem,
    make_deterministic_hf_plan,
    run_progressive_hf,
)

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]

H2O_ATOMS = (
    ("O", (0.02, -0.01, 0.03)),
    ("H", (0.05, 1.43, 1.11)),
    ("H", (-0.04, -1.41, 1.09)),
)
H2O_DIR0 = np.array(
    [[0.02, -0.03, 0.1], [-0.04, 0.01, -0.02], [0.02, 0.02, -0.08]],
    dtype=float,
)
H2O_DIR1 = np.array(
    [[-0.05, 0.04, 0.03], [0.01, -0.02, -0.06], [0.04, -0.02, 0.03]],
    dtype=float,
)

H2_PROG_ATOMS = (
    ("H", (0.12, -0.09, -0.71)),
    ("H", (-0.08, 0.13, 0.79)),
)
PROG_ACCURACY = TargetAccuracy(
    (
        ObservableTarget("energy", "absolute", "Eh", absolute=1.0e-8),
        ObservableTarget("forces", "max_abs", "Eh/bohr", absolute=1.0e-7),
    )
)


@pytest.fixture(scope="module")
def installed_cpu_parity_env(
    tmp_path_factory: pytest.TempPathFactory, required_native_cxx: NativeCxx
) -> dict[str, Path]:
    """Compile the public-header SDK probe and resolve the matching CLI."""
    library = Path(_native.load_library()._name).resolve()
    configured = os.environ.get("GENERATIVEQC_NATIVE_SDK_PREFIX")
    if configured:
        prefix = Path(configured).resolve()
        assert library.is_relative_to(prefix), (
            "Python must load the installed SDK library"
        )
        include_dir = prefix / "include"
        cli = prefix / "bin/generativeqc"
        assert cli.is_file(), "the installed SDK must include its native CLI"
    else:
        include_dir = ROOT / "include"
        cli_env = os.environ.get("GENERATIVEQC_CLI")
        cli = Path(cli_env).resolve() if cli_env else library.parent / "generativeqc"
        if not cli.is_file():
            pytest.skip(
                "requires GENERATIVEQC_NATIVE_SDK_PREFIX or a sibling generativeqc CLI"
            )

    for header in (
        "generativeqc/generativeqc.h",
        "generativeqc/generativeqc.hpp",
        "generativeqc/ks_hessian.h",
        "generativeqc/progressive_hf.h",
    ):
        assert (include_dir / header).is_file(), f"missing public header {header}"

    directory = tmp_path_factory.mktemp("installed-cpu-parity-sdk")
    source = ROOT / "tests/native/installed_cpu_parity_sdk_probe.cpp"
    executable = required_native_cxx.build_executable(
        [source],
        directory / "cpu-parity-sdk",
        compile_args=("-std=c++20", "-O2", "-I", str(include_dir)),
        link_args=(str(library), f"-Wl,-rpath,{library.parent}"),
    )
    empty_path = directory / "empty-path"
    empty_path.mkdir()

    h2o_xyz = directory / "h2o.xyz"
    h2o_xyz.write_text(
        "3\nNon-axis-aligned H2O in Bohr\n"
        + "".join(f"{symbol} {x} {y} {z}\n" for symbol, (x, y, z) in H2O_ATOMS),
        encoding="utf-8",
    )
    dir0_json = directory / "dir0.json"
    dir0_json.write_text(json.dumps(H2O_DIR0.tolist()), encoding="utf-8")
    dirs_json = directory / "dirs.json"
    dirs_json.write_text(
        json.dumps([H2O_DIR0.tolist(), H2O_DIR1.tolist()]), encoding="utf-8"
    )
    return {
        "probe": executable,
        "cli": cli,
        "empty_path": empty_path,
        "h2o_xyz": h2o_xyz,
        "dir0_json": dir0_json,
        "dirs_json": dirs_json,
    }


def _python_free_env(empty_path: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = str(empty_path)
    env["PYTHONHOME"] = "/nonexistent"
    env["PYTHONPATH"] = "/nonexistent"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    return env


def _run_json(cmd: list[str], env: dict[str, str]) -> dict:
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"command failed ({proc.returncode}): {proc.stderr}"
    return json.loads(proc.stdout)


@pytest.mark.parametrize(
    "method,representation,charge,multiplicity,schedule",
    [
        ("lda-rks", "cartesian", 0, 1, "dense"),
        ("lda-rks", "spherical", 0, 1, "recycled2"),
        ("pbe-rks", "spherical", 0, 1, "recycled3"),
        ("pbe-rks", "spherical", 0, 1, "sequential"),
        ("pbe-uks", "spherical", 1, 2, "dense"),
        ("pbe0-rks", "cartesian", 0, 1, "dense"),
        ("b3lyp-rks", "spherical", 0, 1, "dense"),
        ("b3lyp-d3(bj)-rks", "spherical", 0, 1, "dense"),
    ],
)
def test_installed_cpu_hessian_hvp_and_resources_parity(
    installed_cpu_parity_env: dict[str, Path],
    method: str,
    representation: str,
    charge: int,
    multiplicity: int,
    schedule: str,
) -> None:
    """Verify exact CPU Hessian, HVP, HVP-batch, and resource admission parity."""
    if os.environ.get("GENERATIVEQC_TEST_HOST_HESSIAN") == "0":
        pytest.skip("this build explicitly omits the CPU Hessian AOT closure")

    env = _python_free_env(installed_cpu_parity_env["empty_path"])
    probe = installed_cpu_parity_env["probe"]
    cli = installed_cpu_parity_env["cli"]
    h2o_xyz = installed_cpu_parity_env["h2o_xyz"]
    dir0_json = installed_cpu_parity_env["dir0_json"]
    dirs_json = installed_cpu_parity_env["dirs_json"]

    # 1. Installed public-header C++ SDK execution + exact/1-byte-short admission.
    sdk = _run_json(
        [
            str(probe),
            "hessian",
            method,
            representation,
            str(charge),
            str(multiplicity),
            schedule,
        ],
        env,
    )
    assert sdk["one_byte_short_refused"] is True
    assert sdk["matrix_receipt"]["completed_directions"] == 9
    assert sdk["matrix_receipt"]["raw_symmetry_error"] < 1.0e-7
    assert sdk["hvp_receipt"]["completed_directions"] == 1
    assert sdk["hvp_batch_receipt"]["completed_directions"] == 2
    assert sdk["hvp_batch_prepared_min_bytes"] == sdk["hvp_batch_min_bytes"]

    sdk_matrix = np.asarray(sdk["matrix"], dtype=float)
    sdk_hvp = np.asarray(sdk["hvp"], dtype=float)
    sdk_hvp_batch = np.asarray(sdk["hvp_batch"], dtype=float)
    assert sdk_matrix.shape == (9, 9)
    assert np.allclose(sdk_matrix, sdk_matrix.T, rtol=1.0e-8, atol=1.0e-8)
    assert np.allclose(
        sdk_hvp, sdk_matrix @ H2O_DIR0.reshape(-1), rtol=1.0e-8, atol=1.0e-8
    )
    assert np.allclose(sdk_hvp_batch[0], sdk_hvp, rtol=1.0e-11, atol=1.0e-11)
    assert np.allclose(
        sdk_hvp_batch[1], sdk_matrix @ H2O_DIR1.reshape(-1), rtol=1.0e-8, atol=1.0e-8
    )

    # 2. Installed Python-free CLI execution + exact/1-byte-short host resource checks.
    cli_controls = [
        "--units",
        "bohr",
        "--backend",
        "cpu",
        "--basis",
        "sto-3g",
        "--representation",
        representation,
        "--method",
        method,
        "--charge",
        str(charge),
        "--multiplicity",
        str(multiplicity),
        "--max-iterations",
        "200",
        "--energy-tolerance",
        "1e-12",
        "--density-tolerance",
        "1e-10",
        "--screening-tolerance",
        "1e-13",
        "--grid-radial-points",
        "8",
        "--grid-polar-points",
        "4",
        "--grid-azimuth-points",
        "8",
        "--json",
    ]
    cli_res_hess = _run_json(
        [str(cli), "resources", str(h2o_xyz), "--property", "hessian", *cli_controls],
        env,
    )
    cli_res_hvp = _run_json(
        [str(cli), "resources", str(h2o_xyz), "--property", "hvp", *cli_controls],
        env,
    )
    assert (
        cli_res_hess["derivative_inventory"]["minimum_numeric_bytes"]
        == sdk["dense_min_bytes"]
    )
    assert (
        cli_res_hvp["derivative_inventory"]["minimum_numeric_bytes"]
        == sdk["hvp_min_bytes"]
    )

    hess_host_peak = int(cli_res_hess["peak_bytes"]["host"])
    hvp_host_peak = int(cli_res_hvp["peak_bytes"]["host"])

    # Exact host-peak admission succeeds; 1 byte below peak refuses cleanly.
    cli_hess = _run_json(
        [
            str(cli),
            "hessian",
            str(h2o_xyz),
            "--host-bytes",
            str(hess_host_peak),
            *cli_controls,
        ],
        env,
    )
    cli_hess_short = subprocess.run(
        [
            str(cli),
            "hessian",
            str(h2o_xyz),
            "--host-bytes",
            str(hess_host_peak - 1),
            *cli_controls,
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert cli_hess_short.returncode != 0
    assert cli_hess_short.stdout == ""

    cli_hvp = _run_json(
        [
            str(cli),
            "hvp",
            str(h2o_xyz),
            "--direction",
            str(dir0_json),
            "--host-bytes",
            str(hvp_host_peak),
            *cli_controls,
        ],
        env,
    )
    cli_hvp_short = subprocess.run(
        [
            str(cli),
            "hvp",
            str(h2o_xyz),
            "--direction",
            str(dir0_json),
            "--host-bytes",
            str(hvp_host_peak - 1),
            *cli_controls,
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert cli_hvp_short.returncode != 0
    assert cli_hvp_short.stdout == ""

    cli_hvp_batch = _run_json(
        [
            str(cli),
            "hvp",
            str(h2o_xyz),
            "--directions",
            str(dirs_json),
            *cli_controls,
        ],
        env,
    )

    cli_matrix = np.asarray(cli_hess["matrix"], dtype=float)
    cli_hvp_vec = np.asarray(cli_hvp["value"], dtype=float).reshape(-1)
    cli_hvp_batch_arr = np.asarray(cli_hvp_batch["value"], dtype=float).reshape(2, 9)
    assert np.isclose(cli_hess["energy_hartree"], sdk["energy"], rtol=0.0, atol=1.0e-12)
    assert np.allclose(cli_matrix, sdk_matrix, rtol=1.0e-10, atol=1.0e-10)
    assert np.allclose(cli_hvp_vec, sdk_hvp, rtol=1.0e-10, atol=1.0e-10)
    assert np.allclose(cli_hvp_batch_arr, sdk_hvp_batch, rtol=1.0e-10, atol=1.0e-10)

    # 3. Python Calculator parity on the same geometry, basis, grid, and schedule.
    calc = Calculator(
        device="cpu",
        basis="sto-3g",
        basis_representation=representation,
        method=method,
        density_fitting="none",
        initial_guess=None,
        max_iterations=200,
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
        screening_tolerance=1.0e-13,
        ks_options=KsOptions(grid=GridSpec(8, 4, 8)),
    )
    py_hess_kwargs: dict[str, object] = {}
    if schedule == "recycled2":
        py_hess_kwargs = {"strategy": "recycled", "block_size": 2}
    elif schedule == "recycled3":
        py_hess_kwargs = {"strategy": "recycled", "block_size": 3}
    elif schedule == "sequential":
        py_hess_kwargs = {"strategy": "sequential"}

    py_hess = calc.hessian(
        H2O_ATOMS, charge=charge, multiplicity=multiplicity, **py_hess_kwargs
    )
    py_hvp = calc.hessian_vector_product(
        H2O_ATOMS, H2O_DIR0, charge=charge, multiplicity=multiplicity
    )
    py_hvp_batch = calc.hessian_vector_products(
        H2O_ATOMS, [H2O_DIR0, H2O_DIR1], charge=charge, multiplicity=multiplicity
    )

    assert np.isclose(
        py_hess.diagnostics["total_energy"], sdk["energy"], rtol=0.0, atol=1.0e-12
    )
    assert np.allclose(py_hess.matrix, sdk_matrix, rtol=1.0e-10, atol=1.0e-10)
    assert np.allclose(py_hvp.value.reshape(-1), sdk_hvp, rtol=1.0e-10, atol=1.0e-10)
    assert np.allclose(
        py_hvp_batch.value.reshape(2, 9), sdk_hvp_batch, rtol=1.0e-10, atol=1.0e-10
    )
    if method == "b3lyp-d3(bj)-rks":
        assert sdk["matrix_receipt"]["d3_pair_visits"] > 0
        assert sdk["d3_energy"] < 0.0
        assert (
            cli_hess["diagnostics"]["d3_pair_visits"]
            == sdk["matrix_receipt"]["d3_pair_visits"]
        )


@pytest.mark.parametrize("fitted", [False, True])
@pytest.mark.parametrize("method,charge,multiplicity", [("rhf", 0, 1), ("uhf", 1, 2)])
def test_installed_cpu_progressive_hf_sdk_python_parity(
    installed_cpu_parity_env: dict[str, Path],
    method: str,
    charge: int,
    multiplicity: int,
    fitted: bool,
) -> None:
    """Verify installed public progressive_hf.h C SDK matches Python run_progressive_hf."""
    env = _python_free_env(installed_cpu_parity_env["empty_path"])
    probe = installed_cpu_parity_env["probe"]

    sdk = _run_json(
        [str(probe), "progressive_hf", method, "1" if fitted else "0"],
        env,
    )
    assert sdk["source_converged"] == 1
    assert sdk["target_converged"] == 1
    assert sdk["target_warm_start_used"] == 1
    assert sdk["target_warm_start_fallback"] == 0
    assert sdk["projection_status"] == 1
    assert sdk["projection_accepted"] == 1
    assert sdk["audit_status"] == 1
    assert sdk["audit_fock_builds"] == 1
    assert sdk["audit_maximum_commutator"] < 1.0e-10
    assert sdk["audit_energy_difference"] < 1.0e-10
    assert sdk["receipt"] == [511, 15]

    source = Calculator(
        device="cpu",
        basis="sto-3g",
        basis_representation="spherical",
        method=method,
        density_fitting="none",
        initial_guess=None,
        max_iterations=25,
        energy_tolerance=1.0e-7,
        density_tolerance=1.0e-6,
        screening_tolerance=1.0e-14,
    )
    target = Calculator(
        device="cpu",
        basis="def2-svp",
        basis_representation="spherical",
        method=method,
        density_fitting="cpu" if fitted else "none",
        initial_guess=None,
        max_iterations=100,
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
        screening_tolerance=1.0e-14,
        target_accuracy=PROG_ACCURACY,
    )
    problem = TargetProblem.from_calculator(
        target, H2_PROG_ATOMS, charge=charge, multiplicity=multiplicity
    )
    plan = make_deterministic_hf_plan(
        problem,
        source,
        target,
        H2_PROG_ATOMS,
        charge=charge,
        multiplicity=multiplicity,
        budget=ProgressiveBudget(
            maximum_source_iterations=25,
            maximum_total_iterations=125,
            maximum_estimated_cost_units=5.0,
        ),
        source_estimated_cost_units=1.0,
        target_estimated_cost_units=4.0,
    )
    py_run = run_progressive_hf(
        plan,
        source,
        target,
        H2_PROG_ATOMS,
        charge=charge,
        multiplicity=multiplicity,
    )
    assert py_run.diagnostics["execution_owner"] == "native-v3-cpu"
    assert py_run.source.converged
    assert py_run.target.converged
    assert py_run.target.restart_origin == "basis_projection"
    assert np.isclose(
        py_run.source.energy, sdk["source_energy"], rtol=0.0, atol=1.0e-12
    )
    assert np.isclose(
        py_run.target.energy, sdk["target_energy"], rtol=0.0, atol=1.0e-12
    )
    assert py_run.target.iterations == sdk["target_iterations"]
    assert py_run.target.forces is not None
    assert np.allclose(
        py_run.target.forces.reshape(-1),
        np.asarray(sdk["target_forces"], dtype=float),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    assert py_run.verification is not None
    assert py_run.verification.target_established
    assert py_run.verification.physical_residual_max is not None
    assert py_run.verification.physical_residual_rms is not None
    assert py_run.verification.fixed_density_energy_difference is not None
    assert np.isclose(
        py_run.verification.fixed_density_energy_difference,
        sdk["audit_energy_difference"],
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    assert np.isclose(
        py_run.verification.physical_residual_max,
        sdk["audit_maximum_commutator"],
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    assert np.isclose(
        py_run.verification.physical_residual_rms,
        sdk["audit_rms_commutator"],
        rtol=1.0e-10,
        atol=1.0e-12,
    )
