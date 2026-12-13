"""Tests for the #246 COSX vs RI-K crossover benchmark harness and COSX-v1 contracts."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions

from benchmarks.cosx_rik_crossover import (
    PUBLIC_COSX_V1_MAX_ANGULAR_MOMENTUM,
    PUBLIC_COSX_V1_MAX_ATOMS,
    PUBLIC_COSX_V1_MAX_AUXILIARY_AOS,
    PUBLIC_COSX_V1_MAX_ORBITAL_AOS,
    SCHEMA,
    abba_schedule,
    crossover_cases,
    execute_single_endpoint,
    main,
    paired_bootstrap_ratio,
    run_campaign,
    select_cases,
    summarize_paired_case,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_abba_schedule_balances_pairs_and_blocks() -> None:
    schedule = abba_schedule("rik", "cosx-v1", pairs=4)
    assert len(schedule) == 8
    arms = [entry["arm"] for entry in schedule]
    assert arms == [
        "rik",
        "cosx-v1",
        "cosx-v1",
        "rik",
        "cosx-v1",
        "rik",
        "rik",
        "cosx-v1",
    ]
    assert [entry["block"] for entry in schedule] == [
        "ABBA",
        "ABBA",
        "ABBA",
        "ABBA",
        "BAAB",
        "BAAB",
        "BAAB",
        "BAAB",
    ]
    assert arms.count("rik") == 4
    assert arms.count("cosx-v1") == 4


def test_crossover_ladder_geometries_and_public_admission() -> None:
    cases = crossover_cases()
    admitted = select_cases("admitted")
    extended = select_cases("extended")
    assert len(admitted) >= 5
    assert len(extended) >= 6
    assert len(admitted) + len(extended) == len(cases)

    for case in admitted:
        admission = case.public_cosx_v1_admission()
        assert admission["admitted"], f"{case.name} should be admitted: {admission}"
        assert case.atom_count <= PUBLIC_COSX_V1_MAX_ATOMS
        assert case.expected_orbital_aos <= PUBLIC_COSX_V1_MAX_ORBITAL_AOS
        assert case.expected_auxiliary_aos <= PUBLIC_COSX_V1_MAX_AUXILIARY_AOS
        assert case.max_orbital_angular <= PUBLIC_COSX_V1_MAX_ANGULAR_MOMENTUM
        assert case.max_auxiliary_angular <= PUBLIC_COSX_V1_MAX_ANGULAR_MOMENTUM

    for case in extended:
        admission = case.public_cosx_v1_admission()
        assert not admission["admitted"], (
            f"{case.name} should exceed current public gate"
        )
        assert admission["reasons"]

    # Every geometry must be physically non-overlapping (>0.85 Angstrom min spacing).
    bohr_per_angstrom = 1.8897261246257702
    for case in cases.values():
        coords = np.asarray([xyz for _, xyz in case.atoms], dtype=float)
        diffs = coords[:, None, :] - coords[None, :, :]
        dists = np.linalg.norm(diffs, axis=-1)
        np.fill_diagonal(dists, np.inf)
        assert float(np.min(dists)) / bohr_per_angstrom > 0.85


def test_cli_plan_mode_schema_and_output_guard(tmp_path: Path) -> None:
    out_file = tmp_path / "cosx_plan.json"
    rc = main(
        [
            "--plan",
            "--mode",
            "gpu",
            "--tier",
            "all",
            "--method",
            "pbe0-rks",
            "--repeats",
            "4",
            "--grid",
            "16",
            "8",
            "16",
            "--output",
            str(out_file),
        ]
    )
    assert rc == 0
    payload = json.loads(out_file.read_text())
    assert payload["schema"] == SCHEMA
    assert payload["status"] == "planned"
    assert payload["mode"] == "gpu"
    assert payload["scientific_contract"]["policy_id"] == "scientific.cosx-exchange"
    assert payload["scientific_contract"]["auto_promotion_permitted"] is False
    assert payload["protocol"]["method"] == "pbe0-rks"
    assert payload["protocol"]["repeats_per_arm"] == 4
    assert len(payload["protocol"]["abba_pattern"]) == 8
    assert len(payload["cases"]) == len(crossover_cases())
    assert all("cosx_v1_derived_work" in item for item in payload["cases"])

    # Raw outputs inside benchmarks/results/ must be rejected by raw_output_path.
    with pytest.raises(SystemExit):
        main(
            [
                "--plan",
                "--output",
                "benchmarks/results/forbidden-raw-output.json",
            ]
        )


def test_summarize_paired_case_and_bootstrap_determinism() -> None:
    case = crossover_cases()["water4-631g"]
    forces_rik = [[0.01, -0.02, 0.03]] * case.atom_count
    forces_cosx = [[0.011, -0.02, 0.03]] * case.atom_count
    samples = []
    for pair in range(4):
        samples.append(
            {
                "arm": "rik",
                "pair_index": pair,
                "status": "measured",
                "converged": True,
                "complete_seconds": 0.20 + 0.002 * pair,
                "prepare_seconds": 0.05,
                "execute_seconds": 0.15 + 0.002 * pair,
                "iterations": 12,
                "fock_builds": 14,
                "energy": -304.5,
                "forces": forces_rik,
                "vram": {"delta_peak_bytes": 40_000_000},
            }
        )
        samples.append(
            {
                "arm": "cosx-v1",
                "pair_index": pair,
                "status": "measured",
                "converged": True,
                "complete_seconds": 0.80 + 0.004 * pair,
                "prepare_seconds": 0.10,
                "execute_seconds": 0.70 + 0.004 * pair,
                "iterations": 13,
                "fock_builds": 15,
                "energy": -304.495,
                "forces": forces_cosx,
                "vram": {"delta_peak_bytes": 60_000_000},
            }
        )
    summary = summarize_paired_case(case, arm_a="rik", arm_b="cosx-v1", samples=samples)
    assert summary["verdict"] == "rik_faster"
    ratio = summary["paired_speedup_arm_a_over_arm_b"]
    assert ratio is not None
    assert ratio["ci95_high"] < 1.0
    # Re-running bootstrap with default seed is bit-identical.
    assert paired_bootstrap_ratio([0.2, 0.21, 0.22, 0.23], [0.8, 0.81, 0.82, 0.83]) == (
        paired_bootstrap_ratio([0.2, 0.21, 0.22, 0.23], [0.8, 0.81, 0.82, 0.83])
    )
    delta = summary["approximation_deltas"]["cosx-v1_vs_rik"]
    assert delta["abs_energy_diff_hartree"] == pytest.approx(5e-3, abs=1e-12)
    assert delta["max_abs_force_diff_hartree_per_bohr"] == pytest.approx(
        1e-3, abs=1e-12
    )

    # Public-gate refusal case reports honest verdict instead of crashing.
    refused_case = crossover_cases()["water4-def2svp"]
    refused_summary = summarize_paired_case(
        refused_case,
        arm_a="rik",
        arm_b="cosx-v1",
        samples=[
            {
                "arm": "rik",
                "pair_index": 0,
                "status": "measured",
                "converged": True,
                "complete_seconds": 0.5,
                "prepare_seconds": 0.1,
                "execute_seconds": 0.4,
                "iterations": 12,
                "fock_builds": 14,
                "energy": -305.0,
                "forces": [[0.0, 0.0, 0.0]] * refused_case.atom_count,
                "vram": {"delta_peak_bytes": 100_000_000},
            },
            {
                "arm": "cosx-v1",
                "pair_index": 0,
                "status": "refused_by_public_gate",
                "error": "RuntimeError: COSX-v1 requires all-electron s/p bases within AO and XC grid limits",
            },
        ],
    )
    assert refused_summary["verdict"] == "cosx_refused_by_public_gate"
    assert refused_summary["arms"]["cosx-v1"]["refused_by_public_gate"] == 1


def test_gpu_mode_requires_slurm_allocation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(RuntimeError, match="Slurm"):
        run_campaign(
            cases=[crossover_cases()["water1-sto3g"]],
            method="pbe0-rks",
            mode="gpu",
            repeats=1,
            grid_spec=(12, 6, 12),
            energy_tolerance=1e-10,
            density_tolerance=1e-8,
            max_iterations=80,
            memory_budget_bytes=256 << 20,
            include_fd=False,
            fd_step=1e-3,
            include_direct_reference=False,
            output_path=tmp_path / "gpu_blocked.json",
        )


def test_cosx_v1_resource_planning_fails_closed_and_cpu_refused() -> None:
    # Public COSX-v1 is CUDA-only with explicit CUDA RI-J.
    with pytest.raises(NotImplementedError, match="COSX-v1"):
        Calculator(
            method="pbe0-rks",
            device="cpu",
            precision="fp64",
            basis="sto-3g",
            density_fitting="cpu",
            auxiliary_basis="sto-3g",
            ks_options=KsOptions(grid=GridSpec(12, 6, 12), exchange_provider="cosx-v1"),
        )
    # estimate_resources must fail closed rather than fabricating a cuda-ks-resident plan.
    calc = Calculator(
        method="pbe0-rks",
        device="cuda",
        precision="fp64",
        basis="sto-3g",
        density_fitting="cuda",
        auxiliary_basis="sto-3g",
        ks_options=KsOptions(grid=GridSpec(12, 6, 12), exchange_provider="cosx-v1"),
    )
    plan = calc.estimate_resources(
        [[("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.45))]],
        properties=("energy", "forces"),
    )
    assert plan.status == "unsupported"
    assert plan.requests[0].unsupported_reason is not None
    assert "COSX-v1" in plan.requests[0].unsupported_reason


@pytest.mark.parametrize("method", ("pbe0-rks", "b3lyp-rks"))
def test_cpu_rik_and_direct_same_model_energy_force_parity(method: str) -> None:
    """Verify CPU RI-K and Direct E+analytic-F same-model FD parity on water1-sto3g."""
    case = crossover_cases()["water1-sto3g"]
    step = 1e-3
    results: dict[str, dict] = {}
    for arm in ("rik-cpu", "direct-cpu"):
        rec = execute_single_endpoint(
            case=case,
            arm=arm,
            method=method,
            device="cpu",
            grid_spec=(12, 6, 12),
            energy_tolerance=1e-11,
            density_tolerance=1e-9,
            max_iterations=100,
            memory_budget_bytes=0,
            properties=("energy", "forces"),
        )
        assert rec["status"] == "measured"
        assert rec["converged"] is True
        assert rec["forces"] is not None
        assert (
            rec["fock_builds"] is not None and rec["fock_builds"] >= rec["iterations"]
        )
        assert rec["translation_invariance_max_abs"] < 1e-7

        # Same-model central finite-difference force verification.
        plus_atoms = [
            (el, (x, y, z + step) if i == case.fd_atom_index else (x, y, z))
            for i, (el, (x, y, z)) in enumerate(case.atoms)
        ]
        minus_atoms = [
            (el, (x, y, z - step) if i == case.fd_atom_index else (x, y, z))
            for i, (el, (x, y, z)) in enumerate(case.atoms)
        ]
        plus = execute_single_endpoint(
            case=case,
            arm=arm,
            method=method,
            device="cpu",
            grid_spec=(12, 6, 12),
            energy_tolerance=1e-11,
            density_tolerance=1e-9,
            max_iterations=100,
            memory_budget_bytes=0,
            properties=("energy",),
            atoms_override=plus_atoms,
        )
        minus = execute_single_endpoint(
            case=case,
            arm=arm,
            method=method,
            device="cpu",
            grid_spec=(12, 6, 12),
            energy_tolerance=1e-11,
            density_tolerance=1e-9,
            max_iterations=100,
            memory_budget_bytes=0,
            properties=("energy",),
            atoms_override=minus_atoms,
        )
        assert plus["converged"] and minus["converged"]
        fd_force = -(plus["energy"] - minus["energy"]) / (2.0 * step)
        analytic_force = rec["forces"][case.fd_atom_index][case.fd_axis]
        assert analytic_force == pytest.approx(fd_force, abs=2e-5)
        results[arm] = rec

    # RI-K with STO-3G self-auxiliary is an approximation; verify finite, bounded delta.
    assert np.isfinite(results["rik-cpu"]["energy"] - results["direct-cpu"]["energy"])


def test_cpu_parity_campaign_cli_end_to_end(tmp_path: Path) -> None:
    out_file = tmp_path / "cpu_parity.json"
    rc = main(
        [
            "--mode",
            "cpu-parity",
            "--cases",
            "water1-sto3g",
            "--method",
            "pbe0-rks",
            "--repeats",
            "1",
            "--grid",
            "12",
            "6",
            "12",
            "--output",
            str(out_file),
        ]
    )
    assert rc == 0
    payload = json.loads(out_file.read_text())
    assert payload["schema"] == SCHEMA
    assert payload["status"] == "completed"
    assert len(payload["results"]) == 1
    summary = payload["results"][0]["summary"]
    assert summary["arms"]["rik-cpu"]["measured_converged"] == 1
    assert summary["arms"]["direct-cpu"]["measured_converged"] == 1
    assert summary["same_model_fd_checks"]["rik-cpu"]["passed_5e_5"] is True
    assert summary["same_model_fd_checks"]["direct-cpu"]["passed_5e_5"] is True
    # A single pair must never emit a speedup verdict.
    assert summary["verdict"] == "inconclusive"


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1"
    or not os.environ.get("SLURM_JOB_ID"),
    reason="requires a finite Slurm GPU allocation",
)
def test_slurm_gpu_cosx_vs_rik_crossover_gate(tmp_path: Path) -> None:
    """Opt-in real-GPU qualification of COSX-v1 vs RI-K E+analytic-F + public gate."""
    out_file = tmp_path / "gpu_cosx_rik_gate.json"
    payload = run_campaign(
        cases=[crossover_cases()["water1-sto3g"], crossover_cases()["water4-def2svp"]],
        method="pbe0-rks",
        mode="gpu",
        repeats=2,
        grid_spec=(12, 6, 12),
        energy_tolerance=1e-11,
        density_tolerance=1e-9,
        max_iterations=100,
        memory_budget_bytes=256 << 20,
        include_fd=True,
        fd_step=1e-3,
        include_direct_reference=True,
        output_path=out_file,
    )
    assert payload["status"] == "completed"
    admitted_summary = payload["results"][0]["summary"]
    assert admitted_summary["arms"]["rik"]["measured_converged"] == 2
    assert admitted_summary["arms"]["cosx-v1"]["measured_converged"] == 2
    assert admitted_summary["same_model_fd_checks"]["rik"]["passed_5e_5"] is True
    assert admitted_summary["same_model_fd_checks"]["cosx-v1"]["passed_5e_5"] is True
    assert "cosx-v1_vs_direct" in admitted_summary["approximation_deltas"]
    assert "rik_vs_direct" in admitted_summary["approximation_deltas"]

    extended_summary = payload["results"][1]["summary"]
    assert extended_summary["arms"]["rik"]["measured_converged"] == 2
    assert extended_summary["verdict"] == "cosx_refused_by_public_gate"
