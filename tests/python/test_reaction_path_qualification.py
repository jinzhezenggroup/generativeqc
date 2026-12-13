"""Qualification tests for unrestricted DFT and composite UCCSD(T)/QZ* reaction paths (#1827)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from benchmarks.reaction_paths import (
    ReactionFrame,
    ReactionPathSpec,
    audit_reaction_path_continuity,
    main,
    reaction_paths,
    run_qzstar_reaction_path,
    run_uks_reaction_path,
)


def test_reaction_path_continuity_auditor_flags_anomalies() -> None:
    """Continuity auditor detects branch collapse, root switches, force/energy jumps, and ref mismatches."""
    clean_frames = [
        {
            "label": "f0",
            "energy": -1.10,
            "forces": [[0.0, 0.0, 0.0], [0.0, 0.0, -0.05]],
            "coordinates_bohr": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]],
            "converged": True,
            "s_squared": 0.0,
            "uks_internal_min_eig": 0.25,
            "root_relation": "initial",
            "same_hamiltonian_diffs": {"dz_uhf_ref_diff": 0.0, "tz_uhf_ref_diff": 0.0},
        },
        {
            "label": "f1",
            "energy": -1.09,
            "forces": [[0.0, 0.0, 0.0], [0.0, 0.0, -0.05]],
            "coordinates_bohr": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.6]],
            "converged": True,
            "s_squared": 0.45,
            "uks_internal_min_eig": 0.15,
            "root_relation": "continued",
            "same_hamiltonian_diffs": {
                "dz_uhf_ref_diff": 1e-13,
                "tz_uhf_ref_diff": 0.0,
            },
        },
    ]
    ok = audit_reaction_path_continuity("synthetic_ok", "uks:pbe0", clean_frames)
    assert ok.passed
    assert not ok.anomalies
    assert ok.max_trapezoid_energy_force_error is not None
    assert ok.max_trapezoid_energy_force_error < 1e-12

    bad_frames = [
        clean_frames[0],
        clean_frames[1],
        {
            "label": "f2_bad",
            "energy": -0.80,  # huge jump inconsistent with force
            "forces": [[0.0, 0.0, 0.0], [0.0, 0.0, -0.05]],
            "coordinates_bohr": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.8]],
            "converged": True,
            "s_squared": 0.0,  # collapsed back to restricted after symmetry breaking
            "uks_internal_min_eig": -0.02,  # unstable root
            "root_relation": "switched",
            "same_hamiltonian_diffs": {"dz_uhf_ref_diff": 1e-4},
        },
    ]
    bad = audit_reaction_path_continuity(
        "synthetic_bad", "uks:pbe0", bad_frames, trapezoid_tolerance=1e-2
    )
    assert not bad.passed
    kinds = {item.kind for item in bad.anomalies}
    assert {
        "unstable_root",
        "root_switch",
        "branch_collapse",
        "same_hamiltonian_mismatch",
        "energy_force_discontinuity",
    } <= kinds


def test_reaction_path_cli_plan_and_output_guard(tmp_path: Path) -> None:
    """Dry-run --plan emits deterministic manifest; raw output inside benchmarks/results is rejected."""
    plan_file = tmp_path / "plan.json"
    rc = main(["--plan", "--output", str(plan_file)])
    assert rc == 0
    payload = json.loads(plan_file.read_text())
    assert payload["mode"] == "plan"
    names = {entry["name"] for entry in payload["paths"]}
    assert {
        "h2_dissociation",
        "hf_dissociation",
        "h_exchange_h3",
        "oh_stretch",
    } <= names

    repo_root = Path(__file__).resolve().parents[2]
    forbidden = repo_root / "benchmarks" / "results" / "forbidden_raw.json"
    with pytest.raises(SystemExit):
        main(["--plan", "--output", str(forbidden)])


@pytest.mark.parametrize("functional", ("pbe", "pbe0", "b3lyp"))
def test_cpu_h2_broken_symmetry_uks_path_and_fd_forces(functional: str) -> None:
    """Semilocal and global-hybrid UKS recover stable broken-symmetry H2 dissociation with FD force parity."""
    full_h2 = reaction_paths()["h2_dissociation"]
    compact_h2 = ReactionPathSpec(
        name=full_h2.name,
        description=full_h2.description,
        charge=full_h2.charge,
        multiplicity=full_h2.multiplicity,
        frames=(
            full_h2.frames[0],
            full_h2.frames[2],
            full_h2.frames[4],
            full_h2.frames[5],
        ),
        fd_atom_index=full_h2.fd_atom_index,
        fd_axis=full_h2.fd_axis,
    )
    report = run_uks_reaction_path(
        compact_h2,
        functional=functional,
        basis="6-31g",
        grid=(16, 8, 16),
        with_fd=True,
        fd_step=1e-4,
    )
    frames = report["frames"]
    assert len(frames) == 4
    # Equilibrium frame stays closed-shell restricted and externally stable.
    assert frames[0]["branch"] == "restricted_closed_shell"
    assert frames[0]["s_squared"] < 1e-6
    assert frames[0]["rks_external_stable"] is True
    # Stretched frame breaks symmetry: RKS externally unstable, UKS internally stable with E_uks < E_rks.
    assert frames[-1]["branch"] == "broken_symmetry_uks"
    assert frames[-1]["rks_external_stable"] is False
    assert frames[-1]["uks_internal_min_eig"] > 0.0
    assert frames[-1]["s_squared"] > 0.5
    assert frames[-1]["symmetry_breaking_lowering"] < -1e-3
    # Analytic UKS forces match central finite differences on both closed-shell and broken-symmetry frames.
    for idx in (0, len(frames) - 1):
        fd = frames[idx]["fd_force_check"]
        assert fd["abs_error"] < 2e-5


def test_cpu_h3_composite_qzstar_energy_and_analytic_forces_match_fd() -> None:
    """Composite UCCSD(T)/QZ* energy and analytic forces match central FD and preserve component provenance."""
    full_h3 = reaction_paths()["h_exchange_h3"]
    compact_h3 = ReactionPathSpec(
        name=full_h3.name,
        description=full_h3.description,
        charge=full_h3.charge,
        multiplicity=full_h3.multiplicity,
        frames=(
            full_h3.frames[1],
            ReactionFrame(
                label="q=-0.25A",
                coordinate_angstrom=-0.25,
                atoms=(
                    ("H", (0.0, 0.0, -0.87 * (1.0 / 0.529177210903))),
                    ("H", (0.0, 0.0, 0.0)),
                    ("H", (0.0, 0.0, 1.12 * (1.0 / 0.529177210903))),
                ),
            ),
            full_h3.frames[2],
        ),
        fd_atom_index=full_h3.fd_atom_index,
        fd_axis=full_h3.fd_axis,
    )
    report = run_qzstar_reaction_path(
        compact_h3,
        bases=("sto-3g", "6-31g", "def2-svp"),
        aux_bases=("sto-3g", "6-31g", "def2-svp"),
        device="cpu",
        density_fitting="cpu_reference",
        representation="spherical",
        memory_budget_bytes=2 * 1024**3,
        with_forces=True,
        with_fd=True,
        fd_step=1e-4,
    )
    assert report["continuity"]["passed"]
    for frame in report["frames"]:
        assert frame["converged"]
        assert set(frame["components"].keys()) == {
            "uccsd_t_dz",
            "uccsd_dz",
            "uccsd_tz",
            "ump2_tz",
            "ump2_qz",
        }
        assert abs(frame["same_hamiltonian_diffs"]["dz_uhf_ref_diff"]) < 1e-10
        assert abs(frame["same_hamiltonian_diffs"]["tz_uhf_ref_diff"]) < 1e-10
        assert frame["forces"] is not None
        assert np.all(np.isfinite(np.asarray(frame["forces"])))
    for idx in (0, 1):
        fd = report["frames"][idx]["fd_force_check"]
        assert fd["abs_error"] < 2e-6


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1"
    or not os.environ.get("SLURM_JOB_ID"),
    reason="requires a finite Slurm GPU allocation",
)
def test_cuda_h3_and_oh_uccsdt_qzstar_match_pyscf_and_fd() -> None:
    """CUDA full_cuda UCCSD(T)/QZ* matches PySCF component-by-component and central FD forces."""
    pytest.importorskip("pyscf")
    h3 = reaction_paths()["h_exchange_h3"]
    h3_sub = ReactionPathSpec(
        name=h3.name,
        description=h3.description,
        charge=h3.charge,
        multiplicity=h3.multiplicity,
        frames=(h3.frames[1], h3.frames[2]),
        fd_atom_index=h3.fd_atom_index,
        fd_axis=h3.fd_axis,
    )
    rep_h3 = run_qzstar_reaction_path(
        h3_sub,
        bases=("cc-pvdz", "cc-pvtz", "cc-pvqz"),
        aux_bases=("cc-pvdz-jkfit", "cc-pvtz-jkfit", "cc-pvqz-jkfit"),
        device="cuda",
        density_fitting="full_cuda",
        with_forces=True,
        with_fd=True,
        with_pyscf=True,
    )
    assert rep_h3["continuity"]["passed"]
    for frame in rep_h3["frames"]:
        assert frame["pyscf_reference"]["composite_abs_error"] < 1e-7
        assert frame["fd_force_check"]["abs_error"] < 2e-6

    oh = reaction_paths()["oh_stretch"]
    oh_sub = ReactionPathSpec(
        name=oh.name,
        description=oh.description,
        charge=oh.charge,
        multiplicity=oh.multiplicity,
        frames=(oh.frames[1], oh.frames[3]),
        fd_atom_index=oh.fd_atom_index,
        fd_axis=oh.fd_axis,
    )
    rep_oh = run_qzstar_reaction_path(
        oh_sub,
        bases=("cc-pvdz", "cc-pvtz", "cc-pvqz*"),
        aux_bases=("cc-pvdz-jkfit", "cc-pvtz-jkfit", "cc-pvqz-jkfit*"),
        device="cuda",
        density_fitting="full_cuda",
        with_forces=True,
        with_fd=True,
        with_pyscf=True,
    )
    assert rep_oh["continuity"]["passed"]
    for frame in rep_oh["frames"]:
        assert frame["pyscf_reference"]["composite_abs_error"] < 1e-7
        assert frame["fd_force_check"]["abs_error"] < 2e-6
