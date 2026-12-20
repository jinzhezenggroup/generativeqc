"""Native optimization CLI contracts; Python is only the test driver."""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path


def invoke(executable: str, xyz: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [executable, "optimize", xyz, *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def main(executable: str, xyz: str) -> None:
    plan = invoke(
        executable,
        xyz,
        "--method",
        "ccsd(t)",
        "--basis",
        "sto-3g",
        "--backend",
        "cpu",
        "--plan-only",
    )
    assert plan.returncode == 0, plan.stderr
    payload = json.loads(plan.stdout)
    assert payload["status"] == "plan_only"
    assert [s["method"] for s in payload["stages"]] == [
        "gfn2-xtb",
        "pbe-rks",
        "rccsd(t)",
    ]
    assert payload["stages"][0]["backend"] == "cpu"
    assert payload["stages"][0]["precision"] == "fp64"
    assert (
        payload["stages"][-1]["force_tolerance"]
        < payload["stages"][0]["force_tolerance"]
    )

    hybrid = invoke(
        executable,
        xyz,
        "--method",
        "pbe0-rks",
        "--backend",
        "cpu",
        "--preopt-basis",
        "sto-3g",
        "--plan-only",
    )
    assert hybrid.returncode == 0, hybrid.stderr
    assert [s["method"] for s in json.loads(hybrid.stdout)["stages"]] == [
        "gfn2-xtb",
        "pbe-rks",
        "pbe0-rks",
    ]

    # A final xTB stage preserves requested backend and precision. Unsupported
    # execution modes must reach native admission rather than be substituted.
    xtb_target = invoke(
        executable,
        xyz,
        "--method",
        "gfn2-xtb",
        "--backend",
        "cuda",
        "--precision",
        "auto",
        "--plan-only",
    )
    assert xtb_target.returncode == 0, xtb_target.stderr
    xtb_plan = json.loads(xtb_target.stdout)["stages"]
    assert len(xtb_plan) == 1 and xtb_plan[0]["backend"] == "cuda"
    assert xtb_plan[0]["precision"] == "auto"
    assert xtb_plan[0]["optional_if_unsupported"] is False

    custom = invoke(
        executable, xyz, "--method", "rhf", "--stages", "rhf", "--plan-only"
    )
    assert custom.returncode == 0, custom.stderr
    assert [s["method"] for s in json.loads(custom.stdout)["stages"]] == ["rhf"]

    bad = invoke(
        executable, xyz, "--method", "rhf", "--stages", "pbe-rks", "--plan-only"
    )
    assert bad.returncode == 2 and "final --stages method" in bad.stderr
    bad = invoke(executable, xyz, "--method", "rhf", "--opt-fmax", "-1")
    assert bad.returncode == 2

    # End-to-end finite native CPU forces, no xTB/CUDA prerequisite.
    result = invoke(
        executable,
        xyz,
        "--method",
        "rhf",
        "--basis",
        "sto-3g",
        "--backend",
        "cpu",
        "--units",
        "bohr",
        "--stages",
        "rhf",
        "--opt-fmax",
        "0.02",
        "--opt-max-steps",
        "80",
        "--json",
    )
    assert result.returncode == 0, result.stderr
    value = json.loads(result.stdout)
    assert value["status"] == "converged"
    assert value["method"] == "rhf"
    assert value["max_force_hartree_per_bohr"] <= 0.02
    assert value["stages"][-1]["status"] == "converged"
    assert value["stages"][-1]["backend"] == "cpu"
    assert value["stages"][-1]["evaluations"] >= 1
    assert len(value["coordinates_bohr"]) == 2

    # The final XYZ is Angstrom and exclusively created, including symlinks.
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "optimized.xyz"
        output_args = (
            "--method",
            "rhf",
            "--basis",
            "sto-3g",
            "--backend",
            "cpu",
            "--units",
            "bohr",
            "--stages",
            "rhf",
            "--opt-fmax",
            "0.02",
            "--json",
        )
        written = invoke(executable, xyz, *output_args, "--output", str(output))
        assert written.returncode == 0, written.stderr
        contents = output.read_text(encoding="utf-8")
        rows = contents.splitlines()
        coordinates = json.loads(written.stdout)["coordinates_bohr"]
        assert int(rows[0]) == len(coordinates) == 2
        for row, atom in zip(rows[2:], coordinates, strict=True):
            fields = row.split()
            assert fields[0] == "1"
            for actual, expected in zip(fields[1:], atom, strict=True):
                assert math.isclose(
                    float(actual), expected / 1.8897261254578281, abs_tol=1e-14
                )
        existing = invoke(executable, xyz, *output_args, "--output", str(output))
        assert existing.returncode == 2 and "refusing to overwrite" in existing.stderr
        assert output.read_text(encoding="utf-8") == contents
        if sys.platform != "win32":
            dangling = Path(directory) / "dangling.xyz"
            referent = Path(directory) / "must-not-create.xyz"
            dangling.symlink_to(referent)
            rejected = invoke(executable, xyz, *output_args, "--output", str(dangling))
            assert rejected.returncode == 2
            assert "refusing to overwrite" in rejected.stderr
            assert dangling.is_symlink() and not referent.exists()

    # Exercise the real native CPU CCSD(T) analytic-gradient owner, rather
    # than only asserting that it appears in the proposed stage plan.
    ccsdt = invoke(
        executable,
        xyz,
        "--method",
        "ccsd(t)",
        "--basis",
        "sto-3g",
        "--backend",
        "cpu",
        "--units",
        "bohr",
        "--stages",
        "ccsd(t)",
        "--opt-fmax",
        "0.05",
        "--json",
    )
    assert ccsdt.returncode == 0, ccsdt.stderr
    ccsdt_value = json.loads(ccsdt.stdout)
    assert ccsdt_value["status"] == "converged"
    assert ccsdt_value["method"] == "rccsd(t)"
    assert ccsdt_value["stages"][-1]["method"] == "rccsd(t)"
    assert ccsdt_value["max_force_hartree_per_bohr"] <= 0.05

    # Constrained optimization CLI contracts (Issue #3784).
    bohr_per_angstrom = 1.8897261254578281
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        water_xyz = tmp / "water.xyz"
        water_xyz.write_text(
            "3\nwater in bohr\nO 0.0 0.0 0.0\nH 1.90 0.0 0.0\nH -0.45 1.80 0.0\n",
            encoding="utf-8",
        )
        h2o2_xyz = tmp / "h2o2.xyz"
        phi0 = math.radians(172.0)
        h2o2_xyz.write_text(
            "4\nh2o2 near +/-180 deg branch cut in bohr\n"
            "H -0.40 1.85 0.0\n"
            "O 0.0 0.0 0.0\n"
            "O 2.75 0.0 0.0\n"
            f"H 3.15 {1.85 * math.cos(phi0):.12f} {1.85 * math.sin(phi0):.12f}\n",
            encoding="utf-8",
        )
        nh2_xyz = tmp / "nh2.xyz"
        nh2_xyz.write_text(
            "3\nopen-shell NH2 radical in bohr\n"
            "N 0.0 0.0 0.0\n"
            "H 2.15 0.0 0.0\n"
            "H -0.50 1.95 0.0\n",
            encoding="utf-8",
        )

        # --plan-only resolves units explicitly (Angstrom default vs --units bohr).
        plan_ang = invoke(
            executable,
            str(water_xyz),
            "--method",
            "rhf",
            "--stages",
            "rhf",
            "--freeze-distance",
            "0,1,1.10",
            "--freeze-angle",
            "1,0,2,115.0",
            "--plan-only",
        )
        assert plan_ang.returncode == 0, plan_ang.stderr
        plan_ang_json = json.loads(plan_ang.stdout)
        assert len(plan_ang_json["constraints"]) == 2
        assert plan_ang_json["constraints"][0]["kind"] == "distance"
        assert plan_ang_json["constraints"][0]["unit"] == "bohr"
        assert math.isclose(
            plan_ang_json["constraints"][0]["target"],
            1.10 * bohr_per_angstrom,
            rel_tol=1e-12,
        )
        assert plan_ang_json["constraints"][1]["kind"] == "angle"
        assert math.isclose(
            plan_ang_json["constraints"][1]["target_deg"], 115.0, abs_tol=1e-12
        )

        # Flag order independence: --freeze-distance before --units bohr uses Bohr.
        plan_bohr = invoke(
            executable,
            str(water_xyz),
            "--method",
            "rhf",
            "--stages",
            "rhf",
            "--freeze-distance",
            "0,1,2.10",
            "--units",
            "bohr",
            "--plan-only",
        )
        assert plan_bohr.returncode == 0, plan_bohr.stderr
        assert math.isclose(
            json.loads(plan_bohr.stdout)["constraints"][0]["target"],
            2.10,
            abs_tol=1e-12,
        )

        # Invalid CLI constraint syntax exits with usage error code 2.
        for bad_args in (
            ("--freeze-distance", "0,0"),
            ("--freeze-distance", "0,1,-1.0"),
            ("--freeze-angle", "1,0,2,180.0"),
        ):
            bad_res = invoke(
                executable,
                str(water_xyz),
                "--method",
                "rhf",
                "--stages",
                "rhf",
                *bad_args,
                "--plan-only",
            )
            assert bad_res.returncode == 2, bad_res.stderr

        # Closed-shell H2O RHF/STO-3G with frozen stretched O-H1 bond (2.15 Bohr).
        h2o_bond = invoke(
            executable,
            str(water_xyz),
            "--method",
            "rhf",
            "--basis",
            "sto-3g",
            "--backend",
            "cpu",
            "--units",
            "bohr",
            "--stages",
            "rhf",
            "--freeze-distance",
            "0,1,2.15",
            "--opt-fmax",
            "0.001",
            "--opt-constraint-tol",
            "1e-6",
            "--json",
        )
        assert h2o_bond.returncode == 0, h2o_bond.stderr
        h2o_val = json.loads(h2o_bond.stdout)
        assert h2o_val["status"] == "converged"
        assert h2o_val["projected_max_force_hartree_per_bohr"] <= 0.001
        assert h2o_val["max_constraint_residual"] <= 1e-6
        assert h2o_val["max_force_hartree_per_bohr"] > 0.01
        c0, c1 = h2o_val["coordinates_bohr"][0], h2o_val["coordinates_bohr"][1]
        r01 = math.dist(c0, c1)
        assert math.isclose(r01, 2.15, abs_tol=1e-6)

        # Closed-shell H2O2 RHF/STO-3G crossing +/-180 deg dihedral branch cut.
        h2o2_tor = invoke(
            executable,
            str(h2o2_xyz),
            "--method",
            "rhf",
            "--basis",
            "sto-3g",
            "--backend",
            "cpu",
            "--units",
            "bohr",
            "--stages",
            "rhf",
            "--freeze-dihedral",
            "0,1,2,3,-175.0",
            "--opt-fmax",
            "0.005",
            "--opt-constraint-tol",
            "1e-6",
            "--json",
        )
        assert h2o2_tor.returncode == 0, h2o2_tor.stderr
        h2o2_val = json.loads(h2o2_tor.stdout)
        assert h2o2_val["status"] == "converged"
        assert h2o2_val["projected_max_force_hartree_per_bohr"] <= 0.005
        assert h2o2_val["max_constraint_residual"] <= 1e-6
        assert abs(h2o2_val["constraints"][0]["residual"]) <= 1e-6

        # Open-shell NH2 radical UHF/STO-3G with frozen N-H1 bond (2.20 Bohr).
        nh2_opt = invoke(
            executable,
            str(nh2_xyz),
            "--method",
            "uhf",
            "--multiplicity",
            "2",
            "--basis",
            "sto-3g",
            "--backend",
            "cpu",
            "--units",
            "bohr",
            "--stages",
            "uhf",
            "--freeze-distance",
            "0,1,2.20",
            "--opt-fmax",
            "0.001",
            "--opt-constraint-tol",
            "1e-6",
            "--json",
        )
        assert nh2_opt.returncode == 0, nh2_opt.stderr
        nh2_val = json.loads(nh2_opt.stdout)
        assert nh2_val["status"] == "converged"
        assert nh2_val["stages"][-1]["steps"] > 0
        assert nh2_val["projected_max_force_hartree_per_bohr"] <= 0.001
        assert nh2_val["max_constraint_residual"] <= 1e-6
        assert nh2_val["max_force_hartree_per_bohr"] > 0.02
        assert math.isclose(
            math.dist(nh2_val["coordinates_bohr"][0], nh2_val["coordinates_bohr"][1]),
            2.20,
            abs_tol=1e-6,
        )

        # Fail-closed CLI regressions: near-linear, redundant, infeasible, non-converged.
        never_written = tmp / "must_not_exist.xyz"
        for fail_args, needle in (
            (("--freeze-angle", "1,0,2,179.5"), "near-linear"),
            (
                ("--freeze-distance", "0,1,1.8", "--freeze-distance", "1,0,1.8"),
                "redundant",
            ),
            (
                (
                    "--freeze-distance",
                    "0,1,1.5",
                    "--freeze-distance",
                    "0,2,1.5",
                    "--freeze-distance",
                    "1,2,4.0",
                ),
                "triangle inequality",
            ),
            (
                (
                    "--freeze-distance",
                    "0,1,2.15",
                    "--opt-max-steps",
                    "1",
                    "--opt-max-step",
                    "1e-5",
                    "--opt-fmax",
                    "1e-6",
                ),
                "step budget",
            ),
        ):
            failed = invoke(
                executable,
                str(water_xyz),
                "--method",
                "rhf",
                "--basis",
                "sto-3g",
                "--backend",
                "cpu",
                "--units",
                "bohr",
                "--stages",
                "rhf",
                *fail_args,
                "--output",
                str(never_written),
                "--json",
            )
            assert failed.returncode != 0, f"expected failure for {fail_args}"
            assert needle in failed.stderr.lower(), failed.stderr
            assert not never_written.exists()


if __name__ == "__main__":
    main(*sys.argv[1:])
