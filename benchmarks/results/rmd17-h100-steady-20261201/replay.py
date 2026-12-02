"""Verify stream hashes, reproduce the pilot analysis and check the frozen H100 comparison."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import lzma
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def read_json(path):
    return json.loads(path.read_bytes())


def checked_report(pilot, root, name, entry):
    """Verify the stored XZ and the exact original report before using it."""
    path = root / (name + ".xz")
    packed = pilot.verified(path.read_bytes(), entry["published"], path.name)
    return json.loads(pilot.verified(lzma.decompress(packed), entry["expanded"], name))


def checked_bundle(pilot, root, family, directory):
    entry = read_json(root / "streams.json")["bundles"][family]
    data = (root / family / "streams.json.xz").read_bytes()
    runs = json.loads(lzma.decompress(pilot.verified(data, entry["published"], family)))
    if runs.keys() != entry["runs"].keys():
        raise ValueError(f"{family} streams differ from the hash index")
    for name, run in runs.items():
        summary = run["summary"]
        if (
            name != f"{summary['molecule']}-{summary['engine']}"
            or not name.replace("-", "").isalnum()
        ):
            raise ValueError(f"Unexpected stream {name}")
        for member, raw in pilot.member_bytes(run).items():
            path = f"{name}/{member}"
            verified = pilot.verified(
                raw, entry["runs"][name][member]["published"], path
            )
            if directory is not None:
                pilot.write(directory, path, verified)
    return runs


def force_difference(left, right):
    return max(
        abs(a - b)
        for atom_a, atom_b in zip(left, right, strict=True)
        for a, b in zip(atom_a, atom_b, strict=True)
    )


def differences(rows, references):
    pairs = list(zip(rows, references, strict=True))
    return (
        max(abs(a["energy"] - b["energy"]) for a, b in pairs),
        max(
            force_difference(a["forces_eh_per_bohr"], b["forces_eh_per_bohr"])
            for a, b in pairs
        ),
    )


def check_run(run, ids, pilot_summary):
    summary = run["summary"]
    production = run["records"][:-1]
    repeat = run["records"][-1]
    assert [row["id"] for row in production] == ids and len(ids) == len(set(ids)) == 50
    assert repeat["role"] == "repeat-first" and repeat["id"] == ids[0]
    assert all(row["role"] == "production" for row in production)
    assert all(row["passed"] and row["status"] == "returned" for row in run["records"])
    assert summary["chain"] == dict.fromkeys(
        ("sampled", "returned", "converged", "passed_qc"), 50
    )
    for key in (
        "ids_file_sha256",
        "geometries_sha256",
        "orbital_basis_sha256",
        "aux_basis_sha256",
        "gates",
        "settings",
        "threads",
    ):
        assert summary[key] == pilot_summary[key], (
            summary["molecule"],
            summary["engine"],
            key,
        )
    assert (
        summary["ids_file_sha256"]
        == hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
    )
    steady = 49 / (sum(row["seconds"] for row in production[1:]) / 3600)
    assert math.isclose(steady, summary["labels_per_gpu_hour_steady"], rel_tol=1e-13)
    assert math.isclose(
        50 / (summary["end_to_end_seconds"] / 3600),
        summary["labels_per_gpu_hour_end_to_end"],
        rel_tol=1e-13,
    )
    repeat_energy, repeat_force = differences([production[0]], [repeat])
    assert repeat_energy == abs(summary["repeat_first"]["energy_diff"])
    assert repeat_force == summary["repeat_first"]["force_max_diff"]
    return production, repeat_energy, repeat_force


def pair_summary(left, right, bounds):
    errors = [
        (a["id"], *differences([a], [b])) for a, b in zip(left, right, strict=True)
    ]
    assert [a["id"] for a in left] == [b["id"] for b in right] and len(errors) == 50
    assert all(math.isfinite(e) and math.isfinite(f) for _, e, f in errors)
    return {
        "energy_eh": max(e for _, e, _ in errors),
        "force_eh_bohr": max(f for _, _, f in errors),
        "over_limit_ids": [
            i
            for i, e, f in errors
            if e > bounds["energy_eh"] or f > bounds["force_eh_bohr"]
        ],
    }


def main(root, pilot_root):
    spec = importlib.util.spec_from_file_location(
        "pilot_compaction", pilot_root / "compact_records.py"
    )
    pilot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pilot)
    reports = read_json(root / "streams.json")["files"]
    checked_report(pilot, root, "diagnostics.json", reports["diagnostics.json"])
    reference = checked_bundle(pilot, pilot_root, "v2/measure-v2", None)
    manifest = json.loads(
        lzma.decompress((pilot_root / "manifest-v1.json.xz").read_bytes())
    )["molecules"]
    frozen = read_json(root / "verification.json")
    provenance = read_json(root / "provenance.json")["sources"]
    controls = checked_bundle(pilot, root, "parent-control", None)
    parent_report = read_json(root / "parent-verification.json")
    bounds = provenance["parent-control"]["run"]["preselected_parent_limits"]
    assert (
        bounds
        == parent_report["bounds"]
        == {
            "energy_eh": frozen["bounds"]["prior_gqc_energy_eh"],
            "force_eh_bohr": frozen["bounds"]["prior_gqc_force_eh_bohr"],
        }
    )
    assert (
        parent_report["parent"]
        == provenance["baseline"]["source"]["revision"]
        == provenance["parent-control"]["source"]["revision"]
    )
    assert parent_report["candidate"] == provenance["candidate"]["source"]["revision"]
    assert (
        parent_report["historical"]
        == read_json(pilot_root / "v2/source.json")["revision"]
    )
    assert set(controls) == {f"{m}-gqc" for m in manifest} and len(controls) == 10
    failures = []
    with tempfile.TemporaryDirectory() as temporary:
        for family, expected in (
            ("baseline", {"aspirin", "azobenzene"}),
            ("candidate", set(manifest)),
        ):
            directory = Path(temporary) / family
            runs = checked_bundle(pilot, root, family, directory)
            assert set(runs) == {
                f"{m}-{engine}" for m in expected for engine in ("gqc", "gpu4pyscf")
            }
            name = f"{family}/analysis.json"
            analysis = checked_report(pilot, root, name, reports[name])["molecules"]
            assert {m for m, arms in analysis.items() if arms} == expected
            replay = directory / "replay.json"
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    pilot_root / "stream/stream_analyze.py",
                    directory,
                    "-",
                    replay,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            source = provenance[family]
            for mol, row in read_json(replay)["molecules"].items():
                arms = {}
                ids = [sample["id"] for sample in manifest[mol]["blocks"]["measure"]]
                for engine in ("gqc", "gpu4pyscf"):
                    name = f"{mol}-{engine}"
                    arms[engine] = check_run(
                        runs[name], ids, reference[name]["summary"]
                    )
                    measured = dict(analysis[mol][engine])
                    assert measured.pop("vs_labels")["n"] == len(ids)
                    assert row[engine] == measured
                assert (
                    source["library_sha256"]
                    == runs[f"{mol}-gqc"]["summary"]["library_sha256"]
                )
                assert (
                    row["gqc_minus_gpu4pyscf"] == analysis[mol]["gqc_minus_gpu4pyscf"]
                )
                ratios = {
                    regime: row["gqc"]["labels_per_gpu_hour_" + regime]
                    / row["gpu4pyscf"]["labels_per_gpu_hour_" + regime]
                    for regime in ("steady", "end_to_end")
                }
                assert ratios == source["run"]["ratios"][mol]
                if family == "candidate":
                    left, right = arms["gqc"], arms["gpu4pyscf"]
                    cross_e, cross_f = differences(left[0], right[0])
                    prior_e, prior_f = differences(
                        left[0], reference[f"{mol}-gqc"]["records"][:-1]
                    )
                    observed = {
                        "cross_energy_eh": cross_e,
                        "cross_force_eh_bohr": cross_f,
                        "prior_gqc_energy_eh": prior_e,
                        "prior_gqc_force_eh_bohr": prior_f,
                        "repeat_energy_eh": max(left[1], right[1]),
                        "repeat_force_eh_bohr": max(left[2], right[2]),
                    }
                    assert observed == frozen["molecules"][mol]
                    for key, value in observed.items():
                        if not math.isfinite(value) or value > frozen["bounds"][key]:
                            failures.append([mol, key, value, frozen["bounds"][key]])
                    name = f"{mol}-gqc"
                    parent_rows, repeat_e, repeat_f = check_run(
                        controls[name], ids, reference[name]["summary"]
                    )
                    assert (
                        repeat_e <= frozen["bounds"]["repeat_energy_eh"]
                        and repeat_f <= frozen["bounds"]["repeat_force_eh_bohr"]
                    )
                    assert (
                        controls[name]["summary"]["library_sha256"]
                        == provenance["parent-control"]["library_sha256"]
                    )
                    old_rows = reference[name]["records"][:-1]
                    comparisons = {
                        "candidate_vs_parent": pair_summary(
                            left[0], parent_rows, bounds
                        ),
                        "parent_vs_historical": pair_summary(
                            parent_rows, old_rows, bounds
                        ),
                        "candidate_vs_historical": pair_summary(
                            left[0], old_rows, bounds
                        ),
                    }
                    assert comparisons == parent_report["molecules"][mol]
                    assert not comparisons["candidate_vs_parent"]["over_limit_ids"]
                    assert set(
                        comparisons["candidate_vs_historical"]["over_limit_ids"]
                    ) <= set(comparisons["parent_vs_historical"]["over_limit_ids"])
                    assert ratios == frozen["ratios"][mol] and min(ratios.values()) > 1
                print(
                    f"{family:9s} {mol:13s} steady {ratios['steady']:.3f}  end-to-end {ratios['end_to_end']:.3f}"
                )
    assert len(frozen["ratios"]) == 10 and frozen["all_ten_lead"]
    assert sorted(failures) == sorted(frozen["failures"])
    assert frozen["all_accuracy_gates_passed"] == (not failures)
    assert all(key.startswith("prior_gqc_") for _, key, _, _ in failures)
    assert all(
        parent_report[key]
        for key in (
            "all_matched_parent_passed",
            "all_historical_exceptions_reproduced_by_parent",
            "all_cross_engine_and_repeat_passed",
            "all_ten_lead",
        )
    )
    print(
        f"500 matched parent labels passed. Historical release exceeded its supplemental bound on {len(failures)} molecule/observable pairs."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--root", type=Path, default=here)
    parser.add_argument(
        "--pilot", type=Path, default=here.parent / "rmd17-pilot-20261129"
    )
    args = parser.parse_args()
    main(args.root, args.pilot)
