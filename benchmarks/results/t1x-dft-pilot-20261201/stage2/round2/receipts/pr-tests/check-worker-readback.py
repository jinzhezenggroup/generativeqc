"""Exercise ordinary-worker reporting with the archived tune trace and host fixtures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
ROUND = HERE.parents[1]
TRACE = HERE.parent / "packed-retained-modes" / "worker"
REPORT = ROUND / "notebook-prep" / "final-route-report.py"
WORKER = ROUND.parents[1] / "stream" / "dft_stream.py"


def ordinary(row):
    trace = row["execution"]
    flags = row["engaged"]
    owners = trace["owners"]
    panel = trace["erf_force_panels"]
    selection = {
        # This is a host fixture built from the archived in-envelope tune controls.
        "compact_range_df_eligible": True,
        "full_range_storage": owners["full_range"]["value_storage"],
        "erf_storage": owners["erf"]["value_storage"],
        "full_range_packed_by_policy": flags["a_full_range_selected"],
        "erf_packed_by_policy": flags["a_erf_selected"],
        "df_erf_response_refused": False,
        "capacity_spectral_panel": flags["b_capacity_sized_panel"],
        "erf_force_panel": panel[0],
        "scf_tile_points": trace["scf_tile"],
        "force_tile_points": trace["force_tile"],
        "compact_xc_eligible": bool(trace["tile_policy"]["compact_fitted_range_eligible"]),
        "compact_xc_force_matched": flags["c_matched_force_tile"],
        "compact_xc_descended": flags["c_descent_below_8192"],
        "exact_erf_actions": trace["total_erf_actions"],
        "geometry_rys_actions": trace["geometry_rys_actions"],
        "gpu_replay_erf_actions": trace["exact_gpu_replay_actions"],
        "xc_builds": trace["physical_xc_builds"],
        "indexed_xc_builds": trace["indexed_physical_builds"],
        "occupied_xc_provisional_builds": trace["occupied_xc_provisional"],
        "warm_energy_rebase_builds": trace["warm_energy_rebase_builds"],
    }
    return {**{name: row[name] for name in ("id", "status", "fock_builds", "role")},
            "native_ks_execution": selection}


def dump(path, data):
    path.write_text(json.dumps(data) + "\n")


def main(output):
    rows = {level: [json.loads(line) for line in (TRACE / f"l{level}-readback.jsonl")
                     .read_text().splitlines()] for level in (3, 5)}
    first = rows[3][0]
    build = {
        "revision": first["source_revision"],
        "library_sha256": first["library_sha256"],
        "native_source_identity": first["native_source_identity"],
        "worker_sha256": hashlib.sha256(WORKER.read_bytes()).hexdigest(),
        "fixture_only": True,
    }
    with tempfile.TemporaryDirectory(prefix="gqc-counter-fixture-") as temp:
        root = Path(temp)
        dump(root / "build.json", build)
        inventory = []
        run_dirs = []

        def add_run(method, jk, level, records):
            run = root / f"{method}-{jk}-l{level}"
            run.mkdir()
            dump(run / "summary.json", {
                "engine": "gqc", "jk": jk, "method": method, "settings": {"grid": f"treutler({level})"},
                "script_sha256": build["worker_sha256"], "library_sha256": build["library_sha256"],
            })
            (run / "records.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records)
            )
            inventory.append({"method": method, "arm": f"gqc-{jk}", "level": level,
                              "production_ids": [record["id"] for record in records]})
            run_dirs.append(run)
            return run

        for level, trace_rows in rows.items():
            add_run(first["method"], "df", level, [ordinary(row) for row in trace_rows])
        template = ordinary(first)["native_ks_execution"]
        xc = template["xc_builds"]
        exact_fields = {
            **template, "erf_storage": None, "erf_packed_by_policy": False,
            "erf_force_panel": None, "capacity_spectral_panel": False,
            "compact_xc_eligible": False, "compact_xc_force_matched": False,
            "scf_tile_points": 4096, "force_tile_points": 1024,
            "indexed_xc_builds": 0, "occupied_xc_provisional_builds": 0,
            "exact_erf_actions": xc,
        }

        def fake(name, fields):
            return {"id": f"synthetic:{name}", "role": "production", "status": "returned",
                    "fock_builds": xc + fields["warm_energy_rebase_builds"],
                    "native_ks_execution": fields}

        exact = fake("df-exact", {**exact_fields, "df_erf_response_refused": True,
                                 "gpu_replay_erf_actions": xc})
        descended = fake("df-descent", {**template, "scf_tile_points": 4096,
                                       "force_tile_points": 4096, "indexed_xc_builds": 0,
                                       "compact_xc_descended": True, "warm_energy_rebase_builds": 1})
        direct = fake("direct-geometry", {**exact_fields, "full_range_storage": None,
                                         "full_range_packed_by_policy": False,
                                         "compact_range_df_eligible": False,
                                         "geometry_rys_actions": xc})
        run = add_run("synthetic", "df", 3, [exact, descended])
        add_run("synthetic", "direct", 3, [direct])
        inventory.append({"method": "synthetic", "arm": "gpu4pyscf-direct", "level": 3,
                          "production_ids": [direct["id"]]})
        dump(root / "inventory.json", inventory)
        command = [sys.executable, str(REPORT), "--worker-records", *map(str, run_dirs),
                   "--build-identity", str(root / "build.json"), "--inventory",
                   str(root / "inventory.json"), "--cohort", "addendum12-host-fixture",
                   "--out", str(output)]
        subprocess.run(command, check=True)
        result = json.loads(output.read_text())
        expected = json.loads((TRACE / "counts.json").read_text())
        by_group = {(row["method"], row["arm"], row["level"]): row for row in result}
        for trace in expected:
            report = by_group[trace["method"], trace["arm"], trace["level"]]
            assert report["record_observed"] == trace["trace_observed"]
            assert all(report["counts"][key] == value for key, value in trace["counts"].items())
            for key in ("physical_fock_builds_observed", "physical_xc_builds_observed",
                        "warm_energy_rebase_builds_observed", "indexed_xc_builds_observed",
                        "occupied_xc_provisional_builds_observed"):
                assert report[key] == trace[key], key
        synthetic_df = by_group["synthetic", "gqc-df", 3]
        for key in ("df_erf_response_refused", "df_retained_exact_erf",
                    "c_descent_below_8192", "c_force_below_8192"):
            assert synthetic_df["counts"][key] == {"engaged": 1, "not_engaged": 1}, key
        assert synthetic_df["warm_energy_rebase_builds_observed"] == 1
        assert by_group["synthetic", "gqc-direct", 3]["counts"]["direct_geometry_rys"]["engaged"] == 1
        assert synthetic_df["not_engaged_by_envelope"]["b_capacity_sized_panel"] == {
            "outside_envelope": 0, "inside_envelope_declined": 1,
        }
        assert by_group["synthetic", "gqc-direct", 3]["not_engaged_by_envelope"]["b_capacity_sized_panel"] == {
            "outside_envelope": 1, "inside_envelope_declined": 0,
        }
        assert by_group["synthetic", "gpu4pyscf-direct", 3]["counts"] is None
        print("PASS: both archived grids, synthetic exact replay, descent, warm rebase and Direct")

        failed = {"id": exact["id"], "role": "production", "status": "failed"}
        unknown = {name: value for name, value in descended.items() if name != "native_ks_execution"}
        (run / "records.jsonl").write_text(json.dumps(failed) + "\n" + json.dumps(unknown) + "\n")
        missing = root / "missing.json"
        failure = subprocess.run([*command[:-1], str(missing)], text=True, capture_output=True)
        assert failure.returncode == 1 and "incomplete native route coverage" in failure.stderr
        missing_report = next(
            row for row in json.loads(missing.read_text()) if row["method"] == "synthetic"
            and row["arm"] == "gqc-df"
        )
        assert missing_report["record_observed"] == 0 and missing_report["non_returns"] == 1
        assert len(missing_report["record_missing"]) == 2 and not missing_report["counts"]
        print("PASS: missing and non-returned selections are emitted separately from non-engagement")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
