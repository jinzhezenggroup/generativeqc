"""Join the rebased engagement receipt to the archived D10 factor/force traces."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path


def read(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        return json.load(stream)


def owners(materialized, field):
    rows = [record[field] for record in materialized]
    return rows if len(rows) == 2 else [*rows, None]


def new_erf_kernels(before, after):
    keys = ("screening_shell_enabled", "screening_shell_tasks_skipped", "metric_derivative_shell_panels")
    old = {key: sum(item.get(key, 0) for item in before) for key in keys}
    new = {key: sum(item.get(key, 0) for item in after) for key in keys}
    return {key: [old[key], new[key]] for key in keys if old[key] != new[key]}


def compare(d10, old_trace, rebased):
    current = {(row["level"], row["id"]): row for row in rebased["cases"]}
    if len(current) != len(rebased["cases"]):
        raise ValueError("duplicate rebased control")
    counts = Counter()
    per_control = []
    for old in d10:
        level, sid = old["level"], old["id"]
        tag = f"L{level}-{counts[level]:02d}"
        counts[level] += 1
        measured = current.get((level, sid))
        if measured is None:
            per_control.append({"level": level, "id": sid, "role": old["role"], "verified": False,
                                "changes_from_d10": "missing or failed control"})
            continue
        earlier = old_trace[tag]
        d10_rows = owners(earlier["factors"], "stored_rows")
        actual_rows = owners(measured["factors"], "stored_rows")
        master_rows = owners(measured["master_factors"], "stored_rows")
        if d10_rows != owners(
            [{"rows": size} for size in measured["d10_materialized_rows"]], "rows"
        ):
            raise ValueError(f"{sid}: archived transformed bytes disagree with D10's logical height")
        fitted = measured["role"] == "fitted"
        if fitted and actual_rows[1] != measured["retained_ranks"][1]:
            raise ValueError(f"{sid}: compact height is not the retained rank")
        if not fitted and (actual_rows[1] is not None or master_rows[1] is not None):
            raise ValueError(f"{sid}: refused erf has resident rows")
        if d10_rows[0] != actual_rows[0] or d10_rows != master_rows:
            raise ValueError(f"{sid}: primary or resident-dense height changed")
        old_panel = old["planner"]["spectral_tile"]
        new_panel = measured["planner"]["spectral_tile"]
        if old_panel != new_panel:
            raise ValueError(f"{sid}: F4 panel changed")
        force_delta = new_erf_kernels(earlier["force_erf"], measured["force_erf"])
        changes = []
        if d10_rows[1] != actual_rows[1]:
            changes.append("#3579 retained-mode erf value compression")
        if force_delta:
            changes.append("#3579 erf shell screening or metric derivative")
        per_control.append({
            "level": level, "id": sid, "role": old["role"], "verified": True,
            "logical_auxiliaries": measured["d10_logical_rows"][0],
            "retained_full_rank": measured["retained_ranks"][0],
            "retained_erf_rank": measured["retained_ranks"][1],
            "erf_response_admitted": fitted,
            "master_storage_full": measured["master_requested_storage"][0],
            "master_storage_erf": measured["master_requested_storage"][1] if fitted else "refused",
            "combined_storage_full": measured["planner"]["owners"][0][1],
            "combined_storage_erf": measured["planner"]["owners"][1][1] if fitted else "refused",
            "master_rows_full": master_rows[0], "master_rows_erf": master_rows[1],
            "d10_rows_full": d10_rows[0], "d10_rows_erf": d10_rows[1],
            "combined_rows_full": actual_rows[0], "combined_rows_erf": actual_rows[1],
            "d10_spectral_panel": old_panel, "combined_spectral_panel": new_panel,
            "erf_response_kernel_changes": force_delta,
            "master_tile": measured["master_tiles"], "combined_tile": measured["tiles"],
            "physical_fock_builds": measured["endpoint"]["fock_builds"],
            "changes_from_d10": "; ".join(changes) if changes else "none",
        })
    return per_control


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("d10", type=Path)
    parser.add_argument("d10_trace", type=Path)
    parser.add_argument("rebased", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rebased = read(args.rebased)
    controls = compare(read(args.d10), read(args.d10_trace)["control_levels"], rebased)
    result = dict(controls=controls, errors=rebased["errors"])
    (args.out / "control-comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    fields = list(dict.fromkeys(key for item in controls for key in item))
    with (args.out / "control-comparison.tsv").open("w") as stream:
        writer = csv.DictWriter(stream, fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(controls)
    if rebased["errors"]:
        raise SystemExit("incomplete rebased qualification")


if __name__ == "__main__":
    main()
