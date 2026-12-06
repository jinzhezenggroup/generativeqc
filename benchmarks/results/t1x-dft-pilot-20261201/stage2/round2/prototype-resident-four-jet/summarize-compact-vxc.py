"""Reduce the traced potential spans used to screen the D10 candidate."""

import gzip
import json
from pathlib import Path
from statistics import mean
import sys


def elapsed(row, side, field):
    return sum(build[field] for build in row["potential_profile"][side])


def maximum(rows, side):
    return {
        key: max(row[side]["delta"][key] for row in rows)
        for key in rows[0][side]["delta"]
    } if rows else None


def summarize(rows, level):
    cohort = [row for row in rows if row["level"] == level]
    fitted = [row for row in cohort if row["role"] == "fitted"]
    exact = [row for row in cohort if row["role"] == "exact"]
    profiles = []
    for row in fitted:
        field = "potential_gpu_elapsed_ms"
        off, on = (elapsed(row, side, field) for side in ("off", "on"))
        profiled = {"id": row["id"], "bin": row["bin"], "fock_builds": row["fock_builds"],
                    "gpu_elapsed_ms": {"off": off, "on": on}, "delta_gpu_elapsed_ms": off - on,
                    "provider_plan": row["provider_plan"], "peak_device_bytes": row["peak_device_bytes"]}
        profiles.append(profiled)
    return {
        "fitted": len(fitted), "exact": len(exact),
        "fitted_provider_hits": sum(bool(r["provider_plan"]["provider_allowance_bytes"]) for r in fitted),
        "fitted_positive_gpu_elapsed_changes": sum(r["delta_gpu_elapsed_ms"] > 0 for r in profiles),
        "fitted_gpu_elapsed_mean_delta_ms": mean(r["delta_gpu_elapsed_ms"] for r in profiles)
        if profiles else None,
        "oracle_off": maximum(cohort, "oracle_off"), "oracle_on": maximum(cohort, "oracle_on"),
        "candidate_off_max": {key: max(r["delta_against_switch_off"][key] for r in cohort)
                              for key in cohort[0]["delta_against_switch_off"]} if cohort else None,
        "fitted_profiles": profiles,
    }


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:3])
    with gzip.open(source, "rt") as file:
        rows = json.load(file)
    levels = {level: summarize(rows, level) for level in (3, 5)}
    l5 = levels[5]
    complete = len({(r["id"], r["level"]) for r in rows}) == len(rows) == 42
    eligible = (complete and l5["fitted_provider_hits"] > 4
                and l5["fitted_positive_gpu_elapsed_changes"] > 4
                and l5["fitted_gpu_elapsed_mean_delta_ms"] >= 30)
    output.write_text(json.dumps({
        "role": "traced potential GPU window, excludes endpoint credit",
        "complete": complete, "eligible_for_declaring": eligible, "levels": levels,
    }, indent=2) + "\n")
