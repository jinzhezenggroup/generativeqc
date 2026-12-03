"""Post-hoc paired exclusion and reference timing attribution for the frozen estimator."""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
from statistics import median

from fallback_accounting import load_measure, read_json, write_json
import stream_analyze as frozen

REFERENCE_ARMS = ("gpu4pyscf-df", "gpu4pyscf-direct")
SETS = {
    "gpu_diag": ("gpu_diag",),
    "build": ("build",),
    "shared_disk_io": ("shared_disk_io",),
    "gpu_diag_build_union": ("gpu_diag", "build"),
}


def production_overlaps(checks, sets, arms):
    return {
        arm: {
            row["id"] for kind in sets for row in checks[kind]["overlaps"][arm]
            if row["role"] == "production"
        }
        for arm in arms
    }


def attribution_factor(reference, sets, overlap):
    excluded = set(reference["excluded_stall_ids"])
    inside, outside = [], []
    for row in reference["pairs"]:
        is_inside = bool(set(row["windows"]).intersection(sets))
        if is_inside != (row["id"] in overlap):
            raise ValueError(f"reference overlap differs for {row['id']}")
        if row["id"] not in excluded:
            (inside if is_inside else outside).append(row["ratio"])
    factor = median(inside) / median(outside) if inside and outside else None
    if len(sets) == 1:
        expected = reference["window_comparisons"][sets[0]]["without_stall_ids"]["inside_over_outside_median"]
        if (factor is None) != (expected is None) or (
            factor is not None and not math.isclose(factor, expected, rel_tol=1e-14)
        ):
            raise ValueError(f"factor differs from the paired round control for {sets[0]}")
        factor = expected
    if overlap and (factor is None or not math.isfinite(factor) or factor <= 0):
        raise ValueError("overlapping reference calls require a defined positive attribution factor")
    return {"factor": factor, "paired_inside": len(inside), "paired_outside": len(outside),
            "excluded_stall_ids_for_factor": sorted(excluded)}


def revised_arms(arms, *, drop=frozenset(), corrections=None):
    """Edit production calls in memory and preserve each retained stream's start-up overhead."""
    corrections = corrections or {}
    revised = {arm: {} for arm in arms}
    for arm, streams in arms.items():
        for stream, item in streams.items():
            updated, edited = [], False
            for row in item["production"]:
                sid = row["id"]
                if sid in drop:
                    edited = True
                    continue
                if sid in corrections.get(arm, {}):
                    row = {**row, "seconds": row["seconds"] / corrections[arm][sid]}
                    edited = True
                updated.append(row)
            if not updated:
                continue
            if not edited:
                revised[arm][stream] = item
                continue
            original_seconds = sum(row["seconds"] for row in item["production"])
            overhead = item["summary"]["end_to_end_seconds"] - original_seconds
            summary = {**item["summary"], "end_to_end_seconds": overhead + sum(row["seconds"] for row in updated)}
            revised[arm][stream] = {"summary": summary, "production": updated}
    return revised


def estimate(arms, manifest, baseline=None):
    result = frozen.dataset_estimate({arm: frozen.arm_report(x) for arm, x in arms.items()}, manifest, "measure")
    out = {key: result[key] for key in ("streams_per_bin", "streams_missing_from_an_arm", "bootstrap", "ratios")}
    out["attempts_per_arm"] = {arm: sum(len(x["production"]) for x in streams.values())
                               for arm, streams in arms.items()}
    out["empty_bin_indices"] = [i for i, count in enumerate(result["streams_per_bin"]) if count == 0]
    if "error" in result:
        out["unavailable_reason"] = result["error"]
    elif baseline:
        out["change_from_all_configurations"] = {
            key: {"absolute": row["value"] - baseline[key]["value"],
                  "relative": row["value"] / baseline[key]["value"] - 1}
            for key, row in result["ratios"].items()
        }
    return out


def analyze(args):
    manifest = read_json(args.manifest)
    arms = load_measure(args.measure, manifest, read_json(args.gates))
    original = read_json(args.all_configuration)
    reference = read_json(args.g4p_rounds)
    checks = {key: read_json(args.window_checks / key / f"l{args.level}/window-check.json")
              for key in ("gpu_diag", "build", "shared_disk_io")}
    baseline = estimate(arms, manifest)
    expected = original["dataset_estimate"]
    for key in ("ratios", "bootstrap", "streams_per_bin"):
        if baseline[key] != expected[key]:
            raise ValueError(f"frozen all-configuration calculation differs on {key}")
    results = {}
    for key, sets in SETS.items():
        hits = production_overlaps(checks, sets, arms)
        drop = set.union(*hits.values())
        excluded = estimate(revised_arms(arms, drop=drop), manifest, baseline["ratios"])
        corrections, factors = {}, {}
        for arm in REFERENCE_ARMS:
            factors[arm] = attribution_factor(reference["arms"][arm], sets, hits[arm])
            corrections[arm] = {sid: factors[arm]["factor"] for sid in hits[arm]}
        attributed = estimate(revised_arms(arms, corrections=corrections), manifest, baseline["ratios"])
        results[key] = {
            "source_sets": list(sets), "in_window_attempts_by_arm": {arm: len(ids) for arm, ids in hits.items()},
            "excluded_configurations": len(drop), "excluded_ids": sorted(drop), "paired_exclusion": excluded,
            "gpu4pyscf_attribution": {**attributed, "reference_factors": factors},
        }

    source = Path(frozen.__file__).resolve()
    return {
        "analysis": "post hoc", "level": args.level, "all_configurations": baseline, "sets": results,
        "methods": {
            "overlap": "The revised known-activity window checks use inclusive timed-call intersection.",
            "paired_exclusion": "A production ID overlapping any selected window in any arm is removed in all four arms.",
            "attribution": "Divide only overlapping GPU4PySCF production times by that arm's paired-round median contrast. Use the control without the historical stall ID and pool membership for the union. A reference arm without overlapping calls has no adjustment.",
            "startup": "Preserve measured startup overhead when changing production times for retained streams.",
            "estimand": "Original published-bin weights and the frozen paired-stream bootstrap. Attribution intervals condition on the reference factors.",
        },
        "sources": {"estimator": str(source), "estimator_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "manifest": str(args.manifest), "gates": str(args.gates),
                    "measure_records": str(args.measure), "all_configuration": str(args.all_configuration),
                    "g4p_rounds": str(args.g4p_rounds), "window_checks": str(args.window_checks)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", type=int, choices=(3, 5))
    for key in ("measure", "gates", "manifest", "all_configuration", "g4p_rounds", "window_checks", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    write_json(args.output, analyze(args))


if __name__ == "__main__":
    main()
