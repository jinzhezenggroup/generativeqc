"""Post-hoc GPU4PySCF window control using matched timing ratios across rounds."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import math
from pathlib import Path

import numpy as np

from fallback_accounting import load_measure, read_json, write_json
from stream_analyze import BOOTSTRAP, BOOTSTRAP_SEED

ARMS = ("gpu4pyscf-df", "gpu4pyscf-direct")
SETS = ("gpu_diag", "build", "shared_disk_io")


def timestamp(stamp):
    return datetime.fromisoformat(stamp).timestamp()


def interval_overlap(attempt, windows):
    return any(attempt["wall_start_unix"] <= end and attempt["wall_end_unix"] >= start
               for start, end in windows)


def pairs(first, second, intervals, level, arm):
    rows, exclusions = [], []
    for stream in first:
        a, b = first[stream], second[stream]
        for key in ("settings", "threads"):
            if a["summary"][key] != b["summary"][key]:
                raise ValueError(f"L{level} {arm} {stream}: recorded {key} differs across rounds")
        for pre, now in zip(a["production"], b["production"], strict=True):
            sid = pre["id"]
            if sid != now["id"]:
                raise ValueError(f"L{level} {arm} {stream}: configuration identifiers differ")
            if pre["status"] != "returned" or now["status"] != "returned":
                exclusions.append({"stream": stream, "id": sid, "round1_status": pre["status"],
                                   "round2_status": now["status"], "reason": "did not return in both rounds"})
                continue
            if not all(math.isfinite(r["seconds"]) and r["seconds"] > 0 for r in (pre, now)):
                exclusions.append({"stream": stream, "id": sid, "reason": "invalid seconds"})
                continue
            if now["wall_start_unix"] > now["wall_end_unix"]:
                raise ValueError(f"L{level} {arm} {stream}: invalid wall interval for {sid}")
            rows.append({"stream": stream, "id": sid, "round1_seconds": pre["seconds"],
                         "round2_seconds": now["seconds"], "ratio": now["seconds"] / pre["seconds"],
                         "windows": [name for name, windows in intervals.items() if interval_overlap(now, windows)]})
    return rows, exclusions


def bootstrap_draws(manifest):
    groups = defaultdict(list)
    streams = [row["stream"] for row in manifest["blocks"]["measure"]]
    for index, row in enumerate(manifest["blocks"]["measure"]):
        groups[row["bin"]].append(index)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return streams, np.concatenate([rng.choice(group, (BOOTSTRAP, len(group)), replace=True)
                                    for _, group in sorted(groups.items())], axis=1)


def group_summary(group):
    if not group:
        return {"n": 0, "median": None, "p10": None, "p90": None}
    p10, median, p90 = map(float, np.quantile(group, [.1, .5, .9]))
    return {"n": len(group), "median": median, "p10": p10, "p90": p90}


def grouped(draws, streams, values):
    width = max(map(len, values.values()), default=0)
    data = np.full((len(streams), width), np.nan)
    for i, stream in enumerate(streams):
        group = values.get(stream, ())
        data[i, :len(group)] = group
    return data[draws].reshape(len(draws), -1)


def medians_ci(streams, draws, groups):
    bootstrap = []
    for offset in range(0, len(draws), 128):
        sample = draws[offset:offset + 128]
        a, b = [grouped(sample, streams, group) for group in groups]
        good = np.isfinite(a).any(axis=1) & np.isfinite(b).any(axis=1)
        if good.any():
            bootstrap.extend((np.nanmedian(a[good], axis=1) / np.nanmedian(b[good], axis=1)).tolist())
    interval = list(map(float, np.quantile(bootstrap, [.025, .975]))) if bootstrap else None
    return interval, len(bootstrap)


def compare(rows, name, streams, draws):
    groups = defaultdict(list), defaultdict(list)
    for row in rows:
        group = groups[0 if name in row["windows"] else 1]
        group[row["stream"]].append(row["ratio"])
    inside, outside = [group_summary([value for chunk in group.values() for value in chunk])
                       for group in groups]
    if inside["n"] and outside["n"]:
        interval, valid = medians_ci(streams, draws, groups)
        value = inside["median"] / outside["median"]
    else:
        interval, value, valid = None, None, 0
    return {"inside": inside, "outside": outside, "inside_over_outside_median": value,
            "ci95": interval, "bootstrap_replicates_valid": valid,
            "streams_with_inside": len(groups[0]), "streams_with_outside": len(groups[1]),
            "streams_entirely_inside": sorted(groups[0].keys() - groups[1].keys())}


def analyze(args):
    manifest = read_json(args.manifest)
    first = load_measure(args.round1, manifest, read_json(args.round1_gates))
    second = load_measure(args.round2, manifest, read_json(args.round2_gates))
    windows = {name: read_json(args.windows / name / f"l{args.level}/window-check.json") for name in SETS}
    intervals = {key: [tuple(map(timestamp, pair)) for pair in window["windows"]]
                 for key, window in windows.items()}
    streams, draws = bootstrap_draws(manifest)
    provenance = read_json(args.provenance)
    stall = set(provenance["historical_stall_configurations"][str(args.level)])
    report = {
        "level": args.level, "analysis": "post-hoc", "ratio": "round2_seconds / round1_seconds",
        "rounds": provenance["by_level"][str(args.level)],
        "node_effect": ("A common multiplicative machine effect shifts r overall and cancels in the "
                        "round-2 in/out median ratio for a fixed level and arm."),
        "bootstrap": {"replicates": BOOTSTRAP, "seed": BOOTSTRAP_SEED, "unit": "stream",
                      "stratification": "manifest atom-count bin",
                      "same_resampled_streams_for_both_groups": True},
        "historical_stall_configurations": sorted(stall), "historical_stall_source": provenance["stall_source"],
        "windows": {name: window["windows"] for name, window in windows.items()},
        "sources": {"manifest": str(args.manifest), "round1_records": str(args.round1),
                    "round2_records": str(args.round2), "round1_gates": str(args.round1_gates),
                    "round2_gates": str(args.round2_gates), "window_runs": str(args.windows)},
        "arms": {},
    }
    for arm in ARMS:
        rows, exclusions = pairs(first[arm], second[arm], intervals, args.level, arm)
        excluded_stall = [row["id"] for row in rows if row["id"] in stall]
        filtered = [row for row in rows if row["id"] not in stall]
        results = {}
        for name in SETS:
            expected = {row["id"] for row in windows[name]["overlaps"][arm] if row["role"] == "production"}
            eligible = {row["id"] for row in rows}
            if {row["id"] for row in rows if name in row["windows"]} != expected & eligible:
                raise ValueError(f"L{args.level} {arm}: {name} overlap differs from the revised checker")
            all_pairs = compare(rows, name, streams, draws)
            without_stall = compare(filtered, name, streams, draws) if excluded_stall else all_pairs
            results[name] = {"with_stall_ids": all_pairs, "without_stall_ids": without_stall}
        report["arms"][arm] = {"candidate_configurations": sum(len(x["production"]) for x in first[arm].values()),
                              "pairs": rows, "pair_exclusions": exclusions, "excluded_stall_ids": excluded_stall,
                              "window_comparisons": results}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", type=int, choices=(3, 5))
    for key in ("round1", "round2", "round1_gates", "round2_gates", "manifest", "windows", "provenance", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    write_json(args.output, analyze(args))


if __name__ == "__main__":
    main()
