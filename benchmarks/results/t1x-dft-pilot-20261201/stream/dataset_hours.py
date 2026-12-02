"""Combine measure-block steady times with warm-cache start-up and compilation.

Usage: python -I dataset_hours.py ANALYSIS.json STARTUP.json MANIFEST.json OUT.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(analysis_path: str, startup_path: str, manifest_path: str, output: str) -> None:
    analysis = json.loads(Path(analysis_path).read_text())
    startup = json.loads(Path(startup_path).read_text())
    manifest = json.loads(Path(manifest_path).read_text())
    configurations = manifest["published_configurations_per_bin"]
    reactions = manifest["published_reactions_per_bin"]
    estimate = analysis["dataset_estimate"]
    if not estimate["arms"]:
        reason = estimate.get("error", "no arms in dataset estimate")
        raise ValueError(f"{analysis_path}: {reason}")

    out = {
        "schema": "t1x-dft-pilot-dataset-hours/1",
        "sources": {"analysis": analysis_path, "startup": startup_path, "manifest": manifest_path},
        "arms": {},
    }
    for arm, measure in estimate["arms"].items():
        if arm not in startup["arms"]:
            raise ValueError(f"{startup_path}: missing start-up data for {arm}")
        cache = startup["arms"][arm]
        warm_by_bin = cache["warm_overhead_bin_mean"]
        fallback_bins = [b for b, overhead in enumerate(warm_by_bin) if overhead is None]
        if fallback_bins:
            warm = cache["warm_cache"]["overhead"]
            if warm is None:
                raise ValueError(f"{startup_path}: no warm-cache streams for {arm}")
            warm_by_bin = [warm["mean"] if overhead is None else overhead for overhead in warm_by_bin]

        compilation = cache["one_time_compilation_seconds"]
        if compilation is None:
            raise ValueError(f"{startup_path}: no paired empty- and warm-cache streams for {arm}")

        steady_hours = sum(n * t for n, t in zip(configurations, measure["bin_mean_seconds"], strict=True)) / 3600
        startup_hours = sum(r * o for r, o in zip(reactions, warm_by_bin, strict=True)) / 3600
        compilation_hours = compilation["mean"] / 3600
        out["arms"][arm] = {
            "dataset_gpu_hours": steady_hours + startup_hours + compilation_hours,
            "dataset_gpu_hours_steady": steady_hours,
            "dataset_gpu_hours_startup_warm": startup_hours,
            "dataset_gpu_hours_compilation": compilation_hours,
            "dataset_gpu_hours_empty_cache": measure["dataset_gpu_hours"],
            "bin_warm_overhead_seconds": warm_by_bin,
            "arm_mean_fallback_bins": fallback_bins,
        }

    Path(output).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
