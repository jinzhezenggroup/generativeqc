"""Start-up overhead per stream process with empty and with persistent kernel caches (run on qz CPU).

Usage: python -I startup_analyze.py EMPTY_ROOT WARM_ROOT MANIFEST.json BLOCK OUTPUT.json

Both roots are run_streams.py outputs of the same streams, arms and settings
with WARMUP=1. EMPTY_ROOT gave every process fresh cache directories;
WARM_ROOT used CACHE_ROOT, one persistent cache directory per arm, so the
first process of an arm fills the cache and every later one starts warm.

Per process, the start-up overhead is the whole-process time (interpreter
entry to the last production record) minus the summed production seconds. It
holds the imports, the construction and the uncounted warm-up structure.

Per arm the output gives the overhead with empty caches, with warm caches
(processes after the first of the arm), their paired difference over the same
streams (the one-time compilation cost a production campaign pays once), and
the start-up GPU hours of the published dataset, sum_b R_b * o_b / 3600, with
R_b the published reactions and o_b the mean warm overhead of bin b.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(root: Path) -> dict:
    index = {(row["stream"], row["arm"].replace(":", "-")): row.get("arm_process_index")
             for row in json.loads((root / "runs.json").read_text())}
    arms = defaultdict(dict)
    for path in sorted(root.glob("*/summary.json")):
        arm = path.parent.name.split("--")[1]
        s = json.loads(path.read_text())
        if s["warmup"] is None:
            raise ValueError(f"{path}: the stream was run without a warm-up structure")
        production = s["production_seconds_sum_all_attempts"]
        arms[arm][s["stream"]] = {
            "overhead": s["end_to_end_seconds"] - production, "import": s["import_seconds"],
            "setup": s["setup_seconds"], "warmup": s["warmup"]["seconds"],
            "production_mean": production / s["chain"]["sampled"], "natoms": s["natoms"],
            "process_index": index.get((s["stream"], arm)), "peak_mib": s["peak_device_memory_mib_nvidia_smi"]}
    return arms


def spread(values: list) -> dict | None:
    if not values:
        return None
    v = np.asarray(values, dtype=np.float64)
    return {"n": int(v.size), "mean": float(v.mean()), "min": float(v.min()), "p50": float(np.median(v)), "max": float(v.max())}


def main(empty_root: str, warm_root: str, manifest_path: str, block: str, output: str) -> None:
    empty, warm = load(Path(empty_root)), load(Path(warm_root))
    manifest = json.loads(Path(manifest_path).read_text())
    reactions = np.asarray(manifest["published_reactions_per_bin"], dtype=np.float64)
    bin_of = {s["stream"]: s["bin"] for s in manifest["blocks"][block]}
    out = {"schema": "t1x-dft-pilot-startup/1", "empty_root": empty_root, "warm_root": warm_root, "block": block,
           "published_reactions_per_bin": reactions.tolist(), "arms": {}}
    for arm in sorted(empty.keys() & warm.keys()):
        later = {n: row for n, row in warm[arm].items() if row["process_index"]}
        first = [row for row in warm[arm].values() if row["process_index"] == 0]
        paired = sorted(later.keys() & empty[arm].keys())
        by_bin = [[later[n]["overhead"] for n in later if bin_of[n] == b] for b in range(len(reactions))]
        report = {
            "empty_cache": {key: spread([row[key] for row in empty[arm].values()])
                            for key in ("overhead", "import", "setup", "warmup", "production_mean")},
            "warm_cache": {key: spread([row[key] for row in later.values()])
                           for key in ("overhead", "import", "setup", "warmup", "production_mean")},
            "warm_cache_first_process_overhead": [row["overhead"] for row in first],
            "one_time_compilation_seconds": spread([empty[arm][n]["overhead"] - later[n]["overhead"] for n in paired]),
            "warm_overhead_bin_mean": [float(np.mean(v)) if v else None for v in by_bin],
            "per_stream": {n: {"natoms": empty[arm][n]["natoms"], "empty": empty[arm][n]["overhead"],
                               "warm": warm[arm][n]["overhead"], "warm_process_index": warm[arm][n]["process_index"],
                               "warmup_empty": empty[arm][n]["warmup"], "warmup_warm": warm[arm][n]["warmup"]}
                           for n in sorted(empty[arm].keys() & warm[arm].keys())}}
        report["dataset_startup_gpu_hours_warm"] = (
            float(reactions @ np.array([np.mean(v) for v in by_bin])) / 3600 if all(by_bin) else None)
        out["arms"][arm] = report
    Path(output).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({arm: {k: v for k, v in r.items() if k != "per_stream"} for arm, r in out["arms"].items()}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
