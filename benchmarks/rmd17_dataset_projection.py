"""Project an rMD17 measure stream to the whole dataset (standard library only).

Usage: python -I benchmarks/rmd17_dataset_projection.py <pilot_dir> <out.json> [streams.json.xz]

Read the pilot manifest and a measure stream bundle: the pilot's v2 streams by default,
or another bundle that measured the same 50 ordered IDs per molecule with the pilot
runner, such as an optimized source. For each molecule m, the manifest gives
N_m unique configurations and 50 IDs sampled uniformly without replacement. Project
one H100 process per molecule:

    T = sum_m (N_m * steady_mean_m + overhead_m),

Steady times come from production structures 2-50. Overhead is end-to-end time minus
their sum (imports, construction, cold first structure and gaps). Throughput is
sum_m N_m / T, not an average of rates. The fixed-seed stratified paired bootstrap
resamples steady times and holds measured overhead fixed for the dataset interval.
"""

from __future__ import annotations

import hashlib
import json
import lzma
import math
import random
import statistics
import sys
import typing
from pathlib import Path

SEED = 20261201
BOOTSTRAP = 10000
ARMS = ("gqc", "gpu4pyscf")
STALL_FACTOR = 2.0
MEASURE_RUNS = ("measure-v1-main", "measure-v1-g4pdefault", "v2/measure-v2")


def load_xz(path: Path) -> dict[str, typing.Any]:
    return json.loads(lzma.decompress(path.read_bytes()))


def interval(values: list[float]) -> list[float]:
    ordered = sorted(values)
    return [
        ordered[int(0.025 * (len(ordered) - 1))],
        ordered[int(0.975 * (len(ordered) - 1))],
    ]


def sample_sd(values: list[float]) -> float:
    """Sample standard deviation with correctly rounded sums, identical across Python versions."""
    mean = math.fsum(values) / len(values)
    return math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))


def zero_failure_upper(n: int) -> float:
    """One-sided 95% Clopper-Pearson upper bound on a failure rate with 0 failures in n."""
    return 1.0 - 0.05 ** (1.0 / n)


def main(root: str, output: str, streams_arg: str | None = None) -> None:
    root_path = Path(root)
    manifest_path = root_path / "manifest-v1.json.xz"
    if streams_arg is None:
        stream_label = "v2/measure-v2"
        stream_path = root_path / stream_label / "streams.json.xz"
        scan_runs = [(run, root_path / run / "streams.json.xz") for run in MEASURE_RUNS]
    else:
        stream_label, stream_path = streams_arg, Path(streams_arg)
        scan_runs = [(stream_label, stream_path)]
    manifest = load_xz(manifest_path)
    streams = load_xz(stream_path)
    sizes = {mol: entry["unique_count"] for mol, entry in manifest["molecules"].items()}
    molecules = sorted(sizes)

    production, steady = {}, {}
    for mol in molecules:
        ids = None
        for arm in ARMS:
            records = [
                r
                for r in streams[f"{mol}-{arm}"]["records"]
                if r["role"] == "production"
            ]
            production[mol, arm] = records
            steady[mol, arm] = [r["seconds"] for r in records[1:]]
            arm_ids = [r["id"] for r in records]
            if ids is not None and arm_ids != ids:
                raise SystemExit(f"{mol}: arms measured different IDs or orders")
            ids = arm_ids

    def stratum(mol: str, arm: str, drop: str | None = None) -> dict:
        records = production[mol, arm]
        summary = streams[f"{mol}-{arm}"]["summary"]
        seconds = steady[mol, arm]
        end_to_end = summary["end_to_end_seconds"]
        overhead = end_to_end - math.fsum(seconds)
        measured = len(records)
        passed = sum(1 for r in records if r["passed"])
        if drop is not None:
            dropped = next(r for r in records[1:] if r["id"] == drop)
            seconds = [r["seconds"] for r in records[1:] if r["id"] != drop]
            end_to_end -= dropped["seconds"]
            measured -= 1
            passed -= int(dropped["passed"])
        mean = statistics.fmean(seconds)
        return {
            "population": sizes[mol],
            "measured": measured,
            "qc_passed": passed,
            "steady_structures": len(seconds),
            "steady_mean_seconds": mean,
            "steady_cv": sample_sd(seconds) / mean,
            "process_overhead_seconds": overhead,
            "labels_per_gpu_hour_end_to_end_n50": passed * 3600.0 / end_to_end,
            "labels_per_gpu_hour_steady": 3600.0 / mean,
            "projected_seconds": sizes[mol] * mean + overhead,
        }

    rng = random.Random(SEED)  # noqa: S311
    per_molecule = {}
    for mol in molecules:
        g, p = stratum(mol, "gqc"), stratum(mol, "gpu4pyscf")
        tg, tp = steady[mol, "gqc"], steady[mol, "gpu4pyscf"]
        draws = []
        for _ in range(BOOTSTRAP):
            pick = [rng.randrange(len(tg)) for _ in tg]
            draws.append(
                statistics.fmean(tp[i] for i in pick)
                / statistics.fmean(tg[i] for i in pick)
            )
        per_molecule[mol] = {
            "gqc": g,
            "gpu4pyscf": p,
            "gqc_over_gpu4pyscf_end_to_end_n50": g["labels_per_gpu_hour_end_to_end_n50"]
            / p["labels_per_gpu_hour_end_to_end_n50"],
            "gqc_over_gpu4pyscf_steady": p["steady_mean_seconds"]
            / g["steady_mean_seconds"],
            "gqc_over_gpu4pyscf_steady_ci95": interval(draws),
        }

    def dataset(drop_aspirin: str | None = None) -> dict:
        out = {}
        for arm in ARMS:
            seconds = math.fsum(
                stratum(
                    m, arm, drop_aspirin if m == "aspirin" and arm == "gqc" else None
                )["projected_seconds"]
                for m in molecules
            )
            out[arm] = {
                "structures": sum(sizes.values()),
                "projected_gpu_hours": seconds / 3600.0,
                "labels_per_gpu_hour": sum(sizes.values()) * 3600.0 / seconds,
            }
        out["gqc_over_gpu4pyscf"] = (
            out["gpu4pyscf"]["projected_gpu_hours"] / out["gqc"]["projected_gpu_hours"]
        )
        return out

    whole = dataset()
    draws = []
    for _ in range(BOOTSTRAP):
        total = {"gqc": 0.0, "gpu4pyscf": 0.0}
        for mol in molecules:
            sample_count = len(steady[mol, "gqc"])
            pick = [rng.randrange(sample_count) for _ in range(sample_count)]
            for arm in ARMS:
                timings = steady[mol, arm]
                overhead = per_molecule[mol][arm]["process_overhead_seconds"]
                total[arm] += (
                    sizes[mol] * statistics.fmean(timings[i] for i in pick) + overhead
                )
        draws.append(total["gpu4pyscf"] / total["gqc"])
    whole["gqc_over_gpu4pyscf_ci95"] = interval(draws)
    gqc_seconds = {m: per_molecule[m]["gqc"]["projected_seconds"] for m in molecules}
    whole["gqc_time_share"] = {
        m: gqc_seconds[m] / math.fsum(gqc_seconds.values()) for m in molecules
    }

    rates = {
        arm: [per_molecule[m][arm]["labels_per_gpu_hour_steady"] for m in molecules]
        for arm in ARMS
    }
    unweighted = {
        "arithmetic_mean_rate_ratio": statistics.fmean(rates["gqc"])
        / statistics.fmean(rates["gpu4pyscf"]),
        "arithmetic_mean_of_steady_ratios": statistics.fmean(
            per_molecule[m]["gqc_over_gpu4pyscf_steady"] for m in molecules
        ),
    }

    stalls, scanned, by_id = [], 0, {}
    for run, run_path in scan_runs:
        for key, bundle in load_xz(run_path).items():
            records = [r for r in bundle["records"] if r["role"] == "production"][1:]
            median = statistics.median(r["seconds"] for r in records)
            scanned += len(records)
            for r in records:
                by_id.setdefault((key, r["id"]), []).append(
                    {
                        "run": run,
                        "seconds": r["seconds"],
                        "iterations": r.get("iterations", r.get("cycles")),
                    }
                )
            stalls += [
                {
                    "run": run,
                    "stream": key,
                    "id": r["id"],
                    "seconds": r["seconds"],
                    "stream_median_seconds": median,
                    "iterations": r.get("iterations", r.get("cycles")),
                }
                for r in records
                if r["seconds"] > STALL_FACTOR * median
            ]
    for stall in stalls:
        stall["same_stream_id_in_runs"] = by_id[stall["stream"], stall["id"]]

    sensitivity = {}
    for stall in stalls:
        if stall["run"] == stream_label and stall["stream"] == "aspirin-gqc":
            sensitivity[stall["id"]] = {
                "aspirin_gqc": stratum("aspirin", "gqc", stall["id"]),
                "dataset": dataset(stall["id"]),
            }

    passed = {
        arm: sum(per_molecule[m][arm]["qc_passed"] for m in molecules) for arm in ARMS
    }
    measured = {
        arm: sum(per_molecule[m][arm]["measured"] for m in molecules) for arm in ARMS
    }
    clean = {
        arm: all(
            per_molecule[m][arm]["qc_passed"] == per_molecule[m][arm]["measured"]
            for m in molecules
        )
        for arm in ARMS
    }
    result = {
        "schema": "rmd17-pilot-dataset-projection/1",
        "rule": __doc__.strip(),
        "inputs": {
            "manifest-v1.json.xz": hashlib.sha256(
                manifest_path.read_bytes()
            ).hexdigest(),
            (
                "v2/measure-v2/streams.json.xz" if streams_arg is None else streams_arg
            ): hashlib.sha256(stream_path.read_bytes()).hexdigest(),
        },
        "seed": SEED,
        "bootstrap": BOOTSTRAP,
        "per_molecule": per_molecule,
        "dataset": whole,
        "unweighted_comparisons": unweighted,
        "qc": {
            arm: {
                "measured": measured[arm],
                "qc_passed": passed[arm],
                "failure_rate_upper95_pooled": zero_failure_upper(measured[arm])
                if clean[arm]
                else None,
                "failure_rate_upper95_per_molecule": zero_failure_upper(
                    measured[arm] // len(molecules)
                )
                if clean[arm]
                else None,
            }
            for arm in ARMS
        },
        "stall_scan": {
            "factor_over_stream_median": STALL_FACTOR,
            "steady_records": scanned,
            "records": stalls,
        },
        "stall_sensitivity": sensitivity,
    }
    Path(output).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
