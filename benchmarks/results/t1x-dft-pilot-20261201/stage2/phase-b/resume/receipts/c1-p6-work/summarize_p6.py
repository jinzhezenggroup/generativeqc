"""Reduce completed P6 pair and native trace receipts for C1."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def read(path: Path):
    return json.loads(path.read_text())


def trace_side(row: dict, side: str) -> dict:
    receipt = row[f"{side}_attribution"]
    counters = receipt["counters"]
    regions = receipt["regions"]
    jk = regions.get("ks_jk", {})
    progress = receipt["progress_values"]
    counters_by_scope = {
        key: value for key, value in progress.items() if ":diagnostic_p6_" in key
    }
    return {
        "delta_builds": counters.get("diagnostic_p6_delta"),
        "active_builds": counters.get("diagnostic_p6_active"),
        "full_energy_build_counter_sum": counters.get("diagnostic_p6_full_energy_builds"),
        "jk_scope_count": jk.get("count"),
        "jk_gpu_ms": jk.get("gpu_ms"),
        "xc_tile_points": {
            key: value for key, value in progress.items() if key.endswith(":xc_tile_points")
        },
        "p6_progress": counters_by_scope,
        "replay_counters": {
            key: value for key, value in counters.items() if "lr_gpu_replay" in key
        },
        "proof_counters": {key: value for key, value in counters.items() if "proof" in key},
    }


def reduce(directory: Path, step: str) -> dict:
    directory = directory / f"c1-{step}"
    endpoint = directory / f"{step}-summary.json"
    traces = directory / f"{step}-trace-receipts.json"
    window = directory / f"{step}.window"
    rows = read(endpoint)
    pairs = [pair for row in rows for pair in row["pairs"]]
    trace_rows = [row for scope in read(traces).values() for row in scope]
    sides = ("incumbent", "candidate")
    if len({row["id"] for row in rows}) != 21 or len(trace_rows) != 3:
        raise ValueError(f"{step} has incomplete paired endpoint or native trace coverage")
    return {
        "sources": [str(path) for path in (endpoint, traces, window)],
        "window": window.read_text().strip().split("\t"),
        "configurations": len(rows),
        "pairs": len(pairs),
        "mean_of_geometry_medians_s": {
            side: statistics.fmean(
                statistics.median(pair[side]["seconds"] for pair in row["pairs"])
                for row in rows
            )
            for side in sides
        },
        "mean_paired_median_saving_s": statistics.fmean(row["paired_median_s"] for row in rows),
        "above_repeat_spread": [
            row["id"] for row in rows if row["paired_median_s"] > row["paired_spread_s"]
        ],
        "below_negative_repeat_spread": [
            row["id"] for row in rows if -row["paired_median_s"] > row["paired_spread_s"]
        ],
        "unchanged_pair_counts": {
            key: sum(pair["incumbent"][key] == pair["candidate"][key] for pair in pairs)
            for key in ("iterations", "fock_builds")
        },
        "iteration_change_span": [
            min(pair["candidate"]["iterations"] - pair["incumbent"]["iterations"] for pair in pairs),
            max(pair["candidate"]["iterations"] - pair["incumbent"]["iterations"] for pair in pairs),
        ],
        "max_independent_oracle_error": {
            key: {
                side: max(pair[side]["delta"][key] for pair in pairs) for side in sides
            }
            for key in ("energy_abs", "force_component_abs")
        },
        "executed_tile_points": {
            side: sorted({pair[side]["tile_points"] for pair in pairs}) for side in sides
        },
        "native_trace_controls": [
            {
                "id": row["id"],
                "sampled_peak_bytes": {
                    side: row[f"{side}_peak_sampled"] for side in sides
                },
                "traced_endpoint_delta": row["delta"],
                "incumbent": trace_side(row, "baseline"),
                "candidate": trace_side(row, "candidate"),
            }
            for row in trace_rows
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("steps", nargs="+")
    args = parser.parse_args()
    payload = {step: reduce(args.receipts, step) for step in args.steps}
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
