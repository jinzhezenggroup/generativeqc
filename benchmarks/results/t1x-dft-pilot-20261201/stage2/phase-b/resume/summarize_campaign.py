"""Summarize completed phase-B paired endpoints without re-estimating the gate."""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("steps", nargs="+")
    args = parser.parse_args()
    report = {}
    for step in args.steps:
        source = args.receipts / f"{step}-summary.json"
        status = args.receipts / f"{step}.exit"
        if not status.is_file() or not source.is_file():
            continue
        if step == "raw-evidence":
            report[step] = {"source": source.name, "exit": int(status.read_text())}
            continue
        entries = collections.defaultdict(list)
        for row in json.loads(source.read_text()):
            entries[(row["level"], row["role"])].append(row)
        groups = []
        for (level, role), rows in sorted(entries.items()):
            medians = {
                side: [statistics.median(pair[side]["seconds"] for pair in row["pairs"]) for row in rows]
                for side in ("incumbent", "candidate")
            }
            saving = [row["paired_median_s"] for row in rows]
            above_spread = [
                row["id"] for row in rows if row["paired_median_s"] > row["paired_spread_s"]
            ]
            all_pairs = [pair for row in rows for pair in row["pairs"]]
            groups.append({
                "level": level,
                "df_route_class": role,
                "count": len(rows),
                "pairs": len(all_pairs),
                "incumbent_mean_of_geometry_medians_s": statistics.fmean(medians["incumbent"]),
                "candidate_mean_of_geometry_medians_s": statistics.fmean(medians["candidate"]),
                "mean_paired_median_saving_s": statistics.fmean(saving),
                "min_paired_median_saving_s": min(saving),
                "max_paired_median_saving_s": max(saving),
                "saving_above_repeat_spread_ids": above_spread,
                "largest_energy_error_eh": max(
                    pair[side]["delta"]["energy_abs"]
                    for pair in all_pairs for side in medians
                ),
                "largest_force_error_eh_per_bohr": max(
                    pair[side]["delta"]["force_component_abs"]
                    for pair in all_pairs for side in medians
                ),
                "matched_iteration_count_pairs": sum(
                    pair["incumbent"]["iterations"] == pair["candidate"]["iterations"]
                    for pair in all_pairs
                ),
                "matched_observed_fock_count_pairs": sum(
                    pair["incumbent"]["fock_builds"] is not None
                    and pair["incumbent"]["fock_builds"] == pair["candidate"]["fock_builds"]
                    for pair in all_pairs
                ),
            })
        report[step] = {"source": source.name, "exit": int(status.read_text()), "groups": groups}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
