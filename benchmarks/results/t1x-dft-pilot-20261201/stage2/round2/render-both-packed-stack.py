"""Render the measured stack, its projection, and the launch census."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text())


def timing_tables(model):
    print("""## Paired cold endpoints

Each row uses the indicated comparison's own alternating pairs. Values are means over per-case medians or spreads. “Resolved” counts cases whose absolute paired saving exceeds that case's repeat spread, in either direction. The true comparison for all-on is Automatic versus the measured stack.

| Level | Candidate | Route | n | Incumbent s | Candidate s | Paired saving ms | Mean spread ms | Resolved | Trials |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |""")
    for level, arms in model["levels"].items():
        for arm, data in arms.items():
            for route, row in data.get("timing", {}).items():
                print(f"| L{level} | {arm} | {route} | {row['n']} | "
                      f"{row['incumbent_mean_s']:.9f} | {row['candidate_mean_s']:.9f} | "
                      f"{row['paired_median_mean_s'] * 1000:.6f} | "
                      f"{row['mean_paired_spread_s'] * 1000:.6f} | {row['resolved']} | "
                      f"{row['pairs']} |")
    print()


def predictions(model):
    print("""## Calibrated projections

Relative applies the mean paired saving fraction per bin to the stream cost. Absolute subtracts paired seconds per bin. Both use the measured exact endpoints. For the incremental arms, the relative projection composes the two paired effects per case and the absolute sensitivity adds them per case. The measured all-on pairs stand on their own.

| Level | Arm | Calibration | Tune point | Tune lower | Development point | Development 95% interval | x (%) | Passed criteria | Margin |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |""")
    for level, arms in model["levels"].items():
        for arm, data in arms.items():
            for convention, row in data["scenarios"].items():
                low, high = row["development_ci95"]
                print(f"| L{level} | {arm} | {convention.split('_')[0]} | "
                      f"{row['tune_point']:.10f} | {row['tune_lower']:.10f} | "
                      f"{row['development_point']:.10f} | [{low:.10f}, {high:.10f}] | "
                      f"{row['margin']['equivalent_uniform_fraction'] * 100:.8f} | "
                      f"{sum(row['checks'].values())}/3 | "
                      f"{'pass' if row['margin']['meets_margin'] else 'miss'} |")
    print()
    print("[Paired projection and checks](projection.json)")
    print()


def launch_census(prelim, combined):
    measured = {(row["level"], row["id"]): row for row in combined["cases"]}
    print("""## Packed erf derivative census

All launch counts come from the clipped auxiliary views in the generated class dispatcher. The engagement JSON carries individual angular classes, the fitted and exact decisions, value and force work and peak device samples.

| Level | Fitted frame | Metric rank / auxiliaries | Both tile | F4 tile | Both launches | F4 launches | All-on launches | F3 batches / slices |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |""")
    for row in sorted(prelim["cases"], key=lambda row: (row["level"], row["bin"], row["id"])):
        if row["role"] != "fitted":
            continue
        arms = row["arms"]
        base, f4, f3 = (arms[key] for key in ("both", "f4", "f3"))
        both_metric = base["metric"][1]
        stack = measured[row["level"], row["id"]]
        print(f"| L{row['level']} | {row['id'].split(':', 1)[1]} | "
              f"{both_metric['rank']} / {both_metric['naux']} | "
              f"{base['spectral']['response_spectral_executed_tile']} | "
              f"{f4['spectral']['response_spectral_executed_tile']} | "
              f"{sum(base['erf_shell_launches'].values())} | "
              f"{sum(f4['erf_shell_launches'].values())} | "
              f"{sum(stack['erf_shell_launches'].values())} | "
              f"{f3['spectral']['response_spectral_batched_weight_blocks']} / "
              f"{f3['spectral']['response_spectral_batched_weight_slices']} |")
    print()


def profile_table(rows):
    print("""## Untimed traced endpoint on frame 9

The native preparation and SCF/force scopes are host completion intervals, including trace overhead. J, K and XC are nested SCF intervals. Their action intervals need not sum to the SCF time. The residual excludes the outer preparation, SCF and force scopes.

| Level | Points | Builds | Endpoint ms | Prepare ms | SCF ms | J+K/build ms | J/build ms | K full/build ms | K erf/build ms | XC/build ms | Force full ms | Force erf ms | Other force ms | Residual ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |""")
    for row in rows:
        build = row["mean_build_ms"]
        values = [row[k] for k in ("endpoint_ms", "preparation_ms", "scf_outer_ms")]
        values += [build[k] for k in ("combined_jk_ms", "full_j_ms", "full_k_ms", "erf_k_ms", "xc_ms")]
        values += [row[k] for k in ("force_full_response_ms", "force_erf_response_ms",
                                  "force_other_ms", "residual_ms")]
        fields = " | ".join(f"{v:.6f}" for v in values)
        print(f"| L{row['level']} | {row['n_grid']} | {row['physical_fock_builds']} | {fields} |")
    print()


def timing_tsv(summary, path):
    with path.open("x", newline="") as out:
        writer = csv.writer(out, delimiter="\t")
        writer.writerow(["arm", "level", "route", "bin", "id", "repeats",
                         "incumbent_median_s", "candidate_median_s", "paired_median_s",
                         "paired_spread_s"])
        for arm, cases in summary.items():
            for row in cases:
                writer.writerow([arm, row["level"], row["role"], row["bin"], row["id"],
                                 len(row["pairs"]), row["median_seconds"]["incumbent"],
                                 row["median_seconds"]["candidate"], row["paired_median_s"],
                                 row["paired_spread_s"]])


def main():
    receipts, raw_summary = map(Path, sys.argv[1:])
    timing_tsv(read(raw_summary), receipts / "PAIRS.tsv")
    model = read(receipts / "projection.json")
    timing_tables(model)
    predictions(model)
    launch_census(read(receipts / "engagement.json"), read(receipts / "stack-engagement.json"))
    profile_table(read(receipts / "profile.json"))


if __name__ == "__main__":
    main()
