"""Project C1 endpoint changes onto the frozen review-1 bin mixture."""

from __future__ import annotations

import json
from pathlib import Path
from random import Random
from statistics import mean, median
import sys

archive, receipts = map(Path, sys.argv[1:3])
fitted_stage, exact_stage = sys.argv[3:5]


def load(path):
    return json.loads(path.read_text())


def read_stage(stage, level, role):
    path = receipts / f"c1-{stage}" / f"{stage}-summary.json"
    return [row for row in load(path) if row["level"] == level and row["role"] == role]


def bin_mean(rows, bin_index, key):
    values = [key(r) for r in rows if r["bin"] == bin_index]
    if not values:
        raise ValueError(f"missing diagnostic bin {bin_index}")
    return mean(values)


def timing(row, arm):
    return median(pair[arm]["seconds"] for pair in row["pairs"])


def weighted(values, weights):
    return sum(x * w for x, w in zip(values, weights, strict=True))


def interval(values):
    values.sort()
    indexes = ((len(values) - 1) * p for p in (0.025, 0.975))
    return [values[int(i)] + (i - int(i)) * (values[int(i) + 1] - values[int(i)]) for i in indexes]


model = load(archive/"review1-projection.json")
counts = load(archive/"review1-metric.json")["counts_by_bin"]
refused = {row["level"]: row for row in map(json.loads, (archive/"review1-tune-exact-time.jsonl").read_text().splitlines())}
outputs = {}
for level in (3, 5):
    grid = model["by_level"][str(level)]
    f, g = grid["tune_fitted_bin_seconds"], grid["ref_bin_seconds"]
    rates = grid["route_rates"]
    wt, wd = grid["w_tune"], grid["w_dev"]
    ordinary = read_stage(fitted_stage, level, "fitted")
    exact = read_stage(exact_stage, level, "exact")
    stream, = {row["stream"] for row in exact if row["id"].endswith("5941:1941")}
    analysis = load(archive/f"tune-l{level}-analysis.json")
    qz_times = analysis["arms"]["gqc-df"]["per_stream"]
    ref_times = analysis["arms"]["gpu4pyscf-df"]["per_stream"]
    old_1941 = refused[level]["exact_seconds"]
    n_tune = qz_times[stream]["steady_attempts"]
    fitted_in_stream = (n_tune * qz_times[stream]["steady_mean_all_attempts"] - old_1941) / (n_tune - 1)
    # The cases carry the authoritative bin assignments. For per-stream
    # paired variance, apply the original registered six-bin boundaries below.
    stage2 = load(archive.parent.parent/"devset-v1.json")
    bounds = stage2["bins"]
    groups = [[] for _ in wd]
    for name, row in qz_times.items():
        i = next(i for i, (lo, hi) in enumerate(bounds) if lo <= row["natoms"] <= hi)
        t = fitted_in_stream if name == stream else row["steady_mean_all_attempts"]
        groups[i].append((t - f[i], ref_times[name]["steady_mean_all_attempts"] - g[i]))
    dev_exact = [row for row in exact if row["stream"] != stream]
    tune_id, = [row for row in exact if row["stream"] == stream]
    route_bin = tune_id["bin"]
    tune_fraction = wt[route_bin] / (n_tune * len(groups[route_bin]))
    exact_by_bin = [bin_mean(dev_exact, i, lambda row: timing(row, "candidate")) for i in range(len(wd))]
    savings_seconds = [bin_mean(ordinary, i, lambda row: row["paired_median_s"]) for i in range(len(wd))]
    savings_fraction = [bin_mean(ordinary, i, lambda row: row["paired_median_s"] / timing(row, "incumbent"))
                        for i in range(len(wd))]
    e_tune = timing(tune_id, "candidate")
    analysis_out = {}
    for calibration in ("zero", "relative_per_bin", "absolute_per_bin"):
        if calibration == "relative_per_bin":
            transform = lambda t, i: t*(1-savings_fraction[i])
        elif calibration == "absolute_per_bin":
            transform = lambda t, i: t-savings_seconds[i]
        else:
            transform = lambda t, i: t
        fit = [transform(t, i) for i, t in enumerate(f)]
        tune_cost = weighted(fit, wt) + tune_fraction * (e_tune - transform(fitted_in_stream, route_bin))
        dev_cost = weighted([(1-r)*s+r*e for r,s,e in zip(rates,fit,exact_by_bin,strict=True)], wd)
        tune = weighted(g, wt) / tune_cost
        dev = weighted(g, wd) / dev_cost
        rng = Random(model["seed"])
        distribution = []
        for _ in range(model["draws"]):
            candidate, reference = 0., 0.
            for i,w in enumerate(wd):
                cluster_counts = counts[str(i)]
                m = len(cluster_counts)
                tc, tr = 0., 0.
                for _ in range(m):
                    dt,dg = rng.choice(groups[i])
                    frac = rng.choice(cluster_counts)/20
                    tc += (1-frac) * transform(f[i]+dt, i) + frac*exact_by_bin[i]
                    tr += g[i]+dg
                candidate += w*tc/m
                reference += w*tr/m
            distribution.append(reference/candidate)
        target = grid["targets"]["df"]["tune"]["lower_over_point"]
        ci = interval(distribution)
        analysis_out[calibration] = {
            "tune_point": tune, "tune_lower_projected_at_original_relative_width": tune*target,
            "dev_point": dev, "dev_projection_ci95": ci,
            "additional_uniform_fit_saving_fraction_to_tune_boundary": (
                tune_cost - weighted(g, wt) * target / 1.2
            ) / (weighted(fit, wt) - tune_fraction * transform(fitted_in_stream, route_bin)),
        }
    outputs[level] = {
        "scenarios": analysis_out, "tune_exact_endpoint_seconds": e_tune,
        "dev_exact_endpoint_seconds_by_bin": exact_by_bin,
        "fitted_paired_saving_seconds_by_bin": savings_seconds,
        "fitted_paired_fractional_saving_by_bin": savings_fraction,
    }
print(json.dumps({"classification": "projection", "fitted_stage": fitted_stage,
                  "exact_stage": exact_stage, "levels": outputs}, indent=2, allow_nan=False))
