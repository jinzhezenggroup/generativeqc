"""Invert the saved review-1 tune/development model with measured C1 credits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean, median


def load(path):
    return json.loads(path.read_text())


def weighted(values, weights):
    return sum(value * weight for value, weight in zip(values, weights, strict=True))


def lower95(draws):
    draws.sort()
    i = (len(draws) - 1) * 0.025
    j = int(i)
    return draws[j] + (i - j) * (draws[j + 1] - draws[j])


def required_fraction(lower, target, minimum=0.0):
    if lower(minimum) >= target:
        return minimum
    lo, hi = minimum, 1.0
    if lower(hi) < target:
        raise ValueError("the model cannot reach target even at zero fitted cost")
    for _ in range(38):
        mid = (lo + hi) / 2
        if lower(mid) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def bin_for(natoms, bounds):
    return next(index for index, (lo, hi) in enumerate(bounds) if lo <= natoms <= hi)


def credit_data(level, grid, devset, prior, analysis, tune_exact, calibration="relative_per_bin"):
    f = grid["tune_fitted_bin_seconds"]
    g = grid["ref_bin_seconds"]
    scale, offset = [1.0] * len(f), [0.0] * len(f)
    if calibration == "relative_per_bin":
        scale = [1 - credit for credit in prior["fitted_paired_fractional_saving_by_bin"]]
    elif calibration == "absolute_per_bin":
        offset = prior["fitted_paired_saving_seconds_by_bin"]
    elif calibration != "zero":
        raise ValueError(f"unknown fitted calibration {calibration}")
    fit = [cost * s - d for cost, s, d in zip(f, scale, offset, strict=True)]
    exact_bin = prior["dev_exact_endpoint_seconds_by_bin"]
    wt, wd = grid["w_tune"], grid["w_dev"]
    rates = grid["route_rates"]
    gqc = analysis["arms"]["gqc-df"]["per_stream"]
    ref = analysis["arms"]["gpu4pyscf-df"]["per_stream"]
    exact_stream = tune_exact["exact"].split(":")[1]
    k = bin_for(gqc[exact_stream]["natoms"], devset["bins"])
    n = gqc[exact_stream]["steady_attempts"]
    tuned_fit_in_stream = (
        n * gqc[exact_stream]["steady_mean_all_attempts"] - tune_exact["exact_seconds"]
    ) / (n - 1)
    centered = [[] for _ in rates]
    for stream, row in gqc.items():
        i = bin_for(row["natoms"], devset["bins"])
        seconds = tuned_fit_in_stream if stream == exact_stream else row["steady_mean_all_attempts"]
        centered[i].append((seconds - f[i], ref[stream]["steady_mean_all_attempts"] - g[i]))
    exact_mass = wt[k] / (n * len(centered[k]))
    tune_fit_term = weighted(fit, wt) - exact_mass * (tuned_fit_in_stream * scale[k] - offset[k])
    tune_exact_term = exact_mass * prior["tune_exact_endpoint_seconds"]
    dev_mass = 1 - weighted(rates, wd)
    dev_fit_term = weighted([a * (1 - r) for a, r in zip(fit, rates, strict=True)], wd)
    dev_exact_term = weighted([a * r for a, r in zip(exact_bin, rates, strict=True)], wd)
    return dict(
        level=level, fit=fit, full_reference=g, w_dev=wd, w_tune=wt, exact_bin=exact_bin,
        centered=centered, scale=scale, tune_fit=tune_fit_term, tune_exact=tune_exact_term,
        tune_fitted_mass=1 - exact_mass, dev_fit=dev_fit_term, dev_exact=dev_exact_term,
        dev_fitted_mass=dev_mass,
    )


def dev_bootstrap(seed, ndraws, counts, model):
    rng = Random(seed)
    draws = []
    for _ in range(ndraws):
        fitted, exact, reference = 0.0, 0.0, 0.0
        for i, weight in enumerate(model["w_dev"]):
            cluster = counts[str(i)]
            n = len(cluster)
            fit_bin, exact_bin, ref_bin = 0.0, 0.0, 0.0
            for _ in range(n):
                df, dr = rng.choice(model["centered"][i])
                rate = rng.choice(cluster) / 20
                fit_bin += (1 - rate) * (model["fit"][i] + df * model["scale"][i])
                exact_bin += rate * model["exact_bin"][i]
                ref_bin += model["full_reference"][i] + dr
            fitted += weight * fit_bin / n
            exact += weight * exact_bin / n
            reference += weight * ref_bin / n
        draws.append((fitted, exact, reference))
    return draws


def df_targets(level, model, saved, width, draws):
    reference = weighted(model["full_reference"], model["w_tune"])
    fit, exact = model["tune_fit"], model["tune_exact"]
    fit_mean = fit / model["tune_fitted_mass"]
    dev_fit_mean = model["dev_fit"] / model["dev_fitted_mass"]
    tune_point = reference / (fit + exact)
    dev_point = weighted(model["full_reference"], model["w_dev"]) / (
        model["dev_fit"] + model["dev_exact"]
    )

    def dev_lower(fraction):
        return lower95([ref / (f * (1 - fraction) + e) for f, e, ref in draws])

    assert abs(tune_point - saved["tune_point"]) < 1e-11, level
    assert abs(dev_point - saved["dev_point"]) < 1e-11, level
    assert abs(dev_lower(0) - saved["dev_projection_ci95"][0]) < 1e-11, level
    boundary = 1.2 / width

    def tune_fraction(point):
        return (fit + exact - reference / point) / fit

    f_lower = tune_fraction(boundary)
    f_margin = tune_fraction(boundary + 0.02)
    f_dev = required_fraction(dev_lower, 1.22)
    assert abs(f_lower - saved["additional_uniform_fit_saving_fraction_to_tune_boundary"]) < 1e-11
    thresholds = {
        "tune_lower_gt_1p2": (f_lower, fit_mean, boundary),
        "tune_point_margin_0p02": (f_margin, fit_mean, boundary + 0.02),
        "development_lower_ge_1p22": (f_dev, dev_fit_mean, 1.22),
    }
    return {
        "projected_tune_point": tune_point,
        "projected_tune_lower": tune_point * width,
        "projected_dev_point": dev_point,
        "projected_dev_lower": dev_lower(0),
        "tune_point_at_lower_1p2": boundary,
        "required": {
            name: {
                "additional_fraction_of_fitted_endpoint": fraction,
                "additional_fitted_ms": 1000 * fraction * mean_s,
                "fitted_mean_s": mean_s,
                "objective": objective,
            }
            for name, (fraction, mean_s, objective) in thresholds.items()
        },
        "binding": max(thresholds, key=lambda key: thresholds[key][0]),
    }


def direct_targets(level, estimate, pairs, width):
    arms = estimate["arms"]
    baseline = arms["gqc-direct"]["seconds_per_attempted_label"]
    reference = arms["gpu4pyscf-direct"]["seconds_per_attempted_label"]
    p5 = mean(row["paired_median_s"] for row in pairs if row["level"] == level)
    endpoint = baseline - p5
    thresholds = {"tune_lower_gt_1p2": 1.2 / width, "tune_point_ge_1p30": 1.30}
    return {
        "baseline_mean_s": baseline,
        "reference_mean_s": reference,
        "p5_credit_ms": p5 * 1000,
        "projected_mean_s_after_p5": endpoint,
        "projected_tune_point": reference / endpoint,
        "projected_tune_lower": reference / endpoint * width,
        "required": {
            key: {"additional_direct_ms": 1000 * (endpoint - reference / value), "point": value}
            for key, value in thresholds.items()
        },
        "binding": max(thresholds, key=thresholds.get),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_results", type=Path)
    roots = parser.parse_args().pilot_results / "stage2"
    phase = roots / "phase-a/local"
    resume = roots / "phase-b/resume"
    archive = load(phase / "review1-projection.json")
    dev = load(roots / "devset-v1.json")
    counts = load(phase / "review1-metric.json")["counts_by_bin"]
    calibrated = load(resume / "addendum4/project-df-p3-tile.json")
    tune_exact = {
        row["level"]: row for row in map(
            json.loads, (phase / "review1-tune-exact-time.jsonl").read_text().splitlines()
        )
    }
    p5_pairs = load(resume / "receipts/c1-p5/p5-summary.json")
    levels = {}
    for level in (3, 5):
        old = archive["by_level"][str(level)]
        cached = calibrated["levels"][str(level)]
        model = credit_data(
            level, old, dev, cached, load(phase / f"tune-l{level}-analysis.json"), tune_exact[level],
        )
        draws = dev_bootstrap(archive["seed"], archive["draws"], counts, model)
        levels[level] = {
            "df": df_targets(
                level, model, cached["scenarios"]["relative_per_bin"],
                old["targets"]["df"]["tune"]["lower_over_point"], draws,
            ),
            "direct": direct_targets(
                level, load(phase / f"tune-l{level}-estimate.json"), p5_pairs,
                old["targets"]["direct"]["tune"]["lower_over_point"],
            ),
        }
    print(json.dumps({
        "result": "internal design projection",
        "df_credits": ["shared canonical replay + early refusal", "P3 tile"],
        "direct_credits": ["P5"],
        "p6_credit": 0,
        "ordinary_direct_replay_credit": 0,
        "bootstrap_seed": archive["seed"],
        "bootstrap_draws": archive["draws"],
        "levels": levels,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
