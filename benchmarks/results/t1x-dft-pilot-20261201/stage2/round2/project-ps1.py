"""Adjudicate packed-single using measured endpoints in the frozen review-1 model."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from statistics import mean


def load_model():
    spec = importlib.util.spec_from_file_location(
        "invert_projection", Path(__file__).with_name("invert_projection.py")
    )
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    return model


def case_summary(rows, role):
    group = [row for row in rows if row["role"] == role]
    return {
        "n": len(group),
        **{
            f"{arm}_endpoint_ms": 1000 * mean(r["median_seconds"][arm] for r in group)
            for arm in ("incumbent", "candidate")
        },
        "paired_mean_saving_ms": 1000 * mean(r["paired_median_s"] for r in group),
        "mean_paired_repeat_range_ms": 1000 * mean(r["paired_spread_s"] for r in group),
        "individual_savings_above_spread": sum(
            r["paired_median_s"] > r["paired_spread_s"] for r in group
        ),
        "unresolved_spread": [
            r["id"] for r in group if abs(r["paired_median_s"]) <= r["paired_spread_s"]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_results", type=Path)
    parser.add_argument("pairs", type=Path)
    args = parser.parse_args()
    review = load_model()
    load = review.load
    stage2 = args.pilot_results / "stage2"
    phase = stage2 / "phase-a/local"
    archive = load(phase / "review1-projection.json")
    counts = load(phase / "review1-metric.json")["counts_by_bin"]
    dev = load(stage2 / "devset-v1.json")
    tune_exact = {
        row["level"]: row for row in map(
            json.loads, (phase / "review1-tune-exact-time.jsonl").read_text().splitlines()
        )
    }
    pairs = load(args.pairs)
    if len(pairs) != 42 or len({(p["level"], p["id"]) for p in pairs}) != 42:
        raise ValueError("PS-1 needs all 21 controls at each level")
    levels = {}
    for level, min_saving in ((3, 108.2), (5, 180.2)):
        old = archive["by_level"][str(level)]
        observations = [row for row in pairs if row["level"] == level]
        fitted = case_summary(observations, "fitted")
        exact = case_summary(observations, "exact")
        if (fitted["n"], exact["n"]) != (8, 13):
            raise ValueError(f"unexpected cohort at level {level}")
        tune_id = tune_exact[level]["exact"]
        (tune_case,) = (r for r in observations if r["id"] == tune_id and r["role"] == "exact")
        exact_tune = tune_case["median_seconds"]["candidate"]
        fitted_bins = [
            mean(r["median_seconds"]["candidate"]
                 for r in observations if r["bin"] == i and r["role"] == "fitted")
            for i in range(6)
        ]
        exact_bins = [
            mean(r["median_seconds"]["candidate"] for r in observations
                 if r["bin"] == i and r["role"] == "exact" and r["id"] != tune_id)
            for i in range(6)
        ]
        # credit_data accepts per-bin scaling. Set it so the input costs are
        # the absolute PS-1 endpoint estimates. This also scales the historical
        # fitted residuals used in the original tune/development model.
        replacement = {
            "fitted_paired_fractional_saving_by_bin": [
                1 - observed / old_cost for observed, old_cost in zip(
                    fitted_bins, old["tune_fitted_bin_seconds"], strict=True
                )
            ],
            "dev_exact_endpoint_seconds_by_bin": exact_bins,
            "tune_exact_endpoint_seconds": exact_tune,
        }
        recorded_tune = load(phase / f"tune-l{level}-analysis.json")
        model = review.credit_data(level, old, dev, replacement, recorded_tune, tune_exact[level])
        dev_draws = review.dev_bootstrap(archive["seed"], archive["draws"], counts, model)
        width = old["targets"]["df"]["tune"]["lower_over_point"]
        tune_reference = review.weighted(model["full_reference"], model["w_tune"])
        dev_reference = review.weighted(model["full_reference"], model["w_dev"])
        tune_point = tune_reference / (model["tune_fit"] + model["tune_exact"])
        dev_point = dev_reference / (model["dev_fit"] + model["dev_exact"])
        tune_lower = tune_point * width

        def dev_lower_at(fraction):
            return review.lower95([ref / (f * (1 - fraction) + e) for f, e, ref in dev_draws])

        dev_lower = dev_lower_at(0)
        margin = 1.2 / width + 0.02

        def tune_fitted_ms_required(target):
            saving = model["tune_fit"] + model["tune_exact"] - tune_reference / target
            return max(0.0, 1000 * saving / model["tune_fitted_mass"])

        required = {
            "tune_lower_gt_1p2": tune_fitted_ms_required(1.2 / width),
            "tune_point_above_boundary_with_0p02_margin": tune_fitted_ms_required(margin),
            "development_lower_ge_1p22": (
                1000 * review.required_fraction(dev_lower_at, 1.22)
                * model["dev_fit"] / model["dev_fitted_mass"]
            ),
        }
        checks = {
            "tune_lower_gt_1p2": tune_lower > 1.2,
            "tune_point_above_boundary_with_0p02_margin": tune_point >= margin,
            "development_lower_ge_1p22": dev_lower >= 1.22,
            "fitted_saving_pass": fitted["paired_mean_saving_ms"] >= min_saving,
            "exact_mean_regression_within_repeat_range": (
                exact["incumbent_endpoint_ms"] - exact["candidate_endpoint_ms"]
                >= -exact["mean_paired_repeat_range_ms"]
            ),
            "engagement_and_validation_pass": all(not r["issues"] for r in observations),
        }
        levels[str(level)] = {
            "fitted": fitted, "exact": exact,
            "candidate_fitted_seconds_by_bin": fitted_bins,
            "candidate_development_exact_seconds_by_bin": exact_bins,
            "candidate_tune_exact_seconds": exact_tune,
            "tune_point": tune_point, "tune_lower": tune_lower, "tune_point_required": margin,
            "development_point": dev_point, "development_lower": dev_lower,
            "additional_fitted_endpoint_ms_required": required,
            "minimum_paired_fitted_saving_ms": min_saving,
            "checks": checks,
            "issues": {r["id"]: r["issues"] for r in observations if r["issues"]},
        }
    print(json.dumps({
        "classification": "internal projection, absolute candidate endpoints, no additive credits",
        "exact_mean_repeat_range_definition": "mean of per-control paired repeat ranges",
        "bootstrap_seed": archive["seed"], "bootstrap_draws": archive["draws"],
        "branch": "A" if all(all(v["checks"].values()) for v in levels.values()) else "B",
        "levels": levels,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
