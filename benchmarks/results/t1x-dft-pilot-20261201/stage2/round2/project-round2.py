"""Apply the review-1 model to combined branch endpoint receipts."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean

import invert_projection as model


def classify(level, observations):
    cases = [row for row in observations if row["level"] == level]
    if len(cases) != 21 or len({row["id"] for row in cases}) != 21:
        raise ValueError(f"expected 21 unique combined controls at L{level}")
    if any(not row["work_agrees"] for row in cases):
        raise ValueError(f"work changed in combined controls at L{level}")
    return cases


def per_bin(cases, arm):
    return [mean(row["median_seconds"][arm] for row in cases if row["bin"] == index)
            for index in range(6)]


def df_projection(level, grid, baseline, counts, dev, analysis, exact_case, cases, fractional=False):
    ordinary = [row for row in cases if row["role"] == "fitted"]
    exact = [row for row in cases if row["role"] == "exact"]
    if (len(ordinary), len(exact)) != (8, 13):
        raise ValueError(f"combined DF must retain both control classes at L{level}")
    fitted = per_bin(ordinary, "candidate")
    if fractional:
        divisors = per_bin(ordinary, "incumbent")
    else:
        divisors = grid["tune_fitted_bin_seconds"]
    candidate_exact = per_bin([row for row in exact if row["id"] != exact_case["exact"]],
                              "candidate")
    (tune_exact,) = (row["median_seconds"]["candidate"] for row in exact
                    if row["id"] == exact_case["exact"])
    state = model.credit_data(level, grid, dev, {
        "fitted_paired_fractional_saving_by_bin": [1 - new / old for new, old in zip(fitted, divisors, strict=True)],
        "dev_exact_endpoint_seconds_by_bin": candidate_exact,
        "tune_exact_endpoint_seconds": tune_exact,
    }, analysis, exact_case)
    samples = model.dev_bootstrap(baseline["seed"], baseline["draws"], counts, state)
    lower_over_point = grid["targets"]["df"]["tune"]["lower_over_point"]
    tune_point = model.weighted(state["full_reference"], state["w_tune"]) / (
        state["tune_fit"] + state["tune_exact"])
    tune_lower = tune_point * lower_over_point
    dev_point = model.weighted(state["full_reference"], state["w_dev"]) / (
        state["dev_fit"] + state["dev_exact"])
    dev_lower = model.lower95([r / (f + e) for f, e, r in samples])
    boundary = 1.2 / lower_over_point + 0.02
    checks = dict(tune_lower=tune_lower > 1.2, tune_margin=tune_point >= boundary,
                  development_lower=dev_lower >= 1.22)
    return dict(tune_point=tune_point, tune_lower=tune_lower, tune_margin_target=boundary,
                development_point=dev_point, development_lower=dev_lower, checks=checks,
                fitted_candidate_s=state["fit"], observed_fitted_s=fitted,
                development_exact_s=candidate_exact, tune_exact_s=tune_exact)


def direct_projection(grid, tune, cases):
    baseline = tune["arms"]["gqc-direct"]["seconds_per_attempted_label"]
    reference = tune["arms"]["gpu4pyscf-direct"]["seconds_per_attempted_label"]
    fitted_incumbent = per_bin(cases, "incumbent")
    fitted_candidate = per_bin(cases, "candidate")
    absolute = model.weighted(fitted_candidate, grid["w_tune"])
    proportional = baseline * model.weighted([c / b for c, b in zip(fitted_candidate, fitted_incumbent, strict=True)],
                                             grid["w_tune"])
    lower_over_point = grid["targets"]["direct"]["tune"]["lower_over_point"]

    def result(endpoint):
        point = reference / endpoint
        lower = point * lower_over_point
        return dict(candidate_s=endpoint, reference_s=reference, tune_point=point, tune_lower=lower,
                    checks=dict(tune_point=point >= 1.30, tune_lower=lower > 1.2))

    return dict(absolute_candidate=result(absolute), paired_scaling_sensitivity=result(proportional),
                candidate_s_by_bin=fitted_candidate, incumbent_s_by_bin=fitted_incumbent,
                observed_paired_mean_ms=1000 * mean(row["paired_median_s"] for row in cases))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("df", type=Path)
    parser.add_argument("direct", type=Path)
    args = parser.parse_args()
    root = args.pilot / "stage2"
    phase = root / "phase-a/local"
    dev = model.load(root / "devset-v1.json")
    baseline = model.load(phase / "review1-projection.json")
    counts = model.load(phase / "review1-metric.json")["counts_by_bin"]
    exact_case = {r["level"]: r for r in map(json.loads,
                  (phase / "review1-tune-exact-time.jsonl").read_text().splitlines())}
    df, direct = (model.load(source)["controls"] for source in (args.df, args.direct))
    levels = {}
    for level in (3, 5):
        grid = baseline["by_level"][str(level)]
        analysis = model.load(phase / f"tune-l{level}-analysis.json")
        estimates = model.load(phase / f"tune-l{level}-estimate.json")
        df_inputs = (level, grid, baseline, counts, dev, analysis, exact_case[level], classify(level, df))
        levels[str(level)] = {
            "df": dict(absolute_candidate=df_projection(*df_inputs),
                       paired_scaling_sensitivity=df_projection(*df_inputs, fractional=True)),
            "direct": direct_projection(grid, estimates, classify(level, direct)),
        }
    passed = all(all(arm["absolute_candidate"]["checks"].values())
                 for arms in levels.values() for arm in arms.values())
    print(json.dumps(dict(classification="internal projection from actual combined diagnostic endpoints",
                          bootstrap_seed=baseline["seed"], draws=baseline["draws"],
                          absolute_endpoint_pass=passed, levels=levels), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
