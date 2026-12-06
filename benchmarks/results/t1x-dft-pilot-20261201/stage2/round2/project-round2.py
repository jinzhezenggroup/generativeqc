"""Project paired endpoint changes onto the review-1 stream cost model."""

from __future__ import annotations

from argparse import ArgumentParser
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import invert_projection as model


CALIBRATIONS = ("relative_per_bin", "absolute_per_bin")


def inputs(pilot):
    stage = pilot / "stage2"
    phase = stage / "phase-a/local"
    archive = model.load(phase / "review1-projection.json")
    dev = model.load(stage / "devset-v1.json")
    counts = model.load(phase / "review1-metric.json")["counts_by_bin"]
    exact = {row["level"]: row for row in map(
        json.loads, (phase / "review1-tune-exact-time.jsonl").read_text().splitlines()
    )}
    c1 = model.load(stage / "phase-b/resume/addendum4/project-df-p3-tile.json")["levels"]
    required = model.load(stage / "round2/inverted-targets.json")["levels"]
    return {
        level: dict(
            level=level, grid=archive["by_level"][str(level)],
            seed=archive["seed"], draws=archive["draws"], dev=dev, counts=counts,
            exact_case=exact[level], c1=c1[str(level)], required=required[str(level)],
            analysis=model.load(phase / f"tune-l{level}-analysis.json"),
        )
        for level in (3, 5)
    }


def cohort(rows, level, size):
    cases = [row for row in rows if row["level"] == level]
    if len(cases) != size or len({row["id"] for row in cases}) != size:
        raise ValueError(f"expected {size} distinct control geometries at L{level}")
    if any(row.get("issues") or row.get("work_agrees", True) is False for row in cases):
        raise ValueError(f"validation issue in a control at L{level}")
    for row in cases:
        if "pairs" in row and (
            len(row["pairs"]) < 3
            or any(pair["candidate"][key] != pair["incumbent"][key]
                   for pair in row["pairs"] for key in ("iterations", "fock_builds"))
        ):
            raise ValueError(f"incomplete or unequal paired work for {row['id']} L{level}")
    return cases


def timing(row, arm):
    if "pairs" in row:
        return median(pair[arm]["seconds"] for pair in row["pairs"])
    return row["median_seconds"][arm]


def per_bin(rows, function):
    return [mean(function(row) for row in rows if row["bin"] == i) for i in range(6)]


def fitted_credits(ordinary):
    return {
        "fitted_paired_fractional_saving_by_bin": per_bin(
            ordinary, lambda row: row["paired_median_s"] / timing(row, "incumbent")
        ),
        "fitted_paired_saving_seconds_by_bin": per_bin(ordinary, lambda row: row["paired_median_s"]),
    }


def exact_costs(exact, tune_id, arm):
    (tune,) = (row for row in exact if row["id"] == tune_id)
    return {
        "dev_exact_endpoint_seconds_by_bin": per_bin(
            [row for row in exact if row["id"] != tune_id], lambda row: timing(row, arm)
        ),
        "tune_exact_endpoint_seconds": timing(tune, arm),
    }


def assemble(ctx, credits, calibration):
    state = model.credit_data(ctx["level"], ctx["grid"], ctx["dev"], credits,
                              ctx["analysis"], ctx["exact_case"], calibration)
    samples = model.dev_bootstrap(ctx["seed"], ctx["draws"], ctx["counts"], state)
    return state, samples


def summarize(ctx, state, samples):
    tune_reference = model.weighted(state["full_reference"], state["w_tune"])
    dev_reference = model.weighted(state["full_reference"], state["w_dev"])
    tune_point = tune_reference / (state["tune_fit"] + state["tune_exact"])
    width = ctx["grid"]["targets"]["df"]["tune"]["lower_over_point"]
    lower = tune_point * width
    point_margin = 1.2 / width + 0.02
    dev_draws = [r / (f + e) for f, e, r in samples]
    left = model.lower95(dev_draws)
    right = -model.lower95([-ratio for ratio in dev_draws])
    return dict(
        tune_point=tune_point, tune_lower=lower, tune_margin_target=point_margin,
        development_point=dev_reference / (state["dev_fit"] + state["dev_exact"]),
        development_ci95=[left, right], development_lower=left,
        fitted_stream_s_by_bin=state["fit"],
        checks=dict(tune_lower_gt_1p2=lower > 1.2, tune_point_margin=tune_point >= point_margin,
                    development_lower_ge_1p22=left >= 1.22),
    )


def equivalent_fraction(ctx, prior, proposed, calibration):
    baseline, base_samples = assemble(ctx, prior, "relative_per_bin")
    candidate, cand_samples = assemble(ctx, proposed, calibration)
    binding = ctx["required"]["df"]["binding"]

    if binding == "tune_point_margin_0p02":
        reference = model.weighted(baseline["full_reference"], baseline["w_tune"])
        goal = reference / (candidate["tune_fit"] + candidate["tune_exact"])

        def objective(fraction):
            return reference / (baseline["tune_fit"] * (1 - fraction) + baseline["tune_exact"])
    elif binding == "development_lower_ge_1p22":
        goal = model.lower95([r / (f + e) for f, e, r in cand_samples])

        def objective(fraction):
            return model.lower95([r / (f * (1 - fraction) + e) for f, e, r in base_samples])
    else:
        raise ValueError(f"unknown binding criterion {binding}")

    minimum = 0.0
    if objective(0) > goal:
        minimum = -1.0
        while objective(minimum) > goal:
            minimum *= 2
    x = model.required_fraction(objective, goal, minimum)
    required = ctx["required"]["df"]["required"][binding]["additional_fraction_of_fitted_endpoint"]
    return dict(binding=binding, binding_value=goal, equivalent_uniform_fraction=x,
                binding_required_fraction=required, margin_required_fraction=1.5 * required,
                meets_margin=x >= 1.5 * required)


def packed_report(pilot, rows):
    levels = {}
    for level, ctx in inputs(pilot).items():
        cases = cohort(rows, level, 21)
        ordinary = [row for row in cases if row["role"] == "fitted"]
        exact = [row for row in cases if row["role"] == "exact"]
        if (len(ordinary), len(exact)) != (8, 13):
            raise ValueError(f"invalid fitted/exact mix at L{level}")
        credits = fitted_credits(ordinary)
        costs = exact_costs(exact, ctx["exact_case"]["exact"], "candidate")
        scenarios = {}
        for calibration in CALIBRATIONS:
            state, samples = assemble(ctx, {**credits, **costs}, calibration)
            scenarios[calibration] = dict(
                summarize(ctx, state, samples),
                margin=equivalent_fraction(ctx, ctx["c1"], {**ctx["c1"], **credits}, calibration),
            )
        base_exact = mean(timing(row, "incumbent") for row in exact)
        candidate_exact = mean(timing(row, "candidate") for row in exact)
        exact_spread = mean(row["paired_spread_s"] for row in exact)
        levels[str(level)] = {
            **credits, **costs, "fitted_incumbent_cold_seconds_by_bin":
                per_bin(ordinary, lambda row: timing(row, "incumbent")),
            "fitted_candidate_cold_seconds_by_bin": per_bin(ordinary, lambda row: timing(row, "candidate")),
            "exact_incumbent_mean_s": base_exact, "exact_candidate_mean_s": candidate_exact,
            "exact_repeat_spread_s": exact_spread,
            "exact_no_regression_beyond_spread": candidate_exact - base_exact <= exact_spread,
            "scenarios": scenarios,
        }
    passes = {
        calibration: all(all(item["scenarios"][calibration]["checks"].values())
                         and item["scenarios"][calibration]["margin"]["meets_margin"]
                         and item["exact_no_regression_beyond_spread"]
                         for item in levels.values())
        for calibration in CALIBRATIONS
    }
    return dict(classification="internal projection of paired effects onto the review-1 stream model",
                fitted_credit_convention="packed replaces P3; F1 is excluded",
                branch="A" if passes["relative_per_bin"] else "B", passes=passes, levels=levels)


def f1_report(pilot, rows):
    levels = {}
    for level, ctx in inputs(pilot).items():
        cases = cohort(rows, level, 9)
        ordinary = [row for row in cases if row["role"] == "fitted"]
        if len(ordinary) != 8:
            raise ValueError(f"F1 fixture needs the eight fitted controls at L{level}")
        credits = fitted_credits(ordinary)
        p3 = ctx["c1"]["fitted_paired_fractional_saving_by_bin"]
        fractions = credits["fitted_paired_fractional_saving_by_bin"]
        independent = {**ctx["c1"], "fitted_paired_fractional_saving_by_bin": [
            1 - (1 - a) * (1 - b) for a, b in zip(p3, fractions, strict=True)
        ]}
        levels[str(level)] = {
            **credits,
            "isolated_f1_against_p3_baseline": equivalent_fraction(
                ctx, ctx["c1"], {**ctx["c1"], **credits}, "relative_per_bin"
            ),
            "if_independent_of_p3_unmeasured": equivalent_fraction(
                ctx, ctx["c1"], independent, "relative_per_bin"
            ),
        }
    return dict(classification="internal F1 projection in stream fractions; no packed combination",
                levels=levels)


def check_null(projection, expected):
    fields = dict(tune_point="tune_point", tune_lower="tune_lower_projected_at_original_relative_width",
                  development_point="dev_point", development_lower="dev_projection_ci95")
    errors = {}
    for level, record in projection["levels"].items():
        errors[level] = {}
        target = expected["levels"][level]["expected"]
        for calibration, scenario in record["scenarios"].items():
            errors[level][calibration] = {}
            for new, old in fields.items():
                wanted = target[old] if new != "development_lower" else target[old][0]
                errors[level][calibration][new] = scenario[new] - wanted
                if not math.isclose(scenario[new], wanted, rel_tol=0.0, abs_tol=5e-14):
                    raise ValueError(f"zero-credit null disagrees at L{level} {calibration} {new}")
    return dict(status="PASS", observed_minus_expected=errors)


def direct_report(pilot, rows):
    levels = {}
    for level, ctx in inputs(pilot).items():
        cases = cohort(rows, level, 21)
        prior = ctx["required"]["direct"]
        baseline = prior["projected_mean_s_after_p5"]
        reference = prior["reference_mean_s"]
        width = ctx["grid"]["targets"]["direct"]["tune"]["lower_over_point"]
        fraction = mean(row["paired_median_s"] / timing(row, "incumbent") for row in cases)
        delta = mean(row["paired_median_s"] for row in cases)
        result = {}
        for calibration, saving in (("delta", delta), ("relative", baseline * fraction)):
            endpoint = baseline - saving
            if endpoint <= 0:
                raise ValueError(f"nonpositive Direct stream projection at L{level}")
            point = reference / endpoint
            result[calibration] = dict(candidate_s=endpoint, tune_point=point, tune_lower=point * width,
                                       checks=dict(tune_point=point >= 1.30, tune_lower=point * width > 1.2))
        levels[str(level)] = result
    return levels


def controls(path):
    rows = model.load(path)
    return rows["controls"] if isinstance(rows, dict) else rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("df", type=Path)
    parser.add_argument("direct", type=Path, nargs="?")
    parser.add_argument("--f1", action="store_true")
    parser.add_argument("--null-expected", type=Path)
    args = parser.parse_args()
    df = f1_report(args.pilot, controls(args.df)) if args.f1 else packed_report(args.pilot, controls(args.df))
    if args.null_expected:
        df["null_check"] = check_null(df, model.load(args.null_expected))
    output = dict(df=df, direct=direct_report(args.pilot, controls(args.direct))) if args.direct else df
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
