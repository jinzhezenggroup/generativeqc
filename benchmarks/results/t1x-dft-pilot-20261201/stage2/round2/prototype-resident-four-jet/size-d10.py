"""D9 L5 estimator sensitivity to a uniform cold paired-median improvement."""

from __future__ import annotations

import argparse
import copy
import gzip
import importlib
import json
from pathlib import Path

packed = importlib.import_module("project-both-packed-stack")
project = packed.project


def evaluate(ctx, rows, deltas_ms):
    adjusted = copy.deepcopy(rows)
    for row in adjusted:
        if row["role"] == "fitted":
            row["paired_median_s"] += deltas_ms[row["bin"]] / 1000
    exact = project.exact_costs(
        [row for row in adjusted if row["role"] == "exact"],
        ctx["exact_case"]["exact"], "candidate",
    )
    fitted = packed.paired_credits(adjusted, None)
    credit = {**ctx["c1"], **fitted}
    result = project.equivalent_fraction(ctx, ctx["c1"], credit, "relative_per_bin")
    return result["equivalent_uniform_fraction"], fitted, exact


def solve(ctx, rows):
    base, fitted, exact = evaluate(ctx, rows, [0] * 6)
    meta = ctx["grid"]
    target = 1.5 * ctx["required"]["df"]["required"][
        ctx["required"]["df"]["binding"]]["additional_fraction_of_fitted_endpoint"]
    outputs = []
    for ms in (0, 5, 10, 20, 30, 40):
        fraction = base if not ms else evaluate(ctx, rows, [ms] * 6)[0]
        outputs.append(dict(uniform_fitted_delta_ms=ms, x=fraction))
    lo, hi = 0., 40.
    assert outputs[0]["x"] < target <= outputs[-1]["x"]
    while hi - lo > 0.01:
        mid = (hi + lo) / 2
        if evaluate(ctx, rows, [mid] * 6)[0] >= target:
            hi = mid
        else:
            lo = mid

    weights = []
    masses = [a * w * (1 - r) for a, w, r in zip(
        meta["tune_fitted_bin_seconds"], meta["w_dev"], meta["route_rates"], strict=True
    )]
    for i in range(6):
        delta = [0] * 6
        delta[i] = 1
        weights.append(dict(
            bin=i, tune_stream_weight=meta["w_tune"][i],
            development_stream_weight=meta["w_dev"][i],
            development_fitted_work_share=masses[i]/sum(masses),
            paired_fitted_fraction=fitted["fitted_paired_fractional_saving_by_bin"][i],
            delta_x_from_one_ms_in_bin=evaluate(ctx, rows, delta)[0]-base,
        ))
    return dict(grid=5, role="design aid only", target=target, curves=outputs,
                crossing_delta_ms=dict(lower=lo,upper=hi),
                exact_endpoints_measured_and_held=exact,
                x_exact_convention="registered equivalent_fraction keeps exact costs at C1 inputs",
                bin_weights=weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "summary", "d9_projection", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.summary.suffix == ".gz":
        with gzip.open(args.summary, "rt") as source:
            summary = json.load(source)
    else:
        summary = json.loads(args.summary.read_text())
    context = project.inputs(args.pilot)[5]
    rows = list(packed.stable_index(summary["declared"],5).values())
    result = solve(context, rows)
    anchor = json.loads(args.d9_projection.read_text())["levels"]["5"]["declared"]["scenarios"][
        "relative_per_bin"]["margin"]["equivalent_uniform_fraction"]
    assert abs(result["curves"][0]["x"]-anchor) < 1e-13, (anchor,result["curves"][0])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
