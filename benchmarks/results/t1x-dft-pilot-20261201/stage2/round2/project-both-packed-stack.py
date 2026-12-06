"""Project measured packed stack endpoints in the calibrated stream units."""

from __future__ import annotations

import argparse
from collections import defaultdict
import importlib
import json
from pathlib import Path
from statistics import mean

project = importlib.import_module("project-round2")


def shape_coverage(inventory):
    result = {}
    limits = inventory["envelope"]
    for name in ("tune", "development"):
        entry = inventory[name]
        if len(entry["rows"]) != entry["configurations"]:
            raise ValueError(f"incomplete envelope inventory for {name}")
        outside = []
        for row in entry["rows"]:
            inside = all(
                limits[field][0] <= row[key] <= limits[field][1]
                for key, field in (("spherical_aos", "orbital_aos"),
                                   ("spherical_auxiliaries", "auxiliary_aos"))
            ) and all(
                row[key] <= limits[key] for key in ("orbital_max_l", "auxiliary_max_l")
            )
            if inside != row["inside"]:
                raise ValueError(f"wrong shape classification for {row['id']}")
            if not inside:
                outside.append(row["id"])
        if len(outside) != entry["outside_union"]:
            raise ValueError(f"wrong envelope count for {name}")
        if outside:
            raise ValueError(f"route-specific Automatic cost corrections required for {name}: {outside}")
        # For these pinned inputs the uncovered sum is empty at both levels,
        # independent of the per-stream review-1 weights.
        result[name] = dict(
            counted=entry["configurations"], outside=len(outside),
            outside_review1_stream_cost_weight={"3": 0.0, "5": 0.0},
            extrema={key: (min(row[key] for row in entry["rows"]),
                           max(row[key] for row in entry["rows"]))
                     for key in ("spherical_aos", "spherical_auxiliaries", "orbital_max_l",
                                 "auxiliary_max_l")},
        )
    return result


def stable_index(rows, level):
    cases = project.cohort(rows, level, 21)
    cohorts = {role: sum(row["role"] == role for row in cases) for role in ("exact", "fitted")}
    if cohorts != {"exact": 13, "fitted": 8}:
        raise ValueError("unexpected control mix")
    return {row["id"]: row for row in cases}


def timing_stats(cases):
    return {
        role: dict(
            n=len(group), paired_median_mean_s=mean(row["paired_median_s"] for row in group),
            mean_paired_spread_s=mean(row["paired_spread_s"] for row in group),
            resolved=sum(abs(row["paired_median_s"]) > row["paired_spread_s"] for row in group),
            incumbent_mean_s=mean(project.timing(row, "incumbent") for row in group),
            candidate_mean_s=mean(project.timing(row, "candidate") for row in group),
            pairs=sum(len(row["pairs"]) for row in group),
            maxima={metric: max(pair[side]["delta"][metric] for row in group for pair in row["pairs"]
                                for side in ("incumbent", "candidate"))
                    for metric in ("energy_abs", "force_component_abs")},
        )
        for role in ("fitted", "exact")
        for group in [[row for row in cases if row["role"] == role]]
    }


def paired_credits(rows, both, increment=False, zero=False):
    fractional, absolute = defaultdict(list), defaultdict(list)
    for row in rows:
        if row["role"] != "fitted":
            continue
        bin_id = row["bin"]
        delta = 0.0 if zero else row["paired_median_s"]
        relative = delta / project.timing(row, "incumbent")
        if increment:
            prior = both[row["id"]]
            prior_delta = prior["paired_median_s"]
            prior_fraction = prior_delta / project.timing(prior, "incumbent")
            relative = 1 - (1 - prior_fraction) * (1 - relative)
            delta += prior_delta
        absolute[bin_id].append(delta)
        fractional[bin_id].append(relative)
    return {
        "fitted_paired_fractional_saving_by_bin": [mean(fractional[i]) for i in range(6)],
        "fitted_paired_saving_seconds_by_bin": [mean(absolute[i]) for i in range(6)],
    }


def project_arms(pilot, summary, inventory):
    coverage = shape_coverage(inventory)
    levels, differences = {}, []
    for level, ctx in project.inputs(pilot).items():
        both = stable_index(summary["both"], level)
        groups = {arm: stable_index(rows, level) for arm, rows in summary.items()}
        if any(group.keys() != both.keys() for group in groups.values()):
            raise ValueError("paired arms have different cohorts")
        levels[str(level)] = arms = {}
        for arm, cases in (("automatic", both), *groups.items()):
            rows = list(cases.values())
            credits = paired_credits(rows, both, increment=arm.startswith("both-"),
                                     zero=arm == "automatic")
            exact = project.exact_costs(
                [row for row in rows if row["role"] == "exact"],
                ctx["exact_case"]["exact"], "incumbent" if arm == "automatic" else "candidate",
            )
            scenarios = {}
            for calibration in project.CALIBRATIONS:
                state, samples = project.assemble(ctx, {**credits, **exact}, calibration)
                scenarios[calibration] = dict(
                    project.summarize(ctx, state, samples),
                    margin=project.equivalent_fraction(
                        ctx, ctx["c1"], {**ctx["c1"], **credits}, calibration,
                    ),
                )
            arms[arm] = dict(credits, **exact, scenarios=scenarios)
            if arm != "automatic":
                arms[arm]["timing"] = timing_stats(rows)
        relative, absolute = (arms["all-on"]["scenarios"][key]["checks"]
                              for key in project.CALIBRATIONS)
        differences.extend(
            {"level": level, "criterion": name, "relative": relative[name], "absolute": absolute[name]}
            for name in relative if relative[name] != absolute[name]
        )
        increments = [group for arm, group in groups.items() if arm.startswith("both-")]
        arms["all-on"]["additivity"] = {}
        for role in ("fitted", "exact"):
            residual = [
                row["paired_median_s"] - both[key]["paired_median_s"]
                - sum(group[key]["paired_median_s"] for group in increments)
                for key, row in groups["all-on"].items() if row["role"] == role
            ]
            arms["all-on"]["additivity"][role] = dict(
                mean_direct_minus_sum_s=mean(residual), max_abs_per_case_s=max(map(abs, residual)),
            )
    primary = [grid["all-on"]["scenarios"]["relative_per_bin"] for grid in levels.values()]
    return dict(
        classification="internal projection from cold plain E+F pairs",
        coverage=coverage, levels=levels,
        stream_check_triggered=bool(differences), criteria_disagreements=differences,
        relative_qualifies=all(row["margin"]["meets_margin"] and all(row["checks"].values())
                               for row in primary),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "summary", "inventory"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    read = project.model.load
    print(json.dumps(project_arms(args.pilot, read(args.summary), read(args.inventory)), indent=2,
                     allow_nan=False))


if __name__ == "__main__":
    main()
