"""Read back the measured declaring comparison under both calibrations."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys

# Reuse the registered calibrated estimator and envelope audit.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
packed = importlib.import_module("project-both-packed-stack")
project = packed.project
readback = importlib.import_module("read-both-packed-stack")


def project_decision(pilot, summary, inventory):
    coverage = packed.shape_coverage(inventory)
    levels, disagreements = {}, []
    for level, ctx in project.inputs(pilot).items():
        cohorts = list(packed.stable_index(summary["declared"], level).values())
        exact_rows = [row for row in cohorts if row["role"] == "exact"]
        levels[str(level)] = arms = {}
        for arm, zero, side in (("automatic", True, "incumbent"), ("declared", False, "candidate")):
            credits = packed.paired_credits(cohorts, None, zero=zero)
            exact = project.exact_costs(exact_rows, ctx["exact_case"]["exact"], side)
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
        arms["declared"]["timing"] = packed.timing_stats(cohorts)
        relative, absolute = (arms["declared"]["scenarios"][key]["checks"]
                              for key in project.CALIBRATIONS)
        disagreements.extend(
            dict(level=level, criterion=key, relative=relative[key], absolute=absolute[key])
            for key in relative if relative[key] != absolute[key]
        )
    primary = [row["declared"]["scenarios"]["relative_per_bin"] for row in levels.values()]
    return dict(
        classification="internal model projection using the preregistered plain E+F pairs",
        coverage=coverage, levels=levels, criteria_disagreements=disagreements,
        stream_check_triggered=bool(disagreements),
        relative_qualifies=all(row["margin"]["meets_margin"] and all(row["checks"].values())
                               for row in primary),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("pilot", "summary", "envelope", "raw", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    load = project.model.load
    summary = load(args.summary)
    result = project_decision(args.pilot, summary, load(args.envelope))
    for name, value in (("projection.json", result),
                        ("paired-readback.json", readback.paired(args.raw, summary))):
        (args.out / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
