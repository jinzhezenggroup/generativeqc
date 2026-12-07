"""Reduce only the source-matched cold rounds and project the retained stack."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
from importlib import import_module
import json
from pathlib import Path
from statistics import mean, median
import sys

ROUND2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROUND2))
sys.path.insert(0, str(ROUND2 / "prototype-packed-planner-xc"))
projection = import_module("project-declared")


def delta(before, after):
    return {
        "energy_abs": abs(before["energy"] - after["energy"]),
        "force_component_abs": max(
            abs(a - b)
            for ra, rb in zip(before["forces"], after["forces"], strict=True)
            for a, b in zip(ra, rb, strict=True)
        ),
    }


def maxima(values):
    values = list(values)
    return {key: max(row[key] for row in values) for key in values[0]}


def summarize(case, incumbent, candidate):
    compact = []
    changes, agreement = [], []
    fields = ("id", "stream", "role", "bin", "level")
    for item in case["rounds"]:
        original, updated = (item["records"][name] for name in (incumbent, candidate))
        changes.append(original["timing"]["seconds"] - updated["timing"]["seconds"])
        agreement.append(delta(original, updated))
        compact.append({
            side: dict(seconds=row["timing"]["seconds"], iterations=row["iterations"],
                       fock_builds=row["fock_builds"], delta=row["oracle_delta"])
            for side, row in (("incumbent", original), ("candidate", updated))
        })
    return dict(
        {name: case[name] for name in fields},
        incumbent=incumbent, candidate=candidate, issues=[], pairs=compact,
        paired_median_s=median(changes), paired_spread_s=max(changes) - min(changes),
        plain_agreement=maxima(agreement),
        oracle_max={side: maxima(pair[side]["delta"] for pair in compact)
                    for side in ("incumbent", "candidate")},
    )


def stats(cases):
    return dict(
        n=len(cases),
        mean_paired_saving_s=mean(row["paired_median_s"] for row in cases),
        mean_paired_spread_s=mean(row["paired_spread_s"] for row in cases),
        above_spread=sum(row["paired_median_s"] > row["paired_spread_s"] for row in cases),
        below_negative_spread=sum(row["paired_median_s"] < -row["paired_spread_s"] for row in cases),
        plain_agreement=maxima(row["plain_agreement"] for row in cases),
        oracle_max={side: maxima(row["oracle_max"][side] for row in cases)
                    for side in ("incumbent", "candidate")},
    )


def read_rounds(path, plan):
    stream = gzip.open(path, "rt") if path.suffix == ".gz" else path.open()
    with stream:
        cases = [json.loads(line) for line in stream]
    wanted = [(level, row["id"]) for level in (3, 5) for row in plan["controls"]]
    if [(row["level"], row["id"]) for row in cases] != wanted:
        raise ValueError("the timed controls differ from the declaration")
    offsets = Counter()
    for case in cases:
        cohort = case["level"], case["role"]
        rule = plan["repeat_rule"][case["role"]]
        arms = rule["arms"]
        offset = offsets[cohort]
        offsets[cohort] += 1
        if not rule["minimum"] <= len(case["rounds"]) <= rule["maximum"]:
            raise ValueError(f"repeat count outside the declaration: {case['id']}")
        for repeat, row in enumerate(case["rounds"]):
            shift = (offset + repeat) % len(arms)
            if (row["n"] != repeat or row["order"] != arms[shift:] + arms[:shift]
                    or list(row["records"]) != row["order"]):
                raise ValueError(f"rotation differs from the declaration: {case['id']}")
    return cases


def read_json(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "declaration", "records", "envelope", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    plan = read_json(args.declaration)
    cases = read_rounds(args.records, plan)
    fits = {
        "A": ("M", "A"), "C": ("A", "AC"), "B": ("AC", "ACB"),
        "ACB_minus_M": ("M", "ACB"), "AC_minus_M": ("M", "AC"),
    }
    paired = {label: [summarize(row, *pair) for row in cases if row["role"] == "fitted"]
              for label, pair in fits.items()}
    paired["A_exact"] = [summarize(row, "M", "A") for row in cases if row["role"] == "exact"]
    levels = {label: {str(l): stats([row for row in rows if row["level"] == l]) for l in (3, 5)}
              for label, rows in paired.items()}
    threshold = plan["decision_rules"]["minimum_fitted_above_spread"]

    def resolved(label):
        return all(row["mean_paired_saving_s"] > 0 and row["above_spread"] >= threshold
                   for row in levels[label].values())

    exact_ok = all(row["mean_paired_saving_s"] >= -row["mean_paired_spread_s"]
                   for row in levels["A_exact"].values())
    decisions = {"A": resolved("A") and exact_ok, "C": resolved("C"), "B": resolved("B")}
    retained = "ACB_minus_M" if decisions["B"] else "AC_minus_M"
    projected = projection.project_decision(
        args.pilot, {"declared": [*paired[retained], *paired["A_exact"]]}, read_json(args.envelope)
    )
    with (args.out / "increment-summary.json").open("x") as stream:
        json.dump(dict(levels=levels, passed=decisions, exact_ok=exact_ok,
                       stop=not (decisions["A"] and decisions["C"]),
                       projected_comparison=retained, projection=projected), stream,
                  indent=2, allow_nan=False)
        stream.write("\n")
    with (args.out / "PAIRS.tsv").open("x", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("increment", "level", "role", "id", "rounds", "paired_saving_s",
                         "paired_spread_s", "plain_delta_energy_eh", "plain_delta_force_eh_bohr",
                         "oracle_incumbent_energy_eh", "oracle_incumbent_force_eh_bohr",
                         "oracle_candidate_energy_eh", "oracle_candidate_force_eh_bohr"))
        for label, group in paired.items():
            for row in group:
                writer.writerow((label, row["level"], row["role"], row["id"], len(row["pairs"]),
                                 row["paired_median_s"], row["paired_spread_s"],
                                 *row["plain_agreement"].values(),
                                 *row["oracle_max"]["incumbent"].values(),
                                 *row["oracle_max"]["candidate"].values()))


if __name__ == "__main__":
    main()
