"""Apply the declared C-alone decision and compare B against the upstream width."""

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, median


def read_lines(path):
    stream = gzip.open(path, "rt") if path.suffix == ".gz" else path.open()
    with stream:
        return [json.loads(line) for line in stream]


def energy_force(before, after):
    return (abs(before["energy"] - after["energy"]),
            max(abs(a - b) for aa, bb in zip(before["forces"], after["forces"], strict=True)
                for a, b in zip(aa, bb, strict=True)))


def summarize(case):
    savings, deltas = [], []
    oracle = {"M2": [], "C2": []}
    for item in case["rounds"]:
        before, after = (item["records"][arm] for arm in oracle)
        savings.append(before["timing"]["seconds"] - after["timing"]["seconds"])
        deltas.append(energy_force(before, after))
        for arm in oracle:
            oracle[arm].append(tuple(item["records"][arm]["oracle_delta"].values()))
    return {**{key: case[key] for key in ("level", "id", "role")},
            "rounds": len(savings), "paired_saving_s": median(savings),
            "paired_spread_s": max(savings) - min(savings),
            "plain_max": [max(values) for values in zip(*deltas, strict=True)],
            "oracle_max": {arm: [max(values) for values in zip(*rows, strict=True)]
                           for arm, rows in oracle.items()}}


def verify_order(plan, cases):
    offsets = Counter()
    for case in cases:
        key = case["level"], case["role"]
        offset = offsets[key]
        offsets[key] += 1
        rule = plan["repeat_rule"][case["role"]]
        arms = rule["arms"]
        if not rule["minimum"] <= len(case["rounds"]) <= rule["maximum"]:
            raise ValueError(f"repeat count outside declaration: {case['id']}")
        for repeat, row in enumerate(case["rounds"]):
            shift = (offset + repeat) % len(arms)
            if (row["n"] != repeat or row["order"] != arms[shift:] + arms[:shift]
                    or list(row["records"]) != row["order"]):
                raise ValueError(f"rotation differs from declaration: {case['id']}")


def write_panel_comparison(out, qualified):
    """B’s reachable arm and #3583 both start with min(512, capacity)."""
    columns = ("level", "id", "role", "A_selected_packed_erf", "upstream_spectral_width",
               "upstream_erf_force_width", "B_spectral_width", "B_erf_force_width",
               "panel_capacity_lower_bound", "retreats_recorded")
    rows = []
    for case in qualified:
        owner = case["arms"]["C2"]
        reachable = owner["selection"]["engaged"]["a_erf_selected"]
        if reachable != (case["role"] == "fitted"):
            raise ValueError("packed fitted owner disagrees with the qualified control route")
        panel = owner["erf_panel"]
        if reachable and not isinstance(panel, int):
            raise ValueError("the reachable B control has no observed upstream panel")
        predicted, capacity_bound, retreats = None, None, None
        if reachable:
            evidence = owner["erf_spectral"]
            n, a = evidence["nbf"], evidence["naux"]
            # Bound the fixed workspace with occupied rank <= n. Both lanes use
            # these same fixed intervals, cutoff, and the same monotone retreat.
            fixed_max = 4 * a * a + 2 * a * n * n + 3 * n * n
            capacity_bound = (evidence["headroom_bytes"] // 8 - fixed_max) // (n * n)
            retreats = sum(evidence[key] for key in
                           ("shell_shrink", "ledger_retries", "allocation_retries"))
            target = min(512, a)
            if capacity_bound >= target and retreats == 0:
                predicted = target
        # A-selected erf forces use the rank-deficient (whitened-response)
        # branch, where the force consumer takes the spectral tile directly.
        rows.append((case["level"], case["id"], case["role"], reachable, panel,
                     panel, predicted, predicted, capacity_bound, retreats))
    with (out / "B-panel-comparison.tsv").open("x", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(["N/A" if x is None else x for x in row] for row in rows)
    unmatched = [r[1] for r in rows if r[3] and r[6] is None]
    return {"controls": len(rows), "reachable": sum(r[3] for r in rows),
            "unresolved": unmatched,
            "equal_when_reachable": not unmatched and all(r[4:6] == r[6:8] for r in rows if r[3])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("qualified", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--paired", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    wanted = [(level, row["id"]) for level in (3, 5) for row in plan["controls"]]
    qualified = read_lines(args.qualified)
    if [(row["level"], row["id"]) for row in qualified] != wanted:
        raise ValueError("qualification inventory differs from the registered controls")
    args.out.mkdir()
    panels = write_panel_comparison(args.out, qualified)
    (args.out / "B-panel-decision.json").write_text(json.dumps(panels, indent=2) + "\n")
    if args.paired is None:
        return
    cases = read_lines(args.paired)
    if [(row["level"], row["id"]) for row in cases] != wanted:
        raise ValueError("timed inventory differs from the declaration")
    verify_order(plan, cases)
    measurements = list(map(summarize, cases))
    results = {}
    for role, n in (("fitted", 8), ("exact", 13)):
        results[role] = {}
        for level in (3, 5):
            cohort = [r for r in measurements if (r["role"], r["level"]) == (role, level)]
            if len(cohort) != n:
                raise ValueError("unexpected number of controls")
            gain = mean(r["paired_saving_s"] for r in cohort)
            spread = mean(r["paired_spread_s"] for r in cohort)
            resolved = sum(r["paired_saving_s"] > r["paired_spread_s"] for r in cohort)
            threshold = plan["decision_rules"]["minimum_fitted_above_spread"]
            results[role][level] = {
                "n": len(cohort), "mean_saving_s": gain, "mean_spread_s": spread,
                "above_spread": resolved,
                "pass": (gain > 0 and resolved >= threshold if role == "fitted" else gain >= -spread),
                "plain_max": [max(values) for values in zip(*(r["plain_max"] for r in cohort), strict=True)],
                "oracle_max": {arm: [max(values) for values in zip(
                    *(r["oracle_max"][arm] for r in cohort), strict=True)] for arm in ("M2", "C2")},
            }
    document = {"levels": results, "pass": all(r["pass"] for group in results.values() for r in group.values())}
    (args.out / "comparison.json").write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    fields = ("level", "role", "id", "rounds", "paired_saving_s", "paired_spread_s")
    with (args.out / "PAIRS.tsv").open("x", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow((*fields, "abs_dE_Eh", "max_abs_dF_Eh_per_bohr", "M2_oracle_abs_dE",
                         "M2_oracle_max_abs_dF", "C2_oracle_abs_dE", "C2_oracle_max_abs_dF"))
        for item in measurements:
            writer.writerow([*(item[k] for k in fields), *item["plain_max"],
                             *item["oracle_max"]["M2"], *item["oracle_max"]["C2"]])


if __name__ == "__main__":
    main()
