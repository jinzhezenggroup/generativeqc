"""Summarize paired timings and work using the receipts from completed stages."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean, median


def load(path):
    return json.loads(path.read_text())


def reduce_control(row):
    pairs = row["pairs"]
    if len(pairs) < 3:
        raise ValueError(f"incomplete repeat set for {row['id']} L{row['level']}")
    levels = {
        arm: dict(
            endpoint_s=median(pair[arm]["seconds"] for pair in pairs),
            iterations=sorted({pair[arm]["iterations"] for pair in pairs}),
            fock_builds=sorted({pair[arm]["fock_builds"] for pair in pairs}),
            oracle_delta={
                key: max(pair[arm]["delta"][key] for pair in pairs)
                for key in ("energy_abs", "force_component_abs")
            },
        )
        for arm in ("incumbent", "candidate")
    }
    return dict(
        id=row["id"], level=row["level"], bin=row["bin"], role=row["role"],
        n_pairs=len(pairs), median_seconds={arm: value["endpoint_s"] for arm, value in levels.items()},
        paired_median_s=row["paired_median_s"], paired_spread_s=row["paired_spread_s"],
        work_agrees=all(levels["incumbent"][key] == levels["candidate"][key]
                        for key in ("iterations", "fock_builds")),
        numerical_parity={key: max((pair.get("endpoint_parity") or {}).get(key, 0.0) for pair in pairs)
                          for key in ("energy_abs", "force_component_abs")} if "endpoint_parity" in pairs[0] else None,
        levels=levels,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("--exit", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--screened-subset", action="store_true",
                        help="allow the intentionally smaller F1 cohort")
    args = parser.parse_args()
    if int(args.exit.read_text()) != 0:
        raise ValueError("the stage did not finish successfully")
    controls = [reduce_control(row) for row in load(args.pairs)]
    traces = load(args.trace) if args.trace else {}
    items = {}
    for level in (3, 5):
        tuples = [r for r in controls if r["level"] == level]
        expected = 9 if args.screened_subset else 21
        if len(tuples) != expected or len({r["id"] for r in tuples}) != expected:
            raise ValueError(f"expected {expected} unique controls on L{level}")
        groups = (("direct", tuples),) if args.direct else (
            (role, [row for row in tuples if row["role"] == role]) for role in ("fitted", "exact")
        )
        result = {}
        for label, entries in groups:
            result[label] = dict(
                n=len(entries), repeat_min=min(r["n_pairs"] for r in entries),
                repeat_max=max(r["n_pairs"] for r in entries),
                mean_endpoint_s={
                    arm: mean(row["median_seconds"][arm] for row in entries)
                    for arm in ("incumbent", "candidate")
                },
                mean_paired_ms=1000 * mean(row["paired_median_s"] for row in entries),
                mean_spread_ms=1000 * mean(row["paired_spread_s"] for row in entries),
                positive_above_spread=sum(row["paired_median_s"] > row["paired_spread_s"]
                                          for row in entries),
                all_work_agrees=all(row["work_agrees"] for row in entries),
                unresolved_spread=[row["id"] for row in entries if abs(row["paired_median_s"])
                                   <= row["paired_spread_s"]],
                max_candidate_oracle={
                    key: max(row["levels"]["candidate"]["oracle_delta"][key] for row in entries)
                    for key in ("energy_abs", "force_component_abs")
                },
                max_incumbent_candidate={
                    key: max(row["numerical_parity"][key] for row in entries)
                    for key in ("energy_abs", "force_component_abs")
                } if all(row["numerical_parity"] for row in entries) else None,
            )
        result["memory_trace"] = {
            arm: max((row[f"{arm}_peak_sampled"] for row in traces.get(str(level), [])
                      if row.get(f"{arm}_peak_sampled") is not None), default=None)
            for arm in ("incumbent", "candidate")
        }
        items[str(level)] = result
    print(json.dumps(dict(by_level=items, controls=controls), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
