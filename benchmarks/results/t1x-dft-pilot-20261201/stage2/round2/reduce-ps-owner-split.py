"""Reduce the raw four-arm split and freeze the storage selection decision."""

from __future__ import annotations

import importlib
import json
import sys
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
projection = importlib.import_module("project-round2")

ARMS = ("automatic", "erf-only", "full-only", "both")
KEYS = ("energy_abs", "force_component_abs")
Record = dict[str, Any]


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def cohort_key(row: Record) -> tuple[int, str]:
    return row["level"], row["id"]


def summarize_arm(rows: list[Record], traces: list[Record], arm: str) -> Record:
    observed = {}
    for level in (3, 5):
        roles = {}
        for role in ("fitted", "exact"):
            cases = [
                row for row in rows if row["level"] == level and row["role"] == role
            ]
            evidence = [
                row["arms"][arm]
                for row in traces
                if row["level"] == level and row["role"] == role
            ]
            if (
                len(cases) != len(evidence)
                or not evidence
                or any(row["issues"] for row in evidence)
            ):
                raise ValueError(f"bad engagement inventory for {arm} {role} L{level}")
            owners = {}
            for index, operator in enumerate(("full", "erf")):
                counts = Counter(
                    (row["metric"][index]["rank"], row["metric"][index]["naux"])
                    for row in evidence
                )
                owners[operator] = {
                    "storage_enum": sorted(
                        {row["owners"][index]["value_storage"] for row in evidence}
                    ),
                    "rank_total_distribution": [
                        {"rank": rank, "naux": total, "count": n}
                        for (rank, total), n in sorted(counts.items())
                    ],
                    "fitted_response_valid": sorted(
                        {
                            bool(row["metric"][index]["response_valid"])
                            for row in evidence
                        }
                    ),
                    "materialized_cases": sum(
                        len(row["materializations"]) > index for row in evidence
                    ),
                    "packed_materializations": sum(
                        len(row["materializations"]) > index
                        and row["materializations"][index]["packed_pair_count"] > 0
                        for row in evidence
                    ),
                }
            roles[role] = {
                "n": len(cases),
                "mean_paired_saving_ms": 1000
                * mean(row["paired_median_s"] for row in cases),
                "mean_repeat_spread_ms": 1000
                * mean(row["paired_spread_s"] for row in cases),
                "positive_savings_above_spread": sum(
                    row["paired_median_s"] > row["paired_spread_s"] for row in cases
                ),
                "endpoint_mean_s": {
                    variant: mean(row["median_seconds"][variant] for row in cases)
                    for variant in ("incumbent", "candidate")
                },
                "max_oracle_delta": {
                    key: max(
                        rep["candidate"]["delta"][key]
                        for row in cases
                        for rep in row["pairs"]
                    )
                    for key in KEYS
                },
                "peak_sampled_device_bytes": max(
                    row["peak_sampled_device_bytes"] for row in evidence
                ),
                "force_operations": dict(
                    sorted(
                        Counter(
                            op for row in evidence for op in row["force_operations"]
                        ).items()
                    )
                ),
                "refused_before_erf_materialization": sum(
                    bool(row["refusals"]) for row in evidence
                ),
                "owners": owners,
            }
        observed[str(level)] = roles
    return observed


def decision(report: Record) -> Record:
    qualifying = [arm for arm in ARMS[1:] if report[arm]["passes"]["relative_per_bin"]]
    winner = next(iter(qualifying), None)
    disagreements = []
    if winner:
        for level, row in report[winner]["levels"].items():
            primary = row["scenarios"]["relative_per_bin"]["checks"]
            sensitivity = row["scenarios"]["absolute_per_bin"]["checks"]
            disagreements.extend(
                {
                    "level": int(level),
                    "criterion": key,
                    "relative_pass": value,
                    "absolute_pass": sensitivity[key],
                }
                for key, value in primary.items()
                if value != sensitivity[key]
            )
    return {
        "selected": winner,
        "qualified_by_primary": qualifying,
        "criteria_disagreements": disagreements,
        "run_fitted_tune_stream_check": bool(disagreements),
        "selection_order": list(ARMS[1:]),
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    root = args.result
    if (root / "exit").read_text().strip() != "0":
        raise ValueError("per-owner run did not exit successfully")
    data = read(root / "summary.json")
    traces = read(root / "engagement.json")
    keys = {cohort_key(row) for row in traces}
    if set(data) != set(ARMS) or len(keys) != 42 or len(traces) != 42:
        raise ValueError("four-arm, 42-control trace coverage is incomplete")
    for rows in data.values():
        if len(rows) != 42 or {cohort_key(row) for row in rows} != keys:
            raise ValueError("four-arm paired coverage differs from trace coverage")
    observed = {arm: summarize_arm(data[arm], traces, arm) for arm in ARMS}
    report = {arm: projection.packed_report(args.pilot, data[arm]) for arm in ARMS}
    lookup = {arm: {cohort_key(row): row for row in data[arm]} for arm in ARMS}
    additivity = []
    for level, sid in sorted(keys):
        parts = {arm: lookup[arm][(level, sid)]["paired_median_s"] for arm in ARMS[1:]}
        additivity.append(
            {
                "level": level,
                "id": sid,
                "role": lookup["both"][(level, sid)]["role"],
                "erf_only_ms": 1000 * parts["erf-only"],
                "full_only_ms": 1000 * parts["full-only"],
                "both_ms": 1000 * parts["both"],
                "interaction_ms": 1000
                * (parts["both"] - parts["erf-only"] - parts["full-only"]),
            }
        )
    by_role = {
        str(level): {
            role: {
                key: mean(
                    row[key]
                    for row in additivity
                    if row["level"] == level and row["role"] == role
                )
                for key in ("erf_only_ms", "full_only_ms", "both_ms", "interaction_ms")
            }
            for role in ("fitted", "exact")
        }
        for level in (3, 5)
    }
    start, end, node, stage, _ = (root / "window").read_text().strip().split("\t")
    seconds = (
        datetime.fromisoformat(end) - datetime.fromisoformat(start)
    ).total_seconds()
    print(
        json.dumps(
            {
                "qualification": "PASS",
                "window": {
                    "start": start,
                    "end": end,
                    "node": node,
                    "stage": stage,
                    "seconds": seconds,
                    "card_hours": seconds / 3600,
                },
                "observed": observed,
                "calibrated_projections": report,
                "decision": decision(report),
                "paired_additivity_by_role": by_role,
                "per_configuration_additivity": additivity,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
