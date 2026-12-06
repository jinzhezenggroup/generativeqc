"""Summarize the archived plain pairs and separate engagement passes."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re
import tarfile


def load(path):
    return json.loads(path.read_text())


def exact_force_operations(root):
    cohort = load(root / "cohort.json")
    operations = {}
    with tarfile.open(root / "raw.tar.gz", "r|gz") as archive:
        for entry in archive:
            match = re.fullmatch(
                r"(?:\./)?L([35])-(\d+)-(incumbent|candidate)-engagement/trace-[^/]+\.jsonl",
                entry.name,
            )
            if not entry.isfile() or not match:
                continue
            level, index, arm = match.groups()
            case = cohort[int(index)]
            if case["role"] != "exact":
                continue
            key = (int(level), case["id"], arm)
            names = operations.setdefault(key, set())
            with archive.extractfile(entry) as handle:
                for line in handle:
                    op = json.loads(line)["operation"]
                    if op.startswith("direct_rsh_force"):
                        names.add(op)
    return operations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    args = parser.parse_args()
    root = args.receipts
    pairs = load(root / "summary.json")
    traces = {(r["level"], r["id"]): r for r in load(root / "engagement.json")}
    start, end, node, stage, exit_code = (root / "window").read_text().split()
    seconds = (datetime.fromisoformat(end.replace("Z", "+00:00"))
               - datetime.fromisoformat(start.replace("Z", "+00:00"))).total_seconds()
    if exit_code != "0" or len(pairs) != 42 or len(traces) != 42:
        raise ValueError("PS-1 did not finish with all plain and traced records")
    for row in pairs:
        for pair in row["pairs"]:
            for arm in pair.values():
                if any(type(arm[key]) is not int or arm[key] <= 0
                       for key in ("iterations", "fock_builds")):
                    raise ValueError(f"missing physical work counts for {row['id']} L{row['level']}")
    result = {
        "stage": stage, "node": node, "start": start, "end": end,
        "seconds": seconds, "card_hours": seconds / 3600.,
        "levels": {},
    }
    native_force = exact_force_operations(root)
    for level in (3, 5):
        current = [r for r in pairs if r["level"] == level]
        level_results = result["levels"][str(level)] = {}
        for role in ("fitted", "exact"):
            cases = [r for r in current if r["role"] == role]
            evidence = [traces[level, r["id"]] for r in cases]
            data = level_results[role] = {
                "issues": dict(Counter(issue for r in cases for issue in r["issues"])),
                "arms": {},
            }
            for arm in ("incumbent", "candidate"):
                runs = [p[arm] for r in cases for p in r["pairs"]]
                proofs = [r["arms"][arm] for r in evidence]
                completed = [
                    m for route in proofs for m in route["materializations"]
                ]
                peak_bytes = [
                    r["peak_sampled_device_bytes"] for r in proofs
                    if r["peak_sampled_device_bytes"] is not None
                ]
                data["arms"][arm] = {
                    "plain_calls": len(runs),
                    "operator_storage": {
                        op: dict(Counter(q["value_storage"] for r in proofs for q in r["owners"]
                                         if q["operator"] == op))
                        for op in ("full", "erf")
                    },
                    "packed_generation_calls": sum(q["raw_generation_calls"] for q in completed),
                    "packed_pairs": sum(q["packed_pair_count"] for q in completed),
                    "refusal_count": sum(len(r["refusals"]) for r in proofs),
                    "lr_replay_case_count": sum(any(r["exact_lr_replay_regions"]) for r in proofs),
                    "peak_sampled_device_bytes": max(peak_bytes, default=None),
                    "force_route_operators": dict(Counter(
                        "erf" if f["long_range"] else "full"
                        for r in proofs for f in r["force_routes"]
                    )),
                    "materialized_shapes": sorted({
                        (m["nbf"], m["naux"]) for m in completed
                    }),
                    "max_oracle_abs": {
                        key: max(s["delta"][key] for s in runs)
                        for key in ("energy_abs", "force_component_abs")
                    },
                }
                if role == "exact":
                    data["arms"][arm]["exact_force_trace_operations"] = {
                        r["id"]: sorted(native_force.get((level, r["id"], arm), ())) for r in cases
                    }
            data["paired_peak_change_bytes"] = [
                r["arms"]["candidate"]["peak_sampled_device_bytes"]
                - r["arms"]["incumbent"]["peak_sampled_device_bytes"]
                for r in evidence
                if all(q["peak_sampled_device_bytes"] is not None for q in r["arms"].values())
            ]
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
