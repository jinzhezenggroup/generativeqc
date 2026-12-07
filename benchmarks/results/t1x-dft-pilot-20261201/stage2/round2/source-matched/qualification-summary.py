"""Summarize the traced control checks and the untraced worker checks."""

from collections import Counter
import gzip
import json
from pathlib import Path
import sys


def maxima(records):
    fields = ("energy_abs", "force_component_abs")
    return {name: max(row["delta"][name] for row in records) for name in fields}


def qualification(root, arm, level, role):
    path = root / "qualification/qualification.json"
    if path.exists():
        cases = json.loads(path.read_text())
    else:
        with gzip.open(path.with_suffix(".json.gz"), "rt") as archive:
            cases = json.load(archive)
    rows = [row["arms"][arm] for row in cases if row["level"] == level and row["role"] == role]
    if len(rows) != (8 if role == "fitted" else 13):
        raise ValueError(f"unexpected {arm} L{level} {role} coverage")
    endpoints = [row["endpoint"] for row in rows]
    if any(row["bad_gates"] or row["converged"] is not True or row["route"] != role for row in endpoints):
        raise ValueError(f"unqualified endpoint in {arm} L{level} {role}")
    panels = Counter(row["executed_erf_panel"] for row in rows
                     if row["executed_erf_panel"] is not None)
    tiles = Counter(tuple(row["tiles"]) for row in rows)
    builds = [row["decisions"]["execution"] for row in rows]
    return {
        "n": len(rows), "oracle_max": maxima(endpoints), "erf_panels": dict(sorted(panels.items())),
        "tile_counts": [{"tiles": pair, "n": count} for pair, count in sorted(tiles.items())],
        "physical_fock_builds": sum(row["fock_builds"] for row in endpoints),
        "indexed_physical_xc_builds": sum(row["indexed_physical_builds"] for row in builds),
        "exact_erf_replay_actions": sum(row["exact_gpu_replay_actions"] for row in builds),
        "peak_sampled_device_bytes": max(row["peak_sampled_device_bytes"] for row in rows),
    }


def worker(root, arm, level):
    completed = json.loads((root / "worker/worker-readback.json").read_text())
    records = [row for row in completed if row["arm"] == arm and row["level"] == level]
    if len(records) != 4 or any(row["counts"]["shared_gate_eligible"] is not True for row in records):
        raise ValueError(f"{arm} L{level} did not record the shared envelope for all four worker calls")
    keys = sorted(records[0]["native"])
    if any(sorted(row["native"]) != keys for row in records):
        raise ValueError(f"{arm} L{level} worker field names differ")
    return {
        "ids": [row["id"] for row in records],
        "field_nonnull_counts": {key: sum(row["native"][key] is not None for row in records) for key in keys},
        "engaged_counts": {key: sum(row["counts"]["engaged"][key] for row in records)
                           for key in sorted(records[0]["counts"]["engaged"])},
        "physical_fock_builds": [row["fock_builds"] for row in records],
        "first_call_then_three_warm_calls": True,
    }


def main():
    root = Path(sys.argv[1])
    for stage in ("qualification", "worker"):
        if (root / stage / "exit").read_text().strip() != "0":
            raise ValueError(f"{stage} is incomplete")
    report = {
        arm: {str(level): {
            "qualification": {role: qualification(root, arm, level, role) for role in ("fitted", "exact")},
            "untraced_worker": worker(root, arm, level),
        } for level in (3, 5)}
        for arm in ("AC", "ACB")
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
