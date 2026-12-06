"""Apply the D1-alpha checkpoint to matched-density kernel receipts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from statistics import median


FRAMES = ("t1x:C6H12O/rxn5941:1941", "t1x:C6H12O/rxn5941:9")


def read(path):
    return json.loads(path.read_text())


def adjudicate(samples, d0, targets):
    required = {(i, level) for i in FRAMES for level in (3, 5)}
    if len(samples) != len(required) or {(s["id"], s["level"]) for s in samples} != required:
        raise ValueError("need both controls at both grid levels")
    builds = {(row["id"], row["level"]): row["fock_builds"] for row in d0}
    rows = []
    for case in sorted(samples, key=lambda row: (row["level"], FRAMES.index(row["id"]))):
        identity = case["id"], case["level"]
        density_hash = case["canonical_density_sha256"]
        if not re.fullmatch("[0-9a-f]{64}", density_hash) or density_hash != case["rys_density_sha256"]:
            raise ValueError(f"density differs between the operators for {identity}")
        if not case["rys_kernel_classes"] or case["timer"] not in ("cuda-events", "nsys"):
            raise ValueError(f"Rys kernel dispatch or independent timer missing for {identity}")
        for durations in (case["canonical_ms"], case["rys_ms"]):
            if not durations or any(not math.isfinite(t) or t <= 0 for t in durations):
                raise ValueError(f"invalid CUDA activity durations for {identity}")
        canonical, rys = median(case["canonical_ms"]), median(case["rys_ms"])
        errors = [case[key] for key in ("exchange_max_abs", "exchange_relative_frobenius")]
        if any(not math.isfinite(x) or x < 0 for x in errors):
            raise ValueError(f"invalid matrix difference for {identity}")
        retained, missing, extra = (case[key] for key in ("canonical_retained", "missing", "extra"))
        if not (retained > 0 and 0 <= missing <= retained and extra >= 0 and
                case["rys_retained"] == retained - missing + extra):
            raise ValueError(f"coverage inventory does not reconcile for {identity}")
        requirements = targets["levels"][str(case["level"])]["direct"]["required"]
        minimum_ms = 1.5 * max(item["additional_direct_ms"] for item in requirements.values())
        projected_ms = (canonical - rys) * builds[identity]
        ratio = rys / canonical
        rows.append({
            **case, "canonical_median_ms": canonical, "rys_median_ms": rys,
            "rys_to_canonical": ratio, "physical_builds": builds[identity],
            "extra_fraction_of_canonical": extra / retained,
            "projected_endpoint_saving_ms": projected_ms, "required_projected_saving_ms": minimum_ms,
            "status": "stop-coverage" if missing else
                      "stop-cost" if case["id"] == FRAMES[0] and (ratio > 0.67 or projected_ms < minimum_ms)
                      else "continue",
        })
    return {"continue_to_endpoint": all(row["status"] == "continue" for row in rows), "cases": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("d0", type=Path)
    parser.add_argument("targets", type=Path)
    args = parser.parse_args()
    print(json.dumps(adjudicate(read(args.receipts), read(args.d0), read(args.targets)), indent=2))
