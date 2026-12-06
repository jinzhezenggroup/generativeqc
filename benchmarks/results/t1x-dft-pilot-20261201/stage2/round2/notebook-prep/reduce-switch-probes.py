"""Reduce the no-code switch diagnostics without timing fresh structures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def progress(path):
    summaries = {}
    for line in path.read_text().splitlines():
        entry = json.loads(line)
        if entry["event"] != "VALUE":
            continue
        group = summaries.setdefault(entry["name"], {})
        values = group.setdefault(entry["key"], [])
        if entry["value"] not in values:
            values.append(entry["value"])
    return summaries


def pairs(root, kind):
    cases = []
    for path in sorted(root.glob("L*/gqc*/*/incumbent/result/results.jsonl")):
        case = path.parents[2]
        other = case / "candidate/result/results.jsonl"
        a = read(path)
        b = read(other)
        for key in ("id", "level", "mode", "role"):
            if a[key] != b[key]:
                raise ValueError(f"{key} changed in paired case at {case}")
        if not a["converged"] or not b["converged"]:
            raise ValueError(f"unconverged endpoint at {case}")
        abs_force = max(
            abs(x - y)
            for left, right in zip(a["forces"], b["forces"], strict=True)
            for x, y in zip(left, right, strict=True)
        )
        trace_file = (
            f"diis-{a['mode']}-{a['level']}-{case.name}.jsonl" if kind == "f6"
            else f"{a['level']}-{case.name}.jsonl"
        )
        receipt = root / trace_file
        engagement = None
        if receipt.is_file():
            values = progress(receipt)
            keys = [k for k in values if "response" in k or "materializ" in k or k == "cuda_diis_work"]
            engagement = {k: values[k] for k in keys}
        cases.append({
            "id": a["id"],
            "level": a["level"],
            "mode": a["mode"],
            "incumbent": str(path.relative_to(root)),
            "candidate": str(other.relative_to(root)),
            "endpoint_seconds": [a["timing"]["seconds"], b["timing"]["seconds"]],
            "iterations": [a["iterations"], b["iterations"]],
            "physical_fock_builds": [a["fock_builds"], b["fock_builds"]],
            "route": [a["route"], b["route"]],
            "energy_abs": abs(a["energy"] - b["energy"]),
            "force_component_abs": abs_force,
            "bit_equal": {
                "energy": float(a["energy"]).hex() == float(b["energy"]).hex(),
                "force": all(float(x).hex() == float(y).hex()
                             for p, q in zip(a["forces"], b["forces"], strict=True)
                             for x, y in zip(p, q, strict=True)),
                "history": json.dumps(a["ks_history"], sort_keys=True) ==
                           json.dumps(b["ks_history"], sort_keys=True),
            },
            "ao_selection": [a.get("ao_selection"), b.get("ao_selection")],
            "engagement_source": trace_file if receipt.is_file() else None,
            "engagement": engagement,
        })
    if not cases:
        raise ValueError(f"no {kind} diagnostic records in {root}")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("f5a", "f6", "r5", "packed-single"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps({"probe": args.kind, "cases": pairs(args.root, args.kind)}, indent=2))


if __name__ == "__main__":
    main()
