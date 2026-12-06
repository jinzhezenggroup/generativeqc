"""Measure recurring Direct SCF actions from CUDA activity and the KS build count."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import sqlite3
import statistics
import sys


ACTIONS = ("J.md_primitive", "K.full", "K.erf")


def family(symbol):
    if re.search(r"::md_j_(density(?:_bounds)?|primitive_source_norms|project|engine_(?:source_tails|hierarchy|potential))[<(]", symbol):
        return ACTIONS[0]
    if re.search(r"shell_class_fock_rhf.*streaming_kernel|bounded_direct_dddd_streaming_kernel<", symbol):
        return ACTIONS[1]
    if re.search(r"(?:::|\b)(?:materialized_)?canonical_jk_kernel<", symbol):
        return ACTIONS[2]
    return None


def spans(path, builds):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as database:
        launches = list(database.execute(
            'SELECT k.start, k.end, k.streamId, n.value FROM CUPTI_ACTIVITY_KIND_KERNEL k '
            'JOIN StringIds n ON k.demangledName=n.id ORDER BY k.start, k.end'
        ))
    cycles = []
    for start, end, stream, symbol in launches:
        action = family(symbol)
        if action is None:
            continue
        if not cycles or cycles[-1]["action"] != action:
            cycles.append({"action": action, "start_ns": start, "end_ns": end,
                           "busy_ns": 0, "kinds": Counter(), "streams": set()})
        chunk = cycles[-1]
        chunk["end_ns"] = end
        chunk["busy_ns"] += end - start
        chunk["kinds"][symbol] += 1
        chunk["streams"].add(stream)
    if [chunk["action"] for chunk in cycles] != list(ACTIONS) * builds:
        raise ValueError(f"trace does not show the expected {builds} J/K/K sequence: {path}")
    if any(len(chunk.pop("streams")) != 1 for chunk in cycles):
        raise ValueError(f"overlapping streams in an action: {path}")
    summary = {}
    for action in ACTIONS:
        chunks = [chunk for chunk in cycles if chunk["action"] == action]
        summary[action] = {
            "per_build_busy_ms": [c["busy_ns"] / 1e6 for c in chunks],
            "per_build_span_ms": [(c["end_ns"] - c["start_ns"]) / 1e6 for c in chunks],
            "kernel_counts": {symbol: sum(c["kinds"][symbol] for c in chunks)
                              for symbol in sorted({s for c in chunks for s in c["kinds"]})},
        }
        for metric in ("busy", "span"):
            summary[action][f"mean_{metric}_ms"] = statistics.fmean(
                summary[action][f"per_build_{metric}_ms"]
            )
    return summary


def main():
    root = Path(sys.argv[1])
    records = []
    for path in sorted(root.rglob("cuda.sqlite")):
        receipt = path.parent / "result/results.jsonl"
        row = json.loads(receipt.read_text())
        builds = row["fock_builds"]
        work = row["jk_action_counts"]
        if not work["complete"] or (work["coulomb_applications"], work["exchange_applications"]) != (builds, 2 * builds):
            raise ValueError(f"native action and build counts disagree at {receipt}")
        actions = spans(path, builds)
        records.append({
            "id": row["id"], "level": row["level"], "fock_builds": builds,
            "native_jk_applications": work, "nsys_source": str(path.relative_to(root)),
            "MD_J_primitive_ran": True,
            "canonical_materialized_launches": sum(
                count for symbol, count in actions[ACTIONS[2]]["kernel_counts"].items()
                if "materialized_canonical_jk_kernel" in symbol
            ),
            "actions": actions,
        })
    if len(records) != 6:
        raise ValueError("D0 requires six profiled endpoints")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
