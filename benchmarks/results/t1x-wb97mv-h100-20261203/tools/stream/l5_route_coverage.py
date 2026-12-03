"""Compare L5 observed routes with L3 and bound the unreplayed population."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from fallback_accounting import MARKER_MIB, load_measure, read_json, write_json


def production(classification):
    rows = {(row["stream"], row["id"]): row["fallback"]
            for row in classification["structures"] if row["role"] == "production"}
    if any(type(value) is not bool for value in rows.values()):
        raise ValueError("expected Boolean trace route labels")
    return rows


def named(key, **values):
    stream, structure = key
    return {"stream": stream, "id": structure, **values}


def coverage(l3, l5, l5_measured, l5_accounting):
    old, new = production(l3), production(l5)
    measured = {(stream, row["id"])
                for stream, data in l5_measured.items() for row in data["production"]}
    if measured != set(old) or not new.keys() <= measured:
        raise ValueError("L3 trace and L5 measurement configuration identities differ")
    replayed = {stream for stream, _ in new}
    unreplayed = set(l5_measured) - replayed
    expected_replay = {key for key in measured if key[0] in replayed}
    if set(new) != expected_replay or len(replayed) != 20 or len(unreplayed) != 40:
        raise ValueError("expected full coverage of 20 streams and 40 unreplayed streams")

    observed = [named(key) for key, fallback in sorted(new.items()) if fallback]
    disagreements = [named(key, l3_fallback=old[key], l5_fallback=route)
                     for key, route in sorted(new.items()) if old[key] != route]
    unobserved_keys = sorted(measured - new.keys())
    l3_positive = [named(key) for key in unobserved_keys if old[key]]
    reading_counts = Counter()
    high_memory, missing_memory = [], []
    for stream in sorted(unreplayed):
        for row in l5_measured[stream]["records"]:
            memory = row.get("device_memory_mib_after")
            role = row["role"]
            reading_counts[role] += 1
            record = {"stream": stream, "id": row["id"], "role": role, "memory_mib": memory}
            if memory is None:
                missing_memory.append(record)
            elif memory >= MARKER_MIB:
                high_memory.append(record)
    if l5_accounting["memory_marker_threshold_mib"] != MARKER_MIB:
        raise ValueError("memory-marker threshold differs from the accounting receipt")
    archived = {row["stream"]: row for row in l5_accounting["memory_check"]}
    marked_streams = {row["stream"] for row in high_memory}
    if marked_streams != {name for name in unreplayed if archived[name]["memory_marker"] is not None}:
        raise ValueError("L5 memory readings disagree with the accounting marker inventory")
    inferred_clear = not (l3_positive or high_memory or missing_memory)
    return {
        "status": "inferred_no_fallback_in_unreplayed_streams" if inferred_clear else "unresolved",
        "l3_full_cohort": {"streams": len({key[0] for key in old}), "configurations": len(old),
                           "observed_fallbacks": sum(old.values())},
        "l5_replayed": {
            "streams": len(replayed), "configurations": len(new), "observed_fallbacks": len(observed),
            "nonfallback_configurations": len(new) - len(observed), "fallback_ids": observed,
            "matched_l3_configurations": len(new) - len(disagreements), "l3_disagreements": disagreements,
        },
        "l5_unreplayed": {
            "streams": len(unreplayed), "configurations": len(unobserved_keys), "trace_route": "unknown",
            "indicator_l3_same_ids": {"configurations": len(unobserved_keys), "fallbacks": len(l3_positive),
                                      "nonfallbacks": len(unobserved_keys) - len(l3_positive),
                                      "fallback_ids": l3_positive},
            "indicator_l5_memory": {"threshold_mib": MARKER_MIB, "stream_count": len(unreplayed),
                                    "streams_with_marker": len(marked_streams),
                                    "streams_without_marker": len(unreplayed) - len(marked_streams),
                                    "reading_counts_by_role": dict(reading_counts),
                                    "at_or_above_threshold": high_memory, "missing_readings": missing_memory},
        },
        "l5_paired_removal_interpretation": (
            "under this inference" if inferred_clear else "observed-fallback removal only; unreplayed routes unresolved"
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("l3_classification", "l5_classification", "l5_measure",
                "l5_accounting", "manifest", "l5_gates", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    measured = load_measure(args.l5_measure, read_json(args.manifest), read_json(args.l5_gates))["gqc-df"]
    result = coverage(read_json(args.l3_classification), read_json(args.l5_classification),
                      measured, read_json(args.l5_accounting))
    result["sources"] = {name: str(value) for name, value in vars(args).items() if name != "output"}
    write_json(args.output, result)


if __name__ == "__main__":
    main()
