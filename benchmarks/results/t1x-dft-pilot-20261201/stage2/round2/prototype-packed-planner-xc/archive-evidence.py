"""Reduce executed tiles and the same-case F5 force floor from Addendum 8."""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import tarfile

BOTH_F4 = {"GENERATIVEQC_DIAG_DF_PACKED_OWNER": "both",
           "GENERATIVEQC_DIAG_DF_CAPACITY_SPECTRAL_TILE": "1"}


def entries(path, accept):
    with tarfile.open(path, "r|gz") as archive:
        for item in archive:
            name = item.name.removeprefix("./")
            if item.isfile() and accept(name):
                yield name, [json.loads(line) for line in archive.extractfile(item)]


def tiles(archive):
    cases = {}
    for name, contents in entries(
        archive, lambda name: "-all-on/" in name and
        name.split("/")[-1].startswith(("results.jsonl", "trace-")),
    ):
        label, item = name.split("/")
        target = cases.setdefault(label, {})
        if item == "results.jsonl":
            (result,) = contents
            for key in ("id", "level", "route", "grid_points", "tile_points", "fock_builds"):
                target[key] = result[key]
        else:
            (force,) = [op for op in contents if op["operation"] == "stationary_force"]
            if not force["valid"] or force["dropped_regions"]:
                raise ValueError(f"invalid force trace for {label}")
            target["force_tile_points"] = force["counters"]["grid_tile_points"]
            target["force_tiles"] = force["counters"]["grid_evaluation_tiles"]
    if len(cases) != 42:
        raise ValueError(f"missing Addendum 8 all-on traces: {len(cases)}")
    result = list(cases.values())
    for row in result:
        if row["force_tiles"] != (row["grid_points"] + row["force_tile_points"] - 1) // row["force_tile_points"]:
            raise ValueError(f"inconsistent force tile count: {row}")
    return sorted(result, key=lambda row: (row["level"], row["id"]))


def force_delta(left, right):
    return max(abs(a - b) for af, bf in zip(left, right, strict=True)
               for a, b in zip(af, bf, strict=True))


def repeat_floor(archive):
    starts, exits, results = {}, {}, {}
    for name, contents in entries(
        archive, lambda name: name == "commands.jsonl" or name.endswith("/results.jsonl"),
    ):
        if name == "commands.jsonl":
            starts = {row["name"]: row for row in contents if "command" in row}
            exits = {row["name"]: row["exit"] for row in contents if "exit" in row}
        else:
            (results[name.removesuffix("/results.jsonl")],) = contents
    if len(starts) != len(exits) or set(starts) != set(results) or any(exits.values()):
        raise ValueError("incomplete Addendum 8 plain command journal")
    groups = defaultdict(list)
    for name, row in results.items():
        if starts[name]["switches"] == BOTH_F4:
            if starts[name]["command"][-1] != "plain":
                raise ValueError(f"unexpected traced repeat: {name}")
            groups[row["level"], row["id"]].append(row)
    if len(groups) != 42 or any(len(rows) < 3 for rows in groups.values()):
        raise ValueError("at least three both+F4 off repeats are needed for every control")
    return [dict(level=level, id=sid, n=len(rows),
                 max_force=max(force_delta(left["forces"], right["forces"])
                               for left, right in combinations(rows, 2)))
            for (level, sid), rows in sorted(groups.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engagement", type=Path)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = dict(tiles=tiles(args.engagement), floor=repeat_floor(args.pairs))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
