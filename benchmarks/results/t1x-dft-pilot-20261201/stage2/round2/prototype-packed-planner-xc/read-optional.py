"""Verify the attribution and dense-erf F4 comparisons against the raw archives."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import importlib
import json
from pathlib import Path
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
audit = importlib.import_module("read-both-packed-stack")
KEYS = ("route", "iterations", "fock_builds", "converged")


def verify_archive(archive, arm):
    objects = dict(audit.unpack_json(
        archive,
        lambda name: name in ("commands.jsonl", "cohort.json", "summary.json", "comparisons.json")
        or name.endswith(("/results.jsonl", "-dense-f4-engagement.json")),
    ))
    selected = json.loads(objects["summary.json"])[arm]
    both_flags = json.loads(objects["comparisons.json"])[arm]
    cohort = json.loads(objects["cohort.json"])
    index = {row["id"]: i for i, row in enumerate(cohort)}
    records = {name.removesuffix("/results.jsonl"): json.loads(contents)
               for name, contents in objects.items() if name.endswith("/results.jsonl")}
    events = [json.loads(line) for line in objects["commands.jsonl"].splitlines()]
    launches = {e["name"]: e for e in events if "command" in e}
    exits = {e["name"]: e["exit"] for e in events if "exit" in e}
    if len(launches) != len(exits) or len(events) != 2 * len(launches) or any(exits.values()):
        raise ValueError("incomplete optional stage journal")
    if set(launches) != set(exits) or set(launches) != set(records):
        raise ValueError("journal and raw records disagree")
    required = {(row["id"], level) for row in cohort for level in (3, 5)
                if arm != "dense-f4" or row["role"] == "fitted"}
    observed = {(r["id"], r["level"]) for r in selected}
    if observed != required or len(selected) != len(required):
        raise ValueError("optional comparison has incorrect cohort")

    positions = {name: coord for coord, name in enumerate(launches)}
    summaries, checks = [], Counter()
    for row in selected:
        row_index = index[row["id"]]
        tag = f"L{row['level']}-{row_index:02d}"
        oracle = records[tag + "-oracle"]
        changes = []
        largest = {"energy_abs": 0.0, "force_component_abs": 0.0}
        for repeat, pair in enumerate(row["pairs"]):
            labels = ["incumbent", "candidate"]
            names = [f"{tag}-{arm}-r{repeat}-{side}" for side in labels]
            correct = names[::-1] if (repeat + row_index) % 2 else names
            if sorted(names, key=positions.__getitem__) != correct:
                raise ValueError(f"{tag} pair {repeat} did not alternate")
            a, b = [records[name] for name in names]
            for name, side, flags in zip(names, labels, both_flags, strict=True):
                item, claim, start = records[name], pair[side], launches[name]
                assert start["switches"] == flags and start["command"][-1] == "plain", name
                assert item["id"] == row["id"] and item["route"] == row["role"], name
                assert item["converged"] is True and all(v is True for k,v in item["gates"].items()
                                                       if k.startswith("G")), name
                assert all(item[key] == claim[key] for key in KEYS), name
                assert type(item["fock_builds"]) is int and item["timing"]["seconds"] == claim["seconds"], name
                delta = audit.endpoint_difference(item, oracle)
                assert delta == claim["delta"] and delta["energy_abs"] <= 4.0e-8, name
                assert delta["force_component_abs"] <= 5.0e-5, name
                if side == "candidate":
                    largest = {key: max(largest[key], delta[key]) for key in largest}
            assert all(a[k] == b[k] for k in KEYS)
            assert audit.endpoint_difference(a,b) == pair["candidate"]["delta_against_incumbent"]
            changes.append(a["timing"]["seconds"] - b["timing"]["seconds"])
        saving = median(changes)
        spread = max(changes) - min(changes)
        assert (saving, spread) == (row["paired_median_s"], row["paired_spread_s"])
        assert len(changes) == 7 or len(changes) >= 3 and spread < abs(saving)
        checks["paired_trials"] += len(changes)
        summaries.append(dict(id=row["id"], level=row["level"], route=row["role"],
                              n=len(changes), saving_s=saving, spread_s=spread,
                              incumbent_s=row["median_seconds"]["incumbent"],
                              candidate_s=row["median_seconds"]["candidate"], oracle=largest))

    dense = [json.loads(value) for name,value in objects.items()
             if name.endswith("-dense-f4-engagement.json")]
    if arm == "dense-f4":
        assert {(r["id"],r["level"]) for r in dense} == required
        for row in dense:
            assert row["tiles"][0] <= 64 and row["tiles"][1] <= min(512, row["on"]["metric"][1]["naux"])
            assert row["engaged"] == (row["tiles"][1] > row["tiles"][0])
            assert row["off"]["stored_owners"] == row["on"]["stored_owners"] == [0,0]
    checks["commands"] = len(launches)
    checks["config_hashes"] = sorted({r["config_sha256"] for r in launches.values()})
    levels = {}
    for level in (3, 5):
        levels[level] = {}
        for role in ("fitted", "exact"):
            group = [row for row in summaries if row["level"] == level and row["route"] == role]
            if group:
                levels[level][role] = dict(n=len(group), repeats=sum(row["n"] for row in group),
                    resolved=sum(abs(row["saving_s"]) > row["spread_s"] for row in group),
                    saving_s=mean(row["saving_s"] for row in group),
                    spread_s=mean(row["spread_s"] for row in group),
                    incumbent_s=mean(row["incumbent_s"] for row in group),
                    candidate_s=mean(row["candidate_s"] for row in group),
                    oracle_max={key:max(row["oracle"][key] for row in group)
                                for key in ("energy_abs","force_component_abs")})
    return dict(arm=arm, checks=checks, levels=levels, rows=summaries, dense_engagement=dense)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("arm", choices=("tile-increment","dense-f4"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = verify_archive(args.archive, args.arm)
    args.out.mkdir(exist_ok=True)
    (args.out / "analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (args.out / "PAIRS.tsv").open("w", newline="") as stream:
        fields = ("level","route","id","n","incumbent_s","candidate_s","saving_s","spread_s")
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore",
                                delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(result["rows"])


if __name__ == "__main__":
    main()
