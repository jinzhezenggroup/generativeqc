"""Verify paired split records against the raw endpoint journal on qz."""

from __future__ import annotations

import argparse
import csv
import json
import tarfile
from collections import Counter
from pathlib import Path

ARMS = ("erf-only", "full-only", "both")
SWITCHES = {
    "automatic": {},
    "erf-only": {"GENERATIVEQC_DIAG_DF_PACKED_OWNER": "erf"},
    "full-only": {"GENERATIVEQC_DIAG_DF_PACKED_OWNER": "full"},
    "both": {"GENERATIVEQC_DF_VALUE_STORAGE": "packed-single"},
}


def read(path: Path):
    return json.loads(path.read_text())


def force_max_delta(a, b) -> float:
    return max(
        abs(x - y)
        for left, right in zip(a, b, strict=True)
        for x, y in zip(left, right, strict=True)
    )


def audit(root: Path, pairs_path: Path) -> dict:
    summary = read(root / "summary.json")
    cohort = read(root / "cohort.json")
    ids = {row["id"]: index for index, row in enumerate(cohort)}
    if len(ids) != 21:
        raise ValueError("expected 21 unique frozen controls")
    groups = [
        (f"L{row['level']}-{ids[row['id']]:02d}-{arm}", arm, row)
        for arm in ARMS
        for row in summary[arm]
    ]
    expected = {
        f"{prefix}-r{repeat}-{side}/results.jsonl": pair[side]
        for prefix, _, row in groups
        for repeat, pair in enumerate(row["pairs"])
        for side in ("incumbent", "candidate")
    }
    records = {}
    commands = {}
    with tarfile.open(root / "raw.tar.gz", mode="r|gz") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if name == "commands.jsonl":
                with archive.extractfile(member) as source:
                    commands = verify_commands(source)
            elif name in expected:
                with archive.extractfile(member) as source:
                    record = json.load(source)
                pair = expected[name]
                if name in records or any(
                    record[k] != pair[k] for k in ("iterations", "fock_builds", "route", "converged")
                ) or record["timing"]["seconds"] != pair["seconds"]:
                    raise ValueError(f"endpoint summary differs from {name}")
                records[name] = (record["energy"], record["forces"])
    if records.keys() != expected.keys():
        raise ValueError("raw endpoint archive lost a paired record")
    config_hashes = {row["config_sha256"] for row in commands.values()}
    if len(config_hashes) != 1 or len(commands) != 42 * (4 + 1) + len(records):
        raise ValueError("run has an unexpected configuration or command census")

    limits = {}
    splits = Counter()
    with pairs_path.open("w", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(
            ["level", "bin", "role", "id", "candidate", "repeats",
             "automatic_median_s", "candidate_median_s", "paired_saving_ms",
             "repeat_spread_ms", "savings_above_spread"]
        )
        for prefix, arm, row in groups:
            level, role, sid = row["level"], row["role"], row["id"]
            key = f"L{level}/{role}/{arm}"
            values = limits.setdefault(key, {"energy_abs": 0.0, "force_component_abs": 0.0})
            for repeat in range(len(row["pairs"])):
                inc = f"{prefix}-r{repeat}-incumbent"
                cand = f"{prefix}-r{repeat}-candidate"
                if commands[inc]["arm"] != "automatic" or commands[cand]["arm"] != arm:
                    raise ValueError(f"wrong command arm in {prefix} r{repeat}")
                ea, fa = records[f"{inc}/results.jsonl"]
                eb, fb = records[f"{cand}/results.jsonl"]
                values["energy_abs"] = max(values["energy_abs"], abs(ea - eb))
                values["force_component_abs"] = max(
                    values["force_component_abs"], force_max_delta(fa, fb)
                )
                splits[key] += 1
            writer.writerow(
                [level, row["bin"], role, sid, arm, len(row["pairs"]),
                 row["median_seconds"]["incumbent"], row["median_seconds"]["candidate"],
                 1000 * row["paired_median_s"], 1000 * row["paired_spread_s"],
                 row["paired_median_s"] > row["paired_spread_s"]]
            )
    return {
        "status": "PASS",
        "commands": len(commands),
        "config_sha256": config_hashes.pop(),
        "pair_counts": splits,
        "max_candidate_minus_automatic": limits,
    }


def verify_commands(source) -> dict:
    commands = {}
    for line in source:
        row = json.loads(line)
        name = row["name"]
        if "switches" in row:
            if name in commands or row["switches"] != SWITCHES[row["arm"]]:
                raise ValueError(f"unexpected switch or repeated command {name}")
            commands[name] = row
        elif row["exit"] != 0 or name not in commands or commands[name].get("exit") is not None:
            raise ValueError(f"unexpected exit for {name}")
        else:
            commands[name]["exit"] = 0
    if any(row.get("exit") != 0 for row in commands.values()):
        raise ValueError("a command has no successful exit")
    return commands


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("pair_table", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.result, args.pair_table), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
