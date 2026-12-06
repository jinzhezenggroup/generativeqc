"""Compare the two fitted radial owners using four cold storage arms."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paired_campaign import cohort, compare, read, write

ps1 = importlib.import_module("ps1-campaign")
SELECTOR = "GENERATIVEQC_DIAG_DF_PACKED_OWNER"
TILE = "GENERATIVEQC_DIAG_ERF_RESPONSE_TILE_128"
ARMS = {
    "automatic": {},
    "erf-only": {SELECTOR: "erf"},
    "full-only": {SELECTOR: "full"},
    "both": {ps1.STORAGE: "packed-single"},
}
STORAGE = {"automatic": (0, 0), "erf-only": (0, 2), "full-only": (2, 0), "both": (2, 2)}
Record = dict[str, Any]


def metrics(path: Path) -> tuple[list[Record], list[str]]:
    owners = {}
    force_operations = set()
    for source in sorted(path.glob("progress-*.jsonl")):
        for line in source.read_text().splitlines():
            event = json.loads(line)
            if event["name"] == "metric_factorization" and event["event"] == "VALUE":
                key = event["key"]
                if key.startswith("diagnostic_metric_"):
                    values = owners.setdefault((source.name, event["id"]), {})
                    values[key.removeprefix("diagnostic_metric_")] = event["value"]
            if event["event"] == "END" and "force" in event["name"]:
                force_operations.add(event["name"])
    for source in sorted(path.glob("trace-*.jsonl")):
        for line in source.read_text().splitlines():
            event = json.loads(line)
            if "force" in (name := event.get("operation", "")):
                force_operations.add(name)
    return list(owners.values()), sorted(force_operations)


def inspect(arm: str, row: Record, path: Path, role: str) -> Record:
    record = ps1.engagement(path, row, role)
    metric, force_operations = metrics(path)
    record.update(
        metric=metric, force_operations=force_operations, stored_owners=STORAGE[arm]
    )
    issues = []
    if [owner["operator"] for owner in record["owners"]] != ["full", "erf"]:
        issues.append("owner preparation inventory is incomplete")
    if tuple(owner["value_storage"] for owner in record["owners"]) != STORAGE[arm]:
        issues.append("prepared storage has the wrong radial owner")
    if [owner.get("erf_owner") for owner in metric] != [0, 1]:
        issues.append("metric owner inventory is incomplete")
    else:
        decisions = (1, role == "fitted")
        for index, owner in enumerate(metric):
            if (
                owner.get("storage") != STORAGE[arm][index]
                or not 0 < owner.get("rank", 0) <= owner.get("naux", 0)
                or bool(owner.get("full_rank")) != (owner["rank"] == owner["naux"])
                or bool(owner.get("response_valid")) != bool(decisions[index])
            ):
                issues.append(
                    f"metric rank, storage or response decision differs for owner {index}"
                )
    if len(record["materializations"]) != (2 if role == "fitted" else 1):
        issues.append("unexpected number of materialized owners")
    for index, item in enumerate(record["materializations"]):
        if index >= 2:
            break
        expected = STORAGE[arm][index] == 2
        packed = item["packed_pair_count"] > 0 and item["raw_generation_calls"] > 0
        if packed != expected:
            issues.append(f"packed lower-pair generation differs for owner {index}")
    if role == "exact" and (
        not record["refusals"] or not any(record["exact_lr_replay_regions"])
    ):
        issues.append("missing early refusal or exact replay")
    if role == "exact" and "direct_rsh_force_resident" not in force_operations:
        issues.append("missing native exact erf force")
    if role == "fitted" and (
        record["refusals"] or not any(q["long_range"] for q in record["force_routes"])
    ):
        issues.append("fitted erf response disappeared")
    if (
        record["route"] != role
        or not record["force_routes"]
        or not force_operations
        or record["peak_sampled_device_bytes"] is None
    ):
        issues.append("missing stationary force route or sampled device peak")
    record["issues"] = issues
    return record


def pair_record(
    row: Record, oracle: Record, caps: dict[str, float], role: str
) -> Record:
    delta = compare(row, oracle)
    observed = {
        "seconds": row["timing"]["seconds"],
        "route": row["route"],
        "iterations": row["iterations"],
        "fock_builds": row["fock_builds"],
        "delta": delta,
        "converged": row["converged"],
        "bad_gates": [
            k for k, v in row["gates"].items() if k.startswith("G") and v is not True
        ],
    }
    if (
        row["route"] != role
        or row["converged"] is not True
        or observed["bad_gates"]
        or any(delta[key] > cap for key, cap in caps.items())
    ):
        raise ValueError(f"endpoint failed frozen acceptance: {observed}")
    return observed


def summarized(case: Record, level: int, pairs: list[Record]) -> Record:
    timings = [p["incumbent"]["seconds"] - p["candidate"]["seconds"] for p in pairs]
    return dict(
        case,
        level=level,
        pairs=pairs,
        paired_median_s=median(timings),
        paired_spread_s=max(timings) - min(timings),
        issues=[],
        median_seconds={
            arm: median(pair[arm]["seconds"] for pair in pairs)
            for arm in ("incumbent", "candidate")
        },
    )


def main() -> None:
    project, config, root = map(Path, sys.argv[1:4])
    revision = sys.argv[4]
    configuration = read(config)
    if configuration["source_revision"] != revision or any(
        {SELECTOR, ps1.STORAGE, TILE}.intersection(env)
        for env in (
            configuration["environment"],
            configuration["arm_environment"]["gqc"],
        )
    ):
        raise ValueError(
            "per-owner qualification requires a clean diagnostic build configuration"
        )
    cfg_sha = sha256(config.read_bytes()).hexdigest()
    cases = cohort(project)
    if Counter(case["role"] for case in cases) != {"fitted": 8, "exact": 13}:
        raise ValueError("per-owner qualification requires the registered 21 controls")
    frozen = project / "work-wb97x-589b5c1"
    root.mkdir()
    write(root / "cohort.json", cases)
    ambient = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("GENERATIVEQC_", "PYSCF_", "GPU4PYSCF_", "CUPY_", "S2R2_"))
    }
    ambient["THREADS"] = "1"
    command_log = (root / "commands.jsonl").open("x", buffering=1)

    def run(
        case: Record, level: int, name: str, mode: str, arm: str, trace: bool = False
    ) -> tuple[Record, Path]:
        path = root / name
        engine = "gqc" if mode == "gqc" else "gpu4pyscf"
        cache = path.with_suffix(".cache") if engine == "gqc" else root / "oracle.cache"
        argv = [
            sys.executable,
            "-I",
            "-B",
            str(HERE / "arm_exec.py"),
            str(config),
            engine,
            str(cache),
            str(HERE / "profile_one.py"),
            str(project),
            str(frozen),
            str(path),
            mode,
            case["stream"],
            str(level),
            case["id"],
            "trace" if trace else "plain",
        ]
        flags = ARMS[arm]
        print(
            json.dumps(
                {
                    "name": name,
                    "argv": argv,
                    "arm": arm,
                    "switches": flags,
                    "config_sha256": cfg_sha,
                }
            ),
            file=command_log,
        )
        memory = path.with_suffix(".memory-mib")
        monitor = None
        with path.with_suffix(".log").open("x") as log:
            try:
                if trace:
                    with memory.open("x") as samples:
                        monitor = subprocess.Popen(
                            [
                                "nvidia-smi",
                                "--query-gpu=memory.used",
                                "--format=csv,noheader,nounits",
                                "-lms",
                                "100",
                            ],
                            stdout=samples,
                            stderr=subprocess.DEVNULL,
                        )
                process = subprocess.run(
                    argv,
                    check=False,
                    env={**ambient, **flags},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            finally:
                if monitor:
                    monitor.terminate()
                    monitor.wait()
        print(json.dumps({"name": name, "exit": process.returncode}), file=command_log)
        process.check_returncode()
        record = read(path / "results.jsonl")
        if trace:
            peaks = [
                int(line)
                for line in memory.read_text().splitlines()
                if line.strip().isdigit()
            ]
            record["peak_sampled_device_bytes"] = max(peaks) << 20 if peaks else None
        return record, path

    traces, data = [], {arm: [] for arm in ARMS}
    for level in (3, 5):
        caps = read(frozen / f"stream/caps-measure-wb97x-l{level}-589b5c1.json")[
            "caps"
        ]["df"]
        for i, case in enumerate(cases):
            prefix = f"L{level}-{i:02d}"
            role = case["role"]
            observed = {}
            for arm in ARMS:
                rec, path = run(
                    case, level, f"{prefix}-{arm}-engagement", "gqc", arm, trace=True
                )
                observed[arm] = inspect(arm, rec, path, role)
            traces.append(dict(case, level=level, arms=observed))
            write(root / "engagement.json", traces)
            if any(receipt["issues"] for receipt in observed.values()):
                problems = {
                    arm: receipt["issues"]
                    for arm, receipt in observed.items()
                    if receipt["issues"]
                }
                raise ValueError(
                    f"per-owner route engagement failed at {prefix}: {problems}"
                )
            rank_signatures = [
                tuple(
                    (m["rank"], m["full_rank"], m["response_valid"])
                    for m in receipt["metric"]
                )
                for receipt in observed.values()
            ]
            if len(set(rank_signatures)) != 1:
                raise ValueError(
                    f"per-owner storage changed a metric decision at {prefix}"
                )
            oracle_mode = "mixed" if role == "exact" else "g4p"
            oracle, _ = run(case, level, f"{prefix}-oracle", oracle_mode, "automatic")
            all_automatic, candidates = [], ["erf-only", "full-only", "both"]
            shift = i % len(candidates)
            for arm in candidates[shift:] + candidates[:shift]:
                pairs, differences = [], []
                for repeat in range(7):
                    pair = {}
                    comparison = (("incumbent", "automatic"), ("candidate", arm))
                    for side, selection in comparison[:: (-1 if repeat % 2 else 1)]:
                        row, _ = run(
                            case,
                            level,
                            f"{prefix}-{arm}-r{repeat}-{side}",
                            "gqc",
                            selection,
                        )
                        pair[side] = pair_record(row, oracle, caps, role)
                    if any(
                        pair["incumbent"][k] != pair["candidate"][k]
                        for k in ("iterations", "fock_builds")
                    ):
                        raise ValueError(
                            f"physical iteration or Fock work changed at {prefix} {arm} r{repeat}"
                        )
                    pairs.append(pair)
                    all_automatic.append(pair["incumbent"])
                    differences.append(
                        pair["incumbent"]["seconds"] - pair["candidate"]["seconds"]
                    )
                    if len(pairs) >= 3 and max(differences) - min(differences) < abs(
                        median(differences)
                    ):
                        break
                data[arm].append(summarized(case, level, pairs))
                write(root / "summary.json", data)
            data["automatic"].append(
                summarized(
                    case,
                    level,
                    [
                        {"incumbent": value, "candidate": value}
                        for value in all_automatic
                    ],
                )
            )
            write(root / "summary.json", data)


if __name__ == "__main__":
    main()
