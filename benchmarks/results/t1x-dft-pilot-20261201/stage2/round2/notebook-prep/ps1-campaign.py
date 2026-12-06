"""Compare automatic and packed-single storage on the pinned DF promotion."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paired_campaign import cohort, compare, read, trace_digest, write


STORAGE = "GENERATIVEQC_DF_VALUE_STORAGE"
REVISION = "0d1f7ea8c5297c0b18d48231ef65d673e4cc3eba"


def engagement(path, row, role):
    owners, refusals = {}, []
    materializations, forces, replay = [], [], []
    for source in sorted(path.glob("progress-*.jsonl")):
        for line in source.read_text().splitlines():
            event = json.loads(line)
            if event["name"] == "prepared_df_resource_policy" and event["event"] == "VALUE":
                owners.setdefault((source.name, event["id"]), {})[event["key"]] = event["value"]
            if (event["name"] == "reuse_primary_after_fitted_lr_response_refusal"
                and event["event"] == "END"):
                refusals.append(event["status"])
    for source in sorted(path.glob("trace-*.jsonl")):
        for line in source.read_text().splitlines():
            event = json.loads(line)
            counts = event.get("counters", {})
            stamp = {key: event.get(key) for key in ("operation", "systems", "nbf", "naux")}
            if event.get("operation") == "resident_three_center_materialization":
                materializations.append({
                    **stamp, "packed_pair_count": counts.get("value_packed_pairs", 0),
                    "raw_generation_calls": counts.get("packed_raw_generation_calls", 0),
                })
            elif event.get("operation") == "force_response":
                forces.append({
                    **stamp, "long_range": counts.get("response_long_range_operator", 0),
                    "counters": {k: v for k, v in counts.items()
                                 if any(s in k for s in ("response", "borrowed", "packed"))},
                })
            elif event.get("operation") == "cuda_lr_eri_action":
                replay.append([r["name"] for r in event.get("regions", ()) if "replay" in r["name"]])
    attribution = trace_digest(path)
    identified = [
        {"operator": "erf" if q["long_range_operator"] else "full",
         "value_storage": q["value_storage"], "quote": q}
        for q in owners.values() if "value_storage" in q and "long_range_operator" in q
    ]
    return {
        "route": row["route"], "peak_sampled_device_bytes": row["peak_sampled_device_bytes"],
        "owners": identified, "refusals": refusals, "materializations": materializations,
        "materialized_operators": ["full", "erf"] if role == "fitted" else ["full"],
        "force_routes": forces, "exact_lr_replay_regions": replay,
        "trace_hashes": attribution["hashes"],
    }


def engagement_issues(arm, receipt, role):
    labels = []
    expected = ["full", "erf"]
    if [q["operator"] for q in receipt["owners"]] != expected:
        labels.append("incomplete full/attempted-erf storage policies")
    if arm == "candidate" and any(q["value_storage"] != 2 for q in receipt["owners"]):
        labels.append("packed-single storage did not engage")
    if len(receipt["materializations"]) != (2 if role == "fitted" else 1):
        labels.append("unexpected value materialization count")
    if arm == "candidate" and any(
        not (q["packed_pair_count"] and q["raw_generation_calls"]) for q in receipt["materializations"]
    ):
        labels.append("packed raw generation was not observed")
    if role == "exact" and not (receipt["refusals"] and any(receipt["exact_lr_replay_regions"])):
        labels.append("early refusal or exact replay was not observed")
    if role == "fitted" and not any(q["long_range"] for q in receipt["force_routes"]):
        labels.append("erf force response was not observed")
    if not receipt["force_routes"] or receipt["peak_sampled_device_bytes"] is None:
        labels.append("missing force route or device-memory observation")
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = read(args.config)
    if source["source_revision"] != REVISION or any(
        STORAGE in env for env in (source["environment"], source["arm_environment"]["gqc"])
    ):
        raise ValueError("PS-1 requires the unmodified tested promotion configuration")
    project, root = args.project, args.output
    cases = cohort(project)
    if Counter(c["role"] for c in cases) != {"fitted": 8, "exact": 13}:
        raise ValueError("PS-1 requires all 21 counted controls")
    frozen = project / "work-wb97x-589b5c1"
    root.mkdir()
    write(root / "cohort.json", cases)
    rows, traces = [], []
    ambient = {
        k: v for k, v in os.environ.items()
        if not k.startswith(("GENERATIVEQC_", "PYSCF_", "GPU4PYSCF_", "CUPY_", "S2R2_"))
    }
    ambient["THREADS"] = "1"
    commands = (root / "commands.jsonl").open("x", buffering=1)

    def run(case, level, name, mode, traced=False):
        path = root / name
        engine = "gqc" if mode == "gqc" else "gpu4pyscf"
        cache = path.with_suffix(".cache") if engine == "gqc" else root / "oracle.cache"
        argv = [
            sys.executable, "-I", "-B", str(HERE / "arm_exec.py"), str(args.config), engine,
            str(cache), str(HERE / "profile_one.py"), str(project), str(frozen), str(path),
            mode, case["stream"], str(level), case["id"], "trace" if traced else "plain",
        ]
        flags = {STORAGE: "packed-single"} if "-candidate" in name else {}
        digest = hashlib.sha256(args.config.read_bytes()).hexdigest()
        print(json.dumps({"argv": argv, "switch": flags, "config_sha256": digest}), file=commands)
        memory = path.with_suffix(".memory-mib")
        monitor = None
        with path.with_suffix(".log").open("x") as log:
            try:
                if traced:
                    with memory.open("x") as samples:
                        monitor = subprocess.Popen(
                            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "100"],
                            stdout=samples, stderr=subprocess.DEVNULL,
                        )
                process = subprocess.run(argv, env={**ambient, **flags}, stdout=log,
                                         stderr=subprocess.STDOUT)
            finally:
                if monitor:
                    monitor.terminate()
                    monitor.wait()
        print(json.dumps({"name": name, "exit": process.returncode}), file=commands)
        process.check_returncode()
        receipt = read(path / "results.jsonl")
        if traced:
            peaks = [int(s) for s in memory.read_text().splitlines() if s.strip().isdigit()]
            receipt["peak_sampled_device_bytes"] = max(peaks) << 20 if peaks else None
        return receipt, path

    for level in (3, 5):
        caps = read(frozen / f"stream/caps-measure-wb97x-l{level}-589b5c1.json")["caps"]["df"]
        for i, case in enumerate(cases):
            prefix = f"L{level}-{i:02}"
            role = case["role"]
            observed, issues = {}, []
            for arm in ("incumbent", "candidate"):
                row, path = run(case, level, f"{prefix}-{arm}-engagement", "gqc", True)
                observed[arm] = engagement(path, row, role)
                issues.extend(f"{arm}: {label}" for label in engagement_issues(arm, observed[arm], role))
            traces.append({**case, "level": level, "arms": observed, "issues": issues})
            write(root / "engagement.json", traces)
            oracle, _ = run(case, level, f"{prefix}-oracle", "mixed" if role == "exact" else "g4p")
            pairs, savings = [], []
            for repeat in range(7):
                order = ("candidate", "incumbent") if repeat % 2 else ("incumbent", "candidate")
                pair = {}
                for arm in order:
                    row, _ = run(case, level, f"{prefix}-{arm}-{repeat}", "gqc")
                    delta = compare(row, oracle)
                    pair[arm] = {
                        "seconds": row["timing"]["seconds"], "route": row["route"],
                        "iterations": row["iterations"], "fock_builds": row["fock_builds"],
                        "delta": delta, "converged": row["converged"],
                        "bad_gates": [k for k, v in row["gates"].items() if k.startswith("G") and v is not True],
                    }
                    if (any(delta[key] > value for key, value in caps.items())
                        or row["route"] != role or not row["converged"] or pair[arm]["bad_gates"]):
                        issues.append(f"{arm} repeat {repeat}: cap, route, convergence or gate failure")
                if any(pair["incumbent"][k] != pair["candidate"][k] for k in ("iterations", "fock_builds")):
                    issues.append(f"repeat {repeat}: iterations or Fock builds differ")
                pairs.append(pair)
                savings.append(pair["incumbent"]["seconds"] - pair["candidate"]["seconds"])
                if len(pairs) >= 3 and max(savings) - min(savings) < abs(median(savings)):
                    break
            rows.append({
                **case, "level": level, "pairs": pairs, "paired_median_s": median(savings),
                "paired_spread_s": max(savings) - min(savings), "issues": issues,
                "median_seconds": {arm: median(p[arm]["seconds"] for p in pairs)
                                   for arm in ("incumbent", "candidate")},
            })
            write(root / "summary.json", rows)


if __name__ == "__main__":
    main()
