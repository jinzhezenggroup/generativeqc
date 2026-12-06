"""Qualify the dense erf raw lease before paired fitted endpoint timing."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired_campaign as campaign


FRAME = "t1x:C6H12O/rxn5941:9"
ENABLE = {"GENERATIVEQC_DIAG_DF_TRUNCATED_RAW": "1"}
HASH = "GENERATIVEQC_DIAG_DF_SPECTRAL_P_HASH"


def trace_case(project, config, work, level, label, flags):
    root = work / f"L{level}-{label}"
    argv = [
        sys.executable, "-I", "-B", str(HERE / "arm_exec.py"), str(config), "gqc",
        str(root.with_suffix(".cache")), str(HERE / "profile_one.py"),
        str(project), str(project / "work-wb97x-589b5c1"), str(root),
        "gqc", "C6H12O/rxn5941", str(level), FRAME, "trace",
    ]
    environment = {
        key: value for key, value in os.environ.items()
        if not key.startswith(("GENERATIVEQC_DIAG_", "GENERATIVEQC_DF_TRACE",
                               "GENERATIVEQC_DF_PROGRESS_TRACE", "GENERATIVEQC_DF_HOST_TRACE",
                               "GENERATIVEQC_DF_VALUE_STORAGE", "GENERATIVEQC_DF_RAW_REUSE"))
    }
    environment.update(THREADS="1", **flags)
    root.with_suffix(".command.json").write_text(json.dumps({"argv": argv, "flags": flags}) + "\n")
    with root.with_suffix(".log").open("x") as log:
        subprocess.run(argv, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = campaign.read(root / "results.jsonl")
    if result["route"] != "fitted" or not result["converged"]:
        raise ValueError(f"F1 changed the stationary fitted route in {root}")
    trace = [json.loads(line) for p in root.glob("trace-*.jsonl")
             for line in p.read_text().splitlines()]
    if not trace or any(not row.get("valid", True) or row.get("dropped_regions") for row in trace):
        raise ValueError(f"invalid native trace in {root}")
    names = (
        "response_spectral_projected_bit_hash", "response_spectral_raw_slices",
        "response_spectral_raw_lease_slices", "response_spectral_packed_raw_panels",
        "response_spectral_raw_lease_bytes", "resident_truncated_raw_bytes",
    )
    counts = {name: sum(row.get("counters", {}).get(name, 0) for row in trace) for name in names}
    quotes = {}
    for p in root.glob("progress-*.jsonl"):
        for line in p.read_text().splitlines():
            event = json.loads(line)
            if event["name"] == "prepared_df_resource_policy" and event["event"] == "VALUE":
                quotes.setdefault((p, event["id"]), {})[event["key"]] = event["value"]
    counts["erf_storage"] = [q["value_storage"] for q in quotes.values() if q["long_range_operator"]]
    return result, counts


def validate(project, config, work):
    work.mkdir()
    output = []
    for level in (3, 5):
        settings = {HASH: "1"}
        off, original = trace_case(project, config, work, level, "off", settings)
        on, lease = trace_case(project, config, work, level, "on", {**settings, **ENABLE})
        refused, bounded = trace_case(
            project, config, work, level, "refused",
            {**settings, **ENABLE, "GENERATIVEQC_DIAG_DF_TRUNCATED_RAW_MAX_BYTES": "0"},
        )
        packed, no_dense_owner = trace_case(
            project, config, work, level, "packed-owner",
            {**ENABLE, "GENERATIVEQC_DF_VALUE_STORAGE": "packed-single"},
        )
        basis_hash = original["response_spectral_projected_bit_hash"]
        columns = original["response_spectral_raw_slices"]
        # Save the controls even if admission or equivalence fails.
        output.append({
            "level": level, "hash": basis_hash, "columns": columns,
            "off": original, "on": lease, "refusal": bounded, "packed": no_dense_owner,
            "active_endpoint_delta": campaign.compare(on, off),
            "refusal_endpoint_delta": campaign.compare(refused, off),
            "packed_endpoint_delta": campaign.compare(packed, off),
        })
        campaign.write(work / "qualification.json", output)
        if not basis_hash or not columns or original["response_spectral_packed_raw_panels"] <= 0:
            raise ValueError(f"incumbent spectral projection was not observed at L{level}")
        if (lease["response_spectral_projected_bit_hash"] != basis_hash or
            lease["response_spectral_raw_lease_slices"] != columns or
            lease["response_spectral_packed_raw_panels"] != 0 or
            not lease["resident_truncated_raw_bytes"] or
            lease["resident_truncated_raw_bytes"] != lease["response_spectral_raw_lease_bytes"]):
            raise ValueError(f"unqualified dense raw lease at L{level}: {lease}")
        if (bounded["response_spectral_projected_bit_hash"] != basis_hash or
            bounded["resident_truncated_raw_bytes"] or
            bounded["response_spectral_packed_raw_panels"] != original["response_spectral_packed_raw_panels"] or
            no_dense_owner["resident_truncated_raw_bytes"] or
            no_dense_owner["erf_storage"] != [2]):
            raise ValueError(f"F1 changed the refusal or packed-owner path at L{level}")
        for item in (on, refused):
            if any(item[key] != off[key] for key in ("iterations", "fock_builds", "ks_history")):
                raise ValueError(f"F1 changed the SCF work or history at L{level}")
    trace = work / "full-rank.trace.jsonl"
    argv = [sys.executable, "-I", "-B", str(HERE / "arm_exec.py"), str(config), "gqc",
            str(work / "full-rank.cache"), str(HERE / "f1-full-rank.py"),
            str(work / "full-rank.json"), str(trace)]
    with (work / "full-rank.log").open("x") as log:
        subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True, env={
            **os.environ, **ENABLE, "THREADS": "1", "GENERATIVEQC_DF_TRACE": str(trace),
        })


def main():
    project, base, candidate, output = map(Path, sys.argv[1:])
    output.mkdir()
    validate(project, candidate, output / "engagement")
    configs = output / "configs.json"
    campaign.write(configs, {"base": str(base), "f1": str(candidate)})
    cohort = campaign.cohort
    campaign.cohort = lambda root: [
        row for row in cohort(root) if row["role"] == "fitted" or row["id"].endswith("5941:1941")
    ]
    campaign.BENCHMARKS["r2-f1"] = ("f1", "df", ("R2-F1",))
    campaign.pairing.ISOLATED_KNOBS["R2-F1"] = ENABLE
    sys.argv = [sys.argv[0], "--project", str(project), "--configs", str(configs),
                "--out", str(output / "paired"), "--step", "r2-f1"]
    campaign.main()
    for row in campaign.read(output / "paired/summary.json"):
        for pair in row["pairs"]:
            if any(pair["candidate"][field] != pair["incumbent"][field]
                   for field in ("iterations", "fock_builds")):
                raise ValueError(f"F1 changed physical SCF work for {row['id']} at L{row['level']}")


if __name__ == "__main__":
    main()
