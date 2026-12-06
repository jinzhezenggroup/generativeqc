"""Qualify the two C1 promotions with the fixed counted tune controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SID = ("t1x:C6H12O/rxn5941:1941", "t1x:C6H12O/rxn5941:9")
STREAM = "C6H12O/rxn5941"
WORKER_HASH = "8619baf35b4386dce74acd89f28ba0fb04f68c9667f2a679d6ba8539c7a2b2de"
CAP_KEY = ("energy_abs", "force_component_abs")


def read(path):
    return json.loads(path.read_text())


def compare(a, b):
    force = max(
        abs(x - y)
        for left, right in zip(a["forces"], b["forces"], strict=True)
        for x, y in zip(left, right, strict=True)
    )
    return dict(zip(CAP_KEY, (abs(a["energy"] - b["energy"]), force), strict=True))


def progress(directory, operation):
    return [
        row for path in directory.glob("progress-*.jsonl")
        for line in path.read_text().splitlines()
        if (row := json.loads(line)).get("name") == operation
    ]


def native_lr(directory):
    return [
        row for path in directory.glob("trace-*.jsonl")
        for line in path.read_text().splitlines()
        if (row := json.loads(line)).get("operation") == "cuda_lr_eri_action"
    ]


def lr_regions(cases, prefix):
    return sum(
        region["name"].startswith(prefix)
        for row in cases for region in row["regions"]
    )


def accepted(rows):
    return any(row.get("event") == "END" and row.get("status") == "accepted" for row in rows)


def numeric(rows, name):
    values = {row["value"] for row in rows if row.get("key") == name}
    if len(values) != 1:
        raise ValueError(f"expected one resource value for {name}: {values}")
    return values.pop()


def require_match(observed, expected, caps, combined=False):
    if not observed["converged"] or observed["route"] != expected["route"]:
        raise ValueError("endpoint convergence or radial route changed")
    if observed["iterations"] != expected["iterations"] or observed["fock_builds"] != expected["fock_builds"]:
        raise ValueError("iterations or observed physical Fock builds changed")
    delta = compare(observed, expected)
    if any(delta[key] > caps[key] for key in CAP_KEY):
        raise ValueError(f"endpoint exceeded cap: {delta}, with caps {caps}")
    if combined and not all(
        observed["gates"].get(key) is True for key in ("G2_finite", "G3_net_force", "G4_net_torque")
    ):
        raise ValueError("stationary endpoint gates were not all satisfied")
    return delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("kind", choices=("df-exact-lr", "direct-xc"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    if hashlib.sha256((HERE / "dft_stream.py").read_bytes()).hexdigest() != WORKER_HASH:
        raise ValueError("worker differs from the registered version")
    frozen = args.project / "work-wb97x-589b5c1"
    mode = "gqc-direct" if args.kind == "direct-xc" else "gqc"
    evidence = []
    with (args.output / "commands.jsonl").open("x", buffering=1) as log:
        def run(label, level, sid, config, arm_mode=mode, traced=False, knob=None, memory=False):
            out = args.output / f"L{level}-{sid.split(':')[-1]}-{label}"
            out.mkdir()
            genome = "gpu4pyscf" if arm_mode.startswith("g4p") or arm_mode == "mixed" else "gqc"
            argv = [
                sys.executable, "-I", "-B", str(HERE / "arm_exec.py"), str(config), genome,
                str(out / "cold-cache"), str(HERE / "profile_one.py"), str(args.project),
                str(frozen), str(out / "result"), arm_mode, STREAM, str(level), sid,
                "trace" if traced else "plain",
            ]
            local = {key: val for key, val in os.environ.items()
                     if not key.startswith(("GENERATIVEQC_DIAG_", "GENERATIVEQC_DF_TRACE"))
                     and key not in {"GENERATIVEQC_DF_PROGRESS_TRACE", "GENERATIVEQC_DF_HOST_TRACE",
                                     "GENERATIVEQC_KS_RESIDENT_MAX_BYTES",
                                     "GENERATIVEQC_KS_RANGE_RESIDENT_VALUES"}}
            local["THREADS"] = "1"
            if knob:
                local.update(knob)
            print(json.dumps({"argv": argv, "overrides": knob}), file=log)
            with (out / "run.log").open("x") as sink, (out / "memory.csv").open("x") as samples:
                sampler = None
                try:
                    if memory:
                        sampler = subprocess.Popen(
                            ["nvidia-smi", "--query-gpu=timestamp,memory.used",
                             "--format=csv,noheader,nounits", "--loop-ms=100"],
                            stdout=samples, stderr=sink,
                        )
                    outcome = subprocess.run(argv, env=local, stdout=sink, stderr=subprocess.STDOUT)
                finally:
                    if sampler is not None:
                        sampler.terminate()
                        sampler.wait(timeout=5)
            if outcome.returncode:
                raise ValueError(f"{label} exit {outcome.returncode}, see {out / 'run.log'}")
            record = read(out / "result/results.jsonl")
            if memory:
                record["sampled_device_peak_mib"] = max(
                    int(line.rsplit(",", 1)[1]) for line in (out / "memory.csv").read_text().splitlines()
                )
            return record, out / "result"

        for level in (3, 5):
            caps = read(frozen / f"stream/caps-measure-wb97x-l{level}-589b5c1.json")["caps"][
                "df" if mode == "gqc" else "direct"
            ]
            for sid in SID:
                exact = sid == SID[0]
                matched_reference = (
                    "g4p-direct" if mode == "gqc-direct" else "mixed" if exact else "g4p"
                )
                oracle, _ = run("oracle", level, sid, args.base, matched_reference)
                pairs = []
                for repetition in range(3):
                    arms = {}
                    order = ("incumbent", "candidate") if repetition % 2 == 0 else ("candidate", "incumbent")
                    for arm in order:
                        config = args.base if arm == "incumbent" else args.candidate
                        arms[arm], _ = run(f"{arm}-{repetition}", level, sid, config)
                    a, b = arms["incumbent"], arms["candidate"]
                    parity = require_match(b, a, caps, combined=True)
                    oracle_delta = compare(b, oracle)
                    if any(oracle_delta[key] > caps[key] for key in CAP_KEY):
                        raise ValueError(f"independent oracle cap exceeded for {sid}: {oracle_delta}")
                    pairs.append({
                        "incumbent_s": a["timing"]["seconds"], "candidate_s": b["timing"]["seconds"],
                        "incumbent_tile": a["tile_points"], "candidate_tile": b["tile_points"],
                        "fock_builds": b["fock_builds"], "parity": parity, "oracle": oracle_delta,
                    })
                    if args.kind == "direct-xc" and (a["tile_points"], b["tile_points"]) != (1024, 4096):
                        raise ValueError(f"unexpected executed Direct tile on {sid}: {pairs[-1]}")
                row = {"level": level, "id": sid, "kind": args.kind, "pairs": pairs,
                       "paired_median_saving_s": statistics.median(
                           p["incumbent_s"] - p["candidate_s"] for p in pairs
                       )}
                prior, _ = run("incumbent-memory", level, sid, args.base, traced=True, memory=True)
                full, trace = run("candidate-memory", level, sid, args.candidate, traced=True, memory=True)
                peak = full["sampled_device_peak_mib"]
                prior_peak = prior["sampled_device_peak_mib"]
                row["memory"] = {
                    "incumbent_peak_mib": prior_peak, "candidate_peak_mib": peak,
                    "sample_interval_ms": 100,
                }
                if args.kind == "df-exact-lr" and exact:
                    lr = native_lr(trace)
                    source = progress(trace, "cuda_ks_range_resident_values_prepare")
                    if not accepted(source) or not lr_regions(lr, "lr_gpu_replay/"):
                        raise ValueError("shared retained source did not execute")
                    shared = numeric(source, "resident_shared_shell_source_values")
                    canonical = numeric(source, "resident_component_source_values")
                    if shared <= 0:
                        raise ValueError("no canonical slots filled by the shared producer")
                    # The lease-level quote includes only the selected values and the inverse
                    # map here. Its enclosing numeric capacity covers other source state.
                    values = numeric(source, "required_source_value_bytes")
                    inverse = numeric(source, "required_source_inverse_bytes")
                    if not inverse:
                        raise ValueError("no quoted shared-producer inverse")
                    if shared + canonical != values // 8 or values % 8:
                        raise ValueError("population count differs from the quoted FP64 slot count")
                    for allowance in (values + inverse, values + inverse - 1):
                        limited, journal = run(f"cap-{allowance}", level, sid, args.candidate, traced=True,
                                               knob={"GENERATIVEQC_KS_RESIDENT_MAX_BYTES": str(allowance)})
                        use = bool(lr_regions(native_lr(journal), "lr_gpu_replay/"))
                        if use != (allowance == values + inverse):
                            raise ValueError(f"unexpected cache admission at {allowance} available bytes")
                        if not use and lr_regions(native_lr(journal), "lr_direct_recompute/") <= 0:
                            raise ValueError("one-byte-short source did not recompute")
                        delta = require_match(limited, full, caps, combined=True)
                        row[f"source_limit_{allowance}"] = {"gpu_replay": use, "parity": delta}
                    row["value_quote"] = {"values": values, "inverse": inverse}
                    row["populated_slots"] = {"shared": shared, "canonical": canonical}
                    quote = numeric(source, "admitted_optional_capacity_bytes")
                    if (peak - prior_peak) * (1 << 20) > quote:
                        raise ValueError("sampled device memory change exceeds the optional capacity quote")
                    row["memory"]["optional_capacity_bytes"] = quote
                evidence.append(row)
                (args.output / "qualification.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
