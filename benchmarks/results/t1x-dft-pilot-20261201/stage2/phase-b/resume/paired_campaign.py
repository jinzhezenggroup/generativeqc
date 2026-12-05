"""Run cold paired ωB97X diagnostics on counted tune and development controls."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import statistics
import struct
import subprocess
import sys
from pathlib import Path

import prototype_pairs as pairing

HERE = Path(__file__).resolve().parent
LEVELS = (3, 5)
BENCHMARKS = {
    "p1a-direct": ("p1-erf", "direct", ("P1a",)),
    "p1a-df": ("p1-erf", "df", ("P1a",)),
    "p1b-df": ("p1-erf", "df", ("P1b-df",)),
    "p1b-df-shared": ("p1-erf", "df", ("P1b-df-shared",)),
    "p1b-direct": ("p1-erf", "direct", ("P1b-direct-control",)),
    "p2": ("p2-refusal", "df", ("P2",)),
    "p3-raw": ("p3-panels", "df", ("P3-raw",)),
    "p3-tile": ("p3-panels", "df", ("P3-tile",)),
    "p3-both": ("p3-panels", "df", ("P3-both",)),
    "p4": ("p4-three-center", "df", ("P4-paired",)),
    "p5": ("p5-direct-xc", "direct", ("P5",)),
    "df-exact-combined": ("combined", "df", ("P1b-df-shared", "P2")),
    "df-fitted-combined": ("combined", "df", ("P3-both", "P4-paired")),
    "df-combined": ("combined", "df", ("P1b-df-shared", "P2", "P3-both", "P4-paired")),
    "direct-combined": ("combined", "direct", ("P1a", "P5")),
}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def cohort(project):
    cases = pairing.counted_cases(project, HERE / "devset-v1.json", HERE / "endpoint-cases.json")
    with gzip.open(project / "stage2/phase-a/cases.json.gz", "rt") as archive:
        staged = json.load(archive)
    manifests = (
        read(project / "prep-out/manifest-v3.json")["blocks"]["tune"],
        read(HERE / "devset-v1.json")["blocks"]["dev"],
    )
    registered = {row["stream"]: row for block in manifests for row in block}
    hashes = {
        sample["id"]: sample["coord_sha256"]
        for row in registered.values() for sample in row["samples"]
    }
    ordinary = []
    positives = {b: [] for b in range(6)}
    for sid, stream in cases:
        source = staged[stream]
        (row,) = (item for item in source["frames"] if item["id"] == sid)
        coordinates = source["geometries"][sid]
        if source["symbols"] != registered[stream]["symbols"] or len(coordinates) != len(source["symbols"]):
            raise ValueError(f"unregistered basis or geometry inventory for {sid}")
        geometry_sha = hashlib.sha256(b"".join(struct.pack("<3d", *xyz) for xyz in coordinates)).hexdigest()
        if geometry_sha != hashes[sid]:
            raise ValueError(f"unregistered Cartesian coordinates for {sid}")
        frozen_role = "exact" if set(row["labels"]) & {"dev-exact", "tune-exact"} else "fitted"
        item = dict(id=sid, stream=stream, bin=row["bin"], role=frozen_role, natoms=row["natoms"],
                    coord_sha256=geometry_sha)
        if "dev-exact" in row["labels"]:
            positives[row["bin"]].append(item)
        else:
            ordinary.append(item)
    selected = list(ordinary)
    for entries in positives.values():
        # The two ends of the registered bin sample by atom count and then ID.
        if entries:
            entries.sort(key=lambda row: (row["natoms"], row["id"]))
            selected.append(entries[0])
            if len(entries) > 1:
                selected.append(entries[-1])
    return sorted(selected, key=lambda row: (row["bin"], row["role"], row["id"]))


def trace_digest(directory):
    interesting = (
        "paired_", "resident_", "lr_gpu_replay", "raw_three_center_generation",
        "diagnostic_", "response_auxiliary_tile", "xc_tile", "proof", "stationary",
        "ks_xc", "ks_jk", "ks_fock", "force", "metric", "peak_bytes", "capacity",
        "canonical_", "generated_", "recurrence_",
    )
    counters, progress, progress_values, regions = {}, {}, {}, {}
    hashes = {}
    for path in sorted(directory.glob("*.jsonl")):
        if not path.name.startswith(("trace-", "progress-")):
            continue
        with path.open("rb") as handle:
            hashes[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
        for line in path.read_text().splitlines():
            event = json.loads(line)
            if path.name.startswith("progress-"):
                if event.get("event") == "END" and any(t in event.get("name", "") for t in interesting):
                    name = event["name"]
                    totals = progress.setdefault(name, {"count": 0, "elapsed_ms": 0., "statuses": {}})
                    totals["count"] += 1
                    totals["elapsed_ms"] += event["elapsed_ms"]
                    status = event["status"]
                    totals["statuses"][status] = totals["statuses"].get(status, 0) + 1
                key = event.get("key", "")
                if event.get("event") == "VALUE" and any(t in key for t in interesting):
                    summary = progress_values.setdefault(f"{event['name']}:{key}", {})
                    value = event["value"]
                    if isinstance(value, (int, float)):
                        summary["maximum"] = max(summary.get("maximum", value), value)
                        summary["minimum"] = min(summary.get("minimum", value), value)
                    else:
                        labels = summary.setdefault("labels", [])
                        if value not in labels:
                            labels.append(value)
                    summary["samples"] = summary.get("samples", 0) + 1
                continue
            if "valid" in event and (not event["valid"] or event.get("dropped_regions")):
                raise ValueError(f"invalid CUDA trace {path} operation {event.get('operation')}")
            for name, value in event.get("counters", {}).items():
                if isinstance(value, (int, float)) and any(t in name for t in interesting):
                    counters[name] = counters.get(name, 0) + value
            for region in event.get("regions", ()):
                name = region["name"]
                if any(t in name for t in interesting):
                    stats = regions.setdefault(name, {"count": 0, "gpu_ms": 0.})
                    stats["count"] += 1
                    stats["gpu_ms"] += region.get("gpu_ms") or 0.
    return {"hashes": hashes, "counters": counters, "progress": progress,
            "progress_values": progress_values, "regions": regions}


def compare(observed, expected):
    delta_e = abs(observed["energy"] - expected["energy"])
    if len(observed["forces"]) != len(expected["forces"]):
        raise ValueError("force array shape changed")
    delta_f = max(abs(a - b)
                  for first, second in zip(observed["forces"], expected["forces"], strict=True)
                  for a, b in zip(first, second, strict=True))
    if not math.isfinite(delta_e) or not math.isfinite(delta_f):
        raise ValueError("nonfinite energy or force difference")
    return {"energy_abs": delta_e, "force_component_abs": delta_f}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--configs", type=Path, required=True)
    parser.add_argument("--step", choices=(*BENCHMARKS, "raw-evidence"), required=True)
    args = parser.parse_args()
    configs = {name: Path(path) for name, path in read(args.configs).items()}
    work = args.project / "work-wb97x-589b5c1"
    root = args.out
    root.mkdir()
    # The two timed GQC arms stay cold and are rerun in every pair.
    # Reuse only the independent reference within this controller's /tmp tree.
    oracle_cache = root.parent.parent / "oracle-receipts"
    oracle_cache.mkdir(exist_ok=True)
    oracle_contract = {
        "base_config": hashlib.sha256(configs["base"].read_bytes()).hexdigest(),
        "worker": hashlib.sha256((HERE / "dft_stream.py").read_bytes()).hexdigest(),
        "profile": hashlib.sha256((HERE / "profile_one.py").read_bytes()).hexdigest(),
    }
    rows = cohort(args.project)
    write(root / "cohort.json", rows)
    command_log = (root / "commands.jsonl").open("x", buffering=1)
    environment = {**os.environ, "THREADS": "1"}
    serial = 0

    def run(row, level, mode, kind, knobs=(), trace=False, dump=False, canonical=False):
        nonlocal serial
        serial += 1
        local = root / f"{serial:06d}"
        profile = "trace" if trace else "plain"
        engine = "gqc" if mode.startswith("gqc") else "gpu4pyscf"
        # Untimed references may share compiled CuPy kernels. Each timed GQC
        # child still receives an empty process-local cache.
        cache = oracle_cache / "cupy-compiled" if engine == "gpu4pyscf" else local.with_suffix(".cache")
        argv = [
            sys.executable, "-I", "-B", str(HERE / "arm_exec.py"), str(configs[kind]),
            engine, str(cache), str(HERE / "profile_one.py"),
            str(args.project), str(work), str(local), mode, row["stream"],
            str(level), row["id"], profile,
        ]
        env = {
            key: value for key, value in environment.items()
            if not key.startswith(("GENERATIVEQC_DIAG_", "GENERATIVEQC_DF_TRACE"))
            and key not in {"GENERATIVEQC_DF_PROGRESS_TRACE", "GENERATIVEQC_DF_HOST_TRACE"}
        }
        for knob in knobs:
            env.update(pairing.ISOLATED_KNOBS[knob])
        if canonical:
            env["GENERATIVEQC_DISABLE_DIRECT_RYS_VALUES"] = "1"
        prefix = local.with_suffix(".integral")
        if dump:
            env["GENERATIVEQC_DIAG_RAW_DUMP_PREFIX"] = str(prefix)
        print(json.dumps({"status": "start", "argv": argv, "knobs": knobs, "revision_key": kind}),
              file=command_log)
        memory_path = local.with_suffix(".memory-mib")
        with local.with_suffix(".log").open("x") as log:
            monitor = None
            if trace:
                with memory_path.open("x") as memory:
                    monitor = subprocess.Popen(
                        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                         "-lms", "100"], stdout=memory, stderr=subprocess.DEVNULL,
                    )
            try:
                done = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
            finally:
                if monitor:
                    monitor.terminate()
                    monitor.wait()
        print(json.dumps({"status": "finish", "argv": argv, "exit": done.returncode}),
              file=command_log)
        if done.returncode:
            failed_receipt = local / "results.jsonl"
            if failed_receipt.is_file():
                print(failed_receipt.read_text(), file=sys.stderr, end="")
            done.check_returncode()
        result = read(local / "results.jsonl")
        if trace:
            peaks = [int(line) for line in memory_path.read_text().splitlines() if line.strip().isdigit()]
            result["peak_sampled_device_bytes"] = max(peaks) * (1 << 20) if peaks else None
        return result, prefix, local

    if args.step == "raw-evidence":
        import numpy as np

        summaries = []
        cases = [
            ("exact", "t1x:C6H12O/rxn5941:1941", ("P1b-df",), ("P1b-df-shared-audit",), ("exact-erf",)),
            ("fitted", "t1x:C6H12O/rxn5941:9", (), ("P4-paired",), ("df-full", "df-erf")),
        ]
        for role, sid, off, on, channels in cases:
            (row,) = (item for item in rows if item["id"] == sid and item["role"] == role)
            for level in LEVELS:
                incumbent, base, base_dir = run(row, level, "gqc", "combined", off, True, True)
                candidate, changed, changed_dir = run(row, level, "gqc", "combined", on, True, True)
                comparisons = {}
                for channel in channels:
                    before = np.memmap(f"{base}.{channel}.raw", dtype="<f8", mode="r")
                    after = np.memmap(f"{changed}.{channel}.raw", dtype="<f8", mode="r")
                    if before.shape != after.shape or not len(before):
                        raise ValueError(f"{channel} packed inventories differ")
                    maximum = 0.
                    for start in range(0, len(before), 131072):
                        delta = np.abs(before[start:start+131072] - after[start:start+131072])
                        if not np.isfinite(delta).all():
                            raise ValueError(f"{channel} contains nonfinite values")
                        maximum = max(maximum, float(delta.max()))
                    comparisons[channel] = {"values": len(before), "max_abs": maximum}
                pre_trace, post_trace = trace_digest(base_dir), trace_digest(changed_dir)
                active_counts = post_trace["counters"]
                if role == "fitted" and (
                    not active_counts.get("raw_paired_outputs")
                    or active_counts.get("raw_paired_outputs") != active_counts.get("raw_paired_erf_replayed_outputs")
                ):
                    raise ValueError(f"paired full/erf production and consumption counts differ: {active_counts}")
                summaries.append(dict(id=sid, level=level, raw=comparisons,
                                      endpoint_delta=compare(candidate, incumbent),
                                      baseline=pre_trace, candidate=post_trace,
                                      baseline_peak_sampled=incumbent["peak_sampled_device_bytes"],
                                      candidate_peak_sampled=candidate["peak_sampled_device_bytes"]))
                write(root / "summary.json", summaries)
        (exact,) = (row for row in rows if row["id"].endswith("5941:1941"))
        for level in LEVELS:
            for mode in ("gqc-direct", "gqc"):
                before, incumbent_prefix, before_dir = run(
                    exact, level, mode, "combined", trace=True, dump=True, canonical=True,
                )
                candidates = [("P1a",)]
                if mode == "gqc":
                    candidates += [("P1b-df",), ("P1b-df-shared-audit",)]
                density = np.fromfile(f"{incumbent_prefix}.erf-density.raw", dtype="<f8")
                canonical_k = np.fromfile(f"{incumbent_prefix}.erf-exchange.raw", dtype="<f8")
                if not len(density) or canonical_k.shape != density.shape:
                    raise ValueError("canonical first-density exchange receipt is incomplete")
                for candidate in candidates:
                    after, prefix, after_dir = run(
                        exact, level, mode, "combined", candidate, True, True,
                    )
                    same_density = np.fromfile(f"{prefix}.erf-density.raw", dtype="<f8")
                    k = np.fromfile(f"{prefix}.erf-exchange.raw", dtype="<f8")
                    if (not np.array_equal(density, same_density) or k.shape != density.shape
                            or not np.isfinite(canonical_k).all() or not np.isfinite(k).all()):
                        raise ValueError("the first exact exchange actions lack identical finite densities")
                    summaries.append({
                        "id": exact["id"], "level": level, "mode": mode, "candidate": candidate,
                        "matrix_elements": len(k), "density_max_abs": 0.,
                        "exchange_max_abs": float(np.max(np.abs(k - canonical_k))),
                        "endpoint_delta": compare(after, before),
                        "canonical_trace": trace_digest(before_dir),
                        "candidate_trace": trace_digest(after_dir),
                    })
                    write(root / "summary.json", summaries)
        return

    kind, jk, knobs = BENCHMARKS[args.step]
    mode = "gqc-direct" if jk == "direct" else "gqc"
    summaries = []
    level_checks = {}
    for level in LEVELS:
        caps = read(work / f"stream/caps-measure-wb97x-l{level}-589b5c1.json")["caps"][jk]
        for row in rows:
            oracle_mode = ("g4p-direct" if jk == "direct" else
                           "mixed" if row["role"] == "exact" else "g4p")
            key = dict(oracle_contract, id=row["id"], coord_sha256=row["coord_sha256"],
                       level=level, mode=oracle_mode)
            digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
            oracle_file = oracle_cache / f"{digest}.json"
            if oracle_file.is_file():
                cached = read(oracle_file)
                if cached["key"] != key:
                    raise ValueError(f"independent reference identity changed for {row['id']}")
                oracle = cached["record"]
                print(json.dumps(dict(status="oracle-reuse", source=str(oracle_file),
                                      key_sha256=digest)), file=command_log)
            else:
                oracle, _, independent = run(row, level, oracle_mode, "base")
                write(oracle_file, dict(key=key, source=str(independent), record=oracle))
            pairs = []
            for repetition in range(7):
                sequence = ("candidate", "incumbent") if repetition % 2 else ("incumbent", "candidate")
                pair = {}
                for variant in sequence:
                    receipt, *_ = run(row, level, mode, kind if variant == "candidate" else "base",
                                      knobs if variant == "candidate" else ())
                    errors = compare(receipt, oracle)
                    if any(errors[name] > caps[name] for name in caps):
                        failure = dict(row, level=level, variant=variant, delta=errors, caps=caps)
                        write(root / "cap-failure.json", failure)
                        raise ValueError(f"independent oracle exceeded the cap: {failure}")
                    gate_status = {key: value for key, value in receipt["gates"].items()
                                   if key.startswith("G") and value is not True}
                    expected_route = "exact" if jk == "direct" else row["role"]
                    if receipt["route"] != expected_route or gate_status:
                        failure = dict(row, level=level, variant=variant, gates=gate_status,
                                       actual_route=receipt["route"], expected_route=expected_route)
                        write(root / "route-failure.json", failure)
                        raise ValueError(f"route or stationary endpoint check failed: {failure}")
                    pair[variant] = {
                        "seconds": receipt["timing"]["seconds"], "iterations": receipt["iterations"],
                        "fock_builds": receipt["fock_builds"], "delta": errors,
                        "grid_points": receipt["grid_points"], "tile_points": receipt["tile_points"],
                        "residual_rms": receipt["final_physical_residual_rms"],
                        "energy_change": receipt["final_energy_change"],
                        "density_rms": receipt["final_density_rms"],
                    }
                pairs.append(pair)
                saving = [p["incumbent"]["seconds"] - p["candidate"]["seconds"] for p in pairs]
                if len(pairs) >= 3 and (max(saving) - min(saving)) < abs(statistics.median(saving)):
                    break
            summaries.append(dict(row, level=level, pairs=pairs, paired_median_s=statistics.median(saving),
                                  paired_spread_s=max(saving) - min(saving)))
            write(root / "summary.json", summaries)
        # Trace three fixed controls per level. All other times above are plain.
        candidates = [row for row in rows if row["id"].endswith(("5941:9", "5941:1941"))]
        candidates.append(next(row for row in rows if row["role"] == "fitted" and row["bin"] == 0))
        level_checks[level] = []
        for row in candidates:
            incumbent, _, base_dir = run(row, level, mode, "base", trace=True)
            candidate, _, changed_dir = run(row, level, mode, kind, knobs, True)
            level_checks[level].append(dict(id=row["id"], baseline=str(base_dir),
                                            candidate=str(changed_dir),
                                            incumbent_peak_sampled=incumbent["peak_sampled_device_bytes"],
                                            candidate_peak_sampled=candidate["peak_sampled_device_bytes"],
                                            baseline_attribution=trace_digest(base_dir),
                                            candidate_attribution=trace_digest(changed_dir),
                                            delta=compare(candidate, incumbent)))
        write(root / "trace-receipts.json", level_checks)


if __name__ == "__main__":
    main()
