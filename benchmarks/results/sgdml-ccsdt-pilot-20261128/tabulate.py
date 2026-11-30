"""Throughput tables for the sGDML pilot (step 4).

Usage: python -I tabulate.py <gpu-measure-dir> <cpu-out-dir>

GPU: one process per (molecule, mode); numbers come from each
<gpu>/<molecule>-<mode>/records.jsonl and summary.json.
CPU: Psi4 DFOCC chunks <cpu>/meas-<molecule>-<k>/; each chunk is one process,
so "steady" drops the first structure of every chunk before pooling.

"supported" is sampled minus structures outside the code's angular-momentum
limits (orbital <= f, auxiliary <= g); all four basis pairs are inside them, so
it equals sampled. Labels/GPU-h counts QC-passed structures only. GPU vs CPU is
reported as times and hardware only.
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys

MOLECULES = ("malonaldehyde", "benzene", "toluene", "ethanol")


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def read_jsonl(path: str) -> list[dict]:
    with open(path) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def gpu_row(d: str) -> dict:
    s = json.load(open(os.path.join(d, "summary.json")))
    rows = [r for r in read_jsonl(os.path.join(d, "records.jsonl")) if r["role"] == "production"]
    passed = [r for r in rows if r.get("passed")]
    steady = [r["seconds"] for r in rows[1:] if r.get("passed")]
    return {
        "chain": {
            "sampled": len(rows),
            "supported": len(rows),
            "converged": sum(1 for r in rows if r.get("G1_converged")),
            "passed_qc": len(passed),
        },
        "failures": s["failures"],
        "oom_like_failures": s["oom_like_failures"],
        "import_seconds": s["import_seconds"],
        "end_to_end_seconds": s["end_to_end_seconds"],
        "per_structure_seconds": s["per_structure_seconds"],
        "labels_per_gpu_hour_end_to_end": len(passed) / (s["end_to_end_seconds"] / 3600),
        "labels_per_gpu_hour_steady": len(steady) / (sum(steady) / 3600) if steady else None,
        "peak_device_memory_mib_nvidia_smi": s["peak_device_memory_mib_nvidia_smi"],
        "budget_gib": s["budget_gib"],
        "library_sha256": s["library_sha256"],
    }


def cpu_row(chunks: list[str]) -> dict:
    allsec, steady, rows_all, e2e, rss, meta = [], [], [], [], [], None
    for d in chunks:
        s = json.load(open(os.path.join(d, "summary.json")))
        meta = meta or {k: s[k] for k in ("psi4", "threads", "memory_gib", "cpu_model", "blas_libraries", "settings")}
        rows = [r for r in read_jsonl(os.path.join(d, "records.jsonl")) if r["role"] == "production"]
        rows_all += rows
        allsec += [r["seconds"] for r in rows if r.get("passed")]
        steady += [r["seconds"] for r in rows[1:] if r.get("passed")]
        e2e.append(s["end_to_end_seconds"])
        rss.append(s["max_rss_kib"])
    return {
        "chunks": len(chunks),
        "chain": {
            "sampled": len(rows_all),
            "converged": sum(1 for r in rows_all if r.get("G1_converged")),
            "passed_qc": sum(1 for r in rows_all if r.get("passed")),
        },
        "per_structure_seconds": {
            "all_p50": quantile(allsec, 0.5),
            "all_p90": quantile(allsec, 0.9),
            "steady_p50": quantile(steady, 0.5),
            "steady_p90": quantile(steady, 0.9),
        },
        "chunk_end_to_end_seconds": e2e,
        "max_rss_gib": max(rss) / 2**20,
        **meta,
    }


def main() -> None:
    gpu, cpu = sys.argv[1], sys.argv[2]
    out = {}
    for mol in MOLECULES:
        entry = {}
        for mode in ("full_df", "corr_df"):
            d = os.path.join(gpu, f"{mol}-{mode}")
            if os.path.exists(os.path.join(d, "summary.json")):
                entry[f"gpu_{mode}"] = gpu_row(d)
        chunks = sorted(glob.glob(os.path.join(cpu, f"meas-{mol}-*")))
        if chunks:
            entry["cpu_psi4_dfocc"] = cpu_row(chunks)
        out[mol] = entry
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
