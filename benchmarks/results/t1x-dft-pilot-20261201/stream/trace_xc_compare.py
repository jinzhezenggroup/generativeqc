"""Per-Fock XC attribution from GENERATIVEQC_DF_TRACE files: median over cuda_ks_xc_shared records.

Usage: trace_xc_compare.py LABEL=trace.jsonl.xz [LABEL=trace.jsonl.xz ...]
Records are split into provisional (no nonlocal regions) and target (with nonlocal regions) Focks.
For each, prints the record count, median per-record call count and GPU/host ms per region, the
median host completion ms, and the point-batch counters.  Traced runs are attribution, not timings.
"""

import collections
import json
import lzma
import statistics
import sys

NONLOCAL = ("nonlocal_ao_potential", "nonlocal_pair_features", "semilocal_density_features")


def load(path):
    out = {"provisional": [], "target": []}
    with lzma.open(path, "rt") as handle:
        for line in handle:
            r = json.loads(line)
            if r["operation"] != "cuda_ks_xc_shared":
                continue
            calls, gpu, host = collections.Counter(), collections.Counter(), collections.Counter()
            for region in r["regions"]:
                calls[region["name"]] += 1
                gpu[region["name"]] += region["gpu_ms"]
                host[region["name"]] += region["host_ms"]
            kind = "target" if any(n in calls for n in NONLOCAL) else "provisional"
            out[kind].append({"calls": calls, "gpu": gpu, "host": host,
                              "completion": r["host_completion_ms"], "counters": r.get("counters", {})})
    return out


def med(values):
    return statistics.median(values) if values else float("nan")


for spec in sys.argv[1:]:
    label, path = spec.split("=", 1)
    data = load(path)
    for kind, records in data.items():
        if not records:
            continue
        names = sorted({n for r in records for n in r["calls"]})
        print(f"\n{label} {kind}: {len(records)} Focks, median host completion "
              f"{med([r['completion'] for r in records]):.1f} ms, point-batch tiles "
              f"{med([r['counters'].get('xc_point_batch_tiles', 0) for r in records]):.0f}, AO visits "
              f"{med([r['counters'].get('xc_point_ao_visits', 0) for r in records]) / 1e6:.2f}M")
        for n in names:
            print(f"  {n:32s} calls {med([r['calls'][n] for r in records]):7.0f}  gpu {med([r['gpu'][n] for r in records]):8.1f} ms"
                  f"  host {med([r['host'][n] for r in records]):8.1f} ms")
