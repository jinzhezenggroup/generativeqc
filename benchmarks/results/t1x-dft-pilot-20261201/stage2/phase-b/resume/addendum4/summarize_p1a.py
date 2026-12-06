from collections import defaultdict
import hashlib
import json
import sys
from pathlib import Path

root, destination = map(Path, sys.argv[1:])
summary = {}
for arm in ("incumbent", "canonical", "bounded"):
    trace_path = root/arm/"trace-1941.jsonl"
    raw = trace_path.read_bytes()
    operations = list(map(json.loads, raw.splitlines()))
    if any(not event.get("valid", True) or event.get("dropped_regions", 0) for event in operations):
        raise ValueError(f"unqualified CUDA trace for {arm}")
    receipt = json.loads((root/arm/"results.jsonl").read_text())
    regions, work, first_census = defaultdict(list), defaultdict(list), {}
    for event in operations:
        if event.get("operation") == "ks_iteration":
            for region in event["regions"]:
                if region["name"].startswith("diagnostic_p1a_rys_shell_") or region["name"] == "ks_jk":
                    regions[region["name"]].append(region["gpu_ms"])
        elif event.get("operation") in ("cuda_lr_eri_action", "direct_k"):
            for region in event["regions"]:
                name = region["name"]
                if event["operation"] == "cuda_lr_eri_action" or name.startswith("diagnostic_p1a"):
                    regions[name].append(region["gpu_ms"])
            for key, value in event["counters"].items():
                if key in ("canonical_values_visited", "recurrence_evaluations", "diagnostic_bounded_erf"):
                    work[key].append(value)
            census = {k: v for k, v in event["counters"].items() if k.startswith("diagnostic_p1a_")}
            if census and not first_census:
                first_census = census
    summary[arm] = {
        "trace": str(trace_path), "sha256": hashlib.sha256(raw).hexdigest(),
        "regions_gpu_ms": dict(regions), "counts": dict(work),
        "first_density_shell_class_census": first_census,
        "route": receipt["route"], "gates": receipt["gates"], "fock_builds": receipt["fock_builds"],
    }
destination.write_text(json.dumps(summary, indent=2) + "\n")
if not summary["bounded"]["first_density_shell_class_census"] or not summary["bounded"]["regions_gpu_ms"].get(
    "diagnostic_p1a_bounded_erf_kernel"
):
    raise ValueError("bounded exact erf census or kernel timing did not execute")
if not summary["canonical"]["counts"].get("canonical_values_visited"):
    raise ValueError("canonical exact erf census did not execute")
