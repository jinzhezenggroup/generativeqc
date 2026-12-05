"""Reduce existing phase-A CUDA event regions without persisting raw traces."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean
import sys

phase = Path(sys.argv[1])
profiles = json.load(gzip.open(phase / "profiles-summary.json.gz", "rt"))["profiles"]
metadata = {(r["mode"], r["level"], r["id"]): r for r in profiles}


def rows(filename):
    for row in map(json.loads, gzip.open(phase / filename, "rt")):
        info = metadata.get((row["mode"], row["level"], row["id"]))
        if info is not None:
            yield row, info


def region(op, *names):
    return sum(op[3].get(name, [0, 0., 0.])[2] for name in names)


def averages(series):
    return {key: mean(x[key] for x in series) for key in series[0]}


direct = defaultdict(list)
setup = defaultdict(list)
forces = defaultdict(list)
for row, info in rows("endpoint-native.jsonl.gz"):
    if row["mode"] != "gqc-direct-endpoint":
        continue
    ops = row["operations"]
    for j, k, full, lr in zip(*(ops[key][1:] for key in (
            "direct_j", "direct_k", "cuda_full_eri_action", "cuda_lr_eri_action")), strict=True):
        direct[str(row["level"])].append(dict(
            j_ms=region(j, "direct_j"), k_full_ms=region(k, "direct_k"),
            full_action_ms=region(full, "cuda_full_eri_action"),
            lr_ms=region(lr, "cuda_lr_eri_action"), lr_candidates=lr[4]["direct_candidate_upper_bound"],
            lr_recursions=lr[4]["recurrence_evaluations"],
            lr_values_visited=lr[4]["canonical_values_visited"],
            j_rys_mask=j[4]["prepared_rys_class_mask"], k_rys_mask=k[4]["prepared_rys_class_mask"],
            full_census_present=int("recurrence_evaluations" in full[4]),
            nbf=j[4]["transform_public_dimension"]))

for row, info in rows("fallback-native.jsonl.gz"):
    if row["mode"] != "gqc-trace":
        continue
    cohort = next((k for k in ("dev-exact", "dev-matched", "tune-exact") if k in info["labels"]), None)
    if cohort is None:
        continue
    ops = row["operations"]
    setup_ops = ops["resident_three_center_materialization"]
    setup_labels = ("full", "erf", "full_rebuild") if cohort != "dev-matched" else ("full", "erf")
    for name, op in zip(setup_labels, setup_ops, strict=True):
        setup[(cohort, name)].append(dict(total_ms=region(op, "resident_three_center_materialization"),
            raw_ms=region(op, "raw_three_center_generation"),
            whitening_ms=region(op, "resident_metric_transform", "resident_metric_eigen_projection",
                                "resident_metric_scaled_rotation"), raw_tiles=op[4]["raw_tile_productions"]))
    response_labels = ("full_K", "full_J", "erf_K") if cohort == "dev-matched" else ("full_K", "full_J")
    for name, op in zip(response_labels, ops["force_response"], strict=True):
        total = region(op, "force_response")
        raw = region(op, "raw_three_center_generation")
        derivative = region(op, "three_center_derivative_contraction", "three_center_md_derivative")
        metric = region(op, "metric_center_derivative_contraction", "metric_md_derivative")
        assert op[4]["response_long_range_operator"] == int(name == "erf_K")
        forces[(cohort, name)].append(dict(total_ms=total, raw_ms=raw, derivative_ms=derivative,
            metric_ms=metric, other_ms=total-raw-derivative-metric,
            explicit_projection_ms=region(op, "response_fitted_panel_projection"),
            raw_tiles=op[4].get("raw_tile_productions", 0),
            aux_blocks=op[4].get("response_auxiliary_blocks", 0),
            spectral_occ_rank=op[4].get("response_spectral_occupied_rank", 0),
            full_rank_factor_first=op[4].get("response_full_rank_bounded_factor_first", 0)))

def summarize(table):
    return {str(k) if isinstance(k, str) else "/".join(k): dict(n=len(v), **averages(v))
            for k,v in table.items()}

flags = {}
for mode in ("gqc-direct-endpoint", "g4p-direct-endpoint", "direct-latest-endpoint"):
    reported = [r for r in profiles if r["mode"] == mode]
    flags[mode] = {"records":len(reported),
                   "incremental_metadata":dict(Counter(str(r.get("incremental_direct_jk"))
                                                       for r in reported)),
                   "direct_scf":dict(Counter(str(r.get("direct_scf")) for r in reported))}
json.dump(dict(direct_actions=summarize(direct), setup=summarize(setup), fitted_forces=summarize(forces),
               direct_flags=flags,
               sources=["qz stage2/phase-a/endpoint-native.jsonl.gz",
                        "qz stage2/phase-a/fallback-native.jsonl.gz",
                        "phase-A counted metadata in profiles-summary.json.gz"]),
          sys.stdout, indent=2)
