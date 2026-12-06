"""Verify native execution and field export on the unchanged tune worker."""

from __future__ import annotations

import json
from pathlib import Path
import sys


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def calls(rows, end):
    groups = []
    begin = 0
    for index, row in enumerate(rows):
        if end(row):
            groups.append(rows[begin:index + 1])
            begin = index + 1
    return groups


def progress_groups(rows):
    starts = [i for i, row in enumerate(rows) if row["name"] == "ks_packed_owner_group"
              and row["event"] == "BEGIN"]
    return [rows[start:stop] for start, stop in zip(starts, starts[1:] + [len(rows)], strict=True)]


def scopes(rows, name):
    groups = {}
    for row in rows:
        if row["name"] == name and row["event"] == "VALUE":
            groups.setdefault(row["id"], {})[row["key"]] = row["value"]
    return list(groups.values())


def main():
    root = Path(sys.argv[1])
    level = int(sys.argv[2])
    membership = json.loads(Path(sys.argv[3]).read_text())
    worker = records(root / f"l{level}-worker/records.jsonl")
    trace = records(root / f"l{level}-trace.jsonl")
    progress = records(root / f"l{level}-progress.jsonl")
    if [row["id"] for row in worker] != membership["ids"]:
        raise ValueError("worker called a different set of tune configurations")
    events = calls(trace, lambda e: e["operation"] == "stationary_force")
    if len(worker) != len(events) or any(not e["valid"] or e["dropped_regions"] for e in trace):
        raise ValueError("worker trace does not have one valid stationary force per call")
    results = []
    integer_fields = ("fock_builds", "mixed_stage_fock_builds", "strict_stage_fock_builds",
                      "post_scf_fock_builds")
    for index, (row, ops, owner) in enumerate(zip(worker, events, progress_groups(progress), strict=True)):
        if (row["status"] != "returned" or row["passed"] is not True or row.get("diagnostic_errors")
            or any(type(row.get(k)) is not int for k in integer_fields)):
            raise ValueError(f"worker output or diagnostic fields failed for {row['id']}")
        materialized = [op["counters"] for op in ops if op["operation"] ==
                        "resident_three_center_materialization"]
        plans = scopes(owner, "prepared_df_resource_policy")
        metric = scopes(owner, "metric_factorization")
        tiles = [op["counters"].get("response_spectral_executed_tile", 0) for op in ops if
                 op["operation"] == "force_response"]
        xc = [op["counters"]["xc_potential_provider_allowance"] for op in ops
              if op["operation"] == "cuda_ks_xc_shared"]
        binding = scopes(owner, "cuda_xc_potential_binding")[-1]
        allowed = binding["provider_allowance_bytes"]
        force = ops[-1]["counters"]["grid_tile_points"]
        if ([p["value_storage"] for p in plans] != [2, 2] or
            [p["long_range_operator"] for p in plans] != [0, 1] or
            len(metric) != 2 or
            [p["diagnostic_metric_response_valid"] for p in metric] != [1, 1] or
            [p["diagnostic_metric_full_rank"] for p in metric] != [1, 0] or
            len(materialized) != 2 or any(
                m.get("value_packed_pairs", 0) == 0 or m.get("packed_raw_generation_calls", 0) == 0
                for m in materialized
            ) or any(e["name"] == "reuse_primary_after_fitted_lr_response_refusal" for e in owner)
            or max(tiles) <= 64 or force != 8192 or binding["tile_points"] != 8192 or not allowed
            or binding["algorithm"] != "indexed-symmetric-cross-gemm"
            or not binding["point_launcher_bound"] or binding["point_batch_launcher_bound"]
            or not binding.get("automatic_point_program")
            or xc != [allowed] * row["fock_builds"]):
            raise ValueError(f"Automatic engagement differs on worker call {row['id']}")
        results.append(dict(id=row["id"], process_cache="cold" if index == 0 else "warm",
                            counts={k: row[k] for k in ("iterations", *integer_fields)},
                            storage=[p["value_storage"] for p in plans], metric=metric,
                            packed_pairs=[p["value_packed_pairs"] for p in materialized],
                            generation_calls=[p["packed_raw_generation_calls"] for p in materialized],
                            spectral_panel=max(tiles), scf_tile=binding["tile_points"], force_tile=force,
                            potential_binding=binding, vxc_provider_allowance_each_build=xc))
    (root / f"l{level}-engagement.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
