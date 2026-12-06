"""Recheck no-switch H100 controls with #3579 retained-mode compression."""

from __future__ import annotations

import argparse
import gzip
import importlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
old = importlib.import_module("qualify-production")
readback = importlib.import_module("final-route-readback")
stack, d9, r1 = old.stack, old.d9, old.r1


def trace_factors(path):
    values = []
    responses = []
    for row in r1.records(path, "trace"):
        kind = row["operation"]
        counters = row["counters"]
        if kind == "resident_three_center_materialization":
            packed_pairs = counters.get("value_packed_pairs", 0)
            pair_count = packed_pairs or row["nbf"] ** 2
            stored_bytes = counters["resident_transformed_bytes"]
            assert stored_bytes % (pair_count * 8) == 0
            values.append(dict(nbf=row["nbf"], naux=row["naux"], stored_rows=stored_bytes // (pair_count * 8),
                               factor_bytes=stored_bytes, packed_pairs=packed_pairs))
        if kind == "force_response" and counters.get("response_long_range_operator"):
            keys = ("response_spectral_executed_tile", "response_capacity_spectral_admitted",
                    "screening_shell_enabled", "screening_shell_tasks_skipped",
                    "metric_derivative_shell_panels")
            responses.append({k: counters.get(k, 0) for k in keys})
    return values, responses


def engage(campaign, incumbent, archive):
    with gzip.open(archive, "rt") as stream:
        d10 = {(row["level"], row["id"]): row for row in json.load(stream)}
    if set(d10) != {(level, case["id"]) for level in stack.LEVELS for case in campaign.cases}:
        raise ValueError("D10 archive differs from the registered controls")
    rows, errors = [], []
    for level in stack.LEVELS:
        for index, case in enumerate(campaign.cases):
            tag = f"L{level}-{index:02d}"
            try:
                oracle = campaign.oracle(case, level, f"{tag}-oracle")
                row, path = campaign.run(case, level, tag, {}, trace=True)
                caps = campaign.caps(level, "df")
                endpoint = stack.split.pair_record(row, oracle, caps, case["role"])
                parsed = stack.evidence(path, {**row, "switches": stack.BOTH}, case["role"])
                if parsed["issues"]:
                    raise ValueError(f"packed control failed: {parsed['issues']}")
                planner = d9.signature(parsed)
                tiles = list(d9.observed_tiles(row, path))
                binding, vxc_allowance = old.observe_potential(path, row["fock_builds"])
                observed = readback.read_call(
                    list(r1.records(path, "trace")), list(r1.records(path, "progress")),
                    {"fock_builds": row["fock_builds"]}, "gqc-df",
                )
                fitted = case["role"] == "fitted"
                expected = {
                    "a_full_range_selected": True, "a_erf_selected": fitted,
                    "b_capacity_sized_panel": fitted, "c_indexed_vxc": fitted,
                    "c_scf_tile_8192": fitted, "c_matched_force_tile_8192": fitted,
                    "c_descent_below_8192": False,
                    "df_retained_exact_erf": not fitted,
                }
                if any(observed["engaged"][k] != v for k, v in expected.items()):
                    raise ValueError(f"production selections differ: {observed['engaged']}")
                if (not binding["point_launcher_bound"] or binding["point_batch_launcher_bound"]
                        or binding["algorithm"] != ("indexed-symmetric-cross-gemm" if fitted
                                                    else "symmetric-cross-generated")):
                    raise ValueError(f"unexpected point/potential binding: {binding}")
                previous = d10[(level, case["id"])]
                planner_changes = {k: [old_value, planner[k]]
                                   for k, old_value in previous["planner"].items()
                                   if json.loads(json.dumps(planner[k])) != old_value}
                if planner_changes or tiles != previous["tile"] or any(
                    row[k] != previous[k] for k in ("iterations", "fock_builds", "grid_points")
                ):
                    raise ValueError(f"D10 selections, grid or work differ: "
                                     f"{json.dumps(planner_changes)[:2400]} {tiles} {endpoint}")

                factors, erf_response = trace_factors(path)
                d10_rows = [owner["naux"] for owner in previous["planner"]["metric"]]
                ranks = [owner["rank"] for owner in planner["metric"]]
                actual_rows = [factor["stored_rows"] for factor in factors]
                expected_rows = [ranks[0], ranks[1]] if fitted else [ranks[0]]
                if actual_rows != expected_rows:
                    raise ValueError(f"#3579 stored rows {actual_rows} vs {expected_rows}")
                committed = observed["execution"]["owners"]
                for radial, factor in zip(committed, factors, strict=True):
                    if committed[radial]["stored_factor_bytes"] != factor["factor_bytes"]:
                        raise ValueError("committed value bytes and materialization trace differ")

                base, base_path = incumbent.run(case, level, tag, {}, trace=True)
                base_endpoint = stack.split.pair_record(base, oracle, caps, case["role"])
                stack.assert_work(base, row)
                base_view = stack.split.ps1.engagement(base_path, base, case["role"])
                base_factors, base_erf_response = trace_factors(base_path)
                base_request = [o["value_storage"] for o in base_view["owners"]]
                if (base_request != [0, 0] or len(base_factors) != len(expected_rows)
                        or any(m["packed_pairs"] or m["stored_rows"] != m["naux"] for m in base_factors)
                        or bool(base_view["refusals"]) == fitted):
                    raise ValueError(f"master Automatic deviated from the resident-dense prediction: "
                                     f"{base_request} {base_factors} {base_view['refusals']}")
                delta = stack.compare(row, base)
                if any(delta[k] > cap for k, cap in caps.items()):
                    raise ValueError(f"master and combined endpoints differ beyond the caps: {delta}")

                rows.append(dict(
                    case, level=level, endpoint=endpoint, master_endpoint=base_endpoint,
                    caps=caps, delta_to_master=delta, tiles=tiles, planner=planner, factors=factors,
                    force_erf=erf_response, master_force_erf=base_erf_response,
                    master_factors=base_factors, master_requested_storage=base_request,
                    master_tiles=d9.observed_tiles(base, base_path),
                    master_force_route=base_view["force_routes"], d10_logical_rows=d10_rows,
                    d10_materialized_rows=d10_rows if fitted else d10_rows[:1],
                    stored_rows=actual_rows, retained_ranks=ranks,
                    differences_from_d10=({"erf_rows": [d10_rows[1], actual_rows[1]],
                                           "reason": "#3579 retained-mode value compression"}
                                          if fitted else {}),
                    force_kernel_evidence={"metric_derivative_shell_panels": [
                        item["metric_derivative_shell_panels"] for item in erf_response
                    ], "screening_shell_enabled": [
                        item["screening_shell_enabled"] for item in erf_response
                    ], "screening_shell_tasks_skipped": [
                        item["screening_shell_tasks_skipped"] for item in erf_response
                    ]},
                    potential=binding, vxc_allowance=vxc_allowance,
                    peak_sampled_device_bytes=parsed["peak_sampled_device_bytes"],
                    trace_hashes=parsed["trace_hashes"], master_trace_hashes=base_view["trace_hashes"],
                ))
                print(f"PASS {tag} {case['id']} master {[f['stored_rows'] for f in base_factors]} "
                      f"D10 {d10_rows if fitted else d10_rows[:1]} combined {actual_rows}", flush=True)
            except (KeyError, ValueError, RuntimeError) as error:
                errors.append(dict(case, level=level, error=str(error)))
                print(f"FAIL {tag} {case['id']} {error}", flush=True)
            stack.write(campaign.root / "engagement.json", {"cases": rows, "errors": errors})
    if errors:
        raise ValueError(f"{len(errors)} rebased engagement controls failed")


def dense_negative(campaign):
    (case,) = [c for c in campaign.cases if c["id"].endswith("rxn5941:9")]
    level = 3
    oracle = campaign.oracle(case, level, "oracle")
    row, path = campaign.run(case, level, "dense", {"GENERATIVEQC_DF_VALUE_STORAGE": "dense"}, trace=True)
    endpoint = stack.split.pair_record(row, oracle, campaign.caps(level, "df"), "fitted")
    selection = readback.read_call(list(r1.records(path, "trace")), list(r1.records(path, "progress")),
                                   {"fock_builds": row["fock_builds"]}, "gqc-df")
    factors, responses = trace_factors(path)
    if (len(factors) != 2 or any(f["packed_pairs"] for f in factors)
        or len(responses) != 1 or responses[0]["response_spectral_executed_tile"] != 64
        or responses[0]["response_capacity_spectral_admitted"]
        or selection["engaged"]["b_capacity_sized_panel"]):
        raise ValueError(f"dense erf did not keep the 64-column incumbent panel: {responses}")
    stack.write(campaign.root / "dense-negative.json",
                dict(case, level=level, endpoint=endpoint, selection=selection, responses=responses))
    print(f"PASS dense negative {case['id']} L{level} panel 64", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("engagement", "dense"))
    parser.add_argument("project", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("revision")
    parser.add_argument("out", type=Path)
    parser.add_argument("--d10", type=Path)
    parser.add_argument("--master", type=Path)
    parser.add_argument("--master-revision")
    args = parser.parse_args()
    campaign = stack.Campaign(args.project, args.config, args.out, args.revision)
    old.check_config(campaign)
    with campaign.commands:
        if args.mode == "dense":
            dense_negative(campaign)
        else:
            incumbent = stack.Campaign(
                args.project, args.master, args.out.with_name("master-controls"), args.master_revision,
            )
            old.check_config(incumbent)
            with incumbent.commands:
                engage(campaign, incumbent, args.d10)


if __name__ == "__main__":
    main()
