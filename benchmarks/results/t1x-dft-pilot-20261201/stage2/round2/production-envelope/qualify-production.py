"""Compare the no-switch production build with D10 and incumbent Direct."""

from __future__ import annotations

import argparse
import gzip
import importlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
r1 = importlib.import_module("resident-ao-campaign")
d9, stack = r1.d9, r1.stack


def bindings(path):
    groups = {}
    for event in r1.records(path, "progress"):
        if event["name"] == "cuda_xc_potential_binding" and event["event"] == "VALUE":
            groups.setdefault(event["id"], {})[event["key"]] = event["value"]
    return list(groups.values())


def observe_potential(path, nbuilds):
    census = r1.xc_census(path)
    if len(census) != nbuilds:
        raise ValueError(f"{len(census)} XC observations for {nbuilds} physical Fock builds")
    allowances = {row["xc_potential_provider_allowance"] or 0 for row in census}
    if len(allowances) != 1:
        raise ValueError("potential provider changed during SCF")
    (allowance,) = allowances
    candidates = bindings(path)
    if not candidates:
        raise ValueError("point/potential binding was not recorded")
    prepared = candidates[-1]
    if (prepared["provider_allowance_bytes"] != allowance or
            prepared["matrix_bytes"] + allowance > prepared["budget_bytes"] or
            prepared["budget_bytes"] > 128 << 20):
        raise ValueError(f"potential exceeds the preparation quote: {prepared}")
    if any(row["xc_resident_ao_bytes"] for row in census):
        raise ValueError("the production DF build selected resident AO")
    return prepared, [row["xc_potential_provider_allowance"] for row in census]


def check_config(campaign):
    cfg = stack.read(campaign.config)
    for env in (cfg["environment"], cfg["arm_environment"]["gqc"]):
        bad = sorted(k for k in env if k.startswith("GENERATIVEQC_DIAG_") or
                     k == "GENERATIVEQC_DF_VALUE_STORAGE")
        if bad:
            raise ValueError(f"qualification requires Automatic with no diagnostic controls: {bad}")


def engagement(campaign, d10_archive):
    with gzip.open(d10_archive, "rt") as f:
        d10 = {(row["level"], row["id"]): row for row in json.load(f)}
    expected_ids = {(level, case["id"]) for level in stack.LEVELS for case in campaign.cases}
    if set(d10) != expected_ids:
        raise ValueError("D10 archive does not match the registered controls")
    rows, errors = [], []
    for level in stack.LEVELS:
        for index, case in enumerate(campaign.cases):
            tag = f"L{level}-{index:02d}"
            try:
                oracle = campaign.oracle(case, level, f"{tag}-oracle")
                row, path = campaign.run(case, level, tag, {}, trace=True)
                endpoint = stack.split.pair_record(row, oracle, campaign.caps(level, "df"), case["role"])
                # The existing parser uses the expected storage to check the
                # trace. This copy never reaches the worker environment.
                parsed = stack.evidence(path, {**row, "switches": stack.BOTH}, case["role"])
                planner = d9.signature(parsed)
                tiles = list(d9.observed_tiles(row, path))
                binding, observed_per_build = observe_potential(path, row["fock_builds"])
                fitted = case["role"] == "fitted"
                if (binding["algorithm"] == "indexed-symmetric-cross-gemm") != fitted or (
                    not binding["point_launcher_bound"] or binding["point_batch_launcher_bound"]
                    or not binding.get("automatic_point_program")
                ):
                    raise ValueError(f"unexpected potential or point binding: {binding}")
                previous = d10[(level, case["id"])]
                deltas = {
                    key: (row[key], previous[key])
                    for key in ("grid_points", "iterations", "fock_builds")
                    if row[key] != previous[key]
                }
                if deltas:
                    raise ValueError(f"physical work differs from D10: {deltas}")
                changed = {k: (old, planner[k]) for k, old in previous["planner"].items()
                           if json.loads(json.dumps(planner[k])) != old}
                if parsed["issues"] or changed or tiles != previous["tile"]:
                    raise ValueError(f"D10 selections differ: {parsed['issues']}; "
                                     f"{json.dumps(changed)[:2400]}; tile {tiles} vs {previous['tile']}")
                rows.append(dict(case, level=level, endpoint=endpoint, grid_points=row["grid_points"],
                                 planner=planner, tile=tiles, potential=binding,
                                 vxc_allowance_per_physical_build=observed_per_build,
                                 peak_sampled_device_bytes=parsed["peak_sampled_device_bytes"],
                                 group_quote=[e for e in r1.records(path, "progress")
                                              if e["name"] == "ks_packed_owner_group"],
                                 trace_hashes=parsed["trace_hashes"]))
                print(f"PASS {tag} {case['id']}", flush=True)
            except (ValueError, RuntimeError) as error:
                errors.append({"level": level, "id": case["id"], "error": str(error)})
                print(f"FAIL {tag} {error}", flush=True)
            stack.write(campaign.root / "engagement.json", {"cases": rows, "errors": errors})
    if errors:
        raise ValueError(f"{len(errors)} production engagement controls failed")


def direct_selection(row, path):
    census = r1.xc_census(path)
    trace = list(r1.records(path, "trace"))
    progress = list(r1.records(path, "progress"))
    values = {}
    for event in trace:
        if event["operation"] != "cuda_lr_eri_action":
            continue
        kinds = tuple(sorted({r["name"].split("/", 1)[0] for r in event["regions"]}))
        values["/".join(kinds)] = values.get("/".join(kinds), 0) + 1
    if (not values or any("replay" in key for key in values) or
        any(e["name"] in ("ks_packed_owner_group", "metric_factorization") for e in progress) or
        any(e["counters"].get("response_spectral_executed_tile") for e in trace)):
        raise ValueError("ordinary Direct entered a DF optimization or replay")
    return {
        "tile": list(d9.observed_tiles(row, path)),
        "grid_points": row["grid_points"],
        "xc_providers": [[r["xc_potential_provider_allowance"], r["xc_density_provider_allowance"],
                          r["xc_point_batch_tiles"], r["xc_resident_ao_bytes"]] for r in census],
        "lr_recompute_regions": values,
        "force_operations": sorted({e["operation"] for e in trace if "force" in e["operation"]}),
    }


def direct(master, candidate):
    cases = [c for c in candidate.cases if c["id"].endswith(("rxn5941:9", "rxn5941:1941"))]
    if len(cases) != 2:
        raise ValueError("expected two registered Direct controls")
    rows, errors = [], []
    for level in stack.LEVELS:
        for case in cases:
            tag = f"L{level}-{case['id'].rsplit(':', 1)[-1]}"
            try:
                oracle = candidate.oracle(case, level, f"{tag}-oracle", direct=True)
                before, bp = master.run(case, level, tag, {}, mode="gqc-direct", trace=True)
                after, ap = candidate.run(case, level, tag, {}, mode="gqc-direct", trace=True)
                stack.assert_work(before, after)
                caps = candidate.caps(level, "direct")
                baseref = stack.split.pair_record(before, oracle, caps, before["route"])
                canref = stack.split.pair_record(after, oracle, caps, before["route"])
                delta = stack.compare(after, before)
                sa, sb = direct_selection(before, bp), direct_selection(after, ap)
                if sa != sb or any(delta[k] > cap for k, cap in caps.items()):
                    raise ValueError(f"Direct selection or agreement changed: {sa} vs {sb}; {delta}")
                rows.append(dict(case, level=level, baseline=baseref, candidate=canref,
                                 comparison=delta, selections=sb,
                                 master_point_binding=bindings(bp), candidate_point_binding=bindings(ap)))
                print(f"PASS Direct {tag} {case['id']}", flush=True)
            except (ValueError, RuntimeError) as error:
                errors.append({"level": level, "id": case["id"], "error": str(error)})
                print(f"FAIL Direct {tag} {error}", flush=True)
            stack.write(candidate.root / "direct.json", {"cases": rows, "errors": errors})
    if errors:
        raise ValueError(f"{len(errors)} production Direct controls failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("engagement", "direct"))
    parser.add_argument("project", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("revision")
    parser.add_argument("out", type=Path)
    parser.add_argument("--d10", type=Path)
    parser.add_argument("--master", type=Path)
    parser.add_argument("--master-revision")
    args = parser.parse_args()
    candidate = stack.Campaign(args.project, args.config, args.out, args.revision)
    check_config(candidate)
    with candidate.commands:
        if args.mode == "engagement":
            engagement(candidate, args.d10)
        else:
            incumbent = stack.Campaign(
                args.project, args.master, args.out.with_name("direct-master"), args.master_revision,
            )
            check_config(incumbent)
            with incumbent.commands:
                direct(incumbent, candidate)


if __name__ == "__main__":
    main()
