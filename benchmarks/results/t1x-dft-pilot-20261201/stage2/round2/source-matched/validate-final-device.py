"""Qualify the final source-matched Direct, declined, and untraced worker paths."""

from __future__ import annotations

from contextlib import ExitStack
from importlib import import_module
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_run import diagnostic_acceptance, diagnostic_counts
from ks_execution_readback import execution_observation


HERE = Path(__file__).resolve().parent
matched = import_module("source-matched")
old = matched.qualification.old
fixture = import_module("prepare-worker-fixture")
negative = import_module("negative-campaign")

RULES = ("full_range_packed_by_policy", "erf_packed_by_policy", "capacity_spectral_panel",
         "compact_xc_eligible", "compact_xc_force_matched", "compact_xc_descended")


def check_decline(selection):
    if not isinstance(selection, dict) or type(selection.get("compact_range_df_eligible")) is not bool:
        raise ValueError(f"missing native shared envelope decision: {selection}")
    if any(selection.get(key) is not False for key in RULES):
        raise ValueError(f"out-of-scope workload engaged a compact DF rule: {selection}")
    return "eligible_but_declined" if selection["compact_range_df_eligible"] else "outside_envelope"


def direct(project, builds, work):
    plan = matched.read(HERE / "declared-timing.json")
    work.mkdir()
    campaigns = matched.make_campaigns(project, builds, work, plan, ("M", "ACB"))
    master, candidate = (campaigns[name] for name in ("M", "ACB"))
    with ExitStack() as opened:
        for campaign in campaigns.values():
            opened.enter_context(campaign.commands)
        old.direct(master, candidate)
    previous = matched.read(HERE / "prior-direct.json.gz")
    expected = {(r["level"], r["id"]): r["selections"]["lr_recompute_regions"] for r in previous["cases"]}
    results = matched.read(candidate.root / "direct.json")
    if previous["errors"] or len(expected) != 4 or results["errors"] or len(results["cases"]) != 4:
        raise ValueError("the Direct endpoint check did not cover the four registered control-levels")
    for case in results["cases"]:
        level, sid = case["level"], case["id"]
        regions = expected[(level, sid)]
        if regions != case["selections"]["lr_recompute_regions"] or len(regions) != 1 or not all(
            "lr_geometry_rys_recompute" in name for name in regions
        ):
            raise ValueError(f"Direct geometry recomputation differed from the prior trace: {level} {sid}")
        tag = f"L{level}-{sid.rsplit(':', 1)[-1]}"
        row = matched.read(candidate.root / tag / "results.jsonl")
        selection = row.get("native_ks_execution")
        observation = execution_observation({"status": "returned", **row}, "gqc-direct", require_shared_gate=True)
        if (check_decline(selection) != "outside_envelope"
                or not observation["engaged"]["direct_geometry_rys"]
                or selection["geometry_rys_actions"] != sum(regions.values())
                or selection["gpu_replay_erf_actions"] or row.get("range_exchange_route") != "exact"):
            raise ValueError(f"Direct geometry-only completion did not survive the copy-out: {level} {sid}")
        case.update(native_ks_execution=selection, range_exchange_route=row["range_exchange_route"],
                    executed_geometry_rys=observation["engaged"]["direct_geometry_rys"])
    matched.dump(work / "direct.json", results)


def negative_child(project, out, encoded):
    value = negative.job(project, out, json.loads(encoded))
    matched.dump(out / "native.json", getattr(value.ks_diagnostic, "execution_selection", None))


def standard_command(config, cache, script, *args):
    return [sys.executable, "-I", "-B", str(HERE / "arm_exec.py"), str(config), "gqc", str(cache),
            str(script), *map(str, args)]


def execute(command, out):
    with (out.parent / "commands.jsonl").open("a") as log:
        print(json.dumps(command), file=log)
    with out.with_suffix(".log").open("x") as log:
        run = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    if run.returncode:
        raise RuntimeError(f"exit {run.returncode}, command {command!r}\n"
                           f"{out.with_suffix('.log').read_text()[-3000:]}")


def negatives(project, builds, work):
    prior = matched.read(HERE / "prior-negatives.json.gz")
    if prior["errors"]:
        raise ValueError("the synthetic negatives archive is incomplete")
    expected = {row["case"]: row["selection"] for row in prior["cases"]}
    rows, errors = [], []
    work.mkdir()
    for case in negative.CASES:
        name = case[0]
        selections = {}
        try:
            for arm in ("M", "ACB"):
                cfg = (builds / f"build-{arm}/config").read_text().strip()
                out = work / f"{name}-{arm}"
                execute(standard_command(cfg, out.with_suffix(".cache"), __file__,
                                         "negative-child", project, out, json.dumps(case)), out)
                selections[arm] = negative.selection(out)
            if selections["M"] != selections["ACB"] or selections["M"] != expected[name]:
                raise ValueError(f"synthetic {name} selected a different path: {selections}")
            native = matched.read(work / f"{name}-ACB/native.json")
            disposition = check_decline(native)
            if disposition != "outside_envelope":
                raise ValueError(f"synthetic {name} did not report the excluded envelope")
            rows.append(dict(case=name, eligibility=disposition, selection=selections["ACB"],
                             native_ks_execution=native))
            print(f"PASS synthetic {name}", flush=True)
        except (RuntimeError, ValueError) as error:
            errors.append(dict(case=name, error=str(error)))
            print(f"FAIL synthetic {name}: {error}", flush=True)
    matched.dump(work / "negatives.json", {"cases": rows, "errors": errors})
    if errors:
        raise ValueError(f"{len(errors)} synthetic negatives failed")


def worker_fixture(project, work):
    manifest = project / "prep-out/manifest-v3.json"
    gates = project / "work-wb97x-589b5c1/stream/gates-tune.json"
    checksums = {str(path.name): matched.digest(path) for path in (manifest, gates, HERE / "dft_stream.py")}
    if list(checksums.values()) != [fixture.MANIFEST_SHA, fixture.GATE_SHA, matched.WORKER_SHA]:
        raise ValueError(f"tune input checksums differ: {checksums}")
    stream = fixture.STREAM
    refused = f"t1x:{stream}:1941"
    ids = {"direct": list(fixture.IDS), "df": [*fixture.IDS[:2], refused, fixture.IDS[-1]]}
    plan = matched.read(HERE / "declared-timing.json")
    exact_controls = [case for case in plan["controls"] if case["role"] == "exact"]
    if ids["direct"] != plan["worker_ids"] or not any(case["id"] == refused for case in exact_controls):
        raise ValueError("unregistered worker controls")
    chosen = set(ids["direct"] + ids["df"])
    blocks = matched.read(manifest)["blocks"]
    (tune,) = [row for row in blocks["tune"] if row["stream"] == stream]
    for block in ("measure", "extension"):
        if any(row["stream"] == stream or any(item["id"] in chosen for item in row["samples"])
               for row in blocks[block]):
            raise ValueError(f"worker fixture overlaps the {block} manifest")
    registered = {row["id"]: row["coord_sha256"] for row in tune["samples"]}
    if not chosen <= registered.keys():
        raise ValueError("worker fixture contains unregistered or uncounted configurations")
    tune_routes = {}
    for level in (3, 5):
        sidecar = project / f"build-589b5c1/goal-round-1/routes-l{level}.jsonl"
        counted = [row for row in matched.rows(sidecar) if row["role"] == "production"]
        exact = [row["id"] for row in counted if row["route"] == "exact"]
        if set(row["id"] for row in counted) != {item["id"] for s in blocks["tune"] for item in s["samples"]}:
            raise ValueError("the tune route sidecar does not cover the counted tune block")
        if exact != [refused]:
            raise ValueError(f"unexpected registered exact route census at L{level}: {exact}")
        tune_routes[level] = {"counted": len(counted), "all_exact_ids": exact,
                              "sidecar_sha256": matched.digest(sidecar)}
    source = (project / "inputs/t1x-v3/geometries.json").read_text()
    match = re.search(re.escape(json.dumps(stream)) + r":\s*", source)
    if not match:
        raise ValueError("registered tune stream has no frozen inputs")
    entry, _ = json.JSONDecoder().raw_decode(source, match.end())
    if entry["symbols"] != tune["symbols"] or entry["units"] != "angstrom" or entry["warmup"] in chosen:
        raise ValueError("worker symbols, units or warm-up differ from the registered tune inputs")
    selected = {sid: entry["samples"][sid] for sid in sorted(chosen)}
    hashes = {sid: matched.sha256(b"".join(struct.pack("<3d", *xyz) for xyz in coords)).hexdigest()
              for sid, coords in selected.items()}
    if any(hashes[sid] != registered[sid] for sid in chosen):
        raise ValueError("a worker geometry differs from the tune manifest")
    work.mkdir()
    matched.dump(work / "membership.json", dict(stream=stream, ids=ids, refused=refused,
                 coordinate_sha256=hashes, checksums=checksums, tune_routes=tune_routes,
                 measure_and_extension_overlap=0))
    matched.dump(work / "geometries.json", {stream: dict(entry, samples=selected, warmup=None)})
    for jk, values in ids.items():
        (work / f"{jk}-ids.txt").write_text("\n".join(values) + "\n")
    return stream, ids, refused, gates


def worker(project, builds, work):
    stream, ids, refused, gates = worker_fixture(project, work)
    cfg = (builds / "build-ACB/config").read_text().strip()
    inputs = project / "inputs/basis"
    diagnostics, details = {}, {}
    for level in (3, 5):
        step = f"tune-l{level}"
        diagnostics[step] = {}
        for jk in ("direct", "df"):
            name = f"{jk}-l{level}"
            out = work / name
            execute(standard_command(cfg, out.with_suffix(".cache"), HERE / "dft_stream.py",
                                     "--engine", "gqc", "--method", "wb97x", "--jk", jk,
                                     "--grid-level", level, "--geometries", work / "geometries.json",
                                     "--stream", stream, "--ids", work / f"{jk}-ids.txt",
                                     "--orbital-basis", inputs / "bse-6-31g_st_-v1.json.xz",
                                     "--aux-basis", inputs / "bse-def2-universal-jkfit-v1.json.xz",
                                     "--gates", gates, "--out", out), out)
            records = matched.rows(out / "records.jsonl")
            summary = matched.read(out / "summary.json")
            if ([row["id"] for row in records] != ids[jk] or any(row["role"] != "production" for row in records)
                    or summary.get("warmup") or summary["gates"] != matched.read(gates)):
                raise ValueError(f"worker returned the wrong counted stream or gate at {name}")
            counts, unavailable = diagnostic_counts(records, jk)
            diagnostics[step][jk] = counts
            details[name] = dict(unavailable_execution_selections=unavailable, records=[
                {key: row.get(key) for key in ("id", "status", "range_exchange_route", "fock_builds",
                 "mixed_stage_fock_builds", "strict_stage_fock_builds", "post_scf_fock_builds",
                 "diagnostic_errors", "native_ks_execution")} for row in records
            ])
    passed, totals = diagnostic_acceptance(diagnostics)
    route_errors = []
    for name, detail in details.items():
        for row in detail["records"]:
            jk = name.split("-", 1)[0]
            exact = jk == "direct" or row["id"] == refused
            route = "exact" if exact else "fitted"
            selection = row["native_ks_execution"] or {}
            if row["range_exchange_route"] != route or (
                jk == "df" and selection.get("df_erf_response_refused") is not exact
            ):
                route_errors.append(dict(group=name, id=row["id"], expected=route,
                                         observed=row["range_exchange_route"], selection=selection))
    matched.dump(work / "gate-diagnostics.json", dict(diagnostics_pass=passed, totals=totals,
                 groups=diagnostics, route_errors=route_errors, details=details))
    if not passed or route_errors:
        raise ValueError(f"untraced diagnostics or route checks failed: {totals}; {route_errors}")


def main():
    stage, project, builds, work = sys.argv[1:5]
    if stage == "negative-child":
        negative_child(Path(project), Path(builds), work)
        return
    stages = {"direct": direct, "negatives": negatives, "worker": worker}
    stages[stage](Path(project), Path(builds), Path(work))


if __name__ == "__main__":
    main()
