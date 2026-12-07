"""Collect untimed, source-matched H100 selection and oracle evidence."""

from contextlib import ExitStack
from importlib import import_module
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
matched = import_module("source-matched")


def diis_journal(directory):
    completed = {}
    fields = {}
    for event in matched.r1.records(directory, "progress"):
        if event["name"] != "cuda_diis_work":
            continue
        if event["event"] == "VALUE":
            fields.setdefault(event["id"], {})[event["key"]] = event["value"]
        elif event["event"] == "END":
            completed[event["id"]] = event
    if not fields or set(fields) != set(completed):
        raise ValueError("incomplete DIIS work journal")
    observations = []
    for keys in fields.values():
        reported = keys["route"]
        ordered = reported in {"ordered-warp", "ordered-staged"}
        if ordered and keys["work_coverage"] != "observed":
            raise ValueError("native ordered DIIS work was not observed")
        staged = ordered and keys["nbf"] >= 32 and keys["history_capacity"] >= 2
        observations.append({**keys, "kernel_dispatch": "ordered-staged" if staged else reported})
    return observations


def inspect(arm, directory, row, role):
    selected = row["native_ks_execution"]
    tiles = matched.d9.observed_tiles(row, directory)
    force_copyout = selected["force_tile_points"]
    if selected["scf_tile_points"] != tiles[0] or (
        force_copyout != tiles[1] and (arm != "M2" or force_copyout is not None)
    ):
        raise ValueError("native tiles disagree with the executed trace")
    # Master predates C's force-tile copy-out. For this traced observation,
    # validate the rest of its host receipt against the measured force tile.
    # Keep the original copy-out separate; there is no substitution on C2.
    observed_selection = {**selected, "force_tile_points": tiles[1]}
    output = matched.execution_observation(
        {**row, "status": "returned", "native_ks_execution": observed_selection},
        "gqc-df", require_shared_gate=True,
    )
    observations = matched.r1.xc_census(directory)
    if len(observations) != row["fock_builds"]:
        raise ValueError("incomplete resident AO readback per physical Fock build")
    if len({entry["xc_resident_ao_bytes"] for entry in observations}) != 1:
        raise ValueError("resident AO storage changed between physical Fock builds")
    resident = observations[0]["xc_resident_ao_bytes"]
    fitted = role == "fitted"
    expected_compact = arm != "M2" and fitted
    for name in ("c_scf_tile_8192", "c_matched_force_tile_8192", "c_indexed_vxc"):
        if output["engaged"][name] != expected_compact:
            raise ValueError(f"unexpected compact XC selection: {arm} {name}")
    if fitted == output["engaged"]["df_exact_erf_fallback"]:
        raise ValueError("the published exact-erf fallback disagrees with the selected route")
    panel, spectral = None, None
    if fitted:
        trace = list(matched.r1.records(directory, "trace"))
        panel = matched.raw_spectral_panel_width(trace)
        (erf,) = [event for event in trace if event["operation"] == "force_response"
                  and event["counters"].get("response_long_range_operator")]
        spectral = {"nbf": erf["nbf"], "naux": erf["naux"],
                    "headroom_bytes": erf["counters"]["response_available_device_headroom_bytes"],
                    "shell_shrink": erf["counters"].get("screening_shell_tile_reduced", 0),
                    "ledger_retries": erf["counters"].get("response_ledger_panel_replans", 0),
                    "allocation_retries": erf["counters"].get("response_allocation_panel_retries", 0)}
        if selected["erf_force_panel"] not in (None, panel):
            raise ValueError("native panel disagrees with the raw panel trace")
    indexed = selected["indexed_xc_builds"]
    bindings = matched.qualification.old.bindings(directory)
    joint = bindings[-1] if bindings else None
    if arm != "M2" and (not joint or joint["matrix_bytes"] + joint["provider_allowance_bytes"]
                        > joint["budget_bytes"]):
        raise ValueError("the indexed potential and its matrix exceed the recorded quote")
    return {
        "resident_ao": {"engaged": resident != 0, "bytes": resident,
                        "route": "resident-four-jet" if resident else "per-build-ao"},
        "df_erf_route": row["route"], "diis": diis_journal(directory), "scf_tile": tiles[0],
        "force_tile": tiles[1], "force_tile_copyout": force_copyout,
        "native_ks_execution": selected, "erf_panel": panel, "erf_spectral": spectral,
        "indexed_vxc_builds": indexed, "potential_quote": joint,
        "xc_provider": "indexed-symmetric-cross-gemm" if indexed else "symmetric-cross-generated",
        "physical_fock_builds": row["fock_builds"], "selection": output,
        "iterations": row["iterations"], "grid_points": row["grid_points"],
    }


def main():
    project, builds, out, plan_path = map(Path, sys.argv[1:])
    plan = matched.read(plan_path)
    names = tuple(plan["arms"])
    if names not in {("M2", "C2"), ("M2", "C2", "CB2")}:
        raise ValueError("qualification arms are not a declared source-matched stack")
    out.mkdir()
    campaigns = matched.make_campaigns(project, builds, out, plan, names)
    reference = campaigns["C2"]
    oracles = []
    with (out / "qualification.jsonl").open("x", buffering=1) as sink, ExitStack() as contexts:
        for campaign in campaigns.values():
            contexts.enter_context(campaign.commands)
        for level in matched.stack.LEVELS:
            for index, case in enumerate(plan["controls"]):
                label = f"L{level}-{index:02d}"
                oracle = reference.oracle(case, level, label + "-oracle")
                item = {**case, "level": level, "arms": {}}
                oracles.append({"level": level, "id": case["id"], "record": oracle})
                incumbent = None
                for arm, campaign in campaigns.items():
                    record, directory = campaign.run(case, level, label, {}, trace=True)
                    caps = campaign.caps(level, "df")
                    endpoint = matched.stack.split.pair_record(record, oracle, caps, case["role"])
                    if incumbent is None:
                        incumbent = record
                    else:
                        matched.stack.assert_work(incumbent, record)
                        delta = matched.stack.compare(record, incumbent)
                        if any(delta[k] > cap for k, cap in caps.items()):
                            raise ValueError(f"{label} {arm} differs from M2 beyond the caps: {delta}")
                    item["arms"][arm] = {**inspect(arm, directory, record, case["role"]),
                                          "oracle": endpoint}
                sink.write(json.dumps(item, allow_nan=False) + "\n")
                print(f"PASS {label} {case['id']} {' '.join(names)}", flush=True)
    matched.dump(out / "oracles.json", oracles)


if __name__ == "__main__":
    main()
