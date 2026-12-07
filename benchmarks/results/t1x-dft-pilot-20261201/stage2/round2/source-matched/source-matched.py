"""Qualify and run the declared source-matched H100 comparisons."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import gzip
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from statistics import median
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

qualification = import_module("qualify-retained")
stack, d9, r1 = qualification.stack, qualification.d9, qualification.r1
from ks_execution_readback import execution_observation

WORKER_SHA = "75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2"


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def make_campaigns(project, build_root, work, plan, names):
    if digest(HERE / "dft_stream.py") != WORKER_SHA or plan["worker_sha256"] != WORKER_SHA:
        raise ValueError("the registered worker hash changed")
    if digest(HERE / "registered-cohort.json") != plan["cohort_sha256"]:
        raise ValueError("the declared cohort changed")
    builds = {}
    for label in names:
        receipt = build_root / f"build-{label}"
        if (receipt / "exit").read_text().strip() != "0":
            raise ValueError(f"the {label} build is incomplete")
        revision = plan["arms"][label]["revision"]
        tree = plan["arms"][label]["tree"]
        lock = read(receipt / "source.json")
        native = read(receipt / "snapshot-native-readback.json")
        if (lock["revision"], lock["tree"]) != (revision, tree) or native["revision"] != revision:
            raise ValueError(f"the {label} snapshot differs from the declaration")
        config = Path((receipt / "config").read_text().strip())
        builds[label] = stack.Campaign(project, config, work / label, revision)
        qualification.old.check_config(builds[label])
        environment = read(config)
        for fields in (environment["environment"], environment["arm_environment"]["gqc"]):
            if any("TRACE" in key or key.startswith("S2R2_") for key in fields):
                raise ValueError(f"instrumented configuration for {label}")
        if builds[label].cases != plan["controls"]:
            raise ValueError(f"ordered controls differ for {label}")
    return builds


def raw_spectral_panel_width(trace):
    """Read the full-pair raw tiles shared by the incumbent and capacity paths."""
    (response,) = [row for row in trace if row["operation"] == "force_response"
                   and row["counters"].get("response_long_range_operator")]
    if not response["valid"] or response["dropped_tiles"]:
        raise ValueError("incomplete fitted erf response trace")
    nbf, naux = response["nbf"], response["naux"]
    pairs = nbf * (nbf + 1) // 2
    tiles = sorted(
        (tile for tile in response["tiles"] if tile["pair_begin"] == 0 and tile["pair_count"] == pairs
         and tile["derivative_coordinate"] == -1 and not tile["transformed"]),
        key=lambda tile: tile["auxiliary_begin"],
    )
    if not tiles or len(tiles) != response["counters"].get("response_spectral_packed_raw_panels"):
        raise ValueError("cannot verify the spectral raw panel coverage")
    width = tiles[0]["auxiliary_count"]
    if width <= 0 or any(
        tile["auxiliary_begin"] != start or tile["auxiliary_count"] != min(width, naux - start)
        or tile["productions"] != 1
        for tile, start in zip(tiles, range(0, naux, width), strict=True)
    ):
        raise ValueError("the spectral raw panel census was not contiguous")
    return width


def inspect(row, directory, endpoint, old, d10, arm):
    fitted = endpoint["route"] == "fitted"
    case = stack.evidence(directory, {**row, "switches": stack.BOTH}, endpoint["route"])
    planner = d9.signature(case)
    expected = dict(old["planner"])
    if fitted and arm == "AC":
        expected["spectral_tile"] = 0
    tiles = list(d9.observed_tiles(row, directory))
    binding, allowances = qualification.old.observe_potential(directory, row["fock_builds"])
    factors, responses = qualification.trace_factors(directory)
    trace = list(r1.records(directory, "trace"))
    decisions = qualification.readback.read_call(
        trace, list(r1.records(directory, "progress")),
        {"fock_builds": row["fock_builds"]}, "gqc-df",
    )
    panel = [r["response_spectral_executed_tile"] for r in responses]
    admit = [bool(r["response_capacity_spectral_admitted"]) for r in responses]
    prior_panel = [r["response_spectral_executed_tile"] for r in old["force_erf"]]
    prior_admit = [bool(r["response_capacity_spectral_admitted"]) for r in old["force_erf"]]
    executed_panel = raw_spectral_panel_width(trace) if fitted else None
    if fitted and arm == "AC":
        # These two counters belong to B. AC retains the native raw tile trace.
        if executed_panel != 64:
            raise ValueError("AC did not execute the incumbent 64-column erf panel")
        prior_panel = [0]
        prior_admit = [False]
    expected_flags = {
        "a_full_range_selected": True, "a_erf_selected": fitted,
        "b_capacity_sized_panel": fitted and arm == "ACB", "c_indexed_vxc": fitted,
        "c_scf_tile_8192": fitted, "c_matched_force_tile_8192": fitted,
        "c_descent_below_8192": False, "df_retained_exact_erf": not fitted,
    }
    if case["issues"] or json.loads(json.dumps(planner)) != expected:
        raise ValueError(f"planner changed on {arm}: {case['issues']} {planner}")
    if tiles != old["tiles"] or factors != old["factors"] or (panel, admit) != (prior_panel, prior_admit):
        raise ValueError(f"tiles, factors or force panel changed on {arm}: {tiles} {factors} {panel}")
    if any(binding[key] != old["potential"][key] for key in (
        "algorithm", "tile_points", "point_launcher_bound", "point_batch_launcher_bound",
        "automatic_point_program",
    )):
        raise ValueError(f"XC provider or point binding changed on {arm}: {binding}")
    if any(decisions["engaged"][key] != value for key, value in expected_flags.items()):
        raise ValueError(f"route or selection changed on {arm}: {decisions['engaged']}")
    if any(row[key] != d10[key] for key in ("iterations", "fock_builds", "grid_points")):
        raise ValueError(f"grid or physical work changed on {arm}")
    if fitted and arm == "ACB" and panel != [executed_panel]:
        raise ValueError("the published B panel and the executed raw tile differ")
    return dict(endpoint=endpoint, planner=planner, tiles=tiles, factors=factors, force_erf=responses,
                executed_erf_panel=executed_panel,
                binding=binding, allowances=allowances, decisions=decisions,
                peak_sampled_device_bytes=case["peak_sampled_device_bytes"],
                trace_hashes=case["trace_hashes"])


def qualify(campaigns, work, plan):
    prior = HERE / "prior-engagement.json.gz"
    if digest(prior) != plan["prior_qualification_sha256"]:
        raise ValueError("the archived Addendum 12 comparisons changed")
    archive = read(prior)
    if archive["errors"]:
        raise ValueError("the Addendum 12 qualification is not complete")
    archived = {(r["level"], r["id"]): r for r in archive["cases"]}
    d10 = {(r["level"], r["id"]): r for r in read(HERE / "d10-qualification.json.gz")}
    controls = plan["controls"]
    expected = {(level, case["id"]) for level in stack.LEVELS for case in controls}
    if archived.keys() != d10.keys() or archived.keys() != expected:
        raise ValueError("qualification archives differ from the registered controls")
    results, references = [], []
    for level in stack.LEVELS:
        for i, case in enumerate(controls):
            label = f"L{level}-{i:02d}"
            key = (level, case["id"])
            oracle = campaigns["AC"].oracle(case, level, label + "-oracle")
            references.append({"level": level, "id": case["id"], "record": oracle})
            entry = {"level": level, **case, "arms": {}}
            for name, campaign in campaigns.items():
                row, directory = campaign.run(case, level, label, {}, trace=True)
                endpoint = stack.split.pair_record(row, oracle, campaign.caps(level, "df"), case["role"])
                entry["arms"][name] = inspect(row, directory, endpoint, archived[key], d10[key], name)
            results.append(entry)
            print(f"PASS {label} {case['id']} AC ACB", flush=True)
    dump(work / "oracles.json", references)
    dump(work / "qualification.json", results)


def changes(rounds, pair):
    incumbent, candidate = pair
    return [r["records"][incumbent]["timing"]["seconds"] -
            r["records"][candidate]["timing"]["seconds"] for r in rounds]


def repeat_complete(rounds, pairs, minimum):
    if len(rounds) < minimum:
        return False
    for pair in pairs:
        samples = changes(rounds, pair)
        if not max(samples) - min(samples) < abs(median(samples)):
            return False
    return True


def run_order(labels, offset):
    return labels[offset % len(labels):] + labels[:offset % len(labels)]


def observe_plain(row, reference, caps, role, arm):
    record = stack.split.pair_record(row, reference, caps, role)
    if arm != "M" and (row.get("native_ks_execution") or {}).get("compact_range_df_eligible") is not True:
        raise ValueError(f"{arm} omitted native compact-workload eligibility")
    return {**row, "oracle_delta": record["delta"]}


def timing(campaigns, work, plan, qualified):
    prior = read(qualified / "qualification.json")
    ref_rows = read(qualified / "oracles.json")
    oracles = {(r["level"], r["id"]): r["record"] for r in ref_rows}
    expected = {(level, case["id"]) for level in stack.LEVELS for case in plan["controls"]}
    if (set(oracles) != expected or {(r["level"], r["id"]) for r in prior} != expected
            or any(set(r["arms"]) != {"AC", "ACB"} for r in prior)):
        raise ValueError("AC and ACB have not passed the declared 42-control qualification")
    with (work / "paired-records.jsonl").open("x", buffering=1) as result:
        for level in stack.LEVELS:
            caps = campaigns["M"].caps(level, "df")
            role_offsets = Counter()
            for index, case in enumerate(plan["controls"]):
                role = case["role"]
                offset = role_offsets[role]
                role_offsets[role] += 1
                groups = plan["repeat_rule"][role]
                labels, pairs = groups["arms"], groups["adaptive_pairs"]
                comparisons = [*pairs, ["M", "AC"]] if role == "fitted" else pairs
                oracle = oracles[level, case["id"]]
                rounds = []
                for repeat in range(groups["maximum"]):
                    order = run_order(labels, offset + repeat)
                    raw = {}
                    for arm in order:
                        label = f"L{level}-{index:02d}-r{repeat}-{arm}"
                        row, _ = campaigns[arm].run(case, level, label, {})
                        raw[arm] = observe_plain(row, oracle, caps, role, arm)
                    for incumbent, candidate in comparisons:
                        before, after = raw[incumbent], raw[candidate]
                        stack.assert_work(before, after)
                        if any(before[key] != after[key] for key in ("grid_points", "executed_backend")):
                            raise ValueError(f"{case['id']} L{level}: grid size or backend changed")
                        delta = stack.compare(after, before)
                        if any(delta[key] > cap for key, cap in caps.items()):
                            raise ValueError(f"{case['id']} L{level}: paired difference exceeds caps {delta}")
                    rounds.append({"n": repeat, "order": order, "records": raw})
                    if repeat_complete(rounds, pairs, groups["minimum"]):
                        break
                result.write(json.dumps({"level": level, **case, "rounds": rounds}, allow_nan=False) + "\n")
                print(f"PASS L{level}-{index:02d} {case['id']} {len(rounds)} rounds", flush=True)


def check_worker(work, build_root, plan):
    archive = read(HERE / "worker-expected.json")
    summaries = []
    for arm in ("AC", "ACB"):
        snapshot = read(build_root / f"build-{arm}" / "snapshot-native-readback.json")
        for level in stack.LEVELS:
            outcome = work / f"{arm}-l{level}"
            records = rows(outcome / "records.jsonl")
            summary = read(outcome / "summary.json")
            if summary["script_sha256"] != WORKER_SHA or summary["library_sha256"] != snapshot["sha256"]:
                raise ValueError("worker smoke used a different script or library")
            if [row["id"] for row in records] != plan["worker_ids"]:
                raise ValueError("worker smoke changed its declared inventory")
            for row, old in zip(records, archive[str(level)], strict=True):
                counts = execution_observation(row, "gqc-df", require_shared_gate=True)
                flags = counts["engaged"]
                expected = dict(old["engaged"], b_capacity_sized_panel=(arm == "ACB"))
                if (not row["passed"] or row.get("diagnostic_errors")
                        or not counts["shared_gate_eligible"]
                        or row["fock_builds"] != old["fock_builds"]
                        or any(flags[key] != value for key, value in expected.items())):
                    raise ValueError(f"{arm} L{level} {row['id']}: worker selections changed")
                panel = row["native_ks_execution"]["erf_force_panel"]
                if panel != (512 if arm == "ACB" else None):
                    raise ValueError(f"{arm} L{level}: unexpected published panel {panel}")
                summaries.append(dict(arm=arm, level=level, id=row["id"], native=row["native_ks_execution"],
                                      counts=counts, fock_builds=row["fock_builds"]))
    dump(work / "worker-readback.json", summaries)


def main():
    stage, project, build_root, work, declaration, *extra = sys.argv[1:]
    project, build_root, work, declaration = map(Path, (project, build_root, work, declaration))
    plan = read(declaration)
    if stage == "worker":
        check_worker(work, build_root, plan)
        return
    work.mkdir()
    if stage not in {"qualification", "timing"}:
        raise ValueError(f"unknown stage {stage}")
    labels = ("AC", "ACB") if stage == "qualification" else ("M", "A", "AC", "ACB")
    campaigns = make_campaigns(project, build_root, work, plan, labels)
    with ExitStack() as contexts:
        for campaign in campaigns.values():
            contexts.enter_context(campaign.commands)
        if stage == "qualification":
            qualify(campaigns, work, plan)
        else:
            (qualified,) = map(Path, extra)
            timing(campaigns, work, plan, qualified)


if __name__ == "__main__":
    main()
