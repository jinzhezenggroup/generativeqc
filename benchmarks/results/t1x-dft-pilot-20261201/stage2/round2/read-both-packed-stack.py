"""Check the stack receipts against archived results and reduce untimed traces."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import tarfile


def load(data):
    return json.loads(data.read_bytes())


def unpack_json(archive, keep):
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            name = member.name.removeprefix("./")
            if member.isfile() and keep(name):
                with source.extractfile(member) as stream:
                    yield name, stream.read()


def endpoint_difference(a, b):
    return {
        "energy_abs": abs(a["energy"] - b["energy"]),
        "force_component_abs": max(abs(x - y)
            for af, bf in zip(a["forces"], b["forces"], strict=True)
            for x, y in zip(af, bf, strict=True)),
    }


def engagement(archive):
    variants = {
        "f5b": "diagnostic_device_group_points",
        "f5c_core": "diagnostic_core_guess_deferred",
        "f5c_integrals": "diagnostic_one_electron_reused",
    }
    rows, traces, results, events = [], {}, {}, {}
    for name, content in unpack_json(
        archive,
        lambda name: name.endswith(("-engagement.json", "/results.jsonl"))
        or name.endswith("-all-on.json")
        or "/progress-" in name,
    ):
        if name.endswith(("-engagement.json", "-all-on.json")):
            rows.append(json.loads(content))
        elif name.endswith("/results.jsonl"):
            results[name.split("/")[0]] = json.loads(content)
        else:
            label = name.split("/")[0]
            traces[label] = Counter()
            for line in content.splitlines():
                event = json.loads(line)
                key = event.get("key")
                if key in variants.values() and type(event["value"]) is int:
                    traces[label][key] += event["value"]
    for label, result in sorted(results.items()):
        if not result.get("forces"):
            continue
        for arm, marker in variants.items():
            if not label.endswith("-" + arm):
                continue
            base_label = label.removesuffix(arm) + ("base" if label.startswith("direct") else "both")
            base = results[base_label]
            events[label] = {
                "id": result["id"], "level": result["level"], "switch": arm,
                "marker": traces[label][marker],
                "energy_bit_equal": base["energy"].hex() == result["energy"].hex(),
                "force_bit_equal": json.dumps(base["forces"]) == json.dumps(result["forces"]),
                "scf_history_bit_equal": json.dumps(base["ks_history"], sort_keys=True)
                == json.dumps(result["ks_history"], sort_keys=True),
                "delta": endpoint_difference(result, base),
            }
    return dict(cases=rows, f5_bit_identity=events)


def profile(archive):
    rows, outcome = {}, []
    for name, content in unpack_json(archive, lambda name: name.endswith(".jsonl") and "/" in name):
        case, filename = name.split("/")
        if filename.startswith(("trace-", "progress-")) or filename == "results.jsonl":
            rows.setdefault(case, {})[filename.split("-", 1)[0]] = [
                json.loads(line) for line in content.splitlines()
            ]
    for label, sources in sorted(rows.items()):
        operations = sorted(sources["trace"], key=lambda op: op["id"])
        if any(not op["valid"] or op["dropped_regions"] for op in operations):
            raise ValueError(f"incomplete CUDA trace for {label}")
        (row,) = sources["results.jsonl"]
        outer = [i for i, op in enumerate(operations) if op["operation"] == "ks_iteration"]
        if len(outer) != row["fock_builds"]:
            raise ValueError(f"trace and physical Fock builds disagree: {label}")
        (force,) = [op for op in operations if op["operation"] == "stationary_force"]
        (prepare,) = [event for event in sources["progress"]
                      if event["event"] == "END" and event["name"] == "batch_prepare"]
        cycles = []
        for position, begin in enumerate(outer):
            end = outer[position + 1] if position + 1 < len(outer) else operations.index(force)
            op = operations[begin]
            group = operations[begin + 1:end]
            exchanges = [event for event in group if event["operation"] in {"ri_k", "ri_k_occupied"}]
            coulomb = [event for event in group if event["operation"] == "ri_j"]
            if len(exchanges) != 2 or len(coulomb) != 1:
                raise ValueError(f"cannot attribute both radial actions in {label}, build {position + 1}")
            (jk,) = [region for region in op["regions"] if region["name"] == "ks_jk"]
            (xc,) = [region for region in op["regions"] if region["name"] == "ks_xc"]
            cycles.append(dict(
                build=op["counters"]["fock_build"], wall_ms=op["host_completion_ms"],
                full_j_ms=coulomb[0]["host_completion_ms"], full_k_ms=exchanges[0]["host_completion_ms"],
                erf_k_ms=exchanges[1]["host_completion_ms"],
                combined_jk_ms=jk["host_ms"], xc_ms=xc["host_ms"],
            ))
        response = [op for op in operations if op["operation"] == "force_response"]
        force_groups = {
            role: sum(op["host_completion_ms"] for op in response
                      if bool(op["counters"]["response_long_range_operator"]) == (role == "erf"))
            for role in ("full", "erf")
        }
        scf = sum(op["host_completion_ms"] for op in operations
                  if op["operation"] in {"ks_iteration", "ks_begin", "ks_finish"})
        endpoint = row["timing"]["seconds"] * 1000
        force_wall = force["host_completion_ms"]
        outcome.append(dict(
            id=row["id"], level=row["level"], n_grid=row["grid_points"], iterations=row["iterations"],
            physical_fock_builds=row["fock_builds"], endpoint_ms=endpoint,
            preparation_ms=prepare["elapsed_ms"], scf_outer_ms=scf,
            force_outer_ms=force_wall, force_full_response_ms=force_groups["full"],
            force_erf_response_ms=force_groups["erf"],
            force_other_ms=force_wall - sum(force_groups.values()),
            residual_ms=endpoint - prepare["elapsed_ms"] - scf - force_wall,
            builds=cycles, mean_build_ms={
                name: sum(item[name] for item in cycles) / len(cycles) for name in cycles[0]
                if name != "build"
            },
        ))
    if [row["level"] for row in outcome] != [3, 5]:
        raise ValueError("expected one L3 and one L5 packed profile")
    return outcome


def paired(archive, reduced):
    data = dict(unpack_json(archive, lambda name: name in {"summary.json", "commands.jsonl", "comparisons.json"}
                            or name.endswith("/results.jsonl")))
    if json.loads(data["summary.json"]) != reduced:
        raise ValueError("derived and archived pair summaries differ")
    commands = [json.loads(line) for line in data["commands.jsonl"].splitlines()]
    starts = {row["name"]: row for row in commands if "command" in row}
    exits = {row["name"]: row["exit"] for row in commands if "exit" in row}
    comparisons = json.loads(data["comparisons.json"])
    hashes = {entry["config_sha256"] for entry in starts.values()}
    if len(hashes) != 1 or len(commands) != 2 * len(starts) or starts.keys() != exits.keys() or any(exits.values()):
        raise ValueError("invalid command journal")
    raw = {name.removesuffix("/results.jsonl"): json.loads(payload)
           for name, payload in data.items() if name.endswith("/results.jsonl")}
    same_settings, repeat_mismatches = {}, Counter()
    max_repeat_delta = {"energy_abs": 0.0, "force_component_abs": 0.0}
    for name, row in raw.items():
        if name.endswith("-oracle"):
            continue
        key = (row["level"], row["id"], json.dumps(starts[name]["switches"], sort_keys=True))
        if key in same_settings:
            before = same_settings[key]
            delta = endpoint_difference(row, before)
            for metric in max_repeat_delta:
                max_repeat_delta[metric] = max(max_repeat_delta[metric], delta[metric])
            for field in ("energy", "forces", "ks_history"):
                repeat_mismatches[field] += (
                    json.dumps(before[field], sort_keys=True) != json.dumps(row[field], sort_keys=True)
                )
            repeat_mismatches["comparisons"] += 1
        else:
            same_settings[key] = row
    expected = 0
    launch_positions = {name: position for position, name in enumerate(starts)}
    common = ("route", "iterations", "fock_builds", "converged")
    for arm, rows in reduced.items():
        index = Counter()
        for row in rows:
            level = row["level"]
            tag = f"L{level}-{index[level]:02d}"
            index[level] += 1
            oracle = raw[tag + "-oracle"]
            savings = []
            for repetition, pair in enumerate(row["pairs"]):
                endpoints = {}
                order = ("incumbent", "candidate")
                names = [f"{tag}-{arm}-r{repetition}-{label}" for label in order]
                expected_order = names[::-1] if (repetition + index[level] - 1) % 2 else names
                if sorted(names, key=launch_positions.__getitem__) != expected_order:
                    raise ValueError(f"pair did not alternate: {tag} {arm} repeat {repetition}")
                for label, name, switches in zip(order, names, comparisons[arm], strict=True):
                    start = starts[name]
                    if start["switches"] != switches or start["command"][-1] != "plain":
                        raise ValueError(f"wrong timed arm or timing mode for {name}")
                    observed, reported = raw[name], pair[label]
                    if (any(observed[key] != reported[key] for key in common)
                        or observed["id"] != row["id"]
                        or observed["timing"]["seconds"] != reported["seconds"]
                        or endpoint_difference(observed, oracle) != reported["delta"]):
                        raise ValueError(f"pair differs from the raw record: {name}")
                    if not all(value is True for key, value in observed["gates"].items()
                               if key.startswith("G")):
                        raise ValueError(f"raw record failed a frozen gate: {name}")
                    endpoints[label] = observed
                a, b = endpoints["incumbent"], endpoints["candidate"]
                if any(a[key] != b[key] for key in common) or (
                    endpoint_difference(a, b) != pair["candidate"]["delta_against_incumbent"]
                ):
                    raise ValueError(f"pair differs in work or reported parity: {tag} {arm}")
                savings.append(a["timing"]["seconds"] - b["timing"]["seconds"])
                expected += 1
            if median(savings) != row["paired_median_s"] or max(savings) - min(savings) != row["paired_spread_s"]:
                raise ValueError(f"paired saving differs from raw records: {tag} {arm}")
        if dict(index) != {3: 21, 5: 21}:
            raise ValueError(f"coverage is incomplete for {arm}: {index}")
    if len(raw) != expected * 2 + 42:
        raise ValueError("unexpected raw endpoint count")
    return dict(paired_trials=expected, commands=len(starts), config_sha256=hashes.pop(),
                status="PASS", identical_setting_repeat_mismatches=repeat_mismatches,
                max_identical_setting_delta=max_repeat_delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("engagement", "profile", "paired"))
    parser.add_argument("raw", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    if args.mode == "engagement":
        result = engagement(args.raw)
    elif args.mode == "profile":
        result = profile(args.raw)
    else:
        result = paired(args.raw, load(args.summary))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
