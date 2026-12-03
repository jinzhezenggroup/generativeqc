"""Post-hoc route accounting. Supply one --measure entry per build and level."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import lzma
from pathlib import Path

from engine_agreement import converged, differences
import stream_analyze as frozen

ARMS = ("gqc-df", "gpu4pyscf-df", "gqc-direct", "gpu4pyscf-direct")
DF_ARMS = ARMS[:2]
ROUTES = ("fallback", "fitted", "unknown")
MARKER_MIB = 10000
REPLAY_BUILD = "bb066df"


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, value) -> None:
    with path.open("x") as handle:
        json.dump(value, handle, indent=1, allow_nan=False)
        handle.write("\n")


def load_measure(root: Path, manifest: dict, gates: dict) -> dict:
    """Read a normal measure root or the verified measure bundle from records-l{3,5}."""
    pack = root / "streams.json.xz"
    if pack.is_file():
        index = read_json(root.parent / "streams.json")
        if index["schema"] != "t1x-dft-pilot-streams/1":
            raise ValueError(f"{root}: unexpected packed-record schema")
        receipt = index["bundles"][root.name]["published"]
        data = pack.read_bytes()
        if len(data) != receipt["bytes"] or hashlib.sha256(data).hexdigest() != receipt["sha256"]:
            raise ValueError(f"{pack}: packed-record identity mismatch")
        members = json.loads(lzma.decompress(data))
        arms = defaultdict(dict)
        for name, item in members.items():
            summary, records = item["summary"], item["records"]
            arm = name.rsplit("--", 1)[1]
            arms[arm][summary["stream"]] = {
                **item, "production": [row for row in records if row["role"] == "production"]}
    else:
        arms = frozen.load(root)
    entries = {item["stream"]: item for item in manifest["blocks"]["measure"]}
    if any(arm not in arms or arms[arm].keys() != entries.keys() for arm in ARMS):
        raise ValueError(f"{root}: expected all four force arms with the full manifest stream set")
    for arm in ARMS:
        for stream, item in arms[arm].items():
            label = f"{root}: {arm} {stream}"
            expected = [row["id"] for row in entries[stream]["samples"]]
            wanted = [("warmup", entries[stream]["warmup"]["id"])]
            wanted += [("production", sid) for sid in expected]
            wanted.append(("repeat-first", expected[0]))
            if [(row["role"], row["id"]) for row in item["records"]] != wanted:
                raise ValueError(f"{label}: record order or IDs differ from the measure manifest")
            if item["summary"]["gates"] != gates or not item["summary"]["warmup"]:
                raise ValueError(f"{label}: recorded gates or warm-up differ from the frozen protocol")
    return {arm: arms[arm] for arm in ARMS}


def stats(values: list[float]) -> dict:
    return {"n": len(values), "mean": sum(values) / len(values) if values else None,
            "median": frozen.q(values, .5), "p10": frozen.q(values, .1), "p90": frozen.q(values, .9)}


def ratios(arms: dict, manifest: dict) -> dict:
    reports = {arm: frozen.arm_report(streams) for arm, streams in arms.items()}
    estimate = frozen.dataset_estimate(reports, manifest, "measure")
    if "error" in estimate:
        raise ValueError(estimate["error"])
    return {"ratios": estimate["ratios"], "streams_per_bin": estimate["streams_per_bin"],
            "streams_missing_from_an_arm": estimate["streams_missing_from_an_arm"],
            "bootstrap": estimate["bootstrap"]}


def view(arms: dict, path: Path, changes: dict, *, remove: bool) -> dict:
    """Persist modified records/summary files and overlay them on the loaded run."""
    path.mkdir()
    result = {arm: dict(streams) for arm, streams in arms.items()}
    # Raw roots produce a complete stall_sensitivity-style view. Packed dry runs
    # keep unchanged records in memory and avoid unpacking onto shared storage.
    for arm, streams in arms.items():
        for stream, item in streams.items():
            if (arm, stream) in changes or "directory" not in item:
                continue
            source = item["directory"].resolve()
            target = path / source.name
            target.mkdir()
            for member in ("records.jsonl", "summary.json"):
                (target / member).symlink_to(source / member)
    for (arm, stream), edits in changes.items():
        item = arms[arm][stream]
        target = path / f"{stream.replace('/', '__')}--{arm}"
        target.mkdir()
        records, dropped = [], []
        for row in item["records"]:
            replacement = edits.get(row["id"]) if row["role"] == "production" else None
            if replacement is None:
                records.append(row)
            elif remove:
                dropped.append(row)
            else:
                records.append({**row, "seconds": replacement})
        summary = dict(item["summary"])
        if remove:
            chain = dict(summary["chain"])
            for key, predicate in (
                ("sampled", lambda row: True), ("returned", lambda row: row["status"] == "returned"),
                ("converged", lambda row: row.get("G1_converged", False)),
                ("passed_qc", lambda row: row["passed"]),
            ):
                chain[key] -= sum(bool(predicate(row)) for row in dropped)
            summary["chain"] = chain
            summary["failures"] = [row for row in summary["failures"] if row["id"] not in edits]
            summary["end_to_end_seconds"] -= sum(row["seconds"] for row in dropped)
        write_json(target / "summary.json", summary)
        with (target / "records.jsonl").open("x") as handle:
            for row in records:
                handle.write(json.dumps(row) + "\n")
        result[arm][stream] = {"summary": summary, "records": records,
                               "production": [row for row in records if row["role"] == "production"]}
    return result


def memory_marker(rows: list[dict]) -> tuple[dict | None, str]:
    """Locate the first observed high-memory step without treating it as ground truth."""
    previous = None
    incomplete = False
    for row in rows:
        memory = row.get("device_memory_mib_after")
        if memory is None:
            incomplete = True
        elif memory >= MARKER_MIB:
            return ({"id": row["id"], "role": row["role"], "before_mib": previous,
                     "after_mib": memory}, "crossing" if previous is not None and not incomplete
                    else "left-censored")
        else:
            previous = memory
    return None, "incomplete" if incomplete else "no-marker"


def provisional(arms: dict) -> dict:
    rows = []
    for stream, item in arms["gqc-df"].items():
        marker, _ = memory_marker(item["records"])
        if marker:
            rows.append({"stream": stream, "id": marker["id"], "role": marker["role"], "fallback": True})
    return {"schema": "t1x-dft-route-classification/1", "source": "provisional-memory-marker",
            "structures": rows}


def route_index(classification: dict, gqc: dict) -> dict:
    if classification["schema"] != "t1x-dft-route-classification/1":
        raise ValueError("unexpected route classification schema")
    grouped = defaultdict(dict)
    for row in classification["structures"]:
        stream, key = row["stream"], (row["role"], row["id"])
        if stream not in gqc or key in grouped[stream] or type(row["fallback"]) is not bool:
            raise ValueError(f"unexpected or duplicate classification: {stream} {key}")
        grouped[stream][key] = row
    for stream, rows in grouped.items():
        expected = {(row["role"], row["id"]) for row in gqc[stream]["records"]}
        if not rows.keys() <= expected or (classification["source"] == "df-trace" and rows.keys() != expected):
            raise ValueError(f"{stream}: replay IDs or roles differ from the measure records")
    return grouped


def numerical_summary(rows: list[dict], caps: dict | None = None) -> dict:
    summary = {"n": len(rows), "energy_unavailable": [r["id"] for r in rows if r["energy_abs"] is None],
               "force_unavailable": [r["id"] for r in rows if r["force_component_max_abs"] is None]}
    for key in ("energy_abs", "force_component_max_abs"):
        available = [row for row in rows if row[key] is not None]
        worst = max(available, key=lambda row: row[key], default=None)
        summary[key] = {"max": worst[key] if worst else None, "max_id": worst["id"] if worst else None,
                        "median": frozen.q([row[key] for row in available], .5)}
    if caps is not None:
        summary["caps"] = caps
        summary["exceedances"] = [row for row in rows if
                                  (row["energy_abs"] is not None and row["energy_abs"] > caps["energy_abs"])
                                  or (row["force_component_max_abs"] is not None
                                      and row["force_component_max_abs"] > caps["force_component_abs"])]
    return summary


def numerical_row(a: dict, b: dict) -> dict:
    energy, force = differences(a, b)
    return {"id": a["id"], "role": a["role"], "energy_abs": energy,
            "force_component_max_abs": None if force is None else float(force.max())}


def account(build: str, level: int, root: Path, classification: dict, manifest: dict,
            caps: dict, out: Path, arms: dict) -> dict:
    gqc, g4p = (arms[arm] for arm in DF_ARMS)
    source = classification["source"]
    if source == "df-trace" and build == REPLAY_BUILD:
        identity = classification.get("build_identity") or ""
        library_hashes = {item["summary"]["library_sha256"] for item in gqc.values()}
        if len(library_hashes) != 1 or not identity.startswith(
                f"build_identity library_sha256={next(iter(library_hashes))} "):
            raise ValueError(f"{root}: replay and measure library identities differ")
    by_stream = route_index(classification, gqc)
    timings = {route: defaultdict(list) for route in ROUTES}
    numeric, unavailable, fallback_ids = (defaultdict(list) for _ in range(3))
    routes, markers, slow, replay_checks, replay_unavailable = [], [], [], [], []
    changes = {}
    for stream, item in gqc.items():
        known = by_stream.get(stream, {})
        marker, observation = memory_marker(item["records"])
        first = next((row for row in item["records"]
                      if known.get((row["role"], row["id"]), {}).get("fallback")), None)
        key = (marker["role"], marker["id"]) if marker else None
        replay_key = (first["role"], first["id"]) if first else None
        outcome = ("provisional" if source != "df-trace" else "unknown" if not known
                   else "indeterminate" if observation in {"incomplete", "left-censored"}
                   else "match" if key == replay_key else "mismatch")
        markers.append({"stream": stream, "memory_marker": marker, "memory_observation": observation,
                        "first_replay_fallback": replay_key if source == "df-trace" else None,
                        "comparison": outcome})
        references = {row["id"]: row for row in g4p[stream]["production"]}
        for row in item["records"]:
            sid, role = row["id"], row["role"]
            replay = known.get((role, sid))
            flag = replay["fallback"] if replay else None
            route = "unknown" if flag is None else "fallback" if flag else "fitted"
            routes.append({"stream": stream, "id": sid, "role": role, "route": route, "fallback": flag})
            if build == REPLAY_BUILD and source == "df-trace" and replay:
                if row["status"] == "returned":
                    replay_checks.append(numerical_row(row, replay))
                else:
                    replay_unavailable.append({"id": sid, "role": role})
            if role != "production":
                continue
            ref = references[sid]
            if flag:
                fallback_ids[stream].append(sid)
            for arm, timing in zip(DF_ARMS, (row, ref), strict=True):
                timings[route][arm].append(timing["seconds"])
            if converged(row) and converged(ref):
                numeric[route].append(numerical_row(row, ref))
            else:
                unavailable[route].append(sid)
            slow.append({"stream": stream, "id": sid, "seconds": row["seconds"], "route": route,
                         "fallback": flag, "status": row["status"], "iterations": row.get("iterations"),
                         "fock_builds": row.get("fock_builds")})
        if fallback_ids.get(stream):
            for arm in DF_ARMS:
                changes[arm, stream] = dict.fromkeys(fallback_ids[stream], True)
    baseline = ratios(arms, manifest)
    sensitivity = ratios(view(arms, out / "without-fallback", changes, remove=True), manifest)
    def select_df(result: dict) -> dict:
        return {key: value for key, value in result["ratios"].items()
                if key.startswith("gqc-df_over_gpu4pyscf-df__")}
    return {"source": source, "build": build, "level": level, "measure_root": str(root),
            "memory_marker_threshold_mib": MARKER_MIB, "memory_check": markers,
            "memory_check_counts": {name: sum(row["comparison"] == name for row in markers)
                                    for name in ("match", "mismatch", "indeterminate", "unknown", "provisional")},
            "production_routes": {route: sum(row["route"] == route and row["role"] == "production"
                                              for row in routes) for route in ROUTES},
            "fallback_production_ids_by_stream": dict(fallback_ids),
            "routes": routes, "timing_population": "all paired production attempts",
            "seconds_per_label": {route: {arm: stats(timings[route][arm]) for arm in DF_ARMS}
                                  for route in ROUTES},
            "ratios": {"all_production": select_df(baseline),
                       "after_paired_removal": select_df(sensitivity),
                       "streams_missing_after_removal": sensitivity["streams_missing_from_an_arm"],
                       "unknown_routes_retained": True, "bootstrap": sensitivity["bootstrap"]},
            "engine_agreement": {route: {**numerical_summary(numeric[route], caps["caps"]["df"]),
                                         "unavailable_pairs": unavailable[route]} for route in ROUTES},
            "replay_vs_measure": ({**numerical_summary(replay_checks),
                                   "production": numerical_summary([r for r in replay_checks
                                                                   if r["role"] == "production"]),
                                   "measure_failed": replay_unavailable}
                                  if build == REPLAY_BUILD and source == "df-trace" else None),
            "slowest_gqc_df": sorted(slow, key=lambda row: (-row["seconds"], row["id"]))[:20]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--classification", action="append", nargs=2, metavar=("LEVEL", "JSON"), default=[])
    parser.add_argument("--measure", action="append", required=True, nargs=5,
                        metavar=("BUILD", "LEVEL", "ROOT", "GATES", "CAPS"))
    parser.add_argument("--provisional-memory-marker", action="store_true")
    args = parser.parse_args()
    classifications = dict(args.classification)
    if len(classifications) != len(args.classification) or (args.provisional_memory_marker and classifications):
        parser.error("supply one classification per level, or use the provisional dry-run flag")
    manifest = read_json(args.manifest)
    args.output.mkdir()
    cached = {}
    for build, level, root, gate_path, cap_path in args.measure:
        if build not in {"9d0b83c", REPLAY_BUILD} or level not in {"3", "5"}:
            parser.error(f"unsupported build/level: {build}/{level}")
        root = Path(root)
        gates, caps = (read_json(Path(path)) for path in (gate_path, cap_path))
        for item in (gates, caps):
            provenance = item["provenance"]
            if provenance["level"] != int(level) or provenance["method"] != "wb97mv":
                parser.error(f"freeze provenance mismatch for {build} L{level}")
        arms = load_measure(root, manifest, gates)
        dest = args.output / f"{build}-l{level}"
        dest.mkdir()
        if args.provisional_memory_marker:
            classification = provisional(arms)
            write_json(dest / "provisional-memory-marker.json", classification)
        else:
            if level not in classifications:
                parser.error(f"missing replay classification for level {level}")
            if level not in cached:
                cached[level] = read_json(Path(classifications[level]))
                if cached[level]["source"] != "df-trace":
                    parser.error("formal accounting requires a DF-trace classification")
                expected = {"3": 60, "5": 20}[level]
                if len({row["stream"] for row in cached[level]["structures"]}) != expected:
                    parser.error(f"level {level}: expected {expected} replay streams")
            classification = cached[level]
        report = account(build, int(level), root, classification, manifest, caps, dest, arms)
        report["inputs"] = {"manifest": str(args.manifest), "gates": gate_path, "caps": cap_path,
                            "classification": classifications.get(level)}
        write_json(dest / "accounting.json", report)
        print(f"{build} L{level} {report['source']}: {report['production_routes']}; "
              f"memory comparisons {report['memory_check_counts']}; {report['ratios']}", flush=True)


if __name__ == "__main__":
    main()
