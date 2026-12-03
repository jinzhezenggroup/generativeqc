"""Classify a bb066df force replay, or inspect one diagnostic trace/records pair."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

COUNTS = ("cuda_lr_eri_action", "direct_rsh_force_resident", "ri_k_occupied")
BOUNDARY = "stationary_force"


def classify(stream: str, trace: Path, records: Path) -> list[dict]:
    rows = [json.loads(line) for line in records.read_text().splitlines()]
    segments = []
    counts = Counter()
    seen = set()
    with trace.open() as handle:
        for line_no, line in enumerate(handle, 1):
            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{trace}:{line_no}: {error}") from error
            event_id = event.get("id")
            if (event.get("schema") != "generativeqc.df_trace" or event.get("version") != 1
                    or event.get("valid") is not True or event.get("cuda_error") != 0
                    or type(event_id) is not int or event_id in seen
                    or not isinstance(event.get("operation"), str)):
                raise ValueError(f"{trace}:{line_no}: invalid, duplicate, or failed trace event")
            seen.add(event_id)
            operation = event["operation"]
            counts[operation] += 1
            if operation == BOUNDARY:
                segments.append(counts)
                counts = Counter()
    if len(segments) != len(rows) or not rows or counts:
        raise ValueError(f"{stream}: {len(segments)} {BOUNDARY} segments for {len(rows)} records, "
                         f"{sum(counts.values())} trailing operations")
    production = [row["id"] for row in rows if row["role"] == "production"]
    roles = [("production", sid) for sid in production]
    if rows[0]["role"] == "warmup":
        roles.insert(0, ("warmup", rows[0]["id"]))
    if production:
        roles.append(("repeat-first", production[0]))
    if (not production or len(set(production)) != len(production)
            or [(row["role"], row["id"]) for row in rows] != roles):
        raise ValueError(f"{records}: expected optional warm-up, unique production, then repeat-first")
    result = []
    for row, segment in zip(rows, segments, strict=True):
        sid, role = row["id"], row["role"]
        forces = row.get("forces_eh_per_bohr")
        energy = row.get("energy")
        if (row["status"] != "returned" or not sid.startswith(f"t1x:{stream}:")
                or energy is None or not math.isfinite(energy) or not forces
                or any(len(atom) != 3 or not all(map(math.isfinite, atom)) for atom in forces)):
            raise ValueError(f"{records}: {sid} ({role}): missing finite force endpoint")
        if not segment["ri_k_occupied"]:
            raise ValueError(f"{trace}: {sid} ({role}): no fitted exchange operation")
        fallback = bool(segment["cuda_lr_eri_action"] or segment["direct_rsh_force_resident"])
        result.append({"stream": stream, "id": sid, "role": role, "fallback": fallback,
                       **{key: segment[key] for key in COUNTS}, "trace_lines": sum(segment.values()),
                       "valid": True, "cuda_error": 0, "energy": energy, "forces_eh_per_bohr": forces})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--diagnostic", nargs=2, metavar=("STREAM", "TRACE_FILE"),
                        help="root is one run_streams.py output directory")
    args = parser.parse_args()
    root = args.root.resolve()
    identity = None
    if args.diagnostic:
        stream, trace = args.diagnostic
        name = stream.replace("/", "__")
        rows = classify(stream, Path(trace), root / f"{name}--gqc-df" / "records.jsonl")
    else:
        done = (root / "finished").read_text().strip()
        if not done or (root / "build-identity.exit").read_text().strip() != "0":
            raise ValueError(f"{root}: replay incomplete or build identity check failed")
        identity = (root / "build-identity.txt").read_text().strip()
        selected = (root / "selected-streams.txt").read_text().split()
        if not selected or len(set(selected)) != len(selected):
            raise ValueError(f"{root}: empty or duplicated stream selection")
        rows = []
        for stream in selected:
            name = stream.replace("/", "__")
            run = root / "streams" / name
            if run.with_suffix(".exit").read_text().strip() != "0":
                raise ValueError(f"{run}: stream replay failed")
            stream_rows = classify(stream, root / "traces" / f"{name}.jsonl",
                                   run / f"{name}--gqc-df" / "records.jsonl")
            if stream_rows[0]["role"] != "warmup":
                raise ValueError(f"{run}: replay missing warm-up record")
            rows.extend(stream_rows)
    with args.output.open("x") as handle:
        json.dump({"schema": "t1x-dft-route-classification/1", "source": "df-trace",
                   "root": str(root), "build_identity": identity, "boundary": BOUNDARY,
                   "structures": rows}, handle, indent=1, allow_nan=False)
        handle.write("\n")
    print(f"{len(rows)} records, {sum(r['trace_lines'] for r in rows)} valid trace lines, "
          f"{sum(r['fallback'] for r in rows)} fallback")
    for row in rows:
        if row["fallback"] or args.diagnostic:
            print(row["id"], row["role"], *(f"{op}={row[op]}" for op in COUNTS))


if __name__ == "__main__":
    main()
