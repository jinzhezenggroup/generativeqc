"""Report process-memory peaks and jumps, and device-wide sampler peaks.

Usage: python memory_peaks.py ROOT OUTPUT.json

All recorded roles count for memory, including warm-up and repeat-first.
The baseline is the first attempted structure's sample. A missing baseline
leaves the jump unknown. The sampler timestamp offset is hours east of UTC.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from stream_analyze import load


def sampled_peak(path: Path, records: list[dict]) -> dict:
    intervals = [(row["wall_start_unix"], row["wall_end_unix"]) for row in records
                 if row.get("wall_start_unix") is not None and row.get("wall_end_unix") is not None]
    samples = []
    with path.open() as stream:
        for line in stream:
            parts = line.strip().split(",")
            if len(parts) < 4:
                continue
            try:
                stamp = datetime.fromisoformat(parts[0].strip().replace("/", "-", 2))
                memory = int(parts[2].strip().removesuffix("MiB").strip())
            except ValueError:
                continue
            samples.append((stamp.replace(tzinfo=timezone.utc).timestamp(), memory))
    # The logs are either UTC+8 node time or already UTC. Use overlap with
    # actual structure intervals as evidence, and leave a tie unresolved.
    matches = {
        hours: sum(any(start <= stamp - hours * 3600 <= end for start, end in intervals)
                   for stamp, _ in samples)
        for hours in (0, 8)
    }
    offset = max(matches, key=matches.get) if matches[0] != matches[8] else None
    peak = None
    if offset is not None:
        start = min(start for start, _ in intervals)
        end = max(end for _, end in intervals)
        peak = max((memory for stamp, memory in samples if start <= stamp - offset * 3600 <= end), default=None)
    return {"peak_mib": peak, "timestamp_offset_hours": offset, "record_matches_by_offset_hours": matches}


def stream_memory(item: dict) -> dict:
    records = item["records"]
    # Per-process memory when nvidia-smi shows this PID; inside a container it
    # often does not, so fall back to the device-wide value (one process per GPU).
    key = ("device_memory_mib_after" if any(r.get("device_memory_mib_after") is not None for r in records)
           else "gpu_memory_used_mib_after")
    baseline = records[0].get(key) if records else None
    measured = [(row["id"], row[key]) for row in records if row.get(key) is not None]
    first_jump = (next((sid for sid, memory in measured if memory > 2 * baseline), None)
                  if baseline is not None else None)
    path = item["directory"] / "nvidia-smi.csv"
    return {
        "memory_field": key,
        "first_structure_id": records[0]["id"] if records else None,
        "first_structure_device_memory_mib_after": baseline,
        "max_device_memory_mib_after": max((memory for _, memory in measured), default=None),
        "first_over_twice_baseline_id": first_jump,
        "sampler": sampled_peak(path, records) if path.is_file() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    arms = load(args.root)
    if not arms:
        parser.error(f"no stream summaries in {args.root}")
    report = {"schema": "t1x-dft-pilot-memory-peaks/1", "root": str(args.root), "arms": {}}
    for arm, streams in sorted(arms.items()):
        per_stream = {name: stream_memory(item) for name, item in sorted(streams.items())}
        peaks = [row["max_device_memory_mib_after"] for row in per_stream.values()
                 if row["max_device_memory_mib_after"] is not None]
        sampled = [row["sampler"]["peak_mib"] for row in per_stream.values()
                   if row["sampler"] is not None and row["sampler"]["peak_mib"] is not None]
        report["arms"][arm] = {
            "max_device_memory_mib_after": max(peaks, default=None),
            "max_sampled_device_memory_mib": max(sampled, default=None),
            "streams": per_stream,
        }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
