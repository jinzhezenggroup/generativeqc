"""Post-hoc UTC overlap check with opt-in preservation of fully covered stream arms."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from statistics import median

from fallback_accounting import ARMS, load_measure, ratios, read_json, stats, view, write_json

DEFAULT_WINDOWS = [
    ("2026-12-03T05:08:41Z", "2026-12-03T05:09:25Z"),
    ("2026-12-03T05:11:29Z", "2026-12-03T05:11:41Z"),
    ("2026-12-03T05:15:46Z", "2026-12-03T05:16:02Z"),
]


def unix(value: str) -> float:
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError(f"window timestamps need a timezone: {value}")
    return stamp.timestamp()


def analyze(root: Path, manifest: dict, gates: dict, windows: list, out: Path,
            replace_only: list[str], *, keep_fully_covered: bool = False) -> dict:
    arms = load_measure(root, manifest, gates)
    matches = {arm: [] for arm in ARMS}
    changes = {}
    ratios_by_overlap = {arm: {"overlap_production": [], "non_overlapping_production": []}
                         for arm in ARMS}
    replaced = set()
    uncorrected = {arm: [] for arm in ARMS}
    for arm, streams in arms.items():
        for stream, item in streams.items():
            def overlap(row: dict) -> list[int]:
                start, end = row["wall_start_unix"], row["wall_end_unix"]
                if not start <= end:
                    raise ValueError(f"{root}: invalid wall interval for {row['id']}")
                return [i for i, (a, b) in enumerate(windows, 1) if start <= b and end >= a]

            hits = [overlap(row) for row in item["records"]]
            controls = [row["seconds"] for row, indices in zip(item["records"], hits, strict=True)
                        if row["role"] == "production" and row["status"] == "returned" and not indices]
            typical = median(controls) if controls else None
            replacement_median = typical
            if keep_fully_covered and all(
                indices for row, indices in zip(item["records"], hits, strict=True)
                if row["role"] == "production"
            ):
                uncorrected[arm].append(stream)
            if replace_only:
                unselected = [row["seconds"] for row in item["production"]
                              if row["status"] == "returned" and f"{arm}:{row['id']}" not in replace_only]
                replacement_median = median(unselected) if unselected else None
            for row, indices in zip(item["records"], hits, strict=True):
                sid, role = row["id"], row["role"]
                relative = row["seconds"] / typical if typical else None
                if role == "production" and relative is not None:
                    group = "overlap_production" if indices else "non_overlapping_production"
                    ratios_by_overlap[arm][group].append(relative)
                if not indices:
                    continue
                replacement = None
                if (role == "production" and stream not in uncorrected[arm]
                        and (not replace_only or f"{arm}:{sid}" in replace_only)):
                    if replacement_median is None:
                        raise ValueError(f"{root}: no returned production controls for {arm} {stream}")
                    replacement = replacement_median
                    changes.setdefault((arm, stream), {})[sid] = replacement
                    replaced.add(f"{arm}:{sid}")
                matches[arm].append({"id": sid, "stream": stream, "role": role, "status": row["status"],
                                     "windows": indices, "wall_start_unix": row["wall_start_unix"],
                                     "wall_end_unix": row["wall_end_unix"], "seconds": row["seconds"],
                                     "stream_arm_median_seconds": typical, "seconds_over_median": relative,
                                     "sensitivity_seconds": replacement})
    if set(replace_only) - replaced:
        raise ValueError(f"{root}: requested replacement does not overlap: {set(replace_only) - replaced}")
    return {"overlaps": matches, "fully_covered_uncorrected": uncorrected,
            "ratio_to_stream_arm_median": {
                arm: {group: stats(values) for group, values in groups.items()}
                for arm, groups in ratios_by_overlap.items()},
            "baseline": ratios(arms, manifest),
            "sensitivity": ratios(view(arms, out / "window-view", changes, remove=False), manifest),
            "measure_root": str(root), "replacements": sorted(replaced)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--measure", action="append", required=True, nargs=3,
                        metavar=("LEVEL", "ROOT", "GATES"))
    parser.add_argument("--window", action="append", nargs=2, metavar=("START_ISO", "END_ISO"))
    parser.add_argument("--replace-only", action="append", default=[], metavar="ARM:STRUCTURE_ID",
                        help="limit replacement to named overlapping rows for a historical sensitivity")
    parser.add_argument("--keep-fully-covered", action="store_true",
                        help="leave fully covered stream arms at their baseline times")
    args = parser.parse_args()
    if args.keep_fully_covered and args.replace_only:
        parser.error("--keep-fully-covered cannot be used with --replace-only")
    stamps = args.window or DEFAULT_WINDOWS
    windows = [(unix(start), unix(end)) for start, end in stamps]
    if any(end < start for start, end in windows):
        parser.error("a window ends before it starts")
    manifest = read_json(args.manifest)
    args.output.mkdir()
    for level, root, gates in args.measure:
        if level not in {"3", "5"}:
            parser.error(f"unsupported level {level}")
        limits = read_json(Path(gates))
        if limits["provenance"]["level"] != int(level):
            parser.error(f"wrong gates for level {level}")
        out = args.output / f"l{level}"
        out.mkdir()
        result = analyze(Path(root), manifest, limits, windows, out, args.replace_only,
                         keep_fully_covered=args.keep_fully_covered)
        result["windows"] = stamps
        result["inputs"] = {"manifest": str(args.manifest), "gates": gates}
        write_json(out / "window-check.json", result)
        print(f"L{level}: overlaps { {arm: len(rows) for arm, rows in result['overlaps'].items()} }; "
              f"replacements {result['replacements']}; {result['sensitivity']['ratios']}", flush=True)


if __name__ == "__main__":
    main()
