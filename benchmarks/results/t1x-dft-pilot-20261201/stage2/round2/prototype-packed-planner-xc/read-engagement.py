"""Read the qualification archive without loading GPU libraries or inputs."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import tarfile


def load(path):
    return json.loads(path.read_text())


def reading(archive):
    views, combined = [], []
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            if not member.isfile():
                continue
            path = member.name.removeprefix("./")
            if path.endswith("-engagement.json"):
                views.append(json.load(source.extractfile(member)))
            elif path.endswith("-combined-preflight.json"):
                combined.append((path, json.load(source.extractfile(member))))
    if len(views) != 42:
        raise ValueError(f"expected 42 engagement controls, got {len(views)}")
    return dict(cases=sorted(views, key=lambda row: (row["level"], row["id"])),
                combined=dict(combined))


def summarize(archive):
    stages = reading(archive)
    census = Counter()
    worst = {}
    peaks = {}
    for case in stages["cases"]:
        for arm, row in case["arms"].items():
            if "error" in row:
                census[arm, case["level"], case["role"], "error"] += 1
                continue
            census[arm, case["level"], case["role"], str(row["xc_tiles"])] += 1
            label = arm, case["level"], case["role"]
            peaks[label] = max(peaks.get(label, 0), row["peak_sampled_device_bytes"])
            agreement = worst.setdefault(label, dict(energy_abs=0.0, force_component_abs=0.0))
            for key, value in row["endpoint"]["delta"].items():
                agreement[key] = max(value, agreement[key])
    return dict(
        **stages,
        tile_census=[dict(arm=arm, level=l, role=r, tiles=t, n=n)
                     for (arm,l,r,t),n in sorted(census.items())],
        max_peaks=[dict(arm=a, level=l, role=r, sampled_peak_device_bytes=v)
                   for (a,l,r),v in sorted(peaks.items())],
        worst_agreement=[dict(arm=a, level=l, role=r, **v)
                         for (a,l,r),v in sorted(worst.items())],
    )


def f5_table(path):
    rows = load(path)
    counts = Counter()
    control = {}
    for row in rows:
        label = row["item"], row["level"]
        counts[label + ("total",)] += 1
        if row.get("accepted"):
            counts[label + ("accepted",)] += 1
        if row.get("engaged"):
            counts[label + ("engaged",)] += 1
        key = row["level"], row["id"]
        control.setdefault(key, {})[row["item"]] = row
    if len(control) != 42 or any(len(group) != 4 for group in control.values()):
        raise ValueError("incomplete per-control F5 table")
    fields = ("f5a", "f5b", "f5c_core", "f5c_integrals")
    lines = ["| Level | Control | Off-vs-off max | F5(a) | F5(b) | F5(c) core | F5(c) integrals |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for (level, sid), trials in sorted(control.items()):
        floors = {r["off_vs_off_force_max"] for r in trials.values()
                  if "off_vs_off_force_max" in r}
        if len(floors) > 1:
            raise ValueError(f"inconsistent archive floor for {sid} L{level}")
        floor = format(next(iter(floors)), ".17g") if floors else "unavailable"
        metrics = []
        for name in fields:
            trial = trials[name]
            if "delta" in trial:
                status = "pass" if trial["accepted"] else "fail"
                metrics.append(f"{trial['delta']['force_component_abs']:.17g} {status}")
            else:
                metrics.append("error")
        cells = [f"L{level}", sid.removeprefix("t1x:"), floor, *metrics]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "Maximum absolute force-component difference in Eh/Bohr. Each pass also",
                  "requires the DF energy and SCF history bit checks and the frozen oracle caps.",
                  "Direct qualification is a separate shared-code gate."])
    return "\n".join(lines) + "\n", [
        dict(item=a, level=l, criterion=k, n=v) for (a,l,k),v in sorted(counts.items())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "f5", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    observations = summarize(args.archive)
    table, counts = f5_table(args.f5)
    (args.output / "engagement.json").write_text(
        json.dumps(dict(**observations, f5_counts=counts), indent=2, allow_nan=False) + "\n",
    )
    (args.output / "F5-CONTROLS.md").write_text(table)


if __name__ == "__main__":
    main()
