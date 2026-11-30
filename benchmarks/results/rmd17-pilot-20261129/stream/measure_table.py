"""Render the README measurement table from one or two analysis files.

Usage: python -I measure_table.py MEASURE_ANALYSIS.json [V1_DEFAULT_ANALYSIS.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def cell(row: dict) -> str:
    s = row["seconds"]
    return (
        f"{s['steady_p50']:.2f} / {s['steady_p90']:.2f} s · "
        f"{row['labels_per_gpu_hour_end_to_end']:.0f} / "
        f"{row['labels_per_gpu_hour_steady']:.0f} · {row['peak_mib']}"
    )


def main(measure: Path, default: Path | None = None) -> None:
    rows = json.loads(measure.read_bytes())["molecules"]
    print("| Molecule | GenerativeQC |", end="")
    if default is not None:
        print(" GPU4PySCF tight |", end="")
    print(" GPU4PySCF default |")
    print("| --- | --- | --- |" + (" --- |" if default is not None else ""))
    defaults = json.loads(default.read_bytes())["molecules"] if default is not None else {}
    for molecule in sorted(rows, key=lambda m: rows[m]["gqc"]["seconds"]["steady_p50"]):
        arms = [rows[molecule][engine] for engine in ("gqc", "gpu4pyscf")]
        if defaults:
            arms.append(defaults[molecule]["gpu4pyscf"])
        print("| " + " | ".join([molecule, *map(cell, arms)]) + " |")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
