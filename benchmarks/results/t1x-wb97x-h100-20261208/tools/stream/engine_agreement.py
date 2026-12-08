"""Compare returned, G1-converged production labels within each J/K treatment.

Usage: python engine_agreement.py ROOT OUTPUT.json [--caps CAPS.json]

Caps use Hartree and Hartree/Bohr. Report exceedances without changing QC.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from stream_analyze import load

TREATMENTS = ("df", "direct")
ENGINES = ("gqc", "gpu4pyscf")


def converged(row: dict) -> bool:
    return row.get("status") == "returned" and row.get("G1_converged") is True


def differences(gqc: dict, g4p: dict) -> tuple[float | None, np.ndarray | None]:
    energy = abs(gqc["energy"] - g4p["energy"])
    a = np.asarray(gqc["forces_eh_per_bohr"], dtype=float)
    b = np.asarray(g4p["forces_eh_per_bohr"], dtype=float)
    if a.shape != b.shape or a.ndim != 2 or not a.shape[0] or a.shape[1] != 3:
        raise ValueError(f"incompatible force arrays for {gqc['id']}")
    with np.errstate(invalid="ignore", over="ignore"):
        force = np.abs(a - b)
    return energy if math.isfinite(energy) else None, force if np.isfinite(force).all() else None


def worst(values: dict[str, float]) -> list[dict]:
    ranked = sorted(values, key=lambda sid: (-values[sid], sid))
    return [{"id": sid, "value": values[sid]} for sid in ranked[:5]]


def agreement(arms: dict, caps: dict | None = None) -> dict:
    report = {}
    for jk in TREATMENTS:
        rows = {
            engine: {row["id"]: row for item in arms.get(f"{engine}-{jk}", {}).values() for row in item["production"]}
            for engine in ENGINES
        }
        energies, force_maxima, per_structure = {}, {}, {}
        force_components = []
        limits = None if caps is None else caps[jk]
        for sid in sorted(set().union(*(engine_rows.keys() for engine_rows in rows.values()))):
            unavailable = [engine for engine in ENGINES if not converged(rows[engine].get(sid, {}))]
            if unavailable:
                per_structure[sid] = {"unavailable_engines": unavailable}
                continue
            energy, force = differences(*(rows[engine][sid] for engine in ENGINES))
            if energy is not None:
                energies[sid] = energy
            if force is not None:
                force_maxima[sid] = float(force.max())
                force_components.append(force.ravel())
            per_structure[sid] = {"energy_abs": energy, "force_component_max_abs": force_maxima.get(sid)}
        result = {
            "n": sum("unavailable_engines" not in row for row in per_structure.values()),
            "energy_max_abs": max(energies.values(), default=None),
            "energy_median_abs": median(energies.values()) if energies else None,
            "force_component_max_abs": max(force_maxima.values(), default=None),
            "force_component_rms": float(np.sqrt(np.mean(np.concatenate(force_components) ** 2)))
            if force_components else None,
            "force_structure_max_median": median(force_maxima.values()) if force_maxima else None,
            "worst_energy": worst(energies),
            "worst_force": worst(force_maxima),
            "per_structure": per_structure,
        }
        if limits is not None:
            energy_ids = [sid for sid, value in energies.items() if value > limits["energy_abs"]]
            force_ids = [sid for sid, value in force_maxima.items() if value > limits["force_component_abs"]]
            ids = sorted(set(energy_ids) | set(force_ids))
            result["exceedances"] = {
                "caps": limits, "count": len(ids), "ids": ids,
                "energy_count": len(energy_ids), "energy_ids": energy_ids,
                "force_count": len(force_ids), "force_ids": force_ids,
            }
        report[jk] = result
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--caps", type=Path)
    args = parser.parse_args()
    arms = load(args.root)
    if not arms:
        parser.error(f"no stream summaries in {args.root}")
    caps = None if args.caps is None else json.loads(args.caps.read_text())["caps"]
    report = {"schema": "t1x-dft-pilot-engine-agreement/1", "root": str(args.root), "treatments": agreement(arms, caps)}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
