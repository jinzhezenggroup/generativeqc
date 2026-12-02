"""Freeze measure gates and engine-agreement caps from a complete tune run.

Usage: python freeze_thresholds.py TUNE_ROOT METHOD LEVEL OUT_GATES.json OUT_CAPS.json
"""

from __future__ import annotations

import argparse
import json
import math
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

from engine_agreement import ENGINES, TREATMENTS, agreement, converged
from stream_analyze import load

ARMS = tuple(f"{engine}-{jk}" for engine in ENGINES for jk in TREATMENTS)


def double_round_up(maximum: float) -> float:
    doubled = 2 * Decimal(str(maximum))
    if not doubled:
        return 0.0
    return float(doubled.quantize(Decimal(1).scaleb(doubled.adjusted()), rounding=ROUND_CEILING))


def tune_maxima(root: Path, arms: dict, method: str, level: int) -> dict:
    streams = set(arms.get(ARMS[0], {}))
    runs_path = root / "runs.json"
    if runs_path.is_file():
        runs = [r for r in json.loads(runs_path.read_text()) if r["arm"].replace(":", "-") in ARMS]
        for run in runs:
            arm = run["arm"].replace(":", "-")
            if run["returncode"] or run["stream"] not in arms.get(arm, {}):
                raise ValueError(f"{arm}/{run['stream']}: unsuccessful or missing stream output")
    paired_ids = {}
    max_torque = {}
    for arm in ARMS:
        if not streams or set(arms.get(arm, {})) != streams:
            raise ValueError(f"{arm}: missing tune streams or inconsistent stream set")
        max_torque[arm] = 0.0
        for stream, item in arms[arm].items():
            label = f"{arm}/{stream}"
            summary = item["summary"]
            settings = summary["settings"]
            grid = settings.get("grid") if arm.startswith("gqc-") else settings.get("grids.level")
            expected_grid = f"treutler({level})" if arm.startswith("gqc-") else level
            if summary["method"] != method or grid != expected_grid:
                raise ValueError(f"{label}: expected method {method}, grid {expected_grid}; got {summary['method']}, {grid}")
            for row in item["records"]:
                if not converged(row):
                    raise ValueError(f"{label}: failed or unconverged structure {row['id']} ({row['role']})")
            production = item["production"]
            ids = {row["id"] for row in production}
            if not ids or len(ids) != len(production) or ids != paired_ids.setdefault(stream, ids):
                raise ValueError(f"{label}: empty, duplicate, or inconsistent production IDs")
            chain = summary["chain"]
            if any(chain[key] != len(production) for key in ("sampled", "returned", "converged")):
                raise ValueError(f"{label}: incomplete production records")
            for row in production:
                torque = row.get("net_torque_max")
                if torque is None or not math.isfinite(torque) or torque < 0:
                    raise ValueError(f"{label}: missing or invalid net torque for {row['id']}")
                max_torque[arm] = max(max_torque[arm], torque)
    return max_torque


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tune_root", type=Path)
    parser.add_argument("method")
    parser.add_argument("level", type=int)
    parser.add_argument("out_gates", type=Path)
    parser.add_argument("out_caps", type=Path)
    args = parser.parse_args()
    provenance = {"tune_root": str(args.tune_root.resolve()), "method": args.method, "level": args.level}
    try:
        arms = load(args.tune_root)
        max_torque = tune_maxima(args.tune_root, arms, args.method, args.level)
        comparisons = agreement(arms)
        maxima = {}
        for jk, stats in comparisons.items():
            for sid, row in stats["per_structure"].items():
                if row.get("energy_abs") is None or row.get("force_component_max_abs") is None:
                    raise ValueError(f"{jk}: missing or nonfinite engine difference for {sid}")
            maxima[jk] = {"energy_abs": stats["energy_max_abs"], "force_component_abs": stats["force_component_max_abs"]}
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    torque = max(max_torque.values())
    gates = {
        "net_force": 1e-8, "net_torque": double_round_up(torque), "note": "measure gates frozen from the tune block",
        "provenance": {
            **provenance, "maxima": {"net_torque": torque, "net_torque_by_arm": max_torque},
            "rule": "G3 is fixed at 1e-8 Eh/Bohr. G4 is twice the largest net torque over all four tune arms, rounded up to one significant digit.",
        },
    }
    caps = {
        "caps": {jk: {key: double_round_up(value) for key, value in limits.items()} for jk, limits in maxima.items()},
        "provenance": {
            **provenance, "maxima": maxima,
            "rule": "For each J/K treatment, double each tune maximum absolute energy (Eh) and force-component (Eh/Bohr) engine difference, then round up to one significant digit.",
        },
    }
    args.out_gates.write_text(json.dumps(gates, indent=2, allow_nan=False) + "\n")
    args.out_caps.write_text(json.dumps(caps, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
