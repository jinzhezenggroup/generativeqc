"""Achieved SCF convergence of the default arms against a tight GPU4PySCF reference (run on qz CPU).

Usage: python -I residual_analyze.py DEFAULT_ROOT TIGHT_ROOT OUTPUT.json

DEFAULT_ROOT holds run_streams.py output of one or both engines at their
default stopping thresholds with RESIDUALS=1. TIGHT_ROOT holds the GPU4PySCF
arm of the same streams, IDs and Coulomb/exchange treatment with tight
thresholds. The engines report different residuals (GenerativeQC: final
energy change, density RMS and physical residual; GPU4PySCF: orbital-gradient
norm and AO commutator, evaluated after the timed call), so the common measure
is the distance of each default arm from the tight reference: the largest
absolute energy difference and force-component difference over the structures
the reference converged on.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RESIDUALS = ("final_energy_change", "final_density_rms", "final_physical_residual_rms", "final_physical_residual_max",
             "final_density_change_max", "final_orbital_gradient_norm", "final_orbital_gradient_max",
             "final_commutator_max")


def load(root: Path) -> dict:
    arms = defaultdict(dict)
    settings = {}
    for path in sorted(root.glob("*/summary.json")):
        arm = path.parent.name.split("--")[1]
        summary = json.loads(path.read_text())
        settings[arm] = {k: summary["settings"].get(k) for k in ("conv_tol", "conv_tol_grad", "policy", "method", "xc")}
        for line in (path.parent / "records.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["role"] == "production":
                arms[arm][row["id"]] = row
    return arms, settings


def spread(values: list) -> dict | None:
    values = [abs(v) for v in values if v is not None]
    if not values:
        return None
    v = np.asarray(values, dtype=np.float64)
    return {"n": int(v.size), "p50": float(np.median(v)), "max": float(v.max())}


def arm_summary(rows: dict) -> dict:
    returned = [r for r in rows.values() if r["status"] == "returned"]
    iters = [r.get("iterations", r.get("cycles")) for r in returned]
    return {"structures": len(rows), "returned": len(returned),
            "converged": sum(1 for r in returned if r["G1_converged"]),
            "iterations": {"min": min(iters), "p50": float(np.median(iters)), "max": max(iters)} if iters else None,
            "seconds_mean": float(np.mean([r["seconds"] for r in returned])) if returned else None,
            "residuals": {key: spread([r.get(key) for r in returned]) for key in RESIDUALS
                          if any(r.get(key) is not None for r in returned)}}


def distance(rows: dict, reference: dict) -> dict:
    ids = sorted(i for i in rows.keys() & reference.keys()
                 if rows[i]["status"] == "returned" and rows[i]["G1_converged"]
                 and reference[i]["status"] == "returned" and reference[i]["G1_converged"])
    if not ids:
        return {"structures": 0}
    de = np.array([rows[i]["energy"] - reference[i]["energy"] for i in ids])
    df = np.concatenate([(np.asarray(rows[i]["forces_eh_per_bohr"]) - np.asarray(reference[i]["forces_eh_per_bohr"])).ravel()
                         for i in ids])
    per_structure = [float(np.abs(np.asarray(rows[i]["forces_eh_per_bohr"])
                                  - np.asarray(reference[i]["forces_eh_per_bohr"])).max()) for i in ids]
    return {"structures": len(ids), "energy_max_abs": float(np.abs(de).max()), "energy_p50_abs": float(np.median(np.abs(de))),
            "force_component_max_abs": float(np.abs(df).max()), "force_component_rms": float(np.sqrt(np.mean(df**2))),
            "force_structure_max_p50": float(np.median(per_structure))}


def main(default_root: str, tight_root: str, output: str) -> None:
    default, default_settings = load(Path(default_root))
    tight, tight_settings = load(Path(tight_root))
    (reference_arm, reference), = tight.items()
    out = {"schema": "t1x-dft-pilot-residuals/1", "default_root": default_root, "tight_root": tight_root,
           "reference": {"arm": reference_arm, "settings": tight_settings[reference_arm], **arm_summary(reference)},
           "default_arms": {arm: {"settings": default_settings[arm], **arm_summary(rows),
                                  "against_reference": distance(rows, reference)} for arm, rows in sorted(default.items())},
           "between_default_arms": {}}
    names = sorted(default)
    for a in names:
        for b in names:
            if a < b:
                out["between_default_arms"][f"{a}__minus__{b}"] = distance(default[a], default[b])
    Path(output).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
