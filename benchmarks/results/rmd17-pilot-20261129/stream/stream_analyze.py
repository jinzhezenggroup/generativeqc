"""Analyze one rMD17 stream run root (tune or measure) on qz CPU.

Per molecule and engine: denominator chain, per-structure P50/P90, QC-passed
labels per GPU-hour end to end and steady, peak device memory and SCF iteration
counts. Same-setting agreement GQC - GPU4PySCF per structure. Deviation from
the published labels (label - computed), with kcal/mol per Eh and Angstrom per
Bohr from CODATA 2018 (the tune protocol showed the standard factor choice is
immaterial below 1e-6 relative): per-molecule energy offset, offset-removed
energy deviation, force component deviation. Also the gate-metric maxima.

Usage: python -I stream_analyze.py RUN_ROOT LABELS.json OUTPUT.json
Pass "-" in place of LABELS.json to replay the fields independent of labels.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

KCAL_PER_EH = 627.5094740631
BOHR = 0.529177210903


def load(root: Path, molecule: str, engine: str):
    d = root / f"{molecule}-{engine}"
    if not (d / "summary.json").exists():
        return None, {}
    summary = json.loads((d / "summary.json").read_text())
    records = {}
    for line in (d / "records.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["role"] == "production":
            records[r["id"]] = r
    return summary, records


def label_stats(records: dict, labels: dict) -> dict:
    ok = [r for r in records.values() if r.get("passed")]
    if not ok:
        return {}
    de = np.array([labels[r["id"]]["energy_kcal_per_mol"] / KCAL_PER_EH - r["energy"] for r in ok])
    df = np.concatenate([np.asarray(labels[r["id"]]["forces_kcal_per_mol_per_angstrom"]).ravel() * BOHR / KCAL_PER_EH
                         - np.asarray(r["forces_eh_per_bohr"]).ravel() for r in ok])
    centered = de - de.mean()
    return {"n": len(ok), "energy_offset_eh": float(de.mean()),
            "energy_dev_max_eh": float(np.abs(centered).max()), "energy_dev_rms_eh": float(np.sqrt((centered ** 2).mean())),
            "force_dev_max_eh_bohr": float(np.abs(df).max()), "force_dev_rms_eh_bohr": float(np.sqrt((df ** 2).mean()))}


def main(root: str, labels_path: str, output: str) -> None:
    root = Path(root)
    labels = None if labels_path == "-" else json.loads(Path(labels_path).read_text())
    molecules = {
        json.loads(path.read_text())["molecule"] for path in root.glob("*/summary.json")
    }
    if not molecules:
        raise ValueError(f"{root}: no stream summaries found")
    out = {"molecules": {}}
    for molecule in sorted(molecules):
        row = {}
        recs = {}
        for engine in ("gqc", "gpu4pyscf"):
            summary, records = load(root, molecule, engine)
            if summary is None:
                continue
            recs[engine] = records
            its = [r.get("iterations", r.get("cycles")) for r in records.values() if r["status"] == "returned"]
            row[engine] = {
                "chain": summary["chain"], "failures": summary["failures"], "oom_like": summary["oom_like_failures"],
                "seconds": summary["per_structure_seconds"], "end_to_end_seconds": summary["end_to_end_seconds"],
                "labels_per_gpu_hour_end_to_end": summary["labels_per_gpu_hour_end_to_end"],
                "labels_per_gpu_hour_steady": summary["labels_per_gpu_hour_steady"],
                "peak_mib": summary["peak_device_memory_mib_nvidia_smi"], "repeat_first": summary["repeat_first"],
                "iterations_p50": float(np.median(its)) if its else None,
                "net_force_max": max((r.get("net_force_max", 0) for r in records.values()), default=None),
                "net_torque_max": max((r.get("net_torque_max", 0) for r in records.values()), default=None)}
            if labels is not None:
                row[engine]["vs_labels"] = label_stats(records, labels[molecule])
            row[engine]["settings"] = summary["settings"]
        if len(recs) == 2:
            common = [i for i in recs["gqc"] if i in recs["gpu4pyscf"] and recs["gqc"][i].get("passed") and recs["gpu4pyscf"][i].get("passed")]
            de = [recs["gqc"][i]["energy"] - recs["gpu4pyscf"][i]["energy"] for i in common]
            df = [abs(a - b) for i in common for ra, rb in zip(recs["gqc"][i]["forces_eh_per_bohr"], recs["gpu4pyscf"][i]["forces_eh_per_bohr"])
                  for a, b in zip(ra, rb)]
            row["gqc_minus_gpu4pyscf"] = {"n": len(common), "energy_abs_max": max(map(abs, de)) if de else None,
                                          "energy_mean": float(np.mean(de)) if de else None,
                                          "force_abs_max": max(df) if df else None,
                                          "force_rms": float(np.sqrt(np.mean(np.square(df)))) if df else None}
        out["molecules"][molecule] = row
        g, p = row.get("gqc", {}), row.get("gpu4pyscf", {})
        print(f"{molecule:13s} gqc {g.get('seconds', {}).get('steady_p50', 0):5.2f}s it{g.get('iterations_p50')} "
              f"L/h {g.get('labels_per_gpu_hour_end_to_end', 0):7.0f}/{g.get('labels_per_gpu_hour_steady') or 0:7.0f} | "
              f"g4p {p.get('seconds', {}).get('steady_p50', 0):5.2f}s it{p.get('iterations_p50')} "
              f"L/h {p.get('labels_per_gpu_hour_end_to_end', 0):7.0f}/{p.get('labels_per_gpu_hour_steady') or 0:7.0f} | "
              f"dE {row.get('gqc_minus_gpu4pyscf', {}).get('energy_abs_max')} dF {row.get('gqc_minus_gpu4pyscf', {}).get('force_abs_max')}")
    Path(output).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
