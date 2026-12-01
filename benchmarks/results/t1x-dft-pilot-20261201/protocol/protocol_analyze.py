"""Compare protocol-variant records with the published Transition1x labels (run on qz CPU).

Usage: python -I protocol_analyze.py LABELS.json RECORDS.jsonl[,MORE.jsonl] OUTPUT.json [REFERENCE_VARIANT [GEOMETRIES.json]]

Units. The labels were written by ASE 3.22.1 (``ase.units``, CODATA 2014) as
``E_h * Hartree`` in eV and ``-gradient * Hartree / Bohr`` in eV/Angstrom.
Hartree and Bohr are recomputed here from the constants and formulas of that
module, so the labels are converted back to Eh and Eh/Bohr with the factors
that produced them.

Per variant and stream, with d_i = label_i - computed_i:
- energy offset: mean_i d_i;
- offset-removed energy deviation: d_i - offset (maximum absolute and RMS).
  This is a per-structure statistic inside one stream, not a bound on the
  difference between two arbitrary structures;
- force deviation: label minus computed Cartesian components (maximum
  absolute and RMS).

Variant-to-variant differences use the same statistics with the reference
variant in place of the label. With GEOMETRIES.json the label-free invariance
measures are added per variant: the largest net-force component and the
largest net-torque component about the centroid (Eh/Bohr and Eh), which show
how well each grid level keeps translational and rotational invariance. The
output holds aggregates only.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# ase/units.py (3.22.1), CODATA 2014 table and create_units formulas.
_C, _MU0 = 299792458.0, 4.0e-7 * math.pi
_HPLANCK, _E, _ME = 6.626070040e-34, 1.6021766208e-19, 9.10938356e-31
_EPS0 = 1 / _MU0 / _C**2
_HBAR = _HPLANCK / (2 * math.pi)
BOHR = 4e10 * math.pi * _EPS0 * _HBAR**2 / _ME / _E**2  # Angstrom
HARTREE = _ME * _E**3 / 16 / math.pi**2 / _EPS0**2 / _HBAR**2  # eV


def stats(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64).ravel()
    return {"max_abs": float(np.abs(values).max()), "rms": float(np.sqrt(np.mean(values**2))), "n": int(values.size)}


def compare(target_e: np.ndarray, target_f: list, e: np.ndarray, f: list) -> dict:
    d = target_e - e
    offset = float(d.mean())
    out = {"offset": offset, "energy_centered": stats(d - offset), "force": None, "structures": int(len(e))}
    if all(a is not None and b is not None for a, b in zip(target_f, f, strict=True)):
        out["force"] = stats(np.concatenate([(np.asarray(a) - np.asarray(b)).ravel()
                                             for a, b in zip(target_f, f, strict=True)]))
    return out


def pooled(rows: list[dict]) -> dict:
    n_e = sum(r["energy_centered"]["n"] for r in rows)
    out = {
        "streams": len(rows), "structures": sum(r["structures"] for r in rows),
        "offset_min": min(r["offset"] for r in rows), "offset_max": max(r["offset"] for r in rows),
        "energy_centered_max_abs": max(r["energy_centered"]["max_abs"] for r in rows),
        "energy_centered_rms": math.sqrt(sum(r["energy_centered"]["rms"] ** 2 * r["energy_centered"]["n"] for r in rows) / n_e),
        "energy_centered_rms_worst_stream": max(r["energy_centered"]["rms"] for r in rows),
        "force_max_abs": None, "force_rms": None, "force_rms_worst_stream": None,
    }
    forces = [r["force"] for r in rows if r["force"] is not None]
    if forces:
        n_f = sum(f["n"] for f in forces)
        out.update(force_max_abs=max(f["max_abs"] for f in forces),
                   force_rms=math.sqrt(sum(f["rms"] ** 2 * f["n"] for f in forces) / n_f),
                   force_rms_worst_stream=max(f["rms"] for f in forces))
    return out


ANGSTROM_PER_BOHR = 0.529177210903  # CODATA 2018, the factor the engines received coordinates with


def invariance(samples: dict, geometry: dict) -> dict | None:
    net_force, net_torque = [], []
    for sid, row in samples.items():
        if row["forces_hartree_per_bohr"] is None:
            continue
        f = np.asarray(row["forces_hartree_per_bohr"])
        r = np.asarray(geometry["samples"][sid]) / ANGSTROM_PER_BOHR
        net_force.append(float(np.abs(f.sum(axis=0)).max()))
        net_torque.append(float(np.abs(np.cross(r - r.mean(axis=0), f).sum(axis=0)).max()))
    return {"net_force": net_force, "net_torque": net_torque} if net_force else None


def main(labels_path: str, records_path: str, output: str, reference: str = "sph-direct-l3",
         geometries_path: str | None = None) -> None:
    labels = json.loads(Path(labels_path).read_text())
    geometries = json.loads(Path(geometries_path).read_text()) if geometries_path else None
    by = defaultdict(lambda: defaultdict(dict))  # variant -> stream -> id -> row
    counts = defaultdict(lambda: defaultdict(int))
    for line in "\n".join(Path(p).read_text() for p in records_path.split(",")).splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        counts[row["variant"]][row["status"] if row["status"] != "returned" or row["converged"] else "not_converged"] += 1
        if row["status"] == "returned" and row["converged"]:
            by[row["variant"]][row["stream"]][row["id"]] = row
    out = {"schema": "t1x-dft-pilot-protocol-analysis/1",
           "units": {"energy": "Eh", "force": "Eh/Bohr", "label_hartree_ev": HARTREE, "label_bohr_angstrom": BOHR,
                     "source": "ase.units 3.22.1, CODATA 2014 constants and formulas"},
           "reference_variant": reference, "counts": {v: dict(c) for v, c in counts.items()},
           "label_dtypes": sorted({(s["energy_dtype"], s["forces_dtype"], s["positions_dtype"]) for s in labels.values()}),
           "against_labels": {}, "against_reference": {}, "invariance": {}}
    for variant, streams in by.items():
        rows_label, rows_ref, per_stream = [], [], {}
        net_force, net_torque = [], []
        for stream, samples in streams.items():
            found = invariance(samples, geometries[stream]) if geometries else None
            if found:
                net_force += found["net_force"]
                net_torque += found["net_torque"]
            ids = list(samples)
            e = np.array([samples[i]["energy_hartree"] for i in ids])
            f = [samples[i]["forces_hartree_per_bohr"] for i in ids]
            le = np.array([labels[stream]["samples"][i]["energy_ev"] for i in ids]) / HARTREE
            lf = [np.asarray(labels[stream]["samples"][i]["forces_ev_per_angstrom"]) * BOHR / HARTREE for i in ids]
            row = compare(le, lf, e, f)
            row["roles"] = sorted({labels[stream]["samples"][i]["role"] for i in ids})
            row["nao"] = samples[ids[0]]["nao"]
            row["grid_points_first"] = samples[ids[0]]["grid_points"]
            per_stream[stream] = row
            rows_label.append(row)
            ref = by.get(reference, {}).get(stream, {})
            common = [i for i in ids if i in ref]
            if variant != reference and common:
                rows_ref.append(compare(np.array([ref[i]["energy_hartree"] for i in common]),
                                        [ref[i]["forces_hartree_per_bohr"] for i in common],
                                        np.array([samples[i]["energy_hartree"] for i in common]),
                                        [samples[i]["forces_hartree_per_bohr"] for i in common]))
        out["against_labels"][variant] = {"pooled": pooled(rows_label), "per_stream": per_stream}
        if net_force:
            out["invariance"][variant] = {
                "structures": len(net_force),
                "net_force_max": max(net_force), "net_force_p50": float(np.median(net_force)),
                "net_torque_max": max(net_torque), "net_torque_p50": float(np.median(net_torque)),
                "net_torque_p99": float(np.quantile(net_torque, 0.99))}
        if rows_ref:
            out["against_reference"][variant] = pooled(rows_ref)
    Path(output).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"units": out["units"], "counts": out["counts"], "label_dtypes": out["label_dtypes"],
                      "against_labels": {v: d["pooled"] for v, d in out["against_labels"].items()},
                      "against_reference": out["against_reference"], "invariance": out["invariance"]}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
