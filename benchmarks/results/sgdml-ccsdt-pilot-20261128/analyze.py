"""Step 3/4 analysis for the sGDML pilot.

Usage: python -I analyze.py <extracted-npz-root> <gpu-out-dir>... [--cpu <cpu-out-dir>]

Reads GenerativeQC stream records (<gpu-out>/<molecule>-<mode>/records.jsonl),
optional Psi4 DFOCC records (<cpu-out>/<chunk>/records.jsonl), the Psi4
conventional references in protocol/, and the published labels (converted
with the IT-calorie factors established in step 2).  Errors are in Eh and
Eh/Bohr.  "relative" energy error = error minus its per-(molecule, model)
mean, i.e. the error in configuration energy differences.
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EH_KCAL_IT = 2625.499639 / 4.1868
FORCE_IT = EH_KCAL_IT / 0.52917721067


def labels(root: str, mol: str) -> dict:
    out = {}
    for split in ("train", "test"):
        d = np.load(os.path.join(root, f"{mol}_ccsd_t", f"{mol}_ccsd_t-{split}.npz"), allow_pickle=False)
        for i in range(len(d["E"])):
            out[f"{split}:{i}"] = (float(d["E"][i, 0]) / EH_KCAL_IT, np.asarray(d["F"][i], dtype=np.float64) / FORCE_IT)
    return out


def read_jsonl(pattern: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as stream:
            rows += [json.loads(line) for line in stream if line.strip()]
    return rows


def stats(errors_e: list[float], errors_f: list[np.ndarray]) -> dict:
    e = np.asarray(errors_e)
    f = np.concatenate([x.ravel() for x in errors_f]) if errors_f else np.zeros(0)
    rel = e - e.mean() if len(e) else e
    return {
        "n": len(e),
        "E_mean": float(e.mean()) if len(e) else math.nan,
        "E_maxabs": float(np.abs(e).max()) if len(e) else math.nan,
        "Erel_maxabs": float(np.abs(rel).max()) if len(e) else math.nan,
        "Erel_rms": float(np.sqrt((rel**2).mean())) if len(e) else math.nan,
        "F_maxabs": float(np.abs(f).max()) if len(f) else math.nan,
        "F_rms": float(np.sqrt((f**2).mean())) if len(f) else math.nan,
    }


def main() -> None:
    args = sys.argv[1:]
    cpu_dirs = []
    if "--cpu" in args:
        k = args.index("--cpu")
        cpu_dirs, args = args[k + 1 :], args[:k]
    root, gpu_dirs = args[0], args[1:]
    conv_e, conv_scf = {}, {}
    for p in glob.glob(str(HERE / "protocol/records-v1/*ae_pk.json")):
        r = json.load(open(p))
        conv_e[(r["molecule"], r["sample"])] = r["total_energy"]
        conv_scf[(r["molecule"], r["sample"])] = r["scf_energy"]
    conv_f = {}
    for p in glob.glob(str(HERE / "protocol/grad-v1/*.json")):
        r = json.load(open(p))
        conv_f[(r["molecule"], r["sample"])] = np.asarray(r["forces_eh_per_bohr"])
    results = {}
    psi4_df = {}
    # Sample IDs ("split:i") repeat across molecules, so key Psi4 records by
    # (molecule, id); the molecule comes from each chunk's summary.json.
    for d in cpu_dirs:
        for chunk in sorted(glob.glob(os.path.join(d, "*", "summary.json"))):
            chunk_mol = json.load(open(chunk))["molecule"]
            for r in read_jsonl(os.path.join(os.path.dirname(chunk), "records.jsonl")):
                if r["status"] == "returned":
                    psi4_df[(chunk_mol, r["id"])] = r
    for mol in ("malonaldehyde", "benzene", "toluene", "ethanol"):
        lab = labels(root, mol)
        for mode in ("full_df", "corr_df"):
            rows = []
            for d in gpu_dirs:
                rows += [r for r in read_jsonl(os.path.join(d, f"{mol}-{mode}", "records.jsonl")) if r["role"] == "production"]
            ok = [r for r in rows if r["status"] == "returned"]
            if not rows:
                continue
            e_lab, f_lab, e_conv, f_conv, num, den = [], [], [], [], 0.0, 0.0
            agree_e, agree_f, ref_diff = [], [], []
            for r in ok:
                E = r["energy"]
                F = np.asarray(r["forces_eh_per_bohr"])
                le, lf = lab[r["id"]]
                e_lab.append(le - E)
                f_lab.append(lf - F)
                num += float((lf * F).sum())
                den += float((F * F).sum())
                if (mol, r["id"]) in conv_e:
                    e_conv.append(conv_e[(mol, r["id"])] - E)
                if (mol, r["id"]) in conv_scf and r.get("correlation"):
                    ref_diff.append(r["correlation"]["reference_energy"] - conv_scf[(mol, r["id"])])
                if (mol, r["id"]) in conv_f:
                    f_conv.append(conv_f[(mol, r["id"])] - F)
                if mode == "full_df" and (mol, r["id"]) in psi4_df:
                    p = psi4_df[(mol, r["id"])]
                    agree_e.append(p["energy"] - E)
                    agree_f.append(np.asarray(p["forces_eh_per_bohr"]) - F)
            results[f"{mol}/{mode}"] = {
                "sampled": len(rows),
                "returned": len(ok),
                "passed_qc": sum(1 for r in rows if r.get("passed")),
                "vs_label": stats(e_lab, f_lab),
                "label_force_slope_minus_1": num / den - 1 if den else math.nan,
                "vs_psi4_conventional": stats(e_conv, f_conv),
                "vs_psi4_dfocc": stats(agree_e, agree_f) if mode == "full_df" else None,
                "reference_energy_minus_psi4_pk_scf": ref_diff,
            }
    # Strict JSON: a statistic over an empty comparison set is null, not NaN.
    print(json.dumps(strict(results), indent=1, allow_nan=False))


def strict(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: strict(v) for k, v in value.items()}
    if isinstance(value, list):
        return [strict(v) for v in value]
    return value


if __name__ == "__main__":
    main()
