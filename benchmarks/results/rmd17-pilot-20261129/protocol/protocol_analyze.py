"""Identify the rMD17 unit factors and the closest protocol variant (run on qz CPU).

Inputs: protocol JSON lines (energy in Eh, forces in Eh/Bohr per sample and
variant) and the exported labels (kcal/mol, kcal/mol/Angstrom).

1. Implied factors from the data alone, per variant: the energy factor is the
   mean of label / computed energy over samples (the absolute energies are
   about -1e5 kcal/mol, so this is sensitive to ~1e-7 relative); the force
   factor is the least-squares slope through the origin of label force
   components on computed components (kcal/mol/Angstrom per Eh/Bohr).
2. For each candidate (kcal/mol per Eh, Angstrom per Bohr) pair, calculate
   the largest offset-removed energy deviation and maximum absolute and RMS
   force component deviations for each molecule. Retain the largest of each
   statistic across molecules.

Usage: python -I protocol_analyze.py PROTOCOL.jsonl LABELS.json OUTPUT.json
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

CANDIDATES = {
    "codata2014": (627.509474, 0.52917721067),
    "codata2018": (627.5094740631, 0.529177210903),
    "codata2010-bohr+627.509474": (627.509474, 0.52917721092),
    "rounded-627.509": (627.509, 0.52917721067),
    "rounded-627.5095": (627.5095, 0.52917721067),
    "codata2006-627.509469": (627.509469, 0.52917720859),
}


def main(protocol: str, labels_path: str, output: str) -> None:
    rows = [json.loads(line) for line in Path(protocol).read_text().splitlines() if line.strip()]
    labels = json.loads(Path(labels_path).read_text())
    by_variant = collections.defaultdict(list)
    for r in rows:
        by_variant[r["variant"]].append(r)
    out = {"variants": {}}
    for variant, items in sorted(by_variant.items()):
        ratios, lab_f, our_f = [], [], []
        for r in items:
            lab = labels[r["molecule"]][r["id"]]
            ratios.append(lab["energy_kcal_per_mol"] / r["energy_hartree"])
            lab_f.append(np.asarray(lab["forces_kcal_per_mol_per_angstrom"]).ravel())
            our_f.append(np.asarray(r["forces_hartree_per_bohr"]).ravel())
        lf, of = np.concatenate(lab_f), np.concatenate(our_f)
        implied = {"energy_factor_mean": float(np.mean(ratios)), "energy_factor_std": float(np.std(ratios)),
                   "force_factor_slope": float(lf @ of / (of @ of)), "samples": len(items)}
        cands = {}
        for name, (fe, a0) in CANDIDATES.items():
            per_mol = {}
            mols = collections.defaultdict(list)
            for r in items:
                mols[r["molecule"]].append(r)
            for mol, rs in mols.items():
                de = np.array([labels[mol][r["id"]]["energy_kcal_per_mol"] / fe - r["energy_hartree"] for r in rs])
                df = np.concatenate([np.asarray(labels[mol][r["id"]]["forces_kcal_per_mol_per_angstrom"]).ravel() * a0 / fe
                                     - np.asarray(r["forces_hartree_per_bohr"]).ravel() for r in rs])
                centered = de - de.mean()
                per_mol[mol] = {"energy_dev_max_eh": float(np.abs(centered).max()),
                                "force_dev_max_eh_bohr": float(np.abs(df).max()),
                                "force_dev_rms_eh_bohr": float(np.sqrt((df ** 2).mean()))}
            cands[name] = {"implied_force_factor": fe / a0,
                           "worst": {k: max(v[k] for v in per_mol.values())
                                     for k in ("energy_dev_max_eh", "force_dev_max_eh_bohr", "force_dev_rms_eh_bohr")}}
        out["variants"][variant] = {"implied": implied, "candidates": cands}
        print(variant, json.dumps(implied))
        for name, c in cands.items():
            print("   ", f"{name:28s} f/a0={c['implied_force_factor']:.6f}", json.dumps(c["worst"]))
    Path(output).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
