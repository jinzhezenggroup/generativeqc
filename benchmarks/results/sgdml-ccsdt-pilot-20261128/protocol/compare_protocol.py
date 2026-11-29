"""Compare Psi4 protocol-variant energies with the published sGDML labels.

Usage: python -I compare_protocol.py <extracted-npz-root> <records-dir>
Labels are read from the verified npz files at run time (not stored here).
"""

from __future__ import annotations

import glob
import json
import os
import sys
from itertools import combinations

import numpy as np

KCAL = 2625.499639 / 4.1868  # IT calorie: the labels' kcal/mol per Eh (README, Step 2)
KCAL_THERMO = 627.509474  # thermochemical calorie, shown only as the rejected candidate


def label(root: str, mol: str, sample: str) -> float:
    split, idx = sample.split(":")
    data = np.load(os.path.join(root, f"{mol}_ccsd_t", f"{mol}_ccsd_t-{split}.npz"), allow_pickle=False)
    return float(data["E"][int(idx), 0])


def main() -> None:
    root, records = sys.argv[1], sys.argv[2]
    rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(records, "*.json")))]
    by = {}
    for r in rows:
        by.setdefault((r["molecule"], r["variant"]), {})[r["sample"]] = r
    print(f"{'molecule':14s} {'variant':6s} {'sample':10s} {'E_psi4/Eh':>18s} {'label-psi4/Eh':>14s} {'kcal/mol':>11s} {'label/psi4 ratio-1 (thermo cal)':>33s} {'frz':>3s} {'wall/s':>7s}")
    for (mol, variant), samples in sorted(by.items()):
        for sample, r in samples.items():
            e = r["total_energy"]
            lab = label(root, mol, sample)
            d = lab / KCAL - e
            print(f"{mol:14s} {variant:6s} {sample:10s} {e:18.10f} {d:14.3e} {d*KCAL:11.5f} {lab/(e*KCAL_THERMO)-1:33.3e} {r['frozen_docc']:3d} {r['wall_seconds']:7.1f}")
        for a, b in combinations(sorted(samples), 2):
            drel = (label(root, mol, a) - label(root, mol, b)) / KCAL - (samples[a]["total_energy"] - samples[b]["total_energy"])
            print(f"{'':14s} {variant:6s} relative {a}-{b}: label-psi4 = {drel:.3e} Eh ({drel*KCAL:.2e} kcal/mol)")


if __name__ == "__main__":
    main()
