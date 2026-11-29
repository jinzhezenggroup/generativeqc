"""Compare Psi4 conventional CCSD(T) forces with the published sGDML force labels.

Usage: python -I compare_forces.py <extracted-npz-root> <gradient-records-dir>
Prints the least-squares implied conversion factor (label kcal/mol/A per Eh/Bohr)
and component residuals after converting with each candidate factor.
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

BOHR = 0.52917721067  # Angstrom, CODATA 2014 (Psi4 1.10.2 / qcelemental)
EH_KJ = 2625.499639  # kJ/mol per Eh, CODATA 2014
CANDIDATES = {
    "thermochemical cal (4.184 J)": EH_KJ / 4.184 / BOHR,
    "IT cal (4.1868 J)": EH_KJ / 4.1868 / BOHR,
    "IT cal, Bohr 0.529177 A": EH_KJ / 4.1868 / 0.529177,
}


def main() -> None:
    root, records = sys.argv[1], sys.argv[2]
    for path in sorted(glob.glob(os.path.join(records, "*.json"))):
        r = json.load(open(path))
        split, idx = r["sample"].split(":")
        data = np.load(os.path.join(root, f"{r['molecule']}_ccsd_t", f"{r['molecule']}_ccsd_t-{split}.npz"), allow_pickle=False)
        fl = np.asarray(data["F"][int(idx)], dtype=np.float64)
        fp = np.asarray(r["forces_eh_per_bohr"], dtype=np.float64)
        s = float((fl * fp).sum() / (fp * fp).sum())
        print(f"{r['molecule']} {r['sample']}: implied factor {s:.9f} (kcal/mol/A per Eh/Bohr); wall {r['wall_seconds']:.0f} s; maxrss {r.get('max_rss_kib', 0)/2**20:.1f} GiB")
        print(f"   max|F| {np.abs(fp).max():.4e} Eh/Bohr; psi4 net force {np.abs(fp.sum(0)).max():.2e} Eh/Bohr")
        for name, c in CANDIDATES.items():
            d = fl / c - fp
            print(f"   {name:30s} factor {c:.6f}: max|dF| {np.abs(d).max():.3e} Eh/Bohr  rms {np.sqrt((d*d).mean()):.3e}")


if __name__ == "__main__":
    main()
