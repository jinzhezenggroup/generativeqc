"""Export tune + measure geometries and labels for the frozen rMD17 manifest (run on qz CPU).

Writes, outside the repository: geometries.json (symbols, Angstrom coordinates
per sample ID), labels.json (published kcal/mol and kcal/mol/Angstrom values per
sample ID) and ordered ID files <molecule>-{tune,measure}.txt in manifest order.
Every exported coordinate block is checked against the manifest sha256.

Usage: python -I make_inputs.py <npz_dir> <manifest.json> <out_dir>
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def main(npz_dir: str, manifest_path: str, out_dir: str) -> None:
    manifest = json.loads(Path(manifest_path).read_text())
    out = Path(out_dir)
    out.mkdir()
    geometries, labels = {}, {}
    for mol, entry in manifest["molecules"].items():
        with np.load(Path(npz_dir) / entry["npz"], allow_pickle=False) as data:
            R = np.ascontiguousarray(data["coords"], dtype=np.float64)
            E, F = data["energies"], data["forces"]
        samples, values = {}, {}
        for block in ("tune", "measure"):
            ids = []
            for row in entry["blocks"][block]:
                i = int(row["id"].split(":")[1])
                if hashlib.sha256(R[i].tobytes()).hexdigest() != row["coord_sha256"]:
                    raise ValueError(f"{mol} {row['id']}: coordinate hash differs from the manifest")
                samples[row["id"]] = R[i].tolist()
                values[row["id"]] = {"energy_kcal_per_mol": float(E[i]),
                                     "forces_kcal_per_mol_per_angstrom": F[i].tolist()}
                ids.append(row["id"])
            (out / f"{mol}-{block}.txt").write_text("\n".join(ids) + "\n")
        geometries[mol] = {"symbols": entry["symbols"], "units": "angstrom", "samples": samples}
        labels[mol] = values
    (out / "geometries.json").write_text(json.dumps(geometries) + "\n")
    (out / "labels.json").write_text(json.dumps(labels) + "\n")
    print("exported", {m: len(v["samples"]) for m, v in geometries.items()})


if __name__ == "__main__":
    main(*sys.argv[1:4])
