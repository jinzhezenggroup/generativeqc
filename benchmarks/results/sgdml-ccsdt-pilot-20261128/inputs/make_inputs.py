"""Build GPU/CPU stream inputs: basis snapshots, geometries (no labels) and ordered ID files.

Usage: PYTHONPATH=<repo>/python:<repo>/tools python make_inputs.py <extracted-npz-root> <manifest.json> <out-dir>
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from generativeqc_validation.correlation_df_oracle import basis_snapshot

ORBITAL = {"benzene": "cc-pvdz", "toluene": "cc-pvdz", "malonaldehyde": "cc-pvdz", "ethanol": "cc-pvtz"}
ELEMENTS = {"benzene": (1, 6), "toluene": (1, 6), "malonaldehyde": (1, 6, 8), "ethanol": (1, 6, 8)}


def main() -> None:
    root, manifest, out = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
    files = {}
    for mol, orbital in ORBITAL.items():
        tag = "".join({1: "H", 6: "C", 8: "O"}[z] for z in ELEMENTS[mol])
        for name in (orbital, orbital + "-jkfit"):
            path = out / "basis" / f"{name}-{tag}.json"
            if not path.exists():
                basis_snapshot(name, ELEMENTS[mol]).write(path)
            files.setdefault(mol, {})[name] = path.name
    geometries = {}
    for mol, entry in manifest["molecules"].items():
        data = {s: np.load(root / f"{mol}_ccsd_t" / f"{mol}_ccsd_t-{s}.npz", allow_pickle=False) for s in ("train", "test")}
        samples = {}
        for block in ("tune", "measure"):
            ids = []
            for row in entry["blocks"][block]:
                split, idx = row["id"].split(":")
                R = np.ascontiguousarray(data[split]["R"][int(idx)], dtype=np.float64)
                if hashlib.sha256(R.tobytes()).hexdigest() != row["coord_sha256"]:
                    raise ValueError(f"{mol} {row['id']}: coordinate hash mismatch")
                samples[row["id"]] = R.tolist()
                ids.append(row["id"])
            (out / f"{mol}-{block}.txt").write_text("\n".join(ids) + "\n")
        geometries[mol] = {"symbols": entry["symbols"], "basis": ORBITAL[mol], "basis_files": files[mol], "samples": samples}
    (out / "geometries.json").write_text(json.dumps(geometries, indent=1) + "\n")


if __name__ == "__main__":
    main()
