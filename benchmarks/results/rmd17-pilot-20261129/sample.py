"""Build the fixed-seed rMD17 sample manifest (run on qz CPU).

Usage: python -I sample.py <npz_dir> <archive-md5-and-sha256.txt> <out.json>

The pool for each molecule is every configuration of its published npz file,
in file order, identified as ``rmd17:<row>``. Exact duplicate geometries
(identical float64 coordinates) would be removed keeping the first occurrence
(the inventory found none). One numpy PCG64 permutation per molecule
(SeedSequence(SEED, spawn_key=(k,)), k = position in MOLECULES) is cut into
disjoint blocks: tune (protocol reproduction and settings), measure (accuracy
and throughput; never used for tuning) and extension (reserved for scaling
up). The manifest keeps sample IDs and a sha256 of each float64 coordinate
block, not labels.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SEED = 20261129
MOLECULES = ("aspirin", "azobenzene", "benzene", "ethanol", "malonaldehyde",
             "naphthalene", "paracetamol", "salicylic", "toluene", "uracil")
BLOCKS = (("tune", 10), ("measure", 50), ("extension", 500))
ELEMENT = {1: "H", 6: "C", 7: "N", 8: "O"}


def main() -> None:
    root, archive_hashes, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    manifest = {
        "schema": "rmd17-pilot-manifest/1",
        "seed": SEED,
        "numpy": np.__version__,
        "rule": __doc__.strip(),
        "archive": archive_hashes.read_text().strip().splitlines(),
        "molecules": {},
    }
    for k, mol in enumerate(MOLECULES):
        path = root / f"rmd17_{mol}.npz"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()  # Python 3.10 on qz CPU
        with np.load(path, allow_pickle=False) as data:
            z = data["nuclear_charges"]
            R = np.ascontiguousarray(data["coords"], dtype=np.float64)
        seen: dict[bytes, int] = {}
        keep, dropped = [], []
        for i in range(len(R)):
            key = R[i].tobytes()
            if key in seen:
                dropped.append({"id": f"rmd17:{i}", "duplicate_of": f"rmd17:{seen[key]}"})
            else:
                seen[key] = i
                keep.append(i)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(SEED, spawn_key=(k,))))
        order = rng.permutation(len(keep))
        blocks, start = {}, 0
        for name, size in BLOCKS:
            rows = [keep[j] for j in order[start:start + size]]
            blocks[name] = [{"id": f"rmd17:{i}", "coord_sha256": hashlib.sha256(R[i].tobytes()).hexdigest()}
                            for i in rows]
            start += size
        manifest["molecules"][mol] = {
            "symbols": [ELEMENT[int(x)] for x in z],
            "npz": path.name, "npz_sha256": digest,
            "published_count": int(len(R)), "unique_count": len(keep),
            "dropped_duplicates": dropped, "blocks": blocks,
        }
        print(mol, len(R), len(keep), [len(v) for v in blocks.values()])
    out.write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
