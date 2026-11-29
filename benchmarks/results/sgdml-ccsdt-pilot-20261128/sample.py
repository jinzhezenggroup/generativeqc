"""Build the fixed-seed sGDML CCSD(T) sample manifest.

Usage: python -I sample.py <extracted-npz-root> <archive-sha256.txt> <out.json>

The pool for each molecule is the published train split followed by the
published test split, in file order.  Exact duplicate geometries (identical
float64 coordinates) are removed, keeping the first occurrence.  A single
numpy PCG64 permutation per molecule (SeedSequence(SEED, spawn_key=(k,)))
is cut into disjoint blocks: tune (protocol reproduction and settings),
measure (accuracy and throughput; never used for tuning) and extension
(reserved for scaling up).  Labels are not written to the manifest.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SEED = 20261128
MOLECULES = ("benzene", "toluene", "malonaldehyde", "ethanol")
BLOCKS = (("tune", 10), ("measure", 50), ("extension", 500))
ELEMENT = {1: "H", 6: "C", 8: "O"}


def main() -> None:
    root, archive_hashes, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    manifest = {
        "schema": "sgdml-ccsdt-pilot-manifest/1",
        "seed": SEED,
        "numpy": np.__version__,
        "rule": __doc__.strip(),
        "archives": dict(
            reversed(line.split()) for line in archive_hashes.read_text().splitlines()
        ),
        "molecules": {},
    }
    for k, mol in enumerate(MOLECULES):
        ids, coords, files = [], [], {}
        z = None
        for split in ("train", "test"):
            path = root / f"{mol}_ccsd_t" / f"{mol}_ccsd_t-{split}.npz"
            with path.open("rb") as stream:
                files[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
            data = np.load(path, allow_pickle=False)
            if z is None:
                z = data["z"]
            elif not np.array_equal(z, data["z"]):
                raise ValueError(f"{mol}: atom order differs between splits")
            ids += [f"{split}:{i}" for i in range(len(data["R"]))]
            coords.append(np.ascontiguousarray(data["R"], dtype=np.float64))
        R = np.concatenate(coords)
        seen: dict[bytes, str] = {}
        keep, dropped = [], []
        for i, sample_id in enumerate(ids):
            key = R[i].tobytes()
            if key in seen:
                dropped.append({"id": sample_id, "duplicate_of": seen[key]})
            else:
                seen[key] = sample_id
                keep.append(i)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(SEED, spawn_key=(k,))))
        order = rng.permutation(len(keep))
        blocks, start = {}, 0
        for name, size in BLOCKS:
            rows = [keep[j] for j in order[start : start + size]]
            blocks[name] = [
                {"id": ids[i], "coord_sha256": hashlib.sha256(R[i].tobytes()).hexdigest()}
                for i in rows
            ]
            start += size
        manifest["molecules"][mol] = {
            "symbols": [ELEMENT[int(x)] for x in z],
            "npz_sha256": files,
            "published_count": len(ids),
            "unique_count": len(keep),
            "dropped_duplicates": dropped,
            "blocks": blocks,
        }
    out.write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
