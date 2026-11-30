"""Inventory rMD17 NPZ file identities, array metadata, counts and finiteness.

Coordinate uniqueness is checked at 1e-8 Å. The finiteness flag covers the
revised coordinates, energies and forces. Arrays are loaded without pickle.

Usage: python -I inventory.py NPZ_DIR OUTPUT.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

KEYS = ("nuclear_charges", "coords", "energies", "forces", "old_indices", "old_energies", "old_forces")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def main(npz_dir: str, output: str) -> None:
    out = {"files": {}}
    for path in sorted(Path(npz_dir).glob("rmd17_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files}
        missing = [k for k in KEYS if k not in arrays]
        z, x, e, f = (arrays[k] for k in ("nuclear_charges", "coords", "energies", "forces"))
        n = len(e)
        rounded = np.round(x.reshape(n, -1), 8)
        unique = len({row.tobytes() for row in rounded})
        old = arrays["old_indices"]
        out["files"][path.name] = {
            "sha256": sha(path), "keys": sorted(arrays), "missing": missing,
            "shapes": {k: list(v.shape) for k, v in arrays.items()},
            "dtypes": {k: str(v.dtype) for k, v in arrays.items()},
            "natoms": int(len(z)), "configurations": n,
            "unique_coordinate_sets_1e-8A": unique,
            "unique_old_indices": int(len(np.unique(old))),
            "finite": bool(np.isfinite(x).all() and np.isfinite(e).all() and np.isfinite(f).all()),
        }
        print(path.name, n, len(z), unique, out["files"][path.name]["finite"])
    Path(output).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
