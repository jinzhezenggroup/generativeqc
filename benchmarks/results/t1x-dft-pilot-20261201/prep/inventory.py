"""Inventory the published Transition1x HDF5 file (run on qz CPU).

Usage: python -I inventory.py Transition1x.h5 OUTPUT.json

The file layout (Schreiner et al., Sci. Data 9, 779 (2022); author repository
gitlab.com/matschreiner/Transition1x, scripts/combine_dbs.py) is
``/data/<formula>/<rxnNNNN>/`` with datasets ``atomic_numbers`` (m,),
``positions`` (n, m, 3), ``wB97x_6-31G(d).energy`` (n,) and
``wB97x_6-31G(d).forces`` (n, m, 3), plus one-configuration child groups
``reactant``, ``transition_state`` and ``product``. ``/train``, ``/val`` and
``/test`` hold per-formula links into ``/data``.

The output keeps identifiers and counts only: per reaction the formula, the
reaction key, atom and configuration counts, structural checks and the
position of the endpoint and transition-state configurations inside the
ordered array. It holds no coordinates, energies or forces.

Checks per reaction:
- shapes and dtypes of the four datasets;
- finiteness of positions, energies and forces;
- ``n == 10 + 8 k``: the first saved NEB iteration holds 10 images and each
  later one the 8 interior images (combine_dbs.py);
- where the ``reactant`` / ``product`` / ``transition_state`` child positions
  occur in the ordered array (exact float match);
- exact duplicate coordinate blocks inside the reaction.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

E_KEY, F_KEY = "wB97x_6-31G(d).energy", "wB97x_6-31G(d).forces"
CHILDREN = ("reactant", "transition_state", "product")


def file_digests(path: Path) -> dict:
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            md5.update(block)
            sha.update(block)
    return {"bytes": path.stat().st_size, "md5": md5.hexdigest(), "sha256": sha.hexdigest()}


def match_rows(block: np.ndarray, rows: np.ndarray) -> list[int]:
    """Indices i with rows[i] exactly equal to ``block`` (same dtype bytes)."""
    target = np.ascontiguousarray(block).tobytes()
    return [i for i in range(len(rows)) if np.ascontiguousarray(rows[i]).tobytes() == target]


def main(h5_path: str, output: str) -> None:
    path = Path(h5_path)
    out: dict = {"schema": "t1x-dft-pilot-inventory/1", "file": path.name, **file_digests(path),
                 "numpy": np.__version__, "h5py": h5py.__version__}
    reactions, dtypes, problems = [], Counter(), []
    with h5py.File(path, "r") as handle:
        out["top_level"] = sorted(handle.keys())
        split_of: dict[str, str] = {}
        for split in ("train", "val", "test"):
            if split in handle:
                for formula in handle[split]:
                    if formula in split_of:
                        problems.append(f"formula {formula} in two splits")
                    split_of[formula] = split
        data = handle["data"]
        for formula in sorted(data):
            for rxn in sorted(data[formula]):
                group = data[formula][rxn]
                z = group["atomic_numbers"][()]
                x = group["positions"][()]
                e = group[E_KEY][()]
                f = group[F_KEY][()]
                n, m = x.shape[0], x.shape[1]
                for name, array in (("atomic_numbers", z), ("positions", x), ("energy", e), ("forces", f)):
                    dtypes[f"{name}:{array.dtype}"] += 1
                ok_shape = x.shape == (n, m, 3) and f.shape == (n, m, 3) and e.shape == (n,) and z.shape == (m,)
                finite = bool(np.isfinite(x).all() and np.isfinite(e).all() and np.isfinite(f).all())
                unique = len({np.ascontiguousarray(x[i]).tobytes() for i in range(n)})
                row = {"formula": formula, "rxn": rxn, "split": split_of.get(formula),
                       "natoms": int(m), "heavy_atoms": int((z > 1).sum()),
                       "elements": sorted({int(v) for v in z}),
                       "electrons": int(z.sum()), "configurations": int(n),
                       "n_minus_10_mod_8": int((n - 10) % 8), "saved_iterations": int(1 + (n - 10) // 8),
                       "shape_ok": bool(ok_shape), "finite": finite,
                       "unique_coordinate_blocks": int(unique),
                       "keys": sorted(k for k in group if k not in CHILDREN)}
                for child in CHILDREN:
                    if child not in group:
                        row[f"{child}_index"] = None
                        problems.append(f"{formula}/{rxn}: no {child}")
                        continue
                    sub = group[child]
                    cx = sub["positions"][()]
                    hits = match_rows(cx[0], x)
                    row[f"{child}_index"] = hits
                    row[f"{child}_keys"] = sorted(sub.keys())
                    if hits:
                        ce = float(sub[E_KEY][()][0])
                        row[f"{child}_energy_matches"] = bool(any(float(e[i]) == ce for i in hits))
                row["argmax_energy_last_iteration"] = int(n - 8 + int(np.argmax(e[-8:]))) if n >= 18 else None
                reactions.append(row)
            print(formula, len(data[formula]), flush=True)
    counts = np.array([r["configurations"] for r in reactions])
    out["dtypes"] = dict(dtypes)
    out["reactions_total"] = len(reactions)
    out["configurations_total"] = int(counts.sum())
    out["formulas_total"] = len({r["formula"] for r in reactions})
    out["per_split"] = {
        split: {"formulas": len({r["formula"] for r in reactions if r["split"] == split}),
                "reactions": sum(1 for r in reactions if r["split"] == split),
                "configurations": int(sum(r["configurations"] for r in reactions if r["split"] == split))}
        for split in ("train", "val", "test", None)}
    out["configurations_per_reaction"] = {
        "min": int(counts.min()), "p10": float(np.quantile(counts, 0.1)), "median": float(np.median(counts)),
        "mean": float(counts.mean()), "p90": float(np.quantile(counts, 0.9)), "max": int(counts.max())}
    out["natoms_histogram"] = {str(k): v for k, v in sorted(Counter(r["natoms"] for r in reactions).items())}
    out["heavy_atoms_histogram"] = {str(k): v for k, v in sorted(Counter(r["heavy_atoms"] for r in reactions).items())}
    out["elements"] = sorted({z for r in reactions for z in r["elements"]})
    out["odd_electron_reactions"] = sum(1 for r in reactions if r["electrons"] % 2)
    out["all_finite"] = all(r["finite"] for r in reactions)
    out["all_shapes_ok"] = all(r["shape_ok"] for r in reactions)
    out["n_is_10_plus_8k"] = sum(1 for r in reactions if r["n_minus_10_mod_8"] == 0)
    out["reactions_with_duplicate_blocks"] = sum(1 for r in reactions if r["unique_coordinate_blocks"] != r["configurations"])
    out["reactant_at_index_0"] = sum(1 for r in reactions if r.get("reactant_index") and 0 in r["reactant_index"])
    out["product_at_index_9"] = sum(1 for r in reactions if r.get("product_index") and 9 in r["product_index"])
    out["ts_in_last_iteration"] = sum(
        1 for r in reactions if r.get("transition_state_index")
        and any(i >= r["configurations"] - 8 for i in r["transition_state_index"]))
    out["ts_is_argmax_of_last_iteration"] = sum(
        1 for r in reactions if r.get("transition_state_index")
        and r["argmax_energy_last_iteration"] in r["transition_state_index"])
    out["problems"] = problems
    out["reactions"] = reactions
    Path(output).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "reactions"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
