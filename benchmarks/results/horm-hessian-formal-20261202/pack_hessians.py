"""Pack the raw Hessians of the formal rerun into one typed float64 NPY per molecule, XZ-compressed.

Usage: python pack_hessians.py <raw task dir> <out dir>
Writes <out>/hessians/<id>.npy.xz, each an NPY of shape (k, 3N, 3N) in Eh/bohr^2, and <out>/hessians.json.xz. Rows
follow STAGES (execution order) and then call order; the index names each row's original file and its SHA-256.
Every row is checked to reproduce the original array bytes exactly.
"""
import hashlib
import io
import json
import lzma
import sys
from pathlib import Path

import numpy as np

root, out = Path(sys.argv[1]), Path(sys.argv[2])
(out / "hessians").mkdir(parents=True, exist_ok=False)
STAGES = ["gqc-r1", "g4p193-r1", "g4p190-r1", "g4p193-r2", "g4p190-r2", "gqc-r2", "g4p190-r3", "gqc-r3", "g4p193-r3"]
IDS = "946,946,36160,13661,15585,12819,17773,13400,36298,24151,6836,14529,37370,29472,47464,10055,6482".split(",")
xz = lambda b: lzma.compress(b, preset=9 | lzma.PRESET_EXTREME)
sha = lambda b: hashlib.sha256(b).hexdigest()
rows, arrays = {}, {}
for st in STAGES:
    for k, sid in enumerate(IDS):
        raw = (root / "stages" / st / f"H-{sid}-call{k}.npy").read_bytes()
        a = np.load(io.BytesIO(raw), allow_pickle=False)
        if a.dtype != np.float64 or a.ndim != 2 or a.shape[0] != a.shape[1]:
            raise ValueError(f"unexpected array {st}/{sid}/{k}: {a.dtype} {a.shape}")
        arrays.setdefault(sid, []).append(a)
        rows.setdefault(sid, []).append({"stage": st, "file": f"H-{sid}-call{k}.npy", "sha256": sha(raw)})
index = {"layout": "hessians/<id>.npy.xz is the XZ of a float64 NPY of shape (k, 3N, 3N), Eh/bohr^2 in Bohr "
                   "coordinates, unsymmetrized as written by the Job. Row i is the array rows[i] names; sha256 is that "
                   "original .npy file's. Written by pack_hessians.py.",
         "molecules": {}}
for sid, arrs in arrays.items():
    buf = io.BytesIO()
    np.save(buf, np.stack(arrs), allow_pickle=False)
    npy = buf.getvalue()
    packed = xz(npy)
    back = np.load(io.BytesIO(lzma.decompress(packed)), allow_pickle=False)
    for i, a in enumerate(arrs):
        if back[i].tobytes() != a.tobytes():
            raise ValueError(f"row {i} of {sid} does not reproduce its array")
    (out / "hessians" / f"{sid}.npy.xz").write_bytes(packed)
    index["molecules"][sid] = {"file": f"hessians/{sid}.npy.xz", "shape": list(back.shape), "dtype": "float64",
                               "npy_sha256": sha(npy), "xz_sha256": sha(packed), "rows": rows[sid]}
(out / "hessians.json.xz").write_bytes(xz((json.dumps(index, separators=(",", ":")) + "\n").encode()))
print(sum(len(v) for v in rows.values()), "arrays in", len(arrays), "files")
