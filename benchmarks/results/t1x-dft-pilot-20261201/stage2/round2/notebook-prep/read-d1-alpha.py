"""Read the matched-density audit files before advancing to the next fixture."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


def hash_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    root, sid, level = sys.argv[1:]
    root = Path(root)
    receipt = json.loads((root / "action.json").read_text())
    expected_ao_pairs = tuple(
        (a, b) for a in range(3) for b in range(a + 1)
    )
    classes = [
        (*bra, *ket)
        for i, bra in enumerate(expected_ao_pairs) for ket in expected_ao_pairs[: i + 1]
    ]
    mask = receipt["rys_class_mask"]
    if mask <= 0 or mask >> len(classes):
        raise ValueError(f"unexpected launched Rys class mask {mask:#x}")
    launched = []
    for i, numbers in enumerate(classes):
        if not (mask & (1 << i)):
            continue
        components = 1
        for angular in numbers:
            components *= (angular + 1) * (angular + 2) // 2
        kernel = ("small" if components <= 16 else "subwarp" if components <= 81
                  else "warp" if components <= 360 else "cta")
        launched.append({"class": "".join("spd"[n] for n in numbers), "kernel": kernel})
    for label in ("canonical", "rys"):
        receipt[f"{label}_density_sha256"] = hash_file(root / f"action.{label}-density.bin")
    receipt.update(id=sid, level=int(level), rys_kernel_classes=launched)
    print(json.dumps(receipt, indent=2, allow_nan=False), flush=True)
    if receipt["canonical_density_sha256"] != receipt["rys_density_sha256"]:
        raise ValueError("operator test densities differ")
    if receipt["missing"]:
        raise ValueError(f"{receipt['missing']} canonical AO quartets were not visited by Rys")
    retained = receipt["canonical_retained"]
    if (retained != receipt["canonical_recurrence_evaluations"]
            or receipt["canonical_values_visited"] < retained
            or receipt["rys_retained"] != retained + receipt["extra"]):
        raise ValueError("independent canonical predicate and device work inventory differ")


if __name__ == "__main__":
    main()
