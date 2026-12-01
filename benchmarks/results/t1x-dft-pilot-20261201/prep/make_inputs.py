"""Export geometries and published labels for the frozen Transition1x manifest (run on qz CPU).

Writes, outside the repository:
- ``geometries.json``: per stream the symbols, the warm-up ID and, per sample
  ID (warm-up included), float64 Angstrom coordinates;
- ``labels.json``: per stream and sample ID the published energy (eV) and
  forces (eV/Angstrom), with the stored dtypes recorded;
- ``<block>-streams.txt``: the stream names of the block in manifest order;
- ``ids/<stream file name>.txt``: the ordered sample IDs of one stream;
- ``ids-protocol/<stream file name>.txt`` (tune streams): the reactant,
  product and transition-state samples plus the first five systematic
  samples, in published order, for the protocol discrimination runs.

Every exported coordinate block is checked against the manifest sha256.

Usage: python -I make_inputs.py Transition1x.h5 manifest.json OUT_DIR [BLOCK ...]
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

E_KEY, F_KEY = "wB97x_6-31G(d).energy", "wB97x_6-31G(d).forces"
PROTOCOL_SYSTEMATIC = 5


def stream_file(stream: str) -> str:
    return stream.replace("/", "__")


def main(h5_path: str, manifest_path: str, out_dir: str, *blocks: str) -> None:
    manifest = json.loads(Path(manifest_path).read_text())
    out = Path(out_dir)
    (out / "ids").mkdir(parents=True)
    (out / "ids-protocol").mkdir()
    geometries, labels = {}, {}
    with h5py.File(h5_path, "r") as handle:
        for block in blocks or ("tune", "measure"):
            names = []
            for entry in manifest["blocks"][block]:
                formula, rxn = entry["stream"].split("/")
                group = handle["data"][formula][rxn]
                x = np.ascontiguousarray(group["positions"][()], dtype=np.float64)
                e, f = group[E_KEY], group[F_KEY]
                samples, values, ids = {}, {}, []
                for row in entry["samples"]:
                    i = row["index"]
                    if hashlib.sha256(x[i].tobytes()).hexdigest() != row["coord_sha256"]:
                        raise ValueError(f"{row['id']}: coordinate hash differs from the manifest")
                    samples[row["id"]] = x[i].tolist()
                    values[row["id"]] = {"energy_ev": float(e[i]),
                                         "forces_ev_per_angstrom": np.asarray(f[i], dtype=np.float64).tolist(),
                                         "iteration": row["iteration"], "role": row["role"],
                                         "systematic": row["systematic"]}
                    ids.append(row["id"])
                if block == "tune":
                    # Protocol subset: the forced endpoint/transition-state samples and
                    # the first PROTOCOL_SYSTEMATIC systematic samples, in published order.
                    first = [r["id"] for r in entry["samples"] if r["systematic"]][:PROTOCOL_SYSTEMATIC]
                    keep = {r["id"] for r in entry["samples"] if r["role"] != "path"} | set(first)
                    (out / "ids-protocol" / f"{stream_file(entry['stream'])}.txt").write_text(
                        "\n".join(i for i in ids if i in keep) + "\n")
                warm = entry["warmup"]
                if hashlib.sha256(x[warm["index"]].tobytes()).hexdigest() != warm["coord_sha256"]:
                    raise ValueError(f"{warm['id']}: coordinate hash differs from the manifest")
                samples[warm["id"]] = x[warm["index"]].tolist()
                geometries[entry["stream"]] = {"symbols": entry["symbols"], "units": "angstrom",
                                               "block": block, "bin": entry["bin"], "warmup": warm["id"],
                                               "samples": samples}
                labels[entry["stream"]] = {"energy_dtype": str(e.dtype), "forces_dtype": str(f.dtype),
                                           "positions_dtype": str(group["positions"].dtype), "samples": values}
                (out / "ids" / f"{stream_file(entry['stream'])}.txt").write_text("\n".join(ids) + "\n")
                names.append(entry["stream"])
            (out / f"{block}-streams.txt").write_text("\n".join(names) + "\n")
    (out / "geometries.json").write_text(json.dumps(geometries) + "\n")
    (out / "labels.json").write_text(json.dumps(labels) + "\n")
    print("exported", {k: len(v["samples"]) for k, v in geometries.items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
