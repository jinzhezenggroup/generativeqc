"""Re-measurement on F. Check that an input directory carries exactly the registered block.

The checks are the registered gate's `verify_inputs`, applied to the measure, extension or tune
block of `manifest-v3.json` (sha256 de892a63...). No structure is computed. In addition, each
stream's warm-up ID and coordinates must be the manifest's warm-up. With `--short-of DIR` the block
must be `tune` and each stream's IDs must be the first three protocol IDs in DIR/ids-protocol, which
is how the start-up and thread steps' short inputs were written (remote/make_input_variants.sh).

Usage: python -I verify-block-inputs.py MANIFEST.json INPUT_DIR BLOCK [--short-of FULL_INPUT_DIR]
"""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

MANIFEST_SHA = "de892a63c93977dfbff1095d31bfa58e0f5c4715aafcf866bd2377d0d249dddf"
EXPECTED_STREAMS = {"measure": 60, "extension": 48, "tune": 12}


def main():
    manifest_path, inputs, block, *rest = sys.argv[1:]
    manifest_path, inputs = Path(manifest_path), Path(inputs)
    short_of = None
    if rest:
        if len(rest) != 2 or rest[0] != "--short-of" or block != "tune":
            raise ValueError("usage: MANIFEST INPUT_DIR BLOCK [--short-of FULL_INPUT_DIR] (tune only)")
        short_of = Path(rest[1])
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != MANIFEST_SHA:
        raise ValueError("manifest differs from the registered manifest-v3.json")
    manifest = json.loads(manifest_path.read_text())
    targets = manifest["blocks"][block]
    if len(targets) != EXPECTED_STREAMS[block]:
        raise ValueError(f"{block}: {len(targets)} streams")
    if (inputs / f"{block}-streams.txt").read_text().split() != [row["stream"] for row in targets]:
        raise ValueError(f"{block} stream list differs from manifest order")
    geometries = json.loads((inputs / "geometries.json").read_text())
    counted = 0
    for row in targets:
        stream = row["stream"]
        geometry = geometries[stream]
        samples = row["samples"]
        name = f"{stream.replace('/', '__')}.txt"
        ids = (inputs / "ids" / name).read_text().split()
        if short_of is None:
            expected = [sample["id"] for sample in samples]
        else:
            expected = (short_of / "ids-protocol" / name).read_text().split()[:3]
            by_id = {sample["id"]: sample for sample in samples}
            if len(expected) != 3 or any(sid not in by_id for sid in expected):
                raise ValueError(f"{stream} protocol IDs are not counted manifest samples")
            samples = [by_id[sid] for sid in expected]
        if ids != expected or len(set(ids)) != len(ids):
            raise ValueError(f"{stream} counted IDs differ from the manifest")
        if geometry["symbols"] != row["symbols"] or geometry["units"] != "angstrom":
            raise ValueError(f"{stream} geometry metadata differs from the manifest")
        warmup = row["warmup"]
        if geometry["warmup"] != warmup["id"] or warmup["id"] in ids:
            raise ValueError(f"{stream} warm-up structure differs from the manifest or is counted")
        wcoords = geometry["samples"][warmup["id"]]
        wpayload = b"".join(struct.pack("<3d", *xyz) for xyz in wcoords)
        if len(wcoords) != len(row["symbols"]) or hashlib.sha256(wpayload).hexdigest() != warmup["coord_sha256"]:
            raise ValueError(f"{stream} warm-up coordinates differ from the manifest")
        for sample in samples:
            sid = sample["id"]
            coords = geometry["samples"][sid]
            if len(coords) != len(row["symbols"]):
                raise ValueError(f"{sid} invalid counted geometry")
            if any(len(xyz) != 3 or not all(map(math.isfinite, xyz)) for xyz in coords):
                raise ValueError(f"{sid} invalid Cartesian coordinates")
            payload = b"".join(struct.pack("<3d", *xyz) for xyz in coords)
            if hashlib.sha256(payload).hexdigest() != sample["coord_sha256"]:
                raise ValueError(f"{sid} coordinate hash differs from manifest")
            counted += 1
    print(json.dumps({"block": block, "short_of": str(short_of) if short_of else None,
                      "streams": len(targets), "counted": counted, "inputs": str(inputs)}))


if __name__ == "__main__":
    main()
