"""Re-measurement on F. Check that an input directory carries exactly the registered block.

The checks are the registered gate's `verify_inputs`, applied to the measure, extension or tune
block of `manifest-v3.json` (sha256 de892a63...). No structure is computed.

Usage: python -I verify-block-inputs.py MANIFEST.json INPUT_DIR BLOCK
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
    manifest_path, inputs, block = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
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
        ids = (inputs / "ids" / f"{stream.replace('/', '__')}.txt").read_text().split()
        if ids != [sample["id"] for sample in samples] or len(set(ids)) != len(ids):
            raise ValueError(f"{stream} counted IDs differ from the manifest")
        if geometry["symbols"] != row["symbols"] or geometry["units"] != "angstrom":
            raise ValueError(f"{stream} geometry metadata differs from the manifest")
        if geometry["warmup"] not in geometry["samples"] or geometry["warmup"] in ids:
            raise ValueError(f"{stream} warm-up structure missing or counted")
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
    print(json.dumps({"block": block, "streams": len(targets), "counted": counted,
                      "inputs": str(inputs)}))


if __name__ == "__main__":
    main()
