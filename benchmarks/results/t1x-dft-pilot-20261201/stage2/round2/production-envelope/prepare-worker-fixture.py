"""Stage only four counted, fitted tune configurations for the worker smoke."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import struct
import sys


MANIFEST_SHA = "de892a63c93977dfbff1095d31bfa58e0f5c4715aafcf866bd2377d0d249dddf"
WORKER_SHA = "8619baf35b4386dce74acd89f28ba0fb04f68c9667f2a679d6ba8539c7a2b2de"
GATE_SHA = "320a6ed68e92ff1ee5e11964fe0c2948bb641c6d938cc9c8d60a5e24a08ed2cd"
STREAM = "C6H12O/rxn5941"
IDS = tuple(f"t1x:{STREAM}:{i}" for i in (0, 9, 127, 292))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    project, worker, out = map(Path, sys.argv[1:])
    manifest_path = project / "prep-out/manifest-v3.json"
    gate_path = project / "work-wb97x-589b5c1/stream/gates-tune.json"
    for path, expected in ((manifest_path, MANIFEST_SHA), (gate_path, GATE_SHA), (worker, WORKER_SHA)):
        if digest(path) != expected:
            raise ValueError(f"registered checksum differs: {path}")
    blocks = json.loads(manifest_path.read_text())["blocks"]
    (tune,) = [row for row in blocks["tune"] if row["stream"] == STREAM]
    for block in ("measure", "extension"):
        if any(row["stream"] == STREAM or
               any(item["id"] in IDS for item in row["samples"]) for row in blocks[block]):
            raise ValueError(f"worker smoke overlaps the {block} manifest")
    registered = {row["id"]: row["coord_sha256"] for row in tune["samples"]}
    if not set(IDS) <= registered.keys():
        raise ValueError("worker fixture contains uncounted configurations")
    routes = {}
    for level in (3, 5):
        path = project / f"build-589b5c1/goal-round-1/routes-l{level}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        routes[level] = {r["id"]: r["route"] for r in rows
                         if r["stream"] == STREAM and r["role"] == "production" and r["id"] in IDS}
        if routes[level] != dict.fromkeys(IDS, "fitted"):
            raise ValueError(f"smoke cohort does not have fitted controls at L{level}")
    # Decode this one tune reaction from the frozen input dictionary. Never
    # deserialize or export a held-out reaction's geometry.
    text = (project / "inputs/t1x-v3/geometries.json").read_text()
    match = re.search(re.escape(json.dumps(STREAM)) + r":\s*", text)
    if not match:
        raise ValueError("registered tune reaction absent from frozen inputs")
    entry, _ = json.JSONDecoder().raw_decode(text, match.end())
    if entry["symbols"] != tune["symbols"] or entry["units"] != "angstrom":
        raise ValueError("worker smoke symbols or units differ from tune")
    selected = {}
    for sid in IDS:
        if sid == entry["warmup"]:
            raise ValueError("unregistered warm-up configuration")
        coords = entry["samples"][sid]
        data = b"".join(struct.pack("<3d", *xyz) for xyz in coords)
        if hashlib.sha256(data).hexdigest() != registered[sid]:
            raise ValueError(f"worker geometry differs from tune: {sid}")
        selected[sid] = coords
    out.mkdir()
    (out / "geometries.json").write_text(json.dumps({STREAM: dict(entry, samples=selected, warmup=None)}) + "\n")
    (out / "ids.txt").write_text("\n".join(IDS) + "\n")
    (out / "membership.json").write_text(json.dumps({
        "stream": STREAM, "ids": IDS, "coordinate_sha256": {sid: registered[sid] for sid in IDS},
        "measure_and_extension_overlap": 0, "routes": routes, "manifest_sha256": MANIFEST_SHA,
        "worker_sha256": WORKER_SHA, "gate_sha256": GATE_SHA,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
