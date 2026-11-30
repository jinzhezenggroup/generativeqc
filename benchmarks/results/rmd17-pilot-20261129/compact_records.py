"""Pack the original JSON streams or verify and extract the published records.

Usage: python -I compact_records.py {pack,extract} SOURCE DESTINATION

Pack writes only compacted evidence and its index, leaving the raw inputs
alone. Extract writes the analysis inputs to a new scratch directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
from pathlib import Path

RUN_ROOTS = (
    "measure-v1-g4pdefault",
    "measure-v1-main",
    "tune-v1",
    "tune-v2-g4pdefault",
    "tune-v2-main",
    "tune-v2-ref",
    "v2/measure-v2",
)
PACKED_JSON = ("manifest-v1.json", "protocol/records-v1/g4p-v1-analysis.json")
MEMBERS = ("records.jsonl", "summary.json")
SCHEMA = "rmd17-pilot-streams/1"


def identity(data: bytes) -> dict:
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def encode(value: object) -> bytes:
    return (json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n").encode()


def member_bytes(values: dict) -> dict[str, bytes]:
    return {
        "records.jsonl": b"".join(encode(row) for row in values["records"]),
        "summary.json": encode(values["summary"]),
    }


def write(root: Path, name: str, data: bytes) -> None:
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as handle:
        handle.write(data)


def protocol_summary(original: bytes) -> bytes:
    analysis = json.loads(original)
    for variant in analysis["variants"].values():
        for candidate in variant["candidates"].values():
            # On a two-structure cohort the mean offset and centered maximum
            # can expose the individual label energies alongside computed ones.
            del candidate["per_molecule"]
    return (json.dumps(analysis, indent=1, allow_nan=False) + "\n").encode()


def pack(source: Path, destination: Path) -> None:
    index = {"schema": SCHEMA, "files": {}, "bundles": {}}
    for name in PACKED_JSON:
        original = (source / name).read_bytes()
        expanded = protocol_summary(original) if name.startswith("protocol/") else original
        packed = lzma.compress(expanded, preset=9)
        write(destination, name + ".xz", packed)
        index["files"][name] = {
            "original": identity(original), "published": identity(packed), "expanded": identity(expanded),
        }
    for root in RUN_ROOTS:
        runs, entries = {}, {}
        for path in sorted((source / root).glob("*/summary.json")):
            original = {name: path.with_name(name).read_bytes() for name in MEMBERS}
            values = {
                "records": [json.loads(line) for line in original["records.jsonl"].splitlines()],
                "summary": json.loads(original["summary.json"]),
            }
            runs[path.parent.name] = values
            entries[path.parent.name] = {
                name: {"original": identity(original[name]), "published": identity(data)}
                for name, data in member_bytes(values).items()
            }
        if not runs:
            raise ValueError(f"{root}: no stream records found")
        name = f"{root}/streams.json.xz"
        packed = lzma.compress(encode(runs), preset=9)
        write(destination, name, packed)
        index["bundles"][root] = {"published": identity(packed), "runs": entries}
    write(destination, "streams.json", (json.dumps(index, indent=1) + "\n").encode())


def verified(data: bytes, expected: dict, name: str) -> bytes:
    if identity(data) != expected:
        raise ValueError(f"{name}: byte count or SHA-256 mismatch")
    return data


def extract(source: Path, destination: Path) -> None:
    index = json.loads((source / "streams.json").read_bytes())
    if index["schema"] != SCHEMA or set(index["bundles"]) != set(RUN_ROOTS):
        raise ValueError("unexpected stream index")
    for name in PACKED_JSON:
        entry = index["files"][name]
        packed = verified((source / (name + ".xz")).read_bytes(), entry["published"], name + ".xz")
        write(destination, name, verified(lzma.decompress(packed), entry["expanded"], name))
    for root in RUN_ROOTS:
        entry = index["bundles"][root]
        name = f"{root}/streams.json.xz"
        packed = verified((source / name).read_bytes(), entry["published"], name)
        runs = json.loads(lzma.decompress(packed))
        if runs.keys() != entry["runs"].keys():
            raise ValueError(f"{root}: run inventory differs from index")
        for run, values in runs.items():
            meta = values["summary"]
            if run != f"{meta['molecule']}-{meta['engine']}" or not run.replace("-", "").isalnum():
                raise ValueError(f"{root}: invalid run name {run!r}")
            for member, data in member_bytes(values).items():
                target = f"{root}/{run}/{member}"
                write(destination, target, verified(data, entry["runs"][run][member]["published"], target))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("pack", "extract"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir()
    operation = pack if args.command == "pack" else extract
    operation(args.source, args.destination)


if __name__ == "__main__":
    main()
