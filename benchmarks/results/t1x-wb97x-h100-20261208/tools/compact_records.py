"""Pack run_streams.py output roots into compressed bundles, or extract them again.

Usage:
  python -I compact_records.py pack SOURCE_ROOT DESTINATION RUN_ROOT [RUN_ROOT ...]
  python -I compact_records.py extract SOURCE DESTINATION

Adapted from benchmarks/results/rmd17-pilot-20261129/compact_records.py
(042126b5f). Pack reads ``SOURCE_ROOT/<RUN_ROOT>/*/{records.jsonl,summary.json}``
and ``runs.json`` and writes ``DESTINATION/<RUN_ROOT>/streams.json.xz`` and
``runs.json`` plus one ``streams.json`` index with byte counts and SHA-256 of
every original and packed member. Raw inputs are left alone. Extract verifies
the index and restores the per-stream files for the analysis scripts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
from pathlib import Path

MEMBERS = ("records.jsonl", "summary.json")
SCHEMA = "t1x-dft-pilot-streams/1"


def identity(data: bytes) -> dict:
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def encode(value: object) -> bytes:
    return (json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n").encode()


def member_bytes(values: dict) -> dict[str, bytes]:
    return {"records.jsonl": b"".join(encode(row) for row in values["records"]),
            "summary.json": encode(values["summary"])}


def write(root: Path, name: str, data: bytes) -> None:
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as handle:
        handle.write(data)


def pack(source: Path, destination: Path, roots: list[str]) -> None:
    index = {"schema": SCHEMA, "bundles": {}}
    for root in roots:
        runs, entries = {}, {}
        for path in sorted((source / root).glob("*/summary.json")):
            original = {name: path.with_name(name).read_bytes() for name in MEMBERS}
            values = {"records": [json.loads(line) for line in original["records.jsonl"].splitlines()],
                      "summary": json.loads(original["summary.json"])}
            runs[path.parent.name] = values
            entries[path.parent.name] = {
                name: {"original": identity(original[name]), "published": identity(data)}
                for name, data in member_bytes(values).items()}
        if not runs:
            raise ValueError(f"{root}: no stream records found")
        packed = lzma.compress(encode(runs), preset=9)
        write(destination, f"{root}/streams.json.xz", packed)
        run_list = (source / root / "runs.json").read_bytes()
        write(destination, f"{root}/runs.json", run_list)
        index["bundles"][root] = {"published": identity(packed), "runs_json": identity(run_list), "runs": entries}
    write(destination, "streams.json", (json.dumps(index, indent=1) + "\n").encode())


def verified(data: bytes, expected: dict, name: str) -> bytes:
    if identity(data) != expected:
        raise ValueError(f"{name}: byte count or SHA-256 mismatch")
    return data


def extract(source: Path, destination: Path) -> None:
    index = json.loads((source / "streams.json").read_bytes())
    if index["schema"] != SCHEMA:
        raise ValueError("unexpected stream index")
    for root, entry in index["bundles"].items():
        name = f"{root}/streams.json.xz"
        runs = json.loads(lzma.decompress(verified((source / name).read_bytes(), entry["published"], name)))
        if runs.keys() != entry["runs"].keys():
            raise ValueError(f"{root}: run inventory differs from index")
        for run, values in runs.items():
            if not run.replace("-", "").replace("_", "").isalnum():
                raise ValueError(f"{root}: invalid run name {run!r}")
            for member, data in member_bytes(values).items():
                target = f"{root}/{run}/{member}"
                write(destination, target, verified(data, entry["runs"][run][member]["published"], target))
        write(destination, f"{root}/runs.json",
              verified((source / root / "runs.json").read_bytes(), entry["runs_json"], f"{root}/runs.json"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("pack", "extract"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("roots", nargs="*")
    args = parser.parse_args()
    args.destination.mkdir()
    if args.command == "pack":
        pack(args.source, args.destination, args.roots)
    else:
        extract(args.source, args.destination)


if __name__ == "__main__":
    main()
