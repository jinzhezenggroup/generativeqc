"""Write the published GenerativeQC stream records from the original streams.

Usage: python -I compact_records.py <original-results-dir> <published-results-dir>
       python -I compact_records.py --stage <published-results-dir> <scratch-dir>

The original `records.jsonl` streams (gpu/received/{tune-v1,measure-v1}/<run>/)
carry the full native telemetry, about 4.9 kB per structure. The published
copies keep every top-level field unchanged and, inside `correlation` and
`cc_performance`, only the fields below (energies, convergence, arithmetic,
phase timers). Values are copied from the parsed JSON, so every number keeps
its original float64 value and record order is unchanged. Psi4 records
(cpu/received/out/) are already compact and are copied byte for byte.

The reviewed journals are stored as XZ without further changes to their bytes.
`streams.json` records acquisition, decoded publication, and stored identities.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import shutil
from pathlib import Path

CORRELATION = (
    "reference_energy",
    "ccsd_correlation_energy",
    "ccsd_t_triples_energy",
    "ccsd_iterations",
    "ccsd_diis_restarts",
    "ccsd_energy_change",
    "ccsd_singles_residual_max",
    "ccsd_doubles_residual_max",
    "ccsd_replay_singles_residual_max",
    "ccsd_replay_doubles_residual_max",
    "minimum_absolute_denominator",
    "response_iterations",
    "response_absolute_residual",
    "response_relative_residual",
    "planned_endpoint_peak_bytes",
    "correlation_owned_device_bytes",
)
CC_PERFORMANCE = (
    "reference_seconds",
    "solver_seconds",
    "iteration_seconds",
    "replay_seconds",
    "triples_seconds",
    "lambda_seconds",
    "orbital_seconds",
    "source_response_seconds",
    "ccsd_fp32_requested",
    "ccsd_fp32_executed",
    "ccsd_fp32_refused",
    "ccsd_fp32_evaluations",
    "lambda_fp32_requested",
    "lambda_fp32_executed",
    "lambda_fp32_refused",
    "lambda_fp32_iterations",
    "lambda_fp64_iterations",
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compact(row: dict) -> dict:
    out = {}
    for key, value in row.items():
        if key == "correlation" and isinstance(value, dict):
            out[key] = {k: value[k] for k in CORRELATION if k in value}
        elif key == "cc_performance" and isinstance(value, dict):
            out[key] = {k: value[k] for k in CC_PERFORMANCE if k in value}
        else:
            out[key] = value
    return out


def store(dst: Path, entry: dict, data: bytes) -> None:
    """Store the published bytes and record the independent archive identity."""
    target = dst / (entry["path"] + ".xz")
    target.parent.mkdir(parents=True, exist_ok=True)
    stored = lzma.compress(data)
    target.write_bytes(stored)
    entry.update(stored_bytes=len(stored), stored_sha256=sha(stored))


def stage(src: Path, dst: Path) -> None:
    """Verify and expand reviewed journals with their summaries for replay."""
    dst.mkdir(parents=True, exist_ok=True)
    if any(dst.iterdir()):
        raise ValueError("replay scratch directory must be empty")
    entries = json.loads((src / "streams.json").read_bytes())["streams"]
    paths = set()
    for entry in entries:
        relative = Path(entry["path"])
        if (
            relative.is_absolute() or ".." in relative.parts
            or relative.name != "records.jsonl" or relative in paths
        ):
            raise ValueError(f"invalid or repeated journal path: {relative}")
        paths.add(relative)
        archived = src / (entry["path"] + ".xz")
        stored = archived.read_bytes()
        if len(stored) != entry["stored_bytes"] or sha(stored) != entry["stored_sha256"]:
            raise ValueError(f"stored identity mismatch: {relative}")
        decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ)
        data = decoder.decompress(stored, max_length=entry["published_bytes"] + 1)
        if (
            not decoder.eof or decoder.unused_data or len(data) != entry["published_bytes"]
            or sha(data) != entry["published_sha256"]
        ):
            raise ValueError(f"decoded identity mismatch: {relative}")
        target = dst / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        summary = relative.with_name("summary.json")
        shutil.copyfile(src / summary, dst / summary)


def pack(src: Path, dst: Path) -> None:
    """Publish the retained fields of each acquired journal with provenance."""
    streams = []
    for original in sorted(src.glob("gpu/received/*/*/records.jsonl")):
        rel = original.relative_to(src)
        raw = original.read_bytes()
        rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
        text = "".join(json.dumps(compact(r), separators=(",", ":")) + "\n" for r in rows)
        for a, b in zip(rows, (json.loads(line) for line in text.splitlines())):
            assert a["energy"] == b["energy"] and a["forces_eh_per_bohr"] == b["forces_eh_per_bohr"]
        data = text.encode()
        entry = {"path": str(rel), "records": len(rows), "original_bytes": len(raw),
                 "original_sha256": sha(raw), "published_bytes": len(data),
                 "published_sha256": sha(data), "transform": "field subset"}
        store(dst, entry, data)
        streams.append(entry)
    for original in sorted(src.glob("cpu/received/out/*/records.jsonl")):
        rel = original.relative_to(src)
        raw = original.read_bytes()
        entry = {"path": str(rel), "records": raw.count(b"\n"), "original_bytes": len(raw),
                 "original_sha256": sha(raw), "published_bytes": len(raw),
                 "published_sha256": sha(raw), "transform": "byte copy"}
        store(dst, entry, raw)
        streams.append(entry)
    meta = {"correlation_fields": list(CORRELATION), "cc_performance_fields": list(CC_PERFORMANCE),
            "streams": streams}
    (dst / "streams.json").write_text(json.dumps(meta, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", action="store_true", help="verify and expand for replay")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    (stage if args.stage else pack)(args.source, args.destination)


if __name__ == "__main__":
    main()
