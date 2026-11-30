"""Write the published GenerativeQC stream records from the original streams.

Usage: python -I compact_records.py <original-results-dir> <published-results-dir>

The original `records.jsonl` streams (gpu/received/{tune-v1,measure-v1}/<run>/)
carry the full native telemetry, about 4.9 kB per structure. The published
copies keep every top-level field unchanged and, inside `correlation` and
`cc_performance`, only the fields below (energies, convergence, arithmetic,
phase timers). Values are copied from the parsed JSON, so every number keeps
its original float64 value and record order is unchanged. Psi4 records
(cpu/received/out/) are already compact and are copied byte for byte.

`streams.json` lists, for each published records file, the original byte count
and SHA-256 and the published ones.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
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


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    streams = []
    for original in sorted(src.glob("gpu/received/*/*/records.jsonl")):
        rel = original.relative_to(src)
        raw = original.read_bytes()
        rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
        text = "".join(json.dumps(compact(r), separators=(",", ":")) + "\n" for r in rows)
        for a, b in zip(rows, (json.loads(line) for line in text.splitlines())):
            assert a["energy"] == b["energy"] and a["forces_eh_per_bohr"] == b["forces_eh_per_bohr"]
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        streams.append({"path": str(rel), "records": len(rows), "original_bytes": len(raw),
                        "original_sha256": sha(raw), "published_bytes": len(text.encode()),
                        "published_sha256": sha(text.encode()), "transform": "field subset"})
    for original in sorted(src.glob("cpu/received/out/*/records.jsonl")):
        rel = original.relative_to(src)
        raw = original.read_bytes()
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.resolve() != original.resolve():
            shutil.copyfile(original, target)
        streams.append({"path": str(rel), "records": raw.count(b"\n"), "original_bytes": len(raw),
                        "original_sha256": sha(raw), "published_bytes": len(raw),
                        "published_sha256": sha(raw), "transform": "byte copy"})
    meta = {"correlation_fields": list(CORRELATION), "cc_performance_fields": list(CC_PERFORMANCE),
            "streams": streams}
    (dst / "streams.json").write_text(json.dumps(meta, indent=1) + "\n")


if __name__ == "__main__":
    main()
