"""Extract the ordered delta, closure, and retained-memory trace receipts."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

MEMORY_KEYS = ("retained_state_bytes", "retained_xc_bytes", "retained_provider_bytes")
P6_KEYS = ("diagnostic_p6_active", "diagnostic_p6_delta", "diagnostic_p6_full_energy_builds")


def native_events(row: dict, side: str) -> dict:
    raw = Path(row[side])
    recognized = row[f"{side}_attribution"]["hashes"]
    memory = []
    iterations = []
    traces = sorted(raw.glob("trace-*.jsonl"))
    if not traces:
        raise ValueError(f"no native traces in {raw}")
    for trace in traces:
        digest = hashlib.sha256(trace.read_bytes()).hexdigest()
        if digest != recognized[trace.name]:
            raise ValueError(f"trace hash changed for {trace}")
        with trace.open() as stream:
            for line in stream:
                event = json.loads(line)
                counters = event.get("counters", {})
                if event.get("operation") == "ks_begin":
                    memory.append({key: counters[key] for key in MEMORY_KEYS if key in counters})
                if event.get("operation") == "ks_iteration" and any(key in counters for key in P6_KEYS):
                    iterations.append({key: counters[key] for key in P6_KEYS})
    return {"retained_bytes_at_begin": memory, "p6_iterations": iterations}


def reduce(stage: Path) -> dict:
    records = json.loads((stage / "results/trace-receipts.json").read_text())
    return {
        level: [
            {"id": row["id"], **{side: native_events(row, side) for side in ("baseline", "candidate")}}
            for row in rows
        ]
        for level, rows in records.items()
    }


if __name__ == "__main__":
    report = {Path(path).name: reduce(Path(path)) for path in sys.argv[1:]}
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
