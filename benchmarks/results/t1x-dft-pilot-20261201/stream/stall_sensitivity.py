"""Non-frozen sensitivity view for one stalled measure structure.

Usage: python -I stall_sensitivity.py RUN_ROOT STREAM_DIR STRUCTURE_ID DEST

Builds DEST as a view of RUN_ROOT: every stream's summary.json and
records.jsonl are symlinked, except in STREAM_DIR, whose records.jsonl is
rewritten with the
``seconds`` of STRUCTURE_ID replaced by the median ``seconds`` of the other
returned production structures of that stream. Nothing else changes. Run
stream_analyze.py on DEST afterwards. The frozen analysis is not affected and
remains the reported result; this view only shows how much one structure
moved the estimate.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def main(run_root: str, stream_dir: str, structure_id: str, dest: str) -> None:
    root, out = Path(run_root).resolve(), Path(dest)
    out.mkdir()
    # Real directories holding file symlinks: Path.glob does not descend into
    # symlinked directories.
    for path in sorted(root.iterdir()):
        if path.is_dir() and (path / "summary.json").is_file() and path.name != stream_dir:
            (out / path.name).mkdir()
            for member in ("summary.json", "records.jsonl"):
                (out / path.name / member).symlink_to(path / member)
    source = root / stream_dir
    target = out / stream_dir
    target.mkdir()
    (target / "summary.json").write_bytes((source / "summary.json").read_bytes())
    records = [json.loads(line) for line in (source / "records.jsonl").read_text().splitlines()]
    others = [r["seconds"] for r in records
              if r["role"] == "production" and r["status"] == "returned" and r["id"] != structure_id]
    replacement = statistics.median(others)
    hits = 0
    for record in records:
        if record["id"] == structure_id:
            print(json.dumps({"id": structure_id, "seconds_frozen": record["seconds"],
                              "seconds_sensitivity": replacement, "others": len(others)}))
            record["seconds"] = replacement
            hits += 1
    if hits != 1:
        raise SystemExit(f"{structure_id}: expected one record, found {hits}")
    with (target / "records.jsonl").open("x") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
