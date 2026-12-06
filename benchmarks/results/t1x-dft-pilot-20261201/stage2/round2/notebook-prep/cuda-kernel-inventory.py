"""Inventory GPU kernels from an Nsight Systems SQLite export (read-only)."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3


def summarize(path):
    groups = defaultdict(lambda: {"launches": 0, "busy_ns": 0, "stream_ids": set()})
    total = 0
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as database:
        columns = {row[1] for row in database.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
        required = {"start", "end", "streamId", "demangledName"}
        if not required <= columns:
            raise ValueError(f"no complete CUDA kernel activity table in {path}: {sorted(columns)}")
        for start, end, stream, symbol in database.execute(
            'SELECT k.start, k.end, k.streamId, n.value FROM CUPTI_ACTIVITY_KIND_KERNEL k '
            'JOIN StringIds n ON k.demangledName=n.id ORDER BY k.start, k.end'
        ):
            if end < start:
                raise ValueError(f"reversed CUDA timing interval for {symbol}")
            group = groups[symbol]
            group["launches"] += 1
            group["busy_ns"] += end - start
            group["stream_ids"].add(stream)
            total += 1
        captured, = database.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
    if not captured or captured != total:
        raise ValueError("missing CUDA kernel activity or symbol names")
    return {
        "sqlite_source": path.name,
        "scope": "GPU kernel busy time aggregated by compiler symbol; no CPU, setup gap or overlap correction",
        "captured_launches": captured,
        "kernels": [
            {"symbol": name, **group, "stream_ids": sorted(group["stream_ids"])}
            for name, group in sorted(groups.items(), key=lambda pair: -pair[1]["busy_ns"])
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.sqlite), indent=2))


if __name__ == "__main__":
    main()
