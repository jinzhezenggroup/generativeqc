"""Require the expected trace-proven decisions on the four tune-worker calls."""

import json
from pathlib import Path
import sys


def jsonlines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    fixture = Path(sys.argv[1])
    membership = json.loads((fixture / "membership.json").read_text())
    index = {r["level"]: r for r in json.loads((fixture / "counts.json").read_text())}
    if set(index) != {3, 5}:
        raise ValueError("expected both registered levels")
    worker_fields = []
    for level in (3, 5):
        worker = jsonlines(fixture / f"l{level}-worker/records.jsonl")
        trace = jsonlines(fixture / f"l{level}-readback.jsonl")
        if [r["id"] for r in worker] != membership["ids"] or [r["id"] for r in trace] != membership["ids"]:
            raise ValueError("worker and trace inventories differ from frozen tune")
        flags = index[level]["counts"]
        for name in ("a_full_range_selected", "a_erf_selected", "full_range_packed_single", "erf_packed_single",
                     "b_capacity_sized_panel", "c_scf_tile_8192", "c_matched_force_tile",
                     "c_matched_force_tile_8192", "c_indexed_vxc"):
            if flags[name] != {"engaged": len(membership["ids"]), "not_engaged": 0}:
                raise ValueError(f"L{level} had an unexpected value for {name}")
        if flags["c_descent_below_8192"]["engaged"]:
            raise ValueError(f"unexpected descent below 8192 at L{level}")
        for a, b in zip(worker, trace, strict=True):
            fields = ("fock_builds", "mixed_stage_fock_builds",
                      "strict_stage_fock_builds", "post_scf_fock_builds")
            if not a["passed"] or a.get("diagnostic_errors") or any(type(a.get(k)) is not int for k in fields):
                raise ValueError(f"registered worker outcome or diagnostic fields failed on {a['id']}")
            point = b["execution"]["point_binding"]
            if point["point_batch_launcher_bound"] or not point["point_launcher_bound"]:
                raise ValueError(f"incorrect executed point binding for {a['id']}")
            worker_fields.append({
                "level": level, "id": a["id"], "passed": a["passed"],
                "diagnostic_errors": a.get("diagnostic_errors"),
                **{name: a[name] for name in fields},
            })
        print(f"PASS L{level} {len(trace)} worker calls and {sum(row['fock_builds'] for row in trace)} Fock builds")
    (fixture / "worker-fields.json").write_text(json.dumps(worker_fields, indent=2) + "\n")


if __name__ == "__main__":
    main()
