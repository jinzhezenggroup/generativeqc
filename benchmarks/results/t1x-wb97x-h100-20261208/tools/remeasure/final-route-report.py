"""Count observed production selections per functional, engine, arm and grid."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys


COMPACT_COUNTS = (
    "a_full_range_selected", "a_erf_selected", "b_capacity_sized_panel",
    "c_scf_tile_8192", "c_matched_force_tile_8192", "c_indexed_vxc",
)


def read_worker_run(directory, build, cohort):
    """Read the original completed calls, with build and worker provenance."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "stream"))
    from ks_execution_readback import execution_observation

    summary = json.loads((directory / "summary.json").read_text())
    if summary["engine"] != "gqc":
        raise ValueError("worker readback expects native GQC arm directories")
    if (summary["library_sha256"] != build["library_sha256"]
            or summary["script_sha256"] != build["worker_sha256"]):
        raise ValueError(f"{directory}: run identity differs from the final build or worker")
    grid = re.fullmatch(r"treutler\(([35])\)", summary["settings"]["grid"])
    if not grid:
        raise ValueError(f"{directory}: missing grid level in worker summary")
    arm = "gqc-" + summary["jk"]
    metadata = {
        "method": summary["method"], "arm": arm, "level": int(grid[1]),
        "cohort": cohort, "library_sha256": build["library_sha256"],
        "native_source_identity": build["native_source_identity"],
        "source_revision": build["revision"], "evidence_source": "worker",
    }
    with (directory / "records.jsonl").open() as stream:
        for line in stream:
            raw = json.loads(line)
            row = {**metadata, **{key: raw.get(key) for key in ("id", "role", "status", "fock_builds")}}
            try:
                row.update(execution_observation(raw, arm, require_shared_gate=True))
                row["observed"] = True
            except ValueError as error:
                row.update(observed=False, reason=str(error))
            yield row


def summarize(rows):
    groups = defaultdict(list)
    keys = set()
    for row in rows:
        if row["role"] != "production":
            continue
        group = row["method"], row["arm"], row["level"]
        identity = (*group, row["id"])
        if identity in keys:
            raise ValueError(f"duplicate production configuration {identity!r}")
        keys.add(identity)
        groups[group].append(row)

    result = []
    for (method, arm, level), cases in sorted(groups.items()):
        builds = {(row["library_sha256"], row["native_source_identity"],
                   row["source_revision"], row["cohort"],
                   row.get("evidence_source", "trace")) for row in cases}
        if len(builds) != 1:
            raise ValueError(f"mixed builds or cohorts for {method} {arm} L{level}")
        (build,) = builds
        unit = "record" if build[4] == "worker" else "trace"
        observed = [row for row in cases if row["observed"]]
        missing = [{"id": row["id"], "status": row.get("status"), "reason": row["reason"]}
                   for row in cases if not row["observed"]]
        fields = [set(row["engaged"]) for row in observed]
        if fields and any(field != fields[0] for field in fields[1:]):
            raise ValueError("inconsistent route counter schema")
        counts = {}
        for name in sorted(fields[0]) if fields else ():
            flags = [row["engaged"][name] for row in observed]
            if any(type(flag) is not bool for flag in flags):
                raise ValueError(f"non-Boolean route flag for {name}")
            counts[name] = {"engaged": sum(flags), "not_engaged": len(flags) - sum(flags)}
        envelope_counts = {}
        if unit == "record":
            for name in COMPACT_COUNTS:
                declined = [row for row in observed if not row["engaged"][name]]
                envelope_counts[name] = {
                    "outside_envelope": sum(row["shared_gate_eligible"] is False for row in declined),
                    "inside_envelope_declined": sum(row["shared_gate_eligible"] is True for row in declined),
                }
        result.append({
            "method": method, "arm": arm, "level": level,
            "library_sha256": build[0], "native_source_identity": build[1],
            "source_revision": build[2], "cohort": build[3],
            "attempted": len(cases), f"{unit}_observed": len(observed), f"{unit}_missing": missing,
            "non_returns": sum(row["status"] == "failed" for row in missing),
            "counts": counts,
            **({"not_engaged_by_envelope": envelope_counts} if unit == "record" else {}),
            "physical_fock_builds_observed": sum(row["fock_builds"] for row in observed),
            "physical_xc_builds_observed": sum(
                row["execution"]["physical_xc_builds"] for row in observed),
            "warm_energy_rebase_builds_observed": sum(
                row["execution"]["warm_energy_rebase_builds"] for row in observed),
            "indexed_xc_builds_observed": sum(
                row["execution"]["indexed_physical_builds"] for row in observed),
            "occupied_xc_provisional_builds_observed": sum(
                row["execution"]["occupied_xc_provisional"] for row in observed),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("readbacks", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inventory", type=Path,
                        help="printed arms from the final run ledger, with production_ids")
    parser.add_argument("--worker-records", action="store_true",
                        help="read original run directories with summary.json and records.jsonl")
    parser.add_argument("--build-identity", type=Path,
                        help="pinned build-identity.json for ordinary worker records")
    parser.add_argument("--cohort", default="final-measurement",
                        help="cohort label for ordinary worker records")
    args = parser.parse_args()
    rows = []
    if args.worker_records:
        if args.build_identity is None:
            parser.error("--worker-records requires --build-identity")
        build = json.loads(args.build_identity.read_text())
        for directory in args.readbacks:
            rows.extend(read_worker_run(directory, build, args.cohort))
    else:
        for path in args.readbacks:
            with path.open() as stream:
                rows.extend(json.loads(line) for line in stream)
    reports = summarize(rows)
    if args.inventory:
        inventory = json.loads(args.inventory.read_text())
        by_group = {(r["method"], r["arm"], r["level"]): r for r in reports}
        actual_ids = defaultdict(set)
        for row in rows:
            if row["role"] == "production":
                actual_ids[row["method"], row["arm"], row["level"]].add(row["id"])
        seen = set()
        for entry in inventory:
            group = entry["method"], entry["arm"], entry["level"]
            if group in seen:
                raise ValueError(f"duplicate printed condition {group!r}")
            seen.add(group)
            ids = set(entry["production_ids"])
            if len(ids) != len(entry["production_ids"]):
                raise ValueError(f"duplicate production ID in final ledger for {group!r}")
            if entry["arm"].startswith("gqc-"):
                if ids != actual_ids[group]:
                    raise ValueError(f"selection inventory differs from the final ledger for {group!r}")
            elif entry["arm"].startswith("gpu4pyscf-"):
                by_group[group] = {
                    "method": group[0], "arm": group[1], "level": group[2],
                    "attempted": len(ids), "counts": None,
                    ("record_missing" if args.worker_records else "trace_missing"): [],
                    "reason": "native GQC controls do not apply to this engine",
                }
            else:
                raise ValueError(f"unknown printed arm {group!r}")
        if seen != by_group.keys():
            raise ValueError("an observed arm is absent from the printed final ledger")
        reports = [by_group[key] for key in sorted(by_group)]
    if not reports:
        raise ValueError("no production selection records")
    args.out.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
    if any(row.get("record_missing", row.get("trace_missing", [])) for row in reports):
        raise SystemExit("incomplete native route coverage; see missing records in the report")


if __name__ == "__main__":
    main()
