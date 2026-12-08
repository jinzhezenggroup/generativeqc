"""Summarize registered final-master F receipts without recomputing an endpoint."""
import argparse
import csv
import gzip
import json
from collections import Counter
from datetime import datetime
from pathlib import Path


def load_rows(path):
    if not path.exists():
        return []
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as handle:
            return [json.loads(line) for line in handle]
    return [json.loads(line) for line in path.read_text().splitlines()]


def number(value):
    if isinstance(value, bool):
        return "yes" if value else "no"
    return "-" if value is None else value


def summarize_qualification(rows, dest):
    split = {}
    headers = ("level", "id", "role", "C2_iterations", "F_iterations", "delta_iterations",
               "C2_fock_builds", "F_fock_builds", "delta_focks", "energy",
               "abs_delta_E", "max_delta_force_component", "route", "full_rank", "erf_rank",
               "erf_panel", "scf_tile", "force_tile", "xc_provider", "A_full", "A_erf",
               "C_indexed", "resident_ao_bytes", "DIIS_dispatch", "check")
    with dest.open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(headers)
        for row in rows:
            key = f"L{row['level']}-{row['role']}"
            current, prior = row.get("F", {}), row.get("C2", {})
            engaged = current.get("selection", {}).get("engaged", {})
            ranks = tuple(row.get("ranks_F", (None, None)))
            diffs = row.get("differences", {})
            payload = [
                row["level"], row["id"], row["role"], prior.get("iterations"), current.get("iterations"),
                row.get("delta_iterations"), prior.get("physical_fock_builds"),
                current.get("physical_fock_builds"), row.get("delta_focks"),
                row.get("record", {}).get("energy"), diffs.get("energy_abs"),
                diffs.get("force_component_abs"), current.get("df_erf_route"),
                *ranks, current.get("erf_panel"), current.get("scf_tile"), current.get("force_tile"),
                current.get("xc_provider"), engaged.get("a_full_range_selected"),
                engaged.get("a_erf_selected"), engaged.get("c_indexed_vxc"),
                current.get("resident_ao", {}).get("bytes"),
                ",".join(sorted({entry["kernel_dispatch"] for entry in current.get("diis", [])})) or None,
                row.get("error", "PASS"),
            ]
            writer.writerow(number(val) for val in payload)
            split.setdefault(key, []).append(row)
    stats = {}
    for key, group in split.items():
        passing = [row for row in group if "error" not in row]
        delta_groups = {field: dict(sorted(Counter(row[field] for row in passing).items()))
                        for field in ("delta_iterations", "delta_focks")}
        stats[key] = {"passed": len(passing), "attempted": len(group),
                      "max_energy_error": max((row["differences"]["energy_abs"] for row in group
                                               if "differences" in row), default=None),
                      "max_force_error": max((row["differences"]["force_component_abs"] for row in group
                                              if "differences" in row), default=None), **delta_groups}
    return {"controls_returned": len(rows), "passed": sum("error" not in row for row in rows),
            "by_grid_and_route": stats,
            "errors": [{k: row[k] for k in ("level", "id", "error")} for row in rows if "error" in row]}


def summarize_development(rows, dest):
    headers = ("level", "id", "arm", "energy", "scf_iterations_or_cycles", "physical_fock_builds",
               "converged", "QC", "range_exchange_route", "signed_energy_vs_gpu4pyscf_df",
               "max_force_component_vs_gpu4pyscf_df", "operator_matched_df_caps", "gpu4pyscf_version")
    with dest.open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(headers)
        for row in rows:
            for arm, record in row["records"].items():
                key = {"gqc-df": "df_minus_reference",
                       "gqc-direct": "direct_minus_df_reference_cross_operator"}.get(arm)
                diff = row[key] if key else {}
                writer.writerow(number(val) for val in [
                    row["level"], row["id"], arm, record["energy"],
                    record.get("iterations", record.get("cycles")), record.get("fock_builds"),
                    record["G1_converged"], record["passed"], record.get("range_exchange_route"),
                    diff.get("energy_signed"), diff.get("force_component_abs"),
                    row["passes_df_caps"] if arm == "gqc-df" else None,
                    row["settings"][arm]["versions"].get("gpu4pyscf")])
    return {"case_levels": len(rows),
            "df_passes": sum(row["passes_df_caps"] for row in rows),
            "df_caps": [row["df_caps"] for row in rows],
            "versions": sorted({row["settings"]["gpu4pyscf-df"]["versions"]["gpu4pyscf"] for row in rows})}


def collect_windows(root, dest):
    windows = []
    for stage in ("build-F", "qualification", "development"):
        receipt = root / stage / "window"
        if not receipt.exists():
            continue
        start, end, node, label, exit_code = receipt.read_text().strip().split("\t")
        hours = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() / 3600
        windows.append({"node": node, "start_utc": start, "end_utc": end, "label": label,
                        "exit": int(exit_code), "h100_card_hours": hours})
    (dest / "windows.json").write_text(json.dumps({"windows": windows,
        "h100_card_hours": sum(row["h100_card_hours"] for row in windows)}, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    root, dest = args.source, args.destination
    dest.mkdir(exist_ok=True)
    stats = {
        "qualification": summarize_qualification(
            load_rows(root / "qualification/qualification.jsonl.gz"), dest / "CONTROL-DELTAS.tsv"),
        "development": summarize_development(
            load_rows(root / "development/differences.jsonl"), dest / "DEVELOPMENT.tsv"),
    }
    (dest / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    collect_windows(root, dest)


if __name__ == "__main__":
    main()
