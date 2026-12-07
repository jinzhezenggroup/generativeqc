"""Tabulate the observed M2/C2 work and oracle records by control and level."""

from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import sys


def main(qualification, destination):
    with gzip.open(qualification, "rt") as input_stream:
        rows = list(map(json.loads, input_stream))
    report = {}
    destination = Path(destination)
    with (destination / "QUALIFICATION.tsv").open("x", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow((
            "level", "role", "id", "arm", "resident_ao_route", "resident_ao_bytes",
            "diis_route_reported", "diis_kernel_dispatch", "diis_gram_dot_reductions",
            "scf_tile", "force_tile", "xc_provider", "erf_panel", "erf_route",
            "iterations", "physical_fock_builds", "indexed_fock_builds",
            "oracle_delta_energy_Eh", "oracle_delta_force_Eh_per_bohr",
        ))
        for row in rows:
            level, role = row["level"], row["role"]
            for arm, view in row["arms"].items():
                delta = view["oracle"]["delta"]
                writer.writerow((
                    level, role, row["id"], arm, view["resident_ao"]["route"],
                    view["resident_ao"]["bytes"], ",".join(r["route"] for r in view["diis"]),
                    ",".join(r["kernel_dispatch"] for r in view["diis"]),
                    sum(r["gram_dot_reductions"] for r in view["diis"]),
                    view["scf_tile"], view["force_tile"], view["xc_provider"],
                    view["erf_panel"], view["df_erf_route"], view["iterations"],
                    view["physical_fock_builds"], view["indexed_vxc_builds"], *delta.values(),
                ))
    for level in (3, 5):
        for role in ("fitted", "exact"):
            cohort = [row for row in rows if row["level"] == level and row["role"] == role]
            for arm in ("M2", "C2"):
                views = [row["arms"][arm] for row in cohort]
                residents = [v["resident_ao"]["bytes"] for v in views if v["resident_ao"]["engaged"]]
                oracle_deltas = [v["oracle"]["delta"] for v in views]
                charges = [
                    v["potential_quote"]["matrix_bytes"] + v["potential_quote"]["provider_allowance_bytes"]
                    for v in views if v["potential_quote"] is not None
                ]
                report.setdefault(arm, {}).setdefault(level, {})[role] = {
                    "n": len(views),
                    "resident_ao_cases": len(residents),
                    "resident_bytes_range": [min(residents), max(residents)] if residents else None,
                    "diis_paths": Counter(r["kernel_dispatch"] for v in views for r in v["diis"]),
                    "scf_tiles": Counter(v["scf_tile"] for v in views),
                    "force_tiles": Counter(v["force_tile"] for v in views),
                    "providers": Counter(v["xc_provider"] for v in views),
                    "physical_fock_builds": sum(v["physical_fock_builds"] for v in views),
                    "indexed_builds": sum(v["indexed_vxc_builds"] for v in views),
                    "erf_panels": Counter(v["erf_panel"] for v in views if v["erf_panel"] is not None),
                    "max_matrix_and_provider_bytes": max(charges, default=None),
                    "max_oracle_delta": {key: max(d[key] for d in oracle_deltas)
                                         for key in oracle_deltas[0]},
                }
    (destination / "qualification-summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
