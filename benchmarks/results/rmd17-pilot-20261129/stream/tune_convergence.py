"""Reproduce tune-v2-convergence.json from the extracted stream records.

Usage: python -I tune_convergence.py EXTRACTED_ROOT OUTPUT.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def production(root: Path, engine: str) -> dict:
    return {
        (path.parent.name.rsplit("-", 1)[0], row["id"]): row
        for path in sorted(root.glob(f"*-{engine}/records.jsonl"))
        for row in map(json.loads, path.read_text().splitlines())
        if row["role"] == "production"
    }


def max_field(rows: dict, field: str) -> float:
    return max(row[field] for row in rows.values())


def main(root: Path, output: Path) -> None:
    reference = production(root / "tune-v2-ref", "gpu4pyscf")
    results = {}
    for arm, directory, engine, iterations, residual_fields in (
        ("gqc", "tune-v2-main", "gqc", "iterations",
         ("final_physical_residual_max", "final_physical_residual_rms", "final_density_change_max")),
        ("g4p-tight", "tune-v2-main", "gpu4pyscf", "cycles",
         ("final_commutator_max", "final_orbital_gradient_norm", "final_orbital_gradient_max")),
        ("g4p-default", "tune-v2-g4pdefault", "gpu4pyscf", "cycles",
         ("final_commutator_max", "final_orbital_gradient_norm", "final_orbital_gradient_max")),
    ):
        rows = production(root / directory, engine)
        counts = [row[iterations] for row in rows.values()]
        delta_force = max(
            abs(a - b)
            for sample, row in reference.items()
            for computed, tighter in zip(rows[sample]["forces_eh_per_bohr"], row["forces_eh_per_bohr"], strict=True)
            for a, b in zip(computed, tighter, strict=True)
        )
        results[arm] = {
            "n": len(rows),
            "converged": sum(row["G1_converged"] for row in rows.values()),
            "iterations_max": max(counts),
            "iterations_min": min(counts),
            **{f"residual_{key}_max": max_field(rows, field)
               for key, field in zip("abc", residual_fields, strict=True)},
            "force_dev_vs_ref_max": delta_force,
            "force_dev_vs_ref_n": len(reference),
        }
    results["g4p-ref"] = {
        "n": len(reference),
        "converged": sum(row["G1_converged"] for row in reference.values()),
        "commutator_max": max_field(reference, "final_commutator_max"),
        "orbital_gradient_norm_max": max_field(reference, "final_orbital_gradient_norm"),
    }
    output.write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
