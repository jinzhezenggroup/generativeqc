"""Exercise public owner binding on constructed all-electron configurations."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
CASES = (
    ("global-hybrid", "b3lyp-rks", 4, 0, "", True),
    ("nonlocal", "wb97m-v-rks", 4, 0, "", True),
    ("gga", "pbe-rks", 4, 0, "", False),
    ("outside-shape", "wb97x-rks", 2, 0, "", True),
    ("explicit-layout", "wb97x-rks", 4, 0, "dense", True),
    ("caller-df-budget", "wb97x-rks", 4, 512 << 20, "", True),
)


def job(project, root, fixture):
    sys.path.insert(0, str(HERE))
    import bse_inputs
    import generativeqc as gqc

    name, method, count, budget, layout, forces = fixture
    root.mkdir()
    basis = root / "basis"
    basis.mkdir()
    files = project / "inputs/basis"
    numbers = {1, 8}
    orbital = bse_inputs.gqc_basis(
        bse_inputs.read(files / "bse-6-31g_st_-v1.json.xz"), numbers, basis, "orbital",
    )
    auxiliary = bse_inputs.gqc_basis(
        bse_inputs.read(files / "bse-def2-universal-jkfit-v1.json.xz"), numbers, basis, "auxiliary",
    )
    os.environ["GENERATIVEQC_DF_TRACE"] = str(root / "trace.jsonl")
    os.environ["GENERATIVEQC_DF_PROGRESS_TRACE"] = str(root / "progress.jsonl")
    if layout:
        os.environ["GENERATIVEQC_DF_VALUE_STORAGE"] = layout
    atoms = []
    for k in range(count):
        x, y, z = 5.65 * k, 0.54 * (k % 2), 0.37 * k
        d = (-1) ** k
        atoms.extend([("O", (x, y, z)), ("H", (x - 0.35, y + d * 1.75, z + 0.1)),
                      ("H", (x + 1.815, y, z - 0.13))])
    calc = gqc.PrecisionCalculator(
        method=method, device="cuda", basis=orbital, basis_representation="spherical",
        ks_options=gqc.KsOptions(grid=gqc.GridSpec.treutler(3)), density_fitting="cuda",
        auxiliary_basis=auxiliary, density_fitting_memory_budget_bytes=budget,
    )
    result = calc.singlepoint(
        atoms, charge=0, multiplicity=1, properties=("energy", "forces") if forces else ("energy",),
    )
    if not result.converged or not math.isfinite(result.energy):
        raise ValueError(f"synthetic {name} did not converge")
    k = result.ks_diagnostic
    saved = dict(method=method, forces_requested=forces, atom_count=len(atoms),
                 caller_df_budget=budget, storage_request=layout or "auto",
                 energy=float(result.energy), convergence=bool(result.converged),
                 iterations=result.iterations, fock_builds=result.fock_builds,
                 scf_tile=k.tile_points, route=k.range_exchange_route)
    if forces:
        saved["forces"] = [[float(x) for x in force] for force in result.forces]
    (root / "endpoint.json").write_text(json.dumps(saved, indent=2) + "\n")
    return result


def jsonlines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def selection(path):
    endpoint = json.loads((path / "endpoint.json").read_text())
    progress = jsonlines(path / "progress.jsonl")
    ops = jsonlines(path / "trace.jsonl")
    owners = {}
    for p in progress:
        if p["name"] == "ks_packed_owner_group":
            raise ValueError("ineligible workload reached the packed owner quote")
        if p["name"] == "prepared_df_resource_policy" and p["event"] == "VALUE":
            owners.setdefault(p["id"], {})[p["key"]] = p["value"]
    mats = [p for p in ops if p["operation"] == "resident_three_center_materialization"]
    if not owners or not mats:
        raise ValueError("missing actual synthetic fitted owner")
    return {
        "route": endpoint["route"], "iterations": endpoint["iterations"],
        "fock_builds": endpoint["fock_builds"], "scf_tile": endpoint["scf_tile"],
        "packed_pairs": [p["counters"].get("value_packed_pairs", 0) for p in mats],
        "shape": [[p["nbf"], p["naux"]] for p in mats],
        "owner_storage": [[p["long_range_operator"], p["value_storage"]] for p in owners.values()],
        "force_tiles": [p["counters"]["grid_tile_points"] for p in ops
                        if p["operation"] == "stationary_force"],
        "spectral_panel": [p["counters"].get("response_spectral_executed_tile", 64) for p in ops
                           if p["counters"].get("response_long_range_operator")],
        "vxc_allowance": [p["counters"].get("xc_potential_provider_allowance", 0) for p in ops
                          if p["operation"] == "cuda_ks_xc_shared"],
        "refusals": [p["status"] for p in progress
                     if p["name"] == "reuse_primary_after_fitted_lr_response_refusal" and p["event"] == "END"],
    }


def main():
    master, candidate, project, root = map(Path, sys.argv[1:])
    root.mkdir()
    ambient = {k: v for k, v in os.environ.items() if not k.startswith(("GENERATIVEQC_", "S2R2_"))}
    rows, errors = [], []
    with (root / "commands.jsonl").open("w", buffering=1) as log:
        for case in CASES:
            name = case[0]
            try:
                comparisons = {}
                for tag, cfg in (("master", master), ("combined", candidate)):
                    out = root / f"{name}-{tag}"
                    argv = [sys.executable, "-I", "-B", str(HERE / "arm_exec.py"), str(cfg), "gqc",
                            str(out.with_suffix(".cache")), str(Path(__file__)), "child",
                            str(project), str(out), json.dumps(case)]
                    print(json.dumps({"name": name, "variant": tag, "command": argv}), file=log)
                    with out.with_suffix(".log").open("w") as child:
                        run = subprocess.run(argv, stdout=child, stderr=subprocess.STDOUT,
                                             env=ambient, check=False)
                    if run.returncode:
                        raise RuntimeError(f"exit {run.returncode}, command {argv!r}, "
                                           f"{out.with_suffix('.log').read_text()[-3000:]}")
                    comparisons[tag] = selection(out)
                if comparisons["master"] != comparisons["combined"]:
                    raise ValueError(f"selection changed: {comparisons}")
                rows.append(dict(case=name, selection=comparisons["combined"]))
                print(f"PASS synthetic {name}", flush=True)
            except (ValueError, RuntimeError) as error:
                errors.append({"case": name, "error": str(error)})
                print(f"FAIL synthetic {name}: {error}", flush=True)
            (root / "negatives.json").write_text(json.dumps({"cases": rows, "errors": errors}, indent=2) + "\n")
    if errors:
        raise ValueError(f"{len(errors)} synthetic negative cases failed")


if __name__ == "__main__":
    if sys.argv[1] == "child":
        job(Path(sys.argv[2]), Path(sys.argv[3]), json.loads(sys.argv[4]))
    else:
        main()
