"""Smoke-test which GenerativeQC contexts run on this build (qz H100 notebook).

For one tune sample, try B3LYP, wB97M-V and wB97X restricted KS with the
spherical 6-31G(d) snapshot on CUDA (Direct and DF) and wB97X on the CPU, each
for energy and forces. Every attempt is recorded with its wall time or its
exception type and message. Nothing is retried.

Usage: python -u gqc_smoke.py INPUT_DIR BASIS_DIR STREAM OUTPUT.jsonl [CASE ...]
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stream"))
BOHR = 0.529177210903
Z = {"H": 1, "C": 6, "N": 7, "O": 8}
CASES = {
    # name: (method, device, jk)
    "b3lyp-cuda-direct": ("b3lyp-rks", "cuda", "direct"),
    "b3lyp-cuda-df": ("b3lyp-rks", "cuda", "df"),
    "wb97mv-cuda-direct": ("wb97m-v-rks", "cuda", "direct"),
    "wb97x-cuda-direct": ("wb97x-rks", "cuda", "direct"),
    "wb97x-cuda-df": ("wb97x-rks", "cuda", "df"),
    "wb97x-cpu-direct": ("wb97x-rks", "cpu", "direct"),
}


def main(input_dir: str, basis_dir: str, stream: str, output: str, *selected: str) -> None:
    import bse_inputs
    from generativeqc import Calculator, GridSpec, KsOptions

    root, basis = Path(input_dir), Path(basis_dir)
    entry = json.loads((root / "geometries.json").read_text())[stream]
    sid = (root / "ids" / f"{stream.replace('/', '__')}.txt").read_text().split()[0]
    atoms = [(s, [c / BOHR for c in xyz]) for s, xyz in zip(entry["symbols"], entry["samples"][sid], strict=True)]
    present = {Z[s] for s in entry["symbols"]}
    scratch = Path(output).parent / (Path(output).stem + "-basis")
    scratch.mkdir(parents=True, exist_ok=True)
    orbital = bse_inputs.gqc_basis(bse_inputs.read(basis / "bse-6-31g_st_-v1.json.xz"), present, scratch, "orbital")
    auxiliary = bse_inputs.gqc_basis(bse_inputs.read(basis / "bse-def2-universal-jkfit-v1.json.xz"), present, scratch, "auxiliary")
    with Path(output).open("a") as out:
        for name in selected or CASES:
            method, device, jk = CASES[name]
            row = {"case": name, "method": method, "device": device, "jk": jk, "stream": stream, "id": sid,
                   "natoms": len(atoms)}
            tick = time.perf_counter()
            try:
                options = {"density_fitting": "cuda", "auxiliary_basis": auxiliary} if jk == "df" else {"density_fitting": "none"}
                calc = Calculator(method=method, basis=orbital, device=device, precision="fp64",
                                  basis_representation="spherical",
                                  ks_options=KsOptions(grid=GridSpec.treutler(3)), **options)
                row["supported_properties"] = sorted(str(p) for p in calc.capabilities.supported_properties)
                row["construct_seconds"] = time.perf_counter() - tick
                for properties in (("energy",), ("energy", "forces")):
                    key = "+".join(properties)
                    tick = time.perf_counter()
                    try:
                        value = calc.singlepoint(atoms, charge=0, multiplicity=1, properties=properties)
                        row[key] = {"status": "returned", "seconds": time.perf_counter() - tick,
                                    "energy": float(value.energy), "converged": bool(value.converged),
                                    "iterations": value.iterations, "executed_backend": str(value.executed_backend),
                                    "forces": None if value.forces is None else [list(map(float, f)) for f in value.forces]}
                    except Exception as error:
                        row[key] = {"status": "failed", "seconds": time.perf_counter() - tick,
                                    "error_type": type(error).__name__, "error": str(error)[:1500],
                                    "traceback_tail": traceback.format_exc()[-1500:]}
            except Exception as error:
                row["construct"] = {"status": "failed", "seconds": time.perf_counter() - tick,
                                    "error_type": type(error).__name__, "error": str(error)[:1500],
                                    "traceback_tail": traceback.format_exc()[-1500:]}
            out.write(json.dumps(row) + "\n")
            out.flush()
            brief = {k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a not in ("forces", "traceback_tail")})
                     for k, v in row.items()}
            print(json.dumps(brief), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
