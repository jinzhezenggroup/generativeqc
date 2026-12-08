"""Post-hoc diagnosis of t1x:C3H3NO3/rxn6966:201: one GQC variant per process.

Usage: python variant.py FROZEN_STREAM_DIR GEOMETRIES BASIS_DIR JK LEVEL GUESS OUT.json
GUESS: auto (the frozen worker's default) or minao. Other variants come from the
environment (e.g. GENERATIVEQC_CUDA_KS_OCCUPIED_XC=0), recorded in the output.
"""
import json
import os
import sys
import time
from pathlib import Path

stream_dir, geometries, basis_dir, jk, level, guess, out = sys.argv[1:8]
level = int(level)
sys.path.insert(0, stream_dir)
import bse_inputs  # noqa: E402
import dft_stream  # noqa: E402
from generativeqc import GridSpec, KsOptions, PrecisionCalculator  # noqa: E402
from generativeqc.initial_guess import InitialGuessSpec  # noqa: E402

entry = json.loads(Path(geometries).read_text())["C3H3NO3/rxn6966"]
sid = "t1x:C3H3NO3/rxn6966:201"
symbols = entry["symbols"]
atoms = [(s, [c / dft_stream.BOHR for c in xyz]) for s, xyz in zip(symbols, entry["samples"][sid], strict=True)]
present = {dft_stream.Z[s] for s in symbols}
scratch = Path(out).with_suffix(".scratch")
scratch.mkdir(parents=True, exist_ok=False)
orbital = bse_inputs.gqc_basis(bse_inputs.read(Path(basis_dir) / "bse-6-31g_st_-v1.json.xz"), present, scratch, "orbital")
options = {"density_fitting": "none"}
if jk == "df":
    options = {"density_fitting": "cuda", "auxiliary_basis": bse_inputs.gqc_basis(
        bse_inputs.read(Path(basis_dir) / "bse-def2-universal-jkfit-v1.json.xz"), present, scratch, "auxiliary")}
if guess != "auto":
    options["initial_guess"] = InitialGuessSpec(kind=guess)
row = {"id": sid, "jk": jk, "level": level, "guess": guess,
       "env": {k: v for k, v in os.environ.items() if k.startswith("GENERATIVEQC_") and "CACHE" not in k and "SCCACHE" not in k and k != "GENERATIVEQC_LIBRARY"}}
try:
    calc = PrecisionCalculator(method="wb97x-rks", device="cuda", basis=orbital, basis_representation="spherical",
                               ks_options=KsOptions(grid=GridSpec.treutler(level)), **options)
    t = time.perf_counter()
    r = calc.singlepoint(atoms, charge=0, multiplicity=1, properties=("energy", "forces"))
    row.update(status="returned", seconds=time.perf_counter() - t, energy=float(r.energy), iterations=r.iterations,
               converged=bool(r.converged), initial_guess=r.initial_guess,
               occupied_xc_provisional_builds=(getattr(r.ks_diagnostic, "execution_selection", None) or {}).get("occupied_xc_provisional_builds")
               if isinstance(getattr(r.ks_diagnostic, "execution_selection", None), dict) else
               getattr(getattr(r.ks_diagnostic, "execution_selection", None), "occupied_xc_provisional_builds", None))
except Exception as error:  # noqa: BLE001
    row.update(status="error", error=repr(error)[:2000])
Path(out).write_text(json.dumps(row, default=str, indent=1))
print(json.dumps({k: row.get(k) for k in ("jk", "level", "guess", "env", "status", "energy", "iterations", "occupied_xc_provisional_builds", "error")}, default=str))
