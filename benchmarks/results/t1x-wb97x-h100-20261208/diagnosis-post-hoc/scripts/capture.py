"""Post-hoc diagnosis of t1x:C3H3NO3/rxn6966:201 (user decision 2026-12-08 ~14:58Z).

Builds GQC exactly as the frozen worker's gqc_runner does (PrecisionCalculator,
ωB97X RKS, BSE snapshots, spherical, Treutler(L), DF or direct), runs the
timed-equivalent singlepoint (energy + forces), then asks the underlying
Calculator for the same structure with properties energy+forces+density
(public detached AO density, no second SCF inside that call). Saves the
spin-summed AO density (PySCF/libcint real-spherical order) and metadata.

Usage: python capture.py FROZEN_STREAM_DIR GEOMETRIES BASIS_DIR JK LEVEL OUT.npz
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

stream_dir, geometries, basis_dir, jk, level, out = sys.argv[1:7]
level = int(level)
sys.path.insert(0, stream_dir)
import bse_inputs  # noqa: E402
import dft_stream  # noqa: E402
from generativeqc import GridSpec, KsOptions, PrecisionCalculator  # noqa: E402

Z = dft_stream.Z
entry = json.loads(Path(geometries).read_text())["C3H3NO3/rxn6966"]
sid = "t1x:C3H3NO3/rxn6966:201"
symbols = entry["symbols"]
atoms = [(s, [c / dft_stream.BOHR for c in xyz]) for s, xyz in zip(symbols, entry["samples"][sid], strict=True)]
present = {Z[s] for s in symbols}
scratch = Path(out).with_suffix(".scratch")
scratch.mkdir(parents=True, exist_ok=False)
orbital = bse_inputs.gqc_basis(bse_inputs.read(Path(basis_dir) / "bse-6-31g_st_-v1.json.xz"), present, scratch, "orbital")
options = {"density_fitting": "none"}
if jk == "df":
    options = {"density_fitting": "cuda", "auxiliary_basis": bse_inputs.gqc_basis(
        bse_inputs.read(Path(basis_dir) / "bse-def2-universal-jkfit-v1.json.xz"), present, scratch, "auxiliary")}
calc = PrecisionCalculator(method="wb97x-rks", device="cuda", basis=orbital, basis_representation="spherical",
                           ks_options=KsOptions(grid=GridSpec.treutler(level)), **options)
t = time.perf_counter()
first = calc.singlepoint(atoms, charge=0, multiplicity=1, properties=("energy", "forces"))
t_first = time.perf_counter() - t
cand = calc._candidate
t = time.perf_counter()
second = cand.singlepoint(atoms, charge=0, multiplicity=1, properties=("energy", "forces", "density"))
t_second = time.perf_counter() - t
dens = second.density
meta = {"id": sid, "jk": jk, "level": level, "atoms_bohr": atoms,
        "precision_singlepoint": {"energy": float(first.energy), "iterations": first.iterations, "seconds": t_first,
                                  "initial_guess": first.initial_guess},
        "calculator_singlepoint": {"energy": float(second.energy), "iterations": second.iterations, "seconds": t_second,
                                   "initial_guess": second.initial_guess, "converged": bool(second.converged)},
        "density_shape": list(np.shape(dens.matrix)), "density_representation": getattr(dens, "_representation", None),
        "shells": [[int(sh.atom_index), int(sh.angular_momentum), [float(p.exponent) for p in sh.primitives]] for sh in dens._shells]}
np.savez(out, density=np.array(dens.matrix), forces_first=np.array(first.forces), forces_second=np.array(second.forces),
         meta=json.dumps(meta, default=str))
print(json.dumps({k: meta[k] for k in ("jk", "level", "precision_singlepoint", "calculator_singlepoint", "density_shape")}, default=str))
