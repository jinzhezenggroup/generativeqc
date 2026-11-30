"""Compare what the two engines actually converge to on one rMD17 tune structure.

GQC: PrecisionCalculator standard (the stream settings); prints the resolved
convergence controls and the final SCF residual history. GPU4PySCF: the
stream default (conv_tol 1e-9) and tightened variants, printing cycles, time
and the force change relative to the tightest variant.

Usage: python -u convergence_probe.py {gqc,gpu4pyscf} GEOMETRIES.json MOLECULE ID BASIS_DIR
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bse_inputs  # noqa: E402

BOHR = 0.529177210903
Z = {"H": 1, "C": 6, "N": 7, "O": 8}


def main(engine: str, geometries: str, molecule: str, sid: str, basis_dir: str) -> None:
    entry = json.loads(Path(geometries).read_text())[molecule]
    atoms = [(s, [c / BOHR for c in xyz]) for s, xyz in zip(entry["symbols"], entry["samples"][sid], strict=True)]
    present = {Z[s] for s, _ in atoms}
    orb = bse_inputs.read(Path(basis_dir) / "bse-def2-svp-v1.json.xz")
    aux = bse_inputs.read(Path(basis_dir) / "bse-def2-universal-jfit-v1.json.xz")
    if engine == "gqc":
        from generativeqc import GridSpec, KsOptions, PrecisionCalculator
        scratch = Path("/tmp/rmd17-convergence-probe")
        scratch.mkdir(exist_ok=True)
        calc = PrecisionCalculator(method="pbe-rks", device="cuda",
                                   basis=bse_inputs.gqc_basis(orb, present, scratch, "orbital"),
                                   basis_representation="spherical", density_fitting="cuda",
                                   auxiliary_basis=bse_inputs.gqc_basis(aux, present, scratch, "auxiliary"),
                                   ks_options=KsOptions(grid=GridSpec.treutler(5)))
        owner = calc.prepare_batch([atoms], charges=[0], multiplicities=[1], warm_start=False)
        try:
            tick = time.perf_counter()
            item = owner.execute(strict=True, properties=("energy", "forces")).items[0]
            seconds = time.perf_counter() - tick
            k = item.ks_diagnostic.to_payload() if item.ks_diagnostic else {}
            hist = k.get("history") or []
            candidate = calc._candidate
            print(json.dumps({
                "seconds": seconds, "iterations": item.iterations, "fock_builds": item.fock_builds,
                "energy": item.energy, "initial_guess": item.initial_guess,
                "controls": {n: getattr(candidate, n, None) for n in ("_energy_tolerance", "_density_tolerance",
                                                                       "_screening_tolerance", "_max_iterations", "_diis_history")},
                "history": [(h["iteration"], h.get("energy_change"), h.get("density_change_max"), h.get("physical_residual_max"))
                            for h in hist],
            }, indent=1, default=str))
        finally:
            owner.close()
    else:
        import cupy as cp
        import numpy as np
        from gpu4pyscf.dft import rks
        from pyscf import gto
        mol = gto.M(atom=atoms, unit="Bohr", basis=bse_inputs.pyscf_basis(orb, present), cart=False, verbose=0)
        out = {}
        for name, tol, gtol in (("default", 1e-9, None), ("tight-1e-12", 1e-12, None),
                                ("tight-1e-12-grad-1e-8", 1e-12, 1e-8), ("tight-1e-14-grad-1e-10", 1e-14, 1e-10)):
            mf = rks.RKS(mol, xc="PBE").density_fit(auxbasis=bse_inputs.pyscf_basis(aux, present))
            mf.grids.level = 5
            mf.conv_tol = tol
            mf.conv_tol_grad = gtol
            tick = time.perf_counter()
            energy = float(mf.kernel())
            g = mf.nuc_grad_method()
            g.grid_response = True
            forces = -cp.asnumpy(g.kernel())
            cp.cuda.runtime.deviceSynchronize()
            out[name] = {"seconds": time.perf_counter() - tick, "cycles": int(mf.cycles), "energy": energy,
                         "converged": bool(mf.converged), "forces": forces}
        ref = out["tight-1e-14-grad-1e-10"]
        print(json.dumps({n: {"seconds": v["seconds"], "cycles": v["cycles"], "converged": v["converged"],
                              "dE_vs_tightest": v["energy"] - ref["energy"],
                              "dF_max_vs_tightest": float(np.abs(v["forces"] - ref["forces"]).max())}
                          for n, v in out.items()}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:6])
