"""GPU4PySCF energy / gradient / Hessian on HORM geometries (one process, ordered stream).

Usage: python g4p_hessian.py --samples a.npz[,b.npz] --ids ... --xc b3lyp|wb97x --mode direct|df
         --settings default|matched --out DIR [--grid-level 3] [--no-grad]

settings=default : GPU4PySCF defaults (secondary SG-1 (50,194) CPHF grid, no grid response),
                   i.e. what HORM's production used.
settings=matched : primary grid also for CPHF (cphf_grids = grids), Hessian and gradient
                   grid_response=True, conv_tol_cpscf 1e-10 -- the derivative GenerativeQC computes.
Basis 6-31g* with cart=False; DF uses PySCF's default auxiliary basis (cc-pvdz-jkfit for 6-31g*),
recorded at runtime. Coordinates: HORM Angstrom / 0.52917721092, passed in Bohr.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback

import numpy as np

BOHR = 0.52917721092
SYM = {1: "H", 6: "C", 7: "N", 8: "O"}


def load_samples(paths):
    out = {}
    for p in paths.split(","):
        d = np.load(p)
        for k in d.files:
            i, field = k.split("/")
            out.setdefault((os.path.basename(p), i), {})[field] = d[k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--xc", required=True)
    ap.add_argument("--mode", choices=("direct", "df"), required=True)
    ap.add_argument("--settings", choices=("default", "matched"), required=True)
    ap.add_argument("--grid-level", type=int, default=3)
    ap.add_argument("--no-grad", action="store_true")
    ap.add_argument("--cart", action="store_true", help="Cartesian (6d) basis functions")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import cupy
    import gpu4pyscf
    import pyscf
    from gpu4pyscf.dft import rks
    from pyscf import gto

    os.makedirs(a.out, exist_ok=False)
    samples = load_samples(a.samples)
    log = open(os.path.join(a.out, "records.jsonl"), "w")
    log.write(json.dumps({"event": "versions", "gpu4pyscf": gpu4pyscf.__version__, "pyscf": pyscf.__version__,
                          "cupy": cupy.__version__, "config": vars(a), "wall_clock": time.time()}) + "\n")
    for k, sid in enumerate(a.ids.split(",")):
        hits = [v for (f, i), v in samples.items() if i == sid]
        r = hits[0]
        z = r["charges"].astype(int).ravel()
        pos = r["pos"].astype(np.float64).reshape(-1, 3) / BOHR
        rec = {"event": "run", "call_index": k, "id": sid, "natoms": int(z.size), "wall_start": time.time()}
        t = time.perf_counter()
        try:
            mol = gto.M(atom=[(SYM[int(q)], tuple(x)) for q, x in zip(z, pos)], unit="Bohr",
                        basis="6-31g*", cart=a.cart, charge=0, spin=0, verbose=0)
            mf = rks.RKS(mol, xc=a.xc)
            mf.grids.level = a.grid_level
            mf.conv_tol = 1e-10
            if a.mode == "df":
                mf = mf.density_fit()
            if a.settings == "matched":
                mf.cphf_grids = mf.grids
                mf.conv_tol_cpscf = 1e-10
            e = mf.kernel()
            cupy.cuda.Device().synchronize()
            rec["seconds_scf"] = time.perf_counter() - t
            rec.update(energy_Eh=float(e), converged=bool(mf.converged), nao=int(mol.nao),
                       ngrids=int(mf.grids.weights.size), conv_tol_cpscf=getattr(mf, "conv_tol_cpscf", None),
                       auxbasis=str(getattr(getattr(mf, "with_df", None), "auxbasis", None)),
                       naux=int(mf.with_df.auxmol.nao) if a.mode == "df" and getattr(mf.with_df, "auxmol", None) is not None else None)
            if not a.no_grad:
                t1 = time.perf_counter()
                g = mf.nuc_grad_method()
                if a.settings == "matched":
                    g.grid_response = True
                grad = g.kernel()
                cupy.cuda.Device().synchronize()
                rec["seconds_grad"] = time.perf_counter() - t1
                rec["grad_Eh_per_bohr"] = np.asarray(grad.get() if hasattr(grad, "get") else grad).tolist()
            t2 = time.perf_counter()
            h = mf.Hessian()
            if a.settings == "matched":
                h.grid_response = True
            hess = h.kernel()
            cupy.cuda.Device().synchronize()
            rec["seconds_hessian"] = time.perf_counter() - t2
            hess = np.asarray(hess.get() if hasattr(hess, "get") else hess)
            n = z.size
            H = hess.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
            np.save(os.path.join(a.out, f"H-{sid}-call{k}.npy"), H)
            rec.update(status="ok", seconds=time.perf_counter() - t, asym_max=float(np.abs(H - H.T).max()),
                       translation_max=float(np.abs(H.reshape(n, 3, n, 3).sum(axis=2)).max()),
                       hessian_auxbasis_response=getattr(h, "auxbasis_response", None),
                       hessian_grid_response=getattr(h, "grid_response", None),
                       peak_pool_bytes=int(cupy.get_default_memory_pool().total_bytes()))
        except Exception as exc:
            rec.update(status="failed", seconds=time.perf_counter() - t, error=repr(exc),
                       traceback=traceback.format_exc()[-4000:])
        rec["wall_end"] = time.time()
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(sid, rec["status"], f"{rec['seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
