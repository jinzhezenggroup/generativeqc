"""GenerativeQC CUDA analytic Hessian on HORM geometries (one process, ordered stream).

Usage: python gqc_hessian.py --samples a.npz[,b.npz] --ids id,id,... --mode direct|df
         --method b3lyp-rks --basis 6-31gs.json --aux jkfit.json --out DIR [--grid-level 3]

The calculator is constructed once; each molecule is a separate public
``Calculator.hessian`` call (fresh SCF + full analytic Hessian), so the first call is
the cold/first-use sample and later calls are steady-state in the same process.
Coordinates are HORM float32 Angstrom converted with BOHR = 0.52917721092 (PySCF value),
shared with the GPU4PySCF driver so both engines see identical Bohr coordinates.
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


def find(samples, sid):
    hits = [v for (f, i), v in samples.items() if i == sid]
    if len(hits) != 1:
        raise KeyError(f"sample id {sid} matched {len(hits)} records")
    return hits[0]


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.generic,)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist() if x.size <= 64 else f"<ndarray {x.shape}>"
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--mode", choices=("direct", "df"), required=True)
    ap.add_argument("--method", default="b3lyp-rks")
    ap.add_argument("--basis", required=True)
    ap.add_argument("--aux", required=True)
    ap.add_argument("--grid-level", type=int, default=3)
    ap.add_argument("--energy-tolerance", type=float, default=1e-10)
    ap.add_argument("--density-tolerance", type=float, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid-gib", type=int, default=16)
    ap.add_argument("--integral-gib", type=int, default=8)
    ap.add_argument("--representation", choices=("spherical", "cartesian"), default="spherical")
    ap.add_argument("--grid-explicit", default="", help="radial,polar,azimuth product grid instead of Treutler")
    ap.add_argument("--device-gib", type=int, default=0,
                    help="explicit ResourceBudget device cap; 0 = no resource_budget (2 GiB default response cap)")
    a = ap.parse_args()

    from generativeqc import Calculator, GridSpec, KsOptions, ResourceBudget, import_bse
    from generativeqc.response_solver import GMRESOptions

    os.makedirs(a.out, exist_ok=False)
    prov = dict(source_version="pyscf-2.7.0", license="PySCF basis library data", representation=a.representation)
    basis = import_bse(a.basis, source="PySCF 2.7.0 6-31g*", **prov)
    aux = import_bse(a.aux, source="PySCF 2.7.0 cc-pvdz-jkfit", **prov) if a.mode == "df" else None
    t0 = time.perf_counter()
    calc = Calculator(
        method=a.method, basis=basis, device="cuda", precision="fp64",
        density_fitting="cuda" if a.mode == "df" else "none", auxiliary_basis=aux,
        energy_tolerance=a.energy_tolerance, density_tolerance=a.density_tolerance,
        ks_options=KsOptions(grid=GridSpec(**dict(zip(("radial_points", "angular_polar", "angular_azimuth"),
                                                       map(int, a.grid_explicit.split(",")))))
                             if a.grid_explicit else GridSpec.treutler(a.grid_level)),
        resource_budget=ResourceBudget(device_bytes=a.device_gib << 30) if a.device_gib else None,
    )
    construct_s = time.perf_counter() - t0
    try:
        caps = sorted(calc.second_order_capabilities)
    except Exception as exc:
        caps = "error: " + repr(exc)
    samples = load_samples(a.samples)
    log = open(os.path.join(a.out, "records.jsonl"), "w")
    log.write(json.dumps({"event": "construct", "seconds": construct_s, "second_order_capabilities": caps,
                          "config": vars(a), "wall_clock": time.time()}) + "\n")
    log.flush()
    for k, sid in enumerate(a.ids.split(",")):
        r = find(samples, sid)
        z = r["charges"].astype(int).ravel()
        pos_bohr = r["pos"].astype(np.float64).reshape(-1, 3) / BOHR
        atoms = [(SYM[int(q)], tuple(map(float, x))) for q, x in zip(z, pos_bohr)]
        rec = {"event": "hessian", "call_index": k, "id": sid, "natoms": int(z.size), "wall_start": time.time()}
        t = time.perf_counter()
        try:
            res = calc.hessian(
                atoms, solver_options=GMRESOptions(rtol=1e-10, atol=1e-12),
                output_budget_bytes=1 << 30, integral_budget_bytes=a.integral_gib << 30, grid_budget_bytes=a.grid_gib << 30,
            )
            rec["seconds"] = time.perf_counter() - t
            H = np.asarray(res.matrix, dtype=np.float64)
            np.save(os.path.join(a.out, f"H-{sid}-call{k}.npy"), H)
            n = z.size
            rec.update(status="ok", asym_max=float(np.abs(H - H.T).max()),
                       translation_max=float(np.abs(H.reshape(n, 3, n, 3).sum(axis=2)).max()),
                       diagnostics=jsonable(res.diagnostics))
        except Exception as exc:  # record and continue: failures are part of the denominator
            rec.update(status="failed", seconds=time.perf_counter() - t, error=repr(exc),
                       traceback=traceback.format_exc()[-4000:])
        rec["wall_end"] = time.time()
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(sid, rec["status"], f"{rec['seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
