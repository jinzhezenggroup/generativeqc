"""Claude diagnostic: which SCF state PySCF reaches from different guesses, and internal stability.
Development configurations only (rxn6795:56, rxn9584:663). Not a gate run."""
import json, sys, time
from pathlib import Path
import numpy as np
RUN = Path(sys.argv[1]); BASIS = Path(sys.argv[2]); OUT = Path(sys.argv[3])
sys.path.insert(0, str(RUN))
import bse_inputs
from pyscf import gto, dft, lib
from pyscf.data.elements import charge
geoms = json.loads((RUN / "cases/geometries.json").read_text())
obas = bse_inputs.read(BASIS / "bse-6-31g_st_-v1.json.xz")
abas = bse_inputs.read(BASIS / "bse-def2-universal-jkfit-v1.json.xz")
level = int(sys.argv[4]) if len(sys.argv) > 4 else 3
rows = []
for stream, g in geoms.items():
    (sid, xyz), = g["samples"].items()
    syms = g["symbols"]; Z = {charge(s) for s in syms}
    mol = gto.M(atom=[(s, p) for s, p in zip(syms, xyz)], unit="Angstrom",
                basis=bse_inputs.pyscf_basis(obas, Z), cart=False, verbose=0)
    aux = bse_inputs.pyscf_basis(abas, Z)
    def new():
        mf = dft.RKS(mol, xc="HYB_GGA_XC_WB97X").density_fit(auxbasis=aux)
        mf.grids.level = level; mf.conv_tol = 1e-10; mf.max_cycle = 200
        return mf
    for guess in ("minao", "huckel", "atom", "1e"):
        t = time.time(); mf = new(); mf.init_guess = guess
        e = mf.kernel()
        nocc = int((mf.mo_occ > 0).sum()); ev = mf.mo_energy
        row = {"id": sid, "nao": mol.nao, "guess": guess, "converged": bool(mf.converged), "energy": float(e),
               "cycles": getattr(mf, "cycles", None), "homo": float(ev[nocc-1]), "lumo": float(ev[nocc]),
               "gap": float(ev[nocc] - ev[nocc-1])}
        mo_i, _, stable_i, _ = mf.stability(return_status=True)
        row["internal_stable"] = bool(stable_i)
        if not stable_i:
            mf2 = new(); e2 = mf2.kernel(mf.make_rdm1(mo_i, mf.mo_occ))
            n2 = int((mf2.mo_occ > 0).sum())
            row.update(after_follow_energy=float(e2), after_follow_converged=bool(mf2.converged),
                       after_follow_gap=float(mf2.mo_energy[n2] - mf2.mo_energy[n2-1]))
            _, _, s2, _ = mf2.stability(return_status=True); row["after_follow_stable"] = bool(s2)
        row["seconds"] = round(time.time() - t, 1)
        print(json.dumps(row), flush=True); rows.append(row)
OUT.write_text(json.dumps(rows, indent=1) + "\n")
