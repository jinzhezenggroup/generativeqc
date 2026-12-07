"""Claude diagnostic: map GenerativeQC's converged high-state orbitals (observation.npz) into PySCF,
(1) restart PySCF SCF from that density, (2) run internal RKS stability on the state and follow it.
AO mapping copied from Codex's fixed_density.py. Development configurations only."""
import json, sys
from pathlib import Path
import numpy as np
from pyscf import gto, dft
P = Path("/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201")
SH = P / "stage2/round2/add19-scf-bisection-20261207T151243Z"
local = Path(sys.argv[1])            # copy of run-input (bse_inputs.py, dft_stream.py, cases)
out = Path(sys.argv[2])
sys.path.insert(0, str(local))
import bse_inputs, dft_stream
geoms = json.loads((local / "cases/geometries.json").read_text())
home = P / "inputs/basis"
rows = []
for case, stream in (("56", "C6H8O/rxn6795"), ("663", "C7H12/rxn9584")):
    g = geoms[stream]; (sid, xyz), = g["samples"].items(); symbols = g["symbols"]
    atoms = [(s, [v / dft_stream.BOHR for v in p]) for s, p in zip(symbols, xyz)]
    elements = {dft_stream.Z[s] for s in symbols}
    orbital = bse_inputs.pyscf_basis(bse_inputs.read(home / "bse-6-31g_st_-v1.json.xz"), elements)
    aux = bse_inputs.pyscf_basis(bse_inputs.read(home / "bse-def2-universal-jkfit-v1.json.xz"), elements)
    mol = gto.M(atom=atoms, unit="Bohr", basis=orbital, cart=False, verbose=0)
    S = mol.intor_symmetric("int1e_ovlp")
    with np.load(SH / f"runs/plain-l3-{case}-M2-1/observation.npz", allow_pickle=False) as v:
        left = mol.eval_gto("GTOval_sph", v["points"]); right = v["ao_values"]
        tr = np.arange(len(left)) % 4 != 0
        T, _, rank, _ = np.linalg.lstsq(left[tr], right[tr], rcond=None)
        ao_err = float(np.max(np.abs(left[~tr] @ T - right[~tr])))
        C = T @ v["coefficients"]; occ = np.asarray(v["occupations"], dtype=float)
    assert rank == mol.nao_nr() and ao_err < 5e-10, (rank, ao_err)
    def new():
        mf = dft.RKS(mol, xc="HYB_GGA_XC_WB97X").density_fit(auxbasis=aux)
        mf.grids.level = 3; mf.conv_tol = 1e-10; mf.max_cycle = 200
        return mf
    mf = new()
    dm = (C * occ) @ C.T
    e_fixed = float(mf.energy_tot(dm))
    # canonicalize within occupied and virtual blocks of the PySCF Fock at this density
    F = mf.get_fock(dm=dm)
    o = occ > 0
    def canon(Cs):
        e, U = np.linalg.eigh(Cs.T @ F @ Cs); return Cs @ U, e
    Co, eo = canon(C[:, o]); Cv, ev = canon(C[:, ~o])
    gvo = Cv.T @ F @ Co
    mf.mo_coeff = np.hstack([Co, Cv]); mf.mo_occ = np.concatenate([occ[o], occ[~o]])
    mf.mo_energy = np.concatenate([eo, ev]); mf.e_tot = e_fixed; mf.converged = True
    mo_i, _, stable, _ = mf.stability(return_status=True)
    row = {"id": sid, "gqc_density_energy_pyscf": e_fixed, "pyscf_vo_gradient_max": float(np.abs(gvo).max()),
           "homo": float(eo.max()), "lumo": float(ev.min()), "internal_stable": bool(stable)}
    if not stable:
        mf2 = new(); e2 = mf2.kernel(mf.make_rdm1(mo_i, mf.mo_occ))
        row.update(follow_energy=float(e2), follow_converged=bool(mf2.converged), follow_cycles=getattr(mf2, "cycles", None))
    mf3 = new(); e3 = mf3.kernel(dm)
    row.update(restart_from_gqc_energy=float(e3), restart_cycles=getattr(mf3, "cycles", None))
    print(json.dumps(row), flush=True); rows.append(row)
out.write_text(json.dumps(rows, indent=1) + "\n")
