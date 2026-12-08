"""Post-hoc (t1x:C3H3NO3/rxn6966:201): energy along frontier orbital rotations at GQC's saddle and at the ground state,
and GPU4PySCF SCF restarts from rotated densities. Usage: python rotation_probe.py STREAM_DIR BASIS_DIR OUT.json SADDLE.npz GROUND.npz"""
import json, sys
from pathlib import Path
import numpy as np, scipy.linalg
stream_dir, basis_dir, out, saddle_npz, ground_npz = sys.argv[1:6]
sys.path.insert(0, stream_dir)
import bse_inputs, cupy as cp
from gpu4pyscf.dft import rks as grks
from pyscf import gto
Z = {"H": 1, "C": 6, "N": 7, "O": 8}

def load(path):
    z = np.load(path); meta = json.loads(str(z["meta"]))
    atoms = [(s, xyz) for s, xyz in meta["atoms_bohr"]]
    present = {Z[s] for s, _ in atoms}
    orb = bse_inputs.pyscf_basis(bse_inputs.read(Path(basis_dir) / "bse-6-31g_st_-v1.json.xz"), present)
    aux = bse_inputs.pyscf_basis(bse_inputs.read(Path(basis_dir) / "bse-def2-universal-jkfit-v1.json.xz"), present)
    mol = gto.M(atom=atoms, unit="Bohr", basis=orb, cart=False, verbose=0)
    pys = {}
    for b in range(mol.nbas):
        pys[(int(mol.bas_atom(b)), int(mol.bas_angular(b)), tuple(np.round(mol.bas_exp(b), 8)))] = int(mol.ao_loc[b])
    perm = []
    for atom, l, exps in meta["shells"]:
        s0 = pys.pop((atom, l, tuple(np.round(exps, 8)))); perm.extend(range(s0, s0 + 2 * l + 1))
    perm = np.array(perm); P = np.zeros((mol.nao, mol.nao)); P[np.ix_(perm, perm)] = z["density"]
    return mol, aux, meta, P

def mf_for(mol, aux, level):
    mf = grks.RKS(mol, xc="HYB_GGA_XC_WB97X").density_fit(auxbasis=aux); mf.grids.level = level; return mf

res = {}
for tag, path in (("saddle", saddle_npz), ("ground", ground_npz)):
    mol, aux, meta, P = load(path)
    level = meta["level"]; S = mol.intor("int1e_ovlp"); nocc = mol.nelectron // 2
    mf = mf_for(mol, aux, level)
    F = cp.asnumpy(mf.get_fock(dm=cp.asarray(P)))
    e, C = scipy.linalg.eigh(F, S)
    E0 = float(mf.energy_tot(dm=cp.asarray(P)))
    rec = {"level": level, "E0": E0, "homo": float(e[nocc - 1]), "lumo": float(e[nocc]), "scan": {}, "restarts": {}}
    pairs = {"homo->lumo": (nocc - 1, nocc), "homo-1->lumo": (nocc - 2, nocc), "homo->lumo+1": (nocc - 1, nocc + 1)}
    for name, (i, a) in pairs.items():
        row = []
        for th in (-0.3, -0.1, -0.05, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7):
            Cr = C.copy(); ci, ca = C[:, i].copy(), C[:, a].copy()
            Cr[:, i] = np.cos(th) * ci + np.sin(th) * ca; Cr[:, a] = -np.sin(th) * ci + np.cos(th) * ca
            D = 2 * Cr[:, :nocc] @ Cr[:, :nocc].T
            Et = float(mf.energy_tot(dm=cp.asarray(D)))
            row.append([th, Et - E0])
        rec["scan"][name] = row
    for th in (0.1, 0.3, 0.6):
        i, a = nocc - 1, nocc
        Cr = C.copy(); ci, ca = C[:, i].copy(), C[:, a].copy()
        Cr[:, i] = np.cos(th) * ci + np.sin(th) * ca; Cr[:, a] = -np.sin(th) * ci + np.cos(th) * ca
        D = 2 * Cr[:, :nocc] @ Cr[:, :nocc].T
        m2 = mf_for(mol, aux, level); E = float(m2.kernel(dm0=cp.asarray(D)))
        rec["restarts"][str(th)] = {"energy": E, "converged": bool(m2.converged), "minus_E0": E - E0}
    res[tag] = rec
    print(tag, json.dumps({k: rec[k] for k in ("E0", "homo", "lumo")}), json.dumps(rec["scan"]["homo->lumo"]), json.dumps(rec["restarts"]), flush=True)
Path(out).write_text(json.dumps(res, indent=1))
