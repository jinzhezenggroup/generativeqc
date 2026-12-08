"""Post-hoc: characterize GQC's converged density for t1x:C3H3NO3/rxn6966:201 with GPU4PySCF/PySCF.

Usage: python analyze_state.py STREAM_DIR BASIS_DIR OUT.json CAPTURE.npz [CAPTURE.npz ...]
GQC's public density uses the PySCF/libcint real-spherical AO order; the identity
map is checked by tr(PS) and by re-evaluating the energy of P in GPU4PySCF.
For each capture: Fock of P (same functional, J/K and grid), occupation of each
canonical orbital (aufbau or not), comparison with the GPU4PySCF ground state,
an SCF started from P, and the lowest eigenvalues of the real RKS orbital Hessian
at GQC's orbitals (CPU PySCF; a negative value means a saddle point).
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.linalg

stream_dir, basis_dir, out = sys.argv[1:4]
captures = sys.argv[4:]
sys.path.insert(0, stream_dir)
import bse_inputs  # noqa: E402
import cupy as cp  # noqa: E402
from gpu4pyscf.dft import rks as grks  # noqa: E402
from pyscf import dft, gto, lib  # noqa: E402
from pyscf.soscf import newton_ah  # noqa: E402

lib.num_threads(16)
Z = {"H": 1, "C": 6, "N": 7, "O": 8}
results = {"id": "t1x:C3H3NO3/rxn6966:201", "label_energy_eh": -396.323296338787, "captures": {}, "gpu4pyscf_ground": {}}
ground = {}


def bases(atoms):
    present = {Z[s] for s, _ in atoms}
    orbital = bse_inputs.pyscf_basis(bse_inputs.read(Path(basis_dir) / "bse-6-31g_st_-v1.json.xz"), present)
    aux = bse_inputs.pyscf_basis(bse_inputs.read(Path(basis_dir) / "bse-def2-universal-jkfit-v1.json.xz"), present)
    return orbital, aux


def g4p(mol, aux, jk, level):
    mf = grks.RKS(mol, xc="HYB_GGA_XC_WB97X")
    if jk == "df":
        mf = mf.density_fit(auxbasis=aux)
    mf.grids.level = level
    return mf


def canonical(mf, P, S):
    F = cp.asnumpy(mf.get_fock(dm=cp.asarray(P)))
    e, C = scipy.linalg.eigh(F, S)
    occ = np.einsum("pi,pq,qr,rs,si->i", C, S, P, S, C)  # occupation of each canonical orbital
    return F, e, C, occ


for path in captures:
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    atoms = [(s, xyz) for s, xyz in meta["atoms_bohr"]]
    jk, level = meta["jk"], meta["level"]
    key = f"gqc-{jk}-l{level}"
    orbital, aux = bases(atoms)
    mol = gto.M(atom=atoms, unit="Bohr", basis=orbital, cart=False, verbose=0)
    S = mol.intor("int1e_ovlp")
    # GQC keeps the BSE shell order (s, sp, sp, d); PySCF sorts shells by l per atom. Match shells by
    # (atom, l, exponents); the AO order inside a shell is the shared PySCF/libcint real-spherical order.
    pys = {}
    for b in range(mol.nbas):
        assert mol.bas_nctr(b) == 1
        k = (int(mol.bas_atom(b)), int(mol.bas_angular(b)), tuple(np.round(mol.bas_exp(b), 8)))
        assert k not in pys
        pys[k] = int(mol.ao_loc[b])
    perm = []
    for atom, l, exps in meta["shells"]:
        start = pys.pop((atom, l, tuple(np.round(exps, 8))))
        perm.extend(range(start, start + 2 * l + 1))
    assert not pys and len(perm) == mol.nao
    perm = np.array(perm)
    Pg = np.asarray(z["density"])
    P = np.zeros_like(Pg)
    P[np.ix_(perm, perm)] = Pg
    nocc = mol.nelectron // 2
    tr = float(np.trace(P @ S))
    scale = 2.0 if abs(tr - nocc) < 1e-6 else 1.0  # per-spin matrix -> spin-summed
    P = scale * P
    rec = {"capture": meta, "nao": mol.nao, "nocc": nocc, "tr_PS_raw": tr, "density_scale_applied": scale,
           "tr_PS": float(np.trace(P @ S)), "idempotency_max": float(np.abs(P @ S @ P - 2 * P).max())}
    gk = (jk, level)
    if gk not in ground:
        mf0 = g4p(mol, aux, jk, level)
        e0 = float(mf0.kernel())
        P0 = cp.asnumpy(mf0.make_rdm1())
        ground[gk] = {"energy": e0, "P": P0, "mo_energy": cp.asnumpy(mf0.mo_energy)}
        results["gpu4pyscf_ground"][f"{jk}-l{level}"] = {
            "energy": e0, "converged": bool(mf0.converged), "homo": float(ground[gk]["mo_energy"][nocc - 1]),
            "lumo": float(ground[gk]["mo_energy"][nocc]), "gap": float(ground[gk]["mo_energy"][nocc] - ground[gk]["mo_energy"][nocc - 1]),
            "mo_energy_around_homo": ground[gk]["mo_energy"][nocc - 4:nocc + 3].tolist()}
    g = ground[gk]
    mf1 = g4p(mol, aux, jk, level)
    rec["gpu4pyscf_energy_of_gqc_density"] = float(mf1.energy_tot(dm=cp.asarray(P)))
    rec["minus_gqc_energy"] = rec["gpu4pyscf_energy_of_gqc_density"] - meta["calculator_singlepoint"]["energy"]
    F, e, C, occ = canonical(mf1, P, S)
    occupied = np.where(occ > 1.0)[0]
    rec["canonical_occupation_max_min"] = [float(occ.max()), float(occ.min())]
    if len(occupied) != nocc:
        raise SystemExit(f"{key}: {len(occupied)} canonical orbitals above occupation 1, expected {nocc}; tr_PS {tr}")
    rec["canonical_occupations_rounded_unique"] = sorted(set(np.round(occ, 6).tolist()))
    rec["occupied_canonical_indices"] = occupied.tolist()
    rec["aufbau"] = bool((occupied == np.arange(nocc)).all())
    rec["holes_below_fermi"] = [{"index": int(i), "eps": float(e[i])} for i in range(nocc) if i not in set(occupied)]
    rec["particles_above_fermi"] = [{"index": int(i), "eps": float(e[i])} for i in occupied if i >= nocc]
    rec["eps_around_nocc"] = {int(i): [float(e[i]), float(occ[i])] for i in range(nocc - 4, nocc + 4)}
    rec["commutator_FPS_max"] = float(np.abs(F @ P @ S - S @ P @ F).max())
    # Occupied-space overlap with the GPU4PySCF ground state: eigenvalues of (1/4) P S P0 S restricted.
    M = 0.25 * (P @ S @ g["P"] @ S)
    ev = np.sort(np.real(np.linalg.eigvals(M)))[::-1][:nocc]
    rec["occupied_overlap_with_ground_smallest3"] = ev[-3:].tolist()
    rec["ground_energy_minus_gqc"] = g["energy"] - meta["calculator_singlepoint"]["energy"]
    # SCF from GQC's density.
    mf2 = g4p(mol, aux, jk, level)
    e_from = float(mf2.kernel(dm0=cp.asarray(P)))
    rec["gpu4pyscf_scf_from_gqc_density"] = {"energy": e_from, "converged": bool(mf2.converged),
                                             "minus_ground": e_from - g["energy"]}
    # Orbital Hessian at GQC's canonical orbitals, CPU PySCF with the same J/K and grid.
    try:
        mfc = dft.RKS(mol, xc="HYB_GGA_XC_WB97X")
        if jk == "df":
            mfc = mfc.density_fit(auxbasis=aux)
        mfc.grids.level = level
        mfc.grids.build()
        order = list(occupied) + [i for i in range(mol.nao) if i not in set(occupied)]
        Co = C[:, order]
        mo_occ = np.zeros(mol.nao)
        mo_occ[:nocc] = 2.0
        mfc.mo_coeff, mfc.mo_occ, mfc.mo_energy = Co, mo_occ, e[order]
        gvec, hop, hdiag = newton_ah.gen_g_hop_rhf(mfc, Co, mo_occ)
        rec["orbital_gradient_norm"] = float(np.linalg.norm(gvec))
        rec["orbital_hessian_diag_min"] = float(hdiag.min())
        x0 = [np.eye(hdiag.size)[i] for i in np.argsort(hdiag)[:4]]
        ev, vecs = lib.davidson(hop, x0, lambda dx, w, x: dx / (hdiag - w + 1e-6), tol=1e-7, nroots=3, max_cycle=300, verbose=0)
        rec["orbital_hessian_lowest3"] = [float(x) for x in np.atleast_1d(ev)]
        v = np.atleast_2d(vecs)[0].reshape(mol.nao - nocc, nocc)
        a, i = np.unravel_index(np.abs(v).argmax(), v.shape)
        rec["lowest_mode_dominant_rotation"] = {"occ_index_in_state": int(i), "vir_index_in_state": int(a),
                                                "occ_canonical": int(order[i]), "vir_canonical": int(order[nocc + a]),
                                                "weight": float(v[a, i] ** 2 / (v ** 2).sum())}
    except Exception as error:  # noqa: BLE001
        rec["hessian_error"] = repr(error)
    results["captures"][key] = rec
    print(key, json.dumps({k: rec.get(k) for k in ("tr_PS", "minus_gqc_energy", "aufbau", "holes_below_fermi",
                                                    "particles_above_fermi", "orbital_hessian_lowest3")}, default=float), flush=True)

Path(out).write_text(json.dumps(results, indent=1, default=float))
