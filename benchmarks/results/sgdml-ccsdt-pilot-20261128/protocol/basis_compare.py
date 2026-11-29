"""Compare Psi4 bundled vs PySCF basis decimals for H, C, O (contracted shells as (l, exps, coefs))."""
import sys
import psi4
from pyscf import gto

psi4.core.be_quiet()

def psi4_shells(name, sym):
    mol = psi4.geometry(f"0 {1 if sym != 'H' else 2}\n{sym} 0 0 0\nsymmetry c1\nno_com\nno_reorient\n")
    psi4.set_options({"basis": name, "puream": True, "reference": "uhf" if sym == "H" else "rhf"})
    key = "BASIS"
    bs = psi4.core.BasisSet.build(mol, key, name, fitrole="ORBITAL" if "fit" not in name else "JKFIT", other=name, puream=1)
    out = []
    for i in range(bs.nshell()):
        sh = bs.shell(i)
        out.append((sh.am, tuple(sh.exp(k) for k in range(sh.nprimitive)), tuple(sh.original_coef(k) for k in range(sh.nprimitive))))
    return out

def pyscf_shells(name, sym):
    out = []
    for shell in gto.basis.load(name, sym):
        l = shell[0]
        prims = shell[1:]
        ncol = len(prims[0]) - 1
        for c in range(ncol):
            pr = [(p[0], p[1 + c]) for p in prims if p[1 + c] != 0.0]
            out.append((l, tuple(x for x, _ in pr), tuple(y for _, y in pr)))
    return out

def canon(shells):
    return sorted((l, tuple(round(e, 10) for e in ex), tuple(round(c, 8) for c in co)) for l, ex, co in shells)

for name in ("cc-pvdz", "cc-pvtz", "cc-pvdz-jkfit", "cc-pvtz-jkfit"):
    for sym in ("H", "C", "O"):
        try:
            a = psi4_shells(name, sym)
        except Exception as err:
            print(name, sym, "psi4 error", type(err).__name__, str(err)[:120]); continue
        b = pyscf_shells(name, sym)
        ca, cb = canon(a), canon(b)
        # exponent-only comparison and normalized coefficient compare is subtle; report exact-shell match counts
        same = ca == cb
        ex_same = sorted((l, ex) for l, ex, _ in ca) == sorted((l, ex) for l, ex, _ in cb)
        print(f"{name:14s} {sym}: psi4 shells {len(a):3d} pyscf shells {len(b):3d} exps_equal {ex_same} coefs_equal(1e-8) {same} psi4_nbf_l {[s[0] for s in a]}")
