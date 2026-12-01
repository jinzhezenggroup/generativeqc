import json, sys, time
import cupy, gpu4pyscf, pyscf
from gpu4pyscf.dft import rks
from pyscf import gto
mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="6-31g*", cart=False, verbose=0)
out = {"gpu4pyscf": gpu4pyscf.__version__, "file": gpu4pyscf.__file__, "cupy": cupy.__version__, "pyscf": pyscf.__version__}
for jk in ("direct", "df"):
    mf = rks.RKS(mol, xc="HYB_GGA_XC_WB97X")
    if jk == "df":
        mf = mf.density_fit(auxbasis="def2-universal-jkfit")
    mf.grids.level = 3
    t = time.perf_counter(); e = float(mf.kernel()); g = mf.nuc_grad_method(); g.grid_response = True
    f = cupy.asnumpy(g.kernel()); out[jk] = {"energy": e, "converged": bool(mf.converged), "seconds": time.perf_counter() - t,
                                             "grad_max": float(abs(f).max())}
print(json.dumps(out))
