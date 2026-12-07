"""Claude diagnostic: PySCF cold-guess energies for the two development configurations (L3)."""
import json, sys
from pathlib import Path
RUN = Path(sys.argv[1]); BASIS = Path(sys.argv[2])
sys.path.insert(0, str(RUN))
import bse_inputs
from pyscf import gto, dft
from pyscf.data.elements import charge
geoms = json.loads((RUN / "cases/geometries.json").read_text())
obas = bse_inputs.read(BASIS / "bse-6-31g_st_-v1.json.xz"); abas = bse_inputs.read(BASIS / "bse-def2-universal-jkfit-v1.json.xz")
for stream, g in geoms.items():
    (sid, xyz), = g["samples"].items(); syms = g["symbols"]; Z = {charge(s) for s in syms}
    mol = gto.M(atom=[(s, p) for s, p in zip(syms, xyz)], unit="Angstrom", basis=bse_inputs.pyscf_basis(obas, Z), cart=False, verbose=0)
    mf = dft.RKS(mol, xc="HYB_GGA_XC_WB97X").density_fit(auxbasis=bse_inputs.pyscf_basis(abas, Z)); mf.grids.level = 3
    for key in ("minao", "huckel", "atom", "1e"):
        dm = mf.get_init_guess(key=key)
        print(json.dumps({"id": sid, "guess": key, "first_energy": float(mf.energy_tot(dm))}), flush=True)
