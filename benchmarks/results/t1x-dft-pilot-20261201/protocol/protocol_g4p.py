"""Transition1x protocol discrimination with GPU4PySCF 1.9.0 (run on the qz H100 notebook).

wB97X (Libxc HYB_GGA_XC_WB97X) restricted KS on the tune streams, for a fixed
set of variants that separate the d-function representation, the Coulomb and
exchange treatment (exact J/K, fitted J/K, fitted J with exact K), the grid
level and the 6-31G(d) data source. Writes one
JSON line per (sample, variant) with the energy in Eh and forces in Eh/Bohr;
published labels are not read here.

Usage: python -u protocol_g4p.py INPUT_DIR BASIS_DIR OUTPUT.jsonl [VARIANT ...]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stream"))

XC = "HYB_GGA_XC_WB97X"
Z = {"H": 1, "C": 6, "N": 7, "O": 8}
VARIANTS = {
    # name: (cart, auxiliary snapshot or None for exact J/K, grid level, orbital basis source)
    "sph-direct-l3": (False, None, 3, "bse"),
    "cart-direct-l3": (True, None, 3, "bse"),
    "sph-direct-l5": (False, None, 5, "bse"),
    "sph-dfjk-l3": (False, "bse-def2-universal-jkfit-v1.json.xz", 3, "bse"),
    "sph-direct-l3-pyscf631gs": (False, None, 3, "pyscf"),
    "sph-rij-exactk-l3": (False, "bse-def2-universal-jfit-v1.json.xz", 3, "bse"),
}
# Fitted Coulomb with exact exchange (density_fit(only_dfj=True)). GPU4PySCF 1.9.0
# has no only_dfj handling in its gradient modules, so these variants are energy only.
ONLY_DFJ = {"sph-rij-exactk-l3"}
CONV_TOL = 1e-10


def main(input_dir: str, basis_dir: str, output: str, *selected: str) -> None:
    import bse_inputs
    import cupy as cp
    import gpu4pyscf
    import pyscf
    from gpu4pyscf.dft import rks
    from pyscf import gto
    from pyscf.dft import libxc

    root, basis = Path(input_dir), Path(basis_dir)
    geometries = json.loads((root / "geometries.json").read_text())
    orbital_bse = bse_inputs.read(basis / "bse-6-31g_st_-v1.json.xz")
    hyb, facs = libxc.parse_xc(XC)
    parsed_plain = {"hybrid": [float(v) for v in hyb], "components": [[int(i), float(c)] for i, c in facs]}
    out = Path(output).open("x")
    for stream in (root / "tune-streams.txt").read_text().split():
        entry = geometries[stream]
        present = {Z[s] for s in entry["symbols"]}
        ids = (root / "ids-protocol" / f"{stream.replace('/', '__')}.txt").read_text().split()
        for sid in ids:
            atoms = [(s, xyz) for s, xyz in zip(entry["symbols"], entry["samples"][sid], strict=True)]
            for name in selected or VARIANTS:
                cart, aux, level, source = VARIANTS[name]
                orbital = bse_inputs.pyscf_basis(orbital_bse, present) if source == "bse" else "6-31g*"
                mol = gto.M(atom=atoms, unit="Angstrom", basis=orbital, cart=cart, verbose=0)
                tick = time.perf_counter()
                row = {"stream": stream, "id": sid, "variant": name, "cart": cart, "auxbasis": aux,
                       "grid_level": level, "basis_source": source, "nao": int(mol.nao_nr()),
                       "xc": XC, "parsed_xc": parsed_plain,
                       "conv_tol": CONV_TOL,
                       "versions": {"gpu4pyscf": gpu4pyscf.__version__, "pyscf": pyscf.__version__}}
                try:
                    mf = rks.RKS(mol, xc=XC)
                    if aux:
                        mf = mf.density_fit(auxbasis=bse_inputs.pyscf_basis(bse_inputs.read(basis / aux), present),
                                            only_dfj=name in ONLY_DFJ)
                    mf.grids.level = level
                    mf.conv_tol = CONV_TOL
                    energy = float(mf.kernel())
                    forces = None
                    if name not in ONLY_DFJ:
                        grad = mf.nuc_grad_method()
                        grad.grid_response = True
                        forces = (-cp.asnumpy(grad.kernel())).tolist()
                    cp.cuda.runtime.deviceSynchronize()
                    row.update(status="returned", converged=bool(mf.converged),
                               cycles=int(getattr(mf, "cycles", -1)), nlc=str(getattr(mf, "nlc", "")),
                               only_dfj=bool(getattr(mf, "only_dfj", False)),
                               grid_points=int(len(mf.grids.weights)), energy_hartree=energy,
                               forces_hartree_per_bohr=forces)
                except Exception as error:  # recorded, not retried
                    row.update(status="failed", error_type=type(error).__name__, error=str(error)[:2000])
                row["seconds"] = time.perf_counter() - tick
                out.write(json.dumps(row) + "\n")
                out.flush()
            print("done", stream, sid, flush=True)
    out.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
