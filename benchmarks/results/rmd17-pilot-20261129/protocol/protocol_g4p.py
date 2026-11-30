"""rMD17 protocol reproduction with GPU4PySCF 1.9.0 (run on the qz H100 notebook).

PBE/def2-SVP restricted KS, conv_tol 1e-12, on the first N tune IDs of each
molecule, for a fixed set of variants that separate the RI-J approximation,
grid density and grid-weight response. Writes one JSON line per (sample,
variant) with the energy in Eh and forces in Eh/Bohr; labels are not read.

Usage: python -u protocol_g4p.py INPUT_DIR OUTPUT.jsonl N
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

VARIANTS = {
    # name: (auxbasis or None for exact J, grid level, grid response)
    "jfit-l9-response": ("def2-universal-jfit", 9, True),
    "jfit-l9-noresponse": ("def2-universal-jfit", 9, False),
    "exactJ-l9-response": (None, 9, True),
    "jfit-l5-response": ("def2-universal-jfit", 5, True),
    "jfit-l3-response": ("def2-universal-jfit", 3, True),
}


def main(input_dir: str, output: str, count: str) -> None:
    import cupy as cp
    import gpu4pyscf
    import pyscf
    from gpu4pyscf.dft import rks
    from pyscf import gto

    root = Path(input_dir)
    geometries = json.loads((root / "geometries.json").read_text())
    out = Path(output).open("x")
    for mol_name, entry in geometries.items():
        ids = (root / f"{mol_name}-tune.txt").read_text().split()[: int(count)]
        for sid in ids:
            atoms = [(s, xyz) for s, xyz in zip(entry["symbols"], entry["samples"][sid], strict=True)]
            mol = gto.M(atom=atoms, unit="Angstrom", basis="def2-svp", cart=False, verbose=0)
            for name, (aux, level, response) in VARIANTS.items():
                tick = time.perf_counter()
                mf = rks.RKS(mol, xc="PBE")
                if aux:
                    mf = mf.density_fit(auxbasis=aux)
                mf.grids.level = level
                mf.conv_tol = 1e-12
                energy = float(mf.kernel())
                grad = mf.nuc_grad_method()
                grad.grid_response = response
                gradient = cp.asnumpy(grad.kernel())
                cp.cuda.runtime.deviceSynchronize()
                row = {"molecule": mol_name, "id": sid, "variant": name, "auxbasis": aux,
                       "grid_level": level, "grid_response": response,
                       "grid_points": int(len(mf.grids.weights)), "converged": bool(mf.converged),
                       "energy_hartree": energy, "forces_hartree_per_bohr": (-gradient).tolist(),
                       "nao": int(mol.nao_nr()), "seconds": time.perf_counter() - tick,
                       "versions": {"gpu4pyscf": gpu4pyscf.__version__, "pyscf": pyscf.__version__}}
                out.write(json.dumps(row) + "\n")
                out.flush()
            print("done", mol_name, sid, flush=True)
    out.close()


if __name__ == "__main__":
    main(*sys.argv[1:4])
