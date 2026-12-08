"""Where a GPU4PySCF exact-J/K SCF spends its time on small molecules (tune diagnostic, qz H100).

Usage: python -u g4p_direct_profile.py INPUT_DIR BASIS_DIR OUTPUT.json XC STREAM [STREAM ...]

The Direct arm of GPU4PySCF 1.9.0 costs 7 to 10 s per structure from 8 to 19
atoms. For each stream this script computes the first three protocol IDs with
exact J/K at grid level 3, spherical BSE 6-31G(d), default thresholds:

- ID 1 absorbs the kernel compilation and is only timed as a whole;
- ID 2 runs its SCF with synchronised timers around the Coulomb/exchange
  builds, the XC integration and the diagonalisation (the timers are removed
  before the gradient, which copies the SCF object's members);
- ID 3 runs under cProfile (no timers) and the functions with the largest
  own time and cumulative time are kept.

The output says which phase holds the size-independent time. It is a
diagnostic of the reference program, not a measurement of either arm.
"""

from __future__ import annotations

import cProfile
import io
import json
import pstats
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stream"))
BOHR = 0.529177210903
Z = {"H": 1, "C": 6, "N": 7, "O": 8}


def main(input_dir: str, basis_dir: str, output: str, xc: str, *streams: str) -> None:
    import bse_inputs
    import cupy as cp
    import gpu4pyscf
    from gpu4pyscf.dft import rks
    from pyscf import gto

    root, basis = Path(input_dir), Path(basis_dir)
    geometries = json.loads((root / "geometries.json").read_text())
    orbital_bse = bse_inputs.read(basis / "bse-6-31g_st_-v1.json.xz")
    sync = cp.cuda.runtime.deviceSynchronize
    out = {"schema": "t1x-dft-pilot-g4p-direct-profile/1", "xc": xc, "gpu4pyscf": gpu4pyscf.__version__, "streams": {}}

    def build(entry, sid):
        present = {Z[s] for s in entry["symbols"]}
        mol = gto.M(atom=[(s, [c / BOHR for c in xyz]) for s, xyz in zip(entry["symbols"], entry["samples"][sid], strict=True)],
                    unit="Bohr", basis=bse_inputs.pyscf_basis(orbital_bse, present), cart=False, verbose=0)
        mf = rks.RKS(mol, xc=xc)
        mf.grids.level = 3
        return mol, mf

    def scf_and_force(mf, after_scf=lambda: None):
        tick = time.perf_counter()
        mf.kernel()
        sync()
        scf = time.perf_counter() - tick
        after_scf()
        tick = time.perf_counter() - scf
        grad = mf.nuc_grad_method()
        grad.grid_response = True
        grad.kernel()
        sync()
        return scf, time.perf_counter() - tick - scf

    for stream in streams:
        entry = geometries[stream]
        ids = (root / "ids" / f"{stream.replace('/', '__')}.txt").read_text().split()[:3]
        row = {"natoms": len(entry["symbols"]), "ids": ids}

        mol, mf = build(entry, ids[0])
        scf, force = scf_and_force(mf)
        row["first"] = {"scf_seconds": scf, "force_seconds": force, "cycles": int(getattr(mf, "cycles", -1)), "nao": int(mol.nao_nr())}

        mol, mf = build(entry, ids[1])
        acc = defaultdict(lambda: [0.0, 0])

        def timed(name, fn):
            def inner(*args, **kwargs):
                sync()
                tick = time.perf_counter()
                value = fn(*args, **kwargs)
                sync()
                acc[name][0] += time.perf_counter() - tick
                acc[name][1] += 1
                return value
            return inner

        wrapped = []
        for owner, name in ((mf, "get_veff"), (mf, "get_jk"), (mf, "get_j"), (mf, "get_k"), (mf, "eig"), (mf, "get_hcore"),
                            (mf, "get_ovlp"), (mf, "get_init_guess"), (mf._numint, "nr_rks")):
            if hasattr(owner, name) and name not in vars(owner):
                setattr(owner, name, timed(f"{type(owner).__name__}.{name}", getattr(owner, name)))
                wrapped.append((owner, name))

        def unwrap():
            for owner, name in wrapped:
                delattr(owner, name)
        scf, force = scf_and_force(mf, unwrap)
        row["timed"] = {"scf_seconds": scf, "force_seconds": force, "cycles": int(getattr(mf, "cycles", -1)),
                        "phases": {k: {"seconds": v[0], "calls": v[1]} for k, v in sorted(acc.items())}}

        mol, mf = build(entry, ids[2])
        profile = cProfile.Profile()
        profile.enable()
        scf, force = scf_and_force(mf)
        profile.disable()
        row["profiled"] = {"scf_seconds": scf, "force_seconds": force, "cycles": int(getattr(mf, "cycles", -1))}
        for key in ("tottime", "cumulative"):
            text = io.StringIO()
            pstats.Stats(profile, stream=text).strip_dirs().sort_stats(key).print_stats(35)
            row["profiled"][key] = [line for line in text.getvalue().splitlines() if line.strip()][-36:]
        out["streams"][stream] = row
        print(json.dumps({stream: {k: row[k] for k in ("natoms", "first", "timed")}}), flush=True)
    Path(output).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
