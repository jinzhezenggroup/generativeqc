"""Psi4 conventional CCSD(T) energy variants for sGDML label-protocol discrimination.

Usage: python -I psi4_protocol.py <geometries.json> <molecule> <sample-id> <variant> <out.json>
Variants:
  ae_pk  all-electron, SCF_TYPE=PK, conventional CCENERGY
  fc_pk  frozen core,  SCF_TYPE=PK, conventional CCENERGY
  ae_df  all-electron, SCF_TYPE=DF (Psi4 default JKFIT), conventional CCENERGY
Energy-only.  Psi4's bundled orbital basis library is used on purpose: the
public labels were produced by Psi4 with its own basis files.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time

VARIANTS = {
    "ae_pk": {"freeze_core": False, "scf_type": "pk"},
    "fc_pk": {"freeze_core": True, "scf_type": "pk"},
    "ae_df": {"freeze_core": False, "scf_type": "df"},
}


def cpu_model() -> str:
    with open("/proc/cpuinfo") as stream:
        for line in stream:
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return "unknown"


def main() -> None:
    geometries, mol, sample, variant, out = sys.argv[1:6]
    entry = json.load(open(geometries))[mol]
    basis = entry["basis"]
    xyz = entry["samples"][sample]
    threads = int(os.environ.get("PROTOCOL_THREADS", "8"))
    import psi4

    psi4.set_num_threads(threads)
    psi4.set_memory(os.environ.get("PROTOCOL_MEMORY", "20 GB"))
    psi4.core.set_output_file(out.replace(".json", ".psi4.txt"), False)
    lines = [
        f"{s} {x!r} {y!r} {z!r}" for s, (x, y, z) in zip(entry["symbols"], xyz, strict=True)
    ]
    psi4.geometry(
        "0 1\n" + "\n".join(lines) + "\nunits angstrom\nsymmetry c1\nno_com\nno_reorient\n"
    )
    settings = {
        "basis": basis,
        "reference": "rhf",
        "cc_type": "conv",
        "qc_module": "ccenergy",
        "e_convergence": 1e-10,
        "d_convergence": 1e-10,
        "r_convergence": 1e-9,
        "ints_tolerance": 1e-14,
        "maxiter": 200,
        **VARIANTS[variant],
    }
    psi4.set_options(settings)
    start = time.perf_counter()
    energy, wfn = psi4.energy("ccsd(t)", return_wfn=True)
    elapsed = time.perf_counter() - start
    var = psi4.core.variables()
    record = {
        "molecule": mol,
        "sample": sample,
        "variant": variant,
        "basis": basis,
        "settings": {k: v for k, v in settings.items()},
        "total_energy": float(energy),
        "scf_energy": float(var["SCF TOTAL ENERGY"]),
        "ccsd_correlation_energy": float(var["CCSD CORRELATION ENERGY"]),
        "triples_energy": float(var["(T) CORRECTION ENERGY"]),
        "frozen_docc": int(wfn.frzcpi().sum()),
        "nmo": int(wfn.nmo()),
        "nalpha": int(wfn.nalpha()),
        "wall_seconds": elapsed,
        "threads": threads,
        "psi4": psi4.__version__,
        "host": platform.node(),
        "cpu_model": cpu_model(),
        "qcel_bohr2angstroms": psi4.constants.bohr2angstroms,
        "qcel_hartree2kcalmol": psi4.constants.hartree2kcalmol,
    }
    with open(out, "w") as stream:
        json.dump(record, stream, indent=1)


if __name__ == "__main__":
    main()
