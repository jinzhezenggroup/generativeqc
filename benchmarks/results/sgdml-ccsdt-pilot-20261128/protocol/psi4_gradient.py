"""Psi4 all-electron PK-RHF conventional CCSD(T) analytic gradient for one sGDML sample.

Usage: python -I psi4_gradient.py <geometries.json> <molecule> <sample-id> <out.json>
Psi4's bundled orbital basis is used, matching the program that produced the labels.
Forces are reported in Eh/Bohr in the input Cartesian frame (no_com/no_reorient).
"""

from __future__ import annotations

import json
import os
import platform
import resource
import sys
import time


def cpu_model() -> str:
    with open("/proc/cpuinfo") as stream:
        for line in stream:
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return "unknown"


def main() -> None:
    geometries, mol, sample, out = sys.argv[1:5]
    entry = json.load(open(geometries))[mol]
    xyz = entry["samples"][sample]
    threads = int(os.environ.get("PROTOCOL_THREADS", "16"))
    import psi4

    psi4.set_num_threads(threads)
    psi4.set_memory(os.environ.get("PROTOCOL_MEMORY", "90 GB"))
    psi4.core.set_output_file(out.replace(".json", ".psi4.txt"), False)
    lines = [f"{s} {x!r} {y!r} {z!r}" for s, (x, y, z) in zip(entry["symbols"], xyz, strict=True)]
    psi4.geometry("0 1\n" + "\n".join(lines) + "\nunits angstrom\nsymmetry c1\nno_com\nno_reorient\n")
    settings = {
        "basis": entry["basis"],
        "reference": "rhf",
        "scf_type": "pk",
        "freeze_core": False,
        "cc_type": "conv",
        "qc_module": "ccenergy",
        "e_convergence": 1e-10,
        "d_convergence": 1e-10,
        "ints_tolerance": 1e-14,
        "maxiter": 200,
        "ccenergy__e_convergence": 1e-10,
        "ccenergy__r_convergence": 1e-9,
        "cclambda__r_convergence": 1e-9,
    }
    psi4.set_options(settings)
    start = time.perf_counter()
    grad, wfn = psi4.gradient("ccsd(t)", return_wfn=True)
    elapsed = time.perf_counter() - start
    g = grad.np.tolist()
    record = {
        "molecule": mol,
        "sample": sample,
        "variant": "ae_pk_gradient",
        "basis": entry["basis"],
        "settings": settings,
        "total_energy": float(psi4.core.variable("CURRENT ENERGY")),
        "forces_eh_per_bohr": [[-c for c in row] for row in g],
        "frozen_docc": int(wfn.frzcpi().sum()),
        "nmo": int(wfn.nmo()),
        "wall_seconds": elapsed,
        "threads": threads,
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "psi4": psi4.__version__,
        "host": platform.node(),
        "cpu_model": cpu_model(),
        "qcel_bohr2angstroms": psi4.constants.bohr2angstroms,
    }
    with open(out, "w") as stream:
        json.dump(record, stream, indent=1)


if __name__ == "__main__":
    main()
