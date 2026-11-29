"""Stream sGDML samples through Psi4 DFOCC full-DF CCSD(T) analytic gradients on CPU.

Usage:
  python -B -u -I psi4_dfocc_stream.py --geometries G.json --molecule M --ids IDS.txt \
      --threads 8 --memory-gib 24 --expected-cpu 9462 --out DIR

Same-level counterpart of the GenerativeQC `full_df` arm: DISK_DF RHF and
DFOCC CCSD(T) sharing one auxiliary basis (cc-pVXZ-JKFIT as both
DF_BASIS_SCF and DF_BASIS_CC), all-electron, convergence settings pinned as in
benchmarks/results/ccsdt-external-forces-20261125/run.py.  Psi4's bundled
basis files are used; their decimals were checked equal to the PySCF-derived
GenerativeQC snapshots (README, step 2).

One process computes the structures consecutively (psi4.core.clean() between
structures).  Timing and label-free quality gates mirror gpu/gqc_stream.py.
The worker exits before computing if the CPU model does not contain
--expected-cpu.
"""

from __future__ import annotations

import time

T0 = time.perf_counter()
WALL0 = time.time()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import resource  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

AUX = {"cc-pvdz": "cc-pvdz-jkfit", "cc-pvtz": "cc-pvtz-jkfit"}
NET_FORCE_GATE = 1e-6
NET_TORQUE_GATE = 1e-5
BOHR = 0.52917721067


def cpu_model() -> str:
    with open("/proc/cpuinfo") as stream:
        for line in stream:
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return "unknown"


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def gates(xyz_bohr: list, energy: float, forces: list) -> dict:
    finite = math.isfinite(energy) and all(math.isfinite(c) for row in forces for c in row)
    net = [sum(row[a] for row in forces) for a in range(3)]
    n = len(xyz_bohr)
    c = [sum(p[a] for p in xyz_bohr) / n for a in range(3)]
    t = [0.0, 0.0, 0.0]
    for p, f in zip(xyz_bohr, forces, strict=True):
        r = [p[a] - c[a] for a in range(3)]
        t[0] += r[1] * f[2] - r[2] * f[1]
        t[1] += r[2] * f[0] - r[0] * f[2]
        t[2] += r[0] * f[1] - r[1] * f[0]
    nm, tm = max(map(abs, net)), max(map(abs, t))
    return {"G2_finite": finite, "net_force_max": nm, "G3_net_force": finite and nm <= NET_FORCE_GATE,
            "net_torque_max": tm, "G4_net_torque": finite and tm <= NET_TORQUE_GATE}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometries", type=Path, required=True)
    parser.add_argument("--molecule", required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--memory-gib", type=int, default=24)
    parser.add_argument("--expected-cpu", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = cpu_model()
    if args.expected_cpu not in model:
        raise SystemExit(f"CPU model mismatch: {model!r} lacks {args.expected_cpu!r}")
    args.out.mkdir(parents=True, exist_ok=False)
    entry = json.loads(args.geometries.read_text())[args.molecule]
    order = [line.strip() for line in args.ids.read_text().splitlines() if line.strip()]
    basis = entry["basis"]

    t_import = time.perf_counter()
    import psi4

    t_imported = time.perf_counter()
    core_so = Path(psi4.core.__file__)
    ldd = subprocess.run(["ldd", str(core_so)], capture_output=True, text=True).stdout
    blas = sorted({line.split()[0] for line in ldd.splitlines() if any(k in line for k in ("mkl", "blas", "lapack", "gomp", "iomp"))})
    psi4.set_num_threads(args.threads)
    psi4.set_memory(f"{args.memory_gib} GB")
    psi4.core.set_output_file(str(args.out / "psi4.txt"), False)
    settings = {
        "basis": basis, "puream": True, "reference": "rhf", "freeze_core": False,
        "scf_type": "disk_df", "cc_type": "df", "qc_module": "occ",
        "e_convergence": 1e-12, "d_convergence": 1e-10, "maxiter": 200, "ints_tolerance": 1e-14,
        "dfocc__e_convergence": 1e-12, "dfocc__r_convergence": 1e-10,
        "df_basis_scf": AUX[basis], "df_basis_cc": AUX[basis], "df_fitting_condition": 1e-10,
    }
    records = args.out / "records.jsonl"
    production = []
    for sid in order:
        xyz = entry["samples"][sid]
        row: dict = {"id": sid, "role": "production", "wall_start_unix": time.time()}
        start = time.perf_counter()
        try:
            psi4.core.clean()
            psi4.core.clean_variables()
            psi4.core.clean_options()
            psi4.set_options(settings)
            molecule = psi4.geometry(
                "0 1\n" + "\n".join(f"{s} {x!r} {y!r} {z!r}" for s, (x, y, z) in zip(entry["symbols"], xyz, strict=True))
                + "\nunits angstrom\nsymmetry c1\nno_com\nno_reorient\n"
            )
            grad, wfn = psi4.gradient("ccsd(t)", molecule=molecule, return_wfn=True)
            elapsed = time.perf_counter() - start
            energy = float(psi4.variable("CCSD(T) TOTAL ENERGY"))
            forces = [[-float(c) for c in r] for r in grad.np.tolist()]
            xyz_bohr = [[c / BOHR for c in p] for p in xyz]
            row.update(status="returned", seconds=elapsed, energy=energy, forces_eh_per_bohr=forces,
                       G1_converged=True, nbf=wfn.basisset().nbf(),
                       naux=wfn.get_basisset("DF_BASIS_CC").nbf(),
                       scf_energy=float(psi4.variable("SCF TOTAL ENERGY")), **gates(xyz_bohr, energy, forces))
            row["passed"] = all(row[k] for k in ("G1_converged", "G2_finite", "G3_net_force", "G4_net_torque"))
        except Exception as error:  # psi4 raises on nonconvergence; recorded, not retried
            row.update(status="failed", seconds=time.perf_counter() - start, error_type=type(error).__name__,
                       error=str(error)[:4000], traceback=traceback.format_exc()[-8000:], passed=False)
        row["wall_end_unix"] = time.time()
        row["seconds_since_process_start"] = time.perf_counter() - T0
        row["max_rss_kib_so_far"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        with records.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        production.append(row)
    t_last = time.perf_counter()
    seconds = [r["seconds"] for r in production if r["status"] == "returned"]
    passed = [r for r in production if r["passed"]]
    summary = {
        "molecule": args.molecule, "basis": basis, "aux": AUX[basis], "settings": settings,
        "ids_file_sha256": hashlib.sha256(args.ids.read_bytes()).hexdigest(),
        "geometries_sha256": hashlib.sha256(args.geometries.read_bytes()).hexdigest(),
        "psi4": psi4.__version__, "threads": args.threads, "memory_gib": args.memory_gib,
        "cpu_model": model, "host": platform.node(), "affinity": sorted(os.sched_getaffinity(0)),
        "blas_libraries": blas, "process_start_unix": WALL0,
        "import_seconds": t_imported - t_import, "end_to_end_seconds": t_last - T0,
        "chain": {"sampled": len(order), "returned": len(seconds), "passed_qc": len(passed)},
        "failures": [{"id": r["id"], "error_type": r.get("error_type")} for r in production if r["status"] == "failed"],
        "per_structure_seconds": {"all_p50": quantile(seconds, 0.5), "all_p90": quantile(seconds, 0.9),
                                  "steady_p50": quantile(seconds[1:], 0.5), "steady_p90": quantile(seconds[1:], 0.9),
                                  "steady_mean": statistics.fmean(seconds[1:]) if len(seconds) > 1 else None},
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
