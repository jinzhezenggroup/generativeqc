"""Stream rMD17 samples through one engine on one GPU: PBE/def2-SVP, RI-J (DF Coulomb).

Usage:
  python -B -u dft_stream.py --engine {gqc,gpu4pyscf} --geometries G.json --molecule M \
      --ids IDS.txt --orbital-basis O.json.xz --aux-basis A.json.xz --grid-level L \
      --gates GATES.json --out DIR [--repeat-first]

Same protocol for both engines (after the sGDML pilot, #3218): one fresh
process; samples in the order of IDS.txt (the manifest's random order); each
structure computed once from the engine's own cold guess; process-level caches
(JIT, prepared kernels) are reused as in production. ``--repeat-first``
recomputes the first ID after the stream (recorded separately, never counted).

Identical inputs: both engines receive the same Bohr coordinates (converted
from Angstrom with BOHR below), the same BSE basis snapshots, Treutler/Becke
grids of the same level (GQC GridSpec.treutler(L); GPU4PySCF grids.level = L)
and analytic forces with grid response. Convergence controls are each engine's
defaults unless --g4p-conv-tol/--g4p-conv-tol-grad tighten GPU4PySCF
to the convergence GQC actually reaches (recorded per run).

Timing: the end-to-end clock starts at interpreter entry, before importing the
engine, and stops after the last production record; per-structure wall time
brackets the energy + force call. Steady state is structures 2..N.

Quality gates (label-free; thresholds frozen in GATES.json before the measure
block): G1 converged; G2 energy and forces finite; G3 max |sum_i F_i| <=
net_force; G4 max |sum_i r_i x F_i| <= net_torque (about the centroid).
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
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
BOHR = 0.529177210903  # Angstrom per Bohr (CODATA 2018), applied identically to both engines
Z = {"H": 1, "C": 6, "N": 7, "O": 8}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def gates(atoms: list, energy: float, forces: list, limits: dict) -> dict:
    finite = math.isfinite(energy) and all(math.isfinite(c) for row in forces for c in row)
    net = [sum(row[a] for row in forces) for a in range(3)]
    n = len(atoms)
    centroid = [sum(xyz[a] for _, xyz in atoms) / n for a in range(3)]
    torque = [0.0, 0.0, 0.0]
    for (_, xyz), f in zip(atoms, forces, strict=True):
        r = [xyz[a] - centroid[a] for a in range(3)]
        torque[0] += r[1] * f[2] - r[2] * f[1]
        torque[1] += r[2] * f[0] - r[0] * f[2]
        torque[2] += r[0] * f[1] - r[1] * f[0]
    net_max, torque_max = max(abs(x) for x in net), max(abs(x) for x in torque)
    return {"G2_finite": finite, "net_force_max": net_max,
            "G3_net_force": finite and net_max <= limits["net_force"],
            "net_torque_max": torque_max,
            "G4_net_torque": finite and torque_max <= limits["net_torque"]}


def quantile(values: list, q: float):
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def gqc_runner(args, symbols):
    sys.path.insert(0, str(HERE))
    import bse_inputs
    from generativeqc import GridSpec, KsOptions, PrecisionCalculator

    present = {Z[s] for s in symbols}
    scratch = args.out / "basis"
    scratch.mkdir()
    orbital = bse_inputs.gqc_basis(bse_inputs.read(args.orbital_basis), present, scratch, "orbital")
    auxiliary = bse_inputs.gqc_basis(bse_inputs.read(args.aux_basis), present, scratch, "auxiliary")
    calc = PrecisionCalculator(method="pbe-rks", device="cuda", basis=orbital,
                               basis_representation="spherical", density_fitting="cuda",
                               auxiliary_basis=auxiliary,
                               ks_options=KsOptions(grid=GridSpec.treutler(args.grid_level)))
    settings = {"method": "pbe-rks", "policy": "standard", "density_fitting": "cuda",
                "grid": f"treutler({args.grid_level})",
                "grid_points": GridSpec.treutler(args.grid_level).point_count([Z[s] for s in symbols])}

    def run(atoms):
        value = calc.singlepoint(atoms, charge=0, multiplicity=1, properties=("energy", "forces"))
        k = value.ks_diagnostic
        return (float(value.energy), [list(map(float, f)) for f in value.forces], bool(value.converged),
                {"iterations": value.iterations, "fock_builds": getattr(value, "fock_builds", None),
                 "executed_backend": value.executed_backend,
                 "final_energy_change": float(value.energy_change), "final_density_rms": float(value.density_rms),
                 "final_physical_residual_rms": value.physical_residual_rms,
                 "final_physical_residual_max": getattr(k, "physical_residual_max", None) if k else None,
                 "final_density_change_max": getattr(k, "density_change_max", None) if k else None}, None)
    import cupy
    settings["versions"] = {"cupy": cupy.__version__}
    return run, settings


def gpu4pyscf_runner(args, symbols):
    sys.path.insert(0, str(HERE))
    import bse_inputs
    import cupy as cp
    from gpu4pyscf.dft import rks
    from pyscf import gto

    present = {Z[s] for s in symbols}
    orbital = bse_inputs.pyscf_basis(bse_inputs.read(args.orbital_basis), present)
    auxiliary = bse_inputs.pyscf_basis(bse_inputs.read(args.aux_basis), present)
    settings = {"xc": "PBE", "density_fit": "auxbasis from the same BSE snapshot",
                "grids.level": args.grid_level, "grid_response": True}

    def run(atoms):
        mol = gto.M(atom=[(s, xyz) for s, xyz in atoms], unit="Bohr", basis=orbital,
                    cart=False, verbose=0)
        mf = rks.RKS(mol, xc="PBE").density_fit(auxbasis=auxiliary)
        mf.grids.level = args.grid_level
        if args.g4p_conv_tol is not None:
            mf.conv_tol = args.g4p_conv_tol
        if args.g4p_conv_tol_grad is not None:
            mf.conv_tol_grad = args.g4p_conv_tol_grad
        energy = float(mf.kernel())
        grad = mf.nuc_grad_method()
        grad.grid_response = True
        forces = (-cp.asnumpy(grad.kernel())).tolist()
        cp.cuda.runtime.deviceSynchronize()
        settings.setdefault("conv_tol", float(mf.conv_tol))
        settings.setdefault("conv_tol_grad", None if mf.conv_tol_grad is None else float(mf.conv_tol_grad))
        settings.setdefault("grid_points_first", int(len(mf.grids.weights)))

        def diagnose():
            # Outside the timed interval: final orbital gradient (PySCF's own
            # convergence measure) and the AO commutator max|FDS - SDF|.
            dm = mf.make_rdm1()
            fock = mf.get_fock(dm=dm)
            s1e = mf.get_ovlp()
            gorb = mf.get_grad(mf.mo_coeff, mf.mo_occ, fock)
            comm = fock @ dm @ s1e - s1e @ dm @ fock
            return {"final_orbital_gradient_norm": float(cp.linalg.norm(gorb)),
                    "final_orbital_gradient_max": float(cp.abs(gorb).max()),
                    "final_commutator_max": float(cp.abs(comm).max())}
        return energy, forces, bool(mf.converged), {"cycles": int(getattr(mf, "cycles", -1))}, diagnose
    import gpu4pyscf
    import pyscf
    runtime = cp.cuda.runtime.runtimeGetVersion()
    settings["versions"] = {"gpu4pyscf": gpu4pyscf.__version__, "pyscf": pyscf.__version__,
                            "cupy": cp.__version__, "cuda_runtime": runtime}
    return run, settings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("gqc", "gpu4pyscf"), required=True)
    parser.add_argument("--geometries", type=Path, required=True)
    parser.add_argument("--molecule", required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--orbital-basis", type=Path, required=True)
    parser.add_argument("--aux-basis", type=Path, required=True)
    parser.add_argument("--grid-level", type=int, required=True)
    parser.add_argument("--gates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeat-first", action="store_true")
    parser.add_argument("--residuals", action="store_true",
                        help="GPU4PySCF: compute final residuals after each timed call (tune only)")
    parser.add_argument("--g4p-conv-tol", type=float, default=None, help="GPU4PySCF conv_tol (default: engine default)")
    parser.add_argument("--g4p-conv-tol-grad", type=float, default=None, help="GPU4PySCF conv_tol_grad (default: engine default)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    limits = json.loads(args.gates.read_text())
    entry = json.loads(args.geometries.read_text())[args.molecule]
    order = [line.strip() for line in args.ids.read_text().splitlines() if line.strip()]
    structures = {sid: [(s, [c / BOHR for c in xyz]) for s, xyz in zip(entry["symbols"], entry["samples"][sid], strict=True)]
                  for sid in order}

    smi_path = args.out / "nvidia-smi.csv"
    smi = subprocess.Popen(
        ["nvidia-smi", "--query-gpu=timestamp,index,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits", "-lms", "200"],
        stdout=smi_path.open("w"), stderr=subprocess.DEVNULL)
    t_import = time.perf_counter()
    run_engine, settings = (gqc_runner if args.engine == "gqc" else gpu4pyscf_runner)(args, entry["symbols"])
    t_constructed = time.perf_counter()
    records = args.out / "records.jsonl"

    def run(sid: str, role: str) -> dict:
        atoms = structures[sid]
        start = time.perf_counter()
        row: dict = {"id": sid, "role": role, "wall_start_unix": time.time()}
        try:
            energy, forces, converged, extra, diagnose = run_engine(atoms)
            elapsed = time.perf_counter() - start
            if diagnose is not None and args.residuals:
                extra.update(diagnose())
            row.update(status="returned", seconds=elapsed, energy=energy,
                       forces_eh_per_bohr=forces, G1_converged=converged, **extra,
                       **gates(atoms, energy, forces, limits))
            row["passed"] = all(row[k] for k in ("G1_converged", "G2_finite", "G3_net_force", "G4_net_torque"))
        except Exception as error:  # recorded, not retried
            row.update(status="failed", seconds=time.perf_counter() - start,
                       error_type=type(error).__name__, error=str(error)[:4000],
                       traceback=traceback.format_exc()[-8000:], passed=False)
        row["wall_end_unix"] = time.time()
        row["seconds_since_process_start"] = time.perf_counter() - T0
        with records.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=True) + "\n")
        return row

    production = [run(sid, "production") for sid in order]
    t_last = time.perf_counter()
    repeat = run(order[0], "repeat-first") if args.repeat_first and order else None
    smi.terminate()
    smi.wait(timeout=10)
    peak_mib = 0
    for line in smi_path.read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[2].isdigit():
            peak_mib = max(peak_mib, int(parts[2]))
    seconds = [r["seconds"] for r in production if r["status"] == "returned"]
    passed = [r for r in production if r["passed"]]
    summary = {
        "engine": args.engine, "molecule": args.molecule, "settings": settings, "gates": limits,
        "ids_file_sha256": sha256(args.ids), "geometries_sha256": sha256(args.geometries),
        "orbital_basis_sha256": sha256(args.orbital_basis), "aux_basis_sha256": sha256(args.aux_basis),
        "library": os.environ.get("GENERATIVEQC_LIBRARY"),
        "library_sha256": sha256(Path(os.environ["GENERATIVEQC_LIBRARY"])) if os.environ.get("GENERATIVEQC_LIBRARY") and args.engine == "gqc" else None,
        "host": platform.node(), "python": sys.version, "process_start_unix": WALL0,
        "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "cupy_cache_dir": os.environ.get("CUPY_CACHE_DIR"),
        "setup_seconds": t_constructed - t_import, "end_to_end_seconds": t_last - T0,
        "chain": {"sampled": len(order), "returned": len(seconds),
                  "converged": sum(1 for r in production if r.get("G1_converged")),
                  "passed_qc": len(passed)},
        "failures": [{"id": r["id"], "error_type": r.get("error_type")} for r in production if r["status"] == "failed"],
        "oom_like_failures": sum(1 for r in production if r["status"] == "failed" and any(
            k in (r.get("error", "") + r.get("error_type", "")).lower() for k in ("memory", "oom", "resource"))),
        "per_structure_seconds": {
            "all_p50": quantile(seconds, 0.5), "all_p90": quantile(seconds, 0.9),
            "steady_p50": quantile(seconds[1:], 0.5), "steady_p90": quantile(seconds[1:], 0.9),
            "steady_mean": statistics.fmean(seconds[1:]) if len(seconds) > 1 else None,
            "first": seconds[0] if seconds else None},
        "labels_per_gpu_hour_end_to_end": len(passed) / ((t_last - T0) / 3600) if passed else 0.0,
        "labels_per_gpu_hour_steady": (sum(1 for r in production[1:] if r["passed"])
                                       / (sum(r["seconds"] for r in production[1:] if r["status"] == "returned") / 3600))
        if len(production) > 1 else None,
        "peak_device_memory_mib_nvidia_smi": peak_mib,
        "repeat_first": None if repeat is None or repeat["status"] != "returned" or production[0]["status"] != "returned" else {
            "energy_diff": repeat["energy"] - production[0]["energy"],
            "force_max_diff": max(abs(a - b) for ra, rb in zip(repeat["forces_eh_per_bohr"], production[0]["forces_eh_per_bohr"], strict=True)
                                  for a, b in zip(ra, rb, strict=True)),
            "seconds": repeat["seconds"]},
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
