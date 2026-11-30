"""Stream sGDML samples through one GenerativeQC DF-CCSD(T) Calculator on one GPU.

Usage:
  python -B -u gqc_stream.py --geometries G.json --molecule M --ids IDS.txt \
      --mode {full_df,corr_df} --orbital-basis O.json --aux-basis A.json \
      --budget-gib N --out DIR [--repeat-first]

One fresh process, one Calculator, samples in the order of IDS.txt (the
manifest's random order).  Each structure is computed once; --repeat-first
recomputes the first ID after the stream as a same-process consistency check
(recorded separately, never counted as production).

Timing: the end-to-end clock starts at interpreter entry of this module,
before importing GenerativeQC, and stops when the last production record is
written; it includes import, Calculator construction, lazy backend start,
runtime compilation, failures and retries.  Per-structure wall time brackets
``singlepoint`` only.  Steady state is reported over structures 2..N.

Quality gates (label-free, fixed before measurement):
  G1 result.converged is True and result.correlation is present;
  G2 energy and all force components finite;
  G3 max |sum_i F_i| <= 1e-6 Eh/Bohr  (translational invariance);
  G4 max |sum_i r_i x F_i| <= 1e-5 Eh (rotational invariance, about centroid).
A failed structure is recorded and not retried with different settings.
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
from dataclasses import asdict  # noqa: E402
from pathlib import Path  # noqa: E402

BOHR = 0.52917721067  # Angstrom per Bohr, CODATA 2014 (same as Psi4 1.10.2)
NUMBER = {"H": 1, "C": 6, "O": 8}
NET_FORCE_GATE = 1e-6
NET_TORQUE_GATE = 1e-5


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def gates(atoms: list, energy: float, forces: list) -> dict:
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
    net_max = max(abs(x) for x in net)
    torque_max = max(abs(x) for x in torque)
    return {
        "G2_finite": finite,
        "net_force_max": net_max,
        "G3_net_force": finite and net_max <= NET_FORCE_GATE,
        "net_torque_max": torque_max,
        "G4_net_torque": finite and torque_max <= NET_TORQUE_GATE,
    }


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometries", type=Path, required=True)
    parser.add_argument("--molecule", required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--mode", choices=("full_df", "corr_df"), required=True)
    parser.add_argument("--orbital-basis", type=Path, required=True)
    parser.add_argument("--aux-basis", type=Path, required=True)
    parser.add_argument("--budget-gib", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeat-first", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)

    entry = json.loads(args.geometries.read_text())[args.molecule]
    order = [line.strip() for line in args.ids.read_text().splitlines() if line.strip()]
    structures = {
        sid: [(NUMBER[s], [c / BOHR for c in xyz]) for s, xyz in zip(entry["symbols"], entry["samples"][sid], strict=True)]
        for sid in order
    }

    smi_path = args.out / "nvidia-smi.csv"
    smi = subprocess.Popen(
        ["nvidia-smi", "--query-gpu=timestamp,index,memory.used,utilization.gpu", "--format=csv,noheader,nounits", "-lms", "200"],
        stdout=smi_path.open("w"),
        stderr=subprocess.DEVNULL,
    )

    t_import = time.perf_counter()
    import generativeqc
    from generativeqc import Calculator, load_basis

    t_imported = time.perf_counter()
    orbital = load_basis(args.orbital_basis)
    auxiliary = load_basis(args.aux_basis)
    calc = Calculator(
        method="df-ccsd(t)",
        basis=orbital,
        basis_representation="spherical",
        density_fitting="full_cuda" if args.mode == "full_df" else "cuda",
        auxiliary_basis=auxiliary,
        device="cuda",
        precision="fp64",
        ccsd_frozen_core=0,
        max_iterations=200,
        energy_tolerance=1e-13,
        density_tolerance=1e-10,
        ccsd_max_iterations=150,
        ccsd_energy_tolerance=1e-12,
        ccsd_residual_tolerance=1e-10,
        correlation_memory_budget_bytes=args.budget_gib << 30,
    )
    t_constructed = time.perf_counter()

    records = args.out / "records.jsonl"

    def run(sid: str, role: str) -> dict:
        atoms = structures[sid]
        start = time.perf_counter()
        wall_start = time.time()
        row: dict = {"id": sid, "role": role, "wall_start_unix": wall_start}
        try:
            value = calc.singlepoint(atoms, charge=0, multiplicity=1, properties=("energy", "forces"))
            elapsed = time.perf_counter() - start
            forces = [list(map(float, f)) for f in value.forces]
            row.update(
                status="returned",
                seconds=elapsed,
                energy=float(value.energy),
                forces_eh_per_bohr=forces,
                G1_converged=bool(value.converged) and value.correlation is not None,
                executed_backend=value.executed_backend,
                hf_cycles=value.iterations,
                correlation=asdict(value.correlation) if value.correlation is not None else None,
                cc_performance=asdict(value.cc_performance) if value.cc_performance else None,
                **gates(atoms, float(value.energy), forces),
            )
            row["passed"] = all(row[k] for k in ("G1_converged", "G2_finite", "G3_net_force", "G4_net_torque"))
        except Exception as error:  # recorded, not retried
            row.update(
                status="failed",
                seconds=time.perf_counter() - start,
                error_type=type(error).__name__,
                error=str(error)[:4000],
                traceback=traceback.format_exc()[-8000:],
                passed=False,
            )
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
        "molecule": args.molecule,
        "mode": args.mode,
        "budget_gib": args.budget_gib,
        "ids_file_sha256": sha256(args.ids),
        "geometries_sha256": sha256(args.geometries),
        "orbital_basis_sha256": sha256(args.orbital_basis),
        "aux_basis_sha256": sha256(args.aux_basis),
        "generativeqc_version": getattr(generativeqc, "__version__", None),
        "library": os.environ.get("GENERATIVEQC_LIBRARY"),
        "library_sha256": sha256(Path(os.environ["GENERATIVEQC_LIBRARY"])) if os.environ.get("GENERATIVEQC_LIBRARY") else None,
        "host": platform.node(),
        "python": sys.version,
        "process_start_unix": WALL0,
        "import_seconds": t_imported - t_import,
        "construct_seconds": t_constructed - t_imported,
        "end_to_end_seconds": t_last - T0,
        "chain": {
            "sampled": len(order),
            "returned": len(seconds),
            "converged": sum(1 for r in production if r.get("G1_converged")),
            "passed_qc": len(passed),
        },
        "failures": [{"id": r["id"], "error_type": r.get("error_type")} for r in production if r["status"] == "failed"],
        "oom_like_failures": sum(
            1 for r in production if r["status"] == "failed" and any(k in (r.get("error", "") + r.get("error_type", "")).lower() for k in ("memory", "oom", "resource"))
        ),
        "per_structure_seconds": {
            "all_p50": quantile(seconds, 0.5),
            "all_p90": quantile(seconds, 0.9),
            "steady_p50": quantile(seconds[1:], 0.5),
            "steady_p90": quantile(seconds[1:], 0.9),
            "steady_mean": statistics.fmean(seconds[1:]) if len(seconds) > 1 else None,
            "first": seconds[0] if seconds else None,
        },
        "labels_per_gpu_hour_end_to_end": len(passed) / ((t_last - T0) / 3600) if passed else 0.0,
        "labels_per_gpu_hour_steady": (len(seconds) - 1) / (sum(seconds[1:]) / 3600) if len(seconds) > 1 else None,
        "peak_device_memory_mib_nvidia_smi": peak_mib,
        "repeat_first": None
        if repeat is None or repeat["status"] != "returned" or production[0]["status"] != "returned"
        else {
            "energy_diff": repeat["energy"] - production[0]["energy"],
            "force_max_diff": max(
                abs(a - b)
                for ra, rb in zip(repeat["forces_eh_per_bohr"], production[0]["forces_eh_per_bohr"], strict=True)
                for a, b in zip(ra, rb, strict=True)
            ),
            "seconds": repeat["seconds"],
        },
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
