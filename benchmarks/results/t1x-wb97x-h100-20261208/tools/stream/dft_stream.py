"""Stream one Transition1x reaction through one engine on one GPU.

Usage:
  python -B -u dft_stream.py --engine {gqc,gpu4pyscf} --method {b3lyp,wb97x,wb97mv} \
      --jk {direct,df} --geometries G.json --stream FORMULA/RXN --ids IDS.txt \
      --orbital-basis O.json.xz [--aux-basis A.json.xz] --grid-level L [--nlc-grid-level N] \
      --gates GATES.json --out DIR [--repeat-first] [--warmup] [--energy-only] [--residuals] \
      [--g4p-conv-tol T --g4p-conv-tol-grad G] [--gqc-energy-tolerance E --gqc-density-tolerance D]

Adapted from benchmarks/results/rmd17-pilot-20261129/stream/dft_stream.py
(042126b5f). One stream is one reaction: a fixed atom list whose
configurations are computed in the order of IDS.txt (the order of the
published array). One fresh process per stream; each structure is computed
once from the engine's own cold guess; process-level caches (JIT, prepared
kernels) are reused as in production. ``--repeat-first`` recomputes the first
ID after the stream (recorded separately, never counted).

Identical inputs: both engines receive the same Bohr coordinates (converted
from Angstrom with BOHR below), the same BSE basis snapshots in the spherical
representation, Treutler/Becke grids of the same level (GQC
GridSpec.treutler(L); GPU4PySCF grids.level = L) and analytic forces with grid
response. ``--jk direct`` uses exact Coulomb and exchange integrals; ``--jk
df`` fits both with the auxiliary snapshot. Convergence controls are each
engine's defaults unless --g4p-conv-tol/--g4p-conv-tol-grad (GPU4PySCF) or
--gqc-energy-tolerance/--gqc-density-tolerance (GenerativeQC; a value tighter
than the Standard 1e-9/1e-5 selects its strict AO-residual stopping rule) are
given. The tightened arms are tune-block references only.

Timing: the end-to-end clock starts at interpreter entry, before importing the
engine, and stops after the last production record; per-structure wall time
brackets the energy + force call. With ``--warmup`` the stream's warm-up
structure (the relaxed reactant) is computed first and never counted, and the
steady state is all N production structures. Without it the steady state is
structures 2..N.
GPU4PySCF records the SCF and gradient calls separately inside that bracket;
GenerativeQC returns both from one call, so its split comes from a separate
``--energy-only`` stream.

Quality gates (label-free; thresholds frozen in GATES.json before the measure
block): G1 converged; G2 energy and forces finite; G3 max |sum_i F_i| <=
net_force; G4 max |sum_i r_i x F_i| <= net_torque (about the centroid).
With ``--energy-only`` only G1 and the energy part of G2 apply.
"""

from __future__ import annotations

import time

T0 = time.perf_counter()
WALL0 = time.time()

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
BOHR = 0.529177210903  # Angstrom per Bohr (CODATA 2018), applied identically to both engines
Z = {"H": 1, "C": 6, "N": 7, "O": 8}
GQC_METHOD = {"b3lyp": "b3lyp-rks", "wb97x": "wb97x-rks", "wb97mv": "wb97m-v-rks"}
G4P_XC = {"b3lyp": "B3LYP", "wb97x": "HYB_GGA_XC_WB97X", "wb97mv": "WB97M_V"}
VV10_METHODS = {"wb97mv"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def gates(atoms: list, energy: float, forces: list | None, limits: dict) -> dict:
    if forces is None:
        return {"G2_finite": math.isfinite(energy)}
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


def plain(value):
    """JSON-safe copy of a diagnostic value (dict, dataclass, scalar); anything else as its repr."""
    try:
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            value = dataclasses.asdict(value)
        if isinstance(value, dict):
            return {str(k): plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(v) for v in value]
        return float(value)
    except Exception:  # a diagnostic must never fail a structure
        return repr(value)[:200]


def device_memory_mib() -> int | None:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=5)
        for line in output.splitlines():
            pid, _, memory = line.partition(",")
            if pid.strip() == str(os.getpid()):
                return int(memory.strip())
    except Exception:
        pass
    return None


def gpu_memory_used_mib() -> int | None:
    """Device-wide used memory; the container may hide this process's PID from nvidia-smi."""
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=5)
        return int(output.split()[0])
    except Exception:
        return None


def vv10_settings(args) -> dict:
    applicable = args.method in VV10_METHODS
    return {"applicable": applicable, "requested_level": args.nlc_grid_level if applicable else None}


@contextmanager
def engine_interval(timing: dict):
    timing["wall_start_unix"] = time.time()
    start = time.perf_counter()
    try:
        yield start
    finally:
        timing.update(seconds=time.perf_counter() - start, wall_end_unix=time.time())


def gqc_runner(args, symbols):
    sys.path.insert(0, str(HERE))
    import bse_inputs
    from generativeqc import GridSpec, KsOptions, PrecisionCalculator

    present = {Z[s] for s in symbols}
    scratch = args.out / "basis"
    scratch.mkdir()
    orbital = bse_inputs.gqc_basis(bse_inputs.read(args.orbital_basis), present, scratch, "orbital")
    options = {"density_fitting": "none"}
    if args.jk == "df":
        options = {"density_fitting": "cuda",
                   "auxiliary_basis": bse_inputs.gqc_basis(bse_inputs.read(args.aux_basis), present, scratch, "auxiliary")}
    if args.gqc_energy_tolerance is not None:
        options["energy_tolerance"] = args.gqc_energy_tolerance
    if args.gqc_density_tolerance is not None:
        options["density_tolerance"] = args.gqc_density_tolerance
    vv10 = vv10_settings(args)
    grid = GridSpec.treutler(args.grid_level)
    ks_grids = {"grid": grid}
    if vv10["requested_level"] is not None:
        ks_grids["nonlocal_grid"] = GridSpec.treutler(vv10["requested_level"])
    calc = PrecisionCalculator(method=GQC_METHOD[args.method], device="cuda", basis=orbital,
                               basis_representation="spherical",
                               ks_options=KsOptions(**ks_grids), **options)
    properties = ("energy",) if args.energy_only else ("energy", "forces")
    settings = {"method": GQC_METHOD[args.method], "policy": "standard", "jk": args.jk,
                "density_fitting": options["density_fitting"], "properties": list(properties),
                "energy_tolerance": args.gqc_energy_tolerance, "density_tolerance": args.gqc_density_tolerance,
                "grid": f"treutler({args.grid_level})",
                "grid_points": grid.point_count([Z[s] for s in symbols]), "vv10_grid": vv10}

    def run(atoms, timing, first):
        with engine_interval(timing):
            value = calc.singlepoint(atoms, charge=0, multiplicity=1, properties=properties)

        def describe():
            k = value.ks_diagnostic
            if first and vv10["applicable"]:
                # Result.ks_diagnostic only publishes the XC grid's executed
                # point count. PrecisionCalculator owns the resolved Calculator.
                resolved = calc._candidate.ks_options
                spec = resolved.nonlocal_grid or resolved.grid
                shared = not resolved.has_separate_nonlocal_grid
                measured = shared and k is not None
                vv10.update(plain({
                    "resolved_spec": spec,
                    "point_count_first": k.grid_points if measured else spec.point_count([Z[s] for s in symbols]),
                    "point_count_source": "ks_diagnostic.grid_points" if measured else "resolved GridSpec.point_count",
                    "shared_with_xc": shared,
                }))
            precision = getattr(value, "precision", None) or {}
            return {"iterations": value.iterations, "fock_builds": getattr(value, "fock_builds", None),
                    "mixed_stage_fock_builds": precision.get("mixed_stage_fock_builds"),
                    "strict_stage_fock_builds": precision.get("strict_stage_fock_builds"),
                    "post_scf_fock_builds": precision.get("post_scf_fock_builds"),
                    "executed_backend": value.executed_backend,
                    "final_energy_change": value.energy_change, "final_density_rms": value.density_rms,
                    "final_physical_residual_rms": value.physical_residual_rms,
                    "final_physical_residual_max": getattr(k, "physical_residual_max", None),
                    "final_density_change_max": getattr(k, "density_change_max", None),
                    "initial_guess": getattr(value, "initial_guess", None),
                    "incremental_direct_jk": getattr(value, "incremental_direct_jk", None),
                    "range_exchange_route": getattr(k, "range_exchange_route", None),
                    "native_ks_execution": getattr(k, "execution_selection", None),
                    "nonlocal_work": getattr(k, "nonlocal_work", None)}

        forces = None if args.energy_only else [list(map(float, f)) for f in value.forces]
        return float(value.energy), forces, bool(value.converged), describe, None
    import cupy
    settings["versions"] = {"cupy": cupy.__version__}
    return run, settings


def gpu4pyscf_runner(args, symbols):
    sys.path.insert(0, str(HERE))
    import bse_inputs
    import cupy as cp
    from gpu4pyscf.dft import rks
    from pyscf import gto
    from pyscf.dft import libxc

    present = {Z[s] for s in symbols}
    orbital = bse_inputs.pyscf_basis(bse_inputs.read(args.orbital_basis), present)
    auxiliary = bse_inputs.pyscf_basis(bse_inputs.read(args.aux_basis), present) if args.jk == "df" else None
    xc = G4P_XC[args.method]
    hyb, facs = libxc.parse_xc(xc)
    vv10 = vv10_settings(args)
    settings = {"xc": xc, "parsed_xc": {"hybrid": [float(v) for v in hyb],
                                        "components": [[int(i), float(c)] for i, c in facs]},
                "jk": args.jk, "density_fit": "auxbasis from the BSE snapshot" if auxiliary else None,
                "cart": False, "grids.level": args.grid_level, "grid_response": True,
                "properties": ["energy"] if args.energy_only else ["energy", "forces"],
                "vv10_grid": vv10}

    def run(atoms, timing, first):
        forces = None
        # The timed interval starts before the molecule is built, as in the
        # earlier tune runs: GenerativeQC's singlepoint() also builds its own.
        with engine_interval(timing):
            mol = gto.M(atom=[(s, xyz) for s, xyz in atoms], unit="Bohr", basis=orbital,
                        cart=False, verbose=0)
            mf = rks.RKS(mol, xc=xc)
            if auxiliary is not None:
                mf = mf.density_fit(auxbasis=auxiliary)
            mf.grids.level = args.grid_level
            if vv10["requested_level"] is not None:
                mf.nlcgrids.level = vv10["requested_level"]
            if args.g4p_conv_tol is not None:
                mf.conv_tol = args.g4p_conv_tol
            if args.g4p_conv_tol_grad is not None:
                mf.conv_tol_grad = args.g4p_conv_tol_grad
            start = time.perf_counter()
            energy = mf.kernel()
            cp.cuda.runtime.deviceSynchronize()
            scf_seconds = time.perf_counter() - start
            force_seconds = None
            if not args.energy_only:
                start = time.perf_counter()
                grad = mf.nuc_grad_method()
                grad.grid_response = True
                forces = cp.asnumpy(grad.kernel())
                cp.cuda.runtime.deviceSynchronize()
                force_seconds = time.perf_counter() - start

        def describe():
            if first and vv10["applicable"]:
                weights = mf.nlcgrids.weights
                vv10.update(plain({"resolved_level": mf.nlcgrids.level,
                                   "point_count_first": len(weights) if weights is not None else None}))
            settings.setdefault("conv_tol", float(mf.conv_tol))
            settings.setdefault("conv_tol_grad", None if mf.conv_tol_grad is None else float(mf.conv_tol_grad))
            settings.setdefault("level_shift", None if mf.level_shift is None else float(mf.level_shift))
            settings.setdefault("init_guess", mf.init_guess)
            if "grid_points_first" not in settings:
                settings["grid_points_first"] = len(mf.grids.weights)
            if "nao" not in settings:
                settings["nao"] = int(mol.nao_nr())
            settings.setdefault("nlc", str(getattr(mf, "nlc", "")))
            return {"cycles": int(getattr(mf, "cycles", -1)), "scf_seconds": scf_seconds,
                    "force_seconds": force_seconds}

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
        return (float(energy), (-forces).tolist() if forces is not None else None,
                bool(mf.converged), describe, diagnose)
    import gpu4pyscf
    import pyscf
    runtime = cp.cuda.runtime.runtimeGetVersion()
    settings["versions"] = {"gpu4pyscf": gpu4pyscf.__version__, "pyscf": pyscf.__version__,
                            "cupy": cp.__version__, "cuda_runtime": runtime}
    return run, settings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("gqc", "gpu4pyscf"), required=True)
    parser.add_argument("--method", choices=tuple(GQC_METHOD), required=True)
    parser.add_argument("--jk", choices=("direct", "df"), required=True)
    parser.add_argument("--geometries", type=Path, required=True)
    parser.add_argument("--stream", required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--orbital-basis", type=Path, required=True)
    parser.add_argument("--aux-basis", type=Path, default=None)
    parser.add_argument("--grid-level", type=int, required=True)
    parser.add_argument("--nlc-grid-level", type=int, help="VV10 grid level (default: engine default)")
    parser.add_argument("--gates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeat-first", action="store_true")
    parser.add_argument("--warmup", action="store_true",
                        help="compute the stream's warm-up structure first; it is recorded and never counted")
    parser.add_argument("--energy-only", action="store_true")
    parser.add_argument("--residuals", action="store_true",
                        help="GPU4PySCF: compute final residuals after each timed call (tune only)")
    parser.add_argument("--g4p-conv-tol", type=float, default=None, help="GPU4PySCF conv_tol (default: engine default)")
    parser.add_argument("--g4p-conv-tol-grad", type=float, default=None, help="GPU4PySCF conv_tol_grad (default: engine default)")
    parser.add_argument("--gqc-energy-tolerance", type=float, default=None, help="GenerativeQC energy_tolerance (default: Standard)")
    parser.add_argument("--gqc-density-tolerance", type=float, default=None, help="GenerativeQC density_tolerance (default: Standard)")
    args = parser.parse_args()
    if args.jk == "df" and args.aux_basis is None:
        parser.error("--jk df needs --aux-basis")
    args.out.mkdir(parents=True, exist_ok=False)
    limits = json.loads(args.gates.read_text())
    entry = json.loads(args.geometries.read_text())[args.stream]
    order = [line.strip() for line in args.ids.read_text().splitlines() if line.strip()]
    warmup_id = entry["warmup"] if args.warmup else None
    structures = {sid: [(s, [c / BOHR for c in xyz]) for s, xyz in zip(entry["symbols"], entry["samples"][sid], strict=True)]
                  for sid in ([warmup_id] if warmup_id else []) + order}

    smi_path = args.out / "nvidia-smi.csv"
    smi = None
    try:
        with smi_path.open("w") as output:
            smi = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=timestamp,index,memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits", "-lms", "200"],
                stdout=output, stderr=subprocess.DEVNULL)
    except OSError:
        pass
    records = args.out / "records.jsonl"
    required = ("G1_converged", "G2_finite") if args.energy_only else (
        "G1_converged", "G2_finite", "G3_net_force", "G4_net_torque")

    def run(sid: str, role: str, first: bool = False) -> dict:
        atoms = structures[sid]
        start = time.perf_counter()
        row: dict = {"id": sid, "role": role, "wall_start_unix": time.time()}
        describe = diagnose = None
        try:
            energy, forces, converged, describe, diagnose = run_engine(atoms, row, first)
            row.update(status="returned", energy=energy, forces_eh_per_bohr=forces, G1_converged=converged,
                       **gates(atoms, energy, forces, limits))
            row["passed"] = all(row[k] for k in required)
        except Exception as error:  # recorded, not retried
            row.setdefault("seconds", time.perf_counter() - start)
            row.setdefault("wall_end_unix", time.time())
            row.update(status="failed", error_type=type(error).__name__, error=str(error)[:4000],
                       traceback=traceback.format_exc()[-8000:], passed=False)
        row["device_memory_mib_after"] = device_memory_mib()
        row["gpu_memory_used_mib_after"] = gpu_memory_used_mib()
        for name, callback in (("describe", describe), ("residuals", diagnose if args.residuals else None)):
            if callback is not None:
                try:
                    row.update(plain(callback()))
                except Exception as error:
                    row.setdefault("diagnostic_errors", {})[name] = plain(str(error)[:300])
        row["seconds_since_process_start"] = time.perf_counter() - T0
        with records.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=True) + "\n")
        return row

    try:
        t_import = time.perf_counter()
        run_engine, settings = (gqc_runner if args.engine == "gqc" else gpu4pyscf_runner)(args, entry["symbols"])
        t_constructed = time.perf_counter()
        warmup = run(warmup_id, "warmup", first=True) if warmup_id else None
        production = [run(sid, "production", first=index == 0 and warmup is None)
                      for index, sid in enumerate(order)]
        t_last = time.perf_counter()
        repeat = run(order[0], "repeat-first") if args.repeat_first and order else None
    finally:
        if smi is not None:
            smi.terminate()
            try:
                smi.wait(timeout=10)
            except subprocess.TimeoutExpired:
                smi.kill()
                smi.wait()
    peak_mib = 0
    try:
        for line in smi_path.read_text().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and parts[2].isdigit():
                peak_mib = max(peak_mib, int(parts[2]))
    except OSError:
        pass
    seconds = [r["seconds"] for r in production if r["status"] == "returned"]
    passed = [r for r in production if r["passed"]]
    steady_all = production if warmup_id else production[1:]
    steady = [r for r in steady_all if r["status"] == "returned"]
    steady_seconds = [r["seconds"] for r in steady]

    def phase(key: str):
        values = [r[key] for r in steady if r.get(key) is not None]
        return {"p50": quantile(values, 0.5), "mean": statistics.fmean(values)} if values else None

    summary = {
        "engine": args.engine, "method": args.method, "jk": args.jk, "stream": args.stream,
        "natoms": len(entry["symbols"]), "symbols": entry["symbols"],
        "settings": settings, "gates": limits, "required_gates": list(required),
        "ids_file_sha256": sha256(args.ids), "geometries_sha256": sha256(args.geometries),
        "orbital_basis_sha256": sha256(args.orbital_basis),
        "aux_basis_sha256": sha256(args.aux_basis) if args.aux_basis and args.jk == "df" else None,
        "script_sha256": sha256(Path(__file__)),
        "library": os.environ.get("GENERATIVEQC_LIBRARY"),
        "library_sha256": sha256(Path(os.environ["GENERATIVEQC_LIBRARY"])) if os.environ.get("GENERATIVEQC_LIBRARY") and args.engine == "gqc" else None,
        "host": platform.node(), "python": sys.version, "process_start_unix": WALL0,
        "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "cupy_cache_dir": os.environ.get("CUPY_CACHE_DIR"),
        "import_seconds": t_import - T0, "setup_seconds": t_constructed - t_import,
        "end_to_end_seconds": t_last - T0,
        "chain": {"sampled": len(order), "returned": len(seconds),
                  "converged": sum(1 for r in production if r.get("G1_converged")),
                  "passed_qc": len(passed)},
        "failures": [{"id": r["id"], "error_type": r.get("error_type"), "error": r.get("error", "")[:300]}
                     for r in production if r["status"] == "failed"],
        "oom_like_failures": sum(1 for r in production if r["status"] == "failed" and any(
            k in (r.get("error", "") + r.get("error_type", "")).lower() for k in ("memory", "oom", "resource"))),
        "per_structure_seconds": {
            "all_p50": quantile(seconds, 0.5), "all_p90": quantile(seconds, 0.9),
            "steady_p50": quantile(steady_seconds, 0.5), "steady_p90": quantile(steady_seconds, 0.9),
            "steady_mean": statistics.fmean(steady_seconds) if steady_seconds else None,
            "first": seconds[0] if seconds else None,
            "warmup": warmup["seconds"] if warmup else None},
        "warmup": None if warmup is None else {"id": warmup["id"], "status": warmup["status"],
                                               "seconds": warmup["seconds"], "passed": warmup["passed"]},
        "steady_definition": "all production structures after the warm-up" if warmup_id else "production structures 2..N",
        "production_seconds_sum_all_attempts": sum(r["seconds"] for r in production),
        "steady_phase_seconds": {"scf": phase("scf_seconds"), "force": phase("force_seconds")},
        "steady_iterations_p50": quantile([r.get("iterations", r.get("cycles")) for r in steady
                                           if r.get("iterations", r.get("cycles")) is not None], 0.5),
        "labels_per_gpu_hour_end_to_end": len(passed) / ((t_last - T0) / 3600) if passed else 0.0,
        # Failed or unconverged attempts keep their time in the denominator.
        "labels_per_gpu_hour_steady": (sum(1 for r in steady_all if r["passed"])
                                       / (sum(r["seconds"] for r in steady_all) / 3600))
        if steady_all else None,
        "peak_device_memory_mib_nvidia_smi": peak_mib,
        "repeat_first": None if repeat is None or repeat["status"] != "returned" or production[0]["status"] != "returned" else {
            "energy_diff": repeat["energy"] - production[0]["energy"],
            "force_max_diff": None if args.energy_only else max(
                abs(a - b) for ra, rb in zip(repeat["forces_eh_per_bohr"], production[0]["forces_eh_per_bohr"], strict=True)
                for a, b in zip(ra, rb, strict=True)),
            "seconds": repeat["seconds"]},
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
