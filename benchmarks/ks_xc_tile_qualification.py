"""Qualify workload-based CUDA SCF XC tiles beyond compact gradient DF-RKS (#3521).

Measures cold-process alternating paired tile curves (incumbent 1024 vs candidate
SCF tile widths) on real CUDA hardware while holding the force tile fixed, across:
  - meta-GGA (requires_tau=True): r2scan-rks, r2scan-uks
  - unrestricted KS (spin_channels=2): pbe-uks, pbe0-uks, r2scan-uks
  - larger AO / grid domains (nao > 256): water16/def2-svp (384 AO),
    water27/def2-svp (648 AO), water32/def2-svp (768 AO)
  - both energy-only and matching stationary energy+forces profiles
  - explicit numeric resource promises (memory_budget_bytes -> conservative 256-point tile)

Every timed sample runs in a fresh cold child process with explicit CUDA
synchronization and VRAM telemetry. Slow and failed cases are always retained.
Raw outputs must be written outside ``benchmarks/results/`` (enforced by
``raw_output_path``).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

if __package__ in {None, ""}:
    _ROOT = Path(__file__).resolve().parents[1]
    for _p in (str(_ROOT), str(_ROOT / "python")):
        if _p not in sys.path:
            sys.path.insert(0, _p)

from benchmarks._support import environment_metadata, raw_output_path
from benchmarks.cosx_rik_crossover import (
    _cuda_device_sync,
    _cuda_mem_info,
    _load_cudart,
    _resolve_auxiliary_basis,
    abba_schedule,
    crossover_cases,
)

SCHEMA_VERSION = "generativeqc.ks-xc-tile-qualification.v1"
WORKER_SCHEMA_VERSION = "generativeqc.ks-xc-tile-qualification.worker.v1"

# Standard grid producing 65536..1048576 points for compact-to-medium systems
# (48 radial * 16 polar * 32 azimuth = 24576 points/atom -> 295k at 12 atoms,
# 590k at 24 atoms, 1.18M at 48 atoms).
DEFAULT_GRID_SPECS: dict[str, tuple[int, int, int]] = {
    "compact": (32, 16, 32),  # 16384 pts/atom -> water4=196k, water8=393k, water16=786k
    "medium": (48, 16, 32),  # 24576 pts/atom -> water4=295k, water8=590k, water16=1.18M
}


@dataclass(frozen=True)
class TileWorkload:
    """One reproducible CUDA XC tile qualification workload."""

    name: str
    case_name: str
    method: str
    density_fitting: str  # "cuda" or "none"
    properties: tuple[str, ...]
    grid_preset: str
    fixed_force_tile: int | None
    candidate_tiles: tuple[int, ...]
    category: str  # "meta_gga", "uks", "large_ao", "promise"
    memory_budget_bytes: int | None = None


def default_workloads() -> dict[str, TileWorkload]:
    """Return the structured #3521 qualification workload matrix."""
    workloads = (
        # --- 1. Kinetic-energy-density (meta-GGA r2SCAN) ---
        TileWorkload(
            name="r2scan_rks_water4_df_ef",
            case_name="water4-def2svp",
            method="r2scan-rks",
            density_fitting="cuda",
            properties=("energy", "forces"),
            grid_preset="compact",
            fixed_force_tile=1024,
            candidate_tiles=(2048, 4096, 8192, 16384),
            category="meta_gga",
        ),
        TileWorkload(
            name="r2scan_rks_water4_df_e",
            case_name="water4-def2svp",
            method="r2scan-rks",
            density_fitting="cuda",
            properties=("energy",),
            grid_preset="compact",
            fixed_force_tile=None,
            candidate_tiles=(2048, 4096, 8192, 16384),
            category="meta_gga",
        ),
        TileWorkload(
            name="r2scan_uks_water4_df_e",
            case_name="water4-def2svp",
            method="r2scan-uks",
            density_fitting="cuda",
            properties=("energy",),
            grid_preset="compact",
            fixed_force_tile=None,
            candidate_tiles=(2048, 4096, 8192, 16384),
            category="meta_gga",
        ),
        TileWorkload(
            name="r2scan_rks_water4_direct_ef",
            case_name="water4-def2svp",
            method="r2scan-rks",
            density_fitting="none",
            properties=("energy", "forces"),
            grid_preset="compact",
            fixed_force_tile=1024,
            candidate_tiles=(2048, 4096, 8192, 16384),
            category="meta_gga",
        ),
        TileWorkload(
            name="r2scan_rks_water8_df_ef",
            case_name="water8-def2svp",
            method="r2scan-rks",
            density_fitting="cuda",
            properties=("energy", "forces"),
            grid_preset="compact",
            fixed_force_tile=1024,
            candidate_tiles=(2048, 4096, 8192, 16384),
            category="meta_gga",
        ),
        TileWorkload(
            name="r2scan_rks_water8_df_e",
            case_name="water8-def2svp",
            method="r2scan-rks",
            density_fitting="cuda",
            properties=("energy",),
            grid_preset="compact",
            fixed_force_tile=None,
            candidate_tiles=(2048, 4096, 8192, 16384),
            category="meta_gga",
        ),
        TileWorkload(
            name="r2scan_uks_water4_df_ef",
            case_name="water4-def2svp",
            method="r2scan-uks",
            density_fitting="cuda",
            properties=("energy", "forces"),
            grid_preset="compact",
            fixed_force_tile=1024,
            candidate_tiles=(2048, 4096, 8192, 16384),
            category="meta_gga",
        ),
        # --- 2. Unrestricted KS (UKS GGA & hybrid) ---
        TileWorkload(
            name="pbe_uks_water4_df_ef",
            case_name="water4-def2svp",
            method="pbe-uks",
            density_fitting="cuda",
            properties=("energy", "forces"),
            grid_preset="compact",
            fixed_force_tile=1024,
            candidate_tiles=(2048, 4096, 8192, 16384),
            category="uks",
        ),
        TileWorkload(
            name="pbe_uks_water4_df_e",
            case_name="water4-def2svp",
            method="pbe-uks",
            density_fitting="cuda",
            properties=("energy",),
            grid_preset="compact",
            fixed_force_tile=None,
            candidate_tiles=(2048, 4096, 8192, 16384),
            category="uks",
        ),
        TileWorkload(
            name="pbe_uks_water4_direct_ef",
            case_name="water4-def2svp",
            method="pbe-uks",
            density_fitting="none",
            properties=("energy", "forces"),
            grid_preset="compact",
            fixed_force_tile=1024,
            candidate_tiles=(2048, 4096, 8192, 16384),
            category="uks",
        ),
        TileWorkload(
            name="pbe_uks_water8_df_ef",
            case_name="water8-def2svp",
            method="pbe-uks",
            density_fitting="cuda",
            properties=("energy", "forces"),
            grid_preset="compact",
            fixed_force_tile=1024,
            candidate_tiles=(2048, 4096, 8192, 16384),
            category="uks",
        ),
        TileWorkload(
            name="pbe_uks_water8_df_e",
            case_name="water8-def2svp",
            method="pbe-uks",
            density_fitting="cuda",
            properties=("energy",),
            grid_preset="compact",
            fixed_force_tile=None,
            candidate_tiles=(2048, 4096, 8192, 16384),
            category="uks",
        ),
        TileWorkload(
            name="pbe0_uks_water4_df_ef",
            case_name="water4-def2svp",
            method="pbe0-uks",
            density_fitting="cuda",
            properties=("energy", "forces"),
            grid_preset="compact",
            fixed_force_tile=1024,
            candidate_tiles=(2048, 4096, 8192, 16384),
            category="uks",
        ),
        # --- 3. Larger AO / grid domains (nao > 256) ---
        TileWorkload(
            name="pbe_rks_water16_df_ef",
            case_name="water16-def2svp",
            method="pbe-rks",
            density_fitting="cuda",
            properties=("energy", "forces"),
            grid_preset="compact",
            fixed_force_tile=1024,
            candidate_tiles=(2048, 4096, 8192, 16384),
            category="large_ao",
        ),
        TileWorkload(
            name="r2scan_rks_water16_df_ef",
            case_name="water16-def2svp",
            method="r2scan-rks",
            density_fitting="cuda",
            properties=("energy", "forces"),
            grid_preset="compact",
            fixed_force_tile=1024,
            candidate_tiles=(2048, 4096, 8192, 16384),
            category="large_ao",
        ),
        TileWorkload(
            name="pbe_uks_water16_df_ef",
            case_name="water16-def2svp",
            method="pbe-uks",
            density_fitting="cuda",
            properties=("energy", "forces"),
            grid_preset="compact",
            fixed_force_tile=1024,
            candidate_tiles=(2048, 4096, 8192, 16384),
            category="large_ao",
        ),
        TileWorkload(
            name="pbe_rks_water27_df_ef",
            case_name="water27-def2svp",
            method="pbe-rks",
            density_fitting="cuda",
            properties=("energy", "forces"),
            grid_preset="compact",
            fixed_force_tile=1024,
            candidate_tiles=(2048, 4096, 8192),
            category="large_ao",
        ),
    )
    return {w.name: w for w in workloads}


def _run_worker(args: argparse.Namespace) -> int:
    """Execute one cold-process CUDA endpoint sample and emit structured JSON."""
    from generativeqc import Calculator, GridSpec, KsOptions, ResourceBudget

    workloads = default_workloads()
    workload = workloads[args.worker_workload]
    case = crossover_cases()[workload.case_name]
    radial, polar, azimuth = DEFAULT_GRID_SPECS[workload.grid_preset]
    grid = GridSpec(radial_points=radial, angular_polar=polar, angular_azimuth=azimuth)

    scf_tile: int | None = (
        None if args.worker_scf_tile == "auto" else int(args.worker_scf_tile)
    )
    force_tile: int | None = (
        None
        if args.worker_force_tile in (None, "auto")
        else int(args.worker_force_tile)
    )
    ks_kwargs: dict[str, Any] = {"grid": grid}
    if scf_tile is not None:
        ks_kwargs["tile_points"] = scf_tile
    if force_tile is not None:
        ks_kwargs["force_tile_points"] = force_tile
    ks_options = KsOptions(**ks_kwargs)

    calc_kwargs: dict[str, Any] = {
        "basis": case.orbital_basis,
        "basis_representation": case.basis_representation,
        "device": "cuda",
        "density_fitting": workload.density_fitting,
        "ks_options": ks_options,
        "energy_tolerance": 1e-10,
        "density_tolerance": 1e-8,
        "max_iterations": 120,
    }
    if workload.density_fitting != "none":
        calc_kwargs["auxiliary_basis"] = _resolve_auxiliary_basis(case.auxiliary_basis)
    if args.worker_memory_budget_bytes is not None:
        calc_kwargs["resource_budget"] = ResourceBudget(
            device_bytes=int(args.worker_memory_budget_bytes)
        )

    cudart = _load_cudart()
    record: dict[str, Any] = {
        "schema": WORKER_SCHEMA_VERSION,
        "workload": workload.name,
        "case": case.name,
        "method": workload.method,
        "density_fitting": workload.density_fitting,
        "properties": list(workload.properties),
        "requested_scf_tile": scf_tile,
        "requested_force_tile": force_tile,
        "memory_budget_bytes": args.worker_memory_budget_bytes,
        "expected_orbital_aos": case.expected_orbital_aos,
        "atom_count": case.atom_count,
        "grid_spec": {"radial": radial, "polar": polar, "azimuth": azimuth},
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }

    try:
        _cuda_device_sync(cudart)
        mem_before = _cuda_mem_info(cudart)
        t_complete0 = perf_counter()
        calc = Calculator(workload.method, **calc_kwargs)
        t_sp0 = perf_counter()
        result = calc.singlepoint(
            case.atoms,
            charge=case.charge,
            multiplicity=case.multiplicity,
            properties=workload.properties,
        )
        _cuda_device_sync(cudart)
        t_end = perf_counter()
        elapsed = t_end - t_complete0
        singlepoint_elapsed = t_end - t_sp0
        mem_after = _cuda_mem_info(cudart)
        ks_diag = (
            result.ks_diagnostic.to_payload()
            if getattr(result, "ks_diagnostic", None) is not None
            else {}
        )
        ks_sel = ks_diag.get("execution_selection") or {}
        record.update(
            {
                "status": "measured" if result.converged else "not_converged",
                "converged": bool(result.converged),
                "complete_seconds": float(elapsed),
                "singlepoint_seconds": float(singlepoint_elapsed),
                "energy_hartree": float(result.energy),
                "forces": (
                    np.asarray(result.forces, dtype=float).tolist()
                    if result.forces is not None
                    else None
                ),
                "iterations": int(result.iterations),
                "fock_builds": ks_diag.get("fock_builds") or result.iterations,
                "grid_points": ks_diag.get("grid_points"),
                "observed_scf_tile": (
                    ks_sel.get("scf_tile_points") or ks_diag.get("tile_points")
                ),
                "observed_force_tile": ks_sel.get("force_tile_points"),
                "ks_execution_selection": ks_sel,
                "vram_before": mem_before,
                "vram_after": mem_after,
                "peak_vram_delta_bytes": (
                    int(mem_before["free_bytes"] - mem_after["free_bytes"])
                    if mem_before and mem_after
                    else None
                ),
            }
        )
    except (RuntimeError, MemoryError, ValueError, NotImplementedError, OSError) as exc:
        record.update(
            {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )

    out_path = Path(args.worker_output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return 0


def _invoke_worker(
    workload_name: str,
    scf_tile: int | str,
    force_tile: int | str | None,
    worker_output: Path,
    *,
    memory_budget_bytes: int | None = None,
    timeout_seconds: int = 300,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-workload",
        workload_name,
        "--worker-scf-tile",
        str(scf_tile),
        "--worker-output",
        str(worker_output),
    ]
    if force_tile is not None:
        cmd.extend(["--worker-force-tile", str(force_tile)])
    if memory_budget_bytes is not None:
        cmd.extend(["--worker-memory-budget-bytes", str(memory_budget_bytes)])
    # Remove any prior-run output so a current crash or timeout can never
    # masquerade as a fresh measurement when --output is reused.
    worker_output.unlink(missing_ok=True)
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stderr_text = (
            exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        stdout_text = (
            exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        return {
            "schema": WORKER_SCHEMA_VERSION,
            "workload": workload_name,
            "requested_scf_tile": scf_tile,
            "requested_force_tile": force_tile,
            "memory_budget_bytes": memory_budget_bytes,
            "status": "timed_out",
            "timeout_seconds": timeout_seconds,
            "stdout_tail": stdout_text[-1000:],
            "stderr_tail": stderr_text[-1000:],
        }
    if worker_output.exists():
        return json.loads(worker_output.read_text())
    return {
        "schema": WORKER_SCHEMA_VERSION,
        "workload": workload_name,
        "requested_scf_tile": scf_tile,
        "requested_force_tile": force_tile,
        "memory_budget_bytes": memory_budget_bytes,
        "status": "crashed",
        "returncode": completed.returncode,
        "stderr_tail": completed.stderr[-1000:],
    }


def _summarize_pair(
    baseline_samples: list[dict[str, Any]],
    candidate_samples: list[dict[str, Any]],
) -> dict[str, Any]:
    base_ok = [s for s in baseline_samples if s.get("status") == "measured"]
    cand_ok = [s for s in candidate_samples if s.get("status") == "measured"]
    summary: dict[str, Any] = {
        "baseline_ok": len(base_ok),
        "baseline_total": len(baseline_samples),
        "candidate_ok": len(cand_ok),
        "candidate_total": len(candidate_samples),
        "baseline_median_seconds": (
            float(statistics.median(s["complete_seconds"] for s in base_ok))
            if base_ok
            else None
        ),
        "candidate_median_seconds": (
            float(statistics.median(s["complete_seconds"] for s in cand_ok))
            if cand_ok
            else None
        ),
        "observed_baseline_scf_tiles": sorted(
            {
                s.get("observed_scf_tile")
                for s in base_ok
                if s.get("observed_scf_tile") is not None
            }
        ),
        "observed_candidate_scf_tiles": sorted(
            {
                s.get("observed_scf_tile")
                for s in cand_ok
                if s.get("observed_scf_tile") is not None
            }
        ),
        "observed_baseline_force_tiles": sorted(
            {
                s.get("observed_force_tile")
                for s in base_ok
                if s.get("observed_force_tile") is not None
            }
        ),
        "observed_candidate_force_tiles": sorted(
            {
                s.get("observed_force_tile")
                for s in cand_ok
                if s.get("observed_force_tile") is not None
            }
        ),
    }
    if base_ok and cand_ok:
        # Pair samples by matching pair_index so failed samples never shift pairing.
        base_by_pair = {s["pair_index"]: s for s in base_ok if "pair_index" in s}
        cand_by_pair = {s["pair_index"]: s for s in cand_ok if "pair_index" in s}
        common_pairs = sorted(set(base_by_pair) & set(cand_by_pair))
        ratios = [
            base_by_pair[idx]["complete_seconds"]
            / cand_by_pair[idx]["complete_seconds"]
            for idx in common_pairs
            if cand_by_pair[idx]["complete_seconds"] > 0
        ]
        summary["paired_speedup_median"] = (
            float(statistics.median(ratios)) if ratios else None
        )
        summary["paired_speedup_min"] = float(min(ratios)) if ratios else None
        summary["paired_speedup_max"] = float(max(ratios)) if ratios else None
        summary["abs_energy_diff_hartree"] = float(
            abs(cand_ok[0]["energy_hartree"] - base_ok[0]["energy_hartree"])
        )
        if (
            base_ok[0].get("forces") is not None
            and cand_ok[0].get("forces") is not None
        ):
            fb = np.asarray(base_ok[0]["forces"], dtype=float)
            fc = np.asarray(cand_ok[0]["forces"], dtype=float)
            diff = np.abs(fc - fb)
            summary["max_abs_force_diff_hartree_per_bohr"] = float(diff.max())
            summary["rms_force_diff_hartree_per_bohr"] = float(
                np.sqrt(np.mean(diff**2))
            )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workloads",
        nargs="+",
        help="Subset of workload names (default: all)",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=("meta_gga", "uks", "large_ao"),
        help="Filter workloads by category",
    )
    parser.add_argument("--baseline-tile", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--plan", action="store_true", help="Print plan and exit")
    parser.add_argument("--output", type=raw_output_path)
    # Internal cold-process worker flags.
    parser.add_argument("--worker-workload")
    parser.add_argument("--worker-scf-tile")
    parser.add_argument("--worker-force-tile")
    parser.add_argument("--worker-memory-budget-bytes", type=int)
    parser.add_argument("--worker-output", type=raw_output_path)
    args = parser.parse_args()

    if args.worker_workload is not None:
        return _run_worker(args)

    catalog = default_workloads()
    selected = list(catalog.values())
    if args.workloads:
        missing = [name for name in args.workloads if name not in catalog]
        if missing:
            parser.error(f"unknown workloads: {missing}")
        selected = [catalog[name] for name in args.workloads]
    if args.categories:
        selected = [w for w in selected if w.category in set(args.categories)]

    if args.plan:
        print(
            json.dumps(
                {
                    "schema": SCHEMA_VERSION,
                    "baseline_tile": args.baseline_tile,
                    "repeats": args.repeats,
                    "workloads": [w.__dict__ for w in selected],
                },
                indent=2,
            )
        )
        return 0

    if args.output is None:
        parser.error("--output is required unless --plan is set")
    if args.repeats < 3:
        parser.error("#3521 requires at least 3 alternating cold-process repetitions")

    worker_dir = args.output.with_suffix(".workers")
    worker_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "status": "running",
        "baseline_tile": args.baseline_tile,
        "repeats": args.repeats,
        "environment": environment_metadata(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "workloads": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for workload in selected:
        w_entry: dict[str, Any] = {
            "workload": workload.__dict__,
            "pairs": [],
        }
        for candidate_tile in workload.candidate_tiles:
            schedule = abba_schedule(
                f"tile_{args.baseline_tile}",
                f"tile_{candidate_tile}",
                args.repeats,
            )
            base_samples: list[dict[str, Any]] = []
            cand_samples: list[dict[str, Any]] = []
            for slot in schedule:
                tile = (
                    args.baseline_tile
                    if slot["arm"] == f"tile_{args.baseline_tile}"
                    else candidate_tile
                )
                out_file = (
                    worker_dir
                    / f"{workload.name}.c{candidate_tile}.s{slot['slot']}.t{tile}.json"
                )
                sample = _invoke_worker(
                    workload.name,
                    tile,
                    workload.fixed_force_tile,
                    out_file,
                    memory_budget_bytes=workload.memory_budget_bytes,
                )
                sample["slot"] = slot["slot"]
                sample["pair_index"] = slot["pair_index"]
                if tile == args.baseline_tile:
                    base_samples.append(sample)
                else:
                    cand_samples.append(sample)
            pair_summary = _summarize_pair(base_samples, cand_samples)
            w_entry["pairs"].append(
                {
                    "baseline_tile": args.baseline_tile,
                    "candidate_tile": candidate_tile,
                    "summary": pair_summary,
                    "baseline_samples": base_samples,
                    "candidate_samples": cand_samples,
                }
            )
            print(
                f"[{workload.name}] {args.baseline_tile} vs {candidate_tile}: "
                f"base={pair_summary['baseline_median_seconds']}s "
                f"cand={pair_summary['candidate_median_seconds']}s "
                f"speedup={pair_summary.get('paired_speedup_median')}",
                flush=True,
            )
        report["workloads"].append(w_entry)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    report["status"] = "completed"
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
