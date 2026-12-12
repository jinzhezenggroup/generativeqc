"""Source-matched complete-endpoint GPU COSX vs RI-K crossover qualification (#246).

This harness compares explicit seminumerical COSX (``exchange_provider="cosx-v1"``)
against CUDA density-fitted exchange (RI-K, ``density_fitting="cuda"``) on
complete cold-process energy-plus-analytic-force (E+F) endpoints with matched
geometry, basis, XC grid, screening/metric cutoffs, and SCF tolerances.

Scientific contract (see ``manifests/maintenance/default_promotion/scientific.cosx-exchange.json``):
- COSX-v1 changes the mathematical exchange operator (unscreened, overlap-unfitted
  6x4x8 per-atom reference-v1 quadrature). It is NOT an interchangeable provider
  for exact or density-fitted exchange, so a runtime crossover alone never
  authorizes AUTO promotion.
- Same-model analytic force consistency is qualified independently for each arm
  by cold displaced central finite differences of that model's own energy.
- Energy and force differences against RI-K and Direct exact exchange are
  recorded separately as model-approximation deltas.

Execution modes:
- ``--plan``: dry-run manifest (size ladder, public COSX-v1 admission status,
  ABBA/BAAB schedule, protocol) without requiring a GPU.
- ``--mode gpu``: real GPU qualification inside a finite Slurm allocation,
  spawning a fresh cold subprocess per timed arm invocation.
- ``--mode cpu-parity``: CPU complete-endpoint parity (RI-K vs Direct + central
  FD + fail-closed COSX-v1 CPU/resource-planning checks) without requiring a GPU.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from benchmarks._cases import benchmark_cases
from benchmarks._retention import raw_output_path
from benchmarks._support import environment_metadata

SCHEMA = "generativeqc.cosx-rik-crossover.v1"
WORKER_SCHEMA = "generativeqc.cosx-rik-crossover.worker.v1"
_ANGSTROM_TO_BOHR = 1.8897261246257702
_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_CC_PVDZ_JKFIT_HCO = (
    _REPOSITORY_ROOT
    / "benchmarks"
    / "results"
    / "sgdml-ccsdt-pilot-20261128"
    / "inputs"
    / "basis"
    / "cc-pvdz-jkfit-HCO.json"
)

# Current public COSX-v1 admission bounds in src/methods/dft_method.cpp.
PUBLIC_COSX_V1_MAX_ATOMS = 16
PUBLIC_COSX_V1_MAX_ORBITAL_AOS = 64
PUBLIC_COSX_V1_MAX_AUXILIARY_AOS = 128
PUBLIC_COSX_V1_MAX_ANGULAR_MOMENTUM = 1
PUBLIC_COSX_V1_K_GRID = {
    "version": 1,
    "radial_points": 6,
    "angular_polar": 4,
    "angular_azimuth": 8,
    "points_per_atom": 192,
    "partition_iterations": 3,
    "coincident_tolerance": 1e-12,
    "overlap_fitted": False,
    "screened": False,
    "symmetrized": True,
}
ADMITTED_COSX_METHODS = ("pbe0-rks", "b3lyp-rks", "pbe0-uks", "b3lyp-uks")


@dataclass(frozen=True)
class CrossoverCase:
    """One reproducible molecular workload on the COSX vs RI-K size ladder."""

    name: str
    tier: str  # "admitted" (public cosx-v1 domain) or "extended" (>64 AO / d-shell ladder)
    family: str  # "water", "alkane", "organic"
    description: str
    atoms: tuple[tuple[str, tuple[float, float, float]], ...]
    orbital_basis: str
    auxiliary_basis: str  # bundled basis name or "cc-pvdz-jkfit-hco"
    basis_representation: str  # "cartesian" or "spherical"
    expected_orbital_aos: int
    expected_auxiliary_aos: int
    max_orbital_angular: int
    max_auxiliary_angular: int
    charge: int = 0
    multiplicity: int = 1
    fd_atom_index: int = 0
    fd_axis: int = 2
    default_direct_reference: bool = False

    @property
    def atom_count(self) -> int:
        return len(self.atoms)

    def public_cosx_v1_admission(self) -> dict[str, Any]:
        """Evaluate static public COSX-v1 admission rules from dft_method.cpp."""
        reasons: list[str] = []
        if self.atom_count > PUBLIC_COSX_V1_MAX_ATOMS:
            reasons.append(
                f"atoms={self.atom_count} exceeds public COSX-v1 limit {PUBLIC_COSX_V1_MAX_ATOMS}"
            )
        if self.expected_orbital_aos > PUBLIC_COSX_V1_MAX_ORBITAL_AOS:
            reasons.append(
                f"orbital_aos={self.expected_orbital_aos} exceeds public COSX-v1 limit "
                f"{PUBLIC_COSX_V1_MAX_ORBITAL_AOS}"
            )
        if self.expected_auxiliary_aos > PUBLIC_COSX_V1_MAX_AUXILIARY_AOS:
            reasons.append(
                f"auxiliary_aos={self.expected_auxiliary_aos} exceeds public COSX-v1 limit "
                f"{PUBLIC_COSX_V1_MAX_AUXILIARY_AOS}"
            )
        if self.max_orbital_angular > PUBLIC_COSX_V1_MAX_ANGULAR_MOMENTUM:
            reasons.append(
                f"orbital max_l={self.max_orbital_angular} exceeds public COSX-v1 s/p limit "
                f"({PUBLIC_COSX_V1_MAX_ANGULAR_MOMENTUM})"
            )
        if self.max_auxiliary_angular > PUBLIC_COSX_V1_MAX_ANGULAR_MOMENTUM:
            reasons.append(
                f"auxiliary max_l={self.max_auxiliary_angular} exceeds public COSX-v1 s/p limit "
                f"({PUBLIC_COSX_V1_MAX_ANGULAR_MOMENTUM})"
            )
        return {
            "admitted": not reasons,
            "reasons": reasons,
        }


def _angstrom_to_bohr_atoms(
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
) -> tuple[tuple[str, tuple[float, float, float]], ...]:
    return tuple(
        (
            element,
            (
                _ANGSTROM_TO_BOHR * x,
                _ANGSTROM_TO_BOHR * y,
                _ANGSTROM_TO_BOHR * z,
            ),
        )
        for element, (x, y, z) in atoms
    )


def _trans_alkane_atoms(
    num_carbons: int,
) -> tuple[tuple[str, tuple[float, float, float]], ...]:
    """Construct a clean, non-overlapping all-trans n-alkane C_n H_{2n+2} in Bohr.

    Uses standard tetrahedral geometry (C-C = 1.53 A, C-H = 1.09 A, C-C-C = 112 deg)
    so SCF converges reliably without near-degenerate artificial symmetry.
    """
    if num_carbons < 2:
        raise ValueError("alkane chain requires at least two carbons")
    cc_bond = 1.53
    ch_bond = 1.09
    half_angle = math.radians(112.0 / 2.0)
    dx = cc_bond * math.sin(half_angle)
    dy = cc_bond * math.cos(half_angle)
    # Out-of-plane H angle (half of tetrahedral H-C-H ~ 109.5 deg).
    h_out_z = ch_bond * math.sin(math.radians(54.75))
    h_in_xy = ch_bond * math.cos(math.radians(54.75))

    atoms_angstrom: list[tuple[str, tuple[float, float, float]]] = []
    carbons: list[tuple[float, float, float]] = []
    for i in range(num_carbons):
        cx = i * dx
        cy = (0.5 * dy) if (i % 2 == 0) else (-0.5 * dy)
        carbons.append((cx, cy, 0.0))
        atoms_angstrom.append(("C", (cx, cy, 0.0)))

    for i, (cx, cy, _cz) in enumerate(carbons):
        sign = 1.0 if (i % 2 == 0) else -1.0
        if i == 0:
            # Terminal CH3: one in-plane anti-H plus two out-of-plane H atoms.
            atoms_angstrom.append(
                ("H", (cx - 0.89 * ch_bond, cy + 0.45 * sign * ch_bond, 0.0))
            )
            atoms_angstrom.append(
                ("H", (cx + 0.25 * h_in_xy, cy + sign * h_in_xy, h_out_z))
            )
            atoms_angstrom.append(
                ("H", (cx + 0.25 * h_in_xy, cy + sign * h_in_xy, -h_out_z))
            )
        elif i == num_carbons - 1:
            atoms_angstrom.append(
                ("H", (cx + 0.89 * ch_bond, cy + 0.45 * sign * ch_bond, 0.0))
            )
            atoms_angstrom.append(
                ("H", (cx - 0.25 * h_in_xy, cy + sign * h_in_xy, h_out_z))
            )
            atoms_angstrom.append(
                ("H", (cx - 0.25 * h_in_xy, cy + sign * h_in_xy, -h_out_z))
            )
        else:
            # Interior CH2: two out-of-plane H atoms pointing away from backbone apex.
            atoms_angstrom.append(("H", (cx, cy + sign * h_in_xy, h_out_z)))
            atoms_angstrom.append(("H", (cx, cy + sign * h_in_xy, -h_out_z)))
    return _angstrom_to_bohr_atoms(tuple(atoms_angstrom))


def _thf_atoms() -> tuple[tuple[str, tuple[float, float, float]], ...]:
    """Envelope-puckered tetrahydrofuran (C4H8O, 13 atoms) in Bohr."""
    # Standard bond lengths: C-O ~ 1.43 A, C-C ~ 1.53 A, C-H ~ 1.09 A.
    atoms_angstrom = (
        ("O", (0.000, 1.245, 0.120)),
        ("C", (1.168, 0.415, -0.050)),
        ("C", (0.760, -1.045, 0.145)),
        ("C", (-0.760, -1.045, -0.145)),
        ("C", (-1.168, 0.415, 0.050)),
        ("H", (1.510, 0.560, -1.080)),
        ("H", (1.965, 0.720, 0.635)),
        ("H", (1.280, -1.735, -0.525)),
        ("H", (0.995, -1.320, 1.180)),
        ("H", (-1.280, -1.735, 0.525)),
        ("H", (-0.995, -1.320, -1.180)),
        ("H", (-1.510, 0.560, 1.080)),
        ("H", (-1.965, 0.720, -0.635)),
    )
    return _angstrom_to_bohr_atoms(atoms_angstrom)


def _aspirin_atoms() -> tuple[tuple[str, tuple[float, float, float]], ...]:
    """Fixed 3D aspirin (C9H8O4, 21 atoms, drug-like organic benchmark) in Bohr."""
    atoms_angstrom = (
        ("C", (-1.390, -0.695, 0.000)),
        ("C", (-1.390, 0.695, 0.000)),
        ("C", (-0.185, 1.390, 0.000)),
        ("C", (1.020, 0.695, 0.000)),
        ("C", (1.020, -0.695, 0.000)),
        ("C", (-0.185, -1.390, 0.000)),
        ("C", (2.310, 1.440, 0.050)),
        ("O", (2.370, 2.650, 0.160)),
        ("O", (3.410, 0.675, -0.040)),
        ("O", (2.210, -1.400, -0.060)),
        ("C", (2.520, -2.140, 1.030)),
        ("O", (1.830, -2.180, 2.020)),
        ("C", (3.820, -2.860, 0.860)),
        ("H", (-2.330, -1.235, 0.000)),
        ("H", (-2.330, 1.235, 0.000)),
        ("H", (-0.185, 2.475, 0.000)),
        ("H", (-0.185, -2.475, 0.000)),
        ("H", (4.190, 1.240, 0.010)),
        ("H", (4.060, -3.410, 1.770)),
        ("H", (4.610, -2.140, 0.620)),
        ("H", (3.760, -3.570, 0.030)),
    )
    return _angstrom_to_bohr_atoms(atoms_angstrom)


def crossover_cases() -> dict[str, CrossoverCase]:
    """Return the complete two-tier COSX vs RI-K size ladder.

    Tier ``admitted`` stays strictly inside the current public ``cosx-v1``
    admission boundary (<=16 atoms, <=64 orbital AOs, <=128 aux AOs, s/p only).
    Tier ``extended`` spans ~96 to 768 AOs across water clusters, alkanes, and
    drug-like organic molecules so scaling and public-gate boundaries are both
    directly observable.
    """
    shared = benchmark_cases()
    water1 = shared["water-def2-svp-spherical"].atoms
    water2 = shared["water-dimer-def2-tzvp-spherical"].atoms
    water4 = shared["water-tetramer-def2-svp-spherical"].atoms
    water8 = shared["water-octamer-s4-def2-svp-spherical"].atoms
    water16 = shared["water-hexadecamer-2s4-def2-svp-spherical"].atoms
    water27 = shared["water-27mer-water27-derived-def2-svp-spherical"].atoms
    water32 = shared["water-32mer-4s4-def2-svp-spherical"].atoms

    # AO counts per element:
    #   sto-3g (Cartesian): H=1 (s), C/O=5 (s/p)
    #   6-31g  (Cartesian): H=2 (s), C/O=9 (s/p)
    #   def2-svp (Spherical): H=5 (s/p), C/O=14 (s/p/d) -> H2O = 24
    #   cc-pvdz-jkfit (Spherical): H=23 (s/p/d), C/O=70 (s/p/d/f) -> H2O = 116
    cases = (
        # --- Tier A: currently admitted by public exchange_provider="cosx-v1" ---
        CrossoverCase(
            name="water1-sto3g",
            tier="admitted",
            family="water",
            description="H2O monomer, 3 atoms, 7 Cartesian s/p AOs (STO-3G / aux STO-3G)",
            atoms=water1,
            orbital_basis="sto-3g",
            auxiliary_basis="sto-3g",
            basis_representation="cartesian",
            expected_orbital_aos=7,
            expected_auxiliary_aos=7,
            max_orbital_angular=1,
            max_auxiliary_angular=1,
            fd_atom_index=1,
            fd_axis=2,
            default_direct_reference=True,
        ),
        CrossoverCase(
            name="water2-631g",
            tier="admitted",
            family="water",
            description="WATER27 dimer fragment, 6 atoms, 26 Cartesian s/p AOs (6-31G / aux 6-31G)",
            atoms=water2,
            orbital_basis="6-31g",
            auxiliary_basis="6-31g",
            basis_representation="cartesian",
            expected_orbital_aos=26,
            expected_auxiliary_aos=26,
            max_orbital_angular=1,
            max_auxiliary_angular=1,
            fd_atom_index=1,
            fd_axis=2,
            default_direct_reference=True,
        ),
        CrossoverCase(
            name="water4-631g",
            tier="admitted",
            family="water",
            description="WATER27 tetramer, 12 atoms, 52 Cartesian s/p AOs (6-31G / aux 6-31G)",
            atoms=water4,
            orbital_basis="6-31g",
            auxiliary_basis="6-31g",
            basis_representation="cartesian",
            expected_orbital_aos=52,
            expected_auxiliary_aos=52,
            max_orbital_angular=1,
            max_auxiliary_angular=1,
            fd_atom_index=1,
            fd_axis=2,
            default_direct_reference=True,
        ),
        CrossoverCase(
            name="butane-631g",
            tier="admitted",
            family="alkane",
            description="all-trans n-butane (C4H10), 14 atoms, 56 Cartesian s/p AOs (6-31G / aux 6-31G)",
            atoms=_trans_alkane_atoms(4),
            orbital_basis="6-31g",
            auxiliary_basis="6-31g",
            basis_representation="cartesian",
            expected_orbital_aos=56,
            expected_auxiliary_aos=56,
            max_orbital_angular=1,
            max_auxiliary_angular=1,
            fd_atom_index=0,
            fd_axis=0,
            default_direct_reference=True,
        ),
        CrossoverCase(
            name="thf-631g",
            tier="admitted",
            family="organic",
            description="tetrahydrofuran (C4H8O), 13 atoms, 61 Cartesian s/p AOs (6-31G / aux 6-31G)",
            atoms=_thf_atoms(),
            orbital_basis="6-31g",
            auxiliary_basis="6-31g",
            basis_representation="cartesian",
            expected_orbital_aos=61,
            expected_auxiliary_aos=61,
            max_orbital_angular=1,
            max_auxiliary_angular=1,
            fd_atom_index=0,
            fd_axis=1,
            default_direct_reference=True,
        ),
        # --- Tier B: extended crossover ladder (~96 to 768 AOs; currently outside public cosx-v1 gate) ---
        CrossoverCase(
            name="water4-def2svp",
            tier="extended",
            family="water",
            description="WATER27 tetramer, 12 atoms, 96 spherical AOs (def2-SVP / cc-pVDZ-JKFIT)",
            atoms=water4,
            orbital_basis="def2-svp",
            auxiliary_basis="cc-pvdz-jkfit-hco",
            basis_representation="spherical",
            expected_orbital_aos=96,
            expected_auxiliary_aos=464,
            max_orbital_angular=2,
            max_auxiliary_angular=3,
            fd_atom_index=1,
            fd_axis=2,
            default_direct_reference=True,
        ),
        CrossoverCase(
            name="octane-631g",
            tier="extended",
            family="alkane",
            description="all-trans n-octane (C8H18), 26 atoms, 108 Cartesian s/p AOs (6-31G / aux 6-31G)",
            atoms=_trans_alkane_atoms(8),
            orbital_basis="6-31g",
            auxiliary_basis="6-31g",
            basis_representation="cartesian",
            expected_orbital_aos=108,
            expected_auxiliary_aos=108,
            max_orbital_angular=1,
            max_auxiliary_angular=1,
            fd_atom_index=0,
            fd_axis=0,
            default_direct_reference=True,
        ),
        CrossoverCase(
            name="water8-def2svp",
            tier="extended",
            family="water",
            description="WATER27 S4 octamer, 24 atoms, 192 spherical AOs (def2-SVP / cc-pVDZ-JKFIT)",
            atoms=water8,
            orbital_basis="def2-svp",
            auxiliary_basis="cc-pvdz-jkfit-hco",
            basis_representation="spherical",
            expected_orbital_aos=192,
            expected_auxiliary_aos=928,
            max_orbital_angular=2,
            max_auxiliary_angular=3,
            fd_atom_index=1,
            fd_axis=2,
            default_direct_reference=False,
        ),
        CrossoverCase(
            name="aspirin-def2svp",
            tier="extended",
            family="organic",
            description="aspirin (C9H8O4), 21 atoms, 222 spherical AOs (def2-SVP / cc-pVDZ-JKFIT)",
            atoms=_aspirin_atoms(),
            orbital_basis="def2-svp",
            auxiliary_basis="cc-pvdz-jkfit-hco",
            basis_representation="spherical",
            expected_orbital_aos=222,
            expected_auxiliary_aos=1094,
            max_orbital_angular=2,
            max_auxiliary_angular=3,
            fd_atom_index=0,
            fd_axis=0,
            default_direct_reference=False,
        ),
        CrossoverCase(
            name="water16-def2svp",
            tier="extended",
            family="water",
            description="synthetic 2xS4 water 16-mer, 48 atoms, 384 spherical AOs (def2-SVP / cc-pVDZ-JKFIT)",
            atoms=water16,
            orbital_basis="def2-svp",
            auxiliary_basis="cc-pvdz-jkfit-hco",
            basis_representation="spherical",
            expected_orbital_aos=384,
            expected_auxiliary_aos=1856,
            max_orbital_angular=2,
            max_auxiliary_angular=3,
            fd_atom_index=1,
            fd_axis=2,
            default_direct_reference=False,
        ),
        CrossoverCase(
            name="water27-def2svp",
            tier="extended",
            family="water",
            description="synthetic WATER27-derived 27-mer, 81 atoms, 648 spherical AOs (def2-SVP / cc-pVDZ-JKFIT)",
            atoms=water27,
            orbital_basis="def2-svp",
            auxiliary_basis="cc-pvdz-jkfit-hco",
            basis_representation="spherical",
            expected_orbital_aos=648,
            expected_auxiliary_aos=3132,
            max_orbital_angular=2,
            max_auxiliary_angular=3,
            fd_atom_index=1,
            fd_axis=2,
            default_direct_reference=False,
        ),
        CrossoverCase(
            name="water32-def2svp",
            tier="extended",
            family="water",
            description="synthetic 4xS4 water 32-mer, 96 atoms, 768 spherical AOs (def2-SVP / cc-pVDZ-JKFIT)",
            atoms=water32,
            orbital_basis="def2-svp",
            auxiliary_basis="cc-pvdz-jkfit-hco",
            basis_representation="spherical",
            expected_orbital_aos=768,
            expected_auxiliary_aos=3712,
            max_orbital_angular=2,
            max_auxiliary_angular=3,
            fd_atom_index=1,
            fd_axis=2,
            default_direct_reference=False,
        ),
    )
    return {case.name: case for case in cases}


def select_cases(
    tier: str,
    explicit_names: list[str] | None = None,
) -> list[CrossoverCase]:
    """Select an ordered list of cases by tier or explicit names."""
    catalog = crossover_cases()
    if explicit_names:
        unknown = [name for name in explicit_names if name not in catalog]
        if unknown:
            raise ValueError(f"unknown crossover case(s): {unknown}")
        return [catalog[name] for name in explicit_names]
    if tier == "all":
        return list(catalog.values())
    if tier in ("admitted", "extended"):
        return [case for case in catalog.values() if case.tier == tier]
    raise ValueError(f"unsupported tier: {tier!r}")


def abba_schedule(
    arm_a: str,
    arm_b: str,
    pairs: int,
) -> list[dict[str, Any]]:
    """Build a balanced alternating ABBA / BAAB paired execution schedule.

    Each pair index ``p`` emits two arms (one for ``arm_a`` and one for ``arm_b``)
    in an order that balances temporal/thermal drift across 4-pair cycles:
    pair 0: (A, B), pair 1: (B, A), pair 2: (B, A), pair 3: (A, B), repeating.
    """
    if pairs < 1:
        raise ValueError("pairs must be at least 1")
    pattern = ((arm_a, arm_b), (arm_b, arm_a), (arm_b, arm_a), (arm_a, arm_b))
    schedule: list[dict[str, Any]] = []
    slot = 0
    for pair_index in range(pairs):
        first, second = pattern[pair_index % len(pattern)]
        block = "ABBA" if (pair_index % 4) < 2 else "BAAB"
        for position, arm in enumerate((first, second)):
            schedule.append(
                {
                    "slot": slot,
                    "pair_index": pair_index,
                    "position_in_pair": position,
                    "block": block,
                    "arm": arm,
                }
            )
            slot += 1
    return schedule


def _resolve_auxiliary_basis(spec: str) -> Any:
    """Load an explicit auxiliary basis selector or retained JSON BasisSet."""
    if spec == "cc-pvdz-jkfit-hco":
        from generativeqc.basis import load_basis

        return load_basis(_CC_PVDZ_JKFIT_HCO)
    return spec


def _displace_atoms(
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    atom_index: int,
    axis: int,
    delta_bohr: float,
) -> list[tuple[str, tuple[float, float, float]]]:
    displaced: list[tuple[str, tuple[float, float, float]]] = []
    for index, (element, xyz) in enumerate(atoms):
        coords = list(xyz)
        if index == atom_index:
            coords[axis] += delta_bohr
        displaced.append((element, (coords[0], coords[1], coords[2])))
    return displaced


def _load_cudart() -> ctypes.CDLL | None:
    """Load libcudart dynamically without requiring CuPy."""
    for candidate in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0"):
        try:
            lib = ctypes.CDLL(candidate)
            lib.cudaMemGetInfo.argtypes = [
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_size_t),
            ]
            lib.cudaMemGetInfo.restype = ctypes.c_int
            lib.cudaDeviceSynchronize.argtypes = []
            lib.cudaDeviceSynchronize.restype = ctypes.c_int
            return lib
        except OSError:
            continue
    return None


def _cuda_device_sync(cudart: ctypes.CDLL | None) -> None:
    if cudart is not None:
        status = int(cudart.cudaDeviceSynchronize())
        if status != 0:
            raise RuntimeError(f"cudaDeviceSynchronize failed with status {status}")


def _cuda_mem_info(cudart: ctypes.CDLL | None) -> dict[str, int] | None:
    """Sample free/total/used GPU VRAM bytes via cudaMemGetInfo."""
    if cudart is None:
        return None
    free = ctypes.c_size_t(0)
    total = ctypes.c_size_t(0)
    status = int(cudart.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)))
    if status != 0:
        return None
    return {
        "free_bytes": int(free.value),
        "total_bytes": int(total.value),
        "used_bytes": int(total.value - free.value),
    }


def _extract_fock_builds(item: Any) -> int | None:
    if getattr(item, "fock_builds", None) is not None:
        return int(item.fock_builds)
    ks_diag = getattr(item, "ks_diagnostic", None)
    if ks_diag is not None and getattr(ks_diag, "fock_builds", None) is not None:
        return int(ks_diag.fock_builds)
    return None


def _library_identity() -> dict[str, Any]:
    raw = os.environ.get("GENERATIVEQC_LIBRARY")
    if not raw:
        return {"path": None, "sha256": None}
    path = Path(raw).resolve()
    if not path.is_file():
        return {"path": str(path), "sha256": None}
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _cosx_v1_theoretical_work(
    case: CrossoverCase, tile_points: int = 16
) -> dict[str, int]:
    """Derived per-build unscreened COSX-v1 work & staging sizes (analytical, not profiler)."""
    n_grid = case.atom_count * PUBLIC_COSX_V1_K_GRID["points_per_atom"]
    nao = case.expected_orbital_aos
    tile = min(n_grid, tile_points)
    unique_esp_per_point = nao * (nao + 1) // 2
    return {
        "cosx_grid_points": n_grid,
        "tile_points": tile,
        "unique_esp_integrals_per_k_build": n_grid * unique_esp_per_point,
        "esp_tile_bytes": tile * nao * nao * 8,
    }


def build_plan_payload(
    *,
    cases: list[CrossoverCase],
    method: str,
    mode: str,
    repeats: int,
    grid_spec: tuple[int, int, int],
    energy_tolerance: float,
    density_tolerance: float,
    max_iterations: int,
    memory_budget_bytes: int,
    include_fd: bool,
    fd_step: float,
    include_direct_reference: bool,
) -> dict[str, Any]:
    """Build the complete, reproducible dry-run/plan manifest (no GPU required)."""
    arms = ("rik", "cosx-v1") if mode == "gpu" else ("rik-cpu", "direct-cpu")
    schedule_template = abba_schedule(arms[0], arms[1], repeats)
    nr, np_, na = grid_spec
    case_plans: list[dict[str, Any]] = []
    for case in cases:
        admission = case.public_cosx_v1_admission()
        case_plans.append(
            {
                "name": case.name,
                "tier": case.tier,
                "family": case.family,
                "description": case.description,
                "atoms": case.atom_count,
                "orbital_basis": case.orbital_basis,
                "auxiliary_basis": case.auxiliary_basis,
                "basis_representation": case.basis_representation,
                "expected_orbital_aos": case.expected_orbital_aos,
                "expected_auxiliary_aos": case.expected_auxiliary_aos,
                "max_orbital_angular": case.max_orbital_angular,
                "max_auxiliary_angular": case.max_auxiliary_angular,
                "xc_grid_points": case.atom_count * nr * np_ * na,
                "public_cosx_v1_admission": admission,
                "cosx_v1_derived_work": _cosx_v1_theoretical_work(case),
                "direct_reference_scheduled": bool(
                    include_direct_reference and case.default_direct_reference
                ),
                "fd_check_scheduled": bool(include_fd),
                "fd_coordinate": {
                    "atom_index": case.fd_atom_index,
                    "axis": case.fd_axis,
                    "step_bohr": fd_step,
                },
                "schedule": schedule_template,
            }
        )
    return {
        "schema": SCHEMA,
        "status": "planned",
        "mode": mode,
        "scientific_contract": {
            "policy_id": "scientific.cosx-exchange",
            "auto_promotion_permitted": False,
            "note": (
                "COSX-v1 alters the mathematical exchange operator via seminumerical "
                "quadrature. Same-model analytic forces are verified against cold "
                "central finite differences of each arm's own energy; differences "
                "against RI-K and Direct exact exchange are reported separately."
            ),
        },
        "protocol": {
            "method": method,
            "precision": "fp64",
            "xc_grid": {
                "version": 1,
                "radial_points": nr,
                "angular_polar": np_,
                "angular_azimuth": na,
                "partition_iterations": 3,
                "coincident_tolerance": 1e-12,
            },
            "cosx_v1_exchange_grid": dict(PUBLIC_COSX_V1_K_GRID),
            "energy_tolerance": energy_tolerance,
            "density_tolerance": density_tolerance,
            "screening_tolerance": 1e-12,
            "density_fitting_relative_threshold": 1e-10,
            "max_iterations": max_iterations,
            "density_fitting_memory_budget_bytes": memory_budget_bytes,
            "cold_definition": (
                "fresh subprocess per timed arm invocation; prepare_batch + "
                "synchronized energy-and-forces execute"
            ),
            "repeats_per_arm": repeats,
            "abba_pattern": [entry["arm"] for entry in schedule_template],
        },
        "environment": environment_metadata(),
        "library": _library_identity(),
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cases": case_plans,
    }


def execute_single_endpoint(
    *,
    case: CrossoverCase,
    arm: str,
    method: str,
    device: str,
    grid_spec: tuple[int, int, int],
    energy_tolerance: float,
    density_tolerance: float,
    max_iterations: int,
    memory_budget_bytes: int,
    properties: tuple[str, ...] = ("energy", "forces"),
    atoms_override: list[tuple[str, tuple[float, float, float]]] | None = None,
) -> dict[str, Any]:
    """Execute one complete cold E(+F) endpoint in the current process."""
    from generativeqc import Calculator, GridSpec, KsOptions

    nr, np_, na = grid_spec
    xc_grid = GridSpec(radial_points=nr, angular_polar=np_, angular_azimuth=na)
    atoms = atoms_override if atoms_override is not None else list(case.atoms)
    use_cuda = device == "cuda"
    cudart = _load_cudart() if use_cuda else None

    exchange_provider: str | None = None
    density_fitting = "none"
    auxiliary: Any = None
    if arm == "cosx-v1":
        exchange_provider = "cosx-v1"
        density_fitting = "cuda"
        auxiliary = _resolve_auxiliary_basis(case.auxiliary_basis)
    elif arm == "rik":
        density_fitting = "cuda"
        auxiliary = _resolve_auxiliary_basis(case.auxiliary_basis)
    elif arm == "rik-cpu":
        density_fitting = "cpu"
        auxiliary = _resolve_auxiliary_basis(case.auxiliary_basis)
    elif arm in ("direct", "direct-cpu"):
        density_fitting = "none"
        auxiliary = None
    else:
        raise ValueError(f"unsupported arm: {arm!r}")

    ks_options = KsOptions(grid=xc_grid, exchange_provider=exchange_provider)
    calc_kwargs: dict[str, Any] = {
        "method": method,
        "basis": case.orbital_basis,
        "basis_representation": case.basis_representation,
        "device": device,
        "precision": "fp64",
        "density_fitting": density_fitting,
        "ks_options": ks_options,
        "energy_tolerance": energy_tolerance,
        "density_tolerance": density_tolerance,
        "screening_tolerance": 1e-12,
        "density_fitting_relative_threshold": 1e-10,
        "max_iterations": max_iterations,
    }
    if auxiliary is not None:
        calc_kwargs["auxiliary_basis"] = auxiliary
        if memory_budget_bytes > 0 and density_fitting == "cuda":
            calc_kwargs["density_fitting_memory_budget_bytes"] = memory_budget_bytes

    record: dict[str, Any] = {
        "schema": WORKER_SCHEMA,
        "case": case.name,
        "arm": arm,
        "method": method,
        "device": device,
        "properties": list(properties),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "library": _library_identity(),
        "status": "running",
    }

    owner = None
    try:
        construct_t0 = perf_counter()
        calculator = Calculator(**calc_kwargs)
        record["calculator_construct_seconds_excluded"] = perf_counter() - construct_t0
        _cuda_device_sync(cudart)
        mem_before = _cuda_mem_info(cudart)

        t_prep0 = perf_counter()
        owner = calculator.prepare_batch(
            [atoms],
            charges=[case.charge],
            multiplicities=[case.multiplicity],
            warm_start=False,
        )
        _cuda_device_sync(cudart)
        prepare_seconds = perf_counter() - t_prep0
        mem_after_prepare = _cuda_mem_info(cudart)

        t_exec0 = perf_counter()
        batch_result = owner.execute(properties=properties, strict=True)
        _cuda_device_sync(cudart)
        execute_seconds = perf_counter() - t_exec0
        mem_after_execute = _cuda_mem_info(cudart)

        item = batch_result.items[0]
        df_metrics: list[dict[str, Any]] = []
        if hasattr(owner, "last_density_fitting_metric_diagnostics"):
            try:
                df_metrics = [
                    diag.to_dict()
                    for diag in owner.last_density_fitting_metric_diagnostics()
                ]
            except (AttributeError, NotImplementedError, RuntimeError):
                df_metrics = []

        vram_summary: dict[str, Any] | None = None
        if mem_before and mem_after_prepare and mem_after_execute:
            peak_used = max(
                mem_before["used_bytes"],
                mem_after_prepare["used_bytes"],
                mem_after_execute["used_bytes"],
            )
            vram_summary = {
                "total_bytes": mem_before["total_bytes"],
                "used_before_bytes": mem_before["used_bytes"],
                "used_after_prepare_bytes": mem_after_prepare["used_bytes"],
                "used_after_execute_bytes": mem_after_execute["used_bytes"],
                "delta_prepare_bytes": max(
                    0, mem_after_prepare["used_bytes"] - mem_before["used_bytes"]
                ),
                "delta_peak_bytes": max(0, peak_used - mem_before["used_bytes"]),
            }

        forces_list = item.forces.tolist() if item.forces is not None else None
        translation_norm = (
            float(np.max(np.abs(np.sum(item.forces, axis=0))))
            if item.forces is not None
            else None
        )
        record.update(
            status="measured",
            converged=bool(item.converged),
            succeeded=bool(item.succeeded),
            executed_backend=item.executed_backend,
            exchange_provider=item.exchange_provider,
            warm_start_used=bool(item.warm_start_used),
            energy=float(item.energy),
            forces=forces_list,
            translation_invariance_max_abs=translation_norm,
            iterations=int(item.iterations),
            fock_builds=_extract_fock_builds(item),
            energy_change=float(item.energy_change),
            density_rms=float(item.density_rms),
            physical_residual_rms=(
                float(item.physical_residual_rms)
                if item.physical_residual_rms is not None
                else None
            ),
            prepare_seconds=prepare_seconds,
            execute_seconds=execute_seconds,
            complete_seconds=prepare_seconds + execute_seconds,
            vram=vram_summary,
            df_metric_diagnostics=df_metrics,
        )
        if not item.converged or not item.succeeded:
            record["status"] = "nonconverged"
        return record
    except (NotImplementedError, RuntimeError) as error:
        message = str(error)
        refused = arm == "cosx-v1" and (
            "COSX-v1" in message
            or "not implemented" in message.lower()
            or "within AO and XC grid limits" in message
        )
        record.update(
            status="refused_by_public_gate" if refused else "failed",
            error=f"{type(error).__name__}: {message}",
        )
        return record
    finally:
        if owner is not None:
            owner.close()


def _run_worker_subprocess(
    *,
    case_name: str,
    arm: str,
    method: str,
    device: str,
    grid_spec: tuple[int, int, int],
    energy_tolerance: float,
    density_tolerance: float,
    max_iterations: int,
    memory_budget_bytes: int,
    properties: tuple[str, ...],
    output_path: Path,
    displace: tuple[int, int, float] | None = None,
) -> dict[str, Any]:
    """Launch a fresh cold Python subprocess for one timed endpoint call."""
    nr, np_, na = grid_spec
    command = [
        sys.executable,
        "-m",
        "benchmarks.cosx_rik_crossover",
        "--worker",
        "--case",
        case_name,
        "--arm",
        arm,
        "--method",
        method,
        "--device",
        device,
        "--grid",
        str(nr),
        str(np_),
        str(na),
        "--energy-tolerance",
        repr(energy_tolerance),
        "--density-tolerance",
        repr(density_tolerance),
        "--max-iterations",
        str(max_iterations),
        "--memory-budget-bytes",
        str(memory_budget_bytes),
        "--properties",
        *properties,
        "--output",
        str(output_path),
    ]
    if displace is not None:
        atom_idx, axis, delta = displace
        command.extend(["--displace", str(atom_idx), str(axis), repr(delta)])
    env = dict(os.environ)
    pythonpath = env.get("PYTHONPATH", "")
    required_paths = [str(_REPOSITORY_ROOT / "python"), str(_REPOSITORY_ROOT)]
    existing = [p for p in pythonpath.split(os.pathsep) if p]
    for path in reversed(required_paths):
        if path not in existing:
            existing.insert(0, path)
    env["PYTHONPATH"] = os.pathsep.join(existing)
    completed = subprocess.run(
        command,
        cwd=_REPOSITORY_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if output_path.is_file():
        return json.loads(output_path.read_text())
    return {
        "schema": WORKER_SCHEMA,
        "case": case_name,
        "arm": arm,
        "status": "subprocess_failed",
        "returncode": completed.returncode,
        "stdout": completed.stdout[-2000:],
        "stderr": completed.stderr[-2000:],
    }


def _population_stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    q1 = float(np.percentile(ordered, 25))
    q3 = float(np.percentile(ordered, 75))
    return {
        "count": float(n),
        "median": float(statistics.median(ordered)),
        "mean": float(statistics.fmean(ordered)),
        "min": float(ordered[0]),
        "max": float(ordered[-1]),
        "iqr": float(q3 - q1),
    }


def paired_bootstrap_ratio(
    numerator_pairs: list[float],
    denominator_pairs: list[float],
    *,
    resamples: int = 2000,
    seed: int = 246,
) -> dict[str, float] | None:
    """Deterministic paired bootstrap of median(numerator) / median(denominator)."""
    if not numerator_pairs or len(numerator_pairs) != len(denominator_pairs):
        return None
    if any(value <= 0.0 for value in denominator_pairs):
        return None
    rng = random.Random(seed)  # noqa: S311 - deterministic statistical bootstrap
    n = len(numerator_pairs)
    ratios: list[float] = []
    for _ in range(resamples):
        indices = [rng.randrange(n) for _ in range(n)]
        num_med = statistics.median(numerator_pairs[i] for i in indices)
        den_med = statistics.median(denominator_pairs[i] for i in indices)
        ratios.append(num_med / den_med)
    ratios.sort()
    return {
        "point_estimate": float(
            statistics.median(numerator_pairs) / statistics.median(denominator_pairs)
        ),
        "ci95_low": float(np.percentile(ratios, 2.5)),
        "ci95_high": float(np.percentile(ratios, 97.5)),
        "resamples": float(resamples),
    }


def summarize_paired_case(
    case: CrossoverCase,
    *,
    arm_a: str,
    arm_b: str,
    samples: list[dict[str, Any]],
    fd_checks: dict[str, dict[str, Any]] | None = None,
    direct_reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize timing, work counts, VRAM, FD parity, and approximation deltas."""
    by_arm: dict[str, list[dict[str, Any]]] = {arm_a: [], arm_b: []}
    for sample in samples:
        if sample.get("arm") in by_arm:
            by_arm[sample["arm"]].append(sample)

    arm_summaries: dict[str, Any] = {}
    for arm, records in by_arm.items():
        measured = [
            r for r in records if r.get("status") == "measured" and r.get("converged")
        ]
        refused = [r for r in records if r.get("status") == "refused_by_public_gate"]
        arm_summaries[arm] = {
            "total_samples": len(records),
            "measured_converged": len(measured),
            "refused_by_public_gate": len(refused),
            "refusal_messages": sorted({r["error"] for r in refused if "error" in r}),
            "complete_seconds": _population_stats(
                [float(r["complete_seconds"]) for r in measured]
            ),
            "prepare_seconds": _population_stats(
                [float(r["prepare_seconds"]) for r in measured]
            ),
            "execute_seconds": _population_stats(
                [float(r["execute_seconds"]) for r in measured]
            ),
            "iterations": [int(r["iterations"]) for r in measured],
            "fock_builds": [r.get("fock_builds") for r in measured],
            "peak_vram_delta_bytes": (
                max(
                    (
                        int(r["vram"]["delta_peak_bytes"])
                        for r in measured
                        if r.get("vram") is not None
                    ),
                    default=None,
                )
            ),
        }

    # Paired complete-endpoint timing ratio: arm_a / arm_b (>1.0 means arm_b is faster).
    pair_map: dict[int, dict[str, dict[str, Any]]] = {}
    for sample in samples:
        if sample.get("status") == "measured" and sample.get("converged"):
            pair_map.setdefault(int(sample["pair_index"]), {})[sample["arm"]] = sample
    complete_pairs = [
        (pair[arm_a], pair[arm_b])
        for _, pair in sorted(pair_map.items())
        if arm_a in pair and arm_b in pair
    ]
    ratio_stats = paired_bootstrap_ratio(
        [float(a["complete_seconds"]) for a, _ in complete_pairs],
        [float(b["complete_seconds"]) for _, b in complete_pairs],
    )

    # Energy and force approximation deltas between arm_a and arm_b (and vs Direct).
    deltas: dict[str, Any] = {}
    if complete_pairs:
        a0, b0 = complete_pairs[0]
        fa = np.asarray(a0["forces"], dtype=float)
        fb = np.asarray(b0["forces"], dtype=float)
        deltas[f"{arm_b}_vs_{arm_a}"] = {
            "abs_energy_diff_hartree": float(abs(b0["energy"] - a0["energy"])),
            "max_abs_force_diff_hartree_per_bohr": float(np.max(np.abs(fb - fa))),
            "rms_force_diff_hartree_per_bohr": float(np.sqrt(np.mean((fb - fa) ** 2))),
        }
    if (
        direct_reference is not None
        and direct_reference.get("status") == "measured"
        and direct_reference.get("converged")
    ):
        e_dir = float(direct_reference["energy"])
        f_dir = np.asarray(direct_reference["forces"], dtype=float)
        for arm in (arm_a, arm_b):
            measured = [
                r
                for r in by_arm[arm]
                if r.get("status") == "measured" and r.get("converged")
            ]
            if measured:
                f_arm = np.asarray(measured[0]["forces"], dtype=float)
                deltas[f"{arm}_vs_direct"] = {
                    "abs_energy_diff_hartree": float(
                        abs(measured[0]["energy"] - e_dir)
                    ),
                    "max_abs_force_diff_hartree_per_bohr": float(
                        np.max(np.abs(f_arm - f_dir))
                    ),
                    "rms_force_diff_hartree_per_bohr": float(
                        np.sqrt(np.mean((f_arm - f_dir) ** 2))
                    ),
                }

    if arm_summaries[arm_b]["refused_by_public_gate"] > 0 and not complete_pairs:
        verdict = "cosx_refused_by_public_gate"
    elif ratio_stats is None:
        verdict = "incomplete"
    elif len(complete_pairs) < 2:
        # A single pair has zero bootstrap variance and cannot establish a crossover.
        verdict = "inconclusive"
    elif ratio_stats["ci95_low"] > 1.0:
        verdict = f"{arm_b}_faster"
    elif ratio_stats["ci95_high"] < 1.0:
        verdict = f"{arm_a}_faster"
    else:
        verdict = "inconclusive"

    return {
        "case": case.name,
        "tier": case.tier,
        "atoms": case.atom_count,
        "orbital_aos": case.expected_orbital_aos,
        "auxiliary_aos": case.expected_auxiliary_aos,
        "public_cosx_v1_admission": case.public_cosx_v1_admission(),
        "arms": arm_summaries,
        "paired_speedup_arm_a_over_arm_b": ratio_stats,
        "approximation_deltas": deltas,
        "same_model_fd_checks": fd_checks or {},
        "verdict": verdict,
    }


def _run_fd_check_subprocess(
    *,
    case: CrossoverCase,
    arm: str,
    method: str,
    device: str,
    grid_spec: tuple[int, int, int],
    energy_tolerance: float,
    density_tolerance: float,
    max_iterations: int,
    memory_budget_bytes: int,
    fd_step: float,
    analytic_force_component: float,
    scratch_dir: Path,
) -> dict[str, Any]:
    """Verify one coordinate of analytic force against cold displaced same-model FD."""
    plus = _run_worker_subprocess(
        case_name=case.name,
        arm=arm,
        method=method,
        device=device,
        grid_spec=grid_spec,
        energy_tolerance=energy_tolerance,
        density_tolerance=density_tolerance,
        max_iterations=max_iterations,
        memory_budget_bytes=memory_budget_bytes,
        properties=("energy",),
        output_path=scratch_dir / f"{case.name}.{arm}.fd_plus.json",
        displace=(case.fd_atom_index, case.fd_axis, +fd_step),
    )
    minus = _run_worker_subprocess(
        case_name=case.name,
        arm=arm,
        method=method,
        device=device,
        grid_spec=grid_spec,
        energy_tolerance=energy_tolerance,
        density_tolerance=density_tolerance,
        max_iterations=max_iterations,
        memory_budget_bytes=memory_budget_bytes,
        properties=("energy",),
        output_path=scratch_dir / f"{case.name}.{arm}.fd_minus.json",
        displace=(case.fd_atom_index, case.fd_axis, -fd_step),
    )
    if (
        plus.get("status") != "measured"
        or minus.get("status") != "measured"
        or not plus.get("converged")
        or not minus.get("converged")
    ):
        return {
            "status": "failed",
            "atom_index": case.fd_atom_index,
            "axis": case.fd_axis,
            "step_bohr": fd_step,
            "plus_status": plus.get("status"),
            "minus_status": minus.get("status"),
        }
    fd_force = -(float(plus["energy"]) - float(minus["energy"])) / (2.0 * fd_step)
    abs_err = abs(analytic_force_component - fd_force)
    return {
        "status": "measured",
        "atom_index": case.fd_atom_index,
        "axis": case.fd_axis,
        "step_bohr": fd_step,
        "analytic_force": float(analytic_force_component),
        "fd_force": float(fd_force),
        "abs_error_hartree_per_bohr": float(abs_err),
        "passed_5e_5": bool(abs_err <= 5e-5),
    }


def run_campaign(
    *,
    cases: list[CrossoverCase],
    method: str,
    mode: str,
    repeats: int,
    grid_spec: tuple[int, int, int],
    energy_tolerance: float,
    density_tolerance: float,
    max_iterations: int,
    memory_budget_bytes: int,
    include_fd: bool,
    fd_step: float,
    include_direct_reference: bool,
    output_path: Path,
) -> dict[str, Any]:
    """Run the full ABBA/BAAB cold-process campaign and persist incremental receipts."""
    if mode == "gpu":
        if (
            not os.environ.get("SLURM_JOB_ID")
            or "CUDA_VISIBLE_DEVICES" not in os.environ
        ):
            raise RuntimeError(
                "real GPU crossover measurements require a finite Slurm allocation "
                "with SLURM_JOB_ID and CUDA_VISIBLE_DEVICES preserved"
            )
        device = "cuda"
        arm_a, arm_b = "rik", "cosx-v1"
        direct_arm = "direct"
    elif mode == "cpu-parity":
        device = "cpu"
        arm_a, arm_b = "rik-cpu", "direct-cpu"
        direct_arm = None
    else:
        raise ValueError(f"unsupported campaign mode: {mode!r}")

    payload = build_plan_payload(
        cases=cases,
        method=method,
        mode=mode,
        repeats=repeats,
        grid_spec=grid_spec,
        energy_tolerance=energy_tolerance,
        density_tolerance=density_tolerance,
        max_iterations=max_iterations,
        memory_budget_bytes=memory_budget_bytes,
        include_fd=include_fd,
        fd_step=fd_step,
        include_direct_reference=include_direct_reference,
    )
    payload["status"] = "running"
    payload["slurm_job_id"] = os.environ.get("SLURM_JOB_ID")
    payload["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    payload["results"] = []

    scratch_dir = output_path.parent / f"{output_path.stem}.workers"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")

    save()
    schedule = abba_schedule(arm_a, arm_b, repeats)

    for case in cases:
        samples: list[dict[str, Any]] = []
        arm_b_refused = False
        for entry in schedule:
            arm = entry["arm"]
            if arm == arm_b and arm_b_refused:
                # Already observed deterministic public-gate refusal for this case.
                continue
            worker_out = scratch_dir / f"{case.name}.slot{entry['slot']}.{arm}.json"
            sample = _run_worker_subprocess(
                case_name=case.name,
                arm=arm,
                method=method,
                device=device,
                grid_spec=grid_spec,
                energy_tolerance=energy_tolerance,
                density_tolerance=density_tolerance,
                max_iterations=max_iterations,
                memory_budget_bytes=memory_budget_bytes,
                properties=("energy", "forces"),
                output_path=worker_out,
            )
            sample["slot"] = entry["slot"]
            sample["pair_index"] = entry["pair_index"]
            sample["block"] = entry["block"]
            samples.append(sample)
            if arm == arm_b and sample.get("status") == "refused_by_public_gate":
                arm_b_refused = True

        direct_ref: dict[str, Any] | None = None
        if (
            direct_arm is not None
            and include_direct_reference
            and case.default_direct_reference
        ):
            direct_ref = _run_worker_subprocess(
                case_name=case.name,
                arm=direct_arm,
                method=method,
                device=device,
                grid_spec=grid_spec,
                energy_tolerance=energy_tolerance,
                density_tolerance=density_tolerance,
                max_iterations=max_iterations,
                memory_budget_bytes=memory_budget_bytes,
                properties=("energy", "forces"),
                output_path=scratch_dir / f"{case.name}.direct_ref.json",
            )

        fd_checks: dict[str, dict[str, Any]] = {}
        if include_fd:
            for arm in (arm_a, arm_b):
                measured = [
                    s
                    for s in samples
                    if s.get("arm") == arm
                    and s.get("status") == "measured"
                    and s.get("converged")
                    and s.get("forces") is not None
                ]
                if measured:
                    analytic_val = float(
                        measured[0]["forces"][case.fd_atom_index][case.fd_axis]
                    )
                    fd_checks[arm] = _run_fd_check_subprocess(
                        case=case,
                        arm=arm,
                        method=method,
                        device=device,
                        grid_spec=grid_spec,
                        energy_tolerance=energy_tolerance,
                        density_tolerance=density_tolerance,
                        max_iterations=max_iterations,
                        memory_budget_bytes=memory_budget_bytes,
                        fd_step=fd_step,
                        analytic_force_component=analytic_val,
                        scratch_dir=scratch_dir,
                    )

        summary = summarize_paired_case(
            case,
            arm_a=arm_a,
            arm_b=arm_b,
            samples=samples,
            fd_checks=fd_checks,
            direct_reference=direct_ref,
        )
        payload["results"].append(
            {
                "summary": summary,
                "samples": samples,
                "direct_reference": direct_ref,
            }
        )
        save()

    payload["status"] = "completed"
    save()
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Emit the reproducible campaign plan without executing SCF.",
    )
    parser.add_argument(
        "--mode",
        choices=("gpu", "cpu-parity"),
        default="gpu",
        help="Execution mode: 'gpu' (Slurm CUDA COSX-v1 vs RI-K) or 'cpu-parity'.",
    )
    parser.add_argument(
        "--tier",
        choices=("admitted", "extended", "all"),
        default="admitted",
        help="Case ladder tier to run when --cases is not specified.",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=tuple(crossover_cases().keys()),
        default=None,
        help="Explicit subset of crossover cases to run.",
    )
    parser.add_argument(
        "--method",
        choices=ADMITTED_COSX_METHODS,
        default="pbe0-rks",
        help="Qualified global hybrid method (default: pbe0-rks).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=4,
        help="Number of paired ABBA/BAAB cold-process repeats per case (default: 4).",
    )
    parser.add_argument(
        "--grid",
        type=int,
        nargs=3,
        metavar=("NR", "NP", "NA"),
        default=(16, 8, 16),
        help="Reference-v1 XC grid (default: 16 8 16; <=32x16x32 for COSX-v1).",
    )
    parser.add_argument("--energy-tolerance", type=float, default=1e-11)
    parser.add_argument("--density-tolerance", type=float, default=1e-9)
    parser.add_argument("--max-iterations", type=int, default=150)
    parser.add_argument(
        "--memory-budget-bytes",
        type=int,
        default=256 << 20,
        help="Device DF/COSX workspace budget in bytes (default: 256 MiB).",
    )
    parser.add_argument(
        "--skip-fd",
        action="store_true",
        help="Skip same-model cold displaced central FD force checks.",
    )
    parser.add_argument("--fd-step", type=float, default=1e-3)
    parser.add_argument(
        "--skip-direct-reference",
        action="store_true",
        help="Skip Direct exact-exchange E+F reference on small cases.",
    )
    parser.add_argument(
        "--output",
        type=raw_output_path,
        default=None,
        help="Raw JSON output path (must be outside benchmarks/results/).",
    )

    # Internal single-invocation cold worker flags.
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--arm", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--device", default="cuda", help=argparse.SUPPRESS)
    parser.add_argument(
        "--properties",
        nargs="+",
        default=["energy", "forces"],
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--displace",
        nargs=3,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.worker:
        if not args.case or not args.arm or args.output is None:
            parser.error("--worker requires --case, --arm, and --output")
        case = crossover_cases()[args.case]
        atoms_override = None
        if args.displace is not None:
            atom_idx = int(args.displace[0])
            axis = int(args.displace[1])
            delta = float(args.displace[2])
            atoms_override = _displace_atoms(case.atoms, atom_idx, axis, delta)
        record = execute_single_endpoint(
            case=case,
            arm=args.arm,
            method=args.method,
            device=args.device,
            grid_spec=tuple(args.grid),
            energy_tolerance=args.energy_tolerance,
            density_tolerance=args.density_tolerance,
            max_iterations=args.max_iterations,
            memory_budget_bytes=args.memory_budget_bytes,
            properties=tuple(args.properties),
            atoms_override=atoms_override,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        return 0

    cases = select_cases(args.tier, args.cases)
    if args.plan:
        plan = build_plan_payload(
            cases=cases,
            method=args.method,
            mode=args.mode,
            repeats=args.repeats,
            grid_spec=tuple(args.grid),
            energy_tolerance=args.energy_tolerance,
            density_tolerance=args.density_tolerance,
            max_iterations=args.max_iterations,
            memory_budget_bytes=args.memory_budget_bytes,
            include_fd=not args.skip_fd,
            fd_step=args.fd_step,
            include_direct_reference=not args.skip_direct_reference,
        )
        rendered = json.dumps(plan, indent=2, allow_nan=False) + "\n"
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered)
        else:
            print(rendered, end="")
        return 0

    if args.output is None:
        parser.error("--output is required unless --plan is set")

    payload = run_campaign(
        cases=cases,
        method=args.method,
        mode=args.mode,
        repeats=args.repeats,
        grid_spec=tuple(args.grid),
        energy_tolerance=args.energy_tolerance,
        density_tolerance=args.density_tolerance,
        max_iterations=args.max_iterations,
        memory_budget_bytes=args.memory_budget_bytes,
        include_fd=not args.skip_fd,
        fd_step=args.fd_step,
        include_direct_reference=not args.skip_direct_reference,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "schema": payload["schema"],
                "status": payload["status"],
                "mode": payload["mode"],
                "cases": [entry["summary"] for entry in payload["results"]],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
