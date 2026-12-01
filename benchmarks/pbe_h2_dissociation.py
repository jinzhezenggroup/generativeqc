"""Qualify a bounded CPU PBE/STO-3G H2 dissociation path against PySCF."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from generativeqc import Calculator, GridSpec, KsOptions, _native
from generativeqc.spin_roots import SpinRootPolicy, SpinRootUnqualified
from generativeqc_compiler.dft.grid import MolecularGrid

from benchmarks._support import raw_output_path, write_result

if TYPE_CHECKING:
    from generativeqc import Result

ROOT = Path(__file__).resolve().parents[1]
BASIS = "sto-3g"
GRID = GridSpec(radial_points=32, angular_polar=10, angular_azimuth=20)
CONTROL_BOHR = 2.8
BROKEN_BOHR = (3.6, 3.8, 4.0, 4.2)
FD_STEP_BOHR = 1e-4
LIMITS = {
    "energy": 1e-8,
    "force": 2e-7,
    "spin_squared": 1e-6,
    "force_stencil_change": 1e-7,
    "segment_work": 1e-4,
}
PROPERTIES = ("energy", "forces")


def atoms_at(distance: float) -> tuple:
    """Keep atom labels and orientation fixed across the stretch."""
    return (("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, distance)))


def oracle_energy(distance: float, branch: str) -> tuple[float, float, int]:
    """Solve a PySCF determinant on the same quadrature, without native orbitals."""
    from pyscf import dft, gto

    atoms = atoms_at(distance)
    mol = gto.M(atom=atoms, unit="Bohr", basis=BASIS, charge=0, spin=0, verbose=0)
    grid = MolecularGrid(atoms, GRID).explicit()
    mean_field = dft.RKS(mol) if branch == "rks" else dft.UKS(mol)
    mean_field.xc = "PBE"
    mean_field.grids.coords, mean_field.grids.weights = grid.points, grid.weights
    mean_field.small_rho_cutoff = 0.0
    mean_field.conv_tol, mean_field.conv_tol_grad = 1e-13, 1e-10
    # In the two-AO basis these are atom-localized, unit-charge projectors.
    seed = (
        np.array([np.diag([1.0, 0.0]), np.diag([0.0, 1.0])])
        if branch == "broken"
        else None
    )
    mean_field.kernel(dm0=seed)
    if not mean_field.converged:
        raise RuntimeError(f"PySCF {branch} did not converge at {distance} Bohr")
    spin = 0.0 if branch == "rks" else float(mean_field.spin_square()[0])
    return float(mean_field.e_tot), spin, mol.nao


def qualified_component(
    result: Result, spin: float, distance: float, branch: str
) -> dict:
    """Gate native E, force, and spin individually on the intended branch."""
    if (
        not result.converged
        or result.executed_backend != "cpu_reference"
        or result.forces is None
        or result.forces.shape != (2, 3)
    ):
        raise RuntimeError(f"missing converged native CPU E/F: {distance} {branch}")
    energy, oracle_spin, nao = oracle_energy(distance, branch)
    if nao != 2:
        raise RuntimeError(f"unexpected STO-3G H2 AO count: {nao}")
    force_estimates = []
    for step in (FD_STEP_BOHR, FD_STEP_BOHR / 2):
        lower, lower_spin, _ = oracle_energy(distance - step, branch)
        upper, upper_spin, _ = oracle_energy(distance + step, branch)
        if max(abs(lower_spin - oracle_spin), abs(upper_spin - oracle_spin)) > 2e-4:
            raise RuntimeError(
                f"oracle stencil crossed a spin branch: {distance} {branch}"
            )
        force_estimates.append((lower - upper) / (2 * step))
    # Axial symmetry fixes the transverse components, and translation fixes
    # equal/opposite axial forces. Compare the entire native Cartesian array.
    axial = force_estimates[-1]
    forces = np.array([[0.0, 0.0, -axial], [0.0, 0.0, axial]])
    errors = {
        "energy": abs(result.energy - energy),
        "force": float(np.max(np.abs(result.forces - forces))),
        "spin_squared": abs(spin - oracle_spin),
        "force_stencil_change": abs(axial - force_estimates[0]),
    }
    for observable, error in errors.items():
        if not np.isfinite(error) or error > LIMITS[observable]:
            raise RuntimeError(f"{distance} Bohr {branch}: {observable} error {error}")
    return {
        "native": {
            "energy": result.energy,
            "forces": result.forces.tolist(),
            "spin_squared": spin,
        },
        "oracle": {
            "energy": energy,
            "forces": forces.tolist(),
            "spin_squared": oracle_spin,
        },
        "force_stencil_eh_per_bohr": force_estimates,
        "errors": errors,
        "executed_backend": result.executed_backend,
        "native_basis": result.basis_metadata,
    }


def qualify_segment(left: dict, right: dict) -> dict:
    """Reject a branch splice or an anomalous energy/force segment."""
    start, end = left["root"], right["root"]
    if end["previous"] != start["identity"] or end["relation"] not in (
        "same",
        "spin_equivalent",
    ):
        raise RuntimeError("broken branch has an unqualified root transition")
    width = right["distance_bohr"] - left["distance_bohr"]
    if not 0.0 < width <= 0.201:
        raise RuntimeError("broken branch has an invalid frame spacing")
    work_defects = {}
    for branch in ("rks", "uks"):
        before, after = left[branch]["native"], right[branch]["native"]
        change = after["energy"] - before["energy"]
        # dE/dr = -F_z on the moving atom. This finite-spacing check is
        # deliberately looser than the independent pointwise force gate.
        defect = abs(
            change + width / 2 * (before["forces"][1][2] + after["forces"][1][2])
        )
        if not change > 0 or not defect <= LIMITS["segment_work"]:
            raise RuntimeError(
                f"anomalous {branch} dissociation segment: {change=}, {defect=}"
            )
        work_defects[branch] = defect
    return {
        "from_bohr": left["distance_bohr"],
        "to_bohr": right["distance_bohr"],
        "work_defects_eh": work_defects,
    }


def qualify() -> dict:
    """Run the fixed closed-shell control, refusal probe, and broken segment."""
    import pyscf
    from pyscf import dft, lib

    if (pyscf.__version__, dft.libxc.__version__) != ("2.14.0", "7.0.0"):
        raise RuntimeError("this protocol requires PySCF 2.14.0 with Libxc 7.0.0")
    lib.num_threads(1)
    options = {
        "basis": BASIS,
        "device": "cpu",
        "initial_guess": None,
        "ks_options": KsOptions(grid=GRID),
        "max_iterations": 200,
        "energy_tolerance": 1e-12,
        "density_tolerance": 1e-10,
    }
    rks = Calculator("pbe-rks", **options)
    uks = Calculator("pbe-uks", **options)
    policy = SpinRootPolicy(maximum_ao=2)
    frames = []
    previous = None
    refusal = None
    for distance in (CONTROL_BOHR, *BROKEN_BOHR):
        broken = distance != CONTROL_BOHR
        atoms = atoms_at(distance)
        if distance == BROKEN_BOHR[0]:
            # Try the cross-regime continuation once. Rejection is evidence,
            # not a fallback: this geometry starts a separately identified branch.
            if previous is None:
                raise RuntimeError("missing closed-shell continuation seed")
            try:
                uks.stable_singlepoint(
                    atoms, previous=previous, policy=policy, properties=PROPERTIES
                )
            except SpinRootUnqualified as exc:
                refusal = {
                    "from_bohr": CONTROL_BOHR,
                    "to_bohr": distance,
                    "previous": previous.identity,
                    "status": "rejected",
                    "reason": str(exc),
                }
            else:
                raise RuntimeError(
                    "closed-shell seed crossed into the broken branch without refusal"
                )
            previous = None
        restricted = qualified_component(
            rks.singlepoint(atoms, properties=PROPERTIES), 0.0, distance, "rks"
        )
        root = uks.stable_singlepoint(
            atoms, previous=previous, policy=policy, properties=PROPERTIES
        )
        if root.reference.occupied != (1, 1) or root.reference.overlap.shape != (2, 2):
            raise RuntimeError("wrong native spin or AO domain")
        frame = qualified_component(
            root.result, root.spin_squared, distance, "broken" if broken else "unbroken"
        )
        gap = restricted["native"]["energy"] - root.energy
        if broken:
            if not 0.5 < root.spin_squared < 1.0 or not gap > 0.01:
                raise RuntimeError(
                    f"missing lower broken-symmetry solution at {distance} Bohr"
                )
        elif (
            abs(root.spin_squared) > LIMITS["spin_squared"]
            or abs(gap) > LIMITS["energy"]
        ):
            raise RuntimeError("closed-shell control split into different determinants")
        diagnostics = root.diagnostics
        if diagnostics["status"] != "STABLE":
            raise RuntimeError(f"unqualified UKS root at {distance} Bohr")
        if previous is None and root.root_relation != "initial":
            raise RuntimeError(
                f"expected an independently seeded UKS root at {distance} Bohr"
            )
        frames.append(
            {
                "distance_bohr": distance,
                "atoms_bohr": atoms,
                "atom_count": len(atoms),
                "ao_count": 2,
                "charge": 0,
                "multiplicity": 1,
                "branch": "broken" if broken else "closed-shell-control",
                "rks": restricted,
                "uks": frame,
                "rks_minus_uks_eh": gap,
                "root": {
                    "identity": root.identity,
                    "reference": root.reference.identity,
                    "previous": diagnostics["previous"],
                    "relation": root.root_relation,
                    "initial_status": root.initial_status,
                    "stability": diagnostics["status"],
                    "recovered": root.recovered,
                    "root_distance": diagnostics["root_distance"],
                    "lowest_curvature_eh": diagnostics["lowest_curvature"],
                },
            }
        )
        previous = root

    return {
        "schema": "generativeqc.pbe-h2-dissociation/v1",
        "method": "PBE",
        "basis": BASIS,
        "grid": asdict(GRID),
        "root_policy": asdict(policy),
        "limits_atomic_units": LIMITS,
        "pyscf": pyscf.__version__,
        "libxc": dft.libxc.__version__,
        "frames": frames,
        "refused_transition": refusal,
        "segments": [
            qualify_segment(left, right) for left, right in pairwise(frames[1:])
        ],
    }


def main() -> None:
    """Write a receipt only after all pointwise and path gates pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    destination = raw_output_path(parser.parse_args().output)
    receipt = qualify()
    library = Path(_native.load_library(device="cpu")._name)
    with library.open("rb") as stream:
        receipt["native_library_sha256"] = hashlib.file_digest(
            stream, "sha256"
        ).hexdigest()
    receipt["source_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    receipt["runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(write_result(destination, receipt))


if __name__ == "__main__":
    main()
