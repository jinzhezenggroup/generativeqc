"""Reaction-path qualification for broken-symmetry UKS and composite UCCSD(T)/QZ* (#1827).

Provides two auditable qualification tracks on reproducible molecular reaction paths:

1. **Unrestricted DFT / UKS track**:
   - Evaluates matched RKS and UKS branches along bond-breaking reaction paths
     for semilocal (``pbe``) and global-hybrid (``pbe0``, ``b3lyp``) functionals.
   - Carries the native ``#1826`` stability/root-continuation contract
     (``Calculator.stable_singlepoint`` + ``SpinRootPolicy``) across adjacent
     geometries and records ``#3661`` Davidson RKS internal/external stability
     eigenvalues, ``<S^2>``, symmetry-breaking energy lowering, analytic forces,
     and explicit branch-switch / discontinuity flags.

2. **Composite UCCSD(T)/QZ* track**:
   - Composes the published unrestricted focal-point target::

         UCCSD(T)/QZ* = UCCSD(T)/DZ + [UCCSD/TZ - UCCSD/DZ] + [UMP2/QZ* - UMP2/TZ]

     for **both energies and analytic nuclear forces** where defined.
   - Retains every raw component (UHF references, UMP2/TZ, UMP2/QZ*, UCCSD/DZ,
     UCCSD/TZ, UCCSD(T)/DZ), per-frame atom/AO counts, basis provenance,
     same-Hamiltonian reference checks, optional PySCF component oracles, and
     optional central finite-difference verification of the composite force.

All raw execution outputs are guarded by :func:`benchmarks._retention.raw_output_path`
so raw runs cannot overwrite reviewed evidence under ``benchmarks/results/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from benchmarks._retention import raw_output_path
from benchmarks._support import environment_metadata

SCHEMA = "generativeqc.reaction-path-qualification.v1"
ANGSTROM_TO_BOHR = 1.0 / 0.529177210903
_ATOMIC_NUMBERS = {"H": 1, "He": 2, "Li": 3, "C": 6, "N": 7, "O": 8, "F": 9}


@dataclass(frozen=True)
class ReactionFrame:
    """One ordered geometry along a reaction coordinate (Cartesian Bohr)."""

    label: str
    coordinate_angstrom: float
    atoms: tuple[tuple[str, tuple[float, float, float]], ...]


@dataclass(frozen=True)
class ReactionPathSpec:
    """Reproducible molecular reaction path with explicit physical metadata."""

    name: str
    description: str
    charge: int
    multiplicity: int
    frames: tuple[ReactionFrame, ...]
    fd_atom_index: int
    fd_axis: int
    supports_uks_track: bool = True
    supports_qzstar_track: bool = True


def _diatomic_path(
    name: str,
    description: str,
    elem_a: str,
    elem_b: str,
    distances_angstrom: tuple[float, ...],
    *,
    charge: int = 0,
    multiplicity: int = 1,
    supports_uks_track: bool = True,
    supports_qzstar_track: bool = True,
) -> ReactionPathSpec:
    frames = tuple(
        ReactionFrame(
            label=f"r={d:.2f}A",
            coordinate_angstrom=d,
            atoms=(
                (elem_a, (0.0, 0.0, 0.0)),
                (elem_b, (0.0, 0.0, d * ANGSTROM_TO_BOHR)),
            ),
        )
        for d in distances_angstrom
    )
    return ReactionPathSpec(
        name=name,
        description=description,
        charge=charge,
        multiplicity=multiplicity,
        frames=frames,
        fd_atom_index=1,
        fd_axis=2,
        supports_uks_track=supports_uks_track,
        supports_qzstar_track=supports_qzstar_track,
    )


def _h_exchange_h3_path() -> ReactionPathSpec:
    """Collinear H + H2 -> [H...H...H]‡ -> H2 + H hydrogen-transfer reaction path."""
    # (r_12, r_23) in Angstrom spanning reactant side, symmetric TS, and product side.
    pairs = (
        (0.75, 1.80),
        (0.82, 1.35),
        (0.93, 0.93),
        (1.35, 0.82),
        (1.80, 0.75),
    )
    frames = tuple(
        ReactionFrame(
            label=f"q={r12 - r23:+.2f}A",
            coordinate_angstrom=r12 - r23,
            atoms=(
                ("H", (0.0, 0.0, -r12 * ANGSTROM_TO_BOHR)),
                ("H", (0.0, 0.0, 0.0)),
                ("H", (0.0, 0.0, r23 * ANGSTROM_TO_BOHR)),
            ),
        )
        for r12, r23 in pairs
    )
    return ReactionPathSpec(
        name="h_exchange_h3",
        description="Collinear radical H + H2 hydrogen-transfer barrier (open-shell doublet)",
        charge=0,
        multiplicity=2,
        frames=frames,
        fd_atom_index=2,
        fd_axis=2,
        supports_uks_track=False,
        supports_qzstar_track=True,
    )


def _ch2o_cation_ch_stretch_path() -> ReactionPathSpec:
    """Open-shell doublet CH2O+ asymmetric C-H stretch for multi-atom CUDA QZ* tests."""
    # Base geometry in Angstrom: C at (0,0,-0.53), O at (0,0.02,0.68),
    # H1 stretched along its C-H bond vector, H2 fixed at (-0.93, 0.03, -1.13).
    c_pos = np.array([0.000, 0.000, -0.530], dtype=np.float64)
    o_pos = np.array([0.000, 0.020, 0.680], dtype=np.float64)
    h1_eq = np.array([0.940, -0.015, -1.110], dtype=np.float64)
    h2_pos = np.array([-0.930, 0.030, -1.130], dtype=np.float64)
    bond_vec = h1_eq - c_pos
    bond_unit = bond_vec / float(np.linalg.norm(bond_vec))
    lengths = (1.10, 1.35, 1.70, 2.15)
    frames = []
    for length in lengths:
        h1_pos = c_pos + length * bond_unit
        frames.append(
            ReactionFrame(
                label=f"rCH={length:.2f}A",
                coordinate_angstrom=length,
                atoms=(
                    ("C", tuple(float(v * ANGSTROM_TO_BOHR) for v in c_pos)),
                    ("O", tuple(float(v * ANGSTROM_TO_BOHR) for v in o_pos)),
                    ("H", tuple(float(v * ANGSTROM_TO_BOHR) for v in h1_pos)),
                    ("H", tuple(float(v * ANGSTROM_TO_BOHR) for v in h2_pos)),
                ),
            )
        )
    return ReactionPathSpec(
        name="ch2o_cation_ch_stretch",
        description="Open-shell doublet CH2O+ C-H bond stretch (4 atoms)",
        charge=1,
        multiplicity=2,
        frames=tuple(frames),
        fd_atom_index=2,
        fd_axis=0,
        supports_uks_track=False,
        supports_qzstar_track=True,
    )


def reaction_paths() -> dict[str, ReactionPathSpec]:
    """Return the canonical registry of reproducible reaction paths."""
    paths = (
        _diatomic_path(
            "h2_dissociation",
            "Homolytic H2 bond dissociation (nominal singlet, Coulson-Fischer UKS + QZ*)",
            "H",
            "H",
            (0.74, 1.00, 1.30, 1.60, 2.00, 2.60),
            charge=0,
            multiplicity=1,
            supports_uks_track=True,
            supports_qzstar_track=True,
        ),
        _diatomic_path(
            "hf_dissociation",
            "Polar homolytic HF -> H. + F. bond cleavage (nominal singlet UKS + QZ*)",
            "F",
            "H",
            (0.92, 1.20, 1.50, 1.80, 2.10, 2.40),
            charge=0,
            multiplicity=1,
            supports_uks_track=True,
            supports_qzstar_track=True,
        ),
        _h_exchange_h3_path(),
        _diatomic_path(
            "oh_stretch",
            "Open-shell doublet OH bond stretch (multiplicity=2)",
            "O",
            "H",
            (0.85, 0.97, 1.20, 1.50, 1.90),
            charge=0,
            multiplicity=2,
            supports_uks_track=False,
            supports_qzstar_track=True,
        ),
        _ch2o_cation_ch_stretch_path(),
    )
    return {spec.name: spec for spec in paths}


def _displace_atoms(
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    atom_index: int,
    axis: int,
    delta_bohr: float,
) -> tuple[tuple[str, tuple[float, float, float]], ...]:
    moved = [list(pos) for _, pos in atoms]
    moved[atom_index][axis] += delta_bohr
    return tuple(
        (sym, (float(pos[0]), float(pos[1]), float(pos[2])))
        for (sym, _), pos in zip(atoms, moved, strict=True)
    )


def _effective_star_max_angular(
    name: str,
    max_angular: int | None,
) -> tuple[str, int | None]:
    """Resolve ``*`` truncation cap identically for GenerativeQC and PySCF bases.

    Orbital ``*`` bases (e.g. ``cc-pvqz*``) cap at ``l<=3`` (s/p/d/f) to match
    analytic post-HF force support; auxiliary fitting ``*`` bases (e.g.
    ``cc-pvqz-jkfit*``) cap at ``l<=4`` (s/p/d/f/g) to match CUDA DF derivative
    support.
    """
    lower = name.lower()
    pyscf_name = lower.removesuffix("*")
    if lower.endswith("*") and max_angular is None:
        is_aux = any(tok in pyscf_name for tok in ("jkfit", "rifit", "-fit", "-ri"))
        return pyscf_name, 4 if is_aux else 3
    return pyscf_name, max_angular


def load_basis_spec(
    name: str,
    symbols: tuple[str, ...],
    *,
    representation: str = "spherical",
    max_angular: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Resolve a bundled basis name or load an explicit BasisSet from PySCF.

    When ``name`` ends with ``"*"``, high-angular-momentum shells above the
    native analytic-derivative cap are omitted and recorded explicitly in the
    returned provenance dict: orbital bases (for example ``"cc-pvqz*"``) cap at
    ``max_angular=3`` (s/p/d/f), while auxiliary fitting bases containing
    ``"fit"`` or ``"ri"`` (for example ``"cc-pvqz-jkfit*"``) cap at
    ``max_angular=4`` (s/p/d/f/g). QZ* is never misreported as untruncated QZ.
    """
    bundled = {"sto-3g", "6-31g", "6-31g*", "def2-svp"}
    lower = name.lower()
    if lower in bundled and max_angular is None:
        return lower, {
            "name": lower,
            "source": "bundled",
            "representation": representation,
            "truncated_max_angular": None,
        }

    pyscf_name, effective_max_l = _effective_star_max_angular(lower, max_angular)
    import pyscf
    import pyscf.gto as pyscf_gto
    from generativeqc.basis import BasisProvenance, BasisSet, BasisShell, ElementBasis

    elements = []
    omitted_shells = 0
    observed_max_l = 0
    unique_symbols = tuple(dict.fromkeys(symbols))
    for symbol in unique_symbols:
        shells = []
        for idx, entry in enumerate(pyscf_gto.basis.load(pyscf_name, symbol)):
            angular = int(entry[0])
            if effective_max_l is not None and angular > effective_max_l:
                omitted_shells += 1
                continue
            observed_max_l = max(observed_max_l, angular)
            exponents = tuple(str(row[0]) for row in entry[1:])
            n_contractions = len(entry[1]) - 1
            coefficients = tuple(
                tuple(str(row[1 + col]) for row in entry[1:])
                for col in range(n_contractions)
            )
            shells.append(
                BasisShell(
                    angular_momentum=angular,
                    exponents=exponents,
                    coefficients=coefficients,
                    source_group=idx,
                )
            )
        elements.append(
            ElementBasis(atomic_number=_ATOMIC_NUMBERS[symbol], shells=tuple(shells))
        )
    canonical_name = (
        f"{pyscf_name}-maxl{effective_max_l}"
        if effective_max_l is not None and omitted_shells > 0
        else pyscf_name
    )
    basis = BasisSet(
        name=canonical_name,
        elements=tuple(elements),
        provenance=BasisProvenance(
            source="pyscf",
            version=str(getattr(pyscf, "__version__", "unknown")),
            license="Apache-2.0",
            checksum=hashlib.sha256(
                f"{canonical_name}:{','.join(unique_symbols)}".encode()
            ).hexdigest(),
        ),
        representation=representation,
    )
    return basis, {
        "name": name,
        "canonical_name": canonical_name,
        "source": "pyscf",
        "representation": representation,
        "observed_max_angular": observed_max_l,
        "truncated_max_angular": effective_max_l if omitted_shells > 0 else None,
        "omitted_high_angular_shells": omitted_shells,
    }


def _orbital_ao_count(
    calculator: Any,
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
) -> int:
    """Count orbital basis functions for ``atoms`` under ``calculator``'s representation."""
    from generativeqc import Atom

    atom_objs = tuple(Atom.from_value(atom) for atom in atoms)
    shells = calculator._shells_for_atoms(atom_objs)
    spherical = calculator._representation_name in ("spherical", "real_spherical")
    return sum(
        2 * shell.angular_momentum + 1
        if spherical
        else (shell.angular_momentum + 1) * (shell.angular_momentum + 2) // 2
        for shell in shells
    )


def _pyscf_basis_dict(
    name: str,
    symbols: tuple[str, ...],
    *,
    max_angular: int | None = None,
) -> str | dict[str, list[Any]]:
    """Build a matching PySCF basis definition (honoring QZ* shell truncation)."""
    pyscf_name, effective_max_l = _effective_star_max_angular(name, max_angular)
    if effective_max_l is None:
        return pyscf_name
    import pyscf.gto as pyscf_gto

    out: dict[str, list[Any]] = {}
    for sym in dict.fromkeys(symbols):
        out[sym] = [
            entry
            for entry in pyscf_gto.basis.load(pyscf_name, sym)
            if int(entry[0]) <= effective_max_l
        ]
    return out


@dataclass
class ContinuityAnomaly:
    """Explicitly flagged discontinuity, root switch, or provenance violation."""

    frame_index: int
    frame_label: str
    kind: str
    severity: str
    detail: str
    metric: float | None = None


@dataclass
class PathContinuityReport:
    """Audit result across all ordered frames of one reaction path."""

    path_name: str
    track: str
    frame_count: int
    passed: bool
    max_trapezoid_energy_force_error: float | None
    max_delta_s_squared: float | None
    anomalies: list[ContinuityAnomaly] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path_name": self.path_name,
            "track": self.track,
            "frame_count": self.frame_count,
            "passed": self.passed,
            "max_trapezoid_energy_force_error": self.max_trapezoid_energy_force_error,
            "max_delta_s_squared": self.max_delta_s_squared,
            "anomalies": [asdict(item) for item in self.anomalies],
        }


def audit_reaction_path_continuity(
    path_name: str,
    track: str,
    frames: list[dict[str, Any]],
    *,
    trapezoid_tolerance: float = 5e-2,
    s2_jump_tolerance: float = 0.75,
    reference_match_tolerance: float = 1e-8,
    stability_tolerance: float = -1e-6,
    flag_branch_collapse: bool = True,
) -> PathContinuityReport:
    """Audit ordered reaction-path frames for discontinuities and provenance errors.

    Checks every frame and adjacent pair ``(k, k+1)`` for:
    - non-convergence or missing finite energies/forces;
    - unstable roots (``uks_internal_min_eig < stability_tolerance``);
    - explicit root switches (``root_relation == "switched"``);
    - post-symmetry-breaking collapse back to restricted ``<S^2> == 0``;
    - abrupt ``<S^2>`` jumps exceeding ``s2_jump_tolerance``;
    - trapezoidal energy-vs-force inconsistency
      ``|(E_{k+1} - E_k) + 0.5 * sum((F_k + F_{k+1}) * (R_{k+1} - R_k))|``; and
    - same-Hamiltonian reference mismatches across composite QZ* components.
    """
    anomalies: list[ContinuityAnomaly] = []
    max_trap_err: float | None = None
    max_ds2: float | None = None
    broken_symmetry_seen = False

    for idx, frame in enumerate(frames):
        label = str(frame.get("label", f"frame_{idx}"))
        energy = frame.get("energy")
        if energy is None or not math.isfinite(float(energy)):
            anomalies.append(
                ContinuityAnomaly(
                    idx,
                    label,
                    "nonfinite_energy",
                    "error",
                    "Frame energy is missing or nonfinite",
                )
            )
        if frame.get("converged") is False:
            anomalies.append(
                ContinuityAnomaly(
                    idx,
                    label,
                    "not_converged",
                    "error",
                    "Frame SCF/CC did not converge",
                )
            )
        min_eig = frame.get("uks_internal_min_eig")
        if min_eig is not None and float(min_eig) < stability_tolerance:
            anomalies.append(
                ContinuityAnomaly(
                    idx,
                    label,
                    "unstable_root",
                    "error",
                    f"UKS internal stability eigenvalue is negative ({min_eig:.3e} Ha)",
                    float(min_eig),
                )
            )
        if frame.get("root_relation") == "switched":
            anomalies.append(
                ContinuityAnomaly(
                    idx,
                    label,
                    "root_switch",
                    "warning",
                    "Adjacent-geometry continuation reported an explicit electronic root switch",
                )
            )
        s2 = frame.get("s_squared")
        if s2 is not None:
            s2_val = float(s2)
            if s2_val > 1e-2:
                broken_symmetry_seen = True
            elif flag_branch_collapse and broken_symmetry_seen and s2_val < 1e-4:
                anomalies.append(
                    ContinuityAnomaly(
                        idx,
                        label,
                        "branch_collapse",
                        "error",
                        f"Broken-symmetry UKS collapsed back to restricted <S^2>={s2_val:.3e}",
                        s2_val,
                    )
                )

        ref_checks = frame.get("same_hamiltonian_diffs", {})
        for key, diff in ref_checks.items():
            if diff is not None and abs(float(diff)) > reference_match_tolerance:
                anomalies.append(
                    ContinuityAnomaly(
                        idx,
                        label,
                        "same_hamiltonian_mismatch",
                        "error",
                        f"Composite component reference mismatch {key}={diff:.3e} Ha",
                        float(diff),
                    )
                )

        if idx == 0:
            continue
        prev = frames[idx - 1]
        prev_s2 = prev.get("s_squared")
        if s2 is not None and prev_s2 is not None:
            ds2 = abs(float(s2) - float(prev_s2))
            max_ds2 = ds2 if max_ds2 is None else max(max_ds2, ds2)
            if ds2 > s2_jump_tolerance:
                anomalies.append(
                    ContinuityAnomaly(
                        idx,
                        label,
                        "s_squared_jump",
                        "warning",
                        f"Large <S^2> jump across adjacent frames: |delta <S^2>|={ds2:.4f}",
                        ds2,
                    )
                )

        e0, e1 = prev.get("energy"), energy
        f0, f1 = prev.get("forces"), frame.get("forces")
        r0, r1 = prev.get("coordinates_bohr"), frame.get("coordinates_bohr")
        if all(x is not None for x in (e0, e1, f0, f1, r0, r1)):
            dr = np.asarray(r1, dtype=np.float64) - np.asarray(r0, dtype=np.float64)
            f_avg = 0.5 * (
                np.asarray(f0, dtype=np.float64) + np.asarray(f1, dtype=np.float64)
            )
            # Conservative force satisfies dE = -F . dr, so dE + F_avg . dr ~ 0.
            trap_err = abs((float(e1) - float(e0)) + float(np.sum(f_avg * dr)))
            max_trap_err = (
                trap_err if max_trap_err is None else max(max_trap_err, trap_err)
            )
            if trap_err > trapezoid_tolerance:
                anomalies.append(
                    ContinuityAnomaly(
                        idx,
                        label,
                        "energy_force_discontinuity",
                        "error",
                        f"Trapezoidal energy-force residual {trap_err:.3e} Ha exceeds {trapezoid_tolerance:.3e}",
                        trap_err,
                    )
                )

    has_error = any(item.severity == "error" for item in anomalies)
    return PathContinuityReport(
        path_name=path_name,
        track=track,
        frame_count=len(frames),
        passed=not has_error,
        max_trapezoid_energy_force_error=max_trap_err,
        max_delta_s_squared=max_ds2,
        anomalies=anomalies,
    )


def run_uks_reaction_path(
    spec: ReactionPathSpec,
    *,
    functional: str = "pbe0",
    basis: str = "6-31g",
    grid: tuple[int, int, int] = (24, 12, 24),
    with_fd: bool = False,
    fd_step: float = 1e-4,
    with_pyscf: bool = False,
) -> dict[str, Any]:
    """Qualify RKS vs broken-symmetry UKS along one reaction path on CPU.

    Carries the ``#1826`` stability/root-continuation contract
    (``Calculator.stable_singlepoint``) across adjacent geometries and checks
    ``#3661`` Davidson RKS internal/external stability at every frame.
    """
    from generativeqc import Calculator, GridSpec, KsOptions
    from generativeqc.orbital_stability import StabilityCheckOptions
    from generativeqc.projection import ProjectionRejected
    from generativeqc.spin_roots import SpinRootPolicy

    if functional not in ("pbe", "pbe0", "b3lyp"):
        raise ValueError(f"unsupported reaction-path functional: {functional!r}")

    symbols = tuple(sym for sym, _ in spec.frames[0].atoms)
    resolved_basis, basis_prov = load_basis_spec(basis, symbols)
    grid_spec = GridSpec(*grid)

    calc_rks = Calculator(
        method=f"{functional}-rks",
        basis=resolved_basis,
        device="cpu",
        ks_options=KsOptions(grid=grid_spec),
        energy_tolerance=1e-11,
        density_tolerance=1e-9,
        max_iterations=200,
        initial_guess=None,
    )
    calc_uks = Calculator(
        method=f"{functional}-uks",
        basis=resolved_basis,
        device="cpu",
        ks_options=KsOptions(grid=grid_spec),
        energy_tolerance=1e-11,
        density_tolerance=1e-9,
        max_iterations=200,
        initial_guess=None,
    )
    policy = SpinRootPolicy(recover=True, allow_root_switch=True)
    prev_root = None
    frame_records: list[dict[str, Any]] = []

    try:
        for idx, frame in enumerate(spec.frames):
            t0 = time.perf_counter()
            rks_res = None
            rks_stab = None
            rks_error = None
            try:
                rks_res = calc_rks.singlepoint(
                    frame.atoms,
                    charge=spec.charge,
                    multiplicity=spec.multiplicity,
                    properties=("energy", "forces"),
                )
                rks_stab = calc_rks.check_stability(
                    frame.atoms,
                    charge=spec.charge,
                    multiplicity=spec.multiplicity,
                    options=StabilityCheckOptions(internal=True, external=True),
                )
            except RuntimeError as exc:
                # Restricted RKS can fail to converge at stretched homolytic
                # dissociation; retain the failure honestly without aborting UKS.
                rks_error = str(exc)
            continuation_fallback = None
            uks_root = None
            uks_error = None
            try:
                uks_root = calc_uks.stable_singlepoint(
                    frame.atoms,
                    charge=spec.charge,
                    multiplicity=spec.multiplicity,
                    properties=("energy", "forces"),
                    policy=policy,
                    previous=prev_root,
                )
            except ProjectionRejected as exc:
                # Large geometry steps can exceed the overlap-projection gate;
                # record the fallback explicitly and certify a fresh stable root.
                continuation_fallback = str(exc)
                try:
                    uks_root = calc_uks.stable_singlepoint(
                        frame.atoms,
                        charge=spec.charge,
                        multiplicity=spec.multiplicity,
                        properties=("energy", "forces"),
                        policy=policy,
                        previous=None,
                    )
                except RuntimeError as exc2:
                    uks_error = str(exc2)
            except RuntimeError as exc:
                uks_error = str(exc)
            if uks_root is None:
                frame_records.append(
                    {
                        "index": idx,
                        "label": frame.label,
                        "coordinate_angstrom": frame.coordinate_angstrom,
                        "atom_count": len(frame.atoms),
                        "ao_count": _orbital_ao_count(calc_uks, frame.atoms),
                        "charge": spec.charge,
                        "multiplicity": spec.multiplicity,
                        "basis": basis_prov,
                        "coordinates_bohr": [list(pos) for _, pos in frame.atoms],
                        "converged": False,
                        "uks_error": uks_error,
                        "rks_converged": bool(rks_res.converged)
                        if rks_res is not None
                        else False,
                        "rks_error": rks_error,
                        "rks_energy": float(rks_res.energy)
                        if rks_res is not None
                        else None,
                        "energy": None,
                        "forces": None,
                        "continuation_fallback": continuation_fallback,
                        "wall_seconds": time.perf_counter() - t0,
                    }
                )
                continue
            prev_root = uks_root
            elapsed = time.perf_counter() - t0

            coords = [list(pos) for _, pos in frame.atoms]
            rks_f = (
                np.asarray(rks_res.forces, dtype=np.float64)
                if rks_res is not None and rks_res.forces is not None
                else None
            )
            uks_f = np.asarray(uks_root.forces, dtype=np.float64)
            s2 = float(uks_root.spin_squared)
            de_sym = (
                float(uks_root.energy - rks_res.energy) if rks_res is not None else None
            )
            branch = (
                "broken_symmetry_uks"
                if (s2 > 1e-2 or (de_sym is not None and de_sym < -1e-5))
                else "restricted_closed_shell"
            )
            ao_count = _orbital_ao_count(calc_uks, frame.atoms)
            record: dict[str, Any] = {
                "index": idx,
                "label": frame.label,
                "coordinate_angstrom": frame.coordinate_angstrom,
                "atom_count": len(frame.atoms),
                "ao_count": ao_count,
                "charge": spec.charge,
                "multiplicity": spec.multiplicity,
                "basis": basis_prov,
                "coordinates_bohr": coords,
                "converged": bool(uks_root.result.converged),
                "rks_converged": bool(rks_res.converged)
                if rks_res is not None
                else False,
                "rks_error": rks_error,
                "branch": branch,
                "rks_energy": float(rks_res.energy) if rks_res is not None else None,
                "energy": float(uks_root.energy),
                "symmetry_breaking_lowering": de_sym,
                "s_squared": s2,
                "rks_internal_min_eig": float(rks_stab.internal.lowest_eigenvalue)
                if rks_stab is not None and rks_stab.internal is not None
                else None,
                "rks_external_min_eig": float(rks_stab.external.lowest_eigenvalue)
                if rks_stab is not None and rks_stab.external is not None
                else None,
                "rks_external_stable": bool(rks_stab.external.stable)
                if rks_stab is not None and rks_stab.external is not None
                else None,
                "uks_internal_min_eig": float(uks_root.eigenvalues[0]),
                "uks_initial_status": uks_root.initial_status,
                "uks_recovered": bool(uks_root.recovered),
                "root_relation": uks_root.root_relation,
                "continuation_fallback": continuation_fallback,
                "root_identity": uks_root.identity,
                "rks_forces": rks_f.tolist() if rks_f is not None else None,
                "forces": uks_f.tolist(),
                "force_diff_max_abs": float(np.max(np.abs(uks_f - rks_f)))
                if rks_f is not None
                else None,
                "wall_seconds": elapsed,
            }

            if with_fd and idx in (0, len(spec.frames) - 1):
                plus_atoms = _displace_atoms(
                    frame.atoms, spec.fd_atom_index, spec.fd_axis, fd_step
                )
                minus_atoms = _displace_atoms(
                    frame.atoms, spec.fd_atom_index, spec.fd_axis, -fd_step
                )
                e_plus = calc_uks.stable_singlepoint(
                    plus_atoms,
                    charge=spec.charge,
                    multiplicity=spec.multiplicity,
                    properties=("energy",),
                    policy=policy,
                    previous=uks_root,
                ).energy
                e_minus = calc_uks.stable_singlepoint(
                    minus_atoms,
                    charge=spec.charge,
                    multiplicity=spec.multiplicity,
                    properties=("energy",),
                    policy=policy,
                    previous=uks_root,
                ).energy
                fd_val = -(e_plus - e_minus) / (2.0 * fd_step)
                analytic_val = float(uks_f[spec.fd_atom_index, spec.fd_axis])
                record["fd_force_check"] = {
                    "atom_index": spec.fd_atom_index,
                    "axis": spec.fd_axis,
                    "step_bohr": fd_step,
                    "analytic": analytic_val,
                    "central_fd": fd_val,
                    "abs_error": abs(analytic_val - fd_val),
                }

            if with_pyscf:
                import pyscf
                import pyscf.dft as pyscf_dft
                import pyscf.gto as pyscf_gto

                mol = pyscf_gto.M(
                    atom=[(sym, pos) for sym, pos in frame.atoms],
                    basis=_pyscf_basis_dict(basis, symbols),
                    charge=spec.charge,
                    spin=spec.multiplicity - 1,
                    unit="Bohr",
                    cart=False,
                    verbose=0,
                )
                mf = pyscf_dft.UKS(mol)
                mf.xc = functional
                mf.grids.level = 5
                mf.conv_tol = 1e-12
                mf.kernel()
                # Follow PySCF internal stability into the lowest real UKS root.
                for _ in range(3):
                    mo_new, _, stable, _ = mf.stability(
                        internal=True, external=False, return_status=True
                    )
                    if stable:
                        break
                    dm_new = mf.make_rdm1(mo_new, mf.mo_occ)
                    mf.kernel(dm0=dm_new)
                s2_ref, _ = mf.spin_square()
                record["pyscf_reference"] = {
                    "pyscf_version": str(getattr(pyscf, "__version__", "unknown")),
                    "uks_energy": float(mf.e_tot),
                    "s_squared": float(s2_ref),
                    "energy_diff_grid_note": float(uks_root.energy - mf.e_tot),
                }

            frame_records.append(record)
    finally:
        calc_rks.clear_cache()
        calc_uks.clear_cache()

    continuity = audit_reaction_path_continuity(
        spec.name, f"uks:{functional}", frame_records
    )
    return {
        "track": "uks",
        "path_name": spec.name,
        "description": spec.description,
        "functional": functional,
        "basis": basis_prov,
        "grid": list(grid),
        "frames": frame_records,
        "continuity": continuity.to_dict(),
    }


def _evaluate_qzstar_single_geometry(
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    *,
    charge: int,
    multiplicity: int,
    calculators: dict[str, Any],
    compute_forces: bool,
) -> dict[str, Any]:
    """Evaluate all five unrestricted components of UCCSD(T)/QZ* on one geometry."""
    props = ("energy", "forces") if compute_forces else ("energy",)
    components: dict[str, dict[str, Any]] = {}
    for key in ("uccsd_t_dz", "uccsd_dz", "uccsd_tz", "ump2_tz", "ump2_qz"):
        t0 = time.perf_counter()
        res = calculators[key].singlepoint(
            atoms,
            charge=charge,
            multiplicity=multiplicity,
            properties=props,
        )
        elapsed = time.perf_counter() - t0
        ref_e = (
            float(res.correlation.reference_energy)
            if res.correlation is not None
            else None
        )
        components[key] = {
            "energy": float(res.energy),
            "reference_energy": ref_e,
            "forces": res.forces.tolist() if res.forces is not None else None,
            "converged": bool(res.converged),
            "ao_count": _orbital_ao_count(calculators[key], atoms),
            "executed_backend": res.executed_backend,
            "wall_seconds": elapsed,
        }

    e_comp = (
        components["uccsd_t_dz"]["energy"]
        + (components["uccsd_tz"]["energy"] - components["uccsd_dz"]["energy"])
        + (components["ump2_qz"]["energy"] - components["ump2_tz"]["energy"])
    )
    f_comp = None
    if compute_forces:
        f_comp = (
            np.asarray(components["uccsd_t_dz"]["forces"], dtype=np.float64)
            + (
                np.asarray(components["uccsd_tz"]["forces"], dtype=np.float64)
                - np.asarray(components["uccsd_dz"]["forces"], dtype=np.float64)
            )
            + (
                np.asarray(components["ump2_qz"]["forces"], dtype=np.float64)
                - np.asarray(components["ump2_tz"]["forces"], dtype=np.float64)
            )
        )

    # Same-Hamiltonian provenance checks on shared-basis components.
    dz_ref_diff = None
    if (
        components["uccsd_t_dz"]["reference_energy"] is not None
        and components["uccsd_dz"]["reference_energy"] is not None
    ):
        dz_ref_diff = (
            components["uccsd_t_dz"]["reference_energy"]
            - components["uccsd_dz"]["reference_energy"]
        )
    tz_ref_diff = None
    if (
        components["uccsd_tz"]["reference_energy"] is not None
        and components["ump2_tz"]["reference_energy"] is not None
    ):
        tz_ref_diff = (
            components["uccsd_tz"]["reference_energy"]
            - components["ump2_tz"]["reference_energy"]
        )

    return {
        "energy": float(e_comp),
        "forces": f_comp.tolist() if f_comp is not None else None,
        "converged": all(c["converged"] for c in components.values()),
        "ao_counts": {
            "dz": components["uccsd_t_dz"]["ao_count"],
            "tz": components["uccsd_tz"]["ao_count"],
            "qz": components["ump2_qz"]["ao_count"],
        },
        "same_hamiltonian_diffs": {
            "dz_uhf_ref_diff": dz_ref_diff,
            "tz_uhf_ref_diff": tz_ref_diff,
        },
        "components": components,
    }


def _pyscf_qzstar_reference(
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    *,
    charge: int,
    multiplicity: int,
    bases: tuple[str, str, str],
    aux_bases: tuple[str, str, str] | None,
    representation: str,
) -> dict[str, Any]:
    """Compute independent PySCF component energies for UCCSD(T)/QZ*."""
    import pyscf
    import pyscf.cc as pyscf_cc
    import pyscf.gto as pyscf_gto
    import pyscf.mp as pyscf_mp
    import pyscf.scf as pyscf_scf

    symbols = tuple(sym for sym, _ in atoms)
    cart = representation == "cartesian"
    ref_out: dict[str, float] = {}

    def run_uhf(basis_name: str, aux_name: str | None) -> Any:
        mol = pyscf_gto.M(
            atom=[(sym, pos) for sym, pos in atoms],
            basis=_pyscf_basis_dict(basis_name, symbols),
            charge=charge,
            spin=multiplicity - 1,
            unit="Bohr",
            cart=cart,
            verbose=0,
        )
        mf = pyscf_scf.UHF(mol)
        if aux_name is not None:
            mf = mf.density_fit(auxbasis=_pyscf_basis_dict(aux_name, symbols))
        mf.conv_tol = 1e-13
        mf.kernel()
        return mf

    mf_dz = run_uhf(bases[0], aux_bases[0] if aux_bases else None)
    cc_dz = pyscf_cc.UCCSD(mf_dz)
    cc_dz.conv_tol = 1e-11
    cc_dz.conv_tol_normt = 1e-10
    cc_dz.kernel()
    et_dz = float(cc_dz.ccsd_t())
    ref_out["uhf_dz"] = float(mf_dz.e_tot)
    ref_out["uccsd_dz"] = float(cc_dz.e_tot)
    ref_out["uccsd_t_dz"] = float(cc_dz.e_tot) + et_dz

    mf_tz = run_uhf(bases[1], aux_bases[1] if aux_bases else None)
    mp_tz = pyscf_mp.UMP2(mf_tz)
    mp_tz.kernel()
    cc_tz = pyscf_cc.UCCSD(mf_tz)
    cc_tz.conv_tol = 1e-11
    cc_tz.conv_tol_normt = 1e-10
    cc_tz.kernel()
    ref_out["uhf_tz"] = float(mf_tz.e_tot)
    ref_out["ump2_tz"] = float(mp_tz.e_tot)
    ref_out["uccsd_tz"] = float(cc_tz.e_tot)

    mf_qz = run_uhf(bases[2], aux_bases[2] if aux_bases else None)
    mp_qz = pyscf_mp.UMP2(mf_qz)
    mp_qz.kernel()
    ref_out["uhf_qz"] = float(mf_qz.e_tot)
    ref_out["ump2_qz"] = float(mp_qz.e_tot)

    ref_out["composite_qzstar"] = (
        ref_out["uccsd_t_dz"]
        + (ref_out["uccsd_tz"] - ref_out["uccsd_dz"])
        + (ref_out["ump2_qz"] - ref_out["ump2_tz"])
    )
    return {"pyscf_version": str(getattr(pyscf, "__version__", "unknown")), **ref_out}


def run_qzstar_reaction_path(
    spec: ReactionPathSpec,
    *,
    bases: tuple[str, str, str] = ("cc-pvdz", "cc-pvtz", "cc-pvqz*"),
    aux_bases: tuple[str, str, str] | None = (
        "cc-pvdz-jkfit",
        "cc-pvtz-jkfit",
        "cc-pvqz-jkfit*",
    ),
    device: str = "cuda",
    density_fitting: str | None = None,
    representation: str = "spherical",
    memory_budget_bytes: int = 24 * 1024**3,
    with_forces: bool = True,
    with_fd: bool = False,
    fd_step: float = 1e-4,
    with_pyscf: bool = False,
) -> dict[str, Any]:
    """Qualify composite UCCSD(T)/QZ* energies and analytic forces along a reaction path."""
    from generativeqc import Calculator

    symbols = tuple(sym for sym, _ in spec.frames[0].atoms)
    dz_basis, dz_prov = load_basis_spec(
        bases[0], symbols, representation=representation
    )
    tz_basis, tz_prov = load_basis_spec(
        bases[1], symbols, representation=representation
    )
    qz_basis, qz_prov = load_basis_spec(
        bases[2], symbols, representation=representation
    )

    effective_df = density_fitting
    if effective_df is None:
        effective_df = "full_cuda" if device == "cuda" else "cpu"

    aux_objs: tuple[Any, Any, Any] = (None, None, None)
    aux_provs: tuple[dict[str, Any] | None, ...] = (None, None, None)
    if effective_df != "none":
        if aux_bases is None:
            raise ValueError("aux_bases is required when density_fitting != 'none'")
        a0, ap0 = load_basis_spec(aux_bases[0], symbols, representation=representation)
        a1, ap1 = load_basis_spec(aux_bases[1], symbols, representation=representation)
        a2, ap2 = load_basis_spec(aux_bases[2], symbols, representation=representation)
        aux_objs = (a0, a1, a2)
        aux_provs = (ap0, ap1, ap2)

    def make_calc(method: str, basis_obj: Any, aux_obj: Any) -> Calculator:
        kwargs: dict[str, Any] = {
            "method": method,
            "basis": basis_obj,
            "basis_representation": representation,
            "device": device,
            "density_fitting": effective_df,
            "correlation_memory_budget_bytes": memory_budget_bytes,
            "initial_guess": None,
        }
        if aux_obj is not None:
            kwargs["auxiliary_basis"] = aux_obj
        return Calculator(**kwargs)

    calculators = {
        "uccsd_t_dz": make_calc("uccsd(t)", dz_basis, aux_objs[0]),
        "uccsd_dz": make_calc("uccsd", dz_basis, aux_objs[0]),
        "uccsd_tz": make_calc("uccsd", tz_basis, aux_objs[1]),
        "ump2_tz": make_calc("ump2", tz_basis, aux_objs[1]),
        "ump2_qz": make_calc("ump2", qz_basis, aux_objs[2]),
    }

    frame_records: list[dict[str, Any]] = []
    try:
        for idx, frame in enumerate(spec.frames):
            t0 = time.perf_counter()
            eval_res = _evaluate_qzstar_single_geometry(
                frame.atoms,
                charge=spec.charge,
                multiplicity=spec.multiplicity,
                calculators=calculators,
                compute_forces=with_forces,
            )
            elapsed = time.perf_counter() - t0
            record: dict[str, Any] = {
                "index": idx,
                "label": frame.label,
                "coordinate_angstrom": frame.coordinate_angstrom,
                "atom_count": len(frame.atoms),
                "charge": spec.charge,
                "multiplicity": spec.multiplicity,
                "coordinates_bohr": [list(pos) for _, pos in frame.atoms],
                "wall_seconds": elapsed,
                **eval_res,
            }

            if with_fd and with_forces and idx in (0, len(spec.frames) // 2):
                plus_atoms = _displace_atoms(
                    frame.atoms, spec.fd_atom_index, spec.fd_axis, fd_step
                )
                minus_atoms = _displace_atoms(
                    frame.atoms, spec.fd_atom_index, spec.fd_axis, -fd_step
                )
                e_plus = _evaluate_qzstar_single_geometry(
                    plus_atoms,
                    charge=spec.charge,
                    multiplicity=spec.multiplicity,
                    calculators=calculators,
                    compute_forces=False,
                )["energy"]
                e_minus = _evaluate_qzstar_single_geometry(
                    minus_atoms,
                    charge=spec.charge,
                    multiplicity=spec.multiplicity,
                    calculators=calculators,
                    compute_forces=False,
                )["energy"]
                fd_val = -(e_plus - e_minus) / (2.0 * fd_step)
                analytic_val = float(
                    np.asarray(eval_res["forces"], dtype=np.float64)[
                        spec.fd_atom_index, spec.fd_axis
                    ]
                )
                record["fd_force_check"] = {
                    "atom_index": spec.fd_atom_index,
                    "axis": spec.fd_axis,
                    "step_bohr": fd_step,
                    "analytic": analytic_val,
                    "central_fd": fd_val,
                    "abs_error": abs(analytic_val - fd_val),
                }

            if with_pyscf:
                pyscf_ref = _pyscf_qzstar_reference(
                    frame.atoms,
                    charge=spec.charge,
                    multiplicity=spec.multiplicity,
                    bases=bases,
                    aux_bases=aux_bases if effective_df != "none" else None,
                    representation=representation,
                )
                record["pyscf_reference"] = {
                    **pyscf_ref,
                    "composite_abs_error": abs(
                        eval_res["energy"] - pyscf_ref["composite_qzstar"]
                    ),
                    "component_abs_errors": {
                        key: abs(eval_res["components"][key]["energy"] - pyscf_ref[key])
                        for key in (
                            "uccsd_t_dz",
                            "uccsd_dz",
                            "uccsd_tz",
                            "ump2_tz",
                            "ump2_qz",
                        )
                    },
                }

            frame_records.append(record)
    finally:
        for calc in calculators.values():
            calc.clear_cache()

    continuity = audit_reaction_path_continuity(
        spec.name, "uccsd(t)/qz*", frame_records
    )
    return {
        "track": "uccsd(t)/qz*",
        "path_name": spec.name,
        "description": spec.description,
        "device": device,
        "density_fitting": effective_df,
        "representation": representation,
        "bases": {"dz": dz_prov, "tz": tz_prov, "qz": qz_prov},
        "auxiliary_bases": {
            "dz": aux_provs[0],
            "tz": aux_provs[1],
            "qz": aux_provs[2],
        },
        "frames": frame_records,
        "continuity": continuity.to_dict(),
    }


def build_plan(
    *,
    paths: list[ReactionPathSpec],
    track: str,
    functionals: list[str],
    device: str,
    bases: tuple[str, str, str],
) -> dict[str, Any]:
    """Emit a deterministic dry-run qualification manifest without executing SCF/CC."""
    return {
        "schema": SCHEMA,
        "mode": "plan",
        "track": track,
        "device": device,
        "functionals": functionals,
        "qzstar_bases": list(bases),
        "environment": environment_metadata(),
        "paths": [
            {
                "name": spec.name,
                "description": spec.description,
                "charge": spec.charge,
                "multiplicity": spec.multiplicity,
                "frame_count": len(spec.frames),
                "supports_uks_track": spec.supports_uks_track,
                "supports_qzstar_track": spec.supports_qzstar_track,
            }
            for spec in paths
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Qualify broken-symmetry UKS and composite UCCSD(T)/QZ* reaction paths (#1827)."
    )
    parser.add_argument(
        "--plan", action="store_true", help="Emit dry-run manifest only."
    )
    parser.add_argument(
        "--track",
        choices=("uks", "qzstar", "all"),
        default="all",
        help="Qualification track to execute (default: all).",
    )
    parser.add_argument(
        "--paths",
        nargs="+",
        choices=tuple(reaction_paths().keys()),
        default=None,
        help="Subset of reaction paths to execute.",
    )
    parser.add_argument(
        "--functionals",
        nargs="+",
        choices=("pbe", "pbe0", "b3lyp"),
        default=["pbe", "pbe0", "b3lyp"],
        help="Functionals for the UKS broken-symmetry track.",
    )
    parser.add_argument(
        "--uks-basis", default="6-31g", help="Orbital basis for UKS track."
    )
    parser.add_argument(
        "--uks-grid",
        type=int,
        nargs=3,
        default=(24, 12, 24),
        metavar=("NR", "NP", "NA"),
    )
    parser.add_argument(
        "--qzstar-bases",
        nargs=3,
        default=("cc-pvdz", "cc-pvtz", "cc-pvqz*"),
        metavar=("DZ", "TZ", "QZ"),
    )
    parser.add_argument(
        "--qzstar-aux-bases",
        nargs=3,
        default=("cc-pvdz-jkfit", "cc-pvtz-jkfit", "cc-pvqz-jkfit*"),
        metavar=("AUX_DZ", "AUX_TZ", "AUX_QZ"),
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--density-fitting", default=None)
    parser.add_argument("--memory-budget-bytes", type=int, default=24 * 1024**3)
    parser.add_argument("--with-fd", action="store_true")
    parser.add_argument("--fd-step", type=float, default=1e-4)
    parser.add_argument("--with-pyscf", action="store_true")
    parser.add_argument("--output", type=raw_output_path)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    registry = reaction_paths()
    selected = (
        [registry[name] for name in args.paths]
        if args.paths
        else list(registry.values())
    )
    if args.plan:
        payload = build_plan(
            paths=selected,
            track=args.track,
            functionals=list(args.functionals),
            device=args.device,
            bases=tuple(args.qzstar_bases),
        )
        rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered)
        else:
            print(rendered, end="")
        return 0

    if args.output is None:
        parser.error("--output is required unless --plan is set")

    results: list[dict[str, Any]] = []
    if args.track in ("uks", "all"):
        for spec in selected:
            if not spec.supports_uks_track:
                continue
            for functional in args.functionals:
                results.append(
                    run_uks_reaction_path(
                        spec,
                        functional=functional,
                        basis=args.uks_basis,
                        grid=tuple(args.uks_grid),
                        with_fd=args.with_fd,
                        fd_step=args.fd_step,
                        with_pyscf=args.with_pyscf,
                    )
                )
    if args.track in ("qzstar", "all"):
        for spec in selected:
            if not spec.supports_qzstar_track:
                continue
            results.append(
                run_qzstar_reaction_path(
                    spec,
                    bases=tuple(args.qzstar_bases),
                    aux_bases=(
                        None
                        if args.density_fitting == "none"
                        else tuple(args.qzstar_aux_bases)
                    ),
                    device=args.device,
                    density_fitting=args.density_fitting,
                    memory_budget_bytes=args.memory_budget_bytes,
                    with_fd=args.with_fd,
                    fd_step=args.fd_step,
                    with_pyscf=args.with_pyscf,
                )
            )

    payload = {
        "schema": SCHEMA,
        "status": "passed"
        if all(entry["continuity"]["passed"] for entry in results)
        else "anomalies_detected",
        "environment": environment_metadata(),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "schema": payload["schema"],
                "status": payload["status"],
                "tracks": [
                    {
                        "track": entry["track"],
                        "path_name": entry["path_name"],
                        "passed": entry["continuity"]["passed"],
                        "anomalies": len(entry["continuity"]["anomalies"]),
                    }
                    for entry in results
                ],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
