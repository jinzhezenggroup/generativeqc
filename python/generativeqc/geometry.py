"""Constrained and unconstrained local-minimum geometry optimization.

This module provides internal-coordinate equality constraints (bond distances,
bond angles, and proper dihedrals) over analytic energy/force callbacks and
GenerativeQC :class:`~generativeqc.Calculator` instances without modifying the
underlying electronic-structure method, basis, grid, precision, or analytic
derivative contract.

All internal computations use atomic units (Bohr, Hartree, Hartree/Bohr, and
radians). Constraint constructors accept explicit unit keywords so callers
never pass ambiguous length or angle units.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass

import numpy as np

from ._api_types import Atom
from .constants import ANGSTROM_TO_BOHR

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from .calculator import Calculator

__all__ = [
    "AngleConstraint",
    "ConstraintDiagnostic",
    "DihedralConstraint",
    "DistanceConstraint",
    "GeometryOptimizationResult",
    "InternalConstraint",
    "OptimizationOptions",
    "evaluate_constraints",
    "minimize_geometry",
    "optimize_geometry",
    "project_gradient_to_tangent_space",
]

_MIN_DISTANCE_BOHR = 1e-6


def _require_atom_index(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer atom index")
    return value


def _require_distinct_indices(indices: tuple[int, ...], label: str) -> None:
    if len(set(indices)) != len(indices):
        raise ValueError(f"{label} requires distinct atom indices, got {indices}")


def _require_real_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _wrap_angle_rad(angle: float) -> float:
    """Wrap an angle in radians to the canonical branch (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def _readonly_copy(array: np.ndarray) -> np.ndarray:
    copy = np.array(array, dtype=np.float64, copy=True)
    copy.setflags(write=False)
    return copy


def _max_atomic_norm(vec_3n: np.ndarray) -> float:
    reshaped = vec_3n.reshape(-1, 3)
    norms = np.linalg.norm(reshaped, axis=1)
    value = float(np.max(norms)) if norms.size else 0.0
    if not math.isfinite(value):
        raise ValueError("nonfinite geometry or force vector")
    return value


@dataclass(frozen=True)
class DistanceConstraint:
    """Holonomic bond-distance constraint between two 0-based atom indices.

    Provide at most one of ``target_bohr`` or ``target_angstrom``. If both are
    omitted, the distance is frozen at the initial geometry's value.
    """

    atom_i: int
    atom_j: int
    target_bohr: float | None = None
    target_angstrom: float | None = None

    def __post_init__(self) -> None:
        """Validate atom indices and optional target distance bounds."""
        i = _require_atom_index(self.atom_i, "atom_i")
        j = _require_atom_index(self.atom_j, "atom_j")
        _require_distinct_indices((i, j), "DistanceConstraint")
        if self.target_bohr is not None and self.target_angstrom is not None:
            raise ValueError("specify at most one of target_bohr or target_angstrom")
        if self.target_bohr is not None:
            val = _require_real_finite(self.target_bohr, "target_bohr")
            if val <= _MIN_DISTANCE_BOHR:
                raise ValueError(f"target_bohr must be > {_MIN_DISTANCE_BOHR} Bohr")
            object.__setattr__(self, "target_bohr", val)
        if self.target_angstrom is not None:
            val = _require_real_finite(self.target_angstrom, "target_angstrom")
            if val * ANGSTROM_TO_BOHR <= _MIN_DISTANCE_BOHR:
                raise ValueError(
                    "target_angstrom must correspond to a positive bond distance"
                )
            object.__setattr__(self, "target_angstrom", val)

    @property
    def atoms(self) -> tuple[int, int]:
        """Return the ordered pair of 0-based atom indices ``(atom_i, atom_j)``."""
        return (self.atom_i, self.atom_j)

    @property
    def target_bohr_resolved(self) -> float | None:
        """Return the explicit target distance in Bohr, or ``None`` to freeze at start."""
        if self.target_bohr is not None:
            return self.target_bohr
        if self.target_angstrom is not None:
            return self.target_angstrom * ANGSTROM_TO_BOHR
        return None


@dataclass(frozen=True)
class AngleConstraint:
    """Holonomic bond-angle constraint ``i-j-k`` (vertex ``j``), 0-based indices.

    Provide at most one of ``target_deg`` or ``target_rad``. Angles must lie
    strictly inside ``(0, 180)`` degrees / ``(0, pi)`` radians; near-linear
    targets within ``min_angle_deg`` of ``0`` or ``180`` degrees fail closed.
    If omitted, the angle is frozen at the initial geometry's value.
    """

    atom_i: int
    atom_j: int
    atom_k: int
    target_deg: float | None = None
    target_rad: float | None = None

    def __post_init__(self) -> None:
        """Validate atom indices and optional target angle bounds."""
        i = _require_atom_index(self.atom_i, "atom_i")
        j = _require_atom_index(self.atom_j, "atom_j")
        k = _require_atom_index(self.atom_k, "atom_k")
        _require_distinct_indices((i, j, k), "AngleConstraint")
        if self.target_deg is not None and self.target_rad is not None:
            raise ValueError("specify at most one of target_deg or target_rad")
        if self.target_deg is not None:
            val = _require_real_finite(self.target_deg, "target_deg")
            if not (0.0 < val < 180.0):
                raise ValueError("target_deg must lie strictly in (0, 180)")
            object.__setattr__(self, "target_deg", val)
        if self.target_rad is not None:
            val = _require_real_finite(self.target_rad, "target_rad")
            if not (0.0 < val < math.pi):
                raise ValueError("target_rad must lie strictly in (0, pi)")
            object.__setattr__(self, "target_rad", val)

    @property
    def atoms(self) -> tuple[int, int, int]:
        """Return the ordered 0-based atom indices ``(atom_i, atom_j, atom_k)``."""
        return (self.atom_i, self.atom_j, self.atom_k)

    @property
    def target_rad_resolved(self) -> float | None:
        """Return the explicit target angle in radians, or ``None`` to freeze at start."""
        if self.target_rad is not None:
            return self.target_rad
        if self.target_deg is not None:
            return math.radians(self.target_deg)
        return None


@dataclass(frozen=True)
class DihedralConstraint:
    """Holonomic proper dihedral constraint ``i-j-k-l`` (IUPAC right-hand sign).

    Provide at most one of ``target_deg`` or ``target_rad``. Periodic values
    wrap smoothly across the ``+/-180`` deg (``+/-pi`` rad) branch cut via
    ``atan2(sin(d), cos(d))``. If omitted, the dihedral is frozen at the
    initial geometry's value.
    """

    atom_i: int
    atom_j: int
    atom_k: int
    atom_l: int
    target_deg: float | None = None
    target_rad: float | None = None

    def __post_init__(self) -> None:
        """Validate atom indices and optional target dihedral angle."""
        i = _require_atom_index(self.atom_i, "atom_i")
        j = _require_atom_index(self.atom_j, "atom_j")
        k = _require_atom_index(self.atom_k, "atom_k")
        l_idx = _require_atom_index(self.atom_l, "atom_l")
        _require_distinct_indices((i, j, k, l_idx), "DihedralConstraint")
        if self.target_deg is not None and self.target_rad is not None:
            raise ValueError("specify at most one of target_deg or target_rad")
        if self.target_deg is not None:
            val = _require_real_finite(self.target_deg, "target_deg")
            object.__setattr__(self, "target_deg", val)
        if self.target_rad is not None:
            val = _require_real_finite(self.target_rad, "target_rad")
            object.__setattr__(self, "target_rad", val)

    @property
    def atoms(self) -> tuple[int, int, int, int]:
        """Return the ordered 0-based atom indices ``(atom_i, atom_j, atom_k, atom_l)``."""
        return (self.atom_i, self.atom_j, self.atom_k, self.atom_l)

    @property
    def target_rad_resolved(self) -> float | None:
        """Return the wrapped target dihedral in ``(-pi, pi]`` radians, or ``None``."""
        if self.target_rad is not None:
            return _wrap_angle_rad(self.target_rad)
        if self.target_deg is not None:
            return _wrap_angle_rad(math.radians(self.target_deg))
        return None


InternalConstraint = DistanceConstraint | AngleConstraint | DihedralConstraint


@dataclass(frozen=True)
class OptimizationOptions:
    """Explicit convergence and constraint controls for geometry optimization.

    ``force_tolerance`` bounds the maximum atomic norm of the tangent-space
    projected force ``max_a ||(P_T F)_a||`` in Hartree/Bohr (identical to the
    unconstrained atomic force norm when no constraints are active).
    ``constraint_tolerance`` separately bounds ``max_m |c_m(q)|`` in Bohr for
    distances and radians for angles/dihedrals.
    """

    max_steps: int = 80
    force_tolerance: float = 3e-4
    max_atom_step: float = 0.35
    history: int = 8
    max_backtracks: int = 20
    constraint_tolerance: float = 1e-6
    min_angle_deg: float = 2.0
    rank_tolerance: float = 1e-5
    max_projection_iterations: int = 60

    def __post_init__(self) -> None:
        """Validate positive finite step, convergence, and constraint tolerances."""
        for name in (
            "max_steps",
            "history",
            "max_backtracks",
            "max_projection_iterations",
        ):
            val = getattr(self, name)
            if type(val) is not int or val < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "force_tolerance",
            "max_atom_step",
            "constraint_tolerance",
            "rank_tolerance",
        ):
            val = _require_real_finite(getattr(self, name), name)
            if val <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
            object.__setattr__(self, name, val)
        if self.rank_tolerance >= 1.0:
            raise ValueError("rank_tolerance must be < 1.0")
        angle_deg = _require_real_finite(self.min_angle_deg, "min_angle_deg")
        if not (0.0 < angle_deg < 45.0):
            raise ValueError("min_angle_deg must lie strictly in (0, 45)")
        object.__setattr__(self, "min_angle_deg", angle_deg)

    @property
    def min_angle_sin(self) -> float:
        """Return ``sin(radians(min_angle_deg))`` used for near-linear singularity checks."""
        return math.sin(math.radians(self.min_angle_deg))


@dataclass(frozen=True)
class ConstraintDiagnostic:
    """Evaluated state of one internal-coordinate constraint at termination."""

    kind: str
    atoms: tuple[int, ...]
    unit: str
    target: float
    value: float
    residual: float


@dataclass(frozen=True, eq=False)
class GeometryOptimizationResult:
    """Detached outcome of constrained or unconstrained geometry optimization.

    ``converged`` is ``True`` strictly when both tangent-space stationarity
    (``projected_max_force <= force_tolerance``) and constraint feasibility
    (``max_constraint_residual <= constraint_tolerance``) are simultaneously
    verified at a non-singular, full-rank constraint Jacobian. Non-converged,
    singular, redundant, or infeasible solves always report ``converged=False``
    with an explicit ``status`` and ``detail``.
    """

    converged: bool
    status: str
    detail: str
    has_valid_state: bool
    atoms: tuple[Atom, ...] | None
    coordinates: np.ndarray
    energy: float | None
    forces: np.ndarray | None
    projected_forces: np.ndarray | None
    max_force: float | None
    projected_max_force: float | None
    projected_gradient_norm: float | None
    constraint_residual_norm: float
    max_constraint_residual: float
    constraint_diagnostics: tuple[ConstraintDiagnostic, ...]
    jacobian_min_singular_value: float | None
    steps: int
    evaluations: int


class _ConstraintFailure(Exception):
    """Internal typed failure mapping directly to a fail-closed result status."""

    def __init__(self, status: str, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


@dataclass(frozen=True)
class _ResolvedConstraint:
    kind: str
    atoms: tuple[int, ...]
    unit: str
    target: float


def _constraint_label(kind: str, atoms: tuple[int, ...]) -> str:
    return f"{kind}({','.join(str(a) for a in atoms)})"


def _canonical_key(item: _ResolvedConstraint) -> tuple[object, ...]:
    if item.kind == "distance":
        i, j = item.atoms
        return ("distance", min(i, j), max(i, j))
    if item.kind == "angle":
        i, j, k = item.atoms
        return ("angle", min(i, k), j, max(i, k))
    i, j, k, l_idx = item.atoms
    fwd = (i, j, k, l_idx)
    rev = (l_idx, k, j, i)
    return ("dihedral", min(fwd, rev))


def _eval_single_constraint(
    kind: str,
    atoms: tuple[int, ...],
    coords_n3: np.ndarray,
    min_angle_sin: float,
    *,
    need_grad: bool,
) -> tuple[float, np.ndarray | None]:
    """Evaluate one internal coordinate and optional analytical 3N Jacobian row."""
    natoms = coords_n3.shape[0]
    grad = np.zeros((natoms, 3), dtype=np.float64) if need_grad else None
    label = _constraint_label(kind, atoms)

    if kind == "distance":
        i, j = atoms
        d = coords_n3[i] - coords_n3[j]
        r = float(np.linalg.norm(d))
        if not (r > _MIN_DISTANCE_BOHR) or not math.isfinite(r):
            raise _ConstraintFailure(
                "singular_constraint",
                f"singular constraint geometry: coincident atoms in {label}",
            )
        if grad is not None:
            u = d / r
            grad[i] = u
            grad[j] = -u
        return r, None if grad is None else grad.reshape(-1)

    if kind == "angle":
        i, j, k = atoms
        du = coords_n3[i] - coords_n3[j]
        dv = coords_n3[k] - coords_n3[j]
        ru = float(np.linalg.norm(du))
        rv = float(np.linalg.norm(dv))
        if not (ru > _MIN_DISTANCE_BOHR and rv > _MIN_DISTANCE_BOHR):
            raise _ConstraintFailure(
                "singular_constraint",
                f"singular constraint geometry: coincident atoms in {label}",
            )
        u = du / ru
        v = dv / rv
        cos_t = float(np.clip(np.dot(u, v), -1.0, 1.0))
        sin_t = float(np.linalg.norm(np.cross(u, v)))
        if not (sin_t > min_angle_sin) or not math.isfinite(sin_t):
            raise _ConstraintFailure(
                "singular_constraint",
                f"near-linear angle singularity in {label} (sin(theta)={sin_t:.4e})",
            )
        theta = math.atan2(sin_t, cos_t)
        if grad is not None:
            gi = (cos_t * u - v) / (ru * sin_t)
            gk = (cos_t * v - u) / (rv * sin_t)
            grad[i] = gi
            grad[j] = -(gi + gk)
            grad[k] = gk
        return theta, None if grad is None else grad.reshape(-1)

    if kind == "dihedral":
        i, j, k, l_idx = atoms
        u = coords_n3[i] - coords_n3[j]
        w = coords_n3[k] - coords_n3[j]
        v = coords_n3[l_idx] - coords_n3[k]
        ru = float(np.linalg.norm(u))
        rw = float(np.linalg.norm(w))
        rv = float(np.linalg.norm(v))
        if not (
            ru > _MIN_DISTANCE_BOHR
            and rw > _MIN_DISTANCE_BOHR
            and rv > _MIN_DISTANCE_BOHR
        ):
            raise _ConstraintFailure(
                "singular_constraint",
                f"singular constraint geometry: coincident atoms in {label}",
            )
        m = np.cross(u, w)
        n = np.cross(v, w)
        m2 = float(np.dot(m, m))
        n2 = float(np.dot(n, n))
        sin1 = math.sqrt(m2) / (ru * rw)
        sin2 = math.sqrt(n2) / (rv * rw)
        if (
            not (sin1 > min_angle_sin and sin2 > min_angle_sin)
            or not math.isfinite(sin1)
            or not math.isfinite(sin2)
        ):
            raise _ConstraintFailure(
                "singular_constraint",
                f"near-linear angle singularity inside {label} "
                f"(sin1={sin1:.4e}, sin2={sin2:.4e})",
            )
        phi = math.atan2(rw * float(np.dot(u, n)), float(np.dot(m, n)))
        if grad is not None:
            inv_w2 = 1.0 / (rw * rw)
            gi = (rw / m2) * m
            gl = -(rw / n2) * n
            uw = float(np.dot(u, w)) * inv_w2
            vw = float(np.dot(v, w)) * inv_w2
            gj = (uw - 1.0) * gi + vw * gl
            gk = -uw * gi - (vw + 1.0) * gl
            grad[i] = gi
            grad[j] = gj
            grad[k] = gk
            grad[l_idx] = gl
        return phi, None if grad is None else grad.reshape(-1)

    raise ValueError(f"unsupported constraint kind: {kind!r}")


def _signed_residual(kind: str, value: float, target: float) -> float:
    if kind == "dihedral":
        return _wrap_angle_rad(value - target)
    return value - target


def _resolve_constraints(
    coords_n3: np.ndarray,
    constraints: Sequence[InternalConstraint],
    min_angle_sin: float,
) -> tuple[_ResolvedConstraint, ...]:
    natoms = coords_n3.shape[0]
    resolved: list[_ResolvedConstraint] = []
    for item in constraints:
        if isinstance(item, DistanceConstraint):
            kind, atoms, unit = "distance", item.atoms, "bohr"
            target = item.target_bohr_resolved
        elif isinstance(item, AngleConstraint):
            kind, atoms, unit = "angle", item.atoms, "rad"
            target = item.target_rad_resolved
        elif isinstance(item, DihedralConstraint):
            kind, atoms, unit = "dihedral", item.atoms, "rad"
            target = item.target_rad_resolved
        else:
            raise TypeError(
                "constraints must contain DistanceConstraint, AngleConstraint, "
                f"or DihedralConstraint instances, got {type(item).__name__}"
            )
        for idx in atoms:
            if not (0 <= idx < natoms):
                raise ValueError(
                    f"constraint atom index {idx} out of range for {natoms} atoms"
                )
        if (
            kind == "angle"
            and target is not None
            and not (math.sin(target) > min_angle_sin)
        ):
            raise _ConstraintFailure(
                "singular_constraint",
                f"near-linear angle singularity: target {math.degrees(target):.4f} deg "
                f"in {_constraint_label(kind, atoms)} is too close to 0 or 180 deg",
            )
        q0, _ = _eval_single_constraint(
            kind, atoms, coords_n3, min_angle_sin, need_grad=False
        )
        resolved_target = (
            (_wrap_angle_rad(q0) if kind == "dihedral" else q0)
            if target is None
            else target
        )
        resolved.append(_ResolvedConstraint(kind, atoms, unit, resolved_target))

    # Reject canonical duplicate (redundant) or contradictory (infeasible) targets.
    seen: dict[tuple[object, ...], _ResolvedConstraint] = {}
    for entry in resolved:
        key = _canonical_key(entry)
        prev = seen.get(key)
        if prev is not None:
            diff = abs(_signed_residual(entry.kind, entry.target, prev.target))
            label = _constraint_label(entry.kind, entry.atoms)
            if diff > 1e-10:
                raise _ConstraintFailure(
                    "infeasible_constraints",
                    f"incompatible constraints: contradictory targets for {label}",
                )
            raise _ConstraintFailure(
                "redundant_constraints",
                f"redundant constraints: duplicate constraint {label}",
            )
        seen[key] = entry

    # Explicit triangle inequality check for fully constrained distance triples.
    dist_map: dict[tuple[int, int], float] = {}
    for entry in resolved:
        if entry.kind == "distance":
            a, b = entry.atoms
            dist_map[(min(a, b), max(a, b))] = entry.target
    dist_pairs = list(dist_map.keys())
    for idx_a, (a1, a2) in enumerate(dist_pairs):
        for b1, b2 in dist_pairs[idx_a + 1 :]:
            shared = {a1, a2}.intersection((b1, b2))
            if len(shared) != 1:
                continue
            remaining = {a1, a2, b1, b2} - shared
            if len(remaining) != 2:
                continue
            u_atom, v_atom = remaining
            key3: tuple[int, int] = (
                (u_atom, v_atom) if u_atom < v_atom else (v_atom, u_atom)
            )
            if key3 not in dist_map:
                continue
            d1, d2, d3 = sorted(
                (dist_map[(a1, a2)], dist_map[(b1, b2)], dist_map[key3])
            )
            if d1 + d2 < d3 - 1e-12:
                raise _ConstraintFailure(
                    "infeasible_constraints",
                    "infeasible constraints: distance targets violate the "
                    f"triangle inequality ({d1:.6g} + {d2:.6g} < {d3:.6g} Bohr)",
                )
            if d1 + d2 <= d3 + 1e-9:
                raise _ConstraintFailure(
                    "infeasible_constraints",
                    "infeasible constraints: distance targets form a degenerate "
                    "collinear triangle",
                )

    return tuple(resolved)


@dataclass(frozen=True)
class _ConstraintEvaluation:
    values: np.ndarray
    residuals: np.ndarray
    residual_norm: float
    max_residual: float
    jacobian: np.ndarray  # (K, 3N)
    row_norms: np.ndarray  # (K,)
    u_svd: np.ndarray  # (K, K)
    s_svd: np.ndarray  # (K,)
    vt_svd: np.ndarray  # (K, 3N), orthonormal rows spanning row(J)
    min_singular_value: float


def _evaluate_constraint_state(
    resolved: tuple[_ResolvedConstraint, ...],
    coords_n3: np.ndarray,
    min_angle_sin: float,
    rank_tolerance: float,
) -> _ConstraintEvaluation:
    k = len(resolved)
    n_cart = coords_n3.size
    values = np.empty(k, dtype=np.float64)
    residuals = np.empty(k, dtype=np.float64)
    jacobian = np.empty((k, n_cart), dtype=np.float64)
    for m, item in enumerate(resolved):
        val, row = _eval_single_constraint(
            item.kind, item.atoms, coords_n3, min_angle_sin, need_grad=True
        )
        assert row is not None
        if not np.isfinite(row).all():
            raise _ConstraintFailure(
                "singular_constraint",
                f"nonfinite constraint Jacobian in {_constraint_label(item.kind, item.atoms)}",
            )
        values[m] = val
        residuals[m] = _signed_residual(item.kind, val, item.target)
        jacobian[m] = row

    row_norms = np.linalg.norm(jacobian, axis=1)
    if np.any(row_norms <= 1e-8) or not np.isfinite(row_norms).all():
        raise _ConstraintFailure(
            "singular_constraint",
            "singular constraint Jacobian: zero gradient row",
        )
    j_hat = jacobian / row_norms[:, None]
    u_svd, s_svd, vt_svd = np.linalg.svd(j_hat, full_matrices=False)
    min_sv = float(s_svd[-1]) if s_svd.size else 1.0
    if k > n_cart or not (min_sv >= rank_tolerance):
        raise _ConstraintFailure(
            "redundant_constraints",
            "redundant constraints: rank-deficient constraint Jacobian "
            f"(min singular value {min_sv:.3e} < {rank_tolerance:.3e})",
        )
    return _ConstraintEvaluation(
        values=values,
        residuals=residuals,
        residual_norm=float(np.linalg.norm(residuals)),
        max_residual=float(np.max(np.abs(residuals))) if k else 0.0,
        jacobian=jacobian,
        row_norms=row_norms,
        u_svd=u_svd,
        s_svd=s_svd,
        vt_svd=vt_svd,
        min_singular_value=min_sv,
    )


def _project_tangent(state: _ConstraintEvaluation, vec_3n: np.ndarray) -> np.ndarray:
    """Apply exact orthogonal projector P_T = I - V V^T with two-pass MGS."""
    out = np.array(vec_3n, dtype=np.float64, copy=True)
    vt = state.vt_svd
    for _ in range(2):
        out -= vt.T @ (vt @ out)
    return out


def _newton_projection_step(state: _ConstraintEvaluation) -> np.ndarray:
    """Minimum-norm Gauss-Newton step solving J dx = -c via SVD of J_hat."""
    rhs = -state.residuals / state.row_norms
    # J_hat = U diag(S) V^T => dx = V diag(1/S) U^T rhs
    coeffs = (state.u_svd.T @ rhs) / state.s_svd
    return state.vt_svd.T @ coeffs


def _eval_residuals_only(
    resolved: tuple[_ResolvedConstraint, ...],
    coords_n3: np.ndarray,
    min_angle_sin: float,
) -> tuple[float, float]:
    res2 = 0.0
    max_res = 0.0
    for item in resolved:
        val, _ = _eval_single_constraint(
            item.kind, item.atoms, coords_n3, min_angle_sin, need_grad=False
        )
        res = _signed_residual(item.kind, val, item.target)
        res2 += res * res
        max_res = max(max_res, abs(res))
    return math.sqrt(res2), max_res


def _project_onto_manifold(
    resolved: tuple[_ResolvedConstraint, ...],
    coords_n3: np.ndarray,
    options: OptimizationOptions,
) -> tuple[np.ndarray, _ConstraintEvaluation]:
    """Damped Newton-Raphson / SHAKE-RATTLE projection onto c(x) = 0."""
    x = np.array(coords_n3, dtype=np.float64, copy=True)
    tight_tol = min(1e-10, 0.01 * options.constraint_tolerance)
    min_sin = options.min_angle_sin
    max_proj_atom_step = 0.5

    state = _evaluate_constraint_state(resolved, x, min_sin, options.rank_tolerance)
    for _ in range(options.max_projection_iterations):
        if state.max_residual <= tight_tol:
            return x, state
        dx = _newton_projection_step(state)
        disp_norm = _max_atomic_norm(dx)
        if not (disp_norm > 0.0) or not math.isfinite(disp_norm):
            if state.max_residual <= options.constraint_tolerance:
                return x, state
            raise _ConstraintFailure(
                "infeasible_constraints",
                f"infeasible constraints: zero projection step with residual {state.max_residual:.3e}",
            )
        if disp_norm > max_proj_atom_step:
            dx = dx * (max_proj_atom_step / disp_norm)

        dx_n3 = dx.reshape(-1, 3)
        alpha = 1.0
        accepted = False
        last_err: str | None = None
        for _bt in range(16):
            cand = x + alpha * dx_n3
            try:
                cand_norm, cand_max = _eval_residuals_only(resolved, cand, min_sin)
            except _ConstraintFailure as exc:
                last_err = exc.detail
                alpha *= 0.5
                continue
            if (
                cand_max <= tight_tol
                or cand_norm < (1.0 - 1e-4 * alpha) * state.residual_norm
            ):
                x = cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            if state.max_residual <= options.constraint_tolerance:
                return x, state
            detail = (
                f"infeasible constraints: manifold projection blocked ({last_err})"
                if last_err is not None
                else f"infeasible constraints: manifold projection stalled at residual {state.max_residual:.3e}"
            )
            raise _ConstraintFailure("infeasible_constraints", detail)
        state = _evaluate_constraint_state(resolved, x, min_sin, options.rank_tolerance)

    if state.max_residual <= options.constraint_tolerance:
        return x, state
    raise _ConstraintFailure(
        "infeasible_constraints",
        "infeasible constraints: manifold projection failed to converge "
        f"(max residual {state.max_residual:.3e} > {options.constraint_tolerance:.3e})",
    )


def _diagnostics_from_state(
    resolved: tuple[_ResolvedConstraint, ...],
    state: _ConstraintEvaluation | None,
) -> tuple[ConstraintDiagnostic, ...]:
    if not resolved or state is None:
        return ()
    return tuple(
        ConstraintDiagnostic(
            kind=item.kind,
            atoms=item.atoms,
            unit=item.unit,
            target=item.target,
            value=float(state.values[idx]),
            residual=float(state.residuals[idx]),
        )
        for idx, item in enumerate(resolved)
    )


def _validate_coordinates(
    coordinates: np.ndarray | Sequence[Sequence[float]],
) -> np.ndarray:
    arr = np.asarray(coordinates, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 1:
        raise ValueError("coordinates must have shape (natoms, 3) with natoms >= 1")
    if not np.isfinite(arr).all():
        raise ValueError("coordinates must contain finite Bohr values")
    return np.array(arr, dtype=np.float64, copy=True)


def evaluate_constraints(
    coordinates: np.ndarray | Sequence[Sequence[float]],
    constraints: Sequence[InternalConstraint],
    *,
    min_angle_deg: float = 2.0,
    rank_tolerance: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Evaluate internal-coordinate constraints and their analytical Jacobian.

    Returns ``(values, targets, residuals, jacobian, min_singular_value)`` where
    ``jacobian`` has shape ``(K, 3*natoms)`` in atomic units (Bohr / rad) and
    ``min_singular_value`` is the smallest singular value of the row-normalized
    Jacobian. Raises :class:`ValueError` on singular or rank-deficient states.
    """
    coords = _validate_coordinates(coordinates)
    opts = OptimizationOptions(
        min_angle_deg=min_angle_deg, rank_tolerance=rank_tolerance
    )
    items = tuple(constraints)
    if not items:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty((0, coords.size), dtype=np.float64),
            1.0,
        )
    try:
        resolved = _resolve_constraints(coords, items, opts.min_angle_sin)
        state = _evaluate_constraint_state(
            resolved, coords, opts.min_angle_sin, opts.rank_tolerance
        )
    except _ConstraintFailure as exc:
        raise ValueError(exc.detail) from None
    targets = np.array([item.target for item in resolved], dtype=np.float64)
    return (
        state.values.copy(),
        targets,
        state.residuals.copy(),
        state.jacobian.copy(),
        state.min_singular_value,
    )


def project_gradient_to_tangent_space(
    gradient: np.ndarray | Sequence[Sequence[float]],
    jacobian: np.ndarray,
    *,
    rank_tolerance: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Project a Cartesian gradient onto ``ker(J)`` using SVD of row-normalized ``J``.

    Returns ``(projected_gradient, multipliers, min_singular_value)`` satisfying
    ``gradient == projected_gradient + J.T @ multipliers`` and ``J @ projected_gradient == 0``.
    """
    tol = _require_real_finite(rank_tolerance, "rank_tolerance")
    if not (0.0 < tol < 1.0):
        raise ValueError("rank_tolerance must be finite and strictly in (0, 1)")
    g_arr = np.asarray(gradient, dtype=np.float64)
    original_shape = g_arr.shape
    g_flat = g_arr.reshape(-1)
    if not np.isfinite(g_flat).all():
        raise ValueError("gradient must be finite")
    j_arr = np.asarray(jacobian, dtype=np.float64)
    if j_arr.ndim != 2 or j_arr.shape[1] != g_flat.size:
        raise ValueError("jacobian must have shape (K, gradient.size)")
    if j_arr.shape[0] == 0:
        return g_arr.copy(), np.empty(0, dtype=np.float64), 1.0
    if not np.isfinite(j_arr).all():
        raise ValueError("jacobian must be finite")
    row_norms = np.linalg.norm(j_arr, axis=1)
    if np.any(row_norms <= 1e-8):
        raise ValueError("singular constraint Jacobian row")
    j_hat = j_arr / row_norms[:, None]
    u_svd, s_svd, vt_svd = np.linalg.svd(j_hat, full_matrices=False)
    min_sv = float(s_svd[-1])
    if j_arr.shape[0] > g_flat.size or min_sv < tol:
        raise ValueError(
            f"rank-deficient constraint Jacobian (min singular value {min_sv:.3e} < {tol:.3e})"
        )
    proj = g_flat.copy()
    for _ in range(2):
        proj -= vt_svd.T @ (vt_svd @ proj)
    # J^T lambda = P_N g = V (V^T g) => D lambda = U diag(1/S) V^T g
    multipliers = (u_svd @ ((vt_svd @ g_flat) / s_svd)) / row_norms
    return proj.reshape(original_shape), multipliers, min_sv


def minimize_geometry(
    coordinates: np.ndarray | Sequence[Sequence[float]],
    evaluator: Callable[[np.ndarray], tuple[float, np.ndarray]],
    *,
    constraints: Sequence[InternalConstraint] = (),
    options: OptimizationOptions | None = None,
) -> GeometryOptimizationResult:
    """Minimize energy over Bohr coordinates with optional holonomic constraints.

    Parameters
    ----------
    coordinates:
        Initial Cartesian coordinates of shape ``(natoms, 3)`` in Bohr.
    evaluator:
        Callable receiving an ``(natoms, 3)`` Bohr float64 array and returning
        ``(energy_hartree, forces_hartree_per_bohr)``.
    constraints:
        Optional sequence of :class:`DistanceConstraint`,
        :class:`AngleConstraint`, and :class:`DihedralConstraint`.
    options:
        Optional :class:`OptimizationOptions`.

    Returns
    -------
    GeometryOptimizationResult
        Detached read-only optimization outcome with separate tangent-space
        gradient and constraint residual metrics.
    """
    if not callable(evaluator):
        raise TypeError("evaluator must be callable")
    opts = OptimizationOptions() if options is None else options
    if not isinstance(opts, OptimizationOptions):
        raise TypeError("options must be an OptimizationOptions instance")
    coords0 = _validate_coordinates(coordinates)
    natoms = coords0.shape[0]
    n_cart = coords0.size
    constraint_tuple = tuple(constraints)

    def _fail_without_state(status: str, detail: str) -> GeometryOptimizationResult:
        return GeometryOptimizationResult(
            converged=False,
            status=status,
            detail=detail,
            has_valid_state=False,
            atoms=None,
            coordinates=_readonly_copy(coords0),
            energy=None,
            forces=None,
            projected_forces=None,
            max_force=None,
            projected_max_force=None,
            projected_gradient_norm=None,
            constraint_residual_norm=math.nan if constraint_tuple else 0.0,
            max_constraint_residual=math.nan if constraint_tuple else 0.0,
            constraint_diagnostics=(),
            jacobian_min_singular_value=None,
            steps=0,
            evaluations=0,
        )

    resolved: tuple[_ResolvedConstraint, ...] = ()
    state: _ConstraintEvaluation | None = None
    x = coords0.copy()
    if constraint_tuple:
        try:
            resolved = _resolve_constraints(x, constraint_tuple, opts.min_angle_sin)
            x, state = _project_onto_manifold(resolved, x, opts)
        except _ConstraintFailure as exc:
            return _fail_without_state(exc.status, exc.detail)

    evaluations = 0

    def _checked_eval(pos_n3: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal evaluations
        energy_raw, forces_raw = evaluator(pos_n3.copy())
        evaluations += 1
        energy = float(energy_raw)
        forces = np.asarray(forces_raw, dtype=np.float64)
        if (
            not math.isfinite(energy)
            or forces.shape != (natoms, 3)
            or not np.isfinite(forces).all()
        ):
            raise ValueError(
                "geometry evaluator returned nonfinite energy or invalid force array"
            )
        return energy, forces.copy()

    def _make_result(
        *,
        converged: bool,
        status: str,
        detail: str,
        pos_n3: np.ndarray,
        energy: float,
        forces_n3: np.ndarray,
        c_state: _ConstraintEvaluation | None,
        steps: int,
    ) -> GeometryOptimizationResult:
        g_raw = -forces_n3.reshape(-1)
        g_t = g_raw.copy() if c_state is None else _project_tangent(c_state, g_raw)
        f_t = (-g_t).reshape(natoms, 3)
        return GeometryOptimizationResult(
            converged=converged,
            status=status,
            detail=detail,
            has_valid_state=True,
            atoms=None,
            coordinates=_readonly_copy(pos_n3),
            energy=energy,
            forces=_readonly_copy(forces_n3),
            projected_forces=_readonly_copy(f_t),
            max_force=_max_atomic_norm(forces_n3.reshape(-1)),
            projected_max_force=_max_atomic_norm(g_t),
            projected_gradient_norm=float(np.linalg.norm(g_t)),
            constraint_residual_norm=0.0 if c_state is None else c_state.residual_norm,
            max_constraint_residual=0.0 if c_state is None else c_state.max_residual,
            constraint_diagnostics=_diagnostics_from_state(resolved, c_state),
            jacobian_min_singular_value=(
                None if c_state is None else c_state.min_singular_value
            ),
            steps=steps,
            evaluations=evaluations,
        )

    try:
        current_energy, current_forces = _checked_eval(x)
    except Exception as exc:  # noqa: BLE001
        return GeometryOptimizationResult(
            converged=False,
            status="evaluation_failed",
            detail=f"{type(exc).__name__}: {exc}",
            has_valid_state=False,
            atoms=None,
            coordinates=_readonly_copy(x),
            energy=None,
            forces=None,
            projected_forces=None,
            max_force=None,
            projected_max_force=None,
            projected_gradient_norm=None,
            constraint_residual_norm=0.0 if state is None else state.residual_norm,
            max_constraint_residual=0.0 if state is None else state.max_residual,
            constraint_diagnostics=_diagnostics_from_state(resolved, state),
            jacobian_min_singular_value=(
                None if state is None else state.min_singular_value
            ),
            steps=0,
            evaluations=evaluations,
        )

    # Riemannian / Cartesian L-BFGS history entries: (s, y, inv_sy).
    history: list[tuple[np.ndarray, np.ndarray, float]] = []

    for step in range(opts.max_steps + 1):
        g_raw = -current_forces.reshape(-1)
        g_t = g_raw.copy() if state is None else _project_tangent(state, g_raw)
        proj_fmax = _max_atomic_norm(g_t)
        max_res = 0.0 if state is None else state.max_residual

        if proj_fmax <= opts.force_tolerance and max_res <= opts.constraint_tolerance:
            return _make_result(
                converged=True,
                status="converged",
                detail="converged",
                pos_n3=x,
                energy=current_energy,
                forces_n3=current_forces,
                c_state=state,
                steps=step,
            )

        if step == opts.max_steps:
            return _make_result(
                converged=False,
                status="max_steps_exceeded",
                detail=(
                    f"exhausted max_steps={opts.max_steps} without convergence "
                    f"(projected_max_force={proj_fmax:.3e}, max_constraint_residual={max_res:.3e})"
                ),
                pos_n3=x,
                energy=current_energy,
                forces_n3=current_forces,
                c_state=state,
                steps=step,
            )

        # Two-loop L-BFGS in the current tangent space.
        direction = g_t.copy()
        alphas = [0.0] * len(history)
        for idx in range(len(history) - 1, -1, -1):
            s_vec, y_vec, inv_sy = history[idx]
            a_val = inv_sy * float(np.dot(s_vec, direction))
            alphas[idx] = a_val
            direction -= a_val * y_vec
        if history:
            _, last_y, last_inv_sy = history[-1]
            yy = float(np.dot(last_y, last_y))
            if yy > 0.0:
                gamma = (1.0 / last_inv_sy) / yy
                direction *= min(1e4, max(1e-5, gamma))
        for idx, (s_vec, y_vec, inv_sy) in enumerate(history):
            b_val = inv_sy * float(np.dot(y_vec, direction))
            direction += s_vec * (alphas[idx] - b_val)
        direction = -direction
        if state is not None:
            direction = _project_tangent(state, direction)

        slope = float(np.dot(g_t, direction))
        gt2 = float(np.dot(g_t, g_t))
        if not math.isfinite(slope) or slope >= -1e-14 * gt2:
            history.clear()
            direction = -g_t
            slope = -gt2

        dir_norm = _max_atomic_norm(direction)
        if not (dir_norm > 0.0):
            return _make_result(
                converged=False,
                status="line_search_failed",
                detail="zero tangent descent direction",
                pos_n3=x,
                energy=current_energy,
                forces_n3=current_forces,
                c_state=state,
                steps=step,
            )
        if dir_norm > opts.max_atom_step:
            cap = opts.max_atom_step / dir_norm
            direction = direction * cap
            slope *= cap

        dir_n3 = direction.reshape(natoms, 3)
        scale = 1.0
        found = False
        had_eval = False
        last_retract_failure: _ConstraintFailure | None = None
        trial = x
        trial_state: _ConstraintEvaluation | None = None
        accepted_energy = current_energy
        accepted_forces = current_forces

        for _attempt in range(opts.max_backtracks):
            trial = x + scale * dir_n3
            if resolved:
                try:
                    trial, trial_state = _project_onto_manifold(resolved, trial, opts)
                except _ConstraintFailure as exc:
                    last_retract_failure = exc
                    scale *= 0.5
                    continue
                if _max_atomic_norm((trial - x).reshape(-1)) > (
                    opts.max_atom_step + 1e-12
                ):
                    scale *= 0.5
                    continue
            else:
                trial_state = None

            try:
                cand_energy, cand_forces = _checked_eval(trial)
            except Exception as exc:  # noqa: BLE001
                return _make_result(
                    converged=False,
                    status="evaluation_failed",
                    detail=f"{type(exc).__name__}: {exc}",
                    pos_n3=x,
                    energy=current_energy,
                    forces_n3=current_forces,
                    c_state=state,
                    steps=step,
                )
            had_eval = True

            cand_g = -cand_forces.reshape(-1)
            cand_gt = (
                cand_g if trial_state is None else _project_tangent(trial_state, cand_g)
            )
            cand_proj_fmax = _max_atomic_norm(cand_gt)
            cand_max_res = 0.0 if trial_state is None else trial_state.max_residual

            armijo_ok = cand_energy <= current_energy + 1e-4 * scale * slope
            grid_noise_converged = (
                cand_proj_fmax <= opts.force_tolerance
                and cand_max_res <= opts.constraint_tolerance
                and cand_energy <= current_energy + 1e-7
            )
            if armijo_ok or grid_noise_converged:
                accepted_energy = cand_energy
                accepted_forces = cand_forces
                found = True
                break

            denom = 2.0 * (cand_energy - current_energy - scale * slope)
            if denom > 0.0 and math.isfinite(denom):
                quad = (-slope * scale * scale) / denom
                scale = min(0.5 * scale, max(0.1 * scale, quad))
            else:
                scale *= 0.5

        if not found:
            if not had_eval and last_retract_failure is not None:
                return _make_result(
                    converged=False,
                    status=last_retract_failure.status,
                    detail=last_retract_failure.detail,
                    pos_n3=x,
                    energy=current_energy,
                    forces_n3=current_forces,
                    c_state=state,
                    steps=step,
                )
            return _make_result(
                converged=False,
                status="line_search_failed",
                detail="Armijo backtracking line search failed",
                pos_n3=x,
                energy=current_energy,
                forces_n3=current_forces,
                c_state=state,
                steps=step,
            )

        # Transport L-BFGS curvature history into the new tangent space.
        if trial_state is not None:
            transported: list[tuple[np.ndarray, np.ndarray, float]] = []
            for s_vec, y_vec, _ in history:
                ts = _project_tangent(trial_state, s_vec)
                ty = _project_tangent(trial_state, y_vec)
                sy = float(np.dot(ts, ty))
                ss = float(np.dot(ts, ts))
                yy = float(np.dot(ty, ty))
                if math.isfinite(sy) and sy > 1e-10 * math.sqrt(ss * yy) and yy > 0.0:
                    transported.append((ts, ty, 1.0 / sy))
            history = transported

        raw_s = (trial - x).reshape(n_cart)
        new_g = -accepted_forces.reshape(n_cart)
        if trial_state is not None:
            s_new = _project_tangent(trial_state, raw_s)
            y_new = _project_tangent(trial_state, new_g) - _project_tangent(
                trial_state, g_t
            )
        else:
            s_new = raw_s
            y_new = new_g - g_t

        sy = float(np.dot(s_new, y_new))
        ss = float(np.dot(s_new, s_new))
        yy = float(np.dot(y_new, y_new))
        if math.isfinite(sy) and sy > 1e-10 * math.sqrt(ss * yy) and yy > 0.0:
            if len(history) == opts.history:
                history.pop(0)
            history.append((s_new, y_new, 1.0 / sy))
        else:
            history.clear()

        x = trial
        current_energy = accepted_energy
        current_forces = accepted_forces
        state = trial_state

    raise RuntimeError("unreachable geometry optimization loop exit")


def optimize_geometry(
    calculator: Calculator,
    atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
    *,
    constraints: Sequence[InternalConstraint] = (),
    options: OptimizationOptions | None = None,
    charge: int = 0,
    multiplicity: int = 1,
) -> GeometryOptimizationResult:
    """Optimize a molecular geometry with an existing :class:`Calculator`.

    Every trial and accepted geometry invokes ``calculator.singlepoint`` with
    ``properties=("energy", "forces")`` at the exact requested ``charge`` and
    ``multiplicity`` without altering the calculator's method, basis, grid,
    precision, or analytic force contract.
    """
    if type(charge) is not int:
        raise TypeError("charge must be an integer")
    if type(multiplicity) is not int or multiplicity < 1:
        raise ValueError("multiplicity must be a positive integer")
    normalized_atoms = tuple(Atom.from_value(item) for item in atoms)
    if not normalized_atoms:
        raise ValueError("atoms must contain at least one atom")

    atomic_numbers = tuple(atom.atomic_number for atom in normalized_atoms)
    coords0 = np.array([atom.position for atom in normalized_atoms], dtype=np.float64)

    def _evaluate(coords_n3: np.ndarray) -> tuple[float, np.ndarray]:
        current_atoms = tuple(
            Atom(z, (float(row[0]), float(row[1]), float(row[2])))
            for z, row in zip(atomic_numbers, coords_n3, strict=True)
        )
        sp = calculator.singlepoint(
            current_atoms,
            charge=charge,
            multiplicity=multiplicity,
            properties=("energy", "forces"),
        )
        if sp.forces is None:
            raise RuntimeError("calculator.singlepoint did not return analytic forces")
        return float(sp.energy), np.asarray(sp.forces, dtype=np.float64)

    raw = minimize_geometry(
        coords0,
        _evaluate,
        constraints=constraints,
        options=options,
    )
    final_atoms = tuple(
        Atom(z, (float(row[0]), float(row[1]), float(row[2])))
        for z, row in zip(atomic_numbers, raw.coordinates, strict=True)
    )
    return GeometryOptimizationResult(
        converged=raw.converged,
        status=raw.status,
        detail=raw.detail,
        has_valid_state=raw.has_valid_state,
        atoms=final_atoms,
        coordinates=raw.coordinates,
        energy=raw.energy,
        forces=raw.forces,
        projected_forces=raw.projected_forces,
        max_force=raw.max_force,
        projected_max_force=raw.projected_max_force,
        projected_gradient_norm=raw.projected_gradient_norm,
        constraint_residual_norm=raw.constraint_residual_norm,
        max_constraint_residual=raw.max_constraint_residual,
        constraint_diagnostics=raw.constraint_diagnostics,
        jacobian_min_singular_value=raw.jacobian_min_singular_value,
        steps=raw.steps,
        evaluations=raw.evaluations,
    )
