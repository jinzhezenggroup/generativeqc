"""Optional full Davidson SCF orbital-Hessian stability analysis.

Alongside the lightweight closed-shell HOMO->LUMO frontier heuristic, this
module exposes opt-in Seeger-Pople / preconditioned block-Davidson orbital
Hessian stability checks backed by the native C++ solver in
``src/solver/orbital_stability.cpp`` (``generativeqc_orbital_stability_davidson_v1``).

Supported channels:

- Closed-shell ``RHF`` / ``RKS``:

  - internal (singlet, ``RHF->RHF`` / ``RKS->RKS``): real symmetry-breaking or
    aufbau-saddle instabilities within the restricted manifold;
  - external (triplet, ``RHF->UHF`` / ``RKS->UKS``): real spin-symmetry-breaking
    instabilities relevant to bond breaking, diradicals, and transition states.

- Open-shell ``UHF`` / ``UKS``:

  - internal (``UHF->UHF`` / ``UKS->UKS``): real orbital-Hessian instabilities
    within the unrestricted manifold.

All operators use the canonical Seeger-Pople ``A + B`` real orbital-Hessian
normalization in Hartree (matching ``src/solver/orbital_stability.hpp``):

- RHF/RKS internal: ``(eps_a - eps_i) x_ia + (C_occ^T [2 J[Delta] - c_x K[Delta] + f_xc(Delta, Delta)] C_vir)_ia``
- RHF/RKS external: ``(eps_a - eps_i) x_ia + (C_occ^T [-c_x K[Delta] + f_xc(Delta, -Delta)] C_vir)_ia``
- UHF/UKS internal: ``(eps^s_a - eps^s_i) x^s_ia + (C^s_occ^T [J[Delta^a + Delta^b] - c_x K[Delta^s] + f_xc^s(Delta^a, Delta^b)] C^s_vir)_ia``

where ``Delta = C_occ x C_vir^T + C_vir x^T C_occ^T``.
"""

from __future__ import annotations

import ctypes as ct
import math
import time
import typing
from contextlib import ExitStack
from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np
from generativeqc_compiler.common.arrays import immutable
from generativeqc_compiler.dft import NativeAO
from generativeqc_compiler.dft.features import density_features
from generativeqc_compiler.xc.spec import UnsupportedXC

from . import _native
from ._dft_gradient import StationaryKsState
from ._generated_methods import METHOD_CONSTANTS
from .basis import BasisSet
from .checkpoint import _descriptor as _warm_descriptor
from .checkpoint import _pointer as _warm_pointer
from .elements import checked_integer
from .fock import FockBuildSpec, FockPlan, FockTerm
from .ks import compile_ks_execution_plan
from .overlap import cross_overlap
from .response_xc import FixedDensityXCDerivativeKernel

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from ._api_types import Atom

__all__ = [
    "StabilityChannelResult",
    "StabilityCheckOptions",
    "StabilityReport",
    "evaluate_batch_orbital_stability",
    "normalize_stability_check",
    "solve_orbital_stability_davidson",
]

_STATUS_NAMES = {
    _native.ORBITAL_STABILITY_CERTIFIED_STABLE: "certified_stable",
    _native.ORBITAL_STABILITY_UNSTABLE: "unstable",
    _native.ORBITAL_STABILITY_INCONCLUSIVE_SUBSPACE_LIMIT: "inconclusive_subspace_limit",
}


@dataclass(frozen=True)
class StabilityCheckOptions:
    """Configuration for optional full Davidson SCF orbital-Hessian stability checks.

    Defaults mirror ``generativeqc::scf::UhfStabilityOptions`` in
    ``src/solver/orbital_stability.hpp``: exact full-space diagonalization when
    ``dimension <= min(complete_space_limit, max_subspace_directions)``, and
    preconditioned block Davidson with inverse-diagonal dense seeding plus
    orthogonal-complement confirmation probing for larger rotation spaces.
    """

    internal: bool = True
    external: bool = False
    max_subspace_directions: int = 96
    complete_space_limit: int = 60
    unit_seed_count: int = 4
    dense_seed_count: int = 4
    complement_probe_iterations: int = 8
    tracked_roots: int = 3
    max_davidson_iterations: int = 100
    instability_threshold: float = 1.0e-5
    davidson_residual_tolerance: float = 1.0e-7
    tile_points: int = 256
    screening_tolerance: float = 0.0
    device_budget_bytes: int = 128 << 20

    def __post_init__(self) -> None:
        """Validate channel switches, integer bounds, and finite tolerances."""
        for name in ("internal", "external"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a bool")
        if not self.internal and not self.external:
            raise ValueError(
                "StabilityCheckOptions requires at least one of internal=True or external=True"
            )
        for name, low, high in (
            ("max_subspace_directions", 1, 2**64 - 1),
            ("complete_space_limit", 0, 2**64 - 1),
            ("unit_seed_count", 1, 2**64 - 1),
            ("dense_seed_count", 0, 2**64 - 1),
            ("complement_probe_iterations", 0, 2**64 - 1),
            ("tracked_roots", 1, 2**64 - 1),
            ("max_davidson_iterations", 0, 2**64 - 1),
            # Downstream KS grid kernels require built-in int in 1..2**31-1.
            ("tile_points", 1, 2**31 - 1),
            ("device_budget_bytes", 1, 2**64 - 1),
        ):
            normalized = checked_integer(getattr(self, name), name, low=low, high=high)
            object.__setattr__(self, name, int(normalized))
        for name in ("instability_threshold", "davidson_residual_tolerance"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if (
            isinstance(self.screening_tolerance, bool)
            or not isinstance(self.screening_tolerance, (int, float))
            or not math.isfinite(self.screening_tolerance)
            or self.screening_tolerance < 0.0
        ):
            raise ValueError("screening_tolerance must be finite and nonnegative")


def normalize_stability_check(
    value: bool | str | StabilityCheckOptions | None,
) -> StabilityCheckOptions | None:
    """Normalize the public ``stability_check`` switch to ``StabilityCheckOptions | None``.

    Accepted forms:

    - ``None``, ``False``, ``"none"``, ``"off"``: disabled (default behavior).
    - ``True``, ``"internal"``: check internal real orbital stability
      (``RKS->RKS`` / ``RHF->RHF`` / ``UKS->UKS`` / ``UHF->UHF``).
    - ``"external"``: check closed-shell external spin-symmetry-breaking
      stability (``RKS->UKS`` / ``RHF->UHF``).
    - ``"both"``, ``"full"``: check both internal and external stability.
    - ``StabilityCheckOptions(...)``: explicit solver/channel configuration.
    """
    if value is None or value is False:
        return None
    if value is True:
        return StabilityCheckOptions(internal=True, external=False)
    if isinstance(value, StabilityCheckOptions):
        return value
    if isinstance(value, str):
        key = value.strip().lower()
        if key in {"none", "off", "false"}:
            return None
        if key == "internal":
            return StabilityCheckOptions(internal=True, external=False)
        if key == "external":
            return StabilityCheckOptions(internal=False, external=True)
        if key in {"both", "full", "internal+external"}:
            return StabilityCheckOptions(internal=True, external=True)
        raise ValueError(
            f"unknown stability_check mode {value!r}; expected one of "
            "'none', 'internal', 'external', 'both', 'full', bool, or StabilityCheckOptions"
        )
    raise TypeError("stability_check must be None, bool, str, or StabilityCheckOptions")


@dataclass(frozen=True, eq=False)
class StabilityChannelResult:
    """Outcome of one native Davidson orbital-Hessian stability channel."""

    channel: str
    transition: str
    status: str
    lowest_eigenvalue: float
    residual_norm: float
    total_rotation_dim: int
    searched_subspace_dim: int
    hessian_actions: int
    full_space_certified: bool
    lowest_eigenvector: np.ndarray | None = None
    solver: str = "native_davidson"

    @property
    def stable(self) -> bool:
        """True only when the entire rotation space is certified stable."""
        return self.status == "certified_stable"

    @property
    def unstable(self) -> bool:
        """True when an instability mode strictly below ``-instability_threshold`` was found."""
        return self.status == "unstable"

    def to_dict(self, *, include_eigenvector: bool = False) -> dict[str, typing.Any]:
        """Serialize scalar diagnostics (and optionally the lowest eigenvector)."""
        payload: dict[str, typing.Any] = {
            "channel": self.channel,
            "transition": self.transition,
            "status": self.status,
            "stable": self.stable,
            "unstable": self.unstable,
            "lowest_eigenvalue": self.lowest_eigenvalue,
            "residual_norm": self.residual_norm,
            "total_rotation_dim": self.total_rotation_dim,
            "searched_subspace_dim": self.searched_subspace_dim,
            "hessian_actions": self.hessian_actions,
            "full_space_certified": self.full_space_certified,
            "solver": self.solver,
        }
        if include_eigenvector:
            payload["lowest_eigenvector"] = (
                None
                if self.lowest_eigenvector is None
                else self.lowest_eigenvector.tolist()
            )
        return payload


@dataclass(frozen=True, eq=False)
class StabilityReport:
    """Combined internal and/or external SCF orbital-Hessian stability report."""

    method: str
    reference_kind: str
    internal: StabilityChannelResult | None
    external: StabilityChannelResult | None
    elapsed_seconds: float

    @property
    def is_internally_stable(self) -> bool | None:
        """Whether the internal channel was certified stable (None if not checked)."""
        return None if self.internal is None else self.internal.stable

    @property
    def is_externally_stable(self) -> bool | None:
        """Whether the external channel was certified stable (None if not checked)."""
        return None if self.external is None else self.external.stable

    @property
    def has_instability(self) -> bool:
        """True if any checked channel detected a negative orbital-Hessian eigenvalue."""
        return any(
            channel is not None and channel.unstable
            for channel in (self.internal, self.external)
        )

    @property
    def all_certified_stable(self) -> bool:
        """True if every checked channel was certified stable across the full space."""
        checked = [ch for ch in (self.internal, self.external) if ch is not None]
        return bool(checked) and all(ch.stable for ch in checked)

    def to_dict(self, *, include_eigenvectors: bool = False) -> dict[str, typing.Any]:
        """Serialize the complete stability report to a plain JSON-safe dictionary."""
        return {
            "method": self.method,
            "reference_kind": self.reference_kind,
            "internal": (
                None
                if self.internal is None
                else self.internal.to_dict(include_eigenvector=include_eigenvectors)
            ),
            "external": (
                None
                if self.external is None
                else self.external.to_dict(include_eigenvector=include_eigenvectors)
            ),
            "has_instability": self.has_instability,
            "all_certified_stable": self.all_certified_stable,
            "elapsed_seconds": self.elapsed_seconds,
        }


def solve_orbital_stability_davidson(
    diagonal: np.ndarray,
    action: Callable[[np.ndarray], np.ndarray],
    *,
    channel: str,
    transition: str,
    options: StabilityCheckOptions | None = None,
    library: typing.Any = None,
) -> StabilityChannelResult:
    """Invoke the native C++ Davidson orbital-stability solver over a real Hessian action."""
    opts = StabilityCheckOptions() if options is None else options
    raw_diag = np.asarray(diagonal)
    if np.iscomplexobj(raw_diag):
        raise ValueError("orbital stability diagonal must be a finite 1D FP64 vector")
    diag = np.ascontiguousarray(raw_diag, dtype=np.float64)
    if diag.ndim != 1 or not np.isfinite(diag).all():
        raise ValueError("orbital stability diagonal must be a finite 1D FP64 vector")
    dimension = int(diag.shape[0])

    lib = _native.bind_orbital_stability_library(library)
    if lib is None:
        raise NotImplementedError(
            "loaded native library lacks generativeqc_orbital_stability_davidson_v1; "
            "rebuild libgenerativeqc to enable native Davidson SCF stability checks"
        )

    c_options = _native.OrbitalStabilityOptions(
        struct_size=ct.sizeof(_native.OrbitalStabilityOptions),
        abi_version=_native.ABI_VERSION,
        flags=_native.ORBITAL_STABILITY_EXPLICIT_ZERO_COUNTS,
        reserved=0,
        max_subspace_directions=opts.max_subspace_directions,
        complete_space_limit=opts.complete_space_limit,
        unit_seed_count=opts.unit_seed_count,
        dense_seed_count=opts.dense_seed_count,
        complement_probe_iterations=opts.complement_probe_iterations,
        tracked_roots=opts.tracked_roots,
        max_davidson_iterations=opts.max_davidson_iterations,
        instability_threshold=float(opts.instability_threshold),
        davidson_residual_tolerance=float(opts.davidson_residual_tolerance),
    )
    c_result = _native.OrbitalStabilityResult(
        struct_size=ct.sizeof(_native.OrbitalStabilityResult),
        abi_version=_native.ABI_VERSION,
    )

    failures: list[BaseException] = []

    def invoke(
        _user_data: typing.Any, source: typing.Any, dest: typing.Any, count: int
    ) -> int:
        try:
            # Copy native input so callbacks never hold views into temporary C++ memory.
            vec = np.ctypeslib.as_array(source, shape=(count,)).copy()
            vec.flags.writeable = False
            raw_out = np.asarray(action(vec))
            if raw_out.shape != (count,) or np.iscomplexobj(raw_out):
                raise ValueError(
                    "orbital stability Hessian action returned invalid output"
                )
            out = np.asarray(raw_out, dtype=np.float64)
            if not np.isfinite(out).all():
                raise ValueError(
                    "orbital stability Hessian action returned invalid output"
                )
            np.ctypeslib.as_array(dest, shape=(count,))[:] = out
            return _native.STATUS_SUCCESS
        except BaseException as error:  # noqa: BLE001 - ctypes callbacks must not unwind into C++
            failures.append(error)
            return _native.STATUS_INTERNAL_ERROR

    callback = (
        _native.ResponseAction(invoke) if dimension > 0 else _native.ResponseAction(0)
    )
    eigenvector_buf = np.zeros(dimension, dtype=np.float64) if dimension > 0 else None
    diag_ptr = (
        diag.ctypes.data_as(ct.POINTER(ct.c_double))
        if dimension > 0
        else ct.POINTER(ct.c_double)()
    )
    evec_ptr = (
        eigenvector_buf.ctypes.data_as(ct.POINTER(ct.c_double))
        if eigenvector_buf is not None
        else ct.POINTER(ct.c_double)()
    )

    status = lib.generativeqc_orbital_stability_davidson_v1(
        dimension,
        diag_ptr,
        callback,
        None,
        ct.byref(c_options),
        ct.byref(c_result),
        evec_ptr,
    )
    if failures:
        raise failures[0]
    _native.check(lib, status)

    status_name = _STATUS_NAMES.get(c_result.status)
    if status_name is None:
        raise RuntimeError(
            f"unknown native orbital stability status: {c_result.status}"
        )
    lowest_vec = (
        immutable(eigenvector_buf)
        if eigenvector_buf is not None and c_result.searched_subspace_dim > 0
        else None
    )
    return StabilityChannelResult(
        channel=channel,
        transition=transition,
        status=status_name,
        lowest_eigenvalue=float(c_result.lowest_eigenvalue),
        residual_norm=float(c_result.residual_norm),
        total_rotation_dim=int(c_result.total_rotation_dim),
        searched_subspace_dim=int(c_result.searched_subspace_dim),
        hessian_actions=int(c_result.hessian_actions),
        full_space_certified=bool(c_result.full_space_certified),
        lowest_eigenvector=lowest_vec,
        solver="native_davidson",
    )


_INTERIOR_RHO_MIN = 1.0e-12
_INTERIOR_RHO_MAX = 1.0e12
_INTERIOR_SPIN_FRACTION_MIN = 1.0e-10
_INTERIOR_REDUCED_GRADIENT_MAX = 1.0e6
_B88_LIKE_COMPONENTS = frozenset({"GGA_X_B88", "GGA_X_ITYH", "GGA_X_PW91"})


class _StabilityXCKernel(FixedDensityXCDerivativeKernel):
    """Polarized XC response kernel masking far-tail quadrature points outside interior-v1.

    Molecular quadrature grids (such as Treutler radial meshes) always contain
    far-tail points with exponentially small densities ``0 < rho < 1e-12`` or
    large reduced gradients where the XC response contribution is negligible
    but the strict interior-v1 symbolic validator raises ``UnsupportedXC``.
    Filtering each tile to the active interior domain preserves exact
    second-order XC response for both ``RKS->RKS`` (singlet) and ``RKS->UKS``
    (triplet) stability channels across LDA, GGA, and global hybrids on both
    CPU and CUDA snapshots.
    """

    def _response_tile(
        self,
        jets: typing.Any,
        density: typing.Any,
        direction: typing.Any,
        weights: typing.Any,
    ) -> typing.Any:
        ingredients = (
            ("rho", "gradient") if "sigma" in self.spec.ingredients else ("rho",)
        )
        features = density_features(jets, density, ingredients=ingredients)
        rho = features["rho"]
        ra = rho[0]
        rb = rho[1]
        total = ra + rb
        mask = (
            (ra > 0.0)
            & (rb > 0.0)
            & (total >= _INTERIOR_RHO_MIN)
            & (total <= _INTERIOR_RHO_MAX)
        )
        # Guard division by zero via np.where.
        safe_total = np.where(mask, total, 1.0)
        mask &= np.minimum(ra, rb) / safe_total >= _INTERIOR_SPIN_FRACTION_MIN
        if "sigma" in self.spec.ingredients:
            grad = features["gradient"]
            aa = np.einsum("pi,pi->p", grad[0], grad[0])
            bb = np.einsum("pi,pi->p", grad[1], grad[1])
            safe_ra = np.where(mask, ra, 1.0)
            safe_rb = np.where(mask, rb, 1.0)
            # Keep a small safety margin below 1e6 so roundoff cannot trigger interior-v1 checks.
            limit = 0.999 * _INTERIOR_REDUCED_GRADIENT_MAX
            mask &= (aa >= 0.0) & (bb >= 0.0)
            mask &= np.sqrt(np.maximum(aa, 0.0)) / (safe_ra ** (4.0 / 3.0)) <= limit
            mask &= np.sqrt(np.maximum(bb, 0.0)) / (safe_rb ** (4.0 / 3.0)) <= limit
            components = {name for name, coeff in self.spec.components if coeff}
            if components & _B88_LIKE_COMPONENTS:
                mask &= (aa > 0.0) & (bb > 0.0)
            if "GGA_C_P86" in components:
                ab = np.einsum("pi,pi->p", grad[0], grad[1])
                mask &= (aa + 2.0 * ab + bb) > 0.0
        if not np.any(mask):
            return np.zeros((2, self.basis.nao, self.basis.nao), dtype=np.float64)
        if np.all(mask):
            return super()._response_tile(jets, density, direction, weights)
        return super()._response_tile(
            jets[:, mask, :], density, direction, weights[mask]
        )


def _symmetric_canonical_orbitals(
    fock: np.ndarray,
    overlap: np.ndarray,
    *,
    overlap_threshold: float = 1.0e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve ``F C = S C diag(eps)`` via canonical orthogonalization without SciPy."""
    sym_s = 0.5 * (overlap + overlap.T)
    sym_f = 0.5 * (fock + fock.T)
    s_vals, s_vecs = np.linalg.eigh(sym_s)
    keep = s_vals > overlap_threshold
    if not np.any(keep):
        raise ValueError("AO overlap matrix has no eigenvalues above threshold")
    x_orth = s_vecs[:, keep] / np.sqrt(s_vals[keep])[None, :]
    f_orth = x_orth.T @ sym_f @ x_orth
    f_orth = 0.5 * (f_orth + f_orth.T)
    eps, c_orth = np.linalg.eigh(f_orth)
    coeff = x_orth @ c_orth
    return immutable(coeff), immutable(eps)


def _read_hf_batch_density(
    batch: typing.Any, nbf: int, *, unrestricted: bool
) -> np.ndarray:
    """Read the converged AO density from a live single-system HF PreparedBatch."""
    state = _warm_descriptor()
    _native.check(
        batch._library,
        batch._library.generativeqc_batch_get_hf_warm_state(
            batch._batch, 0, ct.byref(state)
        ),
    )
    expected = (2 if unrestricted else 1) * nbf * nbf
    if not state.present or state.density_count != expected:
        raise RuntimeError(
            "converged HF batch did not retain a matching density snapshot for stability check"
        )
    shape = (2, nbf, nbf) if unrestricted else (nbf, nbf)
    density = np.empty(shape, dtype=np.float64)
    coordinates = np.empty(state.coordinate_count, dtype=np.float64)
    state.density = _warm_pointer(density)
    state.coordinates = _warm_pointer(coordinates)
    _native.check(
        batch._library,
        batch._library.generativeqc_batch_get_hf_warm_state(
            batch._batch, 0, ct.byref(state)
        ),
    )
    return immutable(density)


def _fock_approximation_and_aux(
    calculator: typing.Any,
    atoms: tuple[Atom, ...],
    charge: int,
    multiplicity: int,
    owners: ExitStack,
) -> tuple[str, NativeAO | None]:
    """Match the calculator's exact vs density-fitted J/K approximation."""
    if calculator._density_fitting_mode == _native.DENSITY_FITTING_NONE:
        return "exact", None
    if calculator._auxiliary_basis is None:
        raise NotImplementedError(
            "density-fitted orbital stability check requires an explicit auxiliary basis"
        )
    aux_shells = calculator._shells_for_atoms(atoms, calculator._auxiliary_basis)
    aux_representation = (
        calculator._auxiliary_basis.representation
        if isinstance(calculator._auxiliary_basis, BasisSet)
        else calculator._representation_name
    )
    aux_basis = owners.enter_context(
        NativeAO(
            atoms,
            basis=aux_shells,
            representation=aux_representation,
            charge=charge,
            multiplicity=multiplicity,
        )
    )
    return "density_fitted", aux_basis


def _extract_ks_stability_terms(
    calculator: typing.Any,
) -> tuple[typing.Any, float]:
    """Validate and extract semilocal polarized XC spec + exact-exchange fraction."""
    plan = compile_ks_execution_plan(calculator.ks_options.method_ir)
    if plan.nonlocal_correlation is not None:
        raise NotImplementedError(
            "Davidson orbital stability does not yet support nonlocal VV10/rVV10 correlation"
        )
    if any(term.operator != "full-range" for term in plan.exchange):
        raise NotImplementedError(
            "Davidson orbital stability currently supports semilocal and full-range global hybrid KS functionals"
        )
    semilocal = plan.semilocal.functional
    if "tau" in semilocal.ingredients:
        raise NotImplementedError(
            "Davidson orbital stability currently supports LDA and GGA/global-hybrid functionals (meta-GGA tau response is not validated)"
        )
    exact_exchange = float(sum(term.coefficient for term in plan.exchange))
    polarized_spec = replace(
        semilocal,
        spin="polarized",
        exact_exchange=Fraction(0),
        range_omega=Fraction(0),
        long_range_exchange=Fraction(0),
    )
    return polarized_spec, exact_exchange


def _build_jk_evaluators(
    basis: NativeAO,
    aux_basis: NativeAO | None,
    approximation: str,
    *,
    spin: str,
    exact_exchange: float,
    device: str,
    device_id: int,
    options: StabilityCheckOptions,
    owners: ExitStack,
    need_coulomb: bool,
    metric_relative_threshold: float = 1.0e-10,
) -> tuple[FockPlan | None, np.ndarray | None, FockPlan | None, np.ndarray | None]:
    """Prepare exact or DF FockPlan instances for internal (J+K) and external (K-only) actions."""
    # Prefer the calculator's configured device; fall back to CPU if a schedule is CPU-only.
    plan_kwargs: dict[str, typing.Any] = {
        "auxiliary": aux_basis,
        "device": device,
        "device_id": device_id,
        "screening_tolerance": options.screening_tolerance,
        "metric_relative_threshold": metric_relative_threshold,
        "device_budget_bytes": options.device_budget_bytes,
    }
    nbf = basis.nao
    zero_density = (
        np.zeros((2, nbf, nbf), dtype=np.float64)
        if spin == "unrestricted"
        else np.zeros((nbf, nbf), dtype=np.float64)
    )

    jk_plan = None
    jk_hcore = None
    if need_coulomb or exact_exchange != 0.0:
        # For restricted FockPlan, F(D_tot) = Hcore + J[D_tot] - (c_x / 2) K[D_tot].
        # For unrestricted FockPlan, F^s(D^a, D^b) = Hcore + J[D^a + D^b] - c_x K[D^s].
        k_coeff = -exact_exchange if spin == "unrestricted" else -0.5 * exact_exchange
        jk_spec = FockBuildSpec(
            spin=spin,
            derivative_order=0,
            coulomb=FockTerm(
                present=need_coulomb,
                coefficient=1.0 if need_coulomb else 0.0,
                operator="full_range",
                approximation=approximation,
            ),
            exchange=FockTerm(
                present=(exact_exchange != 0.0),
                coefficient=k_coeff if exact_exchange != 0.0 else 0.0,
                operator="full_range",
                approximation=approximation,
            ),
        )
        jk_plan = owners.enter_context(FockPlan(basis, jk_spec, **plan_kwargs))
        zero_eval = jk_plan.evaluate(zero_density)
        jk_hcore = immutable(
            zero_eval.fock[0] if spin == "unrestricted" else zero_eval.fock
        )

    k_only_plan = None
    k_only_hcore = None
    if spin == "restricted" and exact_exchange != 0.0 and need_coulomb:
        # External (triplet) response has zero Coulomb (delta_D_alpha + delta_D_beta = 0).
        # If jk_plan exposes a raw exchange matrix we can reuse it; otherwise build a K-only plan.
        pass

    return jk_plan, jk_hcore, k_only_plan, k_only_hcore


def _apply_restricted_k_only(
    jk_plan: FockPlan,
    delta: np.ndarray,
    exact_exchange: float,
    k_only_holder: list[tuple[FockPlan, np.ndarray]],
    basis: NativeAO,
    aux_basis: NativeAO | None,
    approximation: str,
    device: str,
    device_id: int,
    options: StabilityCheckOptions,
    owners: ExitStack,
    metric_relative_threshold: float = 1.0e-10,
) -> np.ndarray:
    """Evaluate ``-c_x K[delta]`` for external RHF->UHF / RKS->UKS stability."""
    if exact_exchange == 0.0:
        return np.zeros_like(delta)
    # Try direct raw exchange from the already-open restricted FockPlan first.
    if not k_only_holder:
        trial = jk_plan.evaluate(delta)
        if trial.exchange is not None:
            return -exact_exchange * np.asarray(trial.exchange, dtype=np.float64)
        # Fallback: dedicated K-only FockPlan whose (fock - hcore) equals -c_x K[delta].
        k_spec = FockBuildSpec(
            spin="restricted",
            derivative_order=0,
            coulomb=FockTerm(present=False, coefficient=0.0),
            exchange=FockTerm(
                present=True,
                coefficient=-exact_exchange,
                operator="full_range",
                approximation=approximation,
            ),
        )
        k_plan = owners.enter_context(
            FockPlan(
                basis,
                k_spec,
                auxiliary=aux_basis,
                device=device,
                device_id=device_id,
                screening_tolerance=options.screening_tolerance,
                metric_relative_threshold=metric_relative_threshold,
                device_budget_bytes=options.device_budget_bytes,
            )
        )
        k_hcore = immutable(k_plan.evaluate(np.zeros_like(delta)).fock)
        k_only_holder.append((k_plan, k_hcore))
        return np.asarray(k_plan.evaluate(delta).fock - k_hcore, dtype=np.float64)

    k_plan, k_hcore = k_only_holder[0]
    return np.asarray(k_plan.evaluate(delta).fock - k_hcore, dtype=np.float64)


def evaluate_batch_orbital_stability(
    calculator: typing.Any,
    batch: typing.Any,
    atoms: tuple[Atom, ...],
    *,
    charge: int,
    multiplicity: int,
    options: StabilityCheckOptions,
) -> StabilityReport:
    """Run full native Davidson orbital stability on a converged single-system batch.

    Caller must have already executed ``batch`` for ``atoms`` (single system,
    index 0) and verified SCF convergence. This function performs read-only
    stability analysis without modifying the converged SCF density or energy.
    """
    started = time.perf_counter()
    if calculator._precision_mode != _native.PRECISION_FP64:
        raise NotImplementedError("Davidson orbital stability requires FP64 precision")
    metadata = calculator.basis_metadata(
        atoms, charge=charge, multiplicity=multiplicity
    )
    electrons = metadata["orbital"]["electrons"]
    if any(electrons["ecp_core_electrons"]):
        raise NotImplementedError(
            "Davidson orbital stability currently supports all-electron calculations only"
        )

    is_ks = calculator._capabilities.family == "density_functional"
    is_rhf = calculator._method == METHOD_CONSTANTS["METHOD_RHF"]
    is_uhf = calculator._method == METHOD_CONSTANTS["METHOD_UHF"]
    if not (is_ks or is_rhf or is_uhf):
        raise NotImplementedError(
            f"Davidson orbital stability is supported for HF and KS methods, not {calculator._method_name!r}"
        )

    if is_ks:
        unrestricted = calculator.ks_options.method_ir.spin == "polarized"
        ref_kind = "uks" if unrestricted else "rks"
    else:
        unrestricted = is_uhf
        ref_kind = "uhf" if unrestricted else "rhf"

    if unrestricted and options.external:
        raise ValueError(
            f"external stability check (RKS->UKS / RHF->UHF) applies only to closed-shell restricted references, not {ref_kind.upper()}"
        )

    shells = calculator._shells_for_atoms(atoms)
    with ExitStack() as owners:
        basis = owners.enter_context(
            NativeAO(
                atoms,
                basis=shells,
                representation=calculator._representation_name,
                charge=charge,
                multiplicity=multiplicity,
            )
        )
        nbf = basis.nao
        approximation, aux_basis = _fock_approximation_and_aux(
            calculator, atoms, charge, multiplicity, owners
        )
        metric_threshold = float(calculator._density_fitting_relative_threshold)

        # Build the reference MO frame, orbital energies, and XC response kernel (if KS).
        xc_kernel: FixedDensityXCDerivativeKernel | None = None
        if is_ks:
            if getattr(calculator.ks_options, "exchange_provider", None) == "cosx-v1":
                raise NotImplementedError(
                    "Davidson orbital stability does not yet support exchange_provider='cosx-v1' references"
                )
            try:
                polarized_spec, exact_exchange = _extract_ks_stability_terms(calculator)
            except UnsupportedXC as error:
                raise NotImplementedError(str(error)) from error
            ks_state = StationaryKsState.from_native(batch, basis)
            if unrestricted:
                coeffs = np.asarray(ks_state.coefficients, dtype=np.float64)
                orb_energies = np.asarray(ks_state.orbital_energies, dtype=np.float64)
                n_occ_a = int(np.sum(ks_state.occupations[0] > 0.5))
                n_occ_b = int(np.sum(ks_state.occupations[1] > 0.5))
                if n_occ_a == 0 or n_occ_b == 0:
                    raise NotImplementedError(
                        "Davidson orbital stability for UKS requires both occupied alpha and beta channels"
                    )
                spin_ref_density = np.asarray(ks_state.density, dtype=np.float64)
            else:
                coeffs = np.asarray(ks_state.coefficients[0], dtype=np.float64)
                orb_energies = np.asarray(
                    ks_state.orbital_energies[0], dtype=np.float64
                )
                n_occ = int(np.sum(ks_state.occupations[0] > 0.5))
                # Split spin-summed closed-shell density equally into [D_alpha, D_beta]
                # so the polarized XC kernel handles both singlet (Delta, Delta) and
                # triplet (Delta, -Delta) perturbations consistently.
                half_d = 0.5 * np.asarray(ks_state.density[0], dtype=np.float64)
                spin_ref_density = np.stack([half_d, half_d], axis=0)
            try:
                xc_kernel = _StabilityXCKernel(
                    polarized_spec,
                    basis,
                    ks_state.grid,
                    spin_ref_density,
                    tile_points=options.tile_points,
                )
            except UnsupportedXC as error:
                raise NotImplementedError(str(error)) from error
        else:
            exact_exchange = 1.0
            overlap = cross_overlap(
                calculator,
                calculator,
                atoms,
                charge=charge,
                multiplicity=multiplicity,
            )
            density = _read_hf_batch_density(batch, nbf, unrestricted=unrestricted)
            hf_spec = FockBuildSpec.hf(
                "unrestricted" if unrestricted else "restricted",
                coulomb=approximation,
                exchange=approximation,
                derivative_order=0,
            )
            ref_plan = owners.enter_context(
                FockPlan(
                    basis,
                    hf_spec,
                    auxiliary=aux_basis,
                    device=calculator._device_name,
                    device_id=calculator._device_id,
                    screening_tolerance=options.screening_tolerance,
                    metric_relative_threshold=metric_threshold,
                    device_budget_bytes=options.device_budget_bytes,
                )
            )
            phys = ref_plan.evaluate(density)
            if unrestricted:
                c_a, eps_a = _symmetric_canonical_orbitals(phys.fock[0], overlap)
                c_b, eps_b = _symmetric_canonical_orbitals(phys.fock[1], overlap)
                coeffs = np.stack([c_a, c_b], axis=0)
                orb_energies = np.stack([eps_a, eps_b], axis=0)
                n_occ_a = int(electrons["nalpha"])
                n_occ_b = int(electrons["nbeta"])
            else:
                coeffs, orb_energies = _symmetric_canonical_orbitals(phys.fock, overlap)
                n_occ = int(electrons["nalpha"])

        internal_result: StabilityChannelResult | None = None
        external_result: StabilityChannelResult | None = None

        if not unrestricted:
            n_mo = int(coeffs.shape[1])
            n_vir = n_mo - n_occ
            c_occ = coeffs[:, :n_occ]
            c_vir = coeffs[:, n_occ:]
            diag_2d = orb_energies[n_occ:][None, :] - orb_energies[:n_occ, None]
            diag_1d = diag_2d.reshape(-1)

            jk_plan, jk_hcore, _, _ = _build_jk_evaluators(
                basis,
                aux_basis,
                approximation,
                spin="restricted",
                exact_exchange=exact_exchange,
                device=calculator._device_name,
                device_id=calculator._device_id,
                options=options,
                owners=owners,
                need_coulomb=options.internal,
                metric_relative_threshold=metric_threshold,
            )

            if options.internal:

                def internal_action(vec: np.ndarray) -> np.ndarray:
                    x_ia = vec.reshape(n_occ, n_vir)
                    left = c_occ @ x_ia @ c_vir.T
                    delta = left + left.T
                    induced = np.zeros((nbf, nbf), dtype=np.float64)
                    if jk_plan is not None and jk_hcore is not None:
                        # Spin-summed singlet perturbation is 2 * delta -> J[2*delta] - (c_x/2)*K[2*delta].
                        jk_eval = jk_plan.evaluate(2.0 * delta)
                        induced += np.asarray(jk_eval.fock - jk_hcore, dtype=np.float64)
                    if xc_kernel is not None:
                        xc_resp = xc_kernel.apply_spin(np.stack([delta, delta], axis=0))
                        induced += np.asarray(xc_resp[0], dtype=np.float64)
                    out_ia = diag_2d * x_ia + (c_occ.T @ induced @ c_vir)
                    return out_ia.reshape(-1)

                internal_result = solve_orbital_stability_davidson(
                    diag_1d,
                    internal_action,
                    channel="internal",
                    transition="RKS->RKS" if is_ks else "RHF->RHF",
                    options=options,
                    library=calculator._library,
                )

            if options.external:
                k_only_holder: list[tuple[FockPlan, np.ndarray]] = []

                def external_action(vec: np.ndarray) -> np.ndarray:
                    x_ia = vec.reshape(n_occ, n_vir)
                    left = c_occ @ x_ia @ c_vir.T
                    delta = left + left.T
                    induced = np.zeros((nbf, nbf), dtype=np.float64)
                    if exact_exchange != 0.0 and jk_plan is not None:
                        induced += _apply_restricted_k_only(
                            jk_plan,
                            delta,
                            exact_exchange,
                            k_only_holder,
                            basis,
                            aux_basis,
                            approximation,
                            calculator._device_name,
                            calculator._device_id,
                            options,
                            owners,
                            metric_relative_threshold=metric_threshold,
                        )
                    if xc_kernel is not None:
                        xc_resp = xc_kernel.apply_spin(
                            np.stack([delta, -delta], axis=0)
                        )
                        induced += np.asarray(xc_resp[0], dtype=np.float64)
                    out_ia = diag_2d * x_ia + (c_occ.T @ induced @ c_vir)
                    return out_ia.reshape(-1)

                external_result = solve_orbital_stability_davidson(
                    diag_1d,
                    external_action,
                    channel="external",
                    transition="RKS->UKS" if is_ks else "RHF->UHF",
                    options=options,
                    library=calculator._library,
                )
        else:
            n_mo = int(coeffs.shape[2])
            n_vir_a = n_mo - n_occ_a
            n_vir_b = n_mo - n_occ_b
            dim_a = n_occ_a * n_vir_a
            c_occ_a, c_vir_a = coeffs[0, :, :n_occ_a], coeffs[0, :, n_occ_a:]
            c_occ_b, c_vir_b = coeffs[1, :, :n_occ_b], coeffs[1, :, n_occ_b:]
            diag_a = (
                orb_energies[0, n_occ_a:][None, :] - orb_energies[0, :n_occ_a, None]
            )
            diag_b = (
                orb_energies[1, n_occ_b:][None, :] - orb_energies[1, :n_occ_b, None]
            )
            diag_1d = np.concatenate([diag_a.reshape(-1), diag_b.reshape(-1)])

            jk_plan, jk_hcore, _, _ = _build_jk_evaluators(
                basis,
                aux_basis,
                approximation,
                spin="unrestricted",
                exact_exchange=exact_exchange,
                device=calculator._device_name,
                device_id=calculator._device_id,
                options=options,
                owners=owners,
                need_coulomb=True,
                metric_relative_threshold=metric_threshold,
            )

            def uhf_internal_action(vec: np.ndarray) -> np.ndarray:
                x_a = vec[:dim_a].reshape(n_occ_a, n_vir_a)
                x_b = vec[dim_a:].reshape(n_occ_b, n_vir_b)
                left_a = c_occ_a @ x_a @ c_vir_a.T
                left_b = c_occ_b @ x_b @ c_vir_b.T
                delta = np.stack([left_a + left_a.T, left_b + left_b.T], axis=0)
                induced = np.zeros((2, nbf, nbf), dtype=np.float64)
                if jk_plan is not None and jk_hcore is not None:
                    jk_eval = jk_plan.evaluate(delta)
                    induced += np.asarray(
                        jk_eval.fock - jk_hcore[None], dtype=np.float64
                    )
                if xc_kernel is not None:
                    induced += np.asarray(xc_kernel.apply_spin(delta), dtype=np.float64)
                out_a = diag_a * x_a + (c_occ_a.T @ induced[0] @ c_vir_a)
                out_b = diag_b * x_b + (c_occ_b.T @ induced[1] @ c_vir_b)
                return np.concatenate([out_a.reshape(-1), out_b.reshape(-1)])

            internal_result = solve_orbital_stability_davidson(
                diag_1d,
                uhf_internal_action,
                channel="internal",
                transition="UKS->UKS" if is_ks else "UHF->UHF",
                options=options,
                library=calculator._library,
            )

    return StabilityReport(
        method=calculator._method_name,
        reference_kind=ref_kind,
        internal=internal_result,
        external=external_result,
        elapsed_seconds=time.perf_counter() - started,
    )
