"""Native CPU/CUDA UHF/UKS root model over existing SCF, J/K, XC and response owners."""

from __future__ import annotations

import ctypes as ct
import math
import typing
from dataclasses import asdict
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from generativeqc_compiler.common.array_graph import evaluate_array_graph
from generativeqc_compiler.common.arrays import immutable
from generativeqc_compiler.dft._generated_native_semilocal import (
    SEMILOCAL_FAMILY_BY_CODE,
)
from generativeqc_compiler.dft.features import density_features, spin_densities
from generativeqc_compiler.xc.potential import assemble_coefficients
from generativeqc_compiler.xc.semilocal_codegen import build_roots
from scipy.linalg import eigh

from . import _native
from ._api_types import Result
from ._dft_gradient import StationaryDerivativeContract, StationaryKsState
from .checkpoint import _controls, _descriptor, _pointer
from .fock import FockBuildSpec, FockPlan, FockTerm
from .orbital_stability import _extract_ks_stability_terms
from .overlap import cross_overlap
from .profiles import canonical_hash
from .rks_response import _NativeRKSXCKernel
from .spin_roots import (
    SpinRootPolicy,
    SpinRootReference,
    SpinRootUnqualified,
    _has_uhf_reference,
)
from .spin_stationary import SpinCPKSOperator

if typing.TYPE_CHECKING:
    from generativeqc_compiler.dft import NativeAO


_B3LYP_VACUUM_CUTOFF = 1.0e-18


@lru_cache(maxsize=8)
def _b3lyp_production_response_branches(
    spec: typing.Any,
) -> dict[str, tuple[typing.Any, tuple[typing.Any, ...], tuple[str, ...]]]:
    """Compile the three production-domain B3LYP directional-response branches.

    Matches ``tools/generate_xc_b3lyp_cuda.py`` and
    ``src/dft/cuda_wb97mv_grid.cu::b3lyp_point``: specializing an empty spin
    before differentiation avoids singular normal derivatives at zero minority
    spin density while keeping the exact ``b3lyp-vwn-rpa-tail-v1`` energy model.
    """
    features = spec.features[:5]
    outputs = ((), *((row,) for row in range(5)))

    def compile_branch(
        frozen: tuple[int, ...],
    ) -> tuple[typing.Any, tuple[typing.Any, ...], tuple[str, ...]]:
        graph, roots, _ = build_roots(spec, outputs, production=True)
        if frozen:
            roots = graph.replace_subexpressions(
                roots,
                {graph.variable(features[i]): graph.constant(0) for i in frozen},
            )
            graph, roots = graph.lower_rational_powers(roots)
        directions = {
            name: graph.constant(0)
            if index in frozen
            else graph.variable(f"direction_{index}")
            for index, name in enumerate(features)
        }
        actions = tuple(
            graph.differentiate(
                root, graph.variable(features[0]), leaf_derivatives=directions
            )
            for root in roots[1:]
        )
        graph, combined = graph.lower_rational_powers((*roots[1:], *actions))
        return graph, combined, features

    return {
        "both": compile_branch(()),
        "no_alpha": compile_branch((0, 2, 3)),
        "no_beta": compile_branch((1, 3, 4)),
    }


class _ProductionB3lypSpinXCKernel:
    """Exact production-domain polarized B3LYP XC response over the live SCF grid."""

    def __init__(
        self,
        state: StationaryKsState,
        spec: typing.Any,
        basis: NativeAO,
        *,
        tile_points: int = 128,
    ) -> None:
        self.state = state
        self.spec = spec
        self.basis = basis
        self.grid = state.grid
        self.reference_density = immutable(state.density)
        self.tile_points = tile_points
        self._branches = _b3lyp_production_response_branches(spec)
        self.functional_identity = spec.identity
        self.grid_identity = state.grid.identity
        self.identity = canonical_hash(
            {
                "owner": "production-b3lyp-spin-xc-response/v1",
                "functional": spec.identity,
                "grid": state.grid.identity,
                "state": state.identity.to_payload(),
                "tile_points": tile_points,
            }
        )

    def apply_spin(self, delta_density: np.ndarray) -> np.ndarray:
        self.state._source.check_current()
        if not self.basis._handle:
            raise SpinRootUnqualified("native spin-root AO basis is closed")
        direction = spin_densities(delta_density, self.basis.nao)
        reference = spin_densities(self.reference_density, self.basis.nao)
        response = np.zeros((2, self.basis.nao, self.basis.nao), dtype=np.float64)
        for begin in range(0, len(self.grid.points), self.tile_points):
            end = min(begin + self.tile_points, len(self.grid.points))
            jets = self.basis.evaluate(self.grid.points[begin:end], 1)
            base = density_features(jets, reference, ingredients=("rho", "gradient"))
            delta = density_features(jets, direction, ingredients=("rho", "gradient"))
            npts = end - begin
            ra, rb = base["rho"][0], base["rho"][1]
            ga, gb = base["gradient"][0], base["gradient"][1]
            dra, drb = delta["rho"][0], delta["rho"][1]
            dga, dgb = delta["gradient"][0], delta["gradient"][1]
            saa = np.einsum("pi,pi->p", ga, ga)
            sab = np.einsum("pi,pi->p", ga, gb)
            sbb = np.einsum("pi,pi->p", gb, gb)
            dsaa = 2.0 * np.einsum("pi,pi->p", ga, dga)
            dsab = np.einsum("pi,pi->p", dga, gb) + np.einsum("pi,pi->p", ga, dgb)
            dsbb = 2.0 * np.einsum("pi,pi->p", gb, dgb)
            feats = (ra, rb, saa, sab, sbb)
            dirs = (dra, drb, dsaa, dsab, dsbb)
            v_rho = np.zeros((2, npts), dtype=np.float64)
            v_grad = np.zeros((2, npts, 3), dtype=np.float64)
            active = (ra + rb) > _B3LYP_VACUUM_CUTOFF
            no_alpha = (
                active
                & (ra == 0.0)
                & (dra == 0.0)
                & (saa == 0.0)
                & (dsaa == 0.0)
                & (sab == 0.0)
                & (dsab == 0.0)
            )
            no_beta = (
                active
                & (~no_alpha)
                & (rb == 0.0)
                & (drb == 0.0)
                & (sab == 0.0)
                & (dsab == 0.0)
                & (sbb == 0.0)
                & (dsbb == 0.0)
            )
            both = active & (~no_alpha) & (~no_beta)
            if np.any(ra[both] <= 0.0) or np.any(rb[both] <= 0.0):
                raise SpinRootUnqualified(
                    "B3LYP response direction leaves the zero-spin tangent subspace"
                )
            for key, mask in (
                ("no_alpha", no_alpha),
                ("no_beta", no_beta),
                ("both", both),
            ):
                if not np.any(mask):
                    continue
                graph, roots, names = self._branches[key]
                variables = {names[i]: feats[i][mask] for i in range(5)}
                variables.update({f"direction_{i}": dirs[i][mask] for i in range(5)})
                values = evaluate_array_graph(graph, roots, variables)
                partials = values[:5]
                action = values[5:]
                v_rho[0, mask] = action[0]
                v_rho[1, mask] = action[1]
                v_grad[0, mask] = (
                    2.0
                    * (action[2][:, None] * ga[mask] + partials[2][:, None] * dga[mask])
                    + action[3][:, None] * gb[mask]
                    + partials[3][:, None] * dgb[mask]
                )
                v_grad[1, mask] = (
                    2.0
                    * (action[4][:, None] * gb[mask] + partials[4][:, None] * dgb[mask])
                    + action[3][:, None] * ga[mask]
                    + partials[3][:, None] * dga[mask]
                )
            if not (np.isfinite(v_rho).all() and np.isfinite(v_grad).all()):
                raise SpinRootUnqualified("nonfinite B3LYP XC response output")
            response += assemble_coefficients(
                jets,
                {"rho": v_rho, "gradient": v_grad},
                self.grid.weights[begin:end],
            )
        self.state._source.check_current()
        return immutable(response)


class _NativeCudaSpinXCKernel:
    """Native CUDA polarized XC response borrowing the live SCF grid and density."""

    def __init__(
        self,
        state: StationaryKsState,
        spec: typing.Any,
        basis: NativeAO,
        *,
        tile_points: int,
        device_budget_bytes: int,
    ) -> None:
        self.state = state
        self.spec = spec
        self.basis = basis
        self._cuda = state._source.prepare_cuda_response(
            tile_points=tile_points,
            budget_bytes=device_budget_bytes,
        )
        self.functional_identity = spec.identity
        self.grid_identity = state.grid.identity
        self.identity = canonical_hash(
            {
                "owner": "native-cuda-spin-xc-response/v1",
                "functional": spec.identity,
                "cuda_owner": self._cuda.identity,
            }
        )

    def validate_current(self) -> None:
        self._cuda._ensure_open()

    def apply_spin(self, delta_density: np.ndarray) -> np.ndarray:
        self.state._source.check_current()
        if not self.basis._handle:
            raise SpinRootUnqualified("native spin-root AO basis is closed")
        direction = spin_densities(delta_density, self.basis.nao)
        return self._cuda.apply(direction)

    def close(self) -> None:
        self._cuda.close()


class _SpinKernel:
    """Preserve two physical spin outputs of the common point-response adapter."""

    def __init__(self, kernel: typing.Any = None) -> None:
        self.kernel = kernel
        self.identity = "no-xc-spin-response-v1" if kernel is None else kernel.identity
        self.functional_identity = (
            "none" if kernel is None else kernel.functional_identity
        )
        self.grid_identity = "none" if kernel is None else kernel.grid_identity

    def apply(self, density: np.ndarray) -> np.ndarray:
        return (
            np.zeros_like(density)
            if self.kernel is None
            else self.kernel.apply_spin(density)
        )


class _Interaction:
    """The method-neutral native fixed-density Fock plan owns J/K algebra."""

    def __init__(self, model: typing.Any) -> None:
        self.model = model
        self.identity = canonical_hash(
            {"plan": model.plan.identity, "execution": model.plan.execution_identity}
        )

    def coulomb_exchange(self, density: np.ndarray) -> tuple[np.ndarray, None]:
        value = self.model.plan.evaluate(density)
        spec = self.model.plan.spec
        if value.coulomb is not None or value.exchange is not None:
            result = np.zeros_like(value.fock)
            if value.coulomb is not None:
                result += spec.coulomb.coefficient * value.coulomb[None]
            if value.exchange is not None:
                result += spec.exchange.coefficient * value.exchange
            return result, None
        return value.fock - self.model.hcore[None], None


class _BoundSpinOperator(SpinCPKSOperator):
    """Bind existing coupled OV equations to the complete current native model."""

    def __init__(self, model: typing.Any) -> None:
        self.model = model
        super().__init__(model.state, model.basis, _Interaction(model), model.kernel)

    def validate_current(self) -> None:
        self.model.validate_current()


def _read_density(batch: typing.Any, nbf: int) -> np.ndarray:
    state = _descriptor()
    _native.check(
        batch._library,
        batch._library.generativeqc_batch_get_hf_warm_state(
            batch._batch, 0, ct.byref(state)
        ),
    )
    if not state.present or state.density_count != 2 * nbf * nbf:
        raise SpinRootUnqualified("native result has no two-spin occupied density")
    density = np.empty((2, nbf, nbf))
    coordinates = np.empty(state.coordinate_count)
    state.density, state.coordinates = _pointer(density), _pointer(coordinates)
    _native.check(
        batch._library,
        batch._library.generativeqc_batch_get_hf_warm_state(
            batch._batch, 0, ct.byref(state)
        ),
    )
    return immutable(density)


def _install_seed(
    batch: typing.Any, basis: NativeAO, density: np.ndarray, energy: float
) -> None:
    """Use the existing atomic seed import, with exact target model/topology."""
    if batch.system_count != 1 or not math.isfinite(energy):
        raise SpinRootUnqualified("one finite native root seed is required")
    value = np.ascontiguousarray(density, dtype=np.float64)
    coordinates = np.ascontiguousarray(
        [a.position for a in basis.atoms], dtype=np.float64
    )
    if value.shape != (2, basis.nao, basis.nao) or not np.isfinite(value).all():
        raise SpinRootUnqualified("invalid native root seed")
    states = (_native.HfWarmState * 1)(_descriptor())
    state = states[0]
    state.density, state.density_count = _pointer(value), value.size
    state.coordinates, state.coordinate_count = _pointer(coordinates), coordinates.size
    state.energy, state.energy_change, state.density_rms = energy, 0.0, 0.0
    state.iterations, state.present = 0, 1
    # This low-level transaction validates source-metric trace, spin and
    # projector/Hermiticity before mutation. Its metadata is a seed proposal,
    # never a claim of target SCF convergence or stability.
    _native.check(
        batch._library,
        batch._library.generativeqc_batch_restore_hf_warm_states(
            batch._batch, states, 1
        ),
        context=batch._context,
    )
    batch._warm_state.metadata[0] = {
        "controls": _controls(batch._calculator),
        "backend": batch._calculator._device_name,
    }
    batch._warm_state.restart_indices.add(0)


class _NativeSpinModel:
    """One independently live native SCF result and fixed-density response model."""

    def __init__(
        self,
        calculator: typing.Any,
        basis: NativeAO,
        model_identity: str,
        *,
        charge: int,
        multiplicity: int,
        properties: tuple[str, ...],
        policy: SpinRootPolicy,
        seed: np.ndarray | None = None,
        seed_energy: float | None = None,
    ) -> None:
        self.calculator, self.basis = calculator, basis
        self.batch: typing.Any = None
        self.plan: typing.Any = None
        self._snapshot: typing.Any = None
        self._cuda_xc: typing.Any = None
        self.xc_response_backend: str = "none"
        self.state: typing.Any = None
        self.item: typing.Any = None
        self._closed = False
        self._signature = calculator._model_signature()
        backend_code = calculator._context_descriptor().backend
        if backend_code == _native.BACKEND_CUDA:
            device = "cuda"
            device_id = calculator._device_id
        elif backend_code == _native.BACKEND_CPU_REFERENCE:
            device = "cpu"
            device_id = 0
        else:
            raise SpinRootUnqualified(
                "spin-root qualification requires CPU or CUDA backend"
            )
        n = basis.nao
        if policy.maximum_ao is not None and n > policy.maximum_ao:
            raise SpinRootUnqualified("native root AO domain exceeds policy")
        try:
            self.batch = calculator.prepare_batch(
                [basis.atoms],
                charges=[charge],
                multiplicities=[multiplicity],
                warm_start=True,
            )
            if seed is not None:
                if seed_energy is None:
                    raise SpinRootUnqualified(
                        "native root seed lacks evaluated source energy"
                    )
                _install_seed(self.batch, basis, seed, seed_energy)
            self.item = self.batch.execute(strict=True, properties=properties).items[0]
            if not self.item.succeeded or not self.item.converged:
                if seed is not None:
                    raise RuntimeError("seeded native spin-root SCF did not converge")
                raise SpinRootUnqualified("native root SCF did not converge")
            if self.item.executed_backend != device:
                raise SpinRootUnqualified(
                    f"native SCF executed on {self.item.executed_backend!r}, expected {device!r}"
                )
            if seed is not None and not self.item.warm_start_used:
                raise SpinRootUnqualified(
                    "native SCF did not consume the requested spin seed"
                )
            if seed is not None and self.item.warm_start_fallback:
                raise RuntimeError(
                    "seeded native spin-root SCF fell back to cold start"
                )
            hf = _has_uhf_reference(calculator._method)
            ks_polarized_spec: typing.Any = None
            ks_exact_exchange = 0.0
            if not hf:
                try:
                    ks_polarized_spec, ks_exact_exchange = _extract_ks_stability_terms(
                        calculator
                    )
                except NotImplementedError as error:
                    raise SpinRootUnqualified(str(error)) from error
            spec = (
                FockBuildSpec.hf("unrestricted", derivative_order=0)
                if hf
                else FockBuildSpec(
                    spin="unrestricted",
                    exchange=FockTerm(
                        present=ks_exact_exchange > 0.0,
                        coefficient=-ks_exact_exchange,
                    ),
                )
            )
            self.plan = FockPlan(
                basis,
                spec,
                device=device,
                device_id=device_id,
                screening_tolerance=0.0,
            )
            if self.plan.diagnostics["backend"] != device:
                raise SpinRootUnqualified(
                    f"Fock plan executed on {self.plan.diagnostics['backend']!r}, expected {device!r}"
                )
            zero = self.plan.evaluate(np.zeros((2, n, n)))
            self.hcore = immutable(zero.fock[0])
            overlap = cross_overlap(
                calculator,
                calculator,
                basis.atoms,
                charge=charge,
                multiplicity=multiplicity,
                maximum_bytes=policy.memory_budget_bytes,
            )
            if hf:
                density = _read_density(self.batch, n)
                physical = self.plan.evaluate(density)
                counts = (
                    (
                        sum(a.atomic_number for a in basis.atoms)
                        - charge
                        + multiplicity
                        - 1
                    )
                    // 2,
                    (
                        sum(a.atomic_number for a in basis.atoms)
                        - charge
                        - multiplicity
                        + 1
                    )
                    // 2,
                )
                frames = [
                    eigh(fock, overlap, check_finite=True) for fock in physical.fock
                ]
                coefficients = np.asarray([item[1] for item in frames])
                energies = np.asarray([item[0] for item in frames])
                occupations = np.asarray(
                    [np.r_[np.ones(count), np.zeros(n - count)] for count in counts]
                )
                identity = SimpleNamespace(
                    spin="polarized",
                    to_payload=lambda: {
                        "native_uhf": self.plan.execution_identity,
                        "density": self.item.energy,
                    },
                )
                self.state = SimpleNamespace(
                    identity=identity,
                    density=density,
                    fock=physical.fock,
                    coefficients=coefficients,
                    orbital_energies=energies,
                    occupations=occupations,
                )
                self.kernel = _SpinKernel()
                source_identity = canonical_hash(
                    {
                        "plan": self.plan.identity,
                        "execution": self.plan.execution_identity,
                        "geometry": [asdict(a) for a in basis.atoms],
                        "density": density.tolist(),
                    }
                )
                residual = self.item.density_rms
            else:
                self.state = StationaryKsState.from_native(self.batch, basis)
                self._snapshot = self.state._source
                family = SEMILOCAL_FAMILY_BY_CODE.get(self._snapshot.functional_code)
                if (
                    self.state.identity.spin != "polarized"
                    or self._snapshot.backend != device
                    or family is None
                    or family["requires_tau"]
                    or family["code"] not in (0, 1, 3)
                    or self.state.identity.ingredients
                    not in (("rho",), ("rho", "sigma"))
                ):
                    raise SpinRootUnqualified(
                        f"native UKS stability requires qualified {device.upper()} LDA/GGA or global-hybrid point response"
                    )
                self.contract = StationaryDerivativeContract(self.state.identity)
                if (
                    device == "cuda"
                    and family["cuda_fast_paths"]["response"] == "qualified"
                ):
                    cuda_xc = _NativeCudaSpinXCKernel(
                        self.state,
                        ks_polarized_spec,
                        basis,
                        tile_points=128,
                        device_budget_bytes=max(128 << 20, policy.memory_budget_bytes),
                    )
                    self._cuda_xc = cuda_xc
                    xc_kernel: typing.Any = cuda_xc
                    self.xc_response_backend = "cuda"
                elif (
                    device == "cpu"
                    and family["legacy_cpu_point_response_slot"] is not None
                ):
                    xc_kernel = _NativeRKSXCKernel(
                        self.state, ks_polarized_spec, basis, tile_points=128
                    )
                    self.xc_response_backend = "cpu-native-point"
                elif family["code"] == 3:
                    xc_kernel = _ProductionB3lypSpinXCKernel(
                        self.state, ks_polarized_spec, basis, tile_points=128
                    )
                    self.xc_response_backend = "production-b3lyp-grid"
                else:
                    raise SpinRootUnqualified(
                        f"native UKS stability has no qualified {device.upper()} XC response owner for {family['name']}"
                    )
                self.kernel = _SpinKernel(xc_kernel)
                source_identity = canonical_hash(
                    {
                        "snapshot": self.state.identity.to_payload(),
                        "plan": self.plan.execution_identity,
                        "xc_response": xc_kernel.identity,
                    }
                )
                residual = self.state.physical_residual
            reference_energy = (
                self.item.energy
                if self.item.correlation is None
                else self.item.correlation.reference_energy
            )
            if self.item.correlation is not None:
                residual = max(residual, self.item.correlation.reference_residual)
            self.reference = SpinRootReference(
                basis.atoms,
                immutable(overlap),
                immutable(self.state.density),
                immutable(self.state.coefficients),
                immutable(self.state.orbital_energies),
                immutable(self.state.occupations),
                immutable(self.state.fock),
                float(reference_energy),
                float(residual),
                model_identity,
                source_identity,
            )
            self.operator = _BoundSpinOperator(self)
            grid_bytes = (
                0
                if hf
                else sum(
                    np.asarray(value).nbytes
                    for value in (
                        # The exported wire owns its grid and atomic weights;
                        # ExplicitGrid separately detaches points and weights.
                        # Snapshot _arrays are views into this wire, so do not
                        # count those views again. Both owners remain retained
                        # after close() until the workflow releases the model.
                        self._snapshot.values,
                        self.state.grid.points,
                        self.state.grid.weights,
                        self.state.grid.owners,
                    )
                )
            )
            self.workspace_bytes = 8 * (64 * n * n + 128 * (16 * n + 128)) + grid_bytes
            self.validate_current()
        except Exception:
            self.close()
            raise

    def validate_current(self) -> None:
        if self._closed or not self.basis._handle:
            raise SpinRootUnqualified("native spin-root model is closed")
        self.batch._ensure_open()
        self.plan._ensure_open()
        if self.calculator._model_signature() != self._signature:
            raise SpinRootUnqualified(
                "calculator model changed during root qualification"
            )
        if self._snapshot is not None:
            self.contract.validate(self.state)
            self._snapshot.check_current()
        if self._cuda_xc is not None:
            self._cuda_xc.validate_current()

    def evaluate(self, density: np.ndarray) -> typing.Any:
        """Complete nonlinear Fock/energy; never insert a linear XC Hessian here."""
        self.validate_current()
        native = self.plan.evaluate(density)
        fock = np.array(native.fock, copy=True)
        energy = float(native.energy)
        if self._snapshot is not None:
            spec, grid = self._snapshot.functional, self.state.grid
            ingredients = (
                ("rho", "gradient") if "sigma" in spec.ingredients else ("rho",)
            )
            for begin in range(0, len(grid.points), 128):
                end = min(begin + 128, len(grid.points))
                jets = self.basis.evaluate(
                    grid.points[begin:end], 1 if "sigma" in spec.ingredients else 0
                )
                # Feature/assembly owners require the common first-jet ABI.
                if jets.shape[0] == 1:
                    jets = np.concatenate(
                        (jets, np.zeros((3, end - begin, self.basis.nao)))
                    )
                features = density_features(jets, density, ingredients=ingredients)
                gradient = features.get("gradient", np.zeros((2, end - begin, 3)))
                point = self._snapshot.evaluate_xc_points(
                    spec, features["rho"], gradient
                )
                coefficients = {
                    name: point[name]
                    for name in ("rho", "gradient")
                    if name == "rho" or "sigma" in spec.ingredients
                }
                fock += assemble_coefficients(
                    jets, coefficients, grid.weights[begin:end]
                )
                energy += float(np.dot(point["energy"], grid.weights[begin:end]))
        self.validate_current()
        return SimpleNamespace(energy=energy, fock=immutable(fock))

    def result(self) -> Result:
        """Detach only the chosen native output after all root gates passed."""
        self.validate_current()
        item = self.item
        return Result(
            energy=item.energy,
            forces=None if item.forces is None else immutable(item.forces),
            converged=item.converged,
            iterations=item.iterations,
            energy_change=item.energy_change,
            density_rms=item.density_rms,
            executed_backend=item.executed_backend,
            basis_metadata=item.basis_metadata,
            accuracy=item.accuracy,
            correlation=item.correlation,
            cc_performance=item.cc_performance,
            resource_diagnostics=self.batch.resource_diagnostics,
            precision=item.precision,
            physical_residual_rms=item.physical_residual_rms,
            ks_diagnostic=item.ks_diagnostic,
            fock_builds=(
                item.fock_builds
                if item.executed_backend == "cuda" and item.ks_diagnostic is not None
                else None
            ),
            initial_guess=item.initial_guess,
            ks_transport_diagnostic=self.batch.ks_transport_diagnostics[0],
            spin_squared=getattr(item, "spin_squared", None),
            stress=getattr(item, "stress", None),
            periodic=getattr(item, "periodic", None),
        )

    def close(self) -> None:
        self._closed = True
        for owner in (self._cuda_xc, self._snapshot, self.plan, self.batch):
            if owner is not None:
                owner.close()
