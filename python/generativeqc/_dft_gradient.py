"""Internal stationary KS derivative contracts for Issue #163.

This module validates method state and derivative ownership. It does not
assemble a complete molecular gradient or enable public DFT forces.
"""

import hashlib
import json
import typing
from dataclasses import dataclass, field
from numbers import Real

import numpy as np
from generativeqc_compiler.common.arrays import immutable
from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.dft.ao import NativeAO
from generativeqc_compiler.dft.grid import ExplicitGrid, MolecularGrid, checked_int
from generativeqc_compiler.dft.nonlocal_integration import NonlocalGeometry
from generativeqc_compiler.method.nonlocal_correlation import (
    NonlocalCorrelationPrimitive,
)
from generativeqc_compiler.xc.contractions import (
    ContractionProgram,
    ExternalPointContraction,
    GeometryPartials,
)
from generativeqc_compiler.xc.grid_response import grid_response_tiles
from generativeqc_compiler.xc.spec import FunctionalSpec

from .ks import resolve_ks_method, scf_domain_for_method

_ARRAY_TOLERANCE = 1e-8  # Match the absolute canonicality cap of the #162 handoff.
_RESIDUAL_TOLERANCE = 1e-8


@dataclass(frozen=True)
class StationaryKsIdentity:
    """Exact method, topology, provider and successful-solve identity."""

    method: str
    model_identity: str
    geometry_identity: str
    basis_identity: str
    overlap_identity: str
    grid_identity: str
    topology_identity: str
    functional_identity: str
    regularization_identity: str
    provider_identity: str
    owner: int
    solve_epoch: int
    density_generation: int
    fock_generation: int
    orbital_generation: int
    spin: str | None = None
    ingredients: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.method, str) or not self.method:
            raise ValueError("stationary identity requires a nonempty method")
        expected_spin = expected_ingredients = None
        try:
            method_ir, functional = resolve_ks_method(self.method)
        except (TypeError, ValueError, NotImplementedError):
            pass
        else:
            expected_spin = method_ir.spin
            expected_ingredients = functional.ingredients
        if self.spin is None:
            if expected_spin is None:
                raise ValueError(
                    "non-curated stationary identity requires explicit spin provenance"
                )
            object.__setattr__(self, "spin", expected_spin)
        elif self.spin not in ("unpolarized", "polarized"):
            raise ValueError("stationary identity has unsupported spin provenance")
        elif expected_spin is not None and self.spin != expected_spin:
            raise ValueError("stationary identity spin disagrees with named method")

        if self.ingredients is None:
            if expected_ingredients is None:
                raise ValueError(
                    "non-curated stationary identity requires explicit ingredient provenance"
                )
            object.__setattr__(self, "ingredients", expected_ingredients)
        elif self.ingredients not in (
            ("rho",),
            ("rho", "sigma"),
            ("rho", "sigma", "tau"),
        ):
            raise ValueError(
                "stationary identity requires rho, rho/sigma, or rho/sigma/tau"
            )
        elif (
            expected_ingredients is not None
            and self.ingredients != expected_ingredients
        ):
            raise ValueError(
                "stationary identity ingredients disagree with named method"
            )
        for name in (
            "model_identity",
            "geometry_identity",
            "basis_identity",
            "overlap_identity",
            "grid_identity",
            "topology_identity",
            "functional_identity",
            "regularization_identity",
            "provider_identity",
        ):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"stationary identity requires nonempty {name}")
        for name in (
            "owner",
            "solve_epoch",
            "density_generation",
            "fock_generation",
            "orbital_generation",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"stationary identity requires positive {name}")

    def to_payload(self) -> typing.Any:
        return {
            "schema": "generativeqc.stationary-ks-state/v2",
            **{name: getattr(self, name) for name in self.__dataclass_fields__},
        }


@dataclass(frozen=True, eq=False)
class StationaryKsState:
    """Detached KS arrays; only ``from_native`` supplies current-owner proof.

    Direct construction is useful for numerical diagnostics and negative tests.
    It does not authorize a stationary derivative, even with consistent arrays.
    Each spin lists occupied orbitals first. For a root-followed integer state,
    orbital energies are ascending within each block, not necessarily across
    the occupied/virtual boundary.
    """

    identity: StationaryKsIdentity
    density: np.ndarray
    fock: np.ndarray
    coefficients: np.ndarray
    orbital_energies: np.ndarray
    occupations: np.ndarray
    weighted_density: np.ndarray
    overlap: np.ndarray
    physical_residual: float
    successful: bool
    converged: bool
    physical: bool
    _source: object = field(default=None, repr=False)
    # One bounded certificate belongs to this detached state, never to the
    # prepared batch. Keeping array references prevents identity reuse without
    # introducing a snapshot -> state cycle or extending the native lease.
    _validated_algebra: object = field(default=None, init=False, repr=False)

    @classmethod
    def from_native(
        cls,
        batch: typing.Any,
        basis: typing.Any,
        grid: typing.Any = None,
        *,
        index: typing.Any = 0,
        allow_budget_stationarity: bool = False,
        allow_reference_domain: bool = False,
        defer_cpu_grid_wire: bool = False,
    ) -> typing.Any:
        """Read the actual current #162 state and verify its AO/grid sources.

        CPU RKS and CUDA KS owners provide a validated handoff. Native SCF keeps
        its own regularization identity; #163-A consumes that exact point model
        before applying the compiler-generated density/AO geometry pullback.
        Force callers may explicitly consume a native-authenticated physical
        allowance; ordinary and response callers retain the strict default.
        Reference callers may inspect the different CUDA r²SCAN SCF domain,
        which has no derivative program in this legacy bridge.
        ``defer_cpu_grid_wire`` permits a live-only grid when no detached grid
        is supplied. Materialize it before replay if its arrays are needed later.
        """
        from ._ks_snapshot import NativeKsSnapshot

        if not isinstance(basis, NativeAO) or (
            grid is not None and not isinstance(grid, ExplicitGrid)
        ):
            raise TypeError("stationary snapshot requires NativeAO and ExplicitGrid")
        source = NativeKsSnapshot(
            batch,
            index,
            allow_reference_domain=allow_reference_domain,
            defer_cpu_grid_wire=defer_cpu_grid_wire or grid is not None,
        )
        try:
            state = cls(**source.decode(basis, grid))
            StationaryDerivativeContract(
                state.identity, allow_budget_stationarity=allow_budget_stationarity
            )._validate_native(state, for_derivative=not allow_reference_domain)
            return state
        except Exception:
            source.close()
            raise

    @property
    def grid(self) -> typing.Any:
        """Exact quadrature; an unmaterialized deferred grid needs a live token.

        The default CPU grid, a supplied explicit grid, and a materialized
        deferred CPU grid keep their points, weights, and owners across replay.
        Retaining those values does not keep the derivative token current.
        """
        if self._source is None:
            raise ValueError("state has no native quadrature source")
        return self._source.grid

    def __post_init__(self) -> None:
        if not isinstance(self.identity, StationaryKsIdentity):
            raise TypeError("stationary state requires a typed identity")
        for name in ("successful", "converged", "physical"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"stationary {name} gate must be boolean")
        if isinstance(self.physical_residual, bool) or not isinstance(
            self.physical_residual, Real
        ):
            raise TypeError("physical residual must be one real scalar")
        if not np.isfinite(self.physical_residual):
            raise ValueError("physical residual must be finite")
        object.__setattr__(self, "physical_residual", float(self.physical_residual))
        for name in (
            "density",
            "fock",
            "coefficients",
            "orbital_energies",
            "occupations",
            "weighted_density",
            "overlap",
        ):
            object.__setattr__(self, name, immutable(getattr(self, name)))


@dataclass(frozen=True)
class StationaryDerivativeContract:
    """Validate a complete state before any partial gradient is consumed."""

    state_identity: StationaryKsIdentity
    topology_policy: str = "stable-explicit-grid-v1"
    sign: str = "gradient"
    allow_budget_stationarity: bool = False
    identity: str = field(init=False)

    @classmethod
    def for_native_force(cls, state: typing.Any) -> typing.Any:
        """Consume only the live native owner's authenticated force allowance.

        All force compositions share this policy. Array algebra and native
        identity/proof validation remain mandatory; ordinary/response contracts
        retain their strict default rather than inheriting a force budget.
        """
        return cls(
            state.identity,
            allow_budget_stationarity=getattr(
                state._source, "stationarity_tolerance", _RESIDUAL_TOLERANCE
            )
            > _RESIDUAL_TOLERANCE,
        )

    def __post_init__(self) -> None:
        if type(self.allow_budget_stationarity) is not bool:
            raise TypeError("budget stationarity selection must be boolean")
        if not isinstance(self.state_identity, StationaryKsIdentity):
            raise TypeError("stationary derivative requires a KS state identity")
        if self.topology_policy != "stable-explicit-grid-v1":
            raise NotImplementedError(
                "topology-changing DFT derivatives are unsupported"
            )
        if self.sign != "gradient":
            raise NotImplementedError("partial DFT forces are not a public capability")
        object.__setattr__(self, "identity", canonical_hash(self.to_payload()))

    @property
    def spin(self) -> typing.Any:
        return self.state_identity.spin

    @property
    def family(self) -> typing.Any:
        ingredients = self.state_identity.ingredients
        if ingredients == ("rho",):
            return "lda"
        return "mgga" if ingredients == ("rho", "sigma", "tau") else "gga"

    def to_payload(self) -> typing.Any:
        payload = {
            "schema": "generativeqc.stationary-dft-derivative/v2",
            "state": self.state_identity.to_payload(),
            "spin": self.spin,
            "family": self.family,
            "topology_policy": self.topology_policy,
            "sign": self.sign,
            "held_fixed": "density while evaluating explicit XC geometry partials",
            "force_capability": "unsupported",
        }
        if self.allow_budget_stationarity:
            payload["budget_stationarity"] = "native-owner-allowance"
        return payload

    def validate(self, state: typing.Any) -> typing.Any:
        """Require numerical consistency and recheck the live native #162 proof.

        A force composition validates the same detached state at admission and
        publication. Reuse its algebra only for identical bytes-backed arrays
        and policy; native content/epoch checks remain mandatory on every call.
        """
        return self._validate_native(state, for_derivative=True)

    def _validate_native(
        self, state: typing.Any, *, for_derivative: bool
    ) -> typing.Any:
        from ._ks_snapshot import NativeKsSnapshot

        tolerance = self._validate_state(state)
        if for_derivative and type(state._source) is NativeKsSnapshot:
            state._source.require_derivative_domain()
        arrays = self._immutable_algebra_inputs(state)
        policy = self.to_payload()
        proof = state._validated_algebra
        reusable = (
            arrays is not None
            and proof is not None
            and proof[0] is state._source
            and proof[1] == policy
            and proof[2] == tolerance
            and all(
                old[0] is new[0] and old[1:] == new[1:]
                for old, new in zip(proof[3], arrays, strict=True)
            )
        )
        if not reusable:
            self._validate_arrays(state)
        if type(state._source) is not NativeKsSnapshot:
            raise ValueError(
                "stationary derivatives require a current native #162 snapshot"
            )
        state._source.validate(state)
        if arrays is not None and not reusable:
            # Publish success only after both algebra and native authentication.
            object.__setattr__(
                state, "_validated_algebra", (state._source, policy, tolerance, arrays)
            )
        return state

    @staticmethod
    def _immutable_algebra_inputs(state: typing.Any) -> tuple | None:
        """Admit only immutable host storage; other executors retain full checks.

        A read-only view over writable storage is insufficient. NumPy permits
        shape/stride/dtype changes even on read-only arrays, so retain their
        interpretation as well as strong references to the original objects.
        """
        if type(state) is not StationaryKsState:
            return None
        inputs = []
        for name in (
            "density",
            "fock",
            "coefficients",
            "orbital_energies",
            "occupations",
            "weighted_density",
            "overlap",
        ):
            array = base = getattr(state, name)
            if type(array) is not np.ndarray:
                return None
            while type(base) is np.ndarray:
                if base.flags.writeable:
                    return None
                base = base.base
            if type(base) is not bytes:
                return None
            inputs.append((array, array.shape, array.strides, array.dtype))
        return tuple(inputs)

    def _validate_state(self, state: typing.Any) -> float:
        """Recheck cheap state gates and the current native allowance every time."""
        from ._ks_snapshot import NativeKsSnapshot

        if not isinstance(state, StationaryKsState):
            raise TypeError("expected a stationary KS state")
        if state.identity != self.state_identity:
            raise ValueError("stationary KS identity mismatch")
        if not (state.successful and state.converged and state.physical):
            raise ValueError(
                "stationary derivative requires successful converged physical state"
            )
        residual_tolerance = _RESIDUAL_TOLERANCE
        if self.allow_budget_stationarity and type(state._source) is NativeKsSnapshot:
            residual_tolerance = state._source.stationarity_tolerance
        if not np.isfinite(residual_tolerance) or not 0 < residual_tolerance <= 1e-4:
            raise ValueError("invalid native stationary force allowance")
        if (
            not np.isfinite(state.physical_residual)
            or not 0 <= state.physical_residual <= residual_tolerance
        ):
            raise ValueError("physical residual exceeds the stationary derivative gate")
        return residual_tolerance

    def _validate_arrays(self, state: typing.Any) -> typing.Any:
        """Check array algebra only; this diagnostic never proves stationarity."""
        residual_tolerance = self._validate_state(state)

        spins = 1 if self.spin == "unpolarized" else 2
        overlap = _matrix(state.overlap, "overlap")
        n = len(overlap)
        if not np.allclose(overlap, overlap.T, atol=_ARRAY_TOLERANCE, rtol=0):
            raise ValueError("overlap is not symmetric")
        if np.linalg.eigvalsh(overlap)[0] <= 0:
            raise ValueError("overlap is not positive definite")

        density = _spin_matrices(state.density, spins, n, "density")
        fock = _spin_matrices(state.fock, spins, n, "Fock")
        coefficients = _spin_matrices(state.coefficients, spins, n, "coefficients")
        weighted = _spin_matrices(state.weighted_density, spins, n, "weighted density")
        energies = _spin_vectors(state.orbital_energies, spins, n, "orbital energies")
        occupations = _spin_vectors(state.occupations, spins, n, "occupations")

        maximum = 2.0 if spins == 1 else 1.0
        if np.min(occupations) < 0 or np.max(occupations) > maximum:
            raise ValueError("occupations exceed the supported spin domain")
        eye = np.eye(n)
        for block in range(spins):
            c = coefficients[block]
            overlap_c = overlap @ c
            if not np.allclose(c.T @ overlap_c, eye, atol=_ARRAY_TOLERANCE, rtol=1e-10):
                raise ValueError("orbitals are not S-orthonormal")
            expected_density = (c * occupations[block]) @ c.T
            if not np.allclose(
                density[block], expected_density, atol=residual_tolerance, rtol=1e-10
            ):
                raise ValueError("density reconstruction mismatch")
            expected_weighted = (c * (occupations[block] * energies[block])) @ c.T
            if not np.allclose(
                weighted[block], expected_weighted, atol=_ARRAY_TOLERANCE, rtol=1e-10
            ):
                raise ValueError("weighted-density reconstruction mismatch")
            fock_c = fock[block] @ c
            residual = fock_c - overlap_c * energies[block]
            scale = max(1.0, float(np.max(np.abs(fock_c))))
            if float(np.max(np.abs(residual))) > _ARRAY_TOLERANCE * scale:
                raise ValueError(
                    "Fock eigen residual exceeds the stationary derivative gate"
                )
        return state


@dataclass(frozen=True, eq=False)
class StableGridMotion:
    """Independent source motions on one asserted fixed topology branch."""

    topology_identity: str
    centers: np.ndarray
    points: np.ndarray
    weights: np.ndarray
    topology_changed: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.topology_identity, str) or not self.topology_identity:
            raise ValueError("motion requires a topology identity")
        if type(self.topology_changed) is not bool:
            raise ValueError("topology change flag must be boolean")


@dataclass(frozen=True)
class XcDirectionalComponents:
    """Explicit XC directional gradient split by its three source owners."""

    center: float
    point: float
    weight: float

    @property
    def total(self) -> typing.Any:
        total = self.center + self.point + self.weight
        if not np.isfinite(total):
            raise ArithmeticError("nonfinite total XC directional gradient")
        return total


@dataclass(frozen=True, eq=False)
class FixedDensityXcGeometry:
    """Generated fixed-density diagnostic partials, without stationarity proof."""

    state_identity: StationaryKsIdentity
    discrete_contract_identity: str
    basis_identity: str
    geometry_identity: str
    grid_identity: str
    topology_identity: str
    functional_identity: str
    regularization_identity: str
    density_generation: int
    partials: GeometryPartials
    force_capability: str = field(init=False, default="unsupported")

    def __post_init__(self) -> None:
        if not isinstance(self.state_identity, StationaryKsIdentity):
            raise TypeError("generated XC geometry requires a stationary identity")
        expected = {
            "basis_identity": self.state_identity.basis_identity,
            "geometry_identity": self.state_identity.geometry_identity,
            "grid_identity": self.state_identity.grid_identity,
            "topology_identity": self.state_identity.topology_identity,
            "functional_identity": self.state_identity.functional_identity,
            "regularization_identity": self.state_identity.regularization_identity,
            "density_generation": self.state_identity.density_generation,
        }
        for name, value in expected.items():
            if getattr(self, name) != value:
                raise ValueError(f"generated XC {name.replace('_', ' ')} mismatch")
        if (
            not isinstance(self.discrete_contract_identity, str)
            or not self.discrete_contract_identity
        ):
            raise ValueError("generated XC requires a discrete contract identity")
        if not isinstance(self.partials, GeometryPartials):
            raise TypeError("generated XC result requires GeometryPartials")
        centers = immutable(self.partials.centers)
        points = immutable(self.partials.points)
        weights = immutable(self.partials.weights)
        if centers.ndim != 2 or centers.shape[1:] != (3,):
            raise ValueError("generated XC centers require [atom,xyz]")
        if points.ndim != 2 or points.shape[1:] != (3,):
            raise ValueError("generated XC points require [point,xyz]")
        if weights.shape != (len(points),):
            raise ValueError("generated XC weights require one value per point")
        if not all(np.isfinite(value).all() for value in (centers, points, weights)):
            raise ValueError("generated XC partials must be finite")
        object.__setattr__(
            self,
            "partials",
            GeometryPartials(centers=centers, points=points, weights=weights),
        )

    def directional(self, motion: typing.Any) -> typing.Any:
        """Contract each generated source exactly once, preserving gradient sign."""
        if not isinstance(motion, StableGridMotion):
            raise TypeError("expected stable-grid motion")
        if motion.topology_identity != self.topology_identity:
            raise ValueError("motion topology identity mismatch")
        if motion.topology_changed:
            raise ValueError("topology change is not differentiable in slice A")
        values = []
        for direction, shape, name in (
            (motion.centers, self.partials.centers.shape, "center direction"),
            (motion.points, self.partials.points.shape, "point direction"),
            (motion.weights, self.partials.weights.shape, "weight direction"),
        ):
            array = np.asarray(direction)
            if np.iscomplexobj(array) or array.shape != shape:
                raise ValueError(f"{name} has incompatible shape")
            if not np.isfinite(array).all():
                raise ValueError(f"nonfinite {name}")
            values.append(array)
        centers, points, weights = values
        with np.errstate(over="ignore", invalid="ignore"):
            components = tuple(
                float(np.sum(partial * direction))
                for partial, direction in zip(
                    (
                        self.partials.centers,
                        self.partials.points,
                        self.partials.weights,
                    ),
                    (centers, points, weights),
                    strict=True,
                )
            )
        if not np.isfinite(components).all():
            raise ArithmeticError("nonfinite XC directional component")
        return XcDirectionalComponents(*components)


@dataclass(frozen=True, eq=False)
class GeneratedXcGeometry(FixedDensityXcGeometry):
    """Stationary XC partials whose native owner must remain current at use."""

    state: StationaryKsState

    def __post_init__(self) -> None:
        super().__post_init__()
        contract = StationaryDerivativeContract(self.state_identity)
        contract.validate(self.state)
        if self.regularization_identity != self.state_identity.regularization_identity:
            raise ValueError("stationary regularization identity mismatch")

    def directional(self, motion: typing.Any) -> typing.Any:
        """Recheck eligibility even when partials were computed before replay."""
        StationaryDerivativeContract(self.state_identity).validate(self.state)
        return super().directional(motion)


def native_ao_geometry_identity(basis: typing.Any) -> typing.Any:
    """Hash the nuclear geometry owned by one exact native AO basis."""
    if not isinstance(basis, NativeAO):
        raise TypeError("geometry identity requires NativeAO")
    return canonical_hash(
        {
            "schema": "generativeqc.stationary-geometry/v1",
            "atoms": [
                [atom.atomic_number, *map(float, atom.position)] for atom in basis.atoms
            ],
            "units": "Bohr",
        }
    )


def _native_ao_atoms(basis: typing.Any) -> typing.Any:
    counts = [
        2 * shell.angular_momentum + 1
        if basis.representation == "real_spherical"
        else (shell.angular_momentum + 1) * (shell.angular_momentum + 2) // 2
        for shell in basis.shells
    ]
    atoms = np.repeat([shell.atom_index for shell in basis.shells], counts)
    if atoms.shape != (basis.nao,):
        raise ValueError("native AO ownership is inconsistent with the basis")
    return atoms


def resolve_nonlocal_nuclear_sources(
    geometry: typing.Any,
    basis: typing.Any,
    grid: typing.Any,
    density: typing.Any,
    *,
    primitive: NonlocalCorrelationPrimitive,
    tile_points: typing.Any = 256,
) -> dict[str, np.ndarray]:
    """Resolve the three VV10 sources on one validated physical grid branch."""
    if not isinstance(geometry, NonlocalGeometry):
        raise TypeError("expected NonlocalGeometry")
    if not isinstance(grid, MolecularGrid):
        raise TypeError("nonlocal stationary sources require MolecularGrid")
    checked_int(tile_points, "nonlocal grid-response tile points")
    if not isinstance(primitive, NonlocalCorrelationPrimitive):
        raise TypeError(
            "nonlocal stationary sources require the current nonlocal primitive"
        )
    explicit = geometry.validate_replay(
        basis, grid, density, spec=primitive.spec, coefficient=primitive.coefficient
    )
    owners = np.asarray(explicit.owners)
    point = np.zeros_like(geometry.centers)
    np.add.at(point, owners, geometry.points)

    weight = np.zeros_like(geometry.centers)
    direction = np.zeros_like(geometry.centers)
    for atom in range(len(geometry.centers)):
        for axis in range(3):
            direction.fill(0.0)
            direction[atom, axis] = 1.0
            offset = 0
            value = 0.0
            for tile in grid_response_tiles(grid, direction, tile_points=tile_points):
                stop = offset + len(tile.weight_motion)
                value += float(
                    np.dot(geometry.weights[offset:stop], tile.weight_motion)
                )
                offset = stop
            if offset != len(geometry.weights):
                raise ValueError("nonlocal grid-response coverage mismatch")
            weight[atom, axis] = value
    return {
        "nonlocal_ao": immutable(geometry.centers),
        "nonlocal_grid": immutable(point),
        "nonlocal_weight": immutable(weight),
    }


def xc_geometry_topology_identity(basis: typing.Any, grid: typing.Any) -> typing.Any:
    """Hash stable AO ownership and explicit grid membership, excluding motion."""
    if not isinstance(basis, NativeAO) or not isinstance(grid, ExplicitGrid):
        raise TypeError("XC topology identity requires NativeAO and ExplicitGrid")
    return xc_geometry_topology_identity_from_owner_chunks(
        basis, len(grid.points), (np.asarray(grid.owners, dtype=np.int64),)
    )


def xc_geometry_topology_identity_from_owner_chunks(
    basis: typing.Any, point_count: int, owner_chunks: typing.Iterable[np.ndarray]
) -> str:
    """Preserve v1 topology identity while hashing native owner chunks in place.

    JSON's canonical representation is streamed directly into SHA-256 so a
    snapshot can authenticate atom membership without retaining a Python tuple
    containing one object per quadrature point.
    """
    if not isinstance(basis, NativeAO):
        raise TypeError("XC topology identity requires NativeAO")
    checked_int(point_count, "grid point count", low=0)
    digest = hashlib.sha256()
    digest.update(b'{"ao_atoms":')
    digest.update(
        json.dumps(
            _native_ao_atoms(basis).tolist(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    )
    digest.update(b',"grid_owners":[')
    seen = 0
    for chunk in owner_chunks:
        values = np.asarray(chunk)
        if values.ndim != 1:
            raise ValueError("grid owner chunks must be one-dimensional")
        if (
            not np.isfinite(values).all()
            or np.any(values != np.floor(values))
            or np.any(values < 0)
            or np.any(values >= basis.natom)
        ):
            raise ValueError("grid owner is outside the molecular atom topology")
        for value in values:
            if seen:
                digest.update(b",")
            digest.update(str(int(value)).encode("ascii"))
            seen += 1
    if seen != point_count:
        raise ValueError("grid owner topology coverage mismatch")
    digest.update(
        (
            f'],"nao":{basis.nao},"natom":{basis.natom},'
            f'"npoint":{point_count},'
            '"schema":"generativeqc.stationary-xc-topology/v1"}'
        ).encode("ascii")
    )
    return digest.hexdigest()


def xc_regularization_identity(functional: typing.Any) -> typing.Any:
    """Identify the generated functional's exact fixed numerical domain."""
    if not isinstance(functional, FunctionalSpec):
        raise TypeError("XC regularization identity requires a typed functional")
    payload = functional.to_payload()
    return canonical_hash(
        {
            "schema": "generativeqc.stationary-xc-regularization/v1",
            "functional": functional.identity,
            "version": functional.version,
            "domain": payload["domain"],
        }
    )


def bind_generated_xc_geometry(
    contract: typing.Any,
    state: typing.Any,
    functional: typing.Any,
    basis: typing.Any,
    grid: typing.Any,
) -> typing.Any:
    """Evaluate Issue #236 geometry pullbacks and bind them to method state."""
    if not isinstance(contract, StationaryDerivativeContract):
        raise TypeError("expected a stationary derivative contract")
    state = contract.validate(state)
    result = _scf_domain_xc_geometry(contract, state, functional, basis, grid)
    # Recheck after evaluation, including source identities and snapshot content.
    return GeneratedXcGeometry(
        **{
            name: getattr(result, name)
            for name, item in result.__dataclass_fields__.items()
            if item.init
        },
        state=state,
    )


def scf_regularization_identity(method: str | None = None) -> typing.Any:
    """Identify the exact native semilocal SCF energy/first-derivative domain."""
    domain = (
        scf_domain_for_method(method)
        if method is not None
        else scf_domain_for_method("pbe-rks")
    )
    return canonical_hash({"scf_domain": domain})


def _scf_domain_xc_geometry(
    contract: typing.Any,
    state: typing.Any,
    functional: typing.Any,
    basis: typing.Any,
    grid: typing.Any,
) -> typing.Any:
    """Bind generated AO geometry pullback to the exact native SCF point model."""
    contract._validate_arrays(state)
    if not isinstance(functional, FunctionalSpec):
        raise TypeError("expected a typed XC functional")
    if not isinstance(basis, NativeAO) or not isinstance(grid, ExplicitGrid):
        raise TypeError("stationary XC geometry requires NativeAO and ExplicitGrid")
    if functional.identity != state.identity.functional_identity:
        raise ValueError("stationary functional identity mismatch")
    if functional.spin != contract.spin:
        raise ValueError("stationary spin identity mismatch")
    family = (
        "lda"
        if functional.ingredients == ("rho",)
        else "mgga"
        if "tau" in functional.ingredients
        else "gga"
    )
    if family != contract.family:
        raise ValueError("stationary functional family mismatch")
    regularization_identity = state.identity.regularization_identity
    for name, actual in (
        ("basis_identity", basis.identity),
        ("geometry_identity", native_ao_geometry_identity(basis)),
        ("grid_identity", grid.identity),
        ("topology_identity", xc_geometry_topology_identity(basis, grid)),
    ):
        if actual != getattr(state.identity, name):
            raise ValueError(f"stationary {name.replace('_', ' ')} mismatch")

    program = ExternalPointContraction(functional, "geometry")
    density = state.density[0] if contract.spin == "unpolarized" else state.density
    jets = basis.evaluate(grid.points, program.contract.ao_order)
    features = program.features(jets, density)
    gradient = features.get("gradient")
    point_gradient = (
        np.zeros((2, len(grid.points), 3)) if gradient is None else gradient
    )
    point_values = state._source.evaluate_xc_points(
        functional,
        features["rho"],
        point_gradient,
        features.get("tau"),
    )
    partials = program.geometry_from_cartesian_coefficients(
        jets,
        density,
        grid.weights,
        point_values["energy"],
        point_values["rho"],
        point_values["gradient"] if contract.family != "lda" else None,
        point_values["kinetic"] if contract.family == "mgga" else None,
        ao_atoms=_native_ao_atoms(basis),
        natom=basis.natom,
    )
    return FixedDensityXcGeometry(
        state_identity=state.identity,
        discrete_contract_identity=canonical_hash(
            {
                "schema": "generativeqc.stationary-scf-xc-geometry/v1",
                "functional": functional.identity,
                "regularization_identity": regularization_identity,
                "point_coefficients": (
                    "rho-gradient-kinetic-cartesian-v1"
                    if contract.family == "mgga"
                    else "rho-gradient-cartesian-v1"
                ),
                "generated_pullback": program.contract.identity,
            }
        ),
        basis_identity=basis.identity,
        geometry_identity=native_ao_geometry_identity(basis),
        grid_identity=grid.identity,
        topology_identity=xc_geometry_topology_identity(basis, grid),
        functional_identity=functional.identity,
        regularization_identity=regularization_identity,
        density_generation=state.identity.density_generation,
        partials=partials,
    )


def _fixed_density_xc_geometry(
    contract: typing.Any,
    state: typing.Any,
    functional: typing.Any,
    basis: typing.Any,
    grid: typing.Any,
) -> typing.Any:
    """Numerical diagnostic shared with the oracle tests; never authorize KS use.

    Only ``bind_generated_xc_geometry`` supplies the live-owner gate and returns
    a stationary result. This helper returns explicitly fixed-density partials.
    """
    contract._validate_arrays(state)
    if not isinstance(functional, FunctionalSpec):
        raise TypeError("expected a typed XC functional")
    if not isinstance(basis, NativeAO) or not isinstance(grid, ExplicitGrid):
        raise TypeError("stationary XC geometry requires NativeAO and ExplicitGrid")
    if functional.identity != state.identity.functional_identity:
        raise ValueError("stationary functional identity mismatch")
    if functional.spin != contract.spin:
        raise ValueError("stationary spin identity mismatch")
    family = (
        "lda"
        if functional.ingredients == ("rho",)
        else "mgga"
        if "tau" in functional.ingredients
        else "gga"
    )
    if family != contract.family:
        raise ValueError("stationary functional family mismatch")
    if state.identity.regularization_identity != xc_regularization_identity(functional):
        raise ValueError("stationary regularization identity mismatch")
    for name, actual in (
        ("basis_identity", basis.identity),
        ("geometry_identity", native_ao_geometry_identity(basis)),
        ("grid_identity", grid.identity),
        ("topology_identity", xc_geometry_topology_identity(basis, grid)),
    ):
        if actual != getattr(state.identity, name):
            raise ValueError(f"stationary {name.replace('_', ' ')} mismatch")

    program = ContractionProgram(functional, "geometry")
    density = state.density[0] if contract.spin == "unpolarized" else state.density
    partials = program.evaluate(
        basis.evaluate(grid.points, program.contract.ao_order),
        density,
        grid.weights,
        ao_atoms=_native_ao_atoms(basis),
        natom=basis.natom,
    )["geometry"]
    return FixedDensityXcGeometry(
        state_identity=state.identity,
        discrete_contract_identity=program.contract.identity,
        basis_identity=basis.identity,
        geometry_identity=native_ao_geometry_identity(basis),
        grid_identity=grid.identity,
        topology_identity=xc_geometry_topology_identity(basis, grid),
        functional_identity=functional.identity,
        regularization_identity=xc_regularization_identity(functional),
        density_generation=state.identity.density_generation,
        partials=partials,
    )


def _matrix(value: typing.Any, name: typing.Any) -> typing.Any:
    array = immutable(value)
    if np.iscomplexobj(value) or array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError(f"{name} must be one real square matrix")
    if not np.isfinite(array).all():
        raise ValueError(f"nonfinite {name}")
    return array


def _spin_matrices(
    value: typing.Any, spins: typing.Any, n: typing.Any, name: typing.Any
) -> typing.Any:
    array = immutable(value)
    if np.iscomplexobj(value) or array.shape != (spins, n, n):
        raise ValueError(f"{name} must contain every spin matrix")
    if not np.isfinite(array).all():
        raise ValueError(f"nonfinite {name}")
    if name in ("density", "Fock", "weighted density") and not np.allclose(
        array, array.swapaxes(-1, -2), atol=_ARRAY_TOLERANCE, rtol=0
    ):
        raise ValueError(f"{name} is not symmetric")
    return array


def _spin_vectors(
    value: typing.Any, spins: typing.Any, n: typing.Any, name: typing.Any
) -> typing.Any:
    array = immutable(value)
    if np.iscomplexobj(value) or array.shape != (spins, n):
        raise ValueError(f"{name} must contain every spin orbital")
    if not np.isfinite(array).all():
        raise ValueError(f"nonfinite {name}")
    return array
