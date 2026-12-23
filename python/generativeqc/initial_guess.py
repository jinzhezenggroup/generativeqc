"""Explicit bounded cold-start densities, separate from the immutable target model."""

from __future__ import annotations

import ctypes
import json
import math
import typing
from dataclasses import asdict, dataclass, replace

from generativeqc_compiler.dft.grid import GridSpec

from . import _native


@dataclass(frozen=True)
class InitialGuessSpec:
    """A bounded HF, coarse-LDA, MINAO, or native Modified Huckel cold start.

    HF/LDA retain the CPU FP64 all-electron restricted exact energy domain.
    MINAO is a zero-Fock occupied-ANO projection for all-electron H-Ar targets
    followed by a bounded metric-occupation admission step, and additionally
    admits CUDA restricted KS energy/force endpoints.
    Huckel additionally admits restricted CUDA RHF and CPU/CUDA DF HF/KS,
    using native CPU spherical atomic RHF and updated GWH assembly rather
    than an external reference-oracle provider.
    Existing explicit/imported/retained densities take precedence. Preparation
    never changes the target basis, grid, functional, precision or tolerances.
    A failed preliminary solve or exhausted preparation budget keeps the core
    guess; a failed seeded target gets one core retry. Allocation failures
    propagate. This is not an automatic profitability or ground-state claim.

    With no explicit cap, MINAO and Hückel reserve their checked shape-dependent
    numeric bounds; HF and LDA default to 256 MiB. This excludes allocator/object/
    runtime overhead and the target owner. ResourceBudget composes both host
    inventories.
    """

    kind: str = "hf"
    max_iterations: int = 32
    diis_history: int = 8
    energy_tolerance: float = 1e-6
    density_tolerance: float = 1e-4
    maximum_numeric_bytes: int | None = None
    grid: GridSpec | None = None

    def __post_init__(self) -> None:
        """Validate guess controls and resolve the admitted coarse grid for LDA."""
        if self.kind not in ("hf", "lda", "minao", "huckel"):
            raise ValueError(
                "initial guess kind must be 'hf', 'lda', 'minao', or 'huckel'"
            )
        for name, low, high in (
            ("max_iterations", 1, 64),
            ("diis_history", 1, 16),
        ):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer in [{low}, {high}]")
        cap = self.maximum_numeric_bytes
        if cap is None:
            if self.kind in ("hf", "lda"):
                object.__setattr__(self, "maximum_numeric_bytes", 256 << 20)
        elif type(cap) is not int or not 1 <= cap < 2**63:
            raise ValueError(
                f"maximum_numeric_bytes must be an integer in [1, {2**63 - 1}]"
            )
        for name in ("energy_tolerance", "density_tolerance"):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if self.kind in ("hf", "minao", "huckel"):
            if self.grid is not None:
                raise ValueError("HF/MINAO/Huckel initial guesses do not use a grid")
            return
        grid = GridSpec(8, 6, 12) if self.grid is None else self.grid
        if not isinstance(grid, GridSpec):
            raise TypeError("preliminary LDA grid must be a GridSpec")
        if (
            grid.version != 1
            or grid.element_radii
            or grid.partition_iterations != 3
            or grid.coincident_tolerance != 1e-12
            or not 2 <= grid.radial_points <= 32
            or not 2 <= grid.angular_polar <= 16
            or not 4 <= grid.angular_azimuth <= 32
        ):
            raise ValueError("preliminary LDA requires an admitted v1 coarse grid")
        object.__setattr__(self, "grid", grid)

    def to_payload(self) -> dict:
        """Return a versioned dictionary of the initial-guess controls."""
        return {"schema_version": 1, **asdict(self)}

    def native(
        self, *, automatic_cpu: bool = False
    ) -> _native.InitialGuessOptionsDescriptor:
        """Marshal controls; an admitted CPU default delegates per-item selection.

        Explicit policies keep their provider ID. Automatic execution requires
        positive native capability discovery and a MINAO or Huckel candidate.
        """
        if automatic_cpu and self.kind not in ("minao", "huckel"):
            raise ValueError(
                "automatic CPU execution requires a MINAO or Huckel candidate"
            )
        grid = self.grid
        return _native.InitialGuessOptionsDescriptor(
            ctypes.sizeof(_native.InitialGuessOptionsDescriptor),
            _native.ABI_VERSION,
            (
                {"minao": 4, "huckel": 6}[self.kind]
                if automatic_cpu
                else {"hf": 1, "lda": 2, "minao": 3, "huckel": 5}[self.kind]
            ),
            self.max_iterations,
            self.diis_history,
            self.energy_tolerance,
            self.density_tolerance,
            self._numeric_byte_limit(0),
            0 if grid is None else grid.radial_points,
            0 if grid is None else grid.angular_polar,
            0 if grid is None else grid.angular_azimuth,
        )

    def _numeric_byte_limit(self, required: int) -> int:
        """Zero in the descriptor defers the MINAO/Hückel default to topology."""
        return (
            required
            if self.maximum_numeric_bytes is None
            else self.maximum_numeric_bytes
        )


def require_initial_guess_library(library: object) -> None:
    query = getattr(library, "generativeqc_initial_guess_options_version", None)
    if query is None:
        raise NotImplementedError("native library lacks preliminary SCF support")
    query.argtypes, query.restype = [], ctypes.c_uint32
    if query() != 1:
        raise NotImplementedError("unsupported preliminary SCF schema")


def _initial_guess_precision(calculator: typing.Any) -> int:
    """Keep native MINAO/Huckel preparation strict for application-selected work.

    The application extension changes target arithmetic, not the seed
    provider. Ordinary AUTO retains its existing admission. This value is only
    for preparation policy queries; the target still receives AUTO controls.
    """
    options = getattr(calculator, "_ks_options", None)
    if (
        calculator._precision_mode == _native.PRECISION_AUTO
        and calculator._device_name == "cuda"
        and (
            getattr(calculator, "_application_precision_budget", None) is not None
            or (options is not None and options._precision_budget is not None)
            or getattr(calculator, "_fitted_gqc_rxn3c_auto", False)
        )
    ):
        return _native.PRECISION_FP64
    return calculator._precision_mode


def _automatic_policy_request(
    calculator: typing.Any,
    *,
    restricted: bool,
    has_ecp: bool,
    atomic_numbers: typing.Sequence[int] = (),
) -> _native.InitialGuessAutoPolicyDescriptor:
    """Marshal seed-model facts without deciding provider eligibility."""
    storage = (
        (ctypes.c_int32 * len(atomic_numbers))(*atomic_numbers)
        if atomic_numbers
        else None
    )
    return _native.InitialGuessAutoPolicyDescriptor(
        ctypes.sizeof(_native.InitialGuessAutoPolicyDescriptor),
        _native.ABI_VERSION,
        calculator._method,
        _native.BACKEND_CPU_REFERENCE
        if calculator._device_name == "cpu"
        else _native.BACKEND_CUDA,
        _initial_guess_precision(calculator),
        calculator._density_fitting_mode,
        int(restricted),
        int(has_ecp),
        storage,
        len(atomic_numbers),
    )


def _native_automatic_minao_eligible(
    calculator: typing.Any,
    *,
    restricted: bool,
    has_ecp: bool,
    atomic_numbers: typing.Sequence[int] = (),
    electron_count: int | None = None,
    multiplicity: int | None = None,
    kind: str = "minao",
) -> bool:
    """Marshal system facts to the selected native seed eligibility owner."""
    library = getattr(calculator, "_library", None)
    system_query = electron_count is not None or multiplicity is not None
    if system_query and (electron_count is None or multiplicity is None):
        raise ValueError("automatic system policy requires the complete population")
    version = 2 if kind == "huckel" else 1
    symbol = (
        f"generativeqc_initial_guess_auto_system_kind_v{version}"
        if system_query
        else f"generativeqc_initial_guess_auto_kind_v{version}"
    )
    query = getattr(library, symbol, None)
    if query is None:
        raise NotImplementedError(
            f"native automatic initial-guess policy lacks {symbol}"
        )
    request = _automatic_policy_request(
        calculator,
        restricted=restricted,
        has_ecp=has_ecp,
        atomic_numbers=atomic_numbers,
    )
    query.argtypes = [ctypes.POINTER(_native.InitialGuessAutoPolicyDescriptor)]
    if system_query:
        query.argtypes += [ctypes.c_int64, ctypes.c_uint32]
    query.argtypes += [ctypes.POINTER(ctypes.c_uint32)]
    query.restype = ctypes.c_int
    resolved = ctypes.c_uint32()
    arguments = [ctypes.byref(request)]
    if system_query:
        arguments += [electron_count, multiplicity]
    arguments += [ctypes.byref(resolved)]
    _native.check(library, query(*arguments))
    provider_id = 5 if kind == "huckel" else 3
    if resolved.value not in (0, provider_id):
        raise RuntimeError("unsupported native automatic initial-guess policy")
    return resolved.value == provider_id


def _uses_native_automatic_cpu(calculator: typing.Any) -> bool:
    """Read the CPU transport selected by the native default-policy query."""
    return getattr(calculator, "_native_automatic_initial_guess_kind", None) in (
        _native.INITIAL_GUESS_AUTO_CPU,
        _native.INITIAL_GUESS_AUTO_HUCKEL_CPU,
    )


def automatic_initial_guess_candidate(
    calculator: typing.Any, *, restricted: bool, has_ecp: bool
) -> tuple[InitialGuessSpec | None, int]:
    """Return the native-selected controls and transport; zero denotes Hcore."""
    library = calculator._library
    query = getattr(library, "generativeqc_initial_guess_default_kind_v1", None)
    if query is None:
        raise NotImplementedError(
            "native library lacks generativeqc_initial_guess_default_kind_v1; "
            "upgrade the library or pass initial_guess=None to select Hcore explicitly"
        )
    request = _automatic_policy_request(
        calculator, restricted=restricted, has_ecp=has_ecp
    )
    query.argtypes = [
        ctypes.POINTER(_native.InitialGuessAutoPolicyDescriptor),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    query.restype = ctypes.c_int
    selected = ctypes.c_uint32(2**32 - 1)
    _native.check(library, query(ctypes.byref(request), ctypes.byref(selected)))
    if not selected.value:
        return None, 0
    kinds = (
        {
            _native.INITIAL_GUESS_AUTO_CPU: "minao",
            _native.INITIAL_GUESS_AUTO_HUCKEL_CPU: "huckel",
        }
        if calculator._device_name == "cpu"
        else {
            _native.INITIAL_GUESS_MINAO: "minao",
            _native.INITIAL_GUESS_HUCKEL: "huckel",
        }
    )
    kind = kinds.get(selected.value)
    if kind is None:
        raise RuntimeError("unsupported native automatic initial-guess descriptor kind")
    return InitialGuessSpec(kind), selected.value


def read_initial_guess_diagnostic(
    library: object, handle: object, index: int | None = None
) -> dict | None:
    name = (
        "generativeqc_calculation_get_initial_guess_diagnostic"
        if index is None
        else "generativeqc_batch_get_initial_guess_diagnostic"
    )
    query = getattr(library, name, None)
    if query is None:
        return None
    prefix = [ctypes.c_void_p] if index is None else [ctypes.c_void_p, ctypes.c_uint32]
    query.argtypes = [*prefix, ctypes.POINTER(_native.InitialGuessDiagnosticDescriptor)]
    query.restype = ctypes.c_int
    out = _native.InitialGuessDiagnosticDescriptor(
        ctypes.sizeof(_native.InitialGuessDiagnosticDescriptor), _native.ABI_VERSION
    )
    status = (
        query(handle, ctypes.byref(out))
        if index is None
        else query(handle, index, ctypes.byref(out))
    )
    if status == _native.STATUS_NOT_IMPLEMENTED:
        return None
    _native.check(library, status)
    return decode_initial_guess_diagnostic(out)


def decode_initial_guess_diagnostic(
    out: _native.InitialGuessDiagnosticDescriptor,
) -> dict:
    """Decode a detached native initial-guess diagnostic descriptor."""
    outcomes = (
        "disabled",
        "existing_density",
        "used",
        "preparation_failed",
        "budget_skipped",
        "target_retried",
    )
    if out.requested_kind not in (1, 2, 3, 5) or out.outcome >= len(outcomes):
        raise RuntimeError("invalid initial-guess diagnostic")
    if not math.isfinite(out.preparation_seconds) or out.preparation_seconds < 0:
        raise RuntimeError("invalid preliminary SCF preparation time")
    return {
        "kind": {1: "hf", 2: "lda", 3: "minao", 5: "huckel"}[out.requested_kind],
        "outcome": outcomes[out.outcome],
        "work_counters_complete": bool(out.work_counters_complete),
        **{
            key: getattr(out, key)
            for key in (
                "preliminary_iterations",
                "preliminary_fock_builds",
                "target_attempts",
                "discarded_target_iterations",
                "discarded_target_fock_builds",
                "preparation_numeric_capacity",
                "preparation_seconds",
            )
        },
    }


# Exact occupied-ANO source primitive inventory for H-Ar (pinned MINAO table).
_MINAO_PRIMITIVES = (
    8,
    9,
    28,
    28,
    37,
    37,
    37,
    37,
    37,
    37,
    63,
    63,
    75,
    75,
    75,
    75,
    75,
    75,
)


def _minao_numeric_capacity(
    n: int, numbers: typing.Sequence[int], library: object | None = None
) -> int:
    """Query the loaded native owner or, explicitly offline, a reference bound.

    16 square matrices cover caller X/raw/output and validator/eigensolver
    copies. The remaining terms conservatively sum projection buffers, linear
    eigensolver arrays, AO/primitive/center inventories and bounded through-g
    overlap scratch. This is an upper bound, not measured whole-process memory.
    """
    from generativeqc_compiler.common.resources import byte_product, checked_bytes

    if type(n) is not int or not 1 <= n <= 2**63 - 1:
        raise ValueError("invalid MINAO target AO topology")
    if any(type(z) is not int or not 1 <= z <= 18 for z in numbers):
        raise ValueError("MINAO initial guess is currently qualified for H-Ar")
    if not numbers:
        raise ValueError("MINAO initial guess requires at least one atom")
    if library is not None:
        symbol = "generativeqc_resource_minao_numeric_capacity_v1"
        query = getattr(library, symbol, None)
        if query is None:
            raise NotImplementedError(f"native MINAO resource planning lacks {symbol}")
        query.argtypes = [
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        query.restype = ctypes.c_int
        atomic_numbers = (ctypes.c_int32 * len(numbers))(*numbers)
        result = ctypes.c_uint64()
        if query(n, atomic_numbers, len(numbers), ctypes.byref(result)) != 0:
            raise ValueError("native MINAO numeric capacity query rejected topology")
        return checked_bytes(int(result.value))
    # Library-free reference for offline capacity analysis; not an ABI fallback.
    source_n = checked_bytes(
        sum(
            1 if z <= 2 else 2 if z <= 4 else 5 if z <= 10 else 6 if z <= 12 else 9
            for z in numbers
        )
    )
    primitives = checked_bytes(sum(_MINAO_PRIMITIVES[z - 1] for z in numbers))
    doubles = checked_bytes(
        byte_product(16, n, n)
        + byte_product(2, n, source_n)
        + byte_product(8, n)
        + source_n
    )
    return checked_bytes(
        byte_product(8, doubles)
        + byte_product(512, checked_bytes(n + source_n))
        + byte_product(256, len(numbers))
        + byte_product(16, primitives)
        + 8192
    )


def initial_guess_for_systems(
    calculator: typing.Any, systems: typing.Any
) -> InitialGuessSpec | None:
    """Delegate CPU defaults per item and CUDA selection once per fleet.

    Native CPU automatic kinds resolve their provider or Hcore per prepared item.
    CUDA batches share an explicit descriptor, so an unsupported item
    keeps that whole batch on Hcore. Explicit choices remain fail-closed.
    """
    policy = calculator._initial_guess
    if policy is None or not getattr(calculator, "_automatic_initial_guess", False):
        return policy
    if systems is None:
        raise ValueError("automatic initial guess requires the target systems")
    if _uses_native_automatic_cpu(calculator):
        return policy
    from ._api_types import Atom
    from .ecp import resolve_ecp

    requests = []
    for system in systems:
        atoms = tuple(Atom.from_value(atom) for atom in system)
        core_electrons, ecp_terms = resolve_ecp(calculator._basis, atoms)
        requests.append(
            _automatic_policy_request(
                calculator,
                restricted=True,
                has_ecp=any(core_electrons) or bool(ecp_terms),
                atomic_numbers=tuple(atom.atomic_number for atom in atoms),
            )
        )
    if not requests:
        return policy
    library = calculator._library
    symbol = "generativeqc_initial_guess_auto_cuda_fleet_kind_v1"
    query = getattr(library, symbol, None)
    if query is None:
        raise NotImplementedError(
            f"native automatic initial-guess policy lacks {symbol}"
        )
    descriptor = _native.InitialGuessAutoPolicyDescriptor
    descriptors = (descriptor * len(requests))(*requests)
    query.argtypes = [
        ctypes.POINTER(descriptor),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    query.restype = ctypes.c_int
    selected = policy.native().kind
    resolved = ctypes.c_uint32(2**32 - 1)
    _native.check(
        library, query(descriptors, len(descriptors), selected, ctypes.byref(resolved))
    )
    if resolved.value not in (0, selected):
        raise RuntimeError("unsupported native automatic initial-guess policy")
    return policy if resolved.value else None


def _huckel_numeric_capacity(
    dimension: int, atomic_aos: int, atoms: int, primitives: int, diis_history: int
) -> int:
    """Portable reference bound for offline analysis.

    Current runtime planning queries the selected native library instead.
    Molecular assembly and strict seed admission are serialized. Sixteen FP64
    target matrices cover the larger fourteen-matrix admission peak, including
    eigenframe validation and both nested product temporaries. Atomic cache and
    serialized atomic integral/DIIS storage retain their separate allowances.
    """
    from generativeqc_compiler.common.resources import byte_product, checked_bytes

    if (
        any(
            type(value) is not int or value <= 0
            for value in (dimension, atoms, primitives)
        )
        or type(atomic_aos) is not int
        or atomic_aos < 0
    ):
        raise ValueError("invalid Huckel target/atomic topology")
    return checked_bytes(
        (16 << 20)
        + byte_product(16 * 8, dimension, dimension)
        + byte_product(24, atomic_aos, atomic_aos, atomic_aos, atomic_aos)
        + byte_product(8, atomic_aos, atomic_aos, 200 + 2 * diis_history)
        + byte_product(512, dimension + atoms)
        + byte_product(128, primitives)
    )


def _huckel_preparation_capacity(
    dimension: int,
    atoms: typing.Sequence[typing.Any],
    shells: typing.Sequence[typing.Any],
    representation: str,
    diis_history: int,
    library: object | None,
) -> int:
    """Query native occupied-channel counts and preparation capacity together.

    Only topology is marshalled; coordinates and scientific arrays stay out of
    resource estimation. A runtime with a missing or rejecting query cannot
    borrow the capacity formula reserved for library-free analysis.
    """
    from generativeqc_compiler.common.resources import checked_bytes

    if library is None:
        atomic_aos = [0] * len(atoms)
        for shell in shells:
            number = atoms[shell.atom_index].atomic_number
            if shell.angular_momentum == 0 or (
                shell.angular_momentum == 1 and number >= 5
            ):
                atomic_aos[shell.atom_index] += 2 * shell.angular_momentum + 1
        return _huckel_numeric_capacity(
            dimension,
            max(atomic_aos),
            len(atoms),
            sum(len(shell.primitives) for shell in shells),
            diis_history,
        )
    symbol = "generativeqc_resource_huckel_numeric_capacity_v1"
    query = getattr(library, symbol, None)
    if query is None:
        raise NotImplementedError(f"native Huckel resource planning lacks {symbol}")
    if (
        not atoms
        or not shells
        or len(atoms) > 2**32 - 1
        or representation not in ("cartesian", "spherical")
        or type(diis_history) is not int
        or not 1 <= diis_history <= 16
        or any(not 1 <= atom.atomic_number <= 18 for atom in atoms)
        or any(
            not 0 <= shell.atom_index < len(atoms)
            or not 0 <= shell.angular_momentum <= 2**32 - 1
            for shell in shells
        )
    ):
        raise ValueError("invalid native Huckel capacity topology or controls")
    query.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    query.restype = ctypes.c_int
    numbers = (ctypes.c_int32 * len(atoms))(*(atom.atomic_number for atom in atoms))
    owners = (ctypes.c_uint32 * len(shells))(*(shell.atom_index for shell in shells))
    angular = (ctypes.c_uint32 * len(shells))(
        *(shell.angular_momentum for shell in shells)
    )
    primitives = (ctypes.c_uint64 * len(shells))(
        *(len(shell.primitives) for shell in shells)
    )
    result = ctypes.c_uint64()
    if query(
        numbers,
        len(atoms),
        owners,
        angular,
        primitives,
        len(shells),
        _native.BASIS_SPHERICAL
        if representation == "spherical"
        else _native.BASIS_CARTESIAN,
        diis_history,
        ctypes.byref(result),
    ):
        raise ValueError("native Huckel numeric capacity query rejected topology")
    if not result.value:
        raise ValueError("native Huckel numeric capacity query returned an empty bound")
    return checked_bytes(int(result.value))


class _PreliminaryShellShape(ctypes.Structure):
    """Atom-local topology needed only for native Hückel channel counting."""

    _fields_ = [
        ("atom_index", ctypes.c_size_t),
        ("angular_momentum", ctypes.c_uint),
        ("primitives", ctypes.c_size_t),
    ]


def _with_native_cpu_preliminary_resources(
    request: typing.Any,
    calculator: typing.Any,
    systems: typing.Any,
    policy: InitialGuessSpec,
    schedule: dict,
) -> typing.Any | None:
    """Use the runtime's per-item layout without constructing native handles.

    The automatic query resolves the provider and its layout together.
    Selected Direct and fitted CPU runtimes require their composed inventory,
    so a missing ABI cannot change the plan to a separate leaf quote. Offline
    planning and other providers keep their own sizing contracts; rejected or
    malformed receipts never restart sizing.
    """
    if (
        calculator._library is None
        or request.identity.backend != "cpu"
        or request.identity.precision != "fp64"
    ):
        return None
    direct_owner = request.identity.provider in (
        "native-hf-direct-v1",
        "native-ks-direct-v1",
    )
    fitted_owner = request.identity.provider in (
        "native-hf-df-v1",
        "native-ks-fitted-v1",
    )
    fitted_huckel = fitted_owner and policy.kind == "huckel"
    if (
        calculator._density_fitting_mode != _native.DENSITY_FITTING_NONE
        and not fitted_huckel
    ):
        return None
    cpu_owner = direct_owner or fitted_huckel
    automatic = getattr(calculator, "_automatic_initial_guess", False)
    if automatic and (not cpu_owner or not _uses_native_automatic_cpu(calculator)):
        return None
    version = 2 if automatic else 1
    symbol = f"generativeqc_resource_preliminary_cpu_shape_v{version}"
    query = getattr(calculator._library, symbol, None)
    if query is None:
        if cpu_owner:
            raise NotImplementedError(f"CPU preliminary inventory requires {symbol}")
        return None
    from generativeqc_compiler.common.resources import (
        ResourceEstimate,
        byte_product,
        checked_bytes,
    )

    items = json.loads(request.identity.topology)["items"]
    if len(items) != len(systems):
        raise ValueError("CPU preliminary inventory topology does not match the batch")
    selected = None
    if policy.kind == "huckel":
        from ._api_types import Atom
        from .basis import BasisSet
        from .calculator import _snapshot_basis

        selected = _snapshot_basis(calculator._basis, calculator._representation_name)

    query.argtypes = [
        ctypes.POINTER(_native.InitialGuessOptionsDescriptor),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_size_t,
        ctypes.POINTER(_PreliminaryShellShape),
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    if automatic:
        query.argtypes += [ctypes.c_uint32]
    query.argtypes += [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    query.restype = ctypes.c_int
    descriptor = policy.native(automatic_cpu=automatic)
    provider = 5 if policy.kind == "huckel" else 3
    retained = workspace = 0
    decisions = []
    resolved_kinds = []
    for system, item in zip(systems, items, strict=True):
        orbital, electrons = item["orbital"], item["electrons"]
        numbers = (ctypes.c_int32 * len(electrons["atomic_numbers"]))(
            *electrons["atomic_numbers"]
        )
        shape = (ctypes.c_uint64 * 5)(
            *(
                orbital[key]
                for key in (
                    "nbf",
                    "cartesian_nbf",
                    "shells",
                    "primitives",
                    "maximum_angular",
                )
            )
        )
        rows, shell_count = None, 0
        if policy.kind == "huckel":
            shells = (
                selected.shells_for(tuple(Atom.from_value(atom) for atom in system))
                if isinstance(selected, BasisSet)
                else selected
            )
            shell_count = len(shells)
            rows = (_PreliminaryShellShape * shell_count)(
                *(
                    (shell.atom_index, shell.angular_momentum, len(shell.primitives))
                    for shell in shells
                )
            )
        size = 6 if automatic else 5
        values = (ctypes.c_uint64 * size)(*([2**64 - 1] * size))
        if query(
            ctypes.byref(descriptor),
            shape,
            len(shape),
            numbers,
            len(numbers),
            rows,
            shell_count,
            _native.BASIS_SPHERICAL
            if orbital["representation"] == "spherical"
            else _native.BASIS_CARTESIAN,
            electrons["electron_count"],
            electrons["multiplicity"],
            any(electrons["ecp_core_electrons"]) or bool(orbital.get("ecp_terms")),
            *((item["spins"],) if automatic else ()),
            values,
            len(values),
        ):
            raise ValueError(
                "native CPU preliminary inventory rejected topology or policy"
            )
        required, cap, seed, scratch, decision, *kind = map(checked_bytes, values)
        if cap != policy._numeric_byte_limit(required) or (
            (
                decision == 0
                and (
                    not 0 < required <= cap
                    or seed != byte_product(8, orbital["nbf"], orbital["nbf"])
                    or checked_bytes(seed + scratch) < required
                )
            )
            or (decision == 1 and (required <= cap or seed or scratch))
            or (decision == 2 and (policy.kind != "lda" or required or seed or scratch))
            or (decision == 3 and (not automatic or required or seed or scratch))
            or decision not in (0, 1, 2, 3)
            or (automatic and kind != [0 if decision == 3 else provider])
        ):
            raise ValueError(
                "native CPU preliminary inventory returned an inconsistent layout"
            )
        retained = checked_bytes(retained + seed)
        workspace = max(workspace, scratch)
        decisions.append(decision)
        resolved_kinds.extend(kind)

    if automatic:
        schedule = {
            **schedule,
            "initial_guess_execution": "native-auto-cpu-v1",
            "initial_guess_resolved_kinds": resolved_kinds,
        }
    identity = replace(
        request.identity,
        schedule=json.dumps(
            {
                **schedule,
                "initial_guess_inventory": f"native-cpu-direct-preliminary-v{version}",
                "initial_guess_dispositions": decisions,
            },
            sort_keys=True,
        ),
    )
    extra = (
        (
            ResourceEstimate(
                f"all retained {policy.kind.upper()} cold seeds",
                retained,
                "pageable",
                0,
                0,
            ),
            ResourceEstimate(
                "largest serialized CPU preliminary workspace",
                workspace,
                "pageable",
                0,
                0,
            ),
        )
        if retained or workspace
        else ()
    )
    return replace(
        request,
        identity=identity,
        candidates=tuple(
            replace(candidate, estimates=(*candidate.estimates, *extra))
            for candidate in request.candidates
        ),
    )


def with_initial_guess_resources(
    request: typing.Any,
    calculator: typing.Any,
    systems: typing.Any,
    charges: typing.Any,
    multiplicities: typing.Any,
) -> typing.Any:
    """Conservatively overlap the existing target and preparation inventories.

    There is no second resource planner or uncharged memory allowance. Reserving
    both complete inventories may overestimate serialized/transient overlap,
    but cannot hide a preliminary owner behind the target's declared budget.
    """
    policy = initial_guess_for_systems(calculator, systems)
    if policy is None:
        return request
    # Preliminary capacity cannot repair a missing base allocation contract.
    if request.unsupported_reason is not None:
        return request
    schedule = {
        **json.loads(request.identity.schedule),
        "initial_guess": policy.to_payload(),
    }
    identity = replace(request.identity, schedule=json.dumps(schedule, sort_keys=True))
    if schedule.get("cuda_hf_fleet_composition") == "native-prepared-direct":
        # The prepared native owner already charges the selected cold guess
        # against the same stage as its other serialized scratch.
        return replace(request, identity=identity)
    # A missing target inventory stays unsupported; do not query its
    # preliminary owner's policy or replace the target's diagnostic.
    if not request.candidates:
        return replace(request, identity=identity)
    native = _with_native_cpu_preliminary_resources(
        request, calculator, systems, policy, schedule
    )
    if native is not None:
        return native
    if policy.kind == "huckel":
        from generativeqc_compiler.common.resources import (
            ResourceEstimate,
            byte_product,
            checked_bytes,
        )

        from ._api_types import Atom
        from .basis import BasisSet
        from .calculator import _snapshot_basis

        items = json.loads(request.identity.topology)["items"]
        if len(items) != len(systems):
            raise ValueError("Huckel topology does not match the batch")
        selected = _snapshot_basis(calculator._basis, calculator._representation_name)
        retained = 0
        largest_workspace = 0
        automatic_cpu = _uses_native_automatic_cpu(calculator)
        resolved_kinds = []
        for system, item in zip(systems, items, strict=True):
            atoms = tuple(Atom.from_value(atom) for atom in system)
            if automatic_cpu:
                electrons = item["electrons"]
                admitted = _native_automatic_minao_eligible(
                    calculator,
                    restricted=electrons["multiplicity"] == 1,
                    has_ecp=any(electrons["ecp_core_electrons"])
                    or bool(item["orbital"].get("ecp_terms", 0)),
                    atomic_numbers=tuple(atom.atomic_number for atom in atoms),
                    electron_count=electrons["electron_count"],
                    multiplicity=electrons["multiplicity"],
                    kind="huckel",
                )
                resolved_kinds.append(5 if admitted else 0)
                if not admitted:
                    continue
            if any(not 1 <= atom.atomic_number <= 18 for atom in atoms):
                return replace(
                    request,
                    identity=identity,
                    candidates=(),
                    unsupported_reason="Huckel initial guess is currently qualified for H-Ar",
                )
            shells = (
                selected.shells_for(atoms)
                if isinstance(selected, BasisSet)
                else selected
            )
            dimension = item["orbital"]["nbf"]
            seed = byte_product(8, dimension, dimension)
            capacity = _huckel_preparation_capacity(
                dimension,
                atoms,
                shells,
                calculator._representation_name,
                policy.diis_history,
                calculator._library,
            )
            if capacity > policy._numeric_byte_limit(capacity):
                continue
            retained = checked_bytes(retained + seed)
            largest_workspace = max(largest_workspace, capacity - seed)
        if automatic_cpu:
            schedule["initial_guess_execution"] = "native-auto-huckel-cpu-v1"
            schedule["initial_guess_resolved_kinds"] = resolved_kinds
            identity = replace(
                request.identity, schedule=json.dumps(schedule, sort_keys=True)
            )
            if not retained:
                return replace(request, identity=identity)
        extra = (
            ResourceEstimate(
                "all retained Huckel cold seeds", retained, "pageable", 0, 0
            ),
            ResourceEstimate(
                "largest serialized Huckel preparation workspace",
                largest_workspace,
                "pageable",
                0,
                0,
            ),
        )
        return replace(
            request,
            identity=identity,
            candidates=tuple(
                replace(candidate, estimates=(*candidate.estimates, *extra))
                for candidate in request.candidates
            ),
        )
    if policy.kind == "minao":
        from generativeqc_compiler.common.resources import ResourceEstimate

        items = json.loads(request.identity.topology)["items"]
        if len(items) != len(systems):
            raise ValueError("MINAO topology does not match the batch")
        retained = 0
        largest_workspace = 0
        automatic_cpu = _uses_native_automatic_cpu(calculator)
        resolved_kinds = []
        for item in items:
            numbers = item["electrons"]["atomic_numbers"]
            if automatic_cpu:
                electrons = item["electrons"]
                admitted = _native_automatic_minao_eligible(
                    calculator,
                    restricted=True,
                    has_ecp=any(electrons["ecp_core_electrons"])
                    or bool(item["orbital"].get("ecp_terms", 0)),
                    atomic_numbers=numbers,
                    electron_count=electrons["electron_count"],
                    multiplicity=electrons["multiplicity"],
                )
                resolved_kinds.append(3 if admitted else 0)
                if not admitted:
                    continue
            if any(type(z) is not int or z < 1 or z > 18 for z in numbers):
                return replace(
                    request,
                    identity=identity,
                    candidates=(),
                    unsupported_reason="MINAO initial guess is currently qualified for H-Ar",
                )
            n = item["orbital"]["nbf"]
            if type(n) is not int or n <= 0:
                raise ValueError("invalid MINAO target AO topology")
            from generativeqc_compiler.common.resources import (
                byte_product,
                checked_bytes,
            )

            seed = byte_product(8, n, n)
            # The same complete preparation bound is used by native admission.
            # One output matrix is retained separately for every batch member;
            # preparation is serialized, so only the largest remainder is live.
            capacity = _minao_numeric_capacity(n, numbers, calculator._library)
            if capacity > policy._numeric_byte_limit(capacity):
                continue
            retained = checked_bytes(retained + seed)
            largest_workspace = max(largest_workspace, capacity - seed)
        if automatic_cpu:
            schedule["initial_guess_execution"] = "native-auto-cpu-v1"
            schedule["initial_guess_resolved_kinds"] = resolved_kinds
            identity = replace(
                request.identity, schedule=json.dumps(schedule, sort_keys=True)
            )
            if not retained:
                return replace(request, identity=identity)
        extra = (
            ResourceEstimate(
                "all retained MINAO cold seeds", retained, "pageable", 0, 0
            ),
            ResourceEstimate(
                "largest serialized MINAO projection workspace",
                largest_workspace,
                "pageable",
                0,
                0,
            ),
        )
        return replace(
            request,
            identity=identity,
            candidates=tuple(
                replace(c, estimates=(*c.estimates, *extra)) for c in request.candidates
            ),
        )
    if policy.kind == "lda":
        # The native provider declines >f before constructing a source owner.
        # Use the target's already validated, ordered topology rather than
        # constructing an inadmissible KS inventory or swallowing its errors.
        items = json.loads(request.identity.topology)["items"]
        if len(items) != len(systems):
            raise ValueError("preliminary SCF topology does not match the batch")
        angular = [item["orbital"]["maximum_angular"] for item in items]
        if any(type(value) is not int or value < 0 for value in angular):
            raise ValueError("invalid preliminary SCF angular topology")
        eligible = [i for i, value in enumerate(angular) if value <= 3]
        if not eligible:
            return replace(request, identity=identity)
        systems = tuple(systems[i] for i in eligible)
        charges = tuple(items[i]["electrons"]["ionic_charge"] for i in eligible)
        multiplicities = tuple(items[i]["electrons"]["multiplicity"] for i in eligible)
    common = {
        "basis": calculator._basis,
        "basis_representation": calculator._representation_name,
        "backend": "cpu",
        "precision": "fp64",
        "charges": charges,
        "multiplicities": multiplicities,
        "diis_history": policy.diis_history,
        "max_iterations": policy.max_iterations,
        "energy_tolerance": policy.energy_tolerance,
        "density_tolerance": policy.density_tolerance,
        "screening_tolerance": 1e-12,
        "library": calculator._library,
        "name": "preliminary-scf",
    }
    if policy.kind == "hf":
        from .resources_hf import hf_resource_request

        preliminary = hf_resource_request(systems, method="rhf", **common)
    else:
        from .ks import KsOptions
        from .resources_ks import ks_resource_request

        preliminary = ks_resource_request(
            systems, method="lda-rks", ks_options=KsOptions(grid=policy.grid), **common
        )
    if not preliminary.candidates:
        return replace(
            request,
            identity=identity,
            candidates=(),
            unsupported_reason=preliminary.unsupported_reason,
            infeasible_reason=preliminary.infeasible_reason,
        )
    if len(preliminary.candidates) != 1:
        raise NotImplementedError(
            "preliminary SCF requires one explicit CPU resource provider"
        )
    extra = tuple(
        replace(e, name=f"preliminary {e.name}")
        for e in preliminary.candidates[0].estimates
    )
    return replace(
        request,
        identity=identity,
        candidates=tuple(
            replace(c, estimates=(*c.estimates, *extra)) for c in request.candidates
        ),
        scope_exclusions=tuple(
            dict.fromkeys((*request.scope_exclusions, *preliminary.scope_exclusions))
        ),
    )
