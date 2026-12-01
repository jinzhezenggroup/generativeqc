"""Numeric capacity contract for the bounded CPU stationary force consumer.

The native SCF owner is reserved by resources_ks. This inventory covers the
additional AO owner, snapshot/export copies, derivative provider and generated
consumer staging. Python/compiler objects, loaded code, BLAS/runtime internals
and allocator overhead are excluded; this is not a process RSS bound.
"""

import ctypes
import typing

from generativeqc_compiler.common.resources import checked_bytes
from generativeqc_compiler.integral.first_derivative_schedule import (
    DISPATCH_ROWS,
    DISPATCH_WIDTH,
)
from generativeqc_compiler.integral.weighted_eri_inputs import PRIMITIVE_RANGE_RECORD

from .basis import BasisSet

CPU_FORCE_HOST_CAP = 256 << 20
CPU_MIXED_DF_INTEGRAL_TERMS = 512
CPU_DF_FORCE_PRIMITIVE_CAP = 32_000_000
CPU_DIRECT_SEMILOCAL_FORCE_METHODS = frozenset(
    ("lda-rks", "pbe-rks", "lda-uks", "pbe-uks")
)
_INVENTORY_BLOCKS = (
    "snapshot_and_ao",
    "xc_tiles",
    "integral_staging",
    "range_exchange_providers",
    "component_dispatch",
    "tensor_and_grid_arenas",
    "ecp_provider",
    "ecp_export_and_contraction",
    "nonlocal_force",
)


def qualified_all_electron_basis(basis: typing.Any) -> bool:
    """Bound direct CPU semilocal promotion to all-electron s/p/d bases."""
    if isinstance(basis, BasisSet):
        if any(element.ecp_core_electrons for element in basis.elements):
            return False
        shells = (shell for element in basis.elements for shell in element.shells)
    else:
        try:
            shells = iter(basis)
        except TypeError:
            return False
    return all(shell.angular_momentum <= 2 for shell in shells)


def qualified_direct_semilocal_context(calculator: typing.Any) -> bool:
    """One admission predicate for the optional all-electron CPU force owner."""
    from . import _native

    options = calculator._ks_options
    if options is None:
        return False
    automatic_name = calculator._automatic_libxc_name
    if automatic_name is None:
        supported_method = calculator._method_name in CPU_DIRECT_SEMILOCAL_FORCE_METHODS
    else:
        # The live point provider supplies E/vrho/gradient/vtau to the common
        # geometry pullback. Its carrier name is not scientific force identity.
        plan = options.execution_plan
        functional = plan.semilocal.functional if plan.semilocal else None
        supported_method = (
            functional is not None
            and functional.components == ((automatic_name, 1),)
            and functional.ingredients
            in (("rho",), ("rho", "sigma"), ("rho", "sigma", "tau"))
            and len(options.method_ir.primitives) == 1
            and not plan.exchange
            and calculator._precision_mode == _native.PRECISION_FP64
        )

    return (
        calculator._device_name == "cpu"
        and supported_method
        and calculator._density_fitting_mode == _native.DENSITY_FITTING_NONE
        and calculator._dispersion_method_ir is None
        and options.coefficients == (1.0, 1.0, 0.0)
        and options.execution_plan.nonlocal_correlation is None
        and qualified_all_electron_basis(calculator._basis)
    )


def qualified_basis(basis: typing.Any) -> bool:
    """CPU promotion is specific to s/p/d ECP records, including their fragments."""
    return (
        isinstance(basis, BasisSet)
        and any(element.ecp_core_electrons for element in basis.elements)
        and all(
            shell.angular_momentum <= 2
            for element in basis.elements
            for shell in element.shells
        )
    )


def cpu_direct_integral_reservation(
    source: typing.Any, atom_count: int
) -> tuple[int | None, int]:
    """Quote the live Direct owner and its publication for native force execution."""
    from generativeqc_compiler.method import (
        NonlocalCorrelationPrimitive,
        RangeSeparatedExchangePrimitive,
    )

    if (
        source.backend != "cpu"
        or getattr(source, "density_fitted", False)
        or any(
            isinstance(
                primitive,
                (RangeSeparatedExchangePrimitive, NonlocalCorrelationPrimitive),
            )
            for primitive in source.method_ir.primitives
        )
    ):
        return None, 0
    quote = getattr(source, "cpu_direct_integral_source_capacity", None)
    capacity = quote() if callable(quote) else None
    if capacity is None:
        return None, 0
    # Caller output, immutable copy, and the four work/two bound words.
    publication_bytes = (2 * 4 * 3 * atom_count + 6) * 8
    return capacity, capacity + publication_bytes


def cpu_force_inventory(
    basis: typing.Any,
    *,
    grid_points: int,
    ecp_terms: int,
    nonlocal_correlation: bool = False,
    tile_points: int = 256,
    primitive_tile: int = 128,
    integral_terms: int = 32,
    range_exchange_sources: int = 0,
    native_fitted_integrals: bool = False,
    direct_integral_source_bytes: int = 0,
    library: typing.Any = None,
) -> dict[str, int]:
    """Read simultaneous native blocks and an optional token-bound Direct quote."""
    from . import _native

    if type(range_exchange_sources) is not int or range_exchange_sources < 0:
        raise ValueError("CPU force range-exchange source count must be 0, 1, or 2")
    if (
        type(direct_integral_source_bytes) is not int
        or direct_integral_source_bytes < 0
    ):
        raise ValueError("CPU Direct integral source reservation must be nonnegative")
    owner = _native.load_library(device="cpu") if library is None else library
    query = getattr(
        owner, "generativeqc_resource_ks_cpu_compat_force_inventory_v1", None
    )
    if query is None:
        raise NotImplementedError("native library lacks the CPU force inventory")
    query.argtypes = [
        *([ctypes.c_size_t] * 6),
        ctypes.c_uint,
        *([ctypes.c_size_t] * 4),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
    ]
    query.restype = ctypes.c_int
    angular = {shell.angular_momentum for shell in basis.shells}
    sp_shells = int(0 in angular) | (int(1 in angular) << 1)
    output = (ctypes.c_uint64 * len(_INVENTORY_BLOCKS))()
    maximum_size = ctypes.c_size_t(-1).value

    def size(value: int, label: str) -> int:
        """Check the portable byte width and the selected ABI's input width."""
        if checked_bytes(value, f"CPU force {label}") > maximum_size:
            raise ValueError(f"CPU force {label} exceeds the native size width")
        return value

    status = query(
        size(basis.nao, "AOs"),
        size(basis.natom, "atoms"),
        size(basis.nprimitive, "primitives"),
        size(grid_points, "grid points"),
        size(ecp_terms, "ECP terms"),
        size(max(angular, default=0), "angular momentum"),
        sp_shells,
        size(tile_points, "tile points"),
        size(primitive_tile, "primitive tile"),
        size(integral_terms, "integral terms"),
        size(range_exchange_sources, "range-exchange source count"),
        bool(native_fitted_integrals),
        bool(nonlocal_correlation),
        DISPATCH_ROWS * DISPATCH_WIDTH,
        PRIMITIVE_RANGE_RECORD.size,
        output,
        len(output),
    )
    if status == 2:
        raise ValueError("CPU force range-exchange source count must be 0, 1, or 2")
    if status == 3:
        raise NotImplementedError(
            "CPU stationary force resources do not cover this angular momentum"
        )
    if status == 5:
        raise ValueError("CPU public force grid point work budget exceeded")
    if status == 6:
        raise ValueError("CPU stationary force byte capacity overflow")
    if status != 0:
        raise RuntimeError(f"native CPU force inventory failed ({status})")
    inventory = dict(zip(_INVENTORY_BLOCKS, output, strict=True))
    if direct_integral_source_bytes:
        size(direct_integral_source_bytes, "Direct integral sources")
        inventory["direct_integral_sources"] = direct_integral_source_bytes
    return inventory
