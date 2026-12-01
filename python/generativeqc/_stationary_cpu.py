"""Complete bounded CPU RKS/UKS gradient diagnostic for issue #163 B2/B3.

SCF state, AO jets, XC point coefficients and generated integral derivatives
execute natively. The explicit native selector also compiles TensorIR weights/
reduction, local AO pullbacks and Becke adjoints from their existing graphs.
Python orchestration and NumPy BLAS/map reductions remain host boundaries.
The reference selector retains interpreter execution for A/B diagnostics. The
public CPU ECP wrapper selects native execution with additional byte admission.
"""

import ctypes as ct
import os
import tempfile
import typing
from dataclasses import dataclass
from itertools import islice, product
from pathlib import Path
from types import MappingProxyType

import numpy as np
from generativeqc_compiler.common.arrays import immutable
from generativeqc_compiler.common.cpp_adapter import CppCompilerAdapter
from generativeqc_compiler.common.native_runtime import compile_runtime
from generativeqc_compiler.common.paths import asset_path
from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.dft.nonlocal_integration import (
    FixedDensityNonlocalCorrelation,
)
from generativeqc_compiler.integral.ecp_policy import (
    COARSE_POLAR_POINTS,
    COARSE_RADIAL_POINTS,
    REFINED_POLAR_POINTS,
    REFINED_RADIAL_POINTS,
)
from generativeqc_compiler.integral.first_derivative_native import (
    emit_first_derivative_cpu,
)
from generativeqc_compiler.method.nonlocal_correlation import (
    NonlocalCorrelationPrimitive,
)
from generativeqc_compiler.method.spec import RangeSeparatedExchangePrimitive
from generativeqc_compiler.method.stationary_gradient import (
    SCF_POINT_MODEL,
    StationaryGradientPlan,
    StationaryMeanField,
)
from generativeqc_compiler.tensor import execute
from generativeqc_compiler.tensor.cpu import NativeTensorProgram
from generativeqc_compiler.xc.contractions import (
    ExternalPointContraction,
)
from generativeqc_compiler.xc.grid_native import NativeGridContraction
from generativeqc_compiler.xc.grid_response import partition_response
from generativeqc_compiler.xc.libxc_work import LIBXC_WORK_DOMAIN
from generativeqc_compiler.xc.native import NativeContractionProgram

from ._cpu_force_reduction import packaged_force_reduction
from ._dft_gradient import (
    StationaryDerivativeContract,
    _native_ao_atoms,
    native_ao_geometry_identity,
)
from ._snapshot_grid_wire import NativeSnapshotGrid, snapshot_grid_point_count
from ._stationary_rsh_cpu import RangeExchangeExecutor
from .ks import uses_molecular_nonlocal_domain
from .nonlocal_runtime import NativeNonlocalPairProvider


@dataclass(frozen=True)
class DiagnosticStationaryGradient:
    """Transactional detached evidence; units are Eh/bohr, sign is gradient."""

    gradient: np.ndarray
    components: object
    plan_identity: str
    state_identity: object
    work: object
    execution: str = "native-cpu-primitives/compiler-interpreter-diagnostic-v1"


def _xc_gradient_argument(
    features: typing.Mapping[str, typing.Any], point_count: int
) -> typing.Any:
    """Reuse gradient jets; create zero fallback only when the key is absent.

    Python evaluates the default expression of dict.get eagerly, previously
    allocating an unused zero tensor on every GGA/MGGA point tile.
    Present keys, even a value of None, keep their original semantics.
    """
    if "gradient" in features:
        return features["gradient"]
    return np.zeros((2, point_count, 3))


def _publish_source(path: typing.Any, source: typing.Any) -> None:
    """Publish complete immutable compiler input before hashing or compilation.

    Concurrent calls may reuse a cache. Never truncate a hash-named source
    while another call is hashing/compiling it; the shared artifact cache
    assumes that its input is stable for the entire compilation.
    """
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=".stationary-source-",
            suffix=".cpp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(source)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _compile_primitive_library(
    source: str, cache: str | Path, compiler: CppCompilerAdapter
) -> tuple[ct.CDLL, typing.Any]:
    """Revalidate source, transitive headers, compiler and binary on every load."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (canonical_hash(source) + ".cpp")
    _publish_source(path, source)
    headers = tuple(
        asset_path("src/integrals/" + name)
        for name in (
            "first_derivative_runtime.hpp",
            "eri_geometry.hpp",
            "range_moments.hpp",
        )
    )
    artifact = compile_runtime(
        compiler,
        cache,
        path,
        headers=headers,
        options=("-ffp-contract=off", f"-I{headers[0].parents[1]}"),
    )
    library = ct.CDLL(str(artifact.library))
    call = library.generativeqc_first_derivative_cpu
    call.argtypes = [
        ct.c_uint,
        ct.POINTER(ct.c_double),
        ct.c_size_t,
        ct.POINTER(ct.c_double),
    ]
    call.restype = ct.c_int
    return library, call


class _PrimitiveExecutor:
    """Compile finite requested component coverage and stream fixed-size records.

    The common compiler cache verifies source, transitive headers and binary.
    The first integration deliberately admits s/p bases only to bound generated
    code size. Wider component/subset scheduling is separate qualification work.
    """

    def __init__(
        self,
        basis: typing.Any,
        cache: typing.Any,
        primitive_tile: typing.Any,
        compiler: typing.Any,
    ) -> None:
        if any(shell.angular_momentum > 1 for shell in basis.shells):
            raise NotImplementedError(
                "complete CPU gradient diagnostic supports s/p bases only"
            )
        start = 3 * basis.natom
        self.primitives = basis.packed[start : start + 2 * basis.nprimitive].reshape(
            -1, 2
        )
        self.aos = basis.packed[start + 2 * basis.nprimitive :].reshape(-1, 16)
        self.centers = basis.packed[:start].reshape(-1, 3)
        self.components = tuple(
            "".join(
                axis * int(power) for axis, power in zip("xyz", r[4:7], strict=True)
            )
            for r in self.aos
        )
        if any(int(r[3]) != 1 for r in self.aos):
            raise NotImplementedError(
                "this diagnostic requires single-component public AOs"
            )
        domain = sorted(set(self.components))
        requests = [
            (op, c)
            for op in ("overlap", "kinetic", "nuclear_attraction")
            for c in product(domain, repeat=2)
        ]
        requests += [("four_center_eri", c) for c in product(domain, repeat=4)]
        requests += [("nuclear", ())]
        self.kinds = {key: i for i, key in enumerate(requests)}
        source = emit_first_derivative_cpu(tuple(requests))
        self.library, self.call = _compile_primitive_library(source, cache, compiler)
        self.buffer = np.zeros((primitive_tile, 17))
        self.records = 0

    def _run(self, kind: typing.Any, count: typing.Any) -> typing.Any:
        out = np.empty((4, 3))
        if self.call(
            kind,
            self.buffer.ctypes.data_as(ct.POINTER(ct.c_double)),
            count,
            out.ctypes.data_as(ct.POINTER(ct.c_double)),
        ):
            raise ArithmeticError("generated CPU integral derivative failed")
        self.records += count
        return out

    def integral(
        self,
        operator: typing.Any,
        indices: typing.Any,
        weight: typing.Any,
        nucleus: typing.Any = None,
    ) -> typing.Any:
        """Contract primitive normalization before publishing center derivatives."""
        rows = self.aos[list(indices)]
        rank = len(indices)
        owners = [int(r[0]) for r in rows]
        if nucleus is not None:
            owners.append(nucleus)
        self.buffer.fill(0)
        self.buffer[:, 4 : 4 + 3 * len(owners)] = self.centers[owners].reshape(-1)
        components = tuple(self.components[i] for i in indices)
        kind = self.kinds[operator, components]
        primitive_ranges = [range(int(r[1]), int(r[1] + r[2])) for r in rows]
        norm = weight * np.prod(rows[:, 7])
        result = np.zeros((4, 3))
        count = 0
        for ids in product(*primitive_ranges):
            primitives = self.primitives[list(ids)]
            self.buffer[count, :rank] = primitives[:, 0]
            self.buffer[count, 16] = norm * np.prod(primitives[:, 1])
            count += 1
            if count == len(self.buffer):
                result += self._run(kind, count)
                count = 0
        if count:
            result += self._run(kind, count)
        return owners, result[: len(owners)]

    def nuclear(self, a: typing.Any, b: typing.Any, charges: typing.Any) -> typing.Any:
        self.buffer.fill(0)
        self.buffer[0, :2] = charges[[a, b]]
        self.buffer[0, 4:10] = self.centers[[a, b]].reshape(-1)
        self.buffer[0, 16] = 1
        return self._run(self.kinds["nuclear", ()], 1)[:2]


class _NuclearExecutor(_PrimitiveExecutor):
    """Fitted integrals need nuclear repulsion, not a full component dispatcher."""

    def __init__(
        self,
        basis: typing.Any,
        cache: typing.Any,
        primitive_tile: int,
        compiler: typing.Any,
    ) -> None:
        self.centers = basis.packed[: 3 * basis.natom].reshape(-1, 3)
        self.kinds = {("nuclear", ()): 0}
        self.library, self.call = _compile_primitive_library(
            emit_first_derivative_cpu((("nuclear", ()),)), cache, compiler
        )
        self.buffer = np.zeros((primitive_tile, 17))
        self.records = 0


def _admit_work(
    state: typing.Any,
    basis: typing.Any,
    execution: str,
    tile_points: int,
    max_primitive_records: int,
    max_grid_points: int,
    max_grid_pair_visits: int,
    max_ecp_pair_samples: int,
    native_fitted_integrals: bool = False,
) -> dict[str, int]:
    """Metadata-only admission; no derivative compiler, provider or allocations.

    Counts describe semantic loops, not FLOPs or timing. CPU and CUDA now consume
    the same compiler-owned ECP grid policy; count both complete provider grids.
    """
    maximum_angular = 3 if native_fitted_integrals else 2
    if any(shell.angular_momentum > maximum_angular for shell in basis.shells):
        raise NotImplementedError(
            f"complete CPU gradient diagnostic supports angular momentum <= {maximum_angular}"
        )
    natom, n = basis.natom, basis.nao
    aos = basis.packed[3 * natom + 2 * basis.nprimitive :].reshape(-1, 16)
    if any(int(row[3]) not in (1, 2, 3) for row in aos):
        raise NotImplementedError(
            "this diagnostic supports at most three Cartesian components per AO"
        )
    primitive_sum = sum(int(row[2]) * int(row[3]) for row in aos)
    pairs = natom * (natom - 1) // 2
    method_ir = getattr(state._source, "method_ir", None)
    exact_exchange = bool(getattr(method_ir, "full_range_exact_exchange", 0))
    nonlocal_correlation = any(
        isinstance(primitive, NonlocalCorrelationPrimitive)
        for primitive in getattr(method_ir, "primitives", ())
    )
    range_exchange = sum(
        type(primitive) is RangeSeparatedExchangePrimitive
        for primitive in getattr(method_ir, "primitives", ())
    )
    fitted_range = bool(range_exchange) and bool(
        getattr(state._source, "range_density_fitted", False)
    )
    # Full RI-K elides every quartet traversal; legacy mixed DF retains one LR pass.
    # These counts exclude the native fitted response's independently owned work.
    quartet_passes = (
        int(bool(range_exchange))
        if native_fitted_integrals
        else 1 + int(exact_exchange) + range_exchange
    )
    if fitted_range:
        quartet_passes = 0
    component_costs = [int(row[2]) * int(row[3]) for row in aos]
    # Two symmetric pair sums count the canonical primitive domain exactly,
    # without materializing AO pairs while rejecting oversized diagnostics.
    squared_costs = sum(cost**2 for cost in component_costs)
    pair_cost_sum = (primitive_sum**2 + squared_costs) // 2
    pair_squared_cost_sum = (
        squared_costs**2 + sum(cost**4 for cost in component_costs)
    ) // 2
    canonical_records = (pair_cost_sum**2 + pair_squared_cost_sum) // 2
    range_passes = (
        int(bool(range_exchange)) if native_fitted_integrals else range_exchange
    )
    if fitted_range:
        range_passes = 0
    records = pairs + range_passes * canonical_records
    if not native_fitted_integrals:
        records += (1 + int(exact_exchange)) * primitive_sum**4
        records += (natom + 2) * primitive_sum**2
    points = snapshot_grid_point_count(state.grid)
    visits = (2 if execution == "native" else 3 * natom) * pairs * points
    validations = ((points + tile_points - 1) // tile_points) * pairs
    # Native adjoint validates once per tile; the reference directional route
    # validates on every coordinate traversal. Include both in admission.
    if execution == "reference":
        validations *= 3 * natom
    nonlocal_points = snapshot_grid_point_count(
        getattr(state._source, "nonlocal_grid", state.grid)
    )
    nonlocal_pair_visits = (
        nonlocal_points * nonlocal_points if nonlocal_correlation else 0
    )
    nonlocal_partition_visits = (
        (2 if execution == "native" else 3 * natom) * pairs * nonlocal_points
        + ((nonlocal_points + tile_points - 1) // tile_points)
        * pairs
        * (3 * natom if execution == "reference" else 1)
        if nonlocal_correlation
        else 0
    )
    grid_pair_work = (
        visits + validations + nonlocal_pair_visits + nonlocal_partition_visits
    )
    for actual, budget, label in (
        (records, max_primitive_records, "primitive"),
        (max(points, nonlocal_points), max_grid_points, "grid point"),
        (grid_pair_work, max_grid_pair_visits, "grid pair"),
    ):
        if actual > budget:
            raise ValueError(f"{label} work budget exceeded")
    ecp_samples = ecp_term_visits = 0
    if state._source.hamiltonian == "scalar-semilocal-ecp":
        active_centers = sum(core > 0 for core in state._source.ecp_cores)
        ecp_terms = len(state._source.ecp_terms)
        if ecp_terms > np.iinfo(np.intc).max:
            raise ValueError("ECP term count exceeds the native radial index range")
        ecp_samples = (
            active_centers
            * (n * (n + 1) // 2)
            * 2
            * (
                COARSE_RADIAL_POINTS * COARSE_POLAR_POINTS**2
                + REFINED_RADIAL_POINTS * REFINED_POLAR_POINTS**2
            )
        )
        if ecp_samples > max_ecp_pair_samples:
            raise ValueError("ECP quadrature pair-sample work budget exceeded")
        # The CPU provider shares the radial potentials with every AO pair.
        # Each layer scans all terms even when only one center uses them.
        ecp_term_visits = (
            active_centers * (COARSE_RADIAL_POINTS + REFINED_RADIAL_POINTS) * ecp_terms
        )
        if ecp_term_visits > max_ecp_pair_samples:
            raise ValueError("ECP radial term work budget exceeded")
    return {
        "ordered_pairs": n * n,
        "ordered_quartets": n**4 if quartet_passes else 0,
        "integral_quartet_passes": quartet_passes,
        "range_exchange_canonical_quartets": range_passes
        * (n * (n + 1) // 2)
        * (n * (n + 1) // 2 + 1)
        // 2,
        "range_exchange_primitive_record_bound": range_passes * canonical_records,
        "native_fitted_primary_work_excluded": int(native_fitted_integrals),
        "primitive_record_bound": records,
        "primitive_record_budget": max_primitive_records,
        "xc_points": points,
        "grid_point_budget": max_grid_points,
        "grid_directional_points": 3 * natom * points
        if execution == "reference"
        else 0,
        "grid_adjoint_points": points if execution == "native" else 0,
        "grid_pair_visits": visits,
        "grid_center_pair_validations": validations,
        "nonlocal_pair_evaluations": nonlocal_pair_visits,
        "nonlocal_partition_pair_work": nonlocal_partition_visits,
        "grid_pair_work_bound": grid_pair_work,
        "grid_pair_work_budget": max_grid_pair_visits,
        "ecp_quadrature_pair_samples": ecp_samples,
        "ecp_radial_term_visit_bound": ecp_term_visits,
        "ecp_pair_sample_budget": max_ecp_pair_samples,
    }


def complete_rks_gradient_diagnostic(
    state: typing.Any,
    basis: typing.Any,
    *,
    cache: typing.Any,
    tile_points: typing.Any = 256,
    integral_terms: typing.Any = 32,
    primitive_tile: typing.Any = 128,
    compiler: typing.Any = None,
    execution: typing.Any = "reference",
    component_execution: str = "native",
    max_primitive_records: int = 2_000_000,
    max_grid_points: int = 1_000_000,
    max_grid_pair_visits: int = 100_000_000,
    max_ecp_pair_samples: int = 200_000_000,
    max_host_bytes: int | None = None,
) -> typing.Any:
    """Consume one live native CPU RKS/UKS state with complete plan-owned sources.

    Admitted public-state domain is direct real FP64 integer RKS/UKS with
    validated LDA/PBE/r2SCAN/global-hybrid MethodIR, or an imported pure semilocal
    rho/rho-sigma/rho-sigma-tau MethodIR with the native Libxc work-point provider.
    The consumer also executes
    range-separated exchange sources for validated stationary plans through d,
    and through f when the primary integrals are density fitted.
    DF uses the shared native fitted primary and its separately admitted fitted
    or exact LR correction, never exact SR/full-range replacements;
    public RSH snapshot/capability admission remains a separate boundary. Uses a
    native fixed-topology grid, distinct nuclei and no
    point/center collisions. CPU is explicit; CUDA snapshots are rejected.
    Caller chooses an ignored/temporary compilation cache and may supply a
    CppCompilerAdapter; otherwise CXX (or c++) selects the executable. Scientific work is
    full ordered AO pairs/quartets for Direct primary sources, and the exact
    eightfold quartet domain for exact SR/LR, without numerical screening. TensorIR
    weights are summed over distinct permutations before differentiation.
    Working arrays scale with a point tile times (AO + atom), one primitive
    record tile, D/W, and bounded per-source atom gradients, never coordinate-grid-AO pairs.
    The native state already retains its full discrete grid and dense SCF data.
    execution="native" selects compiled consumers of the same mathematical
    graphs. execution="reference" retains the validated interpreter route.
    s/p/d component enumeration uses a bounded native consumer; the private
    component_execution="python" selector retains the ordered baseline.
    Both retain Python AO enumeration/scatter and NumPy XC BLAS/maps;
    neither alone establishes an overall endpoint/SCF memory budget. Semantic work
    budgets reject before derivative compilation or provider execution, after
    the caller's SCF and snapshot export. ECP pair-samples are a conservative
    two-grid bound, including radial shells the provider may skip.
    Scalar-ECP CPU snapshots additionally bind effective ionic charges and two
    residual derivative sources to the actual energy owner. Their existing
    generated CPU provider materializes 2*3*natom*nao**2 derivative elements;
    this provider shares compiler-owned mathematics with CUDA. The public
    CPU wrapper explicitly selects it and reserves the extra numeric capacity;
    no PySCF callback is involved. max_host_bytes requires compiled execution
    and covers snapshot/export plus bounded numeric staging, excluding Python,
    compiler, loaded-code and opaque BLAS/runtime storage.
    """
    if execution not in ("reference", "native"):
        raise ValueError("execution must be reference or native")
    if component_execution not in ("native", "python"):
        raise ValueError("component_execution must be native or python")
    contract = StationaryDerivativeContract(state.identity)
    contract.validate(state)
    if state._source.backend != "cpu":
        raise NotImplementedError("complete diagnostic requires a native CPU KS state")
    if (
        basis.identity != state.identity.basis_identity
        or native_ao_geometry_identity(basis) != state.identity.geometry_identity
    ):
        raise ValueError("stationary diagnostic basis/geometry mismatch")
    native_fitted_integrals = bool(getattr(state._source, "density_fitted", False))
    for value, name, cap in (
        (tile_points, "tile_points", 4096),
        (integral_terms, "integral_terms", 512 if native_fitted_integrals else 128),
        (primitive_tile, "primitive_tile", 4096),
        (max_primitive_records, "max_primitive_records", 1 << 40),
        (max_grid_points, "max_grid_points", 1 << 40),
        (max_grid_pair_visits, "max_grid_pair_visits", 1 << 40),
        (max_ecp_pair_samples, "max_ecp_pair_samples", 1 << 40),
    ):
        if type(value) is not int or not 1 <= value <= cap:
            raise ValueError(f"{name} must be an integer in [1,{cap}]")
    if native_fitted_integrals and execution != "native":
        raise NotImplementedError(
            "density-fitted stationary derivatives require execution='native'; "
            "Direct reference derivatives would change the Hamiltonian"
        )
    admitted_work = _admit_work(
        state,
        basis,
        execution,
        tile_points,
        max_primitive_records,
        max_grid_points,
        max_grid_pair_visits,
        max_ecp_pair_samples,
        native_fitted_integrals=native_fitted_integrals,
    )
    # The execution receipt extends numeric admission with routes and inventories.
    work = typing.cast("dict[str, typing.Any]", admitted_work)
    semilocal_budget_bytes = None
    nonlocal_budget_bytes = None
    ecp_budgets = None
    reduction_budget_bytes = 32 << 20
    range_budget_bytes = 256 << 20
    method_ir = state._source.method_ir
    range_source_count = sum(
        type(primitive) is RangeSeparatedExchangePrimitive
        for primitive in method_ir.primitives
    )
    native_direct_candidate = (
        execution == "native"
        and not native_fitted_integrals
        and state._source.backend == "cpu"
        # Do not treat a hypothetical independently composed full-range K
        # as part of the prepared SR/LR decomposition.
        and not (range_source_count and method_ir.full_range_exact_exchange)
    )
    direct_integral_capacity = None
    if native_direct_candidate:
        quote = getattr(state._source, "cpu_direct_integral_source_capacity", None)
        if callable(quote):
            direct_integral_capacity = quote()
    native_direct_integrals = direct_integral_capacity is not None
    direct_integral_inventory_bytes = 0
    if native_direct_integrals:
        # Caller output, immutable copy, and the four work/two bound words.
        publication_bytes = (2 * 4 * 3 * basis.natom + 6) * 8
        direct_integral_inventory_bytes = direct_integral_capacity + publication_bytes
        # The legacy bound still gates admission. The prepared owner folds
        # shell symmetry and accounts for its own work; the only remaining
        # primitive records here are the unordered nuclear pairs and any
        # independent range leaves (native or compatibility providers).
        work.update(
            legacy_direct_primitive_record_bound=work["primitive_record_bound"],
            primitive_record_bound=basis.natom * (basis.natom - 1) // 2
            + work["range_exchange_primitive_record_bound"],
            ordered_quartets=0,
            integral_quartet_passes=range_source_count
            if work["range_exchange_canonical_quartets"]
            else 0,
        )
    if max_host_bytes is not None:
        from ._cpu_force_resources import cpu_force_inventory

        if execution != "native":
            raise ValueError("CPU host budget requires the compiled native consumer")
        if type(max_host_bytes) is not int or not 1 <= max_host_bytes <= 1 << 40:
            raise ValueError("max_host_bytes must be an integer in [1,1099511627776]")
        inventory = cpu_force_inventory(
            basis,
            grid_points=snapshot_grid_point_count(state.grid)
            + (
                snapshot_grid_point_count(state._source.nonlocal_grid)
                if state._source.nonlocal_grid is not state.grid
                else 0
            ),
            ecp_terms=len(state._source.ecp_terms),
            nonlocal_correlation=any(
                isinstance(primitive, NonlocalCorrelationPrimitive)
                for primitive in state._source.method_ir.primitives
            ),
            tile_points=tile_points,
            primitive_tile=primitive_tile,
            integral_terms=integral_terms,
            range_exchange_sources=(
                1
                if native_fitted_integrals
                and any(
                    type(p) is RangeSeparatedExchangePrimitive
                    for p in state._source.method_ir.primitives
                )
                else sum(
                    type(p) is RangeSeparatedExchangePrimitive
                    for p in state._source.method_ir.primitives
                )
            ),
            native_fitted_integrals=native_fitted_integrals,
            direct_integral_source_bytes=direct_integral_inventory_bytes,
            library=getattr(state._source, "_library", None),
        )
        host_bound = sum(inventory.values())
        if host_bound > max_host_bytes:
            raise ValueError("CPU force additional-host byte budget exceeded")
        range_budget_bytes = inventory["range_exchange_providers"]
        work.update(
            additional_host_numeric_bound=host_bound,
            additional_host_budget=max_host_bytes,
            host_inventory=inventory,
        )
        semilocal_budget_bytes = inventory["xc_tiles"]
        nonlocal_budget_bytes = inventory["nonlocal_force"]
        ecp_budgets = inventory["ecp_provider"], inventory["ecp_export_and_contraction"]
        reduction_budget_bytes = inventory["tensor_and_grid_arenas"]
    if max_host_bytes is None and native_direct_integrals:
        from ._cpu_force_resources import CPU_FORCE_HOST_CAP

        if direct_integral_inventory_bytes > CPU_FORCE_HOST_CAP:
            raise ValueError("CPU force additional-host byte budget exceeded")
    if max_host_bytes is None and state._source.hamiltonian == "scalar-semilocal-ecp":
        from ._cpu_force_resources import CPU_FORCE_HOST_CAP
        from .resources_hf import _ecp_workspace

        # Diagnostics without a complete-host promise still bound the native
        # ECP provider and the mutable/immutable copies of its dense export.
        ecp_bytes = (
            _ecp_workspace(
                {
                    "atoms": basis.natom,
                    "orbital": {
                        "nbf": basis.nao,
                        "cartesian_nbf": basis.nao,
                        "primitives": basis.nprimitive,
                        "ecp_terms": len(state._source.ecp_terms),
                    },
                },
                library=getattr(state._source, "_library", None),
            )
            + 96 * basis.natom * basis.nao**2
        )
        if ecp_bytes > CPU_FORCE_HOST_CAP:
            raise ValueError("CPU ECP derivative export byte budget exceeded")
    # Consume the exact graph proven by the live snapshot. Re-resolving the
    # descriptive method alias here would discard custom/global-hybrid
    # coefficients and split energy/Fock semantics from the derivative.
    method = state._source.method_ir
    functional = state._source.functional
    scf_domain = state._source._batch._calculator._ks_options.scf_domain
    point_model = (
        scf_domain
        if uses_molecular_nonlocal_domain(method) or scf_domain == LIBXC_WORK_DOMAIN
        else SCF_POINT_MODEL
    )
    plan = StationaryGradientPlan(
        method,
        StationaryMeanField(point_model, hamiltonian=state._source.hamiltonian),
    )
    density = state.density if contract.spin == "polarized" else state.density[0]
    if compiler is None:
        compiler = CppCompilerAdapter(Path(os.environ.get("CXX", "c++")))
    if not isinstance(compiler, CppCompilerAdapter):
        raise TypeError("the CPU diagnostic requires an explicit C++ compiler adapter")
    nuclear_provider = getattr(state._source, "cpu_nuclear_gradient", None)
    prepared_nuclear = (
        nuclear_provider(basis.natom)
        if execution == "native" and nuclear_provider is not None
        else None
    )
    has_d_shell = any(shell.angular_momentum == 2 for shell in basis.shells)
    if native_fitted_integrals:
        native = (
            _NuclearExecutor(basis, cache, primitive_tile, compiler)
            if prepared_nuclear is None
            else None
        )
        work["component_execution"] = (
            "nuclear-only" if native is not None else "prepared"
        )
    elif has_d_shell or (execution == "native" and component_execution == "native"):
        from ._stationary_cpu_components import ComponentPrimitiveExecutor
        from ._stationary_cpu_streaming import CompiledComponentExecutor

        executor = (
            CompiledComponentExecutor
            if component_execution == "native"
            else ComponentPrimitiveExecutor
        )
        native = executor(
            basis,
            cache,
            primitive_tile,
            compiler,
            aot_library=state._source._library,
        )
        work.update(native.compilation_work)
        work["component_execution"] = component_execution
    else:
        native = _PrimitiveExecutor(basis, cache, primitive_tile, compiler)
    natom, n = basis.natom, basis.nao
    components = {name: np.zeros((natom, 3)) for name in plan.source_names}
    native_integral_components = None
    native_direct_integral_components = None
    native_mixed_integrals = native_fitted_integrals and bool(
        plan.range_exchange_primitives
    )
    native_integral_resources: typing.Mapping[str, int] = MappingProxyType({})
    native_direct_integral_resources: typing.Mapping[str, typing.Any] = (
        MappingProxyType({})
    )
    if native_fitted_integrals:
        integral_provider = getattr(
            state._source,
            "mixed_density_fitted_integral_derivatives"
            if native_mixed_integrals
            else "density_fitted_integral_derivatives",
            None,
        )
        if not callable(integral_provider):
            raise NotImplementedError(
                "density-fitted stationary owner has no derivative provider"
            )
        publication_budget = max_host_bytes if max_host_bytes is not None else 256 << 20
        native_integral = (
            None
            if native_mixed_integrals
            else integral_provider(natom, publication_budget)
        )
        if native_integral is None and not native_mixed_integrals:
            raise NotImplementedError(
                "density-fitted stationary derivative provider is unavailable"
            )
        if native_integral is not None:
            native_integral_components, native_integral_resources = native_integral
            native_integral_components = np.asarray(native_integral_components)
            if (
                native_integral_components.shape != (4, natom, 3)
                or not np.isfinite(native_integral_components).all()
            ):
                raise RuntimeError(
                    "density-fitted stationary integral source returned invalid output"
                )
    elif native_direct_integrals:
        direct_provider = getattr(
            state._source, "cpu_direct_integral_derivatives", None
        )
        if not callable(direct_provider):
            raise NotImplementedError(
                "quoted CPU Direct stationary source provider is unavailable"
            )
        native_integral = direct_provider(natom, direct_integral_capacity)
        if native_integral is None:
            raise NotImplementedError(
                "quoted CPU Direct stationary source provider declined execution"
            )
        native_direct_integral_components, native_direct_integral_resources = (
            native_integral
        )
        native_direct_integral_components = np.asarray(
            native_direct_integral_components
        )
        if (
            native_direct_integral_components.shape != (4, natom, 3)
            or not np.isfinite(native_direct_integral_components).all()
        ):
            raise RuntimeError("CPU Direct stationary source returned invalid output")
    charges = np.asarray([atom.atomic_number for atom in basis.atoms]) - np.asarray(
        state._source.ecp_cores
    )
    work.update(
        point_tile_capacity=tile_points,
        primitive_tile_capacity=primitive_tile,
        integral_term_capacity=integral_terms,
    )
    tensor_consumers = {}
    # TensorIR AD supplies D, Coulomb D*D/2, exact-exchange same-spin
    # D[a,c]*D[b,d]*cK/2, and -W. Runtime only binds tuple-indexed state;
    # it never rebuilds method coefficients from a named-functional formula.
    integral_sources = (
        []
        if native_fitted_integrals or native_direct_integrals
        else [
            ("one_electron", 2),
            ("overlap_pulay", 2),
            ("coulomb", 4),
        ]
    )
    if (
        not native_fitted_integrals
        and not native_direct_integrals
        and plan.exchange is not None
    ):
        integral_sources.append(("exact_exchange", 4))
    for source, rank in integral_sources:
        iterator = product(range(n), repeat=rank)
        while tuples := tuple(islice(iterator, integral_terms)):
            ids = np.asarray(tuples)
            key = (source, len(tuples))
            if key not in tensor_consumers:
                block = plan.integral_block(source, terms=len(tuples))
                tensor_consumers[key] = (
                    NativeTensorProgram(block.weights, compiler=compiler, cache=cache)
                    if execution == "native"
                    else block.weights
                )
            if source == "overlap_pulay":
                feeds = {
                    "weighted_density": state.weighted_density[:, ids[:, 0], ids[:, 1]]
                }
            elif source == "exact_exchange":
                # For each ordered ERI (ab|cd), K contracts same-spin
                # D[a,c] D[b,d]. Cross-spin exchange is deliberately absent.
                feeds = {
                    "density_left": state.density[:, ids[:, 0], ids[:, 2]],
                    "density_right": state.density[:, ids[:, 1], ids[:, 3]],
                }
            else:
                feeds = {"density_left": state.density[:, ids[:, 0], ids[:, 1]]}
                if rank == 4:
                    feeds["density_right"] = state.density[:, ids[:, 2], ids[:, 3]]
            consumer = tensor_consumers[key]
            weights = (
                consumer.execute(feeds)["weights"]
                if execution == "native"
                else execute(consumer, feeds).outputs["weights"]
            )
            for indices, weight in zip(tuples, weights, strict=True):
                assert native is not None
                operator = {
                    "one_electron": "kinetic",
                    "overlap_pulay": "overlap",
                    "coulomb": "four_center_eri",
                    "exact_exchange": "four_center_eri",
                }[source]
                owners, values = native.integral(operator, indices, weight)
                np.add.at(components[source], owners, values)
                if source == "one_electron":
                    for atom in range(natom):
                        owners, values = native.integral(
                            "nuclear_attraction", indices, weight * charges[atom], atom
                        )
                        np.add.at(components[source], owners, values)

    if native_integral_components is not None:
        components["one_electron"] = np.ascontiguousarray(native_integral_components[0])
        components["overlap_pulay"] = np.ascontiguousarray(
            native_integral_components[1]
        )
        components["coulomb"] = np.ascontiguousarray(native_integral_components[2])
        if plan.exchange is not None:
            components["exact_exchange"] = np.ascontiguousarray(
                native_integral_components[3]
            )
        elif np.any(native_integral_components[3] != 0):
            raise RuntimeError(
                "semilocal density-fitted stationary source published unexpected K"
            )
        work["stationary_integral_derivative_route"] = "prepared-density-fitted"
        work["stationary_native_integral_sources"] = (
            "one_electron",
            "overlap_pulay",
            "coulomb",
            *(("exact_exchange",) if plan.exchange is not None else ()),
        )
        work["native_integral_resources"] = dict(native_integral_resources)
        work["density_fitted_response_resources_included"] = False
        work["native_integral_resource_scope"] = (
            "compact-publication-and-host-one-electron-only"
        )

    if native_direct_integral_components is not None:
        components["one_electron"] = np.ascontiguousarray(
            native_direct_integral_components[0]
        )
        components["overlap_pulay"] = np.ascontiguousarray(
            native_direct_integral_components[1]
        )
        components["coulomb"] = np.ascontiguousarray(
            native_direct_integral_components[2]
        )
        if plan.exchange is not None:
            components["exact_exchange"] = np.ascontiguousarray(
                native_direct_integral_components[3]
            )
        elif np.any(native_direct_integral_components[3] != 0):
            raise RuntimeError(
                "Direct stationary source published an undeclared full-range K"
            )
        work.update(
            stationary_integral_derivative_route="prepared-direct-cpu",
            stationary_native_integral_sources=(
                "one_electron",
                "overlap_pulay",
                "coulomb",
                *(("exact_exchange",) if plan.exchange is not None else ()),
            ),
            native_integral_resources=dict(native_direct_integral_resources),
            native_integral_resource_scope=(
                "owned-source-and-weight-numeric-capacity; recurrence-scratch-excluded"
            ),
            direct_integral_recurrence_scratch_included=False,
            direct_integral_ecp_residual_included=False,
        )

    range_native = None
    native_mixed = None
    native_direct_range = None
    fitted_range = bool(plan.range_exchange_primitives) and bool(
        getattr(state._source, "range_density_fitted", False)
    )
    if native_mixed_integrals and not fitted_range:
        mixed_consumer = getattr(state._source, "cpu_mixed_integral_derivatives", None)
        if mixed_consumer is not None:
            native_mixed = mixed_consumer(natom, publication_budget, range_budget_bytes)
            if native_mixed is not None:
                work.update(native_mixed[2])
                work.update(
                    range_exchange_native_route="prepared-cpu-mixed-df",
                    range_exchange_packaged_aot_plans=0,
                    range_exchange_runtime_compilations=0,
                )
    if (
        execution == "native"
        and not native_fitted_integrals
        and len(plan.range_exchange_primitives) == 2
        and {primitive.operator for primitive in plan.range_exchange_primitives}
        == {"short-range", "long-range"}
    ):
        consume_range = getattr(state._source, "cpu_direct_range_derivatives", None)
        if callable(consume_range):
            native_direct_range = consume_range(natom, range_budget_bytes)
        if native_direct_range is not None:
            sources, receipt = native_direct_range
            components["exchange_short_range"], components["exchange_long_range"] = (
                sources
            )
            work.update(receipt)
            work.update(
                range_exchange_native_route="prepared-cpu-direct",
                range_exchange_packaged_aot_plans=0,
                range_exchange_runtime_compilations=0,
            )
    if (
        plan.range_exchange_primitives
        and not fitted_range
        and native_mixed is None
        and native_direct_range is None
    ):
        range_native = RangeExchangeExecutor(
            basis,
            cache,
            primitive_tile,
            compiler,
            aot_library=state._source._library,
        )
        try:
            for range_source in plan.range_exchange_sources:
                primitive = plan.range_exchange_primitive(range_source.name)
                if native_mixed_integrals and primitive.operator != "long-range":
                    continue
                from generativeqc_compiler.integral.eri_symmetry import (
                    canonical_eri_quartets,
                    eri_quartet_orbits,
                )

                iterator = canonical_eri_quartets(n)
                while tuples := tuple(islice(iterator, integral_terms)):
                    ids, multiplicities = eri_quartet_orbits(tuples)
                    block = plan.integral_block(
                        range_source.name,
                        terms=len(ids),
                        mixed_density_fitted_correction=native_mixed_integrals,
                    )
                    feeds = {
                        "density_left": state.density[:, ids[:, 0], ids[:, 2]],
                        "density_right": state.density[:, ids[:, 1], ids[:, 3]],
                    }
                    key = (range_source.name, len(ids))
                    if key not in tensor_consumers:
                        tensor_consumers[key] = (
                            NativeTensorProgram(
                                block.weights, compiler=compiler, cache=cache
                            )
                            if execution == "native"
                            else block.weights
                        )
                    consumer = tensor_consumers[key]
                    weights = (
                        consumer.execute(feeds)["weights"]
                        if execution == "native"
                        else execute(consumer, feeds).outputs["weights"]
                    )
                    weights = weights.reshape(-1, 8).sum(axis=1) * multiplicities
                    if native_fitted_integrals:
                        components[range_source.name] += range_native.integral_batch(
                            primitive, tuples, weights
                        )
                    else:
                        for indices, weight in zip(tuples, weights, strict=True):
                            owners, values = range_native.integral(
                                primitive, indices, weight
                            )
                            np.add.at(components[range_source.name], owners, values)
        finally:
            work["range_exchange_packaged_aot_plans"] = range_native.packaged_aot_plans
            work["range_exchange_runtime_compilations"] = (
                range_native.runtime_compilations
            )
            range_native.close()
    if native_mixed_integrals:
        native_integral = (
            native_mixed[:2]
            if native_mixed is not None
            else integral_provider(
                natom,
                publication_budget,
                lr_correction=None
                if fitted_range
                else components["exchange_long_range"],
            )
        )
        if native_integral is None:
            raise NotImplementedError(
                "mixed density-fitted stationary provider is unavailable"
            )
        native_integral_components, native_integral_resources = native_integral
        native_integral_components = np.asarray(native_integral_components)
        if (
            native_integral_components.shape != (5, natom, 3)
            or not np.isfinite(native_integral_components).all()
        ):
            raise RuntimeError(
                "mixed density-fitted stationary source returned invalid output"
            )
        source_names = (
            "one_electron",
            "overlap_pulay",
            "coulomb",
            "exchange_short_range",
            "exchange_long_range",
        )
        for source, values in zip(
            source_names, native_integral_components, strict=True
        ):
            components[source] = np.ascontiguousarray(values)
        work.update(
            stationary_integral_derivative_route=(
                "prepared-full-ri-jk"
                if fitted_range
                else "prepared-mixed-density-fitted"
            ),
            stationary_native_integral_sources=source_names,
            native_integral_resources=dict(native_integral_resources),
            density_fitted_response_resources_included=False,
            native_integral_resource_scope="compact-publication-and-host-one-electron-only",
        )
        if fitted_range:
            work["range_density_fitted_provider"] = 1
            work["range_exchange_primitive_records"] = 0
            work["range_exchange_recurrence_evaluations"] = 0
    if prepared_nuclear is None:
        assert native is not None
        for a in range(natom):
            for b in range(a):
                np.add.at(components["nuclear"], [a, b], native.nuclear(a, b, charges))
    else:
        components["nuclear"] += prepared_nuclear
        work["nuclear_gradient_route"] = "prepared-native-cpu"
        work["nuclear_pair_records"] = natom * (natom - 1) // 2

    ecp = state._source.hamiltonian == "scalar-semilocal-ecp"
    ecp_provider = getattr(state._source, "cpu_ecp_stationary_gradient", None)
    compact_ecp = (
        ecp_provider(
            maximum_workspace_bytes=ecp_budgets[0],
            publication_budget_bytes=ecp_budgets[1],
        )
        if ecp and execution == "native" and ecp_budgets and ecp_provider is not None
        else None
    )
    if compact_ecp is not None:
        values, receipt = compact_ecp
        components["ecp_local"] += values[0]
        components["ecp_nonlocal"] += values[1]
        work.update(
            receipt, ecp_derivative_bytes=0, ecp_derivative_route="prepared-native-cpu"
        )
    elif ecp:
        derivatives = state._source.ecp_derivatives()
        work["ecp_derivative_bytes"] = derivatives.nbytes
        # The generated CPU ECP provider includes both AO-center
        # and ECP-center motion. TensorIR generates spin-summed weights and
        # contracts bounded AO-pair tiles; no separate force formula lives here.
        for k, source in enumerate(("ecp_local", "ecp_nonlocal")):
            iterator = product(range(n), repeat=2)
            while tuples := tuple(islice(iterator, integral_terms)):
                ids = np.asarray(tuples)
                block = plan.integral_block(
                    source, terms=len(tuples), coordinates=3 * natom
                )
                feeds = {
                    "density_left": state.density[:, ids[:, 0], ids[:, 1]],
                    "integral_derivatives": np.ascontiguousarray(
                        derivatives[k, :, :, ids[:, 0], ids[:, 1]].reshape(
                            len(tuples), 3 * natom
                        )
                    ),
                }
                value = (
                    NativeTensorProgram(
                        block.contraction, compiler=compiler, cache=cache
                    ).execute(feeds)["gradient"]
                    if execution == "native"
                    else execute(block.contraction, feeds).outputs["gradient"]
                )
                components[source] += value.reshape(natom, 3)

    compact_semilocal = (
        state._source.cpu_semilocal_compat_gradient(tile_points, semilocal_budget_bytes)
        if execution == "native" and semilocal_budget_bytes
        else None
    )
    if compact_semilocal is not None:
        values, numeric_bytes = compact_semilocal
        for source, value in zip(
            ("xc_ao", "xc_grid", "xc_weight"), values, strict=True
        ):
            components[source] += value
        work.update(
            semilocal_derivative_route="prepared-cpu-xc",
            semilocal_native_numeric_bytes=numeric_bytes,
        )
    else:
        work["semilocal_derivative_route"] = "compatibility"
        _accumulate_compat_semilocal(
            state,
            basis,
            functional,
            contract,
            density,
            components,
            tile_points,
            execution=execution,
            compiler=compiler,
            cache=cache,
        )
    nonlocal_primitive = next(
        (
            primitive
            for primitive in method.primitives
            if isinstance(primitive, NonlocalCorrelationPrimitive)
        ),
        None,
    )
    compact_nonlocal = None
    if (
        nonlocal_primitive is not None
        and execution == "native"
        and nonlocal_budget_bytes
        and state._source.nonlocal_density_policy is not None
    ):
        compact_nonlocal = state._source.cpu_nonlocal_compat_gradient(
            tile_points, nonlocal_budget_bytes
        )
    if compact_nonlocal is not None:
        values, usage = compact_nonlocal
        for source, value in zip(
            ("nonlocal_ao", "nonlocal_grid", "nonlocal_weight"), values, strict=True
        ):
            components[source] += value
        work.update(usage, nonlocal_derivative_route="prepared-cpu-vv10")
    elif nonlocal_primitive is not None:
        grid_consumer = _compat_grid_consumer(
            execution, state._source.nonlocal_grid_spec, compiler, cache
        )
        _accumulate_compat_nonlocal(
            state,
            basis,
            density,
            components,
            tile_points,
            nonlocal_primitive,
            work,
            grid_consumer,
        )
    if execution == "native":
        gradient = packaged_force_reduction(
            plan,
            components,
            natom,
            getattr(state._source, "_library", None),
            budget_bytes=reduction_budget_bytes,
        )
        if gradient is None:
            gradient = NativeTensorProgram(
                plan.reduction_program(atoms=natom, sources=components.keys()),
                compiler=compiler,
                cache=cache,
            ).execute(components)["gradient"]
            work["force_reduction_route"] = "compatibility-tensor-jit"
        else:
            work["force_reduction_route"] = "packaged-cpu-tensor"
    else:
        gradient = plan.reduce_diagnostic(components, atoms=natom)
    contract.validate(state)  # No partial publication after replay/failure/replacement.
    range_records = (
        work["native_range_primitive_records"]
        if native_mixed is not None or native_direct_range is not None
        else 0
        if range_native is None
        else range_native.records
    )
    primitive_records = (
        (0 if native is None else native.records)
        + work.get("nuclear_pair_records", 0)
        + range_records
    )
    if primitive_records != work["primitive_record_bound"]:
        raise RuntimeError("CPU derivative primitive work differs from admission")
    work["primitive_records"] = primitive_records
    if range_native is not None:
        work["range_exchange_primitive_records"] = range_native.records
        work["range_exchange_recurrence_evaluations"] = (
            range_native.recurrence_evaluations
        )
    elif native_mixed is not None or native_direct_range is not None:
        work["range_exchange_primitive_records"] = work[
            "native_range_primitive_records"
        ]
        work["range_exchange_recurrence_evaluations"] = work[
            "native_range_recurrence_evaluations"
        ]
    for name, grid in (
        ("primary", state._source.grid),
        ("nonlocal", state._source.nonlocal_grid),
    ):
        receipt = getattr(grid, "transfer_receipt", None)
        if receipt is not None:
            work[f"snapshot_{name}_grid_materialized"] = receipt["materialized"]
            work[f"snapshot_{name}_grid_digest_bytes"] = receipt[
                "digest_transfer_bytes"
            ]
            work[f"snapshot_{name}_grid_materialization_bytes"] = receipt[
                "materialization_transfer_bytes"
            ]
            work[f"snapshot_{name}_grid_content_digest"] = receipt["content_digest"]
    return DiagnosticStationaryGradient(
        immutable(gradient),
        MappingProxyType({key: immutable(value) for key, value in components.items()}),
        plan.identity,
        state.identity,
        MappingProxyType(work),
        execution=(
            "compiled-cpu-consumers/python-numpy-orchestration-v1"
            if execution == "native"
            else "native-cpu-primitives/compiler-interpreter-diagnostic-v1"
        ),
    )


def _compat_grid_consumer(
    execution: str, spec: typing.Any, compiler: CppCompilerAdapter, cache: typing.Any
) -> NativeGridContraction | None:
    return (
        NativeGridContraction(
            compiler=compiler, cache=cache, iterations=spec.partition_iterations
        )
        if execution == "native"
        else None
    )


def _accumulate_compat_semilocal(
    state: typing.Any,
    basis: typing.Any,
    functional: typing.Any,
    contract: StationaryDerivativeContract,
    density: typing.Any,
    components: dict[str, np.ndarray],
    tile_points: int,
    *,
    execution: str,
    compiler: CppCompilerAdapter,
    cache: typing.Any,
) -> None:
    """Keep the bounded reference traversal and unqualified leaf fallback."""
    natom = basis.natom
    centers = basis.packed[: 3 * natom].reshape(natom, 3)
    program = (
        NativeContractionProgram(functional, "geometry", compiler=compiler, cache=cache)
        if execution == "native"
        else ExternalPointContraction(functional, "geometry")
    )
    grid, spec = state.grid, state._source.grid_spec
    grid_consumer = _compat_grid_consumer(execution, spec, compiler, cache)
    ao_atoms = _native_ao_atoms(basis)
    # The reference Becke JVP path uses one impulse direction at a time.
    # Retain one scratch buffer across point tiles and coordinates rather than
    # constructing a new (natom, 3) array for every response invocation.
    fallback_motion = np.zeros((natom, 3)) if grid_consumer is None else None
    for begin in range(0, len(grid.points), tile_points):
        end = min(begin + tile_points, len(grid.points))
        points, weights, atoms = (
            grid.points[begin:end],
            grid.weights[begin:end],
            np.asarray(grid.owners[begin:end]),
        )
        jets = basis.evaluate(points, program.contract.ao_order)
        features = program.features(jets, density)
        coefficients = state._source.evaluate_xc_points(
            functional,
            features["rho"],
            _xc_gradient_argument(features, end - begin),
            features.get("tau"),
        )
        partials = program.geometry_from_cartesian_coefficients(
            jets,
            density,
            weights,
            coefficients["energy"],
            coefficients["rho"],
            coefficients["gradient"] if contract.family != "lda" else None,
            coefficients["kinetic"] if contract.family == "mgga" else None,
            ao_atoms=ao_atoms,
            natom=natom,
        )
        components["xc_ao"] += partials.centers
        np.add.at(components["xc_grid"], atoms, partials.points)
        if grid_consumer is not None:
            with np.errstate(over="raise", invalid="raise"):
                seeds = partials.weights * state._source.atomic_weights[begin:end]
            components["xc_weight"] += grid_consumer.contract(
                points,
                centers,
                atoms.astype(np.int64),
                seeds,
                coincident_tolerance=spec.coincident_tolerance,
                atomic_radii=spec.partition_radii(basis.atoms),
            )
            continue
        # One coordinate at a time bounds storage; this interpreter boundary
        # explicitly costs 3*natom partition traversals per point tile.
        assert fallback_motion is not None
        for a in range(natom):
            for axis in range(3):
                fallback_motion[a, axis] = 1.0
                response = partition_response(
                    points,
                    centers,
                    point_motion=fallback_motion[atoms],
                    center_motion=fallback_motion,
                    iterations=spec.partition_iterations,
                    coincident_tolerance=spec.coincident_tolerance,
                    atomic_radii=spec.partition_radii(basis.atoms),
                )
                selected = (np.arange(end - begin), atoms)
                derivative = response.directional[selected]
                # Native atomic measures avoid division by tiny partition
                # weights and preserve the exact radial/angular prescription.
                components["xc_weight"][a, axis] += np.dot(
                    partials.weights,
                    state._source.atomic_weights[begin:end] * derivative,
                )
                fallback_motion[a, axis] = 0.0


def _accumulate_compat_nonlocal(
    state: typing.Any,
    basis: typing.Any,
    density: typing.Any,
    components: dict[str, np.ndarray],
    tile_points: int,
    nonlocal_primitive: NonlocalCorrelationPrimitive,
    work: dict[str, typing.Any],
    grid_consumer: NativeGridContraction | None,
) -> None:
    """Retain the VV10 reference traversal outside the prepared native domain."""
    if nonlocal_primitive is not None:
        natom = basis.natom
        centers = basis.packed[: 3 * natom].reshape(natom, 3)
        work["nonlocal_derivative_route"] = "compatibility"
        grid = state._source.nonlocal_grid
        if isinstance(grid, NativeSnapshotGrid):
            # The portable VV10 consumer requires a concrete, authenticated grid.
            grid = grid.materialize()
        spec = state._source.nonlocal_grid_spec
        nonlocal_atomic_weights = state._source.nonlocal_atomic_weights
        calculator = state._source._batch._calculator
        provider = NativeNonlocalPairProvider(
            device="cpu",
            device_id=0,
            memory_budget_bytes=calculator._ks_options.nonlocal_memory_budget_bytes,
            library=state._source._library,
        )
        geometry = FixedDensityNonlocalCorrelation(
            nonlocal_primitive.spec,
            coefficient=nonlocal_primitive.coefficient,
            pair_provider=provider,
            density_policy=state._source.nonlocal_density_policy,
        ).geometry(basis, grid, density, tile_points=tile_points)
        components["nonlocal_ao"] += np.asarray(geometry.centers)
        owners = np.asarray(grid.owners, dtype=np.int64)
        np.add.at(components["nonlocal_grid"], owners, np.asarray(geometry.points))
        if grid_consumer is not None:
            with np.errstate(over="raise", invalid="raise"):
                seeds = np.asarray(geometry.weights) * np.asarray(
                    nonlocal_atomic_weights
                )
            components["nonlocal_weight"] += grid_consumer.contract(
                grid.points,
                centers,
                owners,
                seeds,
                coincident_tolerance=spec.coincident_tolerance,
                atomic_radii=spec.partition_radii(basis.atoms),
            )
        else:
            fallback_motion = np.zeros((natom, 3))
            for a in range(natom):
                for axis in range(3):
                    fallback_motion[a, axis] = 1.0
                    for begin in range(0, len(grid.points), tile_points):
                        end = min(begin + tile_points, len(grid.points))
                        atoms = owners[begin:end]
                        response = partition_response(
                            grid.points[begin:end],
                            centers,
                            point_motion=fallback_motion[atoms],
                            center_motion=fallback_motion,
                            iterations=spec.partition_iterations,
                            coincident_tolerance=spec.coincident_tolerance,
                            atomic_radii=spec.partition_radii(basis.atoms),
                        )
                        selected = (np.arange(end - begin), atoms)
                        components["nonlocal_weight"][a, axis] += np.dot(
                            geometry.weights[begin:end],
                            nonlocal_atomic_weights[begin:end]
                            * response.directional[selected],
                        )
                    fallback_motion[a, axis] = 0.0
