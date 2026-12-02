"""Native CPU D3(BJ) curvature and additive, fail-closed molecular composition."""

from __future__ import annotations

import ctypes
import time
import typing
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

import numpy as np
from generativeqc_compiler.common.arrays import immutable
from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.geometry.d3 import (
    D3_REFERENCE_SLOTS,
    D3CompilerSpec,
    compile_d3_bj,
)
from generativeqc_compiler.method.dispersion import (
    D3Spec,
    DispersionCorrectionPrimitive,
)
from generativeqc_compiler.tensor.cpu import NativeTensorProgram
from generativeqc_compiler.tensor.types import checked_size

from . import _native

if typing.TYPE_CHECKING:
    from generativeqc_compiler.method import MethodIR


def second_order_spec(method: typing.Any) -> D3Spec | None:
    """Recognize one qualified uncut BJ correction without promoting its electrons.

    First-order MethodIR identities remain unchanged: executable second-order
    admission is narrower than the mathematical dispersion request. In
    particular, ATM, zero damping, D4, gCP and finite cutoffs do not inherit the
    independently qualified uncut two-body source.
    """
    corrections = tuple(
        primitive
        for primitive in method.primitives
        if isinstance(primitive, DispersionCorrectionPrimitive)
    )
    if len(corrections) != 1 or any(
        primitive.kind
        not in {
            "semilocal_xc",
            "exact_exchange",
            "range_separated_exchange",
            "nonlocal_correlation",
            "dispersion_correction",
        }
        for primitive in method.primitives
    ):
        return None
    spec = corrections[0].specification
    if not isinstance(spec, D3Spec):
        return None
    try:
        compiled = D3CompilerSpec.from_spec(spec)
    except (TypeError, ValueError):
        return None
    if compiled.cn_cutoff is not None or compiled.pair_cutoff is not None:
        return None
    return spec


@dataclass(frozen=True)
class D3HVPResult:
    """Raw D3 gradient derivative in atom-major xyz order, Hartree/Bohr²."""

    direction: np.ndarray
    value: np.ndarray
    identity: str
    diagnostics: typing.Mapping[str, typing.Any]


@dataclass(frozen=True)
class D3HessianResult:
    """Unmodified D3 nuclear Hessian in atom-major xyz order, Hartree/Bohr²."""

    matrix: np.ndarray
    identity: str
    diagnostics: typing.Mapping[str, typing.Any]


class NativeD3SecondOrder:
    """Bind one immutable uncut two-body BJ geometry to a generated CPU HVP.

    ``spec`` is a canonical D3 specification, not a method-name shortcut. The
    shared GeometryIR/TensorIR energy supplies all derivatives; no finite
    differences, electronic response solve or external oracle runs here.
    ``cache`` retains native artifacts compiled with the existing finite-time
    compiler adapter and verified compiler-cache policy. Workspace and work
    admission precede compiler discovery. A separate generation budget admits
    a conservative 32-panel CN/C6 table reserve before building the AD graph;
    lowering checks actual native execution byte/work requirements separately.
    This low-level source does not
    advertise a total-method Calculator Hessian/HVP capability.
    """

    def __init__(
        self,
        spec: typing.Any,
        elements: typing.Iterable[int],
        coordinates: object,
        *,
        cache: Path,
        compiler: typing.Any = None,
        max_generation_bytes: int = 64 << 20,
        max_workspace_bytes: int = 64 << 20,
        max_work: int = 100_000_000,
    ) -> None:
        started = time.perf_counter()
        checked_size(max_generation_bytes, "D3 generation budget")
        checked_size(max_workspace_bytes, "D3 workspace budget")
        checked_size(max_work, "D3 work budget")
        numbers = np.asarray(tuple(elements))
        if numbers.ndim != 1 or numbers.dtype.kind not in "iu":
            raise ValueError("D3 elements must be a one-dimensional integer sequence")
        if numbers.size == 0:
            raise ValueError("D3 elements must be nonempty")
        if np.any((numbers < 1) | (numbers > 86)):
            raise ValueError("D3 supports atomic numbers 1 through 86")
        pairs = numbers.size * (numbers.size - 1) // 2
        positions_raw = np.asarray(coordinates)
        if (
            positions_raw.ndim != 2
            or positions_raw.shape != (numbers.size, 3)
            or np.iscomplexobj(positions_raw)
            or not np.isfinite(positions_raw).all()
        ):
            raise ValueError("D3 coordinates must be finite real [atom,3] data")
        positions = immutable(np.ascontiguousarray(positions_raw, dtype=np.float64))
        reserve = 8 * positions.nbytes
        if reserve >= max_workspace_bytes:
            raise MemoryError("D3 coordinate/response workspace exceeds budget")
        numbers_i32 = np.array(numbers, dtype=np.int32, copy=True, order="C")
        numbers_i32.setflags(write=False)
        self._linked_library: typing.Any = None
        self._native: NativeTensorProgram | None = None
        self._numbers = numbers_i32
        self._positions = positions
        self._pair_count = pairs
        # Linked AOT execution loads pinned tables and does not reserve generation space.\n        self._table_generation_reserve = 0
        self._max_workspace_bytes = max_workspace_bytes
        self._reserved_bytes = reserve
        if compiler is None:
            compiler_spec = D3CompilerSpec.from_spec(spec)
            if (
                compiler_spec.cn_cutoff is not None
                or compiler_spec.pair_cutoff is not None
            ):
                raise NotImplementedError(
                    "D3 second order requires uncut two-body BJ parameters"
                )
            library = _native.load_library(device="cpu")
            if (
                getattr(library, "generativeqc_d3_bj_hvp_v1", None) is None
                or getattr(library, "generativeqc_d3_bj_hvp_workspace_bytes_v1", None)
                is None
            ):
                raise RuntimeError(
                    "loaded GENERATIVEQC library does not expose linked native D3(BJ) second-order HVP"
                )
            required_bytes = int(
                library.generativeqc_d3_bj_hvp_workspace_bytes_v1(int(numbers.size))
            )
            if required_bytes <= 0 or reserve + required_bytes > max_workspace_bytes:
                raise MemoryError("D3 coordinate/response workspace exceeds budget")
            scalar_work = max(1, pairs * D3_REFERENCE_SLOTS**2 + numbers.size * 24)
            if scalar_work > max_work:
                raise ValueError("D3 second-order HVP exceeds work budget")
            table_sha = library.generativeqc_d3_table_sha256().decode("ascii")
            radii_sha = library.generativeqc_d3_radii_sha256().decode("ascii")
            if (
                table_sha != compiler_spec.table_sha256
                or radii_sha != compiler_spec.radii_sha256
            ):
                raise RuntimeError(
                    "loaded GENERATIVEQC D3 tables do not match pinned specification digests"
                )
            self._linked_library = library
            self._compiler_spec = compiler_spec
            self._spec_identity = compiler_spec.identity
            self._required_native_bytes = required_bytes
            self._scalar_work_per_hvp = scalar_work
            self.identity = canonical_hash(
                {
                    "kind": "native-d3-bj-second-order/v2-linked-aot",
                    "spec": compiler_spec.identity,
                    "table_sha256": table_sha,
                    "radii_sha256": radii_sha,
                    "elements": self._numbers.tolist(),
                    "coordinates": positions.tolist(),
                }
            )
            self.preparation_seconds = time.perf_counter() - started
            return
        reference_entries = pairs * D3_REFERENCE_SLOTS**2
        if reference_entries > max_work:
            raise ValueError("D3 table generation exceeds work budget")
        table_reserve = 32 * 8 * (
            reference_entries + numbers.size * D3_REFERENCE_SLOTS
        )
        if table_reserve >= max_generation_bytes:
            raise MemoryError(
                "D3 table-generation workspace exceeds max_generation_bytes"
            )
        self._table_generation_reserve = table_reserve
        compiled = compile_d3_bj(spec, numbers.tolist(), coordinates)
        second = compiled.coordinate_hvp()
        self._native = NativeTensorProgram(
            second.program,
            compiler=compiler,
            cache=cache,
            max_bytes=max_workspace_bytes - reserve,
            max_work=max_work,
        )
        reverse = compiled.coordinate_vjp()
        self._seed = next(
            name for name, source in reverse.input_map.items() if source == "energy"
        )
        self._energy_seed = immutable(
            np.ones(compiled.program.outputs["energy"].spec.shape)
        )
        self._tangent = next(iter(second.input_map))
        self._output = next(iter(second.output_map))
        self._coordinate = compiled.geometry.coordinate_name
        self._spec_identity = compiled.spec.identity
        self._pair_count = len(compiled.pair_state.topology.pairs)
        self._required_native_bytes = int(self._native.resources["required_bytes"])
        self._scalar_work_per_hvp = int(self._native.resources["scalar_work"])
        self.identity = canonical_hash(
            {
                "kind": "native-d3-bj-second-order/v1",
                "primal": compiled.identity,
                "second_equation": second.derivative_hash,
                "coordinates": positions.tolist(),
            }
        )
        self.preparation_seconds = time.perf_counter() - started

    def _diagnostics(self, evaluations: int, seconds: float) -> dict:
        return {
            "component": "d3_bj_two_body",
            "source_identity": self.identity,
            "specification_identity": self._spec_identity,
            "backend": "cpu",
            "derivative_method": "compiler-automatic-differentiation",
            "execution_mode": (
                "linked-native-aot"
                if self._linked_library is not None
                else "explicit-compiler-jit"
            ),
            "public_calculator_endpoint": False,
            "units": "hartree/bohr^2",
            "ordering": "atom-major/cartesian-xyz",
            "native_hvp_evaluations": evaluations,
            "electronic_response_solves": 0,
            "displaced_scf_evaluations": 0,
            "pairs": self._pair_count,
            "scalar_work_per_hvp": self._scalar_work_per_hvp,
            "workspace_bytes": self._required_native_bytes + self._reserved_bytes,
            "table_generation_reserve_bytes": self._table_generation_reserve,
            "preparation_seconds": self.preparation_seconds,
            "assembly_seconds": seconds,
        }

    def hvp(self, direction: object) -> D3HVPResult:
        """Return the complete analytic D3 H@v without modifying the bound state."""
        started = time.perf_counter()
        vector = np.asarray(direction)
        if (
            vector.shape != self._positions.shape
            or np.iscomplexobj(vector)
            or not np.isfinite(vector).all()
        ):
            raise ValueError("D3 direction must be finite real [atom,3] data")
        vector = np.ascontiguousarray(vector, dtype=np.float64)
        if self._linked_library is not None:
            out = np.empty(self._positions.shape, dtype=np.float64)
            used_workspace = ctypes.c_uint64(0)
            status = self._linked_library.generativeqc_d3_bj_hvp_v1(
                self._numbers.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self._numbers.size,
                self._positions.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self._positions.size,
                vector.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                vector.size,
                float(self._compiler_spec.s6),
                float(self._compiler_spec.s8),
                float(self._compiler_spec.a1),
                float(self._compiler_spec.a2),
                int(self._max_workspace_bytes - self._reserved_bytes),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out.size,
                ctypes.byref(used_workspace),
            )
            _native.check(self._linked_library, status)
            value = immutable(out)
        else:
            assert self._native is not None
            output = self._native.execute(
                {
                    self._coordinate: self._positions,
                    self._tangent: vector,
                    self._seed: self._energy_seed,
                }
            )
            value = output[self._output]
        return D3HVPResult(
            immutable(vector),
            value,
            canonical_hash({"source": self.identity, "direction": vector.tolist()}),
            MappingProxyType(self._diagnostics(1, time.perf_counter() - started)),
        )

    def hessian(self, *, output_budget_bytes: int = 64 << 20) -> D3HessianResult:
        """Assemble every raw unit column transactionally within joint budgets."""
        started = time.perf_counter()
        checked_size(output_budget_bytes, "D3 Hessian output budget")
        dimension = self._positions.size
        output_bytes = dimension**2 * 8
        if output_bytes > output_budget_bytes:
            raise ValueError("D3 Hessian exceeds output_budget_bytes")
        required = self._required_native_bytes + self._reserved_bytes + 2 * output_bytes
        if required > self._max_workspace_bytes:
            raise MemoryError("simultaneous D3 Hessian/output workspace exceeds budget")
        matrix = np.empty((dimension, dimension))
        direction = np.zeros_like(self._positions)
        for column in range(dimension):
            direction.reshape(-1)[column] = 1
            matrix[:, column] = self.hvp(direction).value.reshape(-1)
            direction.reshape(-1)[column] = 0
        diagnostics = self._diagnostics(dimension, time.perf_counter() - started)
        diagnostics["output_bytes"] = output_bytes
        diagnostics["simultaneous_bytes"] = required
        return D3HessianResult(
            immutable(matrix),
            canonical_hash({"source": self.identity, "kind": "raw-hessian"}),
            MappingProxyType(diagnostics),
        )


def compose_second_order(
    electronic: typing.Any,
    method: MethodIR,
    atoms: typing.Sequence[typing.Any],
    *,
    cache: Path,
    max_workspace_bytes: int,
    output_budget_bytes: int | None = None,
) -> typing.Any:
    """Add one complete geometry-only source after electronic owners are closed.

    The requested graph must project to the authenticated electronic method
    and geometry. A Hessian streams correction actions into a private matrix rather than
    retaining another dense correction matrix. Budgets include the detached
    electronic arrays, the sum and immutable publication while the generated
    D3 program is live. Publication is transactional: a failed correction never
    returns the otherwise successful electronic-only result. Electronic CPKS
    work is retained verbatim and no electronic response is repeated.
    """
    started = time.perf_counter()
    checked_size(max_workspace_bytes, "composed D3 workspace budget")
    if len(atoms) == 0:
        raise ValueError("D3 composition requires at least one atom")
    spec = second_order_spec(method)
    if spec is None:
        raise NotImplementedError(
            "D3 second order requires one uncut two-body BJ source"
        )
    source = "d3_bj_two_body"
    diagnostics = electronic.diagnostics
    sources = tuple(diagnostics["source_names"])
    if source in sources or source in getattr(electronic, "components", {}):
        raise ValueError("D3 second-order source is already present")
    projection = replace(
        method,
        primitives=tuple(
            primitive
            for primitive in method.primitives
            if not isinstance(primitive, DispersionCorrectionPrimitive)
        ),
    )
    if diagnostics.get("electronic_method_identity") != projection.identity:
        raise ValueError("D3 composition requires the same electronic MethodIR")
    geometry_identity = canonical_hash(
        {
            "schema": "generativeqc.stationary-geometry/v1",
            "atoms": [
                [atom.atomic_number, *map(float, atom.position)] for atom in atoms
            ],
            "units": "Bohr",
        }
    )
    if diagnostics.get("geometry_identity") != geometry_identity:
        raise ValueError("D3 composition requires the same electronic geometry")
    positions = np.asarray([atom.position for atom in atoms], dtype=np.float64)
    matrix_result = output_budget_bytes is not None
    if matrix_result:
        checked_size(output_budget_bytes, "composed Hessian output budget")
        output_bytes = electronic.matrix.nbytes
        if electronic.matrix.shape != (positions.size, positions.size):
            raise ValueError("electronic Hessian shape does not match D3 geometry")
        retained = output_bytes
        publication = 2 * output_bytes
        if retained + publication > output_budget_bytes:
            raise ValueError("composed Hessian exceeds output_budget_bytes")
    else:
        if (
            electronic.direction.shape != positions.shape
            or electronic.value.shape != positions.shape
            or set(electronic.components) != set(sources)
        ):
            raise ValueError("incomplete electronic HVP shape or source inventory")
        retained = sum(
            array.nbytes
            for array in (
                electronic.direction,
                electronic.value,
                *electronic.components.values(),
            )
        )
        publication = 2 * positions.nbytes
    reserve = retained + publication + 4 * positions.nbytes
    available = max_workspace_bytes - reserve
    if available <= 0:
        raise MemoryError("simultaneous electronic/D3 publication exceeds budget")
    correction = NativeD3SecondOrder(
        spec,
        [atom.atomic_number for atom in atoms],
        positions,
        cache=Path(cache),
        max_generation_bytes=available,
        max_workspace_bytes=available,
    )
    if matrix_result:
        total = np.array(electronic.matrix, copy=True)
        direction = np.zeros_like(positions)
        for column in range(positions.size):
            direction.reshape(-1)[column] = 1
            action = correction.hvp(direction)
            total[:, column] += action.value.reshape(-1)
            direction.reshape(-1)[column] = 0
        correction_diagnostics = dict(action.diagnostics)
        correction_diagnostics["native_hvp_evaluations"] = positions.size
        changes = {"matrix": immutable(total)}
    else:
        action = correction.hvp(electronic.direction)
        correction_diagnostics = dict(action.diagnostics)
        changes = {
            "value": immutable(electronic.value + action.value),
            "components": MappingProxyType(
                {**electronic.components, source: action.value}
            ),
        }
    correction_diagnostics.update(
        {
            "assembly_seconds": time.perf_counter()
            - started
            - correction.preparation_seconds,
            "simultaneous_bytes": reserve + correction_diagnostics["workspace_bytes"],
            "total_scalar_work": correction_diagnostics["scalar_work_per_hvp"]
            * correction_diagnostics["native_hvp_evaluations"],
        }
    )
    diagnostics.update(
        {
            "source_names": (*sources, source),
            "source_order": (*sources, source),
            "electronic_source_names": sources,
            "complete_source_coverage": True,
            "electronic_identity": electronic.identity,
            "total_method_identity": method.identity,
            "total_method_manifest_identity": method.manifest_identity,
            "electronic_plan_identity": diagnostics.get("plan_identity"),
            "plan_identity": canonical_hash(
                {
                    "kind": "additive-nuclear-second-order-plan/v1",
                    "method": method.identity,
                    "sources": (*sources, source),
                }
            ),
            "dispersion": correction_diagnostics,
            "composition": "electronic-plus-d3-bj-two-body",
        }
    )
    if "contributors" in diagnostics:
        diagnostics["contributors"] = (
            *diagnostics["contributors"],
            (source, correction.identity),
        )
    if "executor_identity" in diagnostics:
        diagnostics["electronic_executor_identity"] = diagnostics["executor_identity"]
        diagnostics["executor_identity"] = canonical_hash(
            {
                "electronic": electronic.identity,
                "correction": correction.identity,
            }
        )
    if matrix_result:
        diagnostics["raw_symmetry_error"] = max(
            float(np.max(abs(total[:, column] - total[column, :])))
            for column in range(positions.size)
        )
    return replace(
        electronic,
        **changes,
        identity=canonical_hash(
            {
                "composition": diagnostics["composition"],
                "electronic": electronic.identity,
                "correction": correction.identity,
            }
        ),
        _diagnostics=MappingProxyType(diagnostics),
    )
