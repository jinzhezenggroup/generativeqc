"""Native CPU D3(BJ) curvature and additive, fail-closed molecular composition."""

from __future__ import annotations

import ctypes
import time
import typing
from contextlib import suppress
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
    D4Spec,
    DispersionCorrectionPrimitive,
)
from generativeqc_compiler.method.gcp import (
    GCPSpec,
    GeometricCounterpoisePrimitive,
    r2scan3c_gcp,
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


def additive_second_order_specs(
    method: typing.Any,
) -> tuple[D3Spec | D4Spec | None, GCPSpec | None] | None:
    """Recognize qualified geometry-only second-order corrections (D3(BJ), D4-EEQ, r2SCAN-3c gCP).

    Returns ``(dispersion_spec, gcp_spec)`` when every geometry-only primitive
    in ``method`` has a native second-order HVP owner, or ``None`` otherwise.
    """
    allowed_kinds = {
        "semilocal_xc",
        "exact_exchange",
        "range_separated_exchange",
        "nonlocal_correlation",
        "dispersion_correction",
        "geometric_counterpoise",
    }
    if any(primitive.kind not in allowed_kinds for primitive in method.primitives):
        return None
    disp_primitives = tuple(
        primitive
        for primitive in method.primitives
        if isinstance(primitive, DispersionCorrectionPrimitive)
    )
    gcp_primitives = tuple(
        primitive
        for primitive in method.primitives
        if isinstance(primitive, GeometricCounterpoisePrimitive)
    )
    if len(disp_primitives) > 1 or len(gcp_primitives) > 1:
        return None
    if not disp_primitives and not gcp_primitives:
        return None
    disp_spec: D3Spec | D4Spec | None = None
    if disp_primitives:
        raw = disp_primitives[0].specification
        if isinstance(raw, D3Spec):
            try:
                compiled = D3CompilerSpec.from_spec(raw)
            except (TypeError, ValueError):
                return None
            if compiled.cn_cutoff is not None or compiled.pair_cutoff is not None:
                return None
            disp_spec = raw
        elif isinstance(raw, D4Spec):
            if (
                raw.reference_model != "eeq"
                or raw.charge_model != "eeq2019"
                or raw.charge_cn_cutoff != 25.0
            ):
                return None
            disp_spec = raw
        else:
            return None
    gcp_spec: GCPSpec | None = None
    if gcp_primitives:
        raw_gcp = gcp_primitives[0].specification
        if not isinstance(raw_gcp, GCPSpec) or raw_gcp != r2scan3c_gcp():
            return None
        gcp_spec = raw_gcp
    return disp_spec, gcp_spec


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
        # Linked AOT execution loads pinned tables and does not reserve generation space.
        self._table_generation_reserve = 0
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
        table_reserve = 32 * 8 * (reference_entries + numbers.size * D3_REFERENCE_SLOTS)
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


class NativeD4SecondOrder:
    """Bind one immutable D4(BJ)-EEQ-ATM geometry and charge to linked native CPU HVP."""

    def __init__(
        self,
        spec: D4Spec,
        elements: typing.Iterable[int],
        coordinates: object,
        *,
        charge: int = 0,
        max_workspace_bytes: int = 64 << 20,
    ) -> None:
        started = time.perf_counter()
        checked_size(max_workspace_bytes, "D4 workspace budget")
        if (
            spec.reference_model != "eeq"
            or spec.charge_model != "eeq2019"
            or spec.charge_cn_cutoff != 25.0
        ):
            raise NotImplementedError(
                "CPU D4 second order requires the canonical EEQ-2019 model with charge_cn_cutoff=25.0 Bohr"
            )
        numbers = np.asarray(tuple(elements))
        if numbers.ndim != 1 or numbers.dtype.kind not in "iu" or numbers.size == 0:
            raise ValueError("D4 elements must be a nonempty 1D integer sequence")
        if np.any((numbers < 1) | (numbers > 86)):
            raise ValueError("D4 supports atomic numbers 1 through 86")
        positions_raw = np.asarray(coordinates)
        if (
            positions_raw.ndim != 2
            or positions_raw.shape != (numbers.size, 3)
            or np.iscomplexobj(positions_raw)
            or not np.isfinite(positions_raw).all()
        ):
            raise ValueError("D4 coordinates must be finite real [atom,3] data")
        positions = immutable(np.ascontiguousarray(positions_raw, dtype=np.float64))
        reserve = 8 * positions.nbytes
        if reserve >= max_workspace_bytes:
            raise MemoryError("D4 coordinate/response workspace exceeds budget")
        numbers_i32 = np.array(numbers, dtype=np.int32, copy=True, order="C")
        numbers_i32.setflags(write=False)
        library = _native.load_library(device="cpu")
        if (
            getattr(library, "generativeqc_d4_bj_eeq_hvp_v1", None) is None
            or getattr(library, "generativeqc_d4_bj_eeq_hvp_workspace_bytes_v1", None)
            is None
        ):
            raise RuntimeError(
                "loaded GENERATIVEQC library does not expose linked native D4(BJ)-EEQ HVP"
            )
        required_bytes = int(
            library.generativeqc_d4_bj_eeq_hvp_workspace_bytes_v1(int(numbers.size))
        )
        if required_bytes <= 0 or reserve + required_bytes > max_workspace_bytes:
            raise MemoryError("D4 coordinate/response workspace exceeds budget")
        table_sha = library.generativeqc_d4_table_sha256().decode("ascii")
        charge_sha = library.generativeqc_d4_charge_parameter_sha256().decode("ascii")
        if table_sha != spec.table_sha256 or charge_sha != spec.charge_parameter_sha256:
            raise RuntimeError(
                "loaded GENERATIVEQC D4 tables do not match pinned specification digests"
            )
        self._library = library
        self._spec = spec
        self._profile_code = (
            _native.D4_PROFILE_R2SCAN3C_EEQ
            if spec.profile == "r2scan3c"
            else _native.D4_PROFILE_STANDARD_EEQ
        )
        self._numbers = numbers_i32
        self._positions = positions
        self._charge = float(charge)
        self._pair_count = int(numbers.size * (numbers.size - 1) // 2)
        self._reserved_bytes = reserve
        self._required_native_bytes = required_bytes
        self._max_workspace_bytes = max_workspace_bytes
        self._scalar_work_per_hvp = max(1, int(numbers.size) ** 3)
        self.identity = canonical_hash(
            {
                "kind": "native-d4-bj-eeq-second-order/v1-linked-aot",
                "spec": spec.identity,
                "table_sha256": table_sha,
                "charge_parameter_sha256": charge_sha,
                "charge": self._charge,
                "elements": self._numbers.tolist(),
                "coordinates": positions.tolist(),
            }
        )
        self.preparation_seconds = time.perf_counter() - started

    def hvp(self, direction: object) -> D3HVPResult:
        started = time.perf_counter()
        vector = np.asarray(direction)
        if (
            vector.shape != self._positions.shape
            or np.iscomplexobj(vector)
            or not np.isfinite(vector).all()
        ):
            raise ValueError("D4 direction must be finite real [atom,3] data")
        vector = np.ascontiguousarray(vector, dtype=np.float64)
        out = np.empty(self._positions.shape, dtype=np.float64)
        used = ctypes.c_uint64(0)
        status = self._library.generativeqc_d4_bj_eeq_hvp_v1(
            self._numbers.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._numbers.size,
            self._positions.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self._positions.size,
            vector.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            vector.size,
            self._charge,
            self._profile_code,
            float(self._spec.s6),
            float(self._spec.s8),
            float(self._spec.s9),
            float(self._spec.a1),
            float(self._spec.a2),
            float(self._spec.ga),
            float(self._spec.gc),
            float(self._spec.cn_cutoff),
            float(self._spec.pair_cutoff),
            float(self._spec.atm_cutoff),
            int(self._max_workspace_bytes - self._reserved_bytes),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out.size,
            ctypes.byref(used),
        )
        _native.check(self._library, status)
        value = immutable(out)
        diag = {
            "component": "d4_bj_eeq",
            "source_identity": self.identity,
            "specification_identity": self._spec.identity,
            "backend": "cpu",
            "derivative_method": "compiler-automatic-differentiation",
            "execution_mode": "linked-native-aot",
            "public_calculator_endpoint": False,
            "units": "hartree/bohr^2",
            "ordering": "atom-major/cartesian-xyz",
            "native_hvp_evaluations": 1,
            "electronic_response_solves": 0,
            "displaced_scf_evaluations": 0,
            "pairs": self._pair_count,
            "scalar_work_per_hvp": self._scalar_work_per_hvp,
            "workspace_bytes": self._required_native_bytes + self._reserved_bytes,
            "preparation_seconds": self.preparation_seconds,
            "assembly_seconds": time.perf_counter() - started,
        }
        return D3HVPResult(
            immutable(vector),
            value,
            canonical_hash({"source": self.identity, "direction": vector.tolist()}),
            MappingProxyType(diag),
        )


class NativeGcpSecondOrder:
    """Bind one immutable r2SCAN-3c gCP geometry to linked native CPU HVP."""

    def __init__(
        self,
        spec: GCPSpec,
        elements: typing.Iterable[int],
        coordinates: object,
        *,
        max_workspace_bytes: int = 64 << 20,
    ) -> None:
        started = time.perf_counter()
        checked_size(max_workspace_bytes, "gCP workspace budget")
        if spec != r2scan3c_gcp():
            raise NotImplementedError(
                "CPU gCP second order supports the canonical r2SCAN-3c specification only"
            )
        numbers = np.asarray(tuple(elements))
        if numbers.ndim != 1 or numbers.dtype.kind not in "iu" or numbers.size == 0:
            raise ValueError("gCP elements must be a nonempty 1D integer sequence")
        supported_elements = frozenset(spec.supported_atomic_numbers)
        if any(int(z) not in supported_elements for z in numbers.tolist()):
            raise ValueError(
                "gCP atomic numbers must belong to the supported r2SCAN-3c element domain"
            )
        positions_raw = np.asarray(coordinates)
        if (
            positions_raw.ndim != 2
            or positions_raw.shape != (numbers.size, 3)
            or np.iscomplexobj(positions_raw)
            or not np.isfinite(positions_raw).all()
        ):
            raise ValueError("gCP coordinates must be finite real [atom,3] data")
        positions = immutable(np.ascontiguousarray(positions_raw, dtype=np.float64))
        reserve = 4 * positions.nbytes
        if reserve >= max_workspace_bytes:
            raise MemoryError("gCP coordinate/response workspace exceeds budget")
        numbers_i32 = np.array(numbers, dtype=np.int32, copy=True, order="C")
        numbers_i32.setflags(write=False)
        library = _native.load_library(device="cpu")
        if getattr(library, "generativeqc_r2scan3c_gcp_hvp_v1", None) is None:
            raise RuntimeError(
                "loaded GENERATIVEQC library does not expose linked native r2SCAN-3c gCP HVP"
            )
        self._library = library
        self._spec = spec
        self._spec_identity = canonical_hash(spec.to_payload())
        self._numbers = numbers_i32
        self._positions = positions
        self._pair_count = int(numbers.size * (numbers.size - 1) // 2)
        self._reserved_bytes = reserve
        self._scalar_work_per_hvp = max(1, self._pair_count)
        self.identity = canonical_hash(
            {
                "kind": "native-gcp-r2scan3c-second-order/v1-linked-aot",
                "spec": self._spec_identity,
                "elements": self._numbers.tolist(),
                "coordinates": positions.tolist(),
            }
        )
        self.preparation_seconds = time.perf_counter() - started

    def hvp(self, direction: object) -> D3HVPResult:
        started = time.perf_counter()
        vector = np.asarray(direction)
        if (
            vector.shape != self._positions.shape
            or np.iscomplexobj(vector)
            or not np.isfinite(vector).all()
        ):
            raise ValueError("gCP direction must be finite real [atom,3] data")
        vector = np.ascontiguousarray(vector, dtype=np.float64)
        out = np.empty(self._positions.shape, dtype=np.float64)
        status = self._library.generativeqc_r2scan3c_gcp_hvp_v1(
            self._numbers.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._numbers.size,
            self._positions.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self._positions.size,
            vector.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            vector.size,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out.size,
        )
        _native.check(self._library, status)
        value = immutable(out)
        diag = {
            "component": "gcp_r2scan3c",
            "source_identity": self.identity,
            "specification_identity": self._spec_identity,
            "backend": "cpu",
            "derivative_method": "compiler-automatic-differentiation",
            "execution_mode": "linked-native-aot",
            "public_calculator_endpoint": False,
            "units": "hartree/bohr^2",
            "ordering": "atom-major/cartesian-xyz",
            "native_hvp_evaluations": 1,
            "electronic_response_solves": 0,
            "displaced_scf_evaluations": 0,
            "pairs": self._pair_count,
            "scalar_work_per_hvp": self._scalar_work_per_hvp,
            "workspace_bytes": self._reserved_bytes,
            "preparation_seconds": self.preparation_seconds,
            "assembly_seconds": time.perf_counter() - started,
        }
        return D3HVPResult(
            immutable(vector),
            value,
            canonical_hash({"source": self.identity, "direction": vector.tolist()}),
            MappingProxyType(diag),
        )


class NativeGqcRxn3cSrbSecondOrder:
    """Exact analytic 1-SRB second-order HVP/Hessian for GQC-Rxn-3c (v1.3).

    Matches ``src/dft/dispersion/srb_gqc_rxn3c.hpp`` bit-for-bit using the
    exact frozen rational parameters (eta=9/2, s1=5171/523000, z_mode=z_val)
    and Pyykko single-bond covalent radii over the 72 Karlsruhe def2 elements.
    """

    # Pyykko & Atsumi (2009) single-bond covalent radii (Angstrom), Z = 0..86.
    _COVALENT_RADIUS_ANG = (
        -1.0,
        0.32,
        0.46,
        1.33,
        1.02,
        0.85,
        0.75,
        0.71,
        0.63,
        0.64,
        0.67,
        1.55,
        1.39,
        1.26,
        1.16,
        1.11,
        1.03,
        0.99,
        0.96,
        1.96,
        1.71,
        1.48,
        1.36,
        1.34,
        1.22,
        1.19,
        1.16,
        1.11,
        1.10,
        1.12,
        1.18,
        1.24,
        1.21,
        1.21,
        1.16,
        1.14,
        1.17,
        2.10,
        1.85,
        1.63,
        1.54,
        1.47,
        1.38,
        1.28,
        1.25,
        1.25,
        1.20,
        1.28,
        1.36,
        1.42,
        1.40,
        1.40,
        1.36,
        1.33,
        1.31,
        2.32,
        1.96,
        1.80,
        1.63,
        1.76,
        1.74,
        1.73,
        1.72,
        1.68,
        1.69,
        1.68,
        1.67,
        1.66,
        1.65,
        1.64,
        1.70,
        1.62,
        1.52,
        1.46,
        1.37,
        1.31,
        1.29,
        1.22,
        1.23,
        1.24,
        1.33,
        1.44,
        1.44,
        1.51,
        1.45,
        1.47,
        1.42,
    )
    _ANG_TO_BOHR = 1.8897261246257702
    _ETA = 9.0 / 2.0
    _WEIGHT = 5171.0 / 523000.0

    @staticmethod
    def _valence_electron_count(z: int) -> float:
        if not ((1 <= z <= 57) or (72 <= z <= 86)):
            raise ValueError(
                f"GQC-Rxn-3c 1-SRB supports H-La (Z=1..57) and Hf-Rn (Z=72..86), got Z={z}"
            )
        if z <= 2:
            return float(z)
        if z <= 10:
            return float(z - 2)
        if z <= 18:
            return float(z - 10)
        if z <= 30:
            return float(z - 18)
        if z <= 36:
            return float(z - 28)
        if z <= 48:
            return float(z - 36)
        if z <= 54:
            return float(z - 46)
        if z <= 56:
            return float(z - 54)
        if z == 57:
            return 3.0
        if z <= 80:
            return float(z - 68)
        return float(z - 78)

    def __init__(
        self,
        elements: typing.Iterable[int],
        coordinates: object,
        *,
        max_workspace_bytes: int = 64 << 20,
    ) -> None:
        started = time.perf_counter()
        checked_size(max_workspace_bytes, "GQC-Rxn-3c 1-SRB workspace budget")
        numbers = np.asarray(tuple(elements))
        if numbers.ndim != 1 or numbers.dtype.kind not in "iu" or numbers.size == 0:
            raise ValueError("1-SRB elements must be a nonempty 1D integer sequence")
        positions_raw = np.asarray(coordinates)
        if (
            positions_raw.ndim != 2
            or positions_raw.shape != (numbers.size, 3)
            or np.iscomplexobj(positions_raw)
            or not np.isfinite(positions_raw).all()
        ):
            raise ValueError("1-SRB coordinates must be finite real [atom,3] data")
        positions = immutable(np.ascontiguousarray(positions_raw, dtype=np.float64))
        base_reserve = 4 * positions.nbytes
        if base_reserve >= max_workspace_bytes:
            raise MemoryError("1-SRB coordinate/response workspace exceeds budget")
        numbers_i32 = np.array(numbers, dtype=np.int32, copy=True, order="C")
        numbers_i32.setflags(write=False)
        self._numbers = numbers_i32
        self._positions = positions
        self._z_val = np.asarray(
            [self._valence_electron_count(int(z)) for z in numbers_i32],
            dtype=np.float64,
        )
        self._rcov = np.asarray(
            [
                self._COVALENT_RADIUS_ANG[int(z)] * self._ANG_TO_BOHR
                for z in numbers_i32
            ],
            dtype=np.float64,
        )
        self._pair_count = int(numbers_i32.size * (numbers_i32.size - 1) // 2)
        self._max_workspace_bytes = max_workspace_bytes
        self._scalar_work_per_hvp = max(1, int(numbers_i32.size * numbers_i32.size))

        # Precompute geometry-dependent pair coefficients once when the pair
        # cache fits within the workspace budget; otherwise fall back to an
        # O(N)-memory vectorized row sweep in hvp().
        self._pair_cache: (
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
        ) = None
        estimated_cache_bytes = self._pair_count * 96
        if (
            self._pair_count > 0
            and estimated_cache_bytes < max_workspace_bytes - base_reserve
        ):
            idx_a, idx_b = np.triu_indices(int(numbers_i32.size), k=1)
            d = positions[idx_a] - positions[idx_b]
            r2 = np.einsum("ij,ij->i", d, d)
            if np.any(r2 < 1.0e-18):
                raise ValueError("1-SRB encountered coincident atoms")
            r = np.sqrt(r2)
            r0 = self._rcov[idx_a] + self._rcov[idx_b]
            u = r / r0
            sqrt_u = np.sqrt(u)
            arg = -self._ETA * u * sqrt_u
            active = arg >= -700.0
            if np.any(active):
                idx_a = np.ascontiguousarray(idx_a[active], dtype=np.int32)
                idx_b = np.ascontiguousarray(idx_b[active], dtype=np.int32)
                d_act = np.ascontiguousarray(d[active], dtype=np.float64)
                inv_r = 1.0 / r[active]
                r0_act = r0[active]
                sqrt_u_act = sqrt_u[active]
                e_m = (
                    -self._WEIGHT
                    * (self._z_val[idx_a] * self._z_val[idx_b])
                    * np.exp(arg[active])
                )
                k_m = (1.5 * self._ETA * sqrt_u_act) / r0_act
                de_m = -e_m * k_m
                d2e_m = de_m * (0.5 * inv_r - k_m)
                c1 = de_m * inv_r
                c2 = (d2e_m - c1) * inv_r * inv_r
                self._pair_cache = (idx_a, idx_b, d_act, c1, c2)
            else:
                empty_i = np.empty(0, dtype=np.int32)
                empty_d = np.empty((0, 3), dtype=np.float64)
                empty_f = np.empty(0, dtype=np.float64)
                self._pair_cache = (empty_i, empty_i, empty_d, empty_f, empty_f)

        cache_bytes = (
            sum(arr.nbytes for arr in self._pair_cache)
            if self._pair_cache is not None
            else 0
        )
        self._reserved_bytes = base_reserve + cache_bytes
        self.identity = canonical_hash(
            {
                "kind": "gqc-rxn3c-srb-second-order/v1.3",
                "elements": numbers_i32.tolist(),
                "coordinates": positions.tolist(),
            }
        )
        self.preparation_seconds = time.perf_counter() - started

    def hvp(self, direction: object) -> D3HVPResult:
        started = time.perf_counter()
        vec_raw = np.asarray(direction)
        if (
            vec_raw.shape != self._positions.shape
            or np.iscomplexobj(vec_raw)
            or not np.isfinite(vec_raw).all()
        ):
            raise ValueError("1-SRB direction must be finite real [atom,3] data")
        vec = np.ascontiguousarray(vec_raw, dtype=np.float64)
        n = int(self._numbers.size)
        out = np.zeros((n, 3), dtype=np.float64)
        if self._pair_cache is not None:
            idx_a, idx_b, d_act, c1, c2 = self._pair_cache
            if idx_a.size > 0:
                dv = vec[idx_a] - vec[idx_b]
                dot = np.einsum("ij,ij->i", d_act, dv)
                contrib = c1[:, None] * dv + (c2 * dot)[:, None] * d_act
                np.add.at(out, idx_a, contrib)
                np.add.at(out, idx_b, -contrib)
        else:
            for a in range(n - 1):
                d = self._positions[a] - self._positions[a + 1 :]
                r2 = np.einsum("ij,ij->i", d, d)
                if np.any(r2 < 1.0e-18):
                    raise ValueError("1-SRB encountered coincident atoms")
                r = np.sqrt(r2)
                r0 = self._rcov[a] + self._rcov[a + 1 :]
                u = r / r0
                sqrt_u = np.sqrt(u)
                arg = -self._ETA * u * sqrt_u
                active = arg >= -700.0
                if not np.any(active):
                    continue
                d_act = d[active]
                inv_r = 1.0 / r[active]
                r0_act = r0[active]
                sqrt_u_act = sqrt_u[active]
                e_m = (
                    -self._WEIGHT
                    * (self._z_val[a] * self._z_val[a + 1 :][active])
                    * np.exp(arg[active])
                )
                k_m = (1.5 * self._ETA * sqrt_u_act) / r0_act
                de_m = -e_m * k_m
                d2e_m = de_m * (0.5 * inv_r - k_m)
                c1 = de_m * inv_r
                c2 = (d2e_m - c1) * inv_r * inv_r
                dv = vec[a] - vec[a + 1 :][active]
                dot = np.einsum("ij,ij->i", d_act, dv)
                contrib = c1[:, None] * dv + (c2 * dot)[:, None] * d_act
                out[a] += np.sum(contrib, axis=0)
                out[a + 1 :][active] -= contrib
        return D3HVPResult(
            immutable(vec),
            immutable(out),
            canonical_hash({"source": self.identity, "direction": vec.tolist()}),
            MappingProxyType(
                {
                    "workspace_bytes": self._reserved_bytes,
                    "scalar_work_per_hvp": self._scalar_work_per_hvp,
                    "pair_count": self._pair_count,
                    "seconds": time.perf_counter() - started,
                }
            ),
        )


def _method_has_gqc_rxn3c_srb(method: MethodIR) -> bool:
    """Return True when ``method`` is canonical GQC-Rxn-3c carrying D4 + 1-SRB."""
    from generativeqc_compiler.method.spec import SemilocalXCPrimitive

    has_rxn3c_xc = any(
        isinstance(p, SemilocalXCPrimitive)
        and any(name == "MGGA_X_GQC_RXN_3C" for name, _ in p.functional.components)
        for p in method.primitives
    )
    has_disp = any(
        isinstance(p, DispersionCorrectionPrimitive) for p in method.primitives
    )
    return has_rxn3c_xc and has_disp


def compose_second_order(
    electronic: typing.Any,
    method: MethodIR,
    atoms: typing.Sequence[typing.Any],
    *,
    cache: Path,
    max_workspace_bytes: int,
    output_budget_bytes: int | None = None,
    charge: int = 0,
) -> typing.Any:
    """Add complete geometry-only sources (D3(BJ), D4-EEQ, r2SCAN-3c gCP) after electronic owners close."""
    started = time.perf_counter()
    checked_size(max_workspace_bytes, "composed dispersion workspace budget")
    if len(atoms) == 0:
        raise ValueError("dispersion composition requires at least one atom")
    specs = additive_second_order_specs(method)
    if specs is None:
        raise NotImplementedError(
            "second-order composition requires uncut two-body D3(BJ), D4-EEQ, or r2SCAN-3c gCP"
        )
    disp_spec, gcp_spec = specs
    planned_sources: list[str] = []
    if isinstance(disp_spec, D3Spec):
        planned_sources.append("d3_bj_two_body")
    elif isinstance(disp_spec, D4Spec):
        planned_sources.append("d4_bj_eeq")
    if gcp_spec is not None:
        planned_sources.append("gcp_r2scan3c")
    has_gqc_rxn3c_srb = _method_has_gqc_rxn3c_srb(method)
    if has_gqc_rxn3c_srb:
        planned_sources.append("srb_gqc_rxn3c")
    diagnostics = dict(electronic.diagnostics)
    sources = tuple(diagnostics["source_names"])
    for source_name in planned_sources:
        if source_name in sources or source_name in getattr(
            electronic, "components", {}
        ):
            raise ValueError(f"{source_name} second-order source is already present")
    from generativeqc_compiler.method.spec import UnsupportedMethod

    electronic_primitives = tuple(
        primitive
        for primitive in method.primitives
        if not isinstance(
            primitive,
            (DispersionCorrectionPrimitive, GeometricCounterpoisePrimitive),
        )
    )
    allowed_electronic_identities = {method.identity}
    for identifier in (f"{method.identifier}/electronic", method.identifier):
        for basis in (None, method.basis):
            with suppress(ValueError, UnsupportedMethod):
                projected = replace(
                    method,
                    identifier=identifier,
                    primitives=electronic_primitives,
                    basis=basis,
                )
                allowed_electronic_identities.add(projected.identity)
    if (
        diagnostics.get("electronic_method_identity")
        not in allowed_electronic_identities
    ):
        raise ValueError("dispersion composition requires the same electronic MethodIR")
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
        raise ValueError("dispersion composition requires the same electronic geometry")
    positions = np.asarray([atom.position for atom in atoms], dtype=np.float64)
    matrix_result = output_budget_bytes is not None
    if matrix_result:
        checked_size(output_budget_bytes, "composed Hessian output budget")
        output_bytes = electronic.matrix.nbytes
        if electronic.matrix.shape != (positions.size, positions.size):
            raise ValueError(
                "electronic Hessian shape does not match dispersion geometry"
            )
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
        raise MemoryError(
            "simultaneous electronic/dispersion publication exceeds budget"
        )
    atomic_numbers = [atom.atomic_number for atom in atoms]
    owners: list[tuple[str, typing.Any]] = []
    if isinstance(disp_spec, D3Spec):
        owners.append(
            (
                "d3_bj_two_body",
                NativeD3SecondOrder(
                    disp_spec,
                    atomic_numbers,
                    positions,
                    cache=Path(cache),
                    max_generation_bytes=available,
                    max_workspace_bytes=available,
                ),
            )
        )
    elif isinstance(disp_spec, D4Spec):
        owners.append(
            (
                "d4_bj_eeq",
                NativeD4SecondOrder(
                    disp_spec,
                    atomic_numbers,
                    positions,
                    charge=charge,
                    max_workspace_bytes=available,
                ),
            )
        )
    if gcp_spec is not None:
        owners.append(
            (
                "gcp_r2scan3c",
                NativeGcpSecondOrder(
                    gcp_spec,
                    atomic_numbers,
                    positions,
                    max_workspace_bytes=available,
                ),
            )
        )
    if has_gqc_rxn3c_srb:
        owners.append(
            (
                "srb_gqc_rxn3c",
                NativeGqcRxn3cSrbSecondOrder(
                    atomic_numbers,
                    positions,
                    max_workspace_bytes=available,
                ),
            )
        )
    added_components: dict[str, np.ndarray] = {}
    correction_diagnostics: dict[str, typing.Any] = {}
    if matrix_result:
        total = np.array(electronic.matrix, copy=True)
        direction = np.zeros_like(positions)
        for source_name, owner in owners:
            last_action = None
            for column in range(positions.size):
                direction.reshape(-1)[column] = 1
                last_action = owner.hvp(direction)
                total[:, column] += last_action.value.reshape(-1)
                direction.reshape(-1)[column] = 0
            assert last_action is not None
            diag_entry = dict(last_action.diagnostics)
            diag_entry["native_hvp_evaluations"] = positions.size
            diag_entry["total_scalar_work"] = (
                diag_entry["scalar_work_per_hvp"] * positions.size
            )
            correction_diagnostics[source_name] = diag_entry
        changes = {"matrix": immutable(total)}
    else:
        total_value = np.array(electronic.value, copy=True)
        for source_name, owner in owners:
            action = owner.hvp(electronic.direction)
            total_value += action.value
            added_components[source_name] = action.value
            diag_entry = dict(action.diagnostics)
            diag_entry["total_scalar_work"] = diag_entry["scalar_work_per_hvp"]
            correction_diagnostics[source_name] = diag_entry
        changes = {
            "value": immutable(total_value),
            "components": MappingProxyType(
                {**electronic.components, **added_components}
            ),
        }
    primary_source, primary_owner = owners[0]
    primary_diag = dict(correction_diagnostics[primary_source])
    primary_diag.update(
        {
            "assembly_seconds": time.perf_counter()
            - started
            - primary_owner.preparation_seconds,
            "simultaneous_bytes": reserve + primary_diag["workspace_bytes"],
        }
    )
    if len(owners) > 1:
        primary_diag["additional_sources"] = {
            name: correction_diagnostics[name] for name, _ in owners[1:]
        }
    composition_tag = (
        "electronic-plus-d3-bj-two-body"
        if planned_sources == ["d3_bj_two_body"]
        else "electronic-plus-"
        + "-and-".join(s.replace("_", "-") for s in planned_sources)
    )
    all_sources = (*sources, *planned_sources)
    diagnostics.update(
        {
            "source_names": all_sources,
            "source_order": all_sources,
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
                    "sources": all_sources,
                }
            ),
            "dispersion": primary_diag,
            "composition": composition_tag,
        }
    )
    if "contributors" in diagnostics:
        diagnostics["contributors"] = (
            *diagnostics["contributors"],
            *((name, owner.identity) for name, owner in owners),
        )
    if "executor_identity" in diagnostics:
        diagnostics["electronic_executor_identity"] = diagnostics["executor_identity"]
        diagnostics["executor_identity"] = canonical_hash(
            {
                "electronic": electronic.identity,
                "corrections": [owner.identity for _, owner in owners],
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
                "correction": (
                    primary_owner.identity
                    if len(owners) == 1
                    else [owner.identity for _, owner in owners]
                ),
            }
        ),
        _diagnostics=MappingProxyType(diagnostics),
    )
