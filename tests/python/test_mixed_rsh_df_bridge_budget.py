"""Host-only source execution for the mixed bridge's additional-device budget."""

from __future__ import annotations

import ast
import ctypes as ct
import subprocess
import typing
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def mixed_bridge_probe(
    tmp_path_factory: pytest.TempPathFactory, native_cxx: NativeCxx
) -> Path:
    source = (ROOT / "src/methods/dft_method.cpp").read_text()
    begin = source.index(
        "  generativeqc_status cuda_integral_gradient_additional_device_bytes("
    )
    end = source.index("\n  generativeqc_status cuda_integral_gradient(", begin)
    directory = tmp_path_factory.mktemp("mixed-rsh-df-admission")
    unit, binary = directory / "probe.cpp", directory / "probe"
    unit.write_text(_PREFIX + source[begin:end] + _SUFFIX)
    return native_cxx.build_executable(
        [unit],
        binary,
        compile_args=(
            "-std=c++20",
            "-O0",
            "-I" + str(ROOT / "src"),
            "-I" + str(ROOT / "include"),
        ),
    )


def test_mixed_bridge_reserves_lazy_lr_on_cold_and_reused_calls(
    mixed_bridge_probe: Path,
) -> None:
    result = subprocess.run(
        [str(mixed_bridge_probe)],
        cwd=mixed_bridge_probe.parent,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _snapshot_functions() -> dict[str, typing.Any]:
    module = ast.parse((ROOT / "python/generativeqc/_ks_snapshot.py").read_text())
    helper = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_integral_source_resources"
    )
    owner = next(
        node
        for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == "NativeKsSnapshot"
    )
    method = next(
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "cuda_integral_derivatives"
    )
    capacity_method = next(
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "cuda_integral_gradient_additional_device_bytes"
    )
    mixed_method = next(
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "mixed_density_fitted_integral_derivatives"
    )
    cpu_mixed_method = next(
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "cpu_mixed_integral_derivatives"
    )
    namespace = {
        "typing": typing,
        "ct": ct,
        "np": np,
        "MappingProxyType": MappingProxyType,
        "immutable": lambda value: value,
        "_native": SimpleNamespace(
            STATUS_NOT_IMPLEMENTED=2, check=lambda *args, **kwargs: None
        ),
    }
    exec(  # noqa: S102 - Execute only functions parsed from the local repository.
        compile(
            ast.Module(
                body=[
                    helper,
                    method,
                    capacity_method,
                    mixed_method,
                    cpu_mixed_method,
                ],
                type_ignores=[],
            ),
            "snapshot-source",
            "exec",
        ),
        namespace,
    )
    return namespace


@pytest.mark.parametrize("expected", (0, 4096, 8 << 20))
def test_native_capacity_query_uses_checked_snapshot_without_execution(
    expected: int,
) -> None:
    namespace = _snapshot_functions()
    checks = []

    def query(batch: object, handle: object, output: object) -> int:
        ct.cast(output, ct.POINTER(ct.c_uint64))[0] = expected
        return 0

    owner = SimpleNamespace(
        check_current=lambda: checks.append("current"),
        _library=SimpleNamespace(
            generativeqc_ks_snapshot_cuda_integral_gradient_additional_device_bytes_v1=query
        ),
        _batch=SimpleNamespace(_batch=None, _context=None),
        _handle=None,
    )
    result = namespace["cuda_integral_gradient_additional_device_bytes"](owner)
    assert result == expected and checks == ["current", "current"]


def test_missing_native_capacity_query_fails_closed() -> None:
    namespace = _snapshot_functions()
    owner = SimpleNamespace(check_current=lambda: None, _library=SimpleNamespace())
    with pytest.raises(NotImplementedError, match="capacity query"):
        namespace["cuda_integral_gradient_additional_device_bytes"](owner)


@pytest.mark.parametrize("backend", ("cpu", "cuda"))
@pytest.mark.parametrize("fitted_range", (False, True))
def test_shared_snapshot_mixed_source_wire(backend: str, fitted_range: bool) -> None:
    namespace = _snapshot_functions()
    checks = []
    correction = np.array([[0.2, -0.1, 0.3]])

    def evaluate(
        batch: object,
        handle: object,
        lr: object,
        lr_count: int,
        output: object,
        count: int,
        budget: int,
        usage: object,
        usage_count: int,
    ) -> int:
        checks.append("native")
        assert budget == 4096 and count == 15 and usage_count == 9
        assert lr_count == (3 if backend == "cpu" and not fitted_range else 0)
        if backend == "cpu" and not fitted_range:
            np.testing.assert_array_equal(
                np.ctypeslib.as_array(lr, shape=(3,)), correction.ravel()
            )
        else:
            assert lr is None
        np.ctypeslib.as_array(output, shape=(count,))[:] = np.arange(count)
        return 0

    owner = SimpleNamespace(
        density_fitted=True,
        range_density_fitted=fitted_range,
        backend=backend,
        check_current=lambda: checks.append("current"),
        _library=SimpleNamespace(
            generativeqc_ks_snapshot_mixed_density_fitted_integral_gradient_v1=evaluate,
        ),
        _batch=SimpleNamespace(_batch=None, _context=None),
        _handle=None,
    )
    output, work = namespace["mixed_density_fitted_integral_derivatives"](
        owner,
        1,
        4096,
        lr_correction=correction if backend == "cpu" and not fitted_range else None,
    )
    assert output.shape == (5, 1, 3)
    assert checks[0] == checks[-1] == "current" and "native" in checks
    assert work["mixed_rsh_df_provider"] == 1
    assert work["additional_device_peak_includes_lazy_lr"] == (
        backend == "cuda" and not fitted_range
    )


def test_shared_snapshot_mixed_source_missing_symbol_fails_closed() -> None:
    namespace = _snapshot_functions()
    owner = SimpleNamespace(
        density_fitted=True,
        range_density_fitted=False,
        backend="cpu",
        check_current=lambda: None,
        _library=SimpleNamespace(),
    )
    with pytest.raises(NotImplementedError, match="mixed density-fitted source bridge"):
        namespace["mixed_density_fitted_integral_derivatives"](
            owner,
            1,
            4096,
            lr_correction=np.zeros((1, 3)),
        )


def test_cpu_mixed_snapshot_wire_uses_separate_range_lease() -> None:
    namespace = _snapshot_functions()
    checks = []

    def evaluate(
        batch: object,
        handle: object,
        values: object,
        count: int,
        publication_budget: int,
        range_budget: int,
        work: object,
        work_count: int,
    ) -> int:
        assert count == 15 and publication_budget == 2048 and range_budget == 4096
        assert work_count == 13
        np.ctypeslib.as_array(values, shape=(count,))[:] = np.arange(count)
        np.ctypeslib.as_array(work, shape=(work_count,))[:] = [
            100,
            0,
            5000,
            240,
            0,
            24,
            0,
            0,
            0,
            512,
            4,
            8,
            12,
        ]
        return 0

    owner = SimpleNamespace(
        density_fitted=True,
        backend="cpu",
        range_density_fitted=False,
        metadata=(0, 0, 0, 1),
        check_current=lambda: checks.append("current"),
        _library=SimpleNamespace(
            generativeqc_ks_snapshot_cpu_mixed_integral_gradient_v1=evaluate
        ),
        _batch=SimpleNamespace(_batch=None, _context=None),
        _handle=None,
    )
    output, resources, receipt = namespace["cpu_mixed_integral_derivatives"](
        owner, 1, 2048, 4096
    )
    assert output.shape == (5, 1, 3)
    assert checks == ["current", "current"]
    assert resources["mixed_rsh_df_provider"] == 1
    assert not resources["additional_device_peak_includes_lazy_lr"]
    assert receipt == {
        "native_range_numeric_bytes": 512,
        "native_range_canonical_ao_quartets": 4,
        "native_range_primitive_records": 8,
        "native_range_recurrence_evaluations": 12,
    }


@pytest.mark.parametrize(
    ("density_fitted", "backend", "range_density_fitted"),
    ((False, "cpu", False), (True, "cuda", False), (True, "cpu", True)),
)
def test_cpu_mixed_snapshot_wire_declines_outside_exact_cpu_route(
    density_fitted: bool, backend: str, range_density_fitted: bool
) -> None:
    namespace = _snapshot_functions()
    owner = SimpleNamespace(
        density_fitted=density_fitted,
        backend=backend,
        range_density_fitted=range_density_fitted,
        _library=SimpleNamespace(),
    )
    assert namespace["cpu_mixed_integral_derivatives"](owner, 1, 64, 64) is None


def test_cpu_mixed_snapshot_wire_retains_unavailable_provider_fallback() -> None:
    namespace = _snapshot_functions()
    owner = SimpleNamespace(
        density_fitted=True,
        backend="cpu",
        range_density_fitted=False,
        metadata=(0, 0, 0, 1),
        check_current=lambda: None,
        _library=SimpleNamespace(
            generativeqc_ks_snapshot_cpu_mixed_integral_gradient_v1=lambda *args: 2
        ),
        _batch=SimpleNamespace(_batch=None, _context=None),
        _handle=None,
    )
    assert namespace["cpu_mixed_integral_derivatives"](owner, 1, 64, 64) is None


@pytest.mark.parametrize(
    "mixed,fitted_range", [(False, False), (True, False), (True, True)]
)
def test_wire_scope_names_additional_lr_without_double_count(
    mixed: bool, fitted_range: bool
) -> None:
    namespace = _snapshot_functions()

    def evaluate(
        batch: object,
        handle: object,
        values: object,
        count: int,
        budget: int,
        usage: object,
        slots: int,
    ) -> int:
        assert slots == 9 and count == 15 and budget == 5000
        np.ctypeslib.as_array(ct.cast(values, ct.POINTER(ct.c_double)), shape=(count,))[
            :
        ] = 0
        np.ctypeslib.as_array(ct.cast(usage, ct.POINTER(ct.c_uint64)), shape=(slots,))[
            :
        ] = [100, 0, 5000, 240, 0, 24, 0, 0, 0]
        return 0

    owner = SimpleNamespace(
        backend="cuda",
        density_fitted=mixed,
        range_density_fitted=fitted_range,
        check_current=lambda: None,
        _library=SimpleNamespace(
            generativeqc_ks_snapshot_cuda_integral_gradient_v1=evaluate
        ),
        _batch=SimpleNamespace(_batch=None, _context=None),
        _handle=None,
    )
    output, work = namespace["cuda_integral_derivatives"](
        owner, 1, 5000, range_exchange=True
    )
    assert output.shape == (5, 1, 3) and work["retained_device_bytes"] == 100
    if mixed:
        assert work["mixed_rsh_additional_device_peak_bytes"] == 5000
        assert "one_electron_device_peak_bytes" not in work
        assert work["compact_source_publication_host_peak_bytes"] == 240
        assert work["density_fitted_response_resources_included"] == 0
        assert work["additional_device_peak_includes_lazy_lr"] == (not fitted_range)
    else:
        assert work["one_electron_device_peak_bytes"] == 5000
        assert "mixed_rsh_additional_device_peak_bytes" not in work
        assert "density_fitted_response_resources_included" not in work


def test_composite_reuses_resource_decoder_and_marks_partial_df_bound() -> None:
    source = (ROOT / "python/generativeqc/_stationary_composite_cuda.py").read_text()
    assert "_integral_source_resources(" in source
    assert '"additional_bounds_exclude_df_response"' in source


_PREFIX = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "dft/mixed_rsh_df_sources.hpp"
#include "runtime/resource_ledger.hpp"
#define GENERATIVEQC_HAS_CUDA 1
using namespace generativeqc;
using cudaStream_t = void*;
using cudaEvent_t = void*;
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaEventDisableTiming = 1;
static std::vector<std::string> trace;
static int fail_call = 0, device_bytes = 4096, constructed = 0;
static std::size_t seen_host = 0, seen_device = 0;
static int cudaSetDevice(int) {
  trace.push_back("device");
  return fail_call == 1 ? 1 : 0;
}
static const char* cudaGetErrorString(int) { return "injected error"; }
static int cudaEventCreateWithFlags(cudaEvent_t* x, int) {
  trace.push_back("create");
  *x = (void*)3;
  return fail_call == 2 ? 1 : 0;
}
static int cudaEventRecord(cudaEvent_t, cudaStream_t) {
  trace.push_back("record");
  return fail_call == 3 ? 1 : 0;
}
static int cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, int) {
  trace.push_back("wait");
  return fail_call == 4 ? 1 : 0;
}
static int cudaEventDestroy(cudaEvent_t) {
  trace.push_back("destroy");
  return 0;
}
namespace generativeqc::runtime {
struct CudaDeviceScope {
  cudaError_t status_{cudaSuccess};
  CudaDeviceScope(int device, std::nothrow_t) noexcept : status_(cudaSetDevice(device)) {}
  cudaError_t status() const noexcept { return status_; }
};
}
struct System {
  std::vector<int> atoms{1};
  std::vector<int> ecp_terms;
};
struct CpuMixedRangeWork {
  std::size_t maximum_bytes{};
  std::array<std::uint64_t, 4> usage{};
};
namespace generativeqc::scf {
namespace reference {
using Matrix = std::vector<double>;
}
constexpr bool native_range_force_available = false;
bool cpu_stationary_direct_force_work_admitted(const System&, bool, std::size_t, std::size_t) {
  throw std::logic_error("CUDA bridge probe must not admit CPU range work");
}
struct CpuStationaryExactLrGradient {
  std::vector<double> sources;
  std::size_t numeric_capacity{};
  std::uint64_t canonical_ao_quartets{}, primitive_records{}, recurrence_evaluations{};
};
CpuStationaryExactLrGradient cpu_stationary_exact_lr_correction(
    const System&, std::span<const double>, std::span<const double>, unsigned, double, double,
    std::size_t) {
  throw std::logic_error("CUDA bridge probe must not compute a CPU correction");
}
enum class FockSpin { Restricted, Unrestricted };
enum class FockBackend { Cuda, Cpu };
enum class FockOperator { FullRange, LongRange };
enum class FockApproximation { DensityFitted, Exact };
struct Term {
  bool present = true;
  double coefficient = 1;
  FockOperator op = FockOperator::FullRange;
  double omega = 0;
  FockApproximation approximation = FockApproximation::DensityFitted;
  bool operator==(const Term&) const = default;
};
struct Spec {
  FockSpin spin = FockSpin::Restricted;
  unsigned derivative_order = 0;
  Term coulomb;
  Term exchange;
  bool operator==(const Spec&) const = default;
};
struct ResolvedFockBuild {
  Spec spec;
  FockBackend backend = FockBackend::Cuda;
  double screening_tolerance = 1e-12;
  double metric_relative_threshold = 1e-10;
  bool operator==(const ResolvedFockBuild&) const = default;
};
struct CudaDfBorrowedOccupiedFactor {
  int device_id;
  const double* coefficients;
  std::size_t nbf, rank;
  void* stream;
};
struct PreparedFockPlan {
  ResolvedFockBuild model;
  std::size_t budget = 0;
  PreparedFockPlan() = default;
  PreparedFockPlan(const System&, void*, ResolvedFockBuild m, int, std::size_t b, unsigned)
      : model(m), budget(b) {
    ++constructed;
    trace.push_back("allocate");
    if (fail_call == 7) throw std::bad_alloc();
  }
  const ResolvedFockBuild& strategy() const { return model; }
  bool matches_system(const System&) const { return true; }
  struct Diagnostic {
    std::size_t nbf = 2, device_bytes = 100;
  };
  Diagnostic diagnostic() const { return {2, budget ? budget : 100}; }
  reference::Matrix retained_energy_derivative(const reference::Matrix&,
                                               const reference::Matrix&) const {
    return {2, 2, 2};
  }
  reference::Matrix retained_exchange_derivative_with_occupied_factor(
      const reference::Matrix&, const CudaDfBorrowedOccupiedFactor& factor) const {
    if (!factor.coefficients || factor.nbf != 2 || factor.rank != 1)
      throw std::runtime_error("LR response lost its canonical occupied factor");
    trace.push_back("fitted-lr-factor");
    return {2, 2, 2};
  }
};
struct Binding {
  int device_id = 0;
  std::size_t nbf = 2;
  cudaStream_t stream = (void*)2;
  std::size_t retained_device_bytes;
  explicit operator bool() const { return true; }
};
Binding prepared_cuda_direct_derivative_binding(const PreparedFockPlan&) {
  return {0, 2, (void*)2, (std::size_t)device_bytes};
}
generativeqc_status execute_prepared_cuda_direct_long_range_derivatives_device(
    const PreparedFockPlan&, const double*, const double*, std::size_t, std::vector<double>& out,
    std::string&) {
  trace.push_back("lr");
  out.assign(3, 2);
  return fail_call == 5 ? GENERATIVEQC_STATUS_NUMERICAL_FAILURE : GENERATIVEQC_STATUS_SUCCESS;
}
}
namespace generativeqc::dft {
struct Model {
  unsigned spins = 1;
  int device = 0;
  bool operator==(const Model&) const = default;
};
struct Identity {
  Model model;
  bool operator==(const Identity&) const = default;
};
struct CudaKsFinalStateToken {
  Identity identity;
  int generation = 1;
  bool operator==(const CudaKsFinalStateToken&) const = default;
};
struct VerifiedKsFinalState {
  std::vector<scf::reference::Matrix> density{{1, 0, 0, 1}}, weighted_density{{1, 0, 0, 1}};
};
struct CudaKsResidentDensityBinding {
  int device_id = 0;
  std::size_t matrix_elements = 4;
  unsigned spins = 1;
  void* stream = (void*)1;
  const double* alpha = (double*)1;
  const double* beta = nullptr;
  explicit operator bool() const { return true; }
};
struct CudaKsResidentOccupiedFactorBinding {
  int device_id = 0;
  const double* coefficients = nullptr;
  std::size_t nbf = 2, rank = 1;
  void* stream = (void*)1;
  explicit operator bool() const { return coefficients != nullptr; }
};
struct MockCuda {
  bool projection_available = true;
  generativeqc_status resident_final_occupied_factor(
      const CudaKsFinalStateToken&, CudaKsResidentOccupiedFactorBinding& binding, std::string&) {
    if (!projection_available) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    binding.coefficients = (double*)1;
    return GENERATIVEQC_STATUS_SUCCESS;
  }
  generativeqc_status resident_final_density(const CudaKsFinalStateToken& t,
                                             CudaKsResidentDensityBinding& b, std::string&) {
    trace.push_back("resident");
    b.spins = t.identity.model.spins;
    b.beta = b.spins == 2 ? (double*)2 : nullptr;
    return t.generation == 1 ? GENERATIVEQC_STATUS_SUCCESS : GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
};
}
enum class KsProviderPurpose { scf, derivative_only };
std::size_t ks_provider_bytes(const System&, generativeqc_backend, unsigned,
                             KsProviderPurpose purpose) {
  if (purpose != KsProviderPurpose::derivative_only)
    throw std::runtime_error("lazy LR owner requested the SCF capacity envelope");
  return device_bytes;
}
class Harness {
 public:
  const runtime::DeviceCapacityReservation* capacity_{};
  System system_;
  System basis_;
  scf::PreparedFockPlan fock_;
  std::optional<scf::ResolvedFockBuild> range_strategy_;
  std::unique_ptr<scf::PreparedFockPlan> range_correction_, range_derivative_correction_;
  std::unique_ptr<dft::MockCuda> cuda_ = std::make_unique<dft::MockCuda>();
  generativeqc_backend backend_ = GENERATIVEQC_BACKEND_CUDA;
  // Mirror the real prepared-owner NumericCap/DF admission guard. This
  // extracted-source fixture must fail before touching the lazy LR producer.
  [[nodiscard]] bool has_energy_only_df_capacity_promise() const noexcept {
    return capacity_ && backend_ == GENERATIVEQC_BACKEND_CUDA &&
           fock_.strategy().spec.coulomb.approximation == scf::FockApproximation::DensityFitted;
  }
  struct Options {
    generativeqc_density_fitting_mode density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CUDA;
    generativeqc_precision_mode precision_mode = GENERATIVEQC_PRECISION_FP64;
  } options_;
  struct Execution {
    bool range_exchange = true;
    bool density_fitted_range_exchange = false;
    double range_omega = .3, short_range_exchange = .15, long_range_exchange = 1.;
  } execution_plan_;
  Harness() {
    fock_.model.spec.exchange.coefficient = -.075;
    range_strategy_ = fock_.model;
    auto& c = range_strategy_->spec;
    c.coulomb.present = false;
    c.exchange.coefficient = -.425;
    c.exchange.op = scf::FockOperator::LongRange;
    c.exchange.omega = .3;
    c.exchange.approximation = scf::FockApproximation::Exact;
    range_correction_ = std::make_unique<scf::PreparedFockPlan>();
    range_correction_->model = *range_strategy_;
  }
  generativeqc_status read_final_state(const dft::CudaKsFinalStateToken&, bool,
                                       dft::VerifiedKsFinalState&, std::string&) {
    trace.push_back("read");
    return GENERATIVEQC_STATUS_SUCCESS;
  }
  generativeqc_status final_state_token(dft::CudaKsFinalStateToken& t, std::string&) {
    trace.push_back("token");
    t.identity.model.spins = fock_.model.spec.spin == scf::FockSpin::Restricted ? 1U : 2U;
    if (fail_call == 6) t.generation = 2;
    return GENERATIVEQC_STATUS_SUCCESS;
  }
  generativeqc_status density_fitted_integral_gradient(
      const dft::CudaKsFinalStateToken&, const std::vector<scf::reference::Matrix>&,
      const std::vector<scf::reference::Matrix>&, std::vector<double>& out, std::size_t budget,
      std::array<std::uint64_t, 9>& work, std::string&, bool,
      std::optional<std::size_t> device_budget = std::nullopt) {
    trace.push_back("df");
    // Primary response consumes U, but the separately borrowed C stays live.
    cuda_->projection_available = false;
    seen_host = budget;
    seen_device = device_budget.value_or(budget);
    out.assign(12, 1);
    work[0] = 100;
    work[2] = seen_device;
    work[3] = 192;
    return GENERATIVEQC_STATUS_SUCCESS;
  }
"""

_SUFFIX = r"""
}
;
static void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}
int main() {
  const dft::CudaKsFinalStateToken token{};
  std::vector<double> out;
  std::array<std::uint64_t, 9> work{};
  std::string detail;
  std::vector<scf::reference::Matrix> dw{{1, 0, 0, 1}};
  {
    Harness owner;
    owner.execution_plan_.density_fitted_range_exchange = true;
    owner.range_strategy_->spec.exchange.approximation = scf::FockApproximation::DensityFitted;
    owner.range_correction_->model = *owner.range_strategy_;
    constructed = 0;
    std::size_t capacity = 1;
    auto query = owner.cuda_integral_gradient_additional_device_bytes(token, capacity, detail);
    require(query == GENERATIVEQC_STATUS_SUCCESS && capacity == 0 && constructed == 0,
            "full RI-K reserved or allocated a lazy Direct LR owner");
    auto result = owner.mixed_rsh_df_integral_gradient(
        token, out, 5000, work, detail, &dw, &dw);
    require(result == GENERATIVEQC_STATUS_SUCCESS && out.size() == 15 && constructed == 0,
            "full RI-K did not differentiate its retained fitted owner");
    require(std::find(trace.begin(), trace.end(), "fitted-lr-factor") != trace.end(),
            "full RI-K failed to acquire C before primary projection consumption");
  }
  {
    Harness owner;
    auto ledger = std::make_shared<runtime::DeviceResourceLedger>();
    // The zero-byte reservation is a real promise, not fabricated pointer
    // metadata. A promised CUDA DF owner must reject derivative work.
    runtime::DeviceCapacityReservation promise(ledger, 0);
    owner.capacity_ = &promise;
    require(owner.has_energy_only_df_capacity_promise(),
            "fixture did not carry the prepared CUDA DF energy-only promise");
    owner.backend_ = GENERATIVEQC_BACKEND_CPU_REFERENCE;
    require(!owner.has_energy_only_df_capacity_promise(),
            "CPU DF owner was incorrectly classified as CUDA energy-only");
    owner.backend_ = GENERATIVEQC_BACKEND_CUDA;
    owner.fock_.model.spec.coulomb.approximation = scf::FockApproximation::Exact;
    require(!owner.has_energy_only_df_capacity_promise(),
            "Direct owner was incorrectly classified as DF energy-only");
    owner.fock_.model.spec.coulomb.approximation = scf::FockApproximation::DensityFitted;
    constructed = 0;
    trace.clear();
    out.assign(3, 99);
    work.fill(99);
    auto result = owner.mixed_rsh_df_integral_gradient(
        token, out, 5000, work, detail, &dw, &dw);
    require(result == GENERATIVEQC_STATUS_NOT_IMPLEMENTED && out.empty() &&
                std::all_of(work.begin(), work.end(), [](auto value) { return value == 0; }) &&
                detail.find("energy-only") != std::string::npos,
            "promised CUDA DF gradients were not refused before derivative work");
    require(constructed == 0 && trace.empty(),
            "promised CUDA DF gradients allocated or executed a derivative owner");
  }
  for (auto fitting_mode : {GENERATIVEQC_DENSITY_FITTING_CUDA,
                           GENERATIVEQC_DENSITY_FITTING_AUTO}) {
    Harness owner;
    owner.options_.density_fitting_mode = fitting_mode;
    constructed = 0;
    std::size_t capacity{};
    auto query = owner.cuda_integral_gradient_additional_device_bytes(token, capacity, detail);
    require(query == GENERATIVEQC_STATUS_SUCCESS && capacity == 4096 && constructed == 0,
            "cold capacity query allocated or changed its native bound");
    auto result = owner.mixed_rsh_df_integral_gradient(
        token, out, 5000, work, detail, &dw, &dw);
    require(result == GENERATIVEQC_STATUS_SUCCESS && out.size() == 15,
            "resolved CUDA DF mode was rejected");
    require(constructed == 1, "resolved CUDA DF mode bypassed its lazy LR owner");
    query = owner.cuda_integral_gradient_additional_device_bytes(token, capacity, detail);
    require(query == GENERATIVEQC_STATUS_SUCCESS && capacity == 4096 && constructed == 1,
            "warm capacity query changed its bound or allocated another owner");
  }
  for (bool disabled_fitting : {false, true}) {
    Harness owner;
    if (disabled_fitting)
      owner.options_.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
    else
      owner.backend_ = GENERATIVEQC_BACKEND_CPU_REFERENCE;
    constructed = 0;
    auto result = owner.mixed_rsh_df_integral_gradient(
        token, out, 5000, work, detail, &dw, &dw);
    require(result == GENERATIVEQC_STATUS_NOT_IMPLEMENTED && out.empty() && constructed == 0,
            "non-CUDA/non-fitted owner acquired mixed stationary sources");
  }
  for (auto spin : {scf::FockSpin::Restricted, scf::FockSpin::Unrestricted}) {
    Harness owner;
    owner.backend_ = GENERATIVEQC_BACKEND_CPU_REFERENCE;
    owner.fock_.model.backend = scf::FockBackend::Cpu;
    owner.range_strategy_->backend = scf::FockBackend::Cpu;
    owner.fock_.model.spec.spin = spin;
    owner.range_strategy_->spec.spin = spin;
    const double factor = spin == scf::FockSpin::Restricted ? -.5 : -1.;
    owner.fock_.model.spec.exchange.coefficient = factor * .15;
    owner.range_strategy_->spec.exchange.coefficient = factor * (1. - .15);
    owner.range_correction_->model = *owner.range_strategy_;
    dft::CudaKsFinalStateToken cpu_token;
    cpu_token.identity.model.spins = spin == scf::FockSpin::Restricted ? 1U : 2U;
    constructed = 0;
    trace.clear();
    std::vector<double> correction{.17, -.12, .04};
    auto result = owner.mixed_rsh_df_integral_gradient(
        cpu_token, out, 5000, work, detail, &dw, &dw, correction);
    require(result == GENERATIVEQC_STATUS_SUCCESS && out.size() == 15,
            "CPU mixed bridge rejected its matching providers");
    require(constructed == 0 && trace == std::vector<std::string>{"df", "token"},
            "CPU mixed bridge acquired a CUDA owner or exported density");
    for (std::size_t coordinate = 0; coordinate < correction.size(); ++coordinate)
      require(std::abs(out[9 + coordinate] + out[12 + coordinate] -
                       (1. + correction[coordinate])) < 1e-14,
              "CPU SR/LR recomposition changed the mixed total");
    result = owner.mixed_rsh_df_integral_gradient(
        cpu_token, out, 5000, work, detail, &dw, &dw, {});
    require(result == GENERATIVEQC_STATUS_INVALID_ARGUMENT && out.empty(),
            "CPU mixed bridge fabricated a missing LR source");
    fail_call = 6;
    result = owner.mixed_rsh_df_integral_gradient(
        cpu_token, out, 5000, work, detail, &dw, &dw, correction);
    require(result == GENERATIVEQC_STATUS_INVALID_ARGUMENT && out.empty(),
            "CPU mixed bridge published after its token changed");
    fail_call = 0;
  }
  for (auto budget : {240U, 4095U, 4096U}) {
    Harness h;
    constructed = 0;
    trace.clear();
    auto status = h.mixed_rsh_df_integral_gradient(token, out, budget, work, detail, &dw, &dw);
    require(status == GENERATIVEQC_STATUS_OUT_OF_MEMORY, "lazy LR allocation bypassed admission");
    require(constructed == 0 && out.empty(),
            "rejection allocated a derivative owner or published data");
  }
  Harness h;
  constructed = 0;
  for (int repeat = 0; repeat < 2; ++repeat) {
    auto status = h.mixed_rsh_df_integral_gradient(token, out, 4336, work, detail, &dw, &dw);
    require(status == GENERATIVEQC_STATUS_SUCCESS && out.size() == 15, "admitted bridge failed");
    require(constructed == 1, "lazy derivative owner was not reused");
    require(seen_host == 4336 && seen_device == 240, "host and device allowances were conflated");
    require(work[0] == 100 && work[2] == 4336, "additional LR peak omitted or double-counted");
  }
  auto status = h.mixed_rsh_df_integral_gradient(token, out, 240, work, detail, &dw, &dw);
  require(status == GENERATIVEQC_STATUS_OUT_OF_MEMORY && out.empty(),
          "reuse escaped a tighter cap");
  for (int injected = 0; injected <= 7; ++injected) {
    Harness owner;
    fail_call = injected;
    trace.clear();
    auto result =
        owner.mixed_rsh_df_integral_gradient(token, out, 5000, work, detail, &dw, &dw);
    require((injected == 0) == (result == GENERATIVEQC_STATUS_SUCCESS),
            "wrong injected-error status");
    if (injected) require(out.empty(), "failure published source rows");
    if (injected == 3 || injected == 4)
      require(std::count(trace.begin(), trace.end(), "destroy") == 1,
              "failed event dependency leaked its event");
    if (injected == 0) {
      const auto record = std::find(trace.begin(), trace.end(), "record");
      const auto wait = std::find(trace.begin(), trace.end(), "wait");
      const auto lr = std::find(trace.begin(), trace.end(), "lr");
      require(record < wait && wait < lr, "LR consumer ran before its producer dependency");
    }
  }
  std::cout
      << "mixed bridge admission, reuse, independent host allowance, peak and error paths passed\n";
}
"""
