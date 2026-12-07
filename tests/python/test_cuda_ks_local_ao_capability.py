"""Host regression for component-wise CUDA KS local-AO admission."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from _cc_owner_test_support import compile_owner
from _cpp_source_support import cpp_function_definition
from generativeqc_compiler.dft.xc_contraction_cuda import XcMatrixSchedule, _emit_tiled
from generativeqc_compiler.dft.xc_density_lowering import emit_density_binding

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]


def _guard() -> str:
    source = (ROOT / "src/dft/cuda_ks.cpp").read_text()
    start = source.index("    const char* ao_selection = std::getenv(")
    end = source.index("    constexpr std::size_t ao_map_host_budget", start)
    return source[start:end]


def test_local_ao_guard_depends_on_layout_capability_not_method_or_schedule(
    tmp_path: Path,
    native_cxx: NativeCxx,
) -> None:
    guard = _guard()
    assert "cuda_xc_execution_capabilities(xc_layout).local_ao_selection" in guard
    assert "precision_schedule" not in guard
    assert "SemilocalFamily" not in guard

    unit = tmp_path / "guard.cpp"
    executable = tmp_path / "guard"
    unit.write_text(
        r"""
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

struct Layout { bool selectable{}; };
struct Capabilities { bool local_ao_selection{}, mixed_density_contraction{}; };
Capabilities cuda_xc_execution_capabilities(const Layout& layout) {
  return {layout.selectable, false};
}

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  if (std::string(argv[1]) == "unset")
    unsetenv("GENERATIVEQC_CUDA_KS_ACTIVE_AO");
  else
    setenv("GENERATIVEQC_CUDA_KS_ACTIVE_AO", argv[1], 1);
  Layout xc_layout{std::string(argv[2]) == "capable"};
  const bool host_unfused = std::string(argv[3]) == "host";
  try {
"""
        + guard
        + r"""
    std::cout << (select_ao ? "local" : "dense");
  } catch (const std::invalid_argument&) {
    std::cout << "rejected";
  }
}
"""
    )
    native_cxx.build_executable(
        [unit], executable, compile_args=("-std=c++20", "-Wall", "-Wextra", "-Werror")
    )

    cases = {
        ("unset", "blocked", "host"): "dense",
        ("unset", "capable", "device"): "local",
        ("0", "capable", "device"): "dense",
        ("0", "blocked", "host"): "dense",
        ("1", "capable", "device"): "local",
        ("1", "blocked", "device"): "rejected",
        ("1", "capable", "host"): "rejected",
        ("yes", "capable", "device"): "rejected",
    }
    for args, expected in cases.items():
        result = subprocess.run(
            [str(executable), *args],
            capture_output=True,
            text=True,
            check=True,
            env=os.environ.copy(),
        )
        assert result.stdout == expected


def test_prepared_density_preserves_local_ao_component_precision(
    tmp_path: Path,
) -> None:
    """Run the real KS admission/accounting block with bounded provider facts."""
    source = (ROOT / "src/dft/cuda_ks.cpp").read_text()
    panel_header = (ROOT / "src/tensor/cuda_panel_product.hpp").read_text()
    reservation_start = panel_header.index(
        "  static constexpr std::size_t host_reservation"
    )
    reservation_end = panel_header.index(";", reservation_start) + 1
    optional_start = source.index("    const bool optional_xc_admitted =")
    optional_end = source.index("    // Maps share one arena", optional_start)
    prepare_start = source.index(
        "        const auto admitted_precision = resolve_cuda_ks_iteration_precision("
    )
    prepare_end = source.index("        prepared_ao_work =", prepare_start)
    start = source.index(
        "      const auto iteration_precision = resolve_cuda_ks_iteration_precision("
    )
    end = source.index("      // Provider selection stays inside", start)
    block = source[start:end]
    assert (
        "cuda_xc_execution_capabilities(xc_layout).mixed_density_contraction" in block
    )
    assert (
        "iteration_precision.uses_lower_precision(cuda_ks_precision_region::kCoulombJ)"
        in block
    )
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("requires a host C++ compiler")
    unit, executable = tmp_path / "prepared.cpp", tmp_path / "prepared"
    unit.write_text(
        r"""
#include <algorithm>
#include <cassert>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <string>
#include "dft/cuda_ks.hpp"
#include "dft/cuda_ks_precision.hpp"
#include "dft/ks_tile_policy.hpp"
#include "runtime/bounded_workspace.hpp"
#include "runtime/cuda_fp64_matrix_policy.hpp"
#include "runtime/resource_ledger.hpp"
using namespace generativeqc;
using namespace generativeqc::dft;
namespace generativeqc::tensor {
struct PreparedPanelProduct {
"""
        + panel_header[reservation_start:reservation_end]
        + r"""
};
struct PanelProductDiagnostic {
  std::size_t matrix_bytes{}, provider_allowance{}, host_bytes{};
};
}
std::size_t sum(std::size_t left, std::size_t right) {
  return runtime::size_add(left, right, "test resource overflow");
}
std::size_t product(std::size_t left, std::size_t right) {
  return runtime::size_mul(left, right, "test resource overflow");
}
"""
        + "namespace generativeqc::dft {\n"
        + "// Scalar layout facts supplied to the production capacity policy.\n"
        + "struct CudaXcLayout { std::size_t jets, work_jets, nao, npoint, tile_points = 1024; bool local_ao{}; };\n"
        + cpp_function_definition(source, "cuda_ks_point_batch_budget")
        + "\n}\n"
        + r"""
struct Layout : CudaXcLayout {
  bool mixed_density_contraction;
  explicit Layout(bool capable) : mixed_density_contraction(capable) {
    jets=4; work_jets=1; nao=128; npoint=1U << 19;
  }
};
Layout cuda_xc_execution_capabilities(const Layout& layout) { return layout; }
namespace cuda_xc_detail {
bool mixed_matrix_contractions_supported(const Layout&) {
  throw std::logic_error("AUTO/FP64 must not query Fast-only matrix admission");
}
}
// Ordinary AUTO/FP64 must leave nonlocal arithmetic and its counters strict.
std::uint64_t* mixed_coulomb_work_counter() {
  throw std::logic_error("ordinary precision must not borrow mixed nonlocal counters");
}
int cudaMemsetAsync(void*, int, std::size_t, int) {
  throw std::logic_error("ordinary precision must not initialize mixed nonlocal counters");
}
void check(int status) { assert(status == 0); }
struct cudaDeviceProp { int major{}, singleToDoublePrecisionPerfRatio{}; };
constexpr int cudaSuccess = 0, cudaErrorNotSupported = 801, cudaErrorInvalidValue = 1;
int cudaGetDeviceProperties(cudaDeviceProp*, int) {
  throw std::logic_error("small density-only panels must not query optional matrix capability");
}
int cudaMemGetInfo(std::size_t*, std::size_t*) {
  throw std::logic_error("ordinary density admission must not quote the compact potential");
}
int cudaGetLastError() { return cudaSuccess; }
// Provider facts are stubbed; the extracted production block owns the choice
// between strict generated J and admitted mixed arithmetic.
struct Provider {
  bool generated;
  bool cuda_direct_source() const { return generated; }
  struct Strategy { int spec{}; };
  Strategy strategy() const { return {}; }
};
struct PhaseSource {
  bool enabled;
  bool active() const { return enabled; }
};
namespace generativeqc::scf {
bool cuda_direct_jk_generated_coulomb_available(bool generated, int) { return generated; }
}
struct Xc {
  struct Binding { struct Precision { runtime::PrecisionDirective arithmetic; } precision; };
  Binding admitted{}, strict{{runtime::strict_fp64_precision()}};
  bool capable;
  bool qualified{};
  std::size_t reserved{};
  tensor::PanelProductDiagnostic diagnostic{};
  tensor::PanelProductDiagnostic potential_diagnostic{};
  void prepare_potential(std::size_t, std::uint64_t replays, bool compact) {
    assert(replays == 50);
    assert(!compact);
  }
  const tensor::PanelProductDiagnostic& potential_lowering() const { return potential_diagnostic; }
  struct BatchPlan { std::size_t device_bytes{}, tiles = 1; } batch;
  std::size_t batch_tiles{}, batch_budget{};
  bool batch_compact{}, batch_ragged{};
  void prepare_point_batches(std::size_t tiles, std::size_t budget, bool compact, bool ragged) {
    batch_tiles = tiles; batch_budget = budget;
    batch_compact = compact;
    batch_ragged = ragged;
    batch.device_bytes = admitted.precision.arithmetic.is_strict_fp64() && budget >= 64 ? 64 : 0;
    batch.tiles = batch.device_bytes ? tiles : 1;
  }
  const BatchPlan& point_batch_plan() const { return batch; }
  bool has_point_batch_launcher() const { return true; }
  std::size_t resident_ao_budget{};
  void prepare_resident_ao(std::size_t budget) { resident_ao_budget = budget; }
  std::size_t resident_ao_bytes() const { return resident_ao_budget && batch.device_bytes ? 128 : 0; }
  void prepare_mixed_matrix_contractions() {
    throw std::logic_error("AUTO/FP64 must not prepare Fast-only matrix arithmetic");
  }
  void prepare_density(runtime::PrecisionDirective directive, std::uint64_t replays,
                       std::size_t budget, std::size_t automatic_budget) {
    (void)automatic_budget;
    assert(replays == 50);
    // A mapped layout must receive the narrowed strict directive at setup.
    assert(capable || directive.is_strict_fp64());
    admitted.precision.arithmetic = directive;
    reserved = budget;
    const bool selected = qualified && budget >= 160;
    diagnostic = {selected ? 64U : 0U, selected ? 96U : 0U,
                  tensor::PreparedPanelProduct::host_reservation};
  }
  const tensor::PanelProductDiagnostic* density_provider_diagnostic() const {
    return reserved ? &diagnostic : nullptr;
  }
  const Binding& density_binding(runtime::PrecisionPhase phase) const {
    return phase == runtime::PrecisionPhase::Admitted ? admitted : strict;
  }
};
int main() {
  for (unsigned ragged = 0; ragged < 3; ++ragged) {
    unsetenv("GENERATIVEQC_CUDA_XC_RAGGED_BATCH");
    if (ragged)
      setenv("GENERATIVEQC_CUDA_XC_RAGGED_BATCH", ragged == 1 ? "0" : "1", 1);
  for (unsigned compact = 0; compact < 3; ++compact) {
    unsetenv("GENERATIVEQC_CUDA_XC_COMPACT_BATCH");
    if (compact)
      setenv("GENERATIVEQC_CUDA_XC_COMPACT_BATCH", compact == 1 ? "0" : "1", 1);
  for (bool budgeted : {false, true}) {
    runtime::active_device_resource_ledger = budgeted
        ? std::make_shared<runtime::DeviceResourceLedger>() : nullptr;
    const int device = 0;
"""
        + source[optional_start:optional_end]
        + r"""
  for (unsigned batching = 0; batching < 6; ++batching) {
    unsetenv("GENERATIVEQC_CUDA_XC_BATCH_TILES");
    unsetenv("GENERATIVEQC_CUDA_XC_BATCH_BYTES");
    if (batching && batching < 4) {
      setenv("GENERATIVEQC_CUDA_XC_BATCH_TILES", batching == 1 ? "1" : "4", 1);
      setenv("GENERATIVEQC_CUDA_XC_BATCH_BYTES", batching == 2 ? "0" : "4096", 1);
    }
    if (batching == 4) setenv("GENERATIVEQC_CUDA_XC_BATCH_TILES", "0", 1);
    if (batching == 5) setenv("GENERATIVEQC_CUDA_XC_BATCH_BYTES", "0", 1);
  for (bool capable : {false, true}) for (bool automatic : {false, true})
    for (bool nonlocal : {false, true})
      for (auto qualification : {CudaXcCapability::Unavailable,
                                 CudaXcCapability::QualificationRequired,
                                 CudaXcCapability::Qualified})
      for (std::size_t host : {std::size_t{0},
                               tensor::PreparedPanelProduct::host_reservation - 1,
                               tensor::PreparedPanelProduct::host_reservation,
                               tensor::PreparedPanelProduct::host_reservation + 1})
      for (std::size_t device : {std::size_t{0}, std::size_t{1}, std::size_t{160}})
      for (bool qualified : {false, true}) {
    CudaXcFastPathCapabilities formal;
    formal.mixed_density_precision = qualification;
    const auto precision_schedule = resolve_cuda_ks_precision_schedule(
        automatic ? GENERATIVEQC_PRECISION_AUTO : GENERATIVEQC_PRECISION_FP64,
        formal, false, nonlocal, false, false, {}, true, true);
    const bool mixed_density = automatic && capable && !nonlocal &&
                               qualification == CudaXcCapability::Qualified;
    const bool strict_anchor_fp64 = !automatic && !precision_schedule.any_lower_precision();
    const bool fitted_coulomb = true, has_exchange = false, has_range_correction = false;
    const bool compact_fitted_range_xc = false;
    const bool nonlocal_correlation = nonlocal;
    const unsigned spins = 1;
    Layout xc_layout{capable};
    Xc owner{{}, {{runtime::strict_fp64_precision()}}, capable};
    owner.qualified = qualified;
    auto* xc = &owner;
    struct {
      std::uint64_t max_iterations = 50;
      std::size_t reference_memory_budget_bytes{};
    } options;
    const CudaXcPreparationBudget xc_budget{device, host};
    CudaKsResources resource;
    resource.xc_device_bytes = 1000;
    resource.provider_device_bytes = 2000;
    resource.retained_host_numeric_bytes = 3000;
"""
        + source[prepare_start:prepare_end]
        + r"""
    assert(owner.admitted.precision.arithmetic.is_strict_fp64() == !mixed_density);
    const bool admitted = host >= tensor::PreparedPanelProduct::host_reservation;
    assert(owner.reserved == (admitted ? device : 0));
    const bool selected = admitted && device >= 160 && qualified;
    const bool requested = batching != 1 && batching != 4;
    const bool batched = !budgeted && (batching == 0 || batching == 3) && !mixed_density;
    assert(owner.batch_compact == (requested && compact != 1));
    assert(owner.batch_ragged == (requested && ragged != 1));
    assert(owner.batch_tiles == (batching == 0 || batching == 5 ? 32 : requested ? 4 : 0));
    // Ineligible mixed panels decline both requests, ending on the bounded
    // 32-MiB retry; strict four-AO-jet panels accept the larger first request.
    const auto automatic_budget = (mixed_density ? 32 : 128) * 1024 * 1024;
    assert(owner.batch_budget == (budgeted ? 0 : batching == 0 ? automatic_budget : batching == 3 ? 4096 : 0));
    const bool resident_requested = !automatic && !nonlocal && !budgeted;
    assert(owner.resident_ao_budget == (resident_requested ? std::size_t{6} << 30 : 0));
    const auto resident_bytes = resident_requested && batched ? 128 : 0;
    assert(resource.xc_device_bytes == 1000 + (selected ? 64 : 0) + (batched ? 64 : 0) + resident_bytes);
    assert(resource.provider_device_bytes == 2000 + (selected ? 96 : 0));
    assert(resource.retained_host_numeric_bytes ==
           3000 + (admitted && device ? tensor::PreparedPanelProduct::host_reservation : 0));
    for (bool strict_refinement : {false, true})
      for (bool has_range_correction : {false, true})
      for (bool generated : {false, true})
      for (int phase = 0; phase < 3; ++phase) {
      Provider provider{generated};
      PhaseSource phase_owner{phase == 2};
      auto* phase_source = phase ? &phase_owner : nullptr;
      const bool device_nonlocal = nonlocal;
      const int stream = 7;
      bool pending_mixed_range_exchange = true, pending_mixed_nonlocal = true;
      bool pending_mixed_coulomb{}, pending_mixed_exchange{};
      bool pending_mixed_density{}, pending_mixed_point{};
      bool pending_mixed_contractions{};
      struct { std::size_t point_ao_visits = 1; } prepared_ao_work;
"""
        + block
        + r"""
      const bool strict_generated_j = !has_range_correction && generated && phase != 2;
      assert(pending_mixed_coulomb ==
             (automatic && !strict_refinement && !strict_generated_j));
      assert(!pending_mixed_exchange);
      assert(!pending_mixed_range_exchange && !pending_mixed_nonlocal);
      assert(pending_mixed_density == (mixed_density && !strict_refinement));
      assert(!pending_mixed_point);
      assert(!pending_mixed_contractions);
    }
  }
  }
  }
  runtime::active_device_resource_ledger.reset();
  }
  }
}
"""
    )
    compile_owner(compiler, tmp_path, [unit], executable)
    subprocess.run([str(executable)], check=True, timeout=10)


def test_density_preparation_requires_physical_support_and_formal_qualification(
    tmp_path: Path,
) -> None:
    """Run real preparation/selection against both directions of gate disagreement."""
    source = (ROOT / "src/dft/cuda_xc.cpp").read_text()
    start = source.index("void CudaXcPlan::prepare_density(")
    end = source.index("bool CudaXcPlan::select_local_ao(", start)
    preparation = source[start:end]
    local_start = source.index(
        "std::vector<CudaXcDensityLauncher> local_density_launchers("
    )
    local_end = source.index("}  // namespace", local_start)
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("requires a host C++ compiler")
    (tmp_path / "cuda_runtime_api.h").write_text(
        "#pragma once\nusing cudaError_t = int;\n"
        "constexpr int cudaSuccess = 0, cudaErrorMemoryAllocation = 2;\n"
        'inline const char* cudaGetErrorString(int) { return "CUDA error"; }\n'
    )
    unit = tmp_path / "density_guard.cpp"
    executable = tmp_path / "density_guard"
    emitted = _emit_tiled(XcMatrixSchedule(16))
    admission_start = emitted.index("inline bool tiled_xc_admitted(")
    shape_admission = emitted[
        admission_start : emitted.index("\ntemplate <", admission_start)
    ]
    unit.write_text(
        r"""
#include <cassert>
#include <memory>
#include <stdexcept>
#include <vector>
#include "dft/xc_capabilities.hpp"
#include "generativeqc/generativeqc.hpp"
#include "tensor/cuda_error.hpp"
#include "runtime/lowering_binding.hpp"
using namespace generativeqc::dft;
using namespace generativeqc::runtime;
using I = std::int64_t;
using CudaXcDensityLauncher = void (*)(int,const double*,const double*,I,I,I,I,double*,int*,const std::size_t*,I);
struct CudaXcDensityBinding {
  CudaXcDensityLauncher launch{};
  NativeLoweringCandidate candidate;
  NativeLoweringPrecision precision;
  bool retained_incumbent{};
};
struct Layout {
  bool local_ao{}, physical_mixed{}, response{};
  CudaXcFastPathCapabilities fast_paths{};
  std::size_t nao = 17, npoint = 33, tile_points = 16, spins = 2, work_jets = 4;
};
using CudaXcLayout = Layout;
struct Execution { bool mixed_density_contraction{}; };
Execution cuda_xc_execution_capabilities(const Layout& layout) {
  return {!layout.local_ao && layout.physical_mixed};
}
using cudaStreamCaptureStatus = int;
constexpr int cudaStreamCaptureStatusNone = 0;
int capture_status{};
int cudaStreamIsCapturing(int, cudaStreamCaptureStatus* status) {
  *status = capture_status;
  return 0;
}
void check(int status) { assert(status == 0); }
namespace tensor {
struct PreparedPanelProduct {
  struct Diagnostic { NativeLoweringCandidate candidate; };
  bool enabled() const { return false; }
  const Diagnostic& diagnostic() const { return diagnostic_; }
  Diagnostic diagnostic_{};
};
}
namespace cuda_xc_detail {
std::unique_ptr<tensor::PreparedPanelProduct> prepare_density_provider(
    const Layout&, int, std::size_t, std::size_t, std::uint64_t) {
  return {};
}
template<bool Mixed,bool Tiled>
void launch_density_product(int,const double*,const double*,I,I,I,I,double*,int*,const std::size_t*,I) {}
"""
        + shape_admission
        + emit_density_binding(16, emitted)
        + "\n}\n"
        + source[local_start:local_end]
        + r"""
struct CudaXcPlan {
  Layout layout_;
  bool evaluation_started_{};
  bool mixed_matrix_contractions_{}, mixed_pbe_ao_{};
  double* point_batch_arena_{};
  int stream_{};
  std::array<CudaXcDensityBinding, 2> strict_density_, admitted_density_;
  std::unique_ptr<tensor::PreparedPanelProduct> density_provider_;
  std::unique_ptr<CudaXcDensityBinding> provider_density_binding_;
  std::vector<CudaXcDensityLauncher> local_density_launchers_;
  std::vector<std::size_t> ao_offsets_{0, 17, 17, 21};
  void check_device() const {}
  void prepare_density(PrecisionDirective, std::uint64_t expected_replays = 1,
                       std::size_t provider_budget = 0, std::size_t automatic_budget = 0);
  const tensor::PreparedPanelProduct* density_execution_provider(PrecisionPhase) const;
  const CudaXcDensityBinding& density_binding(PrecisionPhase) const;
};
"""
        + preparation
        + r"""
template<class Action> bool rejects(Action action) {
  try { action(); } catch (const std::invalid_argument&) { return true; }
  return false;
}
int main() {
  const auto strict = strict_fp64_precision();
  const auto mixed = fp32_compute_fp64_accumulation("dft.cuda.auto/density-contraction-v1");
  unsigned cases = 0;
  for (bool local : {false, true}) for (bool physical : {false, true})
    for (auto qualification : {CudaXcCapability::Unavailable,
                               CudaXcCapability::QualificationRequired,
                               CudaXcCapability::Qualified}) {
      CudaXcPlan plan;
      plan.layout_.local_ao = local;
      plan.layout_.physical_mixed = physical;
      plan.layout_.fast_paths.mixed_density_precision = qualification;
      plan.prepare_density(strict, 50);
      const auto prior = plan.admitted_density_;
      const auto prior_local = plan.local_density_launchers_;
      if (local) {
        assert(prior_local.size() == 3);
        assert((prior_local[0] == &cuda_xc_detail::launch_density_product<false,true>));
        // The empty middle map and one-point final tile use strict scalar bodies.
        assert((prior_local[1] == &cuda_xc_detail::launch_density_product<false,false>));
        assert((prior_local[2] == &cuda_xc_detail::launch_density_product<false,false>));
      } else {
        assert(prior_local.empty());
      }
      const bool allowed = !local && physical && qualification == CudaXcCapability::Qualified;
      assert(rejects([&] { plan.prepare_density(mixed, 50); }) == !allowed);
      for (std::size_t slot = 0; slot != 2; ++slot) {
        const auto& binding = plan.admitted_density_[slot];
        assert(binding.precision.arithmetic.is_strict_fp64() == !allowed);
        assert(binding.retained_incumbent);
        const auto expected = allowed
            ? (slot ? &cuda_xc_detail::launch_density_product<true,false>
                    : &cuda_xc_detail::launch_density_product<true,true>)
            : (slot ? &cuda_xc_detail::launch_density_product<false,false>
                    : &cuda_xc_detail::launch_density_product<false,true>);
        assert(binding.launch == expected);
        const auto& record = cuda_xc_detail::density_lowering_candidates[(allowed ? 2 : 0) + !slot];
        assert(binding.candidate.identity == record.identity);
        assert(binding.candidate.request_identity == record.request_identity);
        assert(binding.candidate.precision_identity == record.precision_identity);
        assert(binding.precision.identity == record.precision_identity);
        assert(plan.strict_density_[slot].precision.arithmetic.is_strict_fp64());
        if (!allowed) assert(binding.launch == prior[slot].launch);
      }
      assert(plan.local_density_launchers_ == prior_local);
      assert(plan.density_binding(PrecisionPhase::StrictAudit).precision.arithmetic.is_strict_fp64());
      assert(rejects([&] { plan.density_binding(static_cast<PrecisionPhase>(99)); }));
      const auto before_capture = plan.admitted_density_;
      capture_status = 1;
      assert(rejects([&] { plan.prepare_density(strict, 50); }));
      capture_status = cudaStreamCaptureStatusNone;
      for (std::size_t slot = 0; slot != 2; ++slot)
        assert(plan.admitted_density_[slot].launch == before_capture[slot].launch);
      // No malformed dtype, math mode or qualification can publish a partial table.
      const auto retained = plan.admitted_density_;
      for (auto bad : {PrecisionDirective{PrecisionDtype::Fp32,PrecisionDtype::Fp32,PrecisionDtype::Fp32,"bad"},
                       fp32_compute_fp64_accumulation("unqualified"),
                       PrecisionDirective{PrecisionDtype::Fp64,PrecisionDtype::Fp64,PrecisionDtype::Fp64,"","fast"}}) {
        assert(rejects([&] { plan.prepare_density(bad, 50); }));
        for (std::size_t slot = 0; slot != 2; ++slot)
          assert(plan.admitted_density_[slot].launch == retained[slot].launch);
      }
      // Once evaluation starts, neither arithmetic may rebind or allocate maps.
      plan.evaluation_started_ = true;
      assert(rejects([&] { plan.prepare_density(strict, 50); }));
      assert(rejects([&] { plan.prepare_density(mixed, 50); }));
      assert(plan.local_density_launchers_ == prior_local);
      ++cases;
    }
  assert(cases == 12);
}
"""
    )
    compile_owner(compiler, tmp_path, [unit], executable)
    subprocess.run([str(executable)], check=True, timeout=10)


def test_selected_physical_layout_propagates_back_to_the_ks_owner(
    tmp_path: Path, native_cxx: NativeCxx
) -> None:
    """Execute publication/refusal using the owner's real admission block."""
    source = (ROOT / "src/dft/cuda_ks.cpp").read_text()
    selection = source.index("          if (!xc->select_local_ao(")
    start = source.rindex("        if (admit_ao) {", 0, selection)
    end = source.index("        const auto admitted_precision", start)
    probe = tmp_path / "publication.cpp"
    probe.write_text(
        r"""
#include <cassert>
#include <cstddef>
#include <stdexcept>
enum class CudaXcAoDiscovery { HostTiles, DeviceChunks };
struct Layout { bool local; };
struct Owner {
  bool success, called{};
  CudaXcAoDiscovery schedule{};
  bool select_local_ao(double cutoff, std::size_t budget, CudaXcAoDiscovery selected) {
    assert(cutoff == 1e-16 && budget == 1024);
    called = true; schedule = selected; return success;
  }
  Layout layout() { return {true}; }
};
int main() {
  for (bool admit_ao : {false, true})
    for (bool device_discovery : {false, true})
      for (bool success : {false, true}) {
        Owner owner{success}; auto* xc = &owner;
        Layout xc_layout{false};
        const std::size_t ao_map_host_budget = 1024;
        bool refused = false;
        try {
"""
        + source[start:end]
        + r"""
        } catch (const std::logic_error&) { refused = true; }
        assert(refused == (admit_ao && !success));
        assert(xc_layout.local == (admit_ao && success));
        assert(owner.called == admit_ao);
        if (owner.called)
          assert(owner.schedule == (device_discovery ? CudaXcAoDiscovery::DeviceChunks
                                                     : CudaXcAoDiscovery::HostTiles));
      }
}
"""
    )
    executable = native_cxx.build_executable(
        [probe], tmp_path / "publication", compile_args=["-std=c++20", "-O0"]
    )
    subprocess.run([str(executable)], check=True, timeout=10)
