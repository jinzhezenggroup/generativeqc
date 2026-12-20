"""Execute the real post-triples publication block with fault-injected forces.

The host shim models only orchestration and diagnostics, not force algebra or
CUDA execution; molecular accuracy remains covered by the public native tests.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def publication(
    tmp_path_factory: pytest.TempPathFactory, native_cxx: NativeCxx
) -> Path:
    source = (ROOT / "src/methods/rccsdt_method.cpp").read_text(encoding="utf-8")
    start = source.index("      auto diagnostic = state.diagnostic;")
    stop = source.index("      return std::move(state.result);", start)
    # This stand-in exercises the legacy endpoint's post-triples publication.
    # The real native CBS tests separately cover companion publication and
    # nonconvergence; their numerical owners are outside this host-only shim.
    companion_start = source.index("      if (components) {", start)
    companion_stop = source.index(
        "      if (retained_warm_state && state.reference)", companion_start
    )
    body = (
        source[start:companion_start]
        + source[companion_stop:stop]
        + "      return std::move(state.result);\n"
    )
    reservation_start = source.index("      const auto phase_budget =")
    reservation_stop = source.index(
        "      run_with_rccsd_reference_source(", reservation_start
    )
    reservation = source[reservation_start:reservation_stop]
    helper = (ROOT / "src/methods/correlated_cuda_reference.hpp").read_text()
    helper = helper[
        helper.index("template <class Operation>") : helper.index("\n}  // namespace")
    ]
    directory = tmp_path_factory.mktemp("triples-publication")
    unit, executable = directory / "publication.cpp", directory / "publication"
    unit.write_text(
        r"""
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <optional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
struct Diagnostic {
  double minimum_absolute_denominator{9}, ccsd_t_triples_energy{};
  double response_absolute_residual{}, response_relative_residual{};
  std::uint64_t numeric_capacity_bytes{}, correlation_owned_device_bytes{};
  std::uint64_t reference_execution_plan_owned_device_bytes{};
  std::uint64_t ccsd_t_virtual_triples{}, ccsd_t_workspace_bytes{};
  std::uint64_t response_iterations{}, response_restarts{}, response_workspace_bytes{};
  std::uint64_t measured_response_workspace_peak_bytes{}, response_workspace_allocation_count{};
  std::uint64_t planned_endpoint_peak_bytes{}, force_provenance_flags{};
  char ccsd_t_equation_hash[65]{}, response_operator_hash[65]{};
};
struct Result { double energy{}; std::vector<double> forces; };
struct Performance { double triples_seconds{}; };
int reclaims{};
namespace integrals { struct ElectronInteractionSource {
  std::size_t retained_numeric_bytes() const { return 17; }
}; }
struct State {
  Diagnostic diagnostic;
  Performance performance;
  std::optional<int> t1_diagnostic{77};
  Result result;
  struct { double total_energy{10}; } solved;
  std::optional<int> reference{1};
  struct { std::size_t reference_retained_bytes{17}; } problem;
  int eps_o{}, eps_v{};
  std::size_t budget{1024}, external_reservation_bytes{64};
  std::size_t reference_execution_plan_bytes{}, reference_execution_plan_device_bytes{};
  double reference_energy_change{1e-11}, reference_density_rms{1e-12};
  std::size_t reference_iterations{8};
  std::shared_ptr<const integrals::ElectronInteractionSource> reference_interaction_source =
      std::make_shared<integrals::ElectronInteractionSource>();
};
int failure_mode{};
bool cuda_mode{};
int force_backend{};
int warm_captures{};
bool warm_updates{};
namespace warm_reference {
int capture(int, int, double energy_change, double density_rms, std::size_t iterations) {
  ++warm_captures;
  if (energy_change!=1e-11 || density_rms!=1e-12 || iterations!=8)
    throw std::runtime_error("invalid reference diagnostics");
  if (failure_mode==6) throw std::bad_alloc();
  return 42;
}
}
namespace posthf {
struct RawSource : integrals::ElectronInteractionSource {
  explicit RawSource(int) {}
};
}
namespace scf {
struct CudaRhfBucketPlan {};
// This publication fixture owns the legacy path. Any opt-in owner use must
// fail rather than silently replacing its native retention implementation.
struct PendingReferenceProviderOwner {
  void register_cache_slot(CudaRhfBucketPlan**,CudaRhfBucketPlan** = nullptr) { std::abort(); }
  CudaRhfBucketPlan* bucket() const { std::abort(); }
  bool closed() const { std::abort(); }
};
std::size_t hf_cuda_retained_numeric_bytes(const CudaRhfBucketPlan*) noexcept { return 0; }
std::size_t hf_cuda_owned_device_bytes(const CudaRhfBucketPlan*) noexcept { return 0; }
void destroy_rhf_cuda_bucket_plan(CudaRhfBucketPlan* plan) noexcept { delete plan; }
template<class Source> bool reclaim_rhf_cuda_reference_plan(CudaRhfBucketPlan**,Source& source) {
  if(!source) return false;
  if(source.use_count()!=1) throw std::logic_error("reclaimed live source alias");
  source.reset(); ++reclaims; return true;
}
struct PreparedFockInteractionSourceView : integrals::ElectronInteractionSource {
  explicit PreparedFockInteractionSourceView(int) {}
};
}
namespace cc {
namespace triples::generated { constexpr char inventory_hash[]="triples"; }
struct Force {
  std::vector<double> forces{1,2,3};
  struct {
    std::uint64_t iterations{4}, restarts{}, workspace_bytes{64};
    std::uint64_t measured_workspace_peak_bytes{64}, workspace_allocation_count{1};
    double residual_norm{1e-12}, relative_residual{1e-13};
  } orbital_response;
  struct {
    bool cuda_actions{};
    std::uint64_t owned_device_bytes{128};
  } lambda;
  double independent_orbital_residual{1e-12};
  std::uint64_t numeric_capacity_bytes{256};
  std::uint64_t response_owned_device_bytes{192};
  std::uint64_t response_h2d_bytes{}, response_d2h_bytes{}, response_synchronizations{};
  bool cuda_response_actions{};
  std::string response_operator_hash{"force"};
};
template<class... T> Force rccsdt_force_cpu(T&&...) {
  force_backend=1;
  if (failure_mode==3) throw std::bad_alloc();
  if (failure_mode==4) throw std::length_error("force budget");
  if (failure_mode==5) throw std::runtime_error("force solve");
  return {};
}
template<class... T> Force rccsdt_force_cuda(T&&...) {
  force_backend=2;
  if (failure_mode==3) throw std::bad_alloc();
  if (failure_mode==4) throw std::length_error("force budget");
  if (failure_mode==5) throw std::runtime_error("force solve");
  Force result;
  result.lambda.cuda_actions=true;
  result.cuda_response_actions=true;
  return result;
}
}
namespace runtime { enum class ExecutionMemorySpace { Host, Device }; }
struct Execution {
  bool cuda_requested() const { return cuda_mode; }
  int device_id() const { return 0; }
  template<class... T> void observe_workspace_peak(T...) {}
  template<class... T> void observe_numeric_peak(T...) {}
};
std::size_t checked_add(std::size_t a,std::size_t b) { return a+b; }
@HELPER@
struct Owner {
  CorrelatedCudaReferencePlan cuda_reference_plan_;
  Execution execution_;
  std::optional<Diagnostic> last_;
  std::optional<Performance> last_performance_;
  std::optional<int> last_t1_;
  int system_{};
  int warm_state_{-7};
  std::optional<int> cpu_exact_plan_;
  struct { double ccsd_denominator_threshold{1e-10}; } descriptor_;
  Result run(bool compute_forces) {
    State state;
    int* retained_warm_state=warm_updates ? &warm_state_ : nullptr;
    if (failure_mode==2) state.reference.reset();
    last_=state.diagnostic; // Retain the existing CC convergence diagnostic.
    const std::size_t retained=16, triples_virtual_count=7, triples_workspace_bytes=32;
    const double triples_energy=0.25, triples_minimum_denominator=2, triples_seconds=0.0;
""".replace("@HELPER@", helper)
        + reservation
        + body
        + r"""
  }
};
int main(int argc,char** argv) {
  if(argc!=4) return 99;
  failure_mode=std::atoi(argv[1]);
  cuda_mode=std::atoi(argv[2])!=0;
  warm_updates=std::atoi(argv[3])!=0;
  const bool expect_failure=(failure_mode>=2 && failure_mode<=5) ||
                            (failure_mode==6 && warm_updates);
  Owner owner;
  try {
    const auto result=owner.run(failure_mode!=0);
    if(expect_failure || !owner.last_ || !owner.last_t1_ || *owner.last_t1_!=77 ||
       result.energy!=10.25 || reclaims!=1) return 1;
    if(owner.last_->ccsd_t_virtual_triples!=7) return 2;
    if(owner.warm_state_!=(warm_updates ? 42 : -7) || warm_captures!=(warm_updates ? 1 : 0))
      return 6;
    if(owner.last_->numeric_capacity_bytes!=(failure_mode==0 ? 112u : 320u)) return 7;
    if(failure_mode!=0 &&
       (result.forces.size()!=3 ||
        owner.last_->force_provenance_flags!=(cuda_mode ? 15u : 7u) ||
        force_backend!=(cuda_mode ? 2 : 1)))
      return 3;
  } catch(const std::exception&) {
    if(!expect_failure || !owner.last_ || owner.last_t1_ || reclaims!=0) return 4;
    if(owner.warm_state_!=-7 || warm_captures!=(failure_mode==6 ? 1 : 0)) return 8;
    if(owner.last_->ccsd_t_virtual_triples!=0 || owner.last_->ccsd_t_triples_energy!=0 ||
       owner.last_->ccsd_t_equation_hash[0]!='\0') return 5;
  }
}
""",
        encoding="utf-8",
    )
    native_cxx.build_executable(
        [unit],
        executable,
        compile_args=(
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
        ),
        compile_timeout=30,
    )
    return executable


def test_post_triples_diagnostic_is_published_only_after_success(
    publication: Path,
) -> None:
    for mode in range(7):
        for cuda in (False, True):
            for warm_updates in (False, True):
                result = subprocess.run(
                    [
                        str(publication),
                        str(mode),
                        str(int(cuda)),
                        str(int(warm_updates)),
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                assert result.returncode == 0, (mode, cuda, warm_updates, result.stderr)
