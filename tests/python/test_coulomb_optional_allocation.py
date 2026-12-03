"""Exercise the optional owner's real exception scopes with a fake CUDA runtime."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# Only external runtime/geometry types and kernel launches are replaced. The
# production policy bridge, preparation and destructor bodies are compiled verbatim,
# with explicit faults immediately before their early/late allocation sites.
STUBS = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>
#include "runtime/cuda_stack_lease.hpp"
#include "scf/direct_block_schedule.hpp"
#include "scf/cuda/direct_spd_force_schedule.hpp"
using generativeqc::scf::cuda_execution::select_direct_order_seven_page_size;
using generativeqc::scf::cuda_execution::select_direct_weighted_force_response;
using cudaStream_t = void*;
constexpr int cudaLimitStackSize=0, cudaMemcpyHostToDevice=1, cudaMemcpyDeviceToHost=2;
int injected_stage=0, injected_kind=0, live_allocations=0, fences=0;
void fault(int stage) {
  if(stage!=injected_stage) return;
  if(injected_kind==0) throw std::bad_alloc();
  if(injected_kind==1) throw cudaErrorMemoryAllocation;
  if(injected_kind==2) throw cudaErrorUnknown;
  throw std::logic_error("not an allocation failure");
}
struct cudaDeviceProp {
  int major=12, minor=0, multiProcessorCount=1;
  int singleToDoublePrecisionPerfRatio=64;
};
cudaError_t cudaGetDeviceProperties(cudaDeviceProp*,int) { return cudaSuccess; }
cudaError_t cudaDeviceGetLimit(std::size_t* n,int) { *n=100000; return cudaSuccess; }
cudaError_t cudaDeviceSetLimit(int,std::size_t) { return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t) { ++fences; return cudaSuccess; }
cudaError_t cudaGetLastError() { return cudaSuccess; }
cudaError_t cudaMemcpyAsync(void* d,const void* s,std::size_t n,int,cudaStream_t) {
  std::memcpy(d,s,n); return cudaSuccess;
}
cudaError_t cudaMemsetAsync(void* p,int v,std::size_t n,cudaStream_t) {
  std::memset(p,v,n); return cudaSuccess;
}
namespace generativeqc::runtime {
CudaStackLease::~CudaStackLease() noexcept = default;
cudaError_t CudaStackLease::acquire(std::size_t) { return cudaSuccess; }
}
namespace runtime {
using generativeqc::runtime::CudaStackLease;
std::size_t size_mul(std::size_t a,std::size_t b) { return a*b; }
std::size_t size_add(std::size_t a,std::size_t b) { return a+b; }
int cuda_target_info_from_properties(cudaDeviceProp) { return 0; }
template<class... T> std::size_t vector_capacities(const T&...) { return 0; }
cudaError_t resource_cuda_malloc(void** p,std::size_t n) {
  *p=std::calloc(n ? n : 1,1);
  if(!*p) return cudaErrorMemoryAllocation;
  ++live_allocations; return cudaSuccess;
}
cudaError_t resource_cuda_free(void* p) {
  std::free(p); --live_allocations; return cudaSuccess;
}
}
namespace generated {
void select_profile_for_device(int,int,int) {}
std::uint64_t enabled_fock_shell_class_mask() { return 1; }
}
namespace cuda_policy {
struct Schedule { unsigned persistent_quartet_warps_per_sm=1; std::size_t cuda_stack_limit_bytes=1; };
Schedule resolve_direct_jk_schedule_policy(int) { return {}; }
unsigned reachable_policy=0;
unsigned hermite_policy=0;
bool pair_materialized_policy=false;
bool pair_derivatives_policy=false;
bool pair_cooperative_policy=false;
bool direct_pair_materialized_values_requested() { return pair_materialized_policy; }
bool direct_pair_materialized_derivatives_requested() { return pair_derivatives_policy; }
bool direct_pair_cooperative_derivatives_requested() { return pair_cooperative_policy; }
unsigned direct_hermite_convolution_mode() { return hermite_policy; }
unsigned direct_coulomb_reachable_mode() { return reachable_policy; }
}
namespace detail {
using generativeqc::scf::detail::BoundedDirectHostSchedule;
using generativeqc::scf::detail::make_bounded_direct_schedule;
constexpr unsigned kDirectQuartetShellClassCount=1, kDirectShellPairClassCount=1, kDirectQuartetThreads=32;
enum class GeneratedFockConsumer { Coulomb };
}
constexpr std::uint64_t kGeneratedStreamingFockShellClassMask=1, kNativeStreamingFockShellClassMask=0;
constexpr unsigned kSchwarzThreads=32;
#define METADATA(F) F(system_shell_offsets) F(system_shell_pair_offsets) F(shell_direct_ao_offsets) \
 F(shell_pair_systems) F(shell_pair_first) F(shell_pair_second) F(shell_pair_primitive_offsets) \
 F(direct_ao_shells) F(direct_ao_angular) F(shell_ao_offsets)
struct HostBatch {
  std::size_t nbf=1, direct_nbf=1;
  std::vector<std::uint8_t> shell_angular{0};
#define V(name) std::vector<std::int64_t> name{0,1};
  METADATA(V)
#undef V
  std::vector<std::int64_t> ao_shells{0}, ao_term_counts{0}, ao_term_angular{0,0,0};
  std::vector<double> ao_to_direct_transform, ao_term_coefficients{1}, direct_ao_coefficients{1};
};
struct PrimitivePairData { double value; };
struct ShellPairDensityBounds {
  double coulomb{}, exchange_alpha{}, exchange_beta{};
};
namespace detail {
using GeneratedShellPairDensityBounds = ShellPairDensityBounds;
}
struct DeviceBatch {
  std::size_t batch_size=1, total_shell_pairs=0, nbf=1, direct_nbf=1;
  std::uint8_t direct_maximum_shell_angular{255};
  unsigned direct_coulomb_reachable=0;
  unsigned direct_hermite_convolution=0;
  bool direct_pair_materialized_values=false;
  bool direct_pair_materialized_derivatives=false;
  bool direct_pair_cooperative_derivatives=false;
  unsigned direct_order_seven_page_size{32};
  bool direct_dddd_force_class_major{}, direct_force_split_low{};
  bool direct_force_relative_response{true};
  bool direct_force_pair_separable{};
  bool direct_force_lr_weighted{};
  bool direct_fp32_block_screening{};
  float* direct_fp32_block_bounds{};
  float* direct_fp32_density_bounds{};
#define P(name) const std::int64_t* name=nullptr;
  METADATA(P)
#undef P
  const std::int64_t *shell_atoms=nullptr, *shell_angular=nullptr, *shell_primitive_offsets=nullptr;
  const double *ao_to_direct_transform=nullptr, *direct_ao_coefficients=nullptr;
  PrimitivePairData* shell_primitive_pairs=nullptr;
};
#undef METADATA
struct GeneratedShellPairStream {
  template<class... T> GeneratedShellPairStream(T...) {}
};
struct GeneratedCoulombPlan {
  runtime::CudaStackLease stack_lease;
  DeviceBatch batch{};
  cudaStream_t stream{};
  int fp32_fp64_ratio{};
  std::vector<void*> allocations;
  std::size_t device_bytes{}, host_preparation_bytes{};
  std::uint64_t class_mask{}, value_class_mask{}, rys_fock_mask{};
  bool value_capability{true};
  unsigned worker_blocks{};
  double screening{};
  double *density{}, *coulomb{}, *temporary{}, *total_density{}, *zero{}, *schwarz{}, *shell_bounds{};
  ShellPairDensityBounds* shell_pair_density_bounds{};
  double *system_density_bounds{}, *system_pair_density_bounds{};
  std::uint8_t* active{};
  std::uint32_t* heads{};
  const std::uint32_t* pair_order{};
  const std::uint32_t* pair_class_offsets{};
  const std::int32_t* projection_spans{};
  std::size_t projection_span_elements{}, projection_dense_elements{};
  GeneratedShellPairStream* topology{};
  ~GeneratedCoulombPlan();
};
std::uint64_t present_direct_shell_class_mask(const HostBatch&) { return 1; }
std::uint64_t requested_rys_mask=1;
std::uint64_t prepare_direct_fock_rys_mask(bool exchange) {
  assert(!exchange); return requested_rys_mask;
}
std::uint64_t prepare_direct_fock_k_block_mask() { return 0; }
bool make_bounded_stream_shell_pair_order(const HostBatch&, std::vector<std::uint32_t>& a,
                                        std::vector<std::uint32_t>& b) {
  a={0,1}; b={0,2}; return true;
}
template<class... T> void launch_build_shell_primitive_pair_cache_kernel(T...) {}
template<class... T> void launch_build_schwarz_and_shell_pair_bounds_packed_kernel(T...) {}
void check(cudaError_t error) { if(error!=cudaSuccess) throw error; }
std::size_t product(std::size_t a,std::size_t b) { return runtime::size_mul(a,b); }
"""

DRIVER = r"""
int main(int argc,char** argv) {
  if(argc==2 && std::strcmp(argv[1],"--screening-policy-only")==0) {
    assert(unsetenv("GENERATIVEQC_DIRECT_FP32_BLOCK_SCREENING")==0);
    DeviceBatch original;
    configure_direct_coulomb_recurrence(original);
    assert(!original.direct_fp32_block_screening);
    for(const auto* selector : {"0", "unknown", "", "1", "01"}) {
      assert(setenv("GENERATIVEQC_DIRECT_FP32_BLOCK_SCREENING",selector,1)==0);
      DeviceBatch prepared;
      configure_direct_coulomb_recurrence(prepared);
      assert(prepared.direct_fp32_block_screening==(std::strcmp(selector,"1")==0));
      assert(!original.direct_fp32_block_screening);
    }
    assert(unsetenv("GENERATIVEQC_DIRECT_FP32_BLOCK_SCREENING")==0);
    return 0;
  }
  if(argc==2 && std::strcmp(argv[1],"--response-policy-only")==0) {
    assert(unsetenv("GENERATIVEQC_DIRECT_WEIGHTED_FORCE_RESPONSES")==0);
    DeviceBatch original;
    configure_direct_coulomb_recurrence(original);
    assert(original.direct_force_relative_response);
    for(const auto* selector : {"0", "unknown", "", "1", "relative"}) {
      assert(setenv("GENERATIVEQC_DIRECT_WEIGHTED_FORCE_RESPONSES",selector,1)==0);
      DeviceBatch prepared;
      configure_direct_coulomb_recurrence(prepared);
      assert(prepared.direct_force_relative_response==select_direct_weighted_force_response(selector));
      assert(original.direct_force_relative_response);
    }
    assert(unsetenv("GENERATIVEQC_DIRECT_WEIGHTED_FORCE_RESPONSES")==0);
    return 0;
  }
  if(argc==2 && (std::strcmp(argv[1],"--separable-policy-only")==0 ||
                 std::strcmp(argv[1],"--lr-weighted-policy-only")==0)) {
    const bool long_range=std::strcmp(argv[1],"--lr-weighted-policy-only")==0;
    const auto* name=long_range ? "GENERATIVEQC_DIRECT_LR_WEIGHTED_FORCES"
                                : "GENERATIVEQC_DIRECT_FORCE_PAIR_SEPARABLE";
    assert(unsetenv("GENERATIVEQC_DIRECT_LR_WEIGHTED_FORCES")==0);
    assert(unsetenv("GENERATIVEQC_DIRECT_FORCE_PAIR_SEPARABLE")==0);
    assert(unsetenv(name)==0);
    DeviceBatch original;
    configure_direct_coulomb_recurrence(original);
    assert(original.direct_force_pair_separable);
    assert(original.direct_force_lr_weighted);
    for(const auto* selector : {"0", "unknown", "", "1", "01"}) {
      assert(setenv(name,selector,1)==0);
      DeviceBatch prepared;
      configure_direct_coulomb_recurrence(prepared);
      if(long_range)
        assert(prepared.direct_force_lr_weighted==(std::strcmp(selector,"1")==0));
      else
        assert(prepared.direct_force_pair_separable==(std::strcmp(selector,"1")==0));
      assert(original.direct_force_pair_separable && original.direct_force_lr_weighted);
    }
    assert(unsetenv(name)==0);
    return 0;
  }
  if(argc==2 && std::strcmp(argv[1],"--budget-only")==0) {
    HostBatch host; DeviceBatch borrowed;
    auto owner=prepare_generated_coulomb(host,borrowed,reinterpret_cast<void*>(1),0,0.0,1<<20,false,nullptr);
    assert(owner);
    const auto bytes=owner->device_bytes;
    owner.reset(); assert(live_allocations==0);
    auto exact=prepare_generated_coulomb(host,borrowed,reinterpret_cast<void*>(1),0,0.0,bytes,false,nullptr);
    assert(exact && exact->device_bytes==bytes);
    exact.reset(); assert(live_allocations==0);
    auto short_owner=prepare_generated_coulomb(host,borrowed,reinterpret_cast<void*>(1),0,0.0,bytes-1,false,nullptr);
    assert(!short_owner && live_allocations==0);
    return 0;
  }
  assert(argc==8);
  const bool pair_cooperative=std::atoi(argv[7])!=0;
  cuda_policy::pair_cooperative_policy=pair_cooperative;
  const bool pair_derivatives=std::atoi(argv[6])!=0;
  cuda_policy::pair_derivatives_policy=pair_derivatives;
  const bool pair_materialized=std::atoi(argv[5])!=0;
  cuda_policy::pair_materialized_policy=pair_materialized;
  const unsigned hermite=static_cast<unsigned>(std::atoi(argv[4]));
  cuda_policy::hermite_policy=hermite;
  const unsigned reachable=static_cast<unsigned>(std::atoi(argv[3]));
  cuda_policy::reachable_policy=reachable;
  HostBatch host; DeviceBatch borrowed;
  float borrowed_block_bound=2.0F, borrowed_density_bound=3.0F;
  borrowed.direct_fp32_block_bounds=&borrowed_block_bound;
  borrowed.direct_fp32_density_bounds=&borrowed_density_bound;
  borrowed.direct_coulomb_reachable=reachable ^ 3U;
  borrowed.direct_hermite_convolution=hermite ^ 3U;
  borrowed.direct_pair_materialized_values=!pair_materialized;
  borrowed.direct_pair_materialized_derivatives=!pair_derivatives;
  borrowed.direct_pair_cooperative_derivatives=!pair_cooperative;
  injected_stage=std::atoi(argv[1]); injected_kind=std::atoi(argv[2]);
  bool propagated=false;
  try {
    auto plan=prepare_generated_coulomb(host,borrowed,reinterpret_cast<void*>(1),0,0.0,1<<20,false,nullptr);
    if(injected_stage==0) {
      assert(plan && live_allocations>0);
      assert(plan->batch.direct_fp32_block_bounds==nullptr);
      assert(plan->batch.direct_fp32_density_bounds==nullptr);
      assert(borrowed.direct_fp32_block_bounds==&borrowed_block_bound);
      assert(borrowed.direct_fp32_density_bounds==&borrowed_density_bound);
      assert(borrowed_block_bound==2.0F && borrowed_density_bound==3.0F);
      assert(plan->batch.direct_coulomb_reachable==reachable);
      assert(plan->batch.direct_hermite_convolution==hermite);
      assert(plan->batch.direct_pair_materialized_values==pair_materialized);
      assert(plan->batch.direct_pair_materialized_derivatives==pair_derivatives);
      assert(plan->batch.direct_pair_cooperative_derivatives==pair_cooperative);
    }
    else assert(!plan);
  } catch(const std::bad_alloc&) { return 2; }
    catch(cudaError_t error) { assert(injected_kind==2 && error==cudaErrorUnknown); propagated=true; }
    catch(const std::logic_error&) { assert(injected_kind==3); propagated=true; }
  assert(propagated==(injected_stage!=0 && injected_kind>=2));
  assert(live_allocations==0);
  if(injected_stage>=4) assert(fences>0);
  // A rejected optional owner must not poison a fresh preparation.
  injected_stage=0;
  auto recovered=prepare_generated_coulomb(host,borrowed,reinterpret_cast<void*>(1),0,0.0,1<<20,false,nullptr);
  assert(recovered && live_allocations>0);
  assert(recovered->projection_spans);
  assert(recovered->projection_spans[0]==0 && recovered->projection_spans[1]==1);
  assert(recovered->projection_spans[2]==0 && recovered->projection_spans[3]==1);
  assert(recovered->projection_span_elements==2 && recovered->projection_dense_elements==2);
  assert(recovered->batch.direct_coulomb_reachable==reachable);
  assert(recovered->batch.direct_hermite_convolution==hermite);
  assert(recovered->batch.direct_pair_materialized_values==pair_materialized);
  assert(recovered->batch.direct_pair_materialized_derivatives==pair_derivatives);
  assert(recovered->batch.direct_pair_cooperative_derivatives==pair_cooperative);
  assert(recovered->rys_fock_mask==1);
  // A prepared owner freezes its policy; only a new owner sees later changes.
  cuda_policy::reachable_policy=reachable ^ 3U;
  cuda_policy::hermite_policy=hermite ^ 3U;
  cuda_policy::pair_materialized_policy=!pair_materialized;
  cuda_policy::pair_derivatives_policy=!pair_derivatives;
  cuda_policy::pair_cooperative_policy=!pair_cooperative;
  requested_rys_mask=0;
  assert(recovered->rys_fock_mask==1);
  assert(recovered->batch.direct_coulomb_reachable==reachable);
  assert(recovered->batch.direct_hermite_convolution==hermite);
  assert(recovered->batch.direct_pair_materialized_values==pair_materialized);
  assert(recovered->batch.direct_pair_materialized_derivatives==pair_derivatives);
  assert(recovered->batch.direct_pair_cooperative_derivatives==pair_cooperative);
  auto reselected=prepare_generated_coulomb(host,borrowed,reinterpret_cast<void*>(1),0,0.0,1<<20,false,nullptr);
  assert(reselected && reselected->batch.direct_coulomb_reachable==(reachable ^ 3U));
  assert(reselected->batch.direct_hermite_convolution==(hermite ^ 3U));
  assert(reselected->batch.direct_pair_materialized_values==!pair_materialized);
  assert(reselected->batch.direct_pair_materialized_derivatives==!pair_derivatives);
  assert(reselected->batch.direct_pair_cooperative_derivatives==!pair_cooperative);
  assert(reselected->rys_fock_mask==0);
  assert(recovered->rys_fock_mask==1);
  assert(recovered->batch.direct_coulomb_reachable==reachable);
  assert(recovered->batch.direct_hermite_convolution==hermite);
  assert(recovered->batch.direct_pair_materialized_values==pair_materialized);
  assert(recovered->batch.direct_pair_materialized_derivatives==pair_derivatives);
  assert(recovered->batch.direct_pair_cooperative_derivatives==pair_cooperative);
  reselected.reset();
  recovered.reset(); assert(live_allocations==0);
}
"""


def write_fake_cuda_runtime(directory: Path) -> None:
    (directory / "cuda_runtime_api.h").write_text(
        "#pragma once\n"
        "enum cudaError_t { cudaSuccess, cudaErrorMemoryAllocation, cudaErrorUnknown };\n"
    )


def compile_cached_probe(
    cpp: Path, binary: Path, *, include_dirs: tuple[Path, ...] = ()
) -> None:
    """Compile source-executing host fixtures with the same cache policy as builds."""
    compiler, cache = shutil.which("c++"), shutil.which("ccache")
    if compiler is None or cache is None:
        pytest.skip("requires a C++ compiler and ccache")
    subprocess.run([cache, "--version"], capture_output=True, check=True)
    obj = cpp.with_suffix(".o")
    subprocess.run(
        [
            cache,
            compiler,
            "-std=c++17",
            *(f"-I{directory}" for directory in include_dirs),
            "-I",
            str(ROOT / "src"),
            "-c",
            str(cpp),
            "-o",
            str(obj),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "CCACHE_BASEDIR": str(ROOT)},
    )
    subprocess.run(
        [compiler, str(obj), "-o", str(binary)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.fixture(scope="module")
def allocation_probe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    source = (ROOT / "src/scf/cuda/direct_coulomb.cpp").read_text()
    begin = source.index("void configure_direct_")
    end = source.index("GeneratedExchangePlan::~GeneratedExchangePlan()", begin)
    preparation = source[begin:end]
    for stage, anchor in enumerate(
        (
            "  if (!make_bounded_stream_shell_pair_order(",
            "    expanded_transform.assign(",
            "  auto plan = std::make_unique<GeneratedCoulombPlan>();",
            "    auto allocate =",
            "    std::vector<double> bounds(pairs);",
        ),
        start=1,
    ):
        assert preparation.count(anchor) == 1
        preparation = preparation.replace(anchor, f"fault({stage});\n" + anchor)
    directory = tmp_path_factory.mktemp("coulomb-allocation")
    write_fake_cuda_runtime(directory)
    cpp, binary = directory / "probe.cpp", directory / "probe"
    cpp.write_text(STUBS + preparation + DRIVER)
    compile_cached_probe(cpp, binary, include_dirs=(directory,))
    return binary


def test_weighted_response_policy_is_captured_per_prepared_owner(
    allocation_probe: Path,
) -> None:
    """Explicit rollback never mutates an already prepared arithmetic policy."""
    subprocess.run(
        [str(allocation_probe), "--response-policy-only"], check=True, timeout=10
    )


@pytest.mark.parametrize(
    "control", ("--separable-policy-only", "--lr-weighted-policy-only")
)
def test_separable_force_policy_is_default_on_and_captured_per_prepared_owner(
    allocation_probe: Path,
    control: str,
) -> None:
    """Rollback selectors cannot mutate an already prepared default-on owner."""
    subprocess.run([str(allocation_probe), control], check=True, timeout=10)


def test_compensated_j_exact_and_one_byte_short_budget(allocation_probe: Path) -> None:
    """Both Cartesian planes must be charged before optional admission."""
    subprocess.run([str(allocation_probe), "--budget-only"], check=True, timeout=10)


@pytest.mark.parametrize("stage", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("reachable", range(4))
@pytest.mark.parametrize("hermite", range(4))
@pytest.mark.parametrize("pair_materialized", [False, True])
@pytest.mark.parametrize("pair_derivatives", [False, True])
@pytest.mark.parametrize("pair_cooperative", [False, True])
def test_optional_host_allocation_failure_falls_back(
    allocation_probe: Path,
    stage: int,
    reachable: int,
    hermite: int,
    pair_materialized: bool,
    pair_derivatives: bool,
    pair_cooperative: bool,
) -> None:
    subprocess.run(
        [
            str(allocation_probe),
            str(stage),
            "0",
            str(int(reachable)),
            str(hermite),
            str(int(pair_materialized)),
            str(int(pair_derivatives)),
            str(int(pair_cooperative)),
        ],
        check=True,
        timeout=10,
    )


@pytest.mark.parametrize("kind", [1, 2, 3])
@pytest.mark.parametrize("reachable", range(4))
@pytest.mark.parametrize("hermite", range(4))
@pytest.mark.parametrize("pair_materialized", [False, True])
@pytest.mark.parametrize("pair_derivatives", [False, True])
@pytest.mark.parametrize("pair_cooperative", [False, True])
def test_late_device_oom_falls_back_but_other_errors_propagate(
    allocation_probe: Path,
    kind: int,
    reachable: int,
    hermite: int,
    pair_materialized: bool,
    pair_derivatives: bool,
    pair_cooperative: bool,
) -> None:
    subprocess.run(
        [
            str(allocation_probe),
            "5",
            str(kind),
            str(int(reachable)),
            str(hermite),
            str(int(pair_materialized)),
            str(int(pair_derivatives)),
            str(int(pair_cooperative)),
        ],
        check=True,
        timeout=10,
    )


@pytest.mark.parametrize("reachable", range(4))
@pytest.mark.parametrize("hermite", range(4))
@pytest.mark.parametrize("pair_materialized", [False, True])
@pytest.mark.parametrize("pair_derivatives", [False, True])
@pytest.mark.parametrize("pair_cooperative", [False, True])
def test_successful_optional_preparation_is_unchanged(
    allocation_probe: Path,
    reachable: int,
    hermite: int,
    pair_materialized: bool,
    pair_derivatives: bool,
    pair_cooperative: bool,
) -> None:
    subprocess.run(
        [
            str(allocation_probe),
            "0",
            "0",
            str(int(reachable)),
            str(hermite),
            str(int(pair_materialized)),
            str(int(pair_derivatives)),
            str(int(pair_cooperative)),
        ],
        check=True,
        timeout=10,
    )


def test_block_screening_policy_is_captured_per_prepared_owner(
    allocation_probe: Path,
) -> None:
    """Only exact opt-in affects newly prepared owners; prior selection stays frozen."""
    subprocess.run([str(allocation_probe), "--screening-policy-only"], check=True)
