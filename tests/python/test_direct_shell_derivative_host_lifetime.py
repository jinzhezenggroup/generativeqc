"""Fault-inject the production shell derivative wrappers without CUDA hardware."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from generativeqc_compiler.integral.lowering.fock_accumulation import (
    emit_direct_force_density_coefficient,
)

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]


def test_canonical_storage_alone_does_not_admit_the_default_cross_schedule(
    tmp_path: Path, native_cxx: NativeCxx
) -> None:
    """Exercise the real admission predicate, including screened/batched refusal."""
    source = tmp_path / "cross_admission.cpp"
    binary = tmp_path / "cross_admission"
    body = _extract_function(
        (ROOT / "src/scf/cuda/direct_jk.cpp").read_text(),
        "bool cuda_direct_jk_bilinear_preferred(",
    )
    source.write_text(
        "#include <cassert>\n#include <cstddef>\n"
        "struct Exchange { bool force_capability{}; };\n"
        "struct Diagnostic { std::size_t batch_size{1}; };\n"
        "struct CudaDirectJkPlan {\n"
        "  int* canonical_pairs{}; Exchange* generated_exchange{};\n"
        "  int* numerical_failure{}; Diagnostic diagnostic;\n"
        "  double screening_tolerance{};\n"
        "};\n" + body + "\nint main() {\n"
        "  int error = 0; Exchange exchange; CudaDirectJkPlan plan;\n"
        "  assert(!cuda_direct_jk_bilinear_preferred(nullptr));\n"
        "  plan.canonical_pairs = &error;\n"
        "  assert(!cuda_direct_jk_bilinear_preferred(&plan));\n"
        "  plan.generated_exchange = &exchange; plan.numerical_failure = &error;\n"
        "  assert(!cuda_direct_jk_bilinear_preferred(&plan));\n"
        "  exchange.force_capability = true;\n"
        "  assert(cuda_direct_jk_bilinear_preferred(&plan));\n"
        "  plan.screening_tolerance = 1e-8;\n"
        "  assert(!cuda_direct_jk_bilinear_preferred(&plan));\n"
        "  plan.screening_tolerance = 0; plan.diagnostic.batch_size = 2;\n"
        "  assert(!cuda_direct_jk_bilinear_preferred(&plan));\n"
        "  plan.diagnostic.batch_size = 1; plan.numerical_failure = nullptr;\n"
        "  assert(!cuda_direct_jk_bilinear_preferred(&plan));\n"
        "}\n"
    )
    native_cxx.build_executable([source], binary, compile_args=["-std=c++20", "-O0"])
    subprocess.run([binary], check=True, timeout=10)


def test_response_defaults_request_bounded_shell_reuse(
    tmp_path: Path, native_cxx: NativeCxx
) -> None:
    """Compile the actual options contract without loading a CUDA runtime."""
    source = tmp_path / "default_policy.cpp"
    binary = tmp_path / "default_policy"
    source.write_text(
        '#include "hf/rhf_frame_response.hpp"\n'
        "int main() {\n"
        "  const generativeqc::hf::RHFFrameResponseOptions options;\n"
        "  return options.bilinear_derivative && options.symmetric_polarization ? 0 : 1;\n"
        "}\n"
    )
    native_cxx.build_executable(
        [source],
        binary,
        compile_args=[
            "-std=c++20",
            "-I" + str(ROOT / "include"),
            "-I" + str(ROOT / "src"),
        ],
        compile_timeout=60,
    )
    subprocess.run([binary], check=True, timeout=10)


def _extract_function(source: str, symbol: str) -> str:
    start = source.index(symbol)
    opening = source.index("{", start)
    depth = 0
    for index in range(opening, len(source)):
        character = source[index]
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return source[start : index + 1]
    raise AssertionError(f"unterminated function: {symbol}")


@pytest.fixture(scope="module")
def host_lifetime_probe(
    tmp_path_factory: pytest.TempPathFactory, native_cxx: NativeCxx
) -> Path:
    source = (ROOT / "src/scf/cuda/direct_coulomb.cpp").read_text()
    bodies = [
        _extract_function(
            source,
            "static cudaError_t validate_generated_full_range_derivative_inputs(",
        ),
        _extract_function(
            source,
            "static cudaError_t enqueue_generated_full_range_energy_derivatives(",
        ),
    ]
    # Both the resident and host publication routes share the canonical LR
    # worker; execute that real launcher so failures still test stream lifetime.
    bodies.append(
        _extract_function(
            source, "static cudaError_t enqueue_generated_long_range_force("
        )
    )
    for route in ("full_range", "rsh"):
        symbol = f"cudaError_t execute_generated_{route}_energy_derivatives("
        bodies.append(_extract_function(source, symbol))
    body = "\n".join(bodies)
    folder = tmp_path_factory.mktemp("direct-shell-host-lifetime")
    (folder / "cuda_runtime.h").write_text(
        "#pragma once\n#define __device__\n#define __forceinline__ inline\n"
    )
    (folder / "cuda_runtime_api.h").write_text(
        "#pragma once\nusing cudaError_t = int;\n"
    )
    cpp, binary = folder / "probe.cpp", folder / "probe"
    prefix = PREFIX.replace(
        "// PRODUCTION_DENSITY_COEFFICIENT", emit_direct_force_density_coefficient()
    )
    # Retain the public default argument used by the RSH split wrapper.
    header = (ROOT / "src/scf/cuda/direct_coulomb.hpp").read_text()
    start = header.index("cudaError_t execute_generated_full_range_energy_derivatives(")
    declaration = header[start:].split(";", 1)[0] + ";\n"
    cpp.write_text(prefix + declaration + body + SUFFIX)
    native_cxx.build_executable(
        [cpp],
        binary,
        compile_args=[
            "-std=c++20",
            "-O0",
            "-I" + str(folder),
            "-I" + str(ROOT / "src"),
        ],
        compile_timeout=60,
    )
    return binary


@pytest.mark.parametrize("throw_error", [False, True])
@pytest.mark.parametrize(
    ("route", "angular_schedule", "failed_step"),
    [
        (route, angular_schedule, step)
        for angular_schedule in (False, True)
        for route, count in (
            ("full_range", 8),
            ("full_range_combined", 8),
            ("full_range_bilinear", 8),
            ("rsh", 8),
            ("rsh_split", 14),
            ("rsh_zero", 8),
        )
        # Angular full/LR launchers replace one launch-error check with thirteen
        # cursor-reset/check pairs. The split route invokes both launchers.
        for step in range(
            count
            + (
                25 * (2 if route == "rsh_split" else 1)
                if angular_schedule and route != "rsh"
                else 0
            )
        )
    ],
)
def test_pending_downloads_outlive_early_returns_and_exceptions(
    host_lifetime_probe: Path,
    route: str,
    angular_schedule: bool,
    failed_step: int,
    throw_error: bool,
) -> None:
    result = subprocess.run(
        [
            str(host_lifetime_probe),
            str(failed_step),
            str(int(throw_error)),
            route,
            str(int(angular_schedule)),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("angular_schedule", [False, True])
@pytest.mark.parametrize("route", ["full_range", "full_range_combined", "rsh_split"])
@pytest.mark.parametrize(
    "coulomb,short,long,density_fixture",
    [
        (1.0, 0.0, 0.0, False),
        (0.0, 0.0, 0.0, False),
        (1.0, 0.0, 0.0, True),
        (0.0, 0.0, 0.0, True),
        (1.0, -0.1, 0.0, False),
        (1.0, 0.0, -0.5, False),
        (0.0, -0.1, 0.0, False),
        (0.0, 0.0, -0.5, False),
    ],
)
def test_shell_derivatives_preserve_disabled_sources(
    host_lifetime_probe: Path,
    route: str,
    angular_schedule: bool,
    coulomb: float,
    short: float,
    long: float,
    density_fixture: bool,
) -> None:
    """Compile real weights for opposing finite UKS spins; no ERI is evaluated."""
    result = subprocess.run(
        [
            str(host_lifetime_probe),
            "0",
            "0",
            route,
            str(int(angular_schedule)),
            str(coulomb),
            str(short),
            str(long),
            str(int(density_fixture)),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("angular_schedule", [False, True])
@pytest.mark.parametrize(
    "route,output_channels,copy_count,copy_bytes",
    [
        ("full_range", 2, 1, 48),
        ("full_range_combined", 1, 1, 24),
        ("full_range_bilinear", 1, 1, 24),
        ("rsh", 3, 1, 72),
        ("rsh_split", 3, 2, 72),
        ("rsh_zero", 3, 1, 48),
    ],
)
def test_shell_derivative_output_channels_and_download_bytes(
    host_lifetime_probe: Path,
    route: str,
    angular_schedule: bool,
    output_channels: int,
    copy_count: int,
    copy_bytes: int,
) -> None:
    result = subprocess.run(
        [str(host_lifetime_probe), "0", "0", route, str(int(angular_schedule))],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"{output_channels} {copy_count} {copy_bytes}"


@pytest.mark.parametrize("refusal", range(1, 6))
def test_bilinear_rejects_screened_batched_spin_and_split_contracts(
    host_lifetime_probe: Path, refusal: int
) -> None:
    """Refuse unsupported contracts before projection, kernels or publication."""
    result = subprocess.run(
        [
            str(host_lifetime_probe),
            "0",
            "0",
            "full_range_bilinear",
            "0",
            "1",
            "-0.5",
            "0",
            "0",
            str(refusal),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "refused before submission"


def test_preparation_staging_outlives_the_stream_draining_owner() -> None:
    source = (ROOT / "src/scf/cuda/direct_coulomb.cpp").read_text()
    body = source.split(
        "std::unique_ptr<GeneratedExchangePlan> prepare_generated_exchange(", 1
    )[1].split("namespace {", 1)[0]
    assert body.index("std::vector<std::uint32_t> bounded_pair_order;") < body.index(
        "auto plan = std::make_unique<GeneratedExchangePlan>();"
    )


PREFIX = r"""
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <new>
#include <stdexcept>
#include <utility>
#include <tuple>
#include <vector>
#include "runtime/cuda_stack_lease.hpp"
#include "scf/cuda/direct_eri_symmetry.cuh"
#include "scf/cuda/direct_spd_force_schedule.hpp"
#include "scf/direct_force_precision.hpp"
using namespace generativeqc::scf::cuda_execution;
#include "scf/cuda/matrix_index.cuh"
#include "scf/generated_shell_task.hpp"
using cudaStream_t = int;
constexpr int cudaSuccess=0, cudaErrorInvalidValue=1, cudaMemcpyDeviceToHost=2;
int step=0, fail_step=0, syncs=0; bool throw_error=false;
unsigned source_count=2, submitted_copies=0, traced_channels=0;
std::size_t submitted_bytes=0;
void* force_buffer=nullptr;
bool tracking=false, pending=false, freed_pending=false;
bool range_pending=false, restored_before_drain=false;
void* watched[32]{}; unsigned watched_count=0; bool split=false;
bool density_fixture=false, angular_schedule=false, separate_sources=true;
bool bilinear_route=false;
unsigned full_calls=0, range_calls=0, fused_calls=0, angular_calls=0;
void* operator new(std::size_t n) {
  void* p=std::malloc(n);
  if(!p) throw std::bad_alloc();
  if(tracking && (n==3*sizeof(double) || n==6*sizeof(double) || n==9*sizeof(double)))
    watched[watched_count++ % 32]=p;
  return p;
}
void operator delete(void* p) noexcept {
  for(auto* allocated:watched) if(p==allocated && pending) freed_pending=true;
  std::free(p);
}
void operator delete(void* p,std::size_t) noexcept { ::operator delete(p); }
int operation() {
  if(++step!=fail_step) return cudaSuccess;
  if(throw_error) throw std::runtime_error("injected CUDA wrapper exception");
  return 7;
}
struct Copy {void* dst; double values[9]; std::size_t bytes;};
Copy copies[3]{}; unsigned copy_count=0;
std::size_t expected_device_bytes() {
  return (split ? (submitted_copies==0 ? 6U : 3U) : 3*source_count)*sizeof(double);
}
int cudaMemsetAsync(void* dst,int value,std::size_t n,cudaStream_t) {
  int error=operation(); if(error) return error;
  if(dst==force_buffer && n!=expected_device_bytes())
    throw std::runtime_error("wrong force reset bytes");
  std::memset(dst,value,n); return cudaSuccess;
}
int cudaGetLastError() { return operation(); }
int cudaMemcpyAsync(void* dst,const void* src,std::size_t n,int,cudaStream_t) {
  int error=operation(); if(error) return error;
  if(n!=expected_device_bytes() || copy_count>=1U)
    throw std::runtime_error("bad copy");
  copies[copy_count].dst=dst;
  copies[copy_count].bytes=n;
  std::memcpy(copies[copy_count++].values,src,n);
  ++submitted_copies; submitted_bytes+=n; pending=true; return cudaSuccess;
}
int cudaStreamSynchronize(cudaStream_t) {
  ++syncs;
  int error=operation(); if(error) return error;
  for(unsigned i=0;i<copy_count;++i)
    std::memcpy(copies[i].dst,copies[i].values,copies[i].bytes);
  pending=false; range_pending=false; copy_count=0; return cudaSuccess;
}
namespace generativeqc::runtime {
cudaError_t CudaStackGrowthScope::begin() {
  device_=0;
  return cudaSuccess;
}
CudaStackGrowthScope::~CudaStackGrowthScope() noexcept {
  if(device_>=0 && range_pending) restored_before_drain=true;
}
}
namespace generativeqc::runtime::cuda_trace {
struct TraceShape {
  std::size_t systems{}, nbf{}, naux{};
  bool source_backed{}, streamed{};
  std::size_t system_offset{};
};
struct TraceOperation {
  TraceOperation(const char*,cudaStream_t,TraceShape) noexcept {}
};
void trace_counter(const char* name,std::uint64_t count) noexcept {
  if(std::strcmp(name,"direct_force_output_channels")==0) traced_channels=count;
}
}
namespace generativeqc::scf::cuda_execution {
namespace detail { constexpr unsigned kDirectQuartetShellClassCount=1; }
enum class DirectCoulombRange { Full, Short, Long };
struct Batch {
  int total_atoms=1, batch_size=1, nbf=2, direct_nbf=2;
  unsigned direct_maximum_shell_angular=2U;
  const double* direct_force_seed=nullptr;
  bool direct_force_fp32=false;
  unsigned long long* direct_force_precision_work=nullptr;
};
std::size_t product(std::size_t first,std::size_t second) { return first*second; }
using GeneratedShellPairStream = generativeqc::scf::detail::GeneratedShellPairStream;
GeneratedShellPairStream borrowed_topology{};
struct Shared {
  Batch batch; cudaStream_t stream=1; unsigned worker_blocks=1;
  double screening=0, *shell_bounds=nullptr, *schwarz=nullptr;
  std::uint8_t* active=nullptr;
  std::uint64_t class_mask=0ULL;
  const GeneratedShellPairStream* topology=&borrowed_topology;
};
struct GeneratedExchangePlan {
  Shared* shared; bool force_capability=true, angular_force_opt_in=false;
  std::uint32_t* bounded_pair_order;
  double *shell_pair_block_bounds, *force;
  unsigned long long* force_cursor;
  std::uint32_t* heads;
  double *shell_pair_density_bounds=nullptr, *system_density_bounds=nullptr;
  double* direct_spin=nullptr;
  int bounded_block_domain=0;
  int force_resident_bra=41;
  DirectSpdForceSchedule spd_force_schedule{DirectSpdForceSchedule::Incumbent};
  const GeneratedShellPairStream* topology=&borrowed_topology;
};
enum class DirectRysForceMode : std::uint32_t {
  FullCombined = 0, FullSeparate = 1, LongRangeOnly = 2, FusedRsh = 3
};
struct DirectRysForceLaunch {
  cudaStream_t stream{}; unsigned worker_blocks{}; Batch batch{};
  const GeneratedShellPairStream* topology{}; double screening_tolerance{};
  const double* schwarz_bounds{}; bool unrestricted{};
  const double* spin_density{}; const std::uint8_t* active{};
  double* force_out{}; DirectRysForceMode mode{DirectRysForceMode::FullCombined};
  double coulomb_coefficient{}, exchange_coefficient{}, long_exchange_coefficient{}, omega{};
  std::uint64_t skip_class_mask{}, present_class_mask{};
};
bool direct_rys_derivatives_enabled() noexcept { return true; }
cudaError_t launch_direct_rys_derivatives(const DirectRysForceLaunch&) {
  throw std::runtime_error("unexpected direct Rys launch in L_max<=2 host lifetime fixture");
}
// PRODUCTION_DENSITY_COEFFICIENT
int prepare_generated_exchange_density(GeneratedExchangePlan& plan,bool unrestricted,
                                       const double* alpha,const double* beta) {
  if(bilinear_route && (!unrestricted || beta!=alpha+4))
    throw std::runtime_error("cross operands lost the two-slot projection");
  if(density_fixture || bilinear_route) plan.direct_spin=const_cast<double*>(alpha);
  return operation();
}
// Independent labelled source values expose both coefficient and force-sign
// mistakes in the host decomposition, without evaluating any integral kernel.
void full_sources(double* force,const double* density,double cj,double ck,
                  bool separate,bool accumulate=false,const double* seed=nullptr) {
  if(separate!=(separate_sources && ck!=0.0))
    throw std::runtime_error("wrong full-range traversal layout");
  if(bilinear_route && seed!=density+4)
    throw std::runtime_error("shell consumer lost the Cartesian seed view");
  const double j=bilinear_route ? direct_force_density_coefficient_scaled<false>(
      2,0,0,density,1,1,0,0,cj,0.0,seed) :
      (density_fixture ? direct_force_density_coefficient_scaled<true>(
          2,0,0,density,1,1,0,0,cj,0.0) : cj);
  const double k=bilinear_route ? direct_force_density_coefficient_scaled<false>(
      2,0,0,density,1,1,0,0,0.0,ck,seed) :
      (density_fixture ? direct_force_density_coefficient_scaled<true>(
          2,0,0,density,1,1,0,0,0.0,ck) : ck);
  for(unsigned i=0;i<3;++i) {
    force[i]=(accumulate ? force[i] : 0.0)-j*(1+i);
    if(separate) force[3+i]=(accumulate ? force[3+i] : 0.0)-k*(10+i);
    else force[i]-=k*(10+i);
  }
}
void range_source(double* force,const double* density,double ck,bool accumulate=false) {
  range_pending=true;
  const double k=density_fixture ? direct_force_density_coefficient_scaled<true>(
      2,0,0,density,1,1,0,0,0.0,ck) : ck;
  for(unsigned i=0;i<3;++i) force[i]=(accumulate ? force[i] : 0.0)-k*(20+i);
}
template<class... Args> cudaError_t launch_bounded_shell_energy_derivative(Args&&... args) {
  ++full_calls;
  const auto values=std::make_tuple(args...);
  if(std::get<18>(values)!=37) throw std::runtime_error("full range lost borrowed domain");
  if(std::get<20>(values)!=&borrowed_topology)
    throw std::runtime_error("full range lost borrowed topology");
  full_sources(std::get<14>(values),std::get<12>(values),std::get<16>(values),
               std::get<17>(values),std::get<19>(values),false,
               std::get<3>(values).direct_force_seed);
  return cudaGetLastError();
}
template<class... Args> void launch_bounded_shell_range_exchange_derivative(Args&&... args) {
  ++range_calls;
  const auto values=std::make_tuple(args...);
  if(std::get<19>(values)!=37) throw std::runtime_error("LR lost borrowed domain");
  range_source(std::get<14>(values),std::get<12>(values),std::get<18>(values));
}
template<class... Args> int launch_bounded_shell_angular_energy_derivative(Args&&... args) {
  ++angular_calls;
  const auto values=std::make_tuple(args...);
  const auto range=std::get<16>(values);
  if(range!=DirectCoulombRange::Full && range!=DirectCoulombRange::Long)
    return cudaErrorInvalidValue;
  if(std::get<17>(values)!=(range==DirectCoulombRange::Full ? 0.0 : 0.3) ||
     (range==DirectCoulombRange::Long && std::get<18>(values)!=0.0))
    throw std::runtime_error("wrong angular radial/source arguments");
  if(std::get<20>(values)!=37) throw std::runtime_error("angular route lost borrowed domain");
  bool separate=true;
  if constexpr (sizeof...(Args)==23) {
    separate=std::get<22>(values);
    if(range!=DirectCoulombRange::Full || std::get<21>(values)!=41)
      throw std::runtime_error("full-range route lost resident lease");
  } else if(range==DirectCoulombRange::Full)
    throw std::runtime_error("full-range route omitted resident lease");
  if(range==DirectCoulombRange::Full) ++full_calls; else ++range_calls;
  // Model the real launcher's returned-error seam and partial device work:
  // thirteen owning-stream cursor resets, each followed by a launch check.
  // Source labels accumulate across passes; the host wrapper must zero them
  // on retry and must never publish a partially submitted angular result.
  for(unsigned order=0;order<13;++order) {
    auto* cursor=std::get<15>(values);
    auto error=cudaMemsetAsync(cursor,0,sizeof(*cursor),std::get<2>(values));
    if(error!=cudaSuccess) return error;
    if(range==DirectCoulombRange::Full)
      full_sources(std::get<14>(values),std::get<12>(values),
                   std::get<18>(values)/13.0,std::get<19>(values)/13.0,separate,true,
                   std::get<3>(values).direct_force_seed);
    else
      range_source(std::get<14>(values),std::get<12>(values),std::get<19>(values)/13.0,true);
    error=cudaGetLastError();
    if(error!=cudaSuccess) return error;
  }
  return cudaSuccess;
}
template<class... Args> void launch_bounded_shell_rsh_derivatives(Args&&... args) {
  ++fused_calls;
  const auto values=std::make_tuple(args...);
  auto* force=std::get<14>(values);
  for(unsigned i=0;i<3;++i) {
    force[i]=-std::get<17>(values)*(1+i);
    force[3+i]=-std::get<18>(values)*(-10.0);
    force[6+i]=-std::get<19>(values)*(20+i);
  }
}
"""

SUFFIX = r"""
}
int main(int argc,char** argv) {
  fail_step=argc>1 ? std::atoi(argv[1]) : 0;
  throw_error=argc>2 && std::atoi(argv[2]);
  const bool zero_exchange=argc>3 && std::strcmp(argv[3],"rsh_zero")==0;
  split=zero_exchange || (argc>3 && std::strcmp(argv[3],"rsh_split")==0);
  bilinear_route=argc>3 && std::strcmp(argv[3],"full_range_bilinear")==0;
  separate_sources=!(argc>3 && std::strcmp(argv[3],"full_range_combined")==0) && !bilinear_route;
  const bool full_range=!separate_sources ||
      !(argc>3 && std::strcmp(argv[3],"full_range")!=0);
  source_count=full_range ? (separate_sources ? 2U : 1U) : 3U;
  angular_schedule=argc>4 && std::atoi(argv[4]);
  const double cj=argc>5 ? std::strtod(argv[5],nullptr) : 1.0;
  const double cs=argc>6 ? std::strtod(argv[6],nullptr) :
      (zero_exchange ? 0.0 : (full_range ? -0.5 : -0.1));
  const double cl=argc>7 ? std::strtod(argv[7],nullptr) : (zero_exchange ? 0.0 : -0.5);
  density_fixture=argc>8 && std::atoi(argv[8]);
  const int refusal=argc>9 ? std::atoi(argv[9]) : 0;
  const bool want_full=(full_range || split) && (cj!=0.0 || cs!=0.0);
  const bool want_range=split && (cs!=0.0 || cl!=0.0);
  const bool want_fused=source_count==3 && !split;
  const int expected_syncs=want_range ? 2 : 1;
  const auto dispatch_matches = [&]() {
    return full_calls==unsigned(want_full) && range_calls==unsigned(want_range) &&
           fused_calls==unsigned(want_fused) &&
           traced_channels==(full_range ? source_count : (split ? 2U : 0U)) &&
           angular_calls==(angular_schedule ? unsigned(want_full)+unsigned(want_range) : 0U);
  };
  using namespace generativeqc::scf::cuda_execution;
  Shared shared;
  if(refusal==1) shared.screening=1e-8;
  if(refusal==2) shared.batch.batch_size=2;
  std::uint32_t pair=0,head=0; unsigned long long cursor[4]{};
  double force[9]{}, bound=1, density=1;
  force_buffer=force;
  // The total density is small; the unused same-spin exchange squares overflow.
  double spin_density[]{1.0,1e200,1e200,1.0,1.0,-1e200,-1e200,1.0};
  double cross_density[]{0.2,-0.3,0.1,0.4,-0.5,0.2,-0.1,0.3};
  double plus[4]{},minus[4]{};
  for(unsigned index=0;index<4;++index) {
    plus[index]=cross_density[index]+cross_density[4+index];
    minus[index]=cross_density[index]-cross_density[4+index];
  }
  const auto polarized = [&](double coulomb,double exchange) {
    return 0.5*(direct_force_density_coefficient_scaled<false>(
        2,0,0,plus,1,1,0,0,coulomb,exchange)-
        direct_force_density_coefficient_scaled<false>(
        2,0,0,minus,1,1,0,0,coulomb,exchange));
  };
  if(density_fixture && (direct_force_density_coefficient_scaled<true>(
      2,0,0,spin_density,1,1,0,0,1.0,0.0)!=4.0 ||
      std::isfinite(direct_force_density_coefficient_scaled<true>(
          2,0,0,spin_density,1,1,0,0,0.0,1.0)))) return 9;
  GeneratedExchangePlan plan{&shared,true,angular_schedule,&pair,&bound,force,cursor,&head};
  plan.bounded_block_domain=37;
  std::vector<double> output{99.0};
  const auto result_matches = [&]() {
    if(output.size()!=3*source_count) return false;
    for(unsigned i=0;i<3;++i) {
      const double j=(bilinear_route ? polarized(cj,0.0) :
                                     cj*(density_fixture ? 4 : 1))*(1+i);
      const double exchange=bilinear_route ? polarized(0.0,cs) : cs;
      if(!std::isfinite(output[i]) ||
         std::abs(output[i]-(j+(separate_sources ? 0.0 : exchange*(10+i))))>1e-12)
        return false;
      if(!separate_sources) continue;
      if(!std::isfinite(output[3+i]) ||
         std::abs(output[3+i]-(source_count==2 ? cs*(10+i) : -10.0*cs))>1e-12 ||
         (source_count==3 && (!std::isfinite(output[6+i]) ||
          std::abs(output[6+i]-cl*(20+i))>1e-12))) return false;
    }
    return true;
  };
  const auto execute = [&]() {
    submitted_copies=0; submitted_bytes=0; traced_channels=0;
    full_calls=0; range_calls=0; fused_calls=0; angular_calls=0;
    return full_range
        ? execute_generated_full_range_energy_derivatives(
            plan,density_fixture || refusal==3,bilinear_route ? cross_density :
                (density_fixture ? spin_density : &density),
            bilinear_route ? (refusal==5 ? nullptr : cross_density+4) :
                (density_fixture ? spin_density+4 : nullptr),
            cj,cs,output,separate_sources || refusal==4,false,bilinear_route)
        : execute_generated_rsh_energy_derivatives(
            plan,density_fixture,density_fixture ? spin_density : &density,
            density_fixture ? spin_density+4 : nullptr,cj,cs,cl,split ? 0.3 : 0.4,output);
  };
  if(refusal) {
    if(execute()!=cudaErrorInvalidValue || step || syncs ||
       output!=std::vector<double>{99.0} || plan.direct_spin || shared.batch.direct_force_seed)
      return 12;
    std::cout<<"refused before submission\n";
    return 0;
  }
  tracking=true;
  int status=0; bool threw=false;
  try { status=execute(); }
  catch(const std::exception&) { threw=true; }
  tracking=false;
  if(freed_pending) {std::cerr<<"result freed before queued D2H drained";return 2;}
  if(restored_before_drain) {std::cerr<<"stack restored before the range launch drained";return 13;}
  if(shared.batch.direct_force_seed) {std::cerr<<"retained source identity changed";return 11;}
  if(pending) {std::cerr<<"D2H still pending at API return";return 3;}
  if(fail_step) {
    if(throw_error ? !threw : status!=7) {std::cerr<<"lost injected failure";return 4;}
    if(output!=std::vector<double>{99.0}) {std::cerr<<"published partial result";return 5;}
  } else {
    if(threw || status || !result_matches()) {
      std::cerr<<"published derivative source/sign/coefficient changed";return 6;
    }
    if(!dispatch_matches()) {std::cerr<<"wrong full/LR/angular/fused dispatch";return 10;}
    if(syncs!=expected_syncs) {std::cerr<<"extra success-path synchronization";return 7;}
  }
  // Reuse the same retained owner after the failed call.
  step=0;fail_step=0;syncs=0;throw_error=false;
  if(execute()!=cudaSuccess || pending || restored_before_drain || syncs!=expected_syncs ||
     !dispatch_matches() || !result_matches()) {
    std::cerr<<"owner did not recover";return 8;
  }
  std::cout<<output.size()/3<<" "<<submitted_copies<<" "<<submitted_bytes<<"\n";
}
"""


@pytest.mark.parametrize("cumetal", [False, True])
@pytest.mark.parametrize("separate_sources", [False, True])
def test_resident_capture_refusal_uses_portable_status_without_submission(
    tmp_path: Path, native_cxx: NativeCxx, cumetal: bool, separate_sources: bool
) -> None:
    """Run the real resident transport with a CUDA API lacking capture-error enums."""
    body = _extract_function(
        (ROOT / "src/scf/cuda/direct_coulomb.cpp").read_text(),
        "cudaError_t consume_generated_full_range_energy_derivatives(",
    )
    source = tmp_path / "resident_capture.cpp"
    binary = tmp_path / "resident_capture"
    source.write_text(RESIDENT_CAPTURE_PREFIX + body + RESIDENT_CAPTURE_MAIN)
    provider_args = ["-DGENERATIVEQC_CUDA_PROVIDER_CUMETAL=1"] if cumetal else []
    native_cxx.build_executable(
        [source],
        binary,
        compile_args=[
            "-std=c++20",
            "-O0",
            "-I" + str(ROOT / "src"),
            f"-DTEST_SEPARATE_SOURCES={int(separate_sources)}",
            *provider_args,
        ],
    )
    subprocess.run([binary], check=True, timeout=10)


RESIDENT_CAPTURE_PREFIX = r"""
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include "scf/cuda_derivative_sources.hpp"
#include "scf/direct_force_precision.hpp"
using namespace generativeqc::scf;
using cudaStream_t = void*;
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaMemcpyDeviceToHost = 2;
#if defined(GENERATIVEQC_CUDA_PROVIDER_CUMETAL)
constexpr int expected_capture_error = cudaErrorInvalidValue;
#else
constexpr int cudaErrorStreamCaptureUnsupported = 2;
constexpr int expected_capture_error = cudaErrorStreamCaptureUnsupported;
#endif
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone, cudaStreamCaptureStatusActive };
int capture_error{}, device_error{}, submission_error{}, copy_error{}, submissions{}, drains{}, callbacks{};
cudaStreamCaptureStatus capture_state = cudaStreamCaptureStatusNone;
int cudaGetDevice(int* device) { *device = 0; return device_error; }
int cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* capture) {
  *capture = capture_state;
  return capture_error;
}
int cudaStreamSynchronize(cudaStream_t) { ++drains; return cudaSuccess; }
int cudaMemcpyAsync(void* target, const void* source, std::size_t bytes, int, cudaStream_t) {
  if (copy_error) return copy_error;
  std::memcpy(target, source, bytes);
  return cudaSuccess;
}
namespace runtime::cuda_trace {
struct Shape { std::size_t batch, nbf, naux; bool source, streamed; };
struct TraceOperation { TraceOperation(const char*, cudaStream_t, Shape) {} };
void trace_counter(const char*, std::size_t) {}
}
struct Batch { int batch_size{1}, nbf{2}, total_atoms{1}; };
struct Shared { Batch batch; cudaStream_t stream{reinterpret_cast<void*>(1)}; };
struct GeneratedExchangePlan {
  Shared* shared; double* force; unsigned long long* force_cursor{};
};
template <class... Args>
int validate_generated_full_range_derivative_inputs(Args&&...) { return cudaSuccess; }
template <class... Args>
int enqueue_generated_full_range_energy_derivatives(Args&&...) {
  ++submissions;
  return submission_error;
}
"""

RESIDENT_CAPTURE_MAIN = r"""
int main() {
  Shared shared;
  double force[6]{}, density[4]{};
  GeneratedExchangePlan plan{&shared, force};
  constexpr bool separate = TEST_SEPARATE_SOURCES;
  bool callback_failure = false;
  const CudaDerivativeSourceConsumer consumer = [&](const auto& view) {
    if (view.values != force || view.producer_stream != shared.stream ||
        view.coordinates != 3 || view.channels != (separate ? 2U : 1U) ||
        view.kind != (separate ? CudaDerivativeSourceKind::FullRangeJk
                              : CudaDerivativeSourceKind::FullRangeJkSum))
      throw std::logic_error("bad view");
    ++callbacks;
    if (callback_failure) throw std::runtime_error("consumer failure");
  };
  const auto invoke = [&] {
    return consume_generated_full_range_energy_derivatives(
        plan, false, density, nullptr, 1.0, -0.5, consumer, separate, false, nullptr);
  };
  capture_state = cudaStreamCaptureStatusActive;
  if (invoke() != expected_capture_error || submissions || drains || callbacks) return 1;
  capture_state = cudaStreamCaptureStatusNone;
  capture_error = 7;
  if (invoke() != 7 || submissions || drains || callbacks) return 2;
  capture_error = 0;
  device_error = 7;
  if (invoke() != 7 || submissions || drains || callbacks) return 3;
  device_error = 0;
  if (invoke() != cudaSuccess || submissions != 1 || drains || callbacks != 1) return 4;
  submission_error = 7;
  if (invoke() != 7 || submissions != 2 || drains != 1 || callbacks != 1) return 5;
  submission_error = 0;
  callback_failure = true;
  bool caught = false;
  try { (void)invoke(); } catch (const std::runtime_error&) { caught = true; }
  if (!caught || submissions != 3 || drains != 2 || callbacks != 2) return 6;
  callback_failure = false;
  if (invoke() != cudaSuccess || submissions != 4 || drains != 2 || callbacks != 3) return 7;
  // Instrumentation adds exactly its explicit fence; ordinary strict calls
  // above retain the asynchronous borrowed-source contract.
  unsigned long long cursor[4]{0, 19, 37, 2};
  plan.force_cursor = cursor;
  DirectForcePrecisionRequest precision{true, true};
  const auto collect = [&] {
    return consume_generated_full_range_energy_derivatives(
        plan, false, density, nullptr, 1.0, -0.5, consumer, separate, false, &precision);
  };
  if (collect() != cudaSuccess || drains != 3 ||
      precision.work != std::array<std::uint64_t, 3>{19, 37, 2}) return 8;
  copy_error = 9;
  if (collect() != 9 || drains != 4) return 9;
  copy_error = 0;
  if (collect() != cudaSuccess || drains != 5) return 10;
}
"""
