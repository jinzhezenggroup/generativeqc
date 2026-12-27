"""Fresh CUDA resource queries and the provider fallback, without a real GPU."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]


def test_hf_driver_uses_qualified_facts_without_unbatched_grid_query() -> None:
    """Only multi-system compaction retains the full grid-limit provider query."""
    source = (ROOT / "src/scf/cuda_rhf.cpp").read_text()
    beginning = source.index("std::vector<RhfBucketItem> execute_hf_cuda_bucket(")
    compaction = source.index("dim3 direct_shell_quartet_compaction_grid", beginning)
    setup = source[beginning:compaction]
    assert "runtime::cuda_device_facts(" in source
    query = setup.index("cudaGetDeviceProperties(")
    guard = (
        "if (requested_quartet_direct && !requested_bounded_direct_streaming "
        "&& batch_size > 1)"
    )
    assert setup.index(guard) < query
    assert setup.index("first_setup ? requested_bounded_direct_streaming") < query
    assert query < setup.index("++plan.execution_generation")
    assert query < setup.index("SourceSite::hf_positions_input")
    assert setup.count("cudaGetDeviceProperties(") == 1
    assert "compaction_properties.maxGridSize[1]" in setup
    assert "fill_global_failure(outputs, cuda_status(compaction_target_error))" in setup
    grid = source[compaction:]
    assert (
        "if (requested_quartet_direct && !requested_bounded_direct_streaming)" in grid
    )
    assert "cudaGetDeviceProperties(" not in grid
    assert "batch_size <= maximum_compaction_grid_y" in grid


def test_compaction_query_failure_preserves_cached_geometry(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    """Inject a provider error into actual route/query/upload blocks in source order.

    This host trace models a retained Fleet plan; it does not emulate CUDA or
    establish that a real provider naturally produces this recoverable error.
    """
    source = (ROOT / "src/scf/cuda_rhf.cpp").read_text()

    def block_at(start: int) -> str:
        opening = source.index("{", start)
        depth = 1
        end = opening + 1
        while depth:
            depth += (source[end] == "{") - (source[end] == "}")
            end += 1
        return source[start:end]

    query_start = source.index(
        "if (requested_quartet_direct && !requested_bounded_direct_streaming "
        "&& batch_size > 1)"
    )
    route_start = source.index(
        "if (requested_quartet_direct && first_setup && !requested_bounded_direct_streaming)"
    )
    route_else = source.index("else if (requested_quartet_direct)", route_start)
    route_end = route_else + len(block_at(route_else))
    upload_start = source.rfind(
        "if (geometry_changed) {",
        0,
        source.index("const generativeqc_status position_status ="),
    )
    operations = "\n".join(
        text
        for _, text in sorted(
            (
                (route_start, source[route_start:route_end]),
                (query_start, block_at(query_start)),
                (upload_start, block_at(upload_start)),
            )
        )
    )
    probe = tmp_path / "compaction_geometry.cpp"
    probe.write_text(
        r"""
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <vector>
using generativeqc_status = int;
constexpr int cudaSuccess = 0, GENERATIVEQC_STATUS_SUCCESS = 0;
constexpr int GENERATIVEQC_STATUS_INVALID_ARGUMENT = 4;
constexpr unsigned kMixedFockMinimumAngularOrder = 2;
struct cudaDeviceProp { int maxGridSize[3]{}; };
struct RhfBucketItem { int status{}; };
struct GeneratedShellTask { char value; };
struct Plan {
  std::vector<double> cached_positions{1.0};
  bool initialized = true, bounded_direct_streaming = false;
  std::size_t total_shell_quartet_tiles = 10;
};
struct Host {
  std::vector<double> positions;
  int shell_direct_ao_offsets{}, shell_angular{}, system_shell_pair_offsets{};
  int shell_pair_first{}, shell_pair_second{};
};
std::size_t layout_tile_count = 10, arena_bytes = 500;
namespace detail {
constexpr std::size_t kDirectFixedTopologyTileLimit = 1000;
struct DirectQuartetTaskLayout {
  std::size_t shell_quartet_count{}, exact_tile_count{};
};
bool make_direct_quartet_task_layout(int, int, int, int, int, unsigned,
                                   DirectQuartetTaskLayout& layout) {
  layout.shell_quartet_count = 8;
  layout.exact_tile_count = layout_tile_count;
  return true;
}
}
int injected_error = 0, queries = 0, uploads = 0;
int cudaGetDeviceProperties(cudaDeviceProp* properties, int device) {
  assert(device == 7);
  ++queries;
  properties->maxGridSize[1] = 23;
  return injected_error;
}
int cuda_status(int error) { return error == cudaSuccess ? 0 : 1000 + error; }
void fill_global_failure(std::vector<RhfBucketItem>& outputs, int status) {
  for (auto& output : outputs) output.status = status;
}
enum class SourceRole { prepare };
enum class SourceSite { hf_positions_input };
enum class SourcePayload { input_positions };
namespace runtime {
int residency_upload(int execution, SourceRole role, SourceSite site,
                     SourcePayload payload, double* out, const double* in,
                     std::size_t bytes, int stream) {
  assert(execution == 17 && role == SourceRole::prepare);
  assert(site == SourceSite::hf_positions_input);
  assert(payload == SourcePayload::input_positions);
  assert(stream == 9);
  ++uploads;
  std::copy_n(in, bytes / sizeof(double), out);
  return cudaSuccess;
}
}
std::vector<RhfBucketItem> execute(Plan& plan, Host host, double& device_position,
    bool requested_quartet_direct, bool requested_bounded_direct_streaming,
    std::size_t batch_size) {
  std::vector<RhfBucketItem> outputs(batch_size);
  const int device_id = 7;
  const int residency_execution = 17;
  struct { int stream_ = 9; } resources;
  double* positions = &device_position;
  const bool first_setup = !plan.initialized;
  const bool geometry_changed = first_setup || plan.cached_positions != host.positions;
  const std::size_t total_shell_quartets = 8;
  struct {
    struct { std::size_t arena_maximum_bytes; } fixed_topology;
  } direct_schedule{{arena_bytes}};
  detail::DirectQuartetTaskLayout direct_task_layout{};
  std::size_t total_shell_quartet_tiles = 0;
  std::size_t maximum_compaction_grid_y = 0;
"""
        + operations
        + r"""
  assert(maximum_compaction_grid_y ==
      (requested_quartet_direct && !requested_bounded_direct_streaming && batch_size > 1
       ? 23U : 0U));
  plan.cached_positions = host.positions;
  return outputs;
}
int main() {
  Plan plan;
  double device_position = 1.0;
  injected_error = 30;
  auto failed = execute(plan, {{2.0}}, device_position, true, false, 2);
  for (const auto& item : failed) assert(item.status == 1030);
  assert(queries == 1 && uploads == 0);
  assert(plan.cached_positions[0] == 1.0 && device_position == 1.0);
  injected_error = 0;
  auto retry = execute(plan, {{1.0}}, device_position, true, false, 2);
  for (const auto& item : retry) assert(item.status == 0);
  assert(queries == 2 && uploads == 0 && device_position == 1.0);
  execute(plan, {{2.0}}, device_position, true, false, 2);
  assert(queries == 3 && uploads == 1 && device_position == 2.0);
  for (bool quartet : {false, true})
    for (bool bounded : {false, true})
      for (std::size_t batch : {1U, 2U}) {
        const int before = queries;
        plan.bounded_direct_streaming = bounded;
        execute(plan, {{2.0}}, device_position, quartet, bounded, batch);
        assert(queries - before == int(quartet && !bounded && batch > 1));
      }
  // The production admission block can select bounded streaming only after
  // exact tile counts are known. Querying the initial false value is incorrect.
  for (std::size_t tiles : {1001U, 501U}) {
    Plan cold;
    cold.initialized = false;
    layout_tile_count = tiles;
    const int before = queries;
    injected_error = 30;
    auto bounded = execute(cold, {{2.0}}, device_position, true, false, 2);
    for (const auto& item : bounded) assert(item.status == 0);
    assert(queries == before);
  }
  // A captured plan keeps its bounded choice even when current inputs would
  // initially request the fixed-topology route. The reverse is also honored.
  layout_tile_count = 10;
  plan.bounded_direct_streaming = true;
  const int before = queries;
  auto inherited = execute(plan, {{2.0}}, device_position, true, false, 2);
  for (const auto& item : inherited) assert(item.status == 0);
  assert(queries == before);
  plan.bounded_direct_streaming = false;
  injected_error = 0;
  execute(plan, {{2.0}}, device_position, true, true, 2);
  assert(queries == before + 1);
}
"""
    )
    binary = required_native_cxx.build_executable(
        [probe], tmp_path / "compaction_geometry", compile_args=["-std=c++17", "-O2"]
    )
    subprocess.run([str(binary)], check=True, timeout=10)


HEADER = r"""
#pragma once
#include <cstddef>
using cudaError_t = int;
constexpr int cudaSuccess=0, cudaErrorInvalidValue=1, cudaErrorMemoryAllocation=2;
constexpr int cudaErrorNotSupported=801;
enum cudaDeviceAttr {
  cudaDevAttrComputeCapabilityMajor, cudaDevAttrComputeCapabilityMinor,
  cudaDevAttrWarpSize, cudaDevAttrMaxThreadsPerBlock, cudaDevAttrMaxThreadsPerMultiProcessor,
  cudaDevAttrMaxBlocksPerMultiprocessor, cudaDevAttrMaxRegistersPerMultiprocessor,
  cudaDevAttrMaxSharedMemoryPerBlock, cudaDevAttrMaxSharedMemoryPerBlockOptin,
  cudaDevAttrMaxSharedMemoryPerMultiprocessor, cudaDevAttrMultiProcessorCount,
  cudaDevAttrSingleToDoublePrecisionPerfRatio, cudaDevAttrClockRate,
  cudaDevAttrMemoryClockRate, cudaDevAttrGlobalMemoryBusWidth
};
struct cudaDeviceProp {
  char name[256]{};
  int major{},minor{},warpSize{},maxThreadsPerBlock{},maxThreadsPerMultiProcessor{};
  int maxBlocksPerMultiProcessor{},regsPerMultiprocessor{},multiProcessorCount{};
  std::size_t sharedMemPerBlock{},sharedMemPerBlockOptin{},sharedMemPerMultiprocessor{};
  std::size_t totalGlobalMem{};
  int singleToDoublePrecisionPerfRatio{},clockRate{},memoryClockRate{},memoryBusWidth{};
};
cudaError_t cudaDeviceGetAttribute(int*,cudaDeviceAttr,int);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp*,int);
cudaError_t cudaPeekAtLastError();
cudaError_t cudaGetLastError();
constexpr int cudaLimitStackSize=0;
cudaError_t cudaGetDevice(int*);
cudaError_t cudaSetDevice(int);
cudaError_t cudaDeviceGetLimit(std::size_t*,int);
cudaError_t cudaDeviceSetLimit(int,std::size_t);
cudaError_t cudaRuntimeGetVersion(int*);
"""

# The production translation unit also declares the optional identity observer.
# These declarations keep the device-facts probe independent of an installed SDK;
# its harness below never calls the context identity or version functions.
DRIVER_HEADER = r"""
#pragma once
using CUresult = int;
using CUdevice = int;
using CUcontext = struct CUctx_st*;
struct CUuuid { char bytes[16]; };
CUresult cuCtxGetCurrent(CUcontext*);
CUresult cuCtxGetId(CUcontext,unsigned long long*);
CUresult cuCtxGetDevice(CUdevice*);
CUresult cuDeviceGetUuid_v2(CUuuid*,CUdevice);
CUresult cuDriverGetVersion(int*);
"""

HARNESS = r"""
#include "runtime/cuda_device_facts.hpp"
#include "runtime/cuda_stack_lease.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <thread>
#include <type_traits>
#include <utility>
using namespace generativeqc::runtime;
int mode=0, epoch=0, attributes=0, properties=0, opens=0, last_error=0, clears=0;
std::atomic<std::size_t> stack_bytes[]{1024, 2048};
std::atomic<unsigned long long> active_context_id[]{1001ULL, 2001ULL};
std::atomic<bool> small_read{false};
thread_local int current_device=0;
thread_local bool small_request=false;
int stub_ctx_get_current(void** ctx) {
  const auto id=active_context_id[current_device].load();
  *ctx=reinterpret_cast<void*>(static_cast<std::uintptr_t>(id));
  return 0;
}
int stub_ctx_get_id(void* ctx, unsigned long long* id) {
  *id=static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(ctx));
  return 0;
}
cudaError_t cudaGetDevice(int* device) {
  if (mode==17) return 99;
  *device=current_device;
  return cudaSuccess;
}
cudaError_t cudaSetDevice(int device) {
  current_device=device;
  return cudaSuccess;
}
cudaError_t cudaDeviceGetLimit(std::size_t* output,int limit) {
  assert(limit==cudaLimitStackSize);
  if(mode==13) return 77;
  *output=stack_bytes[current_device].load();
  if(small_request) {
    small_read=true;
    // Expose an unprotected read/raise race without deadlocking a correct
    // serialized implementation: the peer starts after the smaller read.
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return cudaSuccess;
}
cudaError_t cudaDeviceSetLimit(int limit,std::size_t value) {
  assert(limit==cudaLimitStackSize);
  if(mode==14) return last_error=cudaErrorMemoryAllocation;
  stack_bytes[current_device]=value;
  return cudaSuccess;
}
int values[]={12,0,32,1024,2048,32,65536,49152,101376,102400,100,64,1800000,1400000,512};
int sm(int device) { return 100+5*device+epoch; }
std::size_t memory(int device) { return (std::size_t{1}<<35)+device+epoch; }
void device_name(char* p,int size,int device) { std::snprintf(p,size,"GPU-%d-%d",device,epoch); }
int get_device(int* out,int device) { *out=100+device; return mode==4 ? 3 : 0; }
int get_name(char* out,int size,int device) { device_name(out,size,device-100); return 0; }
int get_memory(std::size_t* out,int device) { *out=memory(device-100); return 0; }
extern "C" void* dlopen(const char* name,int flags) noexcept {
  ++opens;
  assert(std::strcmp(name,"libcuda.so.1")==0 && (flags&RTLD_NOLOAD));
  return mode==2 ? nullptr : reinterpret_cast<void*>(1);
}
extern "C" void* dlsym(void*,const char* name) noexcept {
  if (std::strcmp(name,"cuDeviceGet")==0) return reinterpret_cast<void*>(&get_device);
  if (std::strcmp(name,"cuDeviceGetName")==0) return reinterpret_cast<void*>(&get_name);
  if (std::strcmp(name,"cuCtxGetCurrent")==0) return reinterpret_cast<void*>(&stub_ctx_get_current);
  if (std::strcmp(name,"cuCtxGetId")==0) return reinterpret_cast<void*>(&stub_ctx_get_id);
  assert(std::strcmp(name,"cuDeviceTotalMem_v2")==0);
  return mode==3 ? nullptr : reinterpret_cast<void*>(&get_memory);
}
cudaError_t cudaDeviceGetAttribute(int* out,cudaDeviceAttr attr,int device) {
  ++attributes;
  if (device<0) return last_error=10;
  if (attr==cudaDevAttrMaxThreadsPerBlock && (mode==1 || mode==6 || mode==10))
    return last_error=cudaErrorNotSupported;
  if (attr==cudaDevAttrMaxThreadsPerBlock && mode==8) return last_error=cudaErrorInvalidValue;
  if (attr==cudaDevAttrMaxThreadsPerBlock && mode==5) return last_error=42;
  if (attr==cudaDevAttrSingleToDoublePrecisionPerfRatio && mode==15)
    return last_error=cudaErrorNotSupported;
  if (attr==cudaDevAttrMemoryClockRate && mode==16)
    return last_error=cudaErrorInvalidValue;
  *out=attr==cudaDevAttrMultiProcessorCount ? sm(device) :
       attr==cudaDevAttrSingleToDoublePrecisionPerfRatio ? (device==7 ? 2+epoch : 64) :
       values[int(attr)];
  return cudaSuccess;
}
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* out,int device) {
  ++properties;
  if (device<0) return last_error=10;
  if (mode==6) return last_error=43;
  *out={};
  device_name(out->name,sizeof(out->name),device);
  out->major=values[0];out->minor=values[1];out->warpSize=values[2];
  out->maxThreadsPerBlock=values[3];out->maxThreadsPerMultiProcessor=values[4];
  out->maxBlocksPerMultiProcessor=values[5];out->regsPerMultiprocessor=values[6];
  out->sharedMemPerBlock=values[7];out->sharedMemPerBlockOptin=values[8];
  out->sharedMemPerMultiprocessor=values[9];out->multiProcessorCount=sm(device);
  out->totalGlobalMem=memory(device);
  out->singleToDoublePrecisionPerfRatio=device==7 ? 2+epoch : 64;out->clockRate=values[12];
  out->memoryClockRate=values[13];out->memoryBusWidth=values[14];
  return cudaSuccess;
}
cudaError_t cudaPeekAtLastError() { return last_error; }
cudaError_t cudaGetLastError() {
  ++clears;
  const auto result=last_error;
  last_error=0;
  // An asynchronous illegal-address failure can surface during cleanup.
  if (mode==10) return last_error=700;
  return result;
}
void check(int device,int expected_error=0) {
  CudaTargetInfo result{}; result.warp_size=999;
  char name[256];std::memset(name,'x',sizeof(name));
  assert(cuda_device_facts(device,result,name)==expected_error);
  if (expected_error) {
    assert(last_error==expected_error);
    assert(result.warp_size==0 && result.total_global_memory==0);
    assert(result.fp32_fp64_ratio==0 && result.memory_clock_rate_khz==0);
    for(char c:name) assert(c==0);
    return;
  }
  // Model the next successful kernel's launch check: the handled probe error
  // must not survive the authoritative full-property fallback.
  assert(cudaPeekAtLastError()==cudaSuccess);
  assert(result.compute_capability_major==12 && result.compute_capability_minor==0);
  assert(result.warp_size==32 && result.maximum_threads_per_block==1024);
  assert(result.maximum_threads_per_sm==2048 && result.maximum_blocks_per_sm==32);
  assert(result.registers_per_sm==65536 && result.shared_memory_per_block==49152);
  assert(result.shared_memory_per_block_optin==101376 && result.shared_memory_per_sm==102400);
  assert(result.multiprocessor_count==unsigned(sm(device)) && result.total_global_memory==memory(device));
  assert(result.fp32_fp64_ratio==(device==7 ? 2+epoch : 64));
  assert(result.clock_rate_khz==1800000);
  assert(result.memory_clock_rate_khz==1400000 && result.memory_bus_width_bits==512);
  char expected[256]{};device_name(expected,sizeof(expected),device);
  assert(std::strcmp(name,expected)==0);
}
void check_overlapping_leases() {
  CudaStackLease small, large;
  std::thread first([&] {
    small_request=true;
    assert(small.acquire(32768)==cudaSuccess);
  });
  std::thread second([&] {
    while(!small_read.load()) std::this_thread::yield();
    assert(large.acquire(65536)==cudaSuccess);
  });
  first.join();
  second.join();
  assert(stack_bytes[0]==65536);
  assert(small.acquire(32768)==cudaSuccess);
  {
    CudaStackLease duplicate;
    assert(duplicate.acquire(32768)==cudaSuccess);
    small.reset();
    assert(stack_bytes[0]==65536);
    large.reset();
    assert(stack_bytes[0]==32768);
    CudaStackLease moved(std::move(duplicate));
    CudaStackLease assigned;
    assigned=std::move(moved);
    assert(stack_bytes[0]==32768);
  }
  assert(stack_bytes[0]==1024);
  {
    CudaStackLease below_baseline;
    assert(below_baseline.acquire(512)==cudaSuccess);
    assert(stack_bytes[0]==1024);
  }
  assert(stack_bytes[0]==1024);
}

void check_growth_and_devices() {
  // Model preparation that grows the limit before it can acquire a lease.
  cuda_record_stack_baseline(0);
  stack_bytes[0]=4096;
  cuda_record_stack_baseline(0);
  CudaStackLease seed;
  assert(seed.acquire(4096)==cudaSuccess && stack_bytes[0]==4096);
  seed.reset();
  assert(stack_bytes[0]==1024);
  stack_bytes[0]=8192;
  {
    CudaStackGrowthScope growth;
    assert(growth.begin()==cudaSuccess);
    stack_bytes[0]=43936;
  }
  assert(stack_bytes[0]==8192);
  {
    CudaStackGrowthScope growth;
    assert(growth.begin()==cudaSuccess);
    stack_bytes[0]=4096;
  }
  assert(stack_bytes[0]==4096);
  CudaStackLease inside, other_device;
  {
    CudaStackGrowthScope growth;
    assert(growth.begin()==cudaSuccess);
    assert(inside.acquire(16384)==cudaSuccess);
    stack_bytes[0]=43936;
    assert(cudaSetDevice(1)==cudaSuccess);
    assert(other_device.acquire(32768)==cudaSuccess);
  }
  assert(current_device==1 && stack_bytes[0]==16384 && stack_bytes[1]==32768);
  inside.reset();
  assert(current_device==1 && stack_bytes[0]==1024 && stack_bytes[1]==32768);
  other_device.reset();
  assert(stack_bytes[1]==2048);
  assert(cudaSetDevice(0)==cudaSuccess);
  {
    CudaStackGrowthScope outer;
    assert(outer.begin()==cudaSuccess);
    stack_bytes[0]=8192;
    {
      CudaStackGrowthScope inner;
      assert(inner.begin()==cudaSuccess);
      stack_bytes[0]=43936;
    }
    assert(stack_bytes[0]==8192);
  }
  assert(stack_bytes[0]==1024);
  // Partially overlapping (non-LIFO) growth scopes must not pin launch-induced
  // growth from an earlier live scope above the surviving lease floor.
  {
    CudaStackLease floor_lease;
    assert(floor_lease.acquire(16384)==cudaSuccess);
    auto scope_a=std::make_unique<CudaStackGrowthScope>();
    auto scope_b=std::make_unique<CudaStackGrowthScope>();
    assert(scope_a->begin()==cudaSuccess);
    stack_bytes[0]=43936;
    assert(scope_b->begin()==cudaSuccess);
    scope_a.reset();
    assert(stack_bytes[0]==16384);
    stack_bytes[0]=43936;
    scope_b.reset();
    assert(stack_bytes[0]==16384);
  }
  assert(stack_bytes[0]==1024);
  // Releasing a lease while a growth scope is active must preserve the scope's
  // pre-growth external floor.
  stack_bytes[0]=32768;
  {
    CudaStackGrowthScope guarded;
    assert(guarded.begin()==cudaSuccess);
    {
      CudaStackLease smaller_lease;
      assert(smaller_lease.acquire(16384)==cudaSuccess);
    }
    assert(stack_bytes[0]==32768);
  }
  assert(stack_bytes[0]==32768);
  stack_bytes[0]=1024;
#if defined(__linux__) && !GENERATIVEQC_CUDA_PROVIDER_CUMETAL
  // Distinct/recreated CUDA contexts on the same device must not share
  // baselines or lower another context's stack limit.
  active_context_id[0]=5001ULL;
  stack_bytes[0]=65536;
  cuda_record_stack_baseline(0);
  {
    CudaStackLease ctx_a_lease;
    assert(ctx_a_lease.acquire(65536)==cudaSuccess);
  }
  assert(stack_bytes[0]==65536);
  active_context_id[0]=5002ULL;
  stack_bytes[0]=1024;
  {
    CudaStackLease ctx_b_lease;
    assert(ctx_b_lease.acquire(16384)==cudaSuccess);
    assert(stack_bytes[0]==16384);
  }
  assert(stack_bytes[0]==1024);
  {
    CudaStackLease ctx_b_lease;
    assert(ctx_b_lease.acquire(16384)==cudaSuccess);
    active_context_id[0]=5001ULL;
    stack_bytes[0]=65536;
    // Releasing ctx_b's lease while ctx_a is current must not lower ctx_a.
  }
  assert(stack_bytes[0]==65536);
  active_context_id[0]=1001ULL;
  stack_bytes[0]=1024;
#endif
}

void check_stack_errors() {
  static_assert(std::is_nothrow_destructible_v<CudaStackLease>);
  static_assert(std::is_nothrow_destructible_v<CudaStackGrowthScope>);
  {
    CudaStackLease lease;
    CudaStackGrowthScope growth;
    mode=17;
    assert(lease.acquire(32768)==99 && growth.begin()==99);
    mode=13;
    assert(lease.acquire(32768)==77 && growth.begin()==77);
    mode=14;
    assert(lease.acquire(32768)==cudaErrorMemoryAllocation && stack_bytes[0]==1024);
    mode=0;
    last_error=0;
    assert(lease.acquire(4096)==cudaSuccess);
    assert(growth.begin()==cudaSuccess);
    stack_bytes[0]=43936;
    mode=14;
  }
  assert(stack_bytes[0]==43936 && last_error==cudaSuccess);
  mode=0;
  CudaStackLease subsequent;
  assert(subsequent.acquire(4096)==cudaSuccess);
  subsequent.reset();
  assert(stack_bytes[0]==1024);
}

int main(int argc,char** argv) {
  assert(argc==2);mode=std::atoi(argv[1]);
  if (mode==12) { check_overlapping_leases(); return 0; }
  if (mode==13) { mode=0; check_growth_and_devices(); return 0; }
  if (mode==14) { check_stack_errors(); return 0; }
  if (mode==9 || mode==11) {
    last_error=mode==9 ? 700 : cudaErrorInvalidValue;
    check(7,last_error);
    assert(attributes==0 && properties==0 && clears==0);
    return 0;
  }
  if (mode==10) {
    check(7,700);
    assert(properties==0 && clears==1);
    return 0;
  }
  if (mode==5 || mode==6) {
    check(7,mode==5 ? 42 : 43);
    assert(properties==(mode==5 ? 0 : 1));
    assert(clears==(mode==5 ? 0 : 1));
    return 0;
  }
  check(7);++epoch;check(7);check(2);check(7);
  // Both repeated and changed ordinals must observe fresh device/resource facts.
  if (mode==0) assert(properties==0 && attributes>0 && opens==1);
  else assert(properties==4);
  assert(clears==((mode==1 || mode==8 || mode==15 || mode==16) ? 4 : 0));
  if (mode==7) assert(attributes==0 && opens==0); // CuMetal bypasses NVIDIA discovery.
  check(-1,10);
}
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="ELF loader gate")
@pytest.mark.parametrize("provider", ["nvidia", "cumetal"])
def test_fresh_facts_and_failure_fallback(
    tmp_path: Path, provider: str, required_native_cxx: NativeCxx
) -> None:
    """Compile the production query owner against independent, changing device facts."""
    (tmp_path / "cuda_runtime_api.h").write_text(HEADER)
    (tmp_path / "cuda.h").write_text(DRIVER_HEADER)
    source = tmp_path / "probe.cpp"
    source.write_text(HARNESS)
    binary = required_native_cxx.build_executable(
        [source, ROOT / "src/runtime/cuda_device_facts.cpp"],
        tmp_path / "facts",
        compile_args=[
            "-std=c++20",
            "-O2",
            "-I" + str(tmp_path),
            "-I" + str(ROOT / "src"),
            f"-DGENERATIVEQC_CUDA_PROVIDER_CUMETAL={int(provider == 'cumetal')}",
        ],
        link_args=["-ldl", "-pthread"],
        compile_timeout=60,
    )
    modes = [7] if provider == "cumetal" else [*range(7), 8, 9, 10, 11, 15, 16]
    for mode in [*modes, 12, 13, 14]:
        subprocess.run([str(binary), str(mode)], check=True, timeout=10)


def test_real_cuda_resource_facts(tmp_path: Path) -> None:
    """Require exact agreement with the full query on the allocated CUDA device."""
    if os.environ.get("GENERATIVEQC_TEST_CUDA_DEVICE_FACTS") != "1":
        pytest.skip("explicit CUDA device-fact qualification is disabled")
    if not os.environ.get("SLURM_JOB_ID"):
        pytest.fail("CUDA qualification requires a Slurm allocation")
    compiler = shutil.which("nvcc")
    launcher = (
        os.environ.get("CCACHE") or shutil.which("sccache") or shutil.which("ccache")
    )
    if compiler is None:
        pytest.skip("NVCC required for native CUDA qualification")
    if launcher is None:
        pytest.fail("sccache or ccache is required for native qualification")
    subprocess.run([launcher, "--version"], check=True, capture_output=True)
    objects = []
    for i, source in enumerate(
        (
            ROOT / "tests/native/test_cuda_device_facts.cpp",
            ROOT / "src/runtime/cuda_device_facts.cpp",
        )
    ):
        output = tmp_path / f"part{i}.o"
        subprocess.run(
            [
                launcher,
                compiler,
                "-std=c++20",
                "-O2",
                "-I",
                str(ROOT / "src"),
                "-c",
                str(source),
                "-o",
                str(output),
            ],
            check=True,
            timeout=60,
        )
        objects.append(str(output))
    binary = tmp_path / "facts"
    subprocess.run(
        [launcher, compiler, *objects, "-ldl", "-o", str(binary)],
        check=True,
        timeout=60,
    )
    subprocess.run([str(binary)], check=True, timeout=30)


def test_hf_capability_admission_selects_each_cached_owners_device(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    """Execute the driver's selection and capability reads with interleaved devices."""
    source = (ROOT / "src/scf/cuda_rhf.cpp").read_text()
    selection = source.index("  std::optional<runtime::CudaDeviceScope> device_scope;")
    # The selected-device transaction ends after its failure return. Other
    # driver setup between it and stack admission is outside this host probe.
    end = source.index(
        "\n  }", source.index("  if (cuda_error != cudaSuccess)", selection)
    ) + len("\n  }")
    capabilities = source.index("  const auto shared_rys_xy_capabilities =")
    cap_end = source.index(";", capabilities) + 1
    operations = "\n".join(
        text
        for _, text in sorted(
            (
                (selection, source[selection:end]),
                (capabilities, source[capabilities:cap_end]),
            )
        )
    )
    probe = tmp_path / "hf_device_admission.cpp"
    probe.write_text(
        r"""
#include <cassert>
#include <new>
#include <optional>
#include <vector>
using cudaError_t = int;
constexpr int cudaSuccess = 0;
int current = 0, calls = 0, selections = 0, injected = 0;
int cudaGetDevice(int* device) {
  if (injected) return injected;
  *device = current;
  return cudaSuccess;
}
int cudaSetDevice(int device) {
  ++selections;
  if (injected) return injected;
  current = device;
  return cudaSuccess;
}
namespace runtime {
class CudaDeviceScope {
 public:
  CudaDeviceScope(int device, std::nothrow_t) noexcept : selected_(device) {
    status_ = cudaGetDevice(&previous_);
    if (status_ != cudaSuccess || previous_ == selected_) return;
    status_ = cudaSetDevice(selected_);
    restore_ = status_ == cudaSuccess;
  }
  ~CudaDeviceScope() {
    if (restore_) (void)cudaSetDevice(previous_);
  }
  cudaError_t status() const noexcept { return status_; }

 private:
  int previous_{-1};
  int selected_{-1};
  cudaError_t status_{cudaSuccess};
  bool restore_{false};
};
}
int cuda_status(int status) { return status; }
struct RhfBucketItem { int status = 0; };
void fill_global_failure(std::vector<RhfBucketItem>& outputs, int status) {
  for (auto& item : outputs) item.status = status;
}
struct Owner { bool bound; bool identity_bound() const { return bound; } };
struct Options { Owner* reference_provider_initialization_owner = nullptr; };
namespace cuda_policy { enum class SharedRysXyRequest { Auto, WeightedZOn }; }
namespace generated {
unsigned enabled_shared_rys_xy_fock_shell_class_mask() { ++calls; return 1U << current; }
unsigned enabled_shared_rys_weighted_z_fock_shell_class_mask() { ++calls; return 2U << current; }
}
std::vector<RhfBucketItem> run(int device_id, unsigned retained_mask,
    cuda_policy::SharedRysXyRequest shared_rys_xy_request, Options options = {}) {
  std::vector<RhfBucketItem> outputs(1);
"""
        + operations
        + r"""
  outputs[0].status = shared_rys_xy_capabilities == retained_mask ? 0 : 99;
  return outputs;
}
int main() {
  using Request = cuda_policy::SharedRysXyRequest;
  current = 0;
  assert(run(1, 2U, Request::Auto)[0].status == 0);
  assert(run(0, 1U, Request::Auto)[0].status == 0);
  current = 0; // Another owner changes the current device before cached replay.
  assert(run(1, 2U, Request::Auto)[0].status == 0);
  assert(run(1, 4U, Request::WeightedZOn)[0].status == 0);
  const int before = calls;
  injected = 37;
  assert(run(0, 1U, Request::Auto)[0].status == 37);
  assert(calls == before); // Failed selection cannot query another device.
  injected = 0;
  Owner bound{true};
  const int selected_before = selections;
  current = 1; // Identity-bound provider already verified its context.
  assert(run(1, 2U, Request::Auto, {&bound})[0].status == 0);
  assert(selections == selected_before);
}
"""
    )
    executable = tmp_path / "hf_device_admission"
    required_native_cxx.build_executable(
        [probe], executable, compile_args=("-std=c++17",)
    )
    subprocess.run([str(executable)], check=True, timeout=10)
