"""Host-execute production plan accounting and bucket admission without CUDA work.

The harness uses the real owner/topology types, packer, accounting functions,
cache lifecycle, and reference capacity expressions. The DIIS selectors are
compiled from their production owner. CUDA execution and unrelated runtime
policy probes are replaced; no integrals or SCF iterations run.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from _cpp_source_support import (
    cpp_function_definition_signature,
    cpp_record_definition,
)
from _eigen_handle_test_support import empty_eigen_owner_units

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]


def between(source: str, start: str, end: str) -> str:
    return source[source.index(start) : source.index(end, source.index(start))]


@pytest.fixture(scope="module")
def capacity_probe(
    tmp_path_factory: pytest.TempPathFactory, native_cxx: NativeCxx
) -> Path:
    compiler, cache = native_cxx.compiler, native_cxx.cache
    directory = tmp_path_factory.mktemp("correlated-reference-capacity")
    (directory / "cuda_runtime_api.h").write_text(
        "#pragma once\nusing cudaStream_t=void*; using cudaGraph_t=void*; "
        "using cudaGraphExec_t=void*; using cudaError_t=int; constexpr int cudaSuccess=0;\n"
        "constexpr cudaError_t cudaErrorMemoryAllocation=2, cudaErrorInvalidDevice=101;\n"
        "cudaError_t cudaGetDevice(int*);\n"
        "cudaError_t cudaSetDevice(int);\n"
        "cudaError_t cudaGetLastError();\n"
        "const char* cudaGetErrorString(cudaError_t);\n"
    )
    (directory / "cuda_runtime.h").write_text(
        '#pragma once\n#include "cuda_runtime_api.h"\n'
        "struct dim3 { unsigned x=1,y=1,z=1; };\n"
    )
    (directory / "cublas_v2.h").write_text(
        "#pragma once\nusing cublasHandle_t=void*;\nusing cublasStatus_t=int;\n"
    )
    eigen_units = empty_eigen_owner_units(directory)
    from _direct_schedule_test_support import write_direct_policy_headers

    write_direct_policy_headers(directory)
    driver = (ROOT / "src/scf/cuda_rhf.cpp").read_text()
    reference = (ROOT / "src/scf/cuda/reference_export.cuh").read_text()
    diis = (ROOT / "src/scf/cuda/scf_diis_kernels.cu").read_text()
    # The bucket admission calls these host-only selectors owned by the CUDA TU.
    selectors = between(
        diis,
        "bool ordered_incremental_diis_gram_requested()",
        "cudaError_t launch_diis_pending_gram(",
    )
    screening = (ROOT / "src/scf/cuda/direct_coulomb.cpp").read_text()
    selectors += between(
        screening,
        "bool direct_fp32_block_screening_requested()",
        "void configure_direct_block_screening(",
    )
    diis_policy = between(
        driver,
        "  const std::size_t diis_history = std::max<std::size_t>(1, options.diis_history);",
        "  if (diis_history > 64)",
    )
    capacity = between(reference, "inline std::size_t check_capacity(", "/** Stage")
    peak = between(
        driver,
        "    resources.reference_peak_bytes_ = reference_detail::check_capacity(\n"
        "        std::max(retained_reference_peak,",
        "    if (resources.reference_eri_ != nullptr)",
    )
    snapshot = between(
        driver,
        "      plan.reference_admitted_plan_host_bytes =",
        "      // Download has synchronized",
    )
    # Exercise every declared numeric vector, including capacity retained at size zero.
    topology = cpp_record_definition(
        (ROOT / "src/scf/cuda/topology.hpp").read_text(), "HostBatch"
    )
    bucket_header = (ROOT / "src/scf/cuda/rhf_bucket_internal.hpp").read_text()
    owner = cpp_record_definition(bucket_header, "CudaRhfBucketPlan")
    # Derive the fake driver's complete ABI from its production definition.
    # The included header checks the ABI and owns any optional-argument defaults.
    driver_signature = cpp_function_definition_signature(
        driver, "execute_hf_cuda_bucket_driver"
    )
    fields = re.findall(r"std::vector<[^>]+> (\w+);", topology)
    fields.remove("ecp_systems")
    plan_fields = re.findall(r"std::vector<[^>]+> (\w+);", owner)
    fill = (
        "\n".join(f"  charge(p.topology.{name});" for name in fields)
        + "\n"
        + "\n".join(f"  charge(p.{name});" for name in plan_fields)
    )
    source = directory / "probe.cpp"
    source.write_text(
        PREFIX
        + "namespace generativeqc::scf::cuda_execution {\n"
        + selectors
        + "}\n"
        + "namespace generativeqc::scf::reference_detail {\n"
        + capacity
        + "}\n"
        + DRIVER.replace("@DRIVER_SIGNATURE@", driver_signature)
        .replace("@PEAK@", peak)
        .replace("@SNAPSHOT@", snapshot)
        .replace("@DIIS_POLICY@", diis_policy)
        + MAIN.replace("@FILL@", fill)
    )
    objects = []
    for unit in (
        source,
        ROOT / "src/scf/cuda/rhf_bucket.cpp",
        ROOT / "src/scf/cuda/topology.cpp",
        ROOT / "src/scf/cuda/arena.cpp",
        ROOT / "src/molecule/basis.cpp",
        *eigen_units,
    ):
        target = directory / (unit.stem + ".o")
        result = subprocess.run(
            [
                cache,
                compiler,
                "-std=c++20",
                "-O0",
                "-ffunction-sections",
                "-fdata-sections",
                "-I" + str(directory),
                "-I" + str(ROOT / "src"),
                "-I" + str(ROOT / "include"),
                "-c",
                str(unit),
                "-o",
                str(target),
            ],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        objects.append(str(target))
    executable = directory / "probe"
    dead_sections = (
        "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    )
    result = subprocess.run(
        [compiler, *objects, dead_sections, "-o", str(executable)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return executable


@pytest.mark.parametrize("reducer", [None, "cooperative", "ordered"])
@pytest.mark.parametrize(
    "mode",
    ["accounting", "warm", "short", "scientific", "growth", "freeze", "overflow"],
)
def test_reference_plan_capacity(
    capacity_probe: Path,
    mode: str,
    reducer: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if reducer is None:
        monkeypatch.delenv("GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM", raising=False)
        monkeypatch.delenv(
            "GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM_REDUCTION", raising=False
        )
    else:
        monkeypatch.setenv("GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM", "1")
        monkeypatch.setenv("GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM_REDUCTION", reducer)
    result = subprocess.run(
        [str(capacity_probe), mode],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_diis_mode_and_history_recreate_capacity_owner(capacity_probe: Path) -> None:
    subprocess.run(
        [str(capacity_probe), "diis"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_profile_resource_preflight_is_device_and_file_inert(
    capacity_probe: Path,
) -> None:
    subprocess.run(
        [str(capacity_probe), "profile-resource"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_non_cuda_query_has_matching_noexcept_stub() -> None:
    source = (ROOT / "src/scf/rhf.cpp").read_text()
    assert (
        "std::size_t hf_cuda_retained_numeric_bytes(const CudaRhfBucketPlan*) noexcept { return 0; }"
        in source
    )


PREFIX = r"""
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include "molecule/basis.hpp"
#include "posthf/capacity.hpp"
#include "runtime/cuda_stack_lease.hpp"
#include "runtime/resource_usage.hpp"
#include "scf/cuda/reference_eri_policy.hpp"
#include "scf/cuda/rhf_bucket_internal.hpp"
#include "scf/cuda/rhf_policy.hpp"
#include "scf/rhf_block_convergence_policy.hpp"
using namespace generativeqc;
void require(bool good,const char* message) { if(!good) throw std::runtime_error(message); }
int created=0, destroyed=0;
namespace generativeqc::runtime {
CudaStackLease::~CudaStackLease() noexcept = default;
}
namespace generativeqc::scf::cuda_execution {
CudaResources::~CudaResources() { if(arena_) ++destroyed; }
RhfIterationGraphs::~RhfIterationGraphs() = default;
}
namespace generativeqc::scf::cuda_policy {
SmallHfProfitabilityPolicy resolve_small_hf_profitability(
    const runtime::CudaTargetInfo&, const SmallHfWorkload&, SmallHfProfitabilityProfile) noexcept {
  std::terminate();
}
bool reuse_converged_fock_requested() noexcept { return false; }
bool graph_native_eigensolver_override_requested() noexcept { return false; }
bool bounded_direct_streaming_override_requested() noexcept { return false; }
bool bounded_fock_class_timing_requested() noexcept { return false; }
bool bounded_direct_fock_only_diagnostic_requested() noexcept { return false; }
std::optional<std::uint64_t> bounded_direct_primary_streaming_fock_mask_requested() noexcept { return {}; }
unsigned one_electron_value_mapping_requested() noexcept { return 0; }
// This capacity-only driver never executes a convergence kernel.
bool resolve_rhf_block_convergence(RhfBlockConvergenceRequest,bool,bool,bool,bool,bool) noexcept {
  return false;
}
MixedPrecisionFockPolicy resolve_mixed_precision_fock_policy(
    std::optional<generativeqc_precision_mode>,double,double,double) noexcept { return {}; }
DirectTileValidationPolicy resolve_direct_tile_validation_policy() noexcept {
  std::terminate();
}
}
namespace generativeqc::scf {
generativeqc_status query_hf_cuda_target(int, runtime::CudaTargetInfo& target,
                                       cuda_policy::HfMatrixProfileAdmission* profile) {
  if (profile) *profile = {};
  target = {}; return GENERATIVEQC_STATUS_SUCCESS;
}
using namespace cuda_execution;
using namespace cuda_policy;
FockBuildSpec make_hf_fock_spec(FockSpin spin,FockApproximation) {
  FockBuildSpec spec; spec.spin=spin; return spec;
}
ResolvedFockBuild resolve_fock_build(FockBuildSpec spec,FockBackend backend,double tolerance,double) {
  ResolvedFockBuild result; result.spec=spec; result.backend=backend;
  result.screening_tolerance=tolerance; return result;
}
void require_exact_direct_strategy(const ResolvedFockBuild&,FockSpin,FockBackend) {}
}
"""

DRIVER = r"""
namespace generativeqc::scf {
@DRIVER_SIGNATURE@ {
  const bool first_setup=!plan.initialized;
  const auto block_convergence_request=cuda_policy::RhfBlockConvergenceRequest::Off;
  const bool requested_mixed_precision_fock=false, requested_incremental_direct_jk=false;
  const bool requested_quartet_direct=false;
@DIIS_POLICY@
  // Preserve the real driver's exact-option invariant after lifecycle admission.
  require(first_setup || same_hf_bucket_options(plan.options,options),"stale driver budget");
  require(first_setup || compatible_hf_bucket_options(plan,host,options),"unsafe driver reuse");
  const auto retained_reference_peak=first_setup?0:hf_cuda_reference_reuse_capacity(plan,host);
  if(first_setup) {
    ++created; plan.options=options; plan.topology=host;
    plan.incremental_diis_gram=requested_incremental_diis_gram;
    plan.ordered_diis_gram=requested_ordered_diis_gram;
    plan.topology.positions.clear(); plan.topology.warm_mask.clear(); plan.topology.warm_density.clear();
    plan.resources.device_id_=device_id; plan.resources.arena_=&plan; plan.layout.bytes=2456;
    plan.unrestricted=unrestricted; plan.shell_class_profiling=shell_class_profiling;
    plan.inactive_eigensolver_profiling=inactive_eigensolver_profiling;
  }
  auto& resources=plan.resources;
  const auto required=reference_detail::base_capacity(
      plan.layout.bytes,host,host.nbf*host.nbf,0,options.reference_memory_budget_bytes);
  if(first_setup) {
    resources.reference_eri_bytes_=reference_eri_cache_bytes(
        host.nbf*host.nbf*host.nbf*host.nbf,0,options.compute_forces,required,
        options.reference_memory_budget_bytes);
    if(resources.reference_eri_bytes_) resources.reference_eri_=reinterpret_cast<double*>(&plan);
  }
@PEAK@
  plan.initialized=true;
@SNAPSHOT@
  RhfBucketItem result; result.status=GENERATIVEQC_STATUS_SUCCESS; result.scf.converged=true;
  auto reference=std::make_shared<PhysicalReference>();
  reference->numeric_capacity_bytes=resources.reference_peak_bytes_;
  result.scf.reference=std::move(reference);
  return {result};
}
}
"""

MAIN = r"""
using namespace generativeqc::scf;
using namespace generativeqc::scf::cuda_execution;
struct Owner {
  CudaRhfBucketPlan* p=nullptr;
  ~Owner() { destroy_rhf_cuda_bucket_plan(p); }
};
core::System h2() {
  core::System s; s.atoms={{1,{0.,0.,0.}},{1,{0.,0.,1.4}}};
  s.shells={{0,0,{{1.,1.}}},{1,0,{{1.,1.}}}}; s.electron_count=2; return s;
}
ScfOptions options() {
  ScfOptions o; o.compute_forces=false; o.export_physical_reference=true;
  o.reference_memory_budget_bytes=256ULL<<20; return o;
}
RhfBucketItem run(Owner& owner,const ScfOptions& o,bool warm=false) {
  const auto system=h2(); std::vector<double> density(4,0.5);
  auto rows=run_rhf_cuda_bucket_cached(&owner.p,{system},o,{warm?&density:nullptr},0);
  require(rows.size()==1 && rows[0].scf.converged,"host execution failed");
  require(rows[0].scf.reference->numeric_capacity_bytes<=o.reference_memory_budget_bytes,
          "reported capacity exceeded accepted budget");
  return rows[0];
}
void accounting() {
  CudaRhfBucketPlan p;
  require(hf_cuda_retained_numeric_bytes(nullptr)==0 && hf_cuda_retained_numeric_bytes(&p)==0,
          "empty plan accounting");
  p.resources.arena_=&p; p.layout.bytes=4096;
  p.resources.solver_workspace_=&p; p.resources.solver_workspace_bytes_=256;
  p.resources.reference_eri_=reinterpret_cast<double*>(&p); p.resources.reference_eri_bytes_=128;
  p.resources.reference_fock_correction_=reinterpret_cast<double*>(&p);
  p.resources.reference_fock_correction_bytes_=512;
  p.resources.direct_tile_validation_=reinterpret_cast<DirectTileValidationRecord*>(&p);
  p.resources.solver_host_workspace_=&p; p.resources.solver_host_workspace_bytes_=1024;
  p.resources.provider_retained_bytes_=2048;
  const auto device=4096+256+128+512+sizeof(DirectTileValidationRecord);
  require(hf_cuda_owned_device_bytes(&p)==device,"device-only accounting changed");
  std::size_t expected=device+1024+2048;
  auto charge=[&](auto& v) { v.reserve(3); expected+=v.capacity()*sizeof(typename std::decay_t<decltype(v)>::value_type); };
@FILL@
  p.last_ppps_queue_profile.emplace(); charge(p.last_ppps_queue_profile->ket_count_histogram);
  p.last_inactive_eigensolver_profile.emplace(); charge(*p.last_inactive_eigensolver_profile);
  p.topology.ecp_systems.resize(1); auto& ecp=p.topology.ecp_systems[0];
  charge(ecp.atoms); charge(ecp.ecp_terms); ecp.shells.resize(1); charge(ecp.shells[0].primitives);
  require(hf_cuda_retained_numeric_bytes(&p)==expected,"omitted retained host/provider capacity");
  p.resources.provider_initialization_.mode=ProviderInitializationMode::explicit_qualified;
  p.resources.provider_initialization_.allowance_bytes=4096;
  require(hf_cuda_retained_numeric_bytes(&p)==expected+2048,"selected provider reservation omitted or doubled");
  p.resources.provider_retained_bytes_=0;
  require(hf_cuda_retained_numeric_bytes(&p)==expected+2048,"zero observed delta released selected capacity");
  p.resources.provider_initialization_={};
  p.resources.provider_retained_bytes_=2048;
  auto first=options(), second=first;
  require(same_hf_bucket_execution_options(first,second),"legacy execution identity changed");
  first.reference_provider_initialization=ProviderInitializationRequest{
      ProviderInitializationMode::explicit_qualified,128,{}};
  require(!same_hf_bucket_execution_options(first,second),"changed provider request reused legacy handles");
  second=first;second.reference_provider_initialization->allowance_bytes=129;
  require(!same_hf_bucket_execution_options(first,second),"changed allowance reused old handles");
  require(hf_cuda_owned_device_bytes(&p)==device,"host bytes polluted device diagnostic");
  p.resources.solver_host_workspace_=nullptr;
  require(hf_cuda_retained_numeric_bytes(&p)==expected-1024,"unallocated host workspace charged");
  p.resources.reference_fock_correction_=nullptr;
  require(hf_cuda_owned_device_bytes(&p)==device-512,"unallocated correction plane charged");
}
void warm() {
  Owner owner; auto cold_options=options(); auto cold=run(owner,cold_options);
  const auto count=created; const auto peak=cold.scf.reference->numeric_capacity_bytes;
  auto warm_options=cold_options; warm_options.reference_memory_budget_bytes-=80;
  require(run(owner,warm_options,true).execution_plan_reused,"first warm lost plan");
  require(created==count && owner.p->resources.reference_peak_bytes_==peak,"warm over-reservation");
  clear_rhf_cuda_bucket_warm_starts(owner.p);
  require(run(owner,cold_options).execution_plan_reused,"clear budget transition lost plan");
  set_rhf_cuda_bucket_warm_start_updates(owner.p,false);
  require(run(owner,cold_options,true).execution_plan_reused,"freeze budget transition lost plan");
  auto exact=cold_options; exact.reference_memory_budget_bytes=peak;
  require(run(owner,exact,true).execution_plan_reused,"exact complete peak not reusable");
}
void short_budget() {
  Owner owner; auto o=options(); auto cold=run(owner,o);
  const auto peak=cold.scf.reference->numeric_capacity_bytes;
  const auto eri=owner.p->resources.reference_eri_bytes_; require(eri>0,"test needs optional ERIs");
  const auto before=created; o.reference_memory_budget_bytes=peak-1;
  require(!run(owner,o,true).execution_plan_reused,"one-byte-short cache was reused");
  require(created==before+1 && owner.p->resources.reference_eri_==nullptr,"bounded fallback not rebuilt");
  require(owner.p->resources.reference_peak_bytes_==peak-eri,"fallback capacity changed");
  o.reference_memory_budget_bytes=peak-eri;
  require(run(owner,o,true).execution_plan_reused,"exact nonresident bound lost plan");
  o.reference_memory_budget_bytes-=1; bool refused=false;
  try { (void)run(owner,o); } catch(const std::length_error&) { refused=true; }
  require(refused,"one byte below mandatory reference admitted");
}
void scientific() {
  for(int field=0;field!=12;++field) {
    Owner owner; auto o=options(); run(owner,o); auto changed=o;
    switch(field) {
      case 0: changed.energy_tolerance*=2; break;
      case 1: changed.density_tolerance*=2; break;
      case 2: changed.screening_tolerance*=2; break;
      case 3: ++changed.diis_history; break;
      case 4: ++changed.max_iterations; break;
      case 5: changed.compute_forces=true; break;
      case 6: changed.precision_mode=GENERATIVEQC_PRECISION_FP64; break;
      case 7: changed.incremental_direct_jk=true; break;
      case 8: ++changed.incremental_direct_jk_rebuild_interval; break;
      case 9: changed.incremental_direct_jk_density_rms_threshold=1e-3; break;
      case 10:
        changed.resolved_fock_build=owner.p->options.resolved_fock_build;
        changed.resolved_fock_build->spec.exchange.coefficient=-0.25; break;
      case 11: changed.reference_iteration_screening_tolerance=0; break;
    }
    require(!run(owner,changed).execution_plan_reused,"scientific option mismatch reused plan");
  }
}
void diis_lifecycle() {
  Owner owner; auto o=options();
  bool previous_incremental=false, previous_ordered=false;
  int previous_history=-1;
  for(int history : {0,1,2,64,2,1,0}) {
    o.diis_history=history;
    for(int mode : {0,1,2,1,0}) {
      setenv("GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM",mode?"1":"0",1);
      setenv("GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM_REDUCTION",mode==2?"ordered":"cooperative",1);
      const bool incremental=history>=2 && mode!=0, ordered=incremental && mode==2;
      const bool reused=previous_history==history && previous_incremental==incremental && previous_ordered==ordered;
      const auto before_created=created, before_destroyed=destroyed;
      const bool had_owner=owner.p!=nullptr;
      require(run(owner,o).execution_plan_reused==reused,"DIIS mode/history recreation mismatch");
      require(created==before_created+!reused,"DIIS owner creation mismatch");
      require(destroyed==before_destroyed+(had_owner && !reused),"DIIS owner destruction mismatch");
      require(owner.p->incremental_diis_gram==incremental && owner.p->ordered_diis_gram==ordered,
              "DIIS mode not retained by owner");
      require(run(owner,o,true).execution_plan_reused,"unchanged DIIS plan not reused");
      require(created==before_created+!reused,"unchanged DIIS plan recreated");
      previous_history=history; previous_incremental=incremental; previous_ordered=ordered;
    }
  }
}
void growth() {
  Owner owner; auto o=options(); run(owner,o);
  HostBatch candidate; require(pack_host_batch({h2()},{nullptr},candidate,false,true,false),"packing");
  const auto old=owner.p->resources.reference_peak_bytes_;
  const auto initial=hf_cuda_reference_reuse_capacity(*owner.p,candidate);
  require(initial==old,"unchanged host grew admission");
  owner.p->resident_warm_density.reserve(20);
  const auto delta=runtime::vector_bytes(owner.p->resident_warm_density);
  require(hf_cuda_reference_reuse_capacity(*owner.p,candidate)==old+delta,"host growth not charged");
  clear_rhf_cuda_bucket_warm_starts(owner.p);
  require(hf_cuda_reference_reuse_capacity(*owner.p,candidate)==old+delta,"clear freed capacity on paper");
  auto exact=o; exact.reference_memory_budget_bytes=old+delta;
  require(run(owner,exact).execution_plan_reused,"grown host exact bound lost plan");
  require(owner.p->resources.reference_peak_bytes_==old+delta,"driver erased extra admission");
  require(hf_cuda_reference_reuse_capacity(*owner.p,candidate)==old+delta,"host growth double charged");
  candidate.warm_density.reserve(40); const auto extra=host_batch_numeric_bytes(candidate)-owner.p->reference_admitted_candidate_host_bytes;
  require(hf_cuda_reference_reuse_capacity(*owner.p,candidate)==old+delta+4*extra,"candidate growth not charged");
  const auto original_options=owner.p->options; auto lower=original_options;
  lower.reference_memory_budget_bytes=old+delta-1;
  require(!compatible_hf_bucket_options(*owner.p,owner.p->topology,lower),"retained growth ignored");
  require(!run(owner,lower).execution_plan_reused,"host growth budget did not rebuild");
}
void freeze() {
  Owner owner; auto o=options(); run(owner,o);
  owner.p->resident_warm_positions.assign(6,1.0);
  owner.p->resident_warm_density.assign(4,0.5);
  owner.p->resident_previous_energy.assign(1,-1.0);
  set_rhf_cuda_bucket_warm_start_updates(owner.p,false);
  const auto bytes=hf_cuda_retained_numeric_bytes(owner.p);
  const auto peak=hf_cuda_reference_reuse_capacity(*owner.p,owner.p->topology);
  require(owner.p->frozen_warm_density.size()==4,"freeze did not acquire host payload");
  auto exact=o; exact.reference_memory_budget_bytes=peak;
  require(run(owner,exact,true).execution_plan_reused,"frozen host exact admission lost plan");
  clear_rhf_cuda_bucket_warm_starts(owner.p);
  set_rhf_cuda_bucket_warm_start_updates(owner.p,true);
  require(hf_cuda_retained_numeric_bytes(owner.p)==bytes,"clear/thaw forgot retained capacity");
  require(run(owner,exact).execution_plan_reused,"cleared host exact admission lost plan");
}
void overflow() {
  Owner owner; auto o=options(); run(owner,o);
  owner.p->resources.provider_retained_bytes_=std::numeric_limits<std::size_t>::max();
  require(hf_cuda_retained_numeric_bytes(owner.p)==std::numeric_limits<std::size_t>::max(),"query did not saturate");
  o.reference_memory_budget_bytes=std::numeric_limits<std::size_t>::max();
  require(!compatible_hf_bucket_options(*owner.p,owner.p->topology,o),"saturated capacity admitted");
}
int main(int argc,char** argv) {
  try {
    require(argc==2,"test mode"); const std::string mode=argv[1];
    if (mode=="profile-resource") {
      // The policy/device stand-ins terminate if queried. Neither ABI may
      // read this path or advertise a native-only bound for an opt-in route.
      setenv("GENERATIVEQC_HF_MATRIX_PROFILE","/not-a-profile",1);
      std::size_t arena=17, plan=19;
      const std::uint8_t angular[]{0,0}; const std::size_t primitives[]{3,3};
      require(!small_hf_cuda_resource_layout(2,2,2,2,6,8,1,arena,plan),"v1 admitted profile");
      require(!small_hf_cuda_resource_layout_v2(2,2,2,angular,primitives,2,8,1,
          GENERATIVEQC_PRECISION_FP64,1e-10,1e-12,arena,plan),"v2 admitted profile");
      require(arena==17 && plan==19,"refusal published a capacity");
      return 0;
    }
    if(mode=="accounting") accounting(); else if(mode=="warm") warm();
    else if(mode=="short") short_budget(); else if(mode=="scientific") scientific();
    else if(mode=="growth") growth(); else if(mode=="freeze") freeze();
    else if(mode=="overflow") overflow(); else if(mode=="diis") diis_lifecycle(); else return 2;
    std::cout<<mode<<" passed\n"; return 0;
  } catch(const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
}
"""
