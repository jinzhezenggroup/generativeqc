"""Host-execute the shared preparation gate without allocating molecular tensors."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

PREFIX = r"""
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>
#include "cc/solver.hpp"
namespace cc = generativeqc::cc;
int allocations=0, executions=0;
bool retained_response=false;
constexpr int GENERATIVEQC_BACKEND_CPU_REFERENCE=1, GENERATIVEQC_STATUS_OUT_OF_MEMORY=2, GENERATIVEQC_STATUS_NOT_IMPLEMENTED=3, GENERATIVEQC_STATUS_INVALID_ARGUMENT=4;
namespace core {
using CorrelationConvergence = generativeqc::core::CorrelationConvergence;
struct Shell { unsigned angular_momentum=0; };
struct System { bool df_supported=true; int electron_count=2; std::size_t nbf=2;
  std::vector<Shell> shells{{3}}; };
}
namespace molecule {
std::size_t ao_count(const core::System& system) { return system.nbf; }
}
namespace runtime {
struct ExecutionContext {
  bool cuda=false;
  int backend() const { return cuda ? 3 : GENERATIVEQC_BACKEND_CPU_REFERENCE; }
  bool cuda_requested() const { return cuda; }
  int device_id() const { return 0; }
};
}
struct generativeqc_method_descriptor { std::size_t budget=100; bool valid=true; unsigned ccsd_frozen_core=0; };
struct MethodError : std::runtime_error {
  MethodError(int,const std::string& msg) : std::runtime_error(msg) {}
};
struct Reference { std::size_t reference_memory_budget_bytes=100; int diis_history=8; double screening_tolerance=0; };
namespace scf {
struct CudaRhfBucketPlan {};
namespace cuda_execution {
struct CudaDfSourcePolicy {};
bool resolve_cuda_df_source_policy(CudaDfSourcePolicy&,std::string&) { return true; }
bool cuda_df_value_domain(const core::System& orbital,const core::System& system,
                          const CudaDfSourcePolicy&,std::string& detail) {
  detail="unsupported DF source basis";
  return orbital.df_supported && system.df_supported;
}
}
enum class FockSpin { Restricted };
enum class FockBackend { Cpu, Cuda };
// Match the real derivative default so value-only admission is tested.
struct FockBuildSpec { unsigned derivative_order=1; };
FockBuildSpec make_hf_fock_spec(FockSpin) { return {}; }
int resolve_fock_build(FockBuildSpec spec,FockBackend,double) {
  if (spec.derivative_order != 0) throw std::runtime_error("unused derivative source");
  return 0;
}
struct PreparedFockPlan {
  PreparedFockPlan(const core::System&,std::nullptr_t,int,int=-1) { ++allocations; }
};
}
namespace posthf {
std::size_t source_capacity(const core::System&) { return 0; }
std::size_t rhf_reference_capacity(const core::System&,int,bool) { return 80; }
std::size_t checked_add(std::size_t a,std::size_t b) { return a+b; }
}
struct Diagnostic { std::size_t numeric_capacity_bytes=80; };
struct RccsdNativeState {
  bool cached;
  std::size_t external_reservation_bytes=0;
  Diagnostic diagnostic{};
};
void validate_descriptor(const generativeqc_method_descriptor& d,const runtime::ExecutionContext&) {
  if (!d.valid) throw std::invalid_argument("invalid descriptor");
}
std::size_t correlation_budget(const generativeqc_method_descriptor& d) { return d.budget; }
using SolverOptions = generativeqc::cc::SolverOptions;
SolverOptions cc_options(const generativeqc_method_descriptor&,std::size_t,
                         core::CorrelationConvergence convergence) {
  SolverOptions result; result.convergence=convergence; return result;
}
std::size_t admitted_q_batch=0;
bool admitted_derived_denominators=false, admitted_mixed=false;
double admitted_switch=0;
bool admitted_df_mp2_mode=false, admitted_df_reference=false;
scf::CudaRhfBucketPlan** admitted_reference_plan=nullptr;
double admitted_reference_scale=0, admitted_solver_scale=0;
Reference reference_options(const generativeqc_method_descriptor&,std::size_t,
                            core::CorrelationConvergence convergence) {
  admitted_reference_scale=convergence.scale; return {};
}
RccsdNativeState execute_rccsd_prepared(runtime::ExecutionContext&,const core::System&,
                                      Reference,SolverOptions options,std::size_t,scf::PreparedFockPlan* p,
                                      const std::vector<double>*, bool*,
                                      std::unique_ptr<scf::PreparedFockPlan>*, const core::System*,
                                      bool retain_df_response,
                                      const scf::cuda_execution::CudaDfSourcePolicy*,
                                      scf::CudaRhfBucketPlan** reference_plan, bool df_mp2_mode, bool df_reference,
                                      const core::System* = nullptr, std::size_t = 0) {
  admitted_solver_scale=options.convergence.scale;
  admitted_q_batch=options.df_auxiliary_batch_limit;
  admitted_derived_denominators=options.derived_denominators;
  admitted_mixed=options.df_mixed_precision;
  admitted_switch=options.df_mixed_precision_switch_residual;
  admitted_reference_plan=reference_plan;
  admitted_df_mp2_mode=df_mp2_mode;
  admitted_df_reference=df_reference;
  ++executions;
  retained_response=retain_df_response;
  return {p != nullptr,0,{80}};
}
"""

MAIN = r"""
int main(int argc,char** argv) {
  if (argc != 2) return 1;
  const int mode=std::atoi(argv[1]);
  runtime::ExecutionContext execution;
  core::System system;
  generativeqc_method_descriptor descriptor;
  std::unique_ptr<scf::PreparedFockPlan> cache;
  if (mode == 11) {
    struct Shape { int electrons; std::size_t nbf; bool automatic; };
    const Shape shapes[]{{16,136,false},{18,136,false},{18,137,true}};
    core::System auxiliary;
    for (const auto shape : shapes)
    for (bool cuda : {false,true})
    for (bool with_auxiliary : {false,true})
    for (std::optional<bool> requested :
         {std::optional<bool>{},std::optional<bool>{false},std::optional<bool>{true}})
    for (double switch_residual : {100.0 * 1e-9,1e-4})
    for (bool mp2_mode : {false,true})
    for (bool fitted : {false,true})
    for (double scale : {0.,.25,1.}) {
      if (fitted && (!cuda || !with_auxiliary)) continue;
      if (with_auxiliary && !cuda) continue;
      execution.cuda=cuda;
      system.electron_count=shape.electrons;
      system.nbf=shape.nbf;
      (void)run_rccsd_native_state(
          execution,system,descriptor,nullptr,nullptr,nullptr,0,
          with_auxiliary ? &auxiliary : nullptr,false,{},nullptr,8,true,false,
          requested,switch_residual,mp2_mode,fitted,core::CorrelationConvergence{scale});
      const bool expected=cuda && with_auxiliary && requested.value_or(shape.automatic);
      if (admitted_mixed!=expected || admitted_switch!=switch_residual ||
          admitted_df_mp2_mode!=mp2_mode || admitted_df_reference!=fitted || allocations ||
          admitted_reference_scale!=scale || admitted_solver_scale!=scale)
        return 16;
    }
    return 0;
  }
  if (mode == 0) descriptor.budget=79;
  if (mode == 1) descriptor.valid=false;
  if (mode == 2) execution.cuda=true;
  if (mode == 13) {
    execution.cuda=true;
    system.shells={{4}};
    try {
      (void)run_rccsd_native_state(execution,system,descriptor,&cache,nullptr,nullptr,0,nullptr,false,{},nullptr);
      return 19;
    } catch (const MethodError& error) {
      return executions || allocations || cache ||
          std::string(error.what()).find("full-DF reference") == std::string::npos ? 20 : 0;
    }
  }
  if (mode == 12) {
    execution.cuda=true;
    core::System auxiliary; auxiliary.shells={{5}};
    try {
      (void)run_rccsd_native_state(execution,system,descriptor,&cache,nullptr,nullptr,0,&auxiliary,false,{},nullptr);
      return 17;
    } catch (const MethodError& error) {
      return executions || allocations ||
          std::string(error.what()).find("beyond g") == std::string::npos ? 18 : 0;
    }
  }
  if (mode == 5) {
    execution.cuda=true;
    core::System auxiliary; auxiliary.df_supported=false;
    try {
      (void)run_rccsd_native_state(execution,system,descriptor,&cache,nullptr,nullptr,0,&auxiliary,false,{},nullptr);
      return 9;
    } catch (const MethodError&) {
      return executions || allocations ? 10 : 0;
    }
  }
  if (mode == 6) {
    execution.cuda=true;
    try {
      (void)run_rccsd_native_state(execution,system,descriptor,&cache,nullptr,nullptr,0,nullptr,true,{},nullptr);
      return 11;
    } catch (const MethodError&) {
      return executions || allocations || retained_response ? 12 : 0;
    }
  }
  if (mode >= 7 && mode <= 10) {
    execution.cuda=true;
    core::System auxiliary;
    scf::CudaRhfBucketPlan resident;
    auto* reference_plan=&resident;
    // CC and correlation-only MP2 share admission, with independent response
    // retention. Exercise MP2 energy-only and response-bearing forwarding.
    const bool mp2_mode=mode >= 9, retain_response=mode != 9;
    const bool derived_denominators=mode != 8;
    const double switch_residual=1e-4;
    (void)run_rccsd_native_state(execution,system,descriptor,&cache,nullptr,nullptr,0,
                                 &auxiliary,retain_response,{},&reference_plan,3,
                                 derived_denominators,false,false,switch_residual,mp2_mode);
    if(admitted_q_batch!=3 || admitted_reference_plan!=&reference_plan ||
       reference_plan!=&resident || admitted_derived_denominators!=derived_denominators ||
       admitted_df_mp2_mode!=mp2_mode || admitted_df_reference || admitted_mixed ||
       admitted_switch!=switch_residual) return 14;
    return retained_response!=retain_response || executions != 1 || allocations || cache ? 13 : 0;
  }
  try {
    auto result=run_rccsd_native_state(execution,system,descriptor,mode==3 ? nullptr : &cache,
                                        nullptr,nullptr,0,nullptr,false,{},nullptr);
    if (mode < 2) return 2;
    if(admitted_q_batch!=8 || admitted_reference_plan || !admitted_derived_denominators ||
       admitted_df_mp2_mode || admitted_df_reference || admitted_mixed ||
       admitted_switch!=cc::SolverOptions{}.df_mixed_precision_switch_residual) return 15;
    // CUDA source preparation belongs after native RHF, inside execution.
    const bool expect_cache = mode >= 4;
    if (result.cached != expect_cache) return 3;
    if (allocations != (expect_cache ? 1 : 0) || executions != 1 || retained_response) return 4;
    if (expect_cache) {
      auto* first=cache.get();
      result=run_rccsd_native_state(execution,system,descriptor,&cache,nullptr,nullptr,0,nullptr,false,{},nullptr);
      if (!result.cached || cache.get()!=first || allocations!=1 || executions!=2) return 5;
      descriptor.budget=79;
      try { (void)run_rccsd_native_state(execution,system,descriptor,&cache,nullptr,nullptr,0,nullptr,false,{},nullptr); return 6; }
      catch (const MethodError&) {}
      if (cache.get()!=first || allocations!=1 || executions!=2) return 7;
    }
  } catch (const std::exception&) {
    if (mode >= 2 || allocations || executions || cache) return 8;
  }
}
"""


def test_rccsd_admits_before_creating_or_reusing_exact_cache(tmp_path: Path) -> None:
    compiler, cache = shutil.which("c++"), shutil.which("ccache")
    if compiler is None or cache is None:
        pytest.skip("host C++ compiler and ccache required")
    subprocess.run([cache, "--version"], check=True, capture_output=True)
    source = (ROOT / "src/methods/rccsd_method.cpp").read_text()
    start = source.index("RccsdNativeState run_rccsd_native_state(")
    end = source.index("\ngenerativeqc_status validate_rccsd_system", start)
    # Keep production defaults and option fields as selectors evolve; the
    # intercepted physical owners still prove admission happens before work.
    header = (ROOT / "src/methods/rccsd_method.hpp").read_text()
    declaration = (
        "RccsdNativeState run_rccsd_native_state("
        + header.split("RccsdNativeState run_rccsd_native_state(", 1)[1].split(");", 1)[
            0
        ]
        + ");\n"
    )
    program = PREFIX + declaration + source[start:end] + MAIN
    path, executable = tmp_path / "probe.cpp", tmp_path / "probe"
    path.write_text(program)
    compiled = subprocess.run(
        [
            cache,
            compiler,
            "-std=c++20",
            "-O0",
            "-DGENERATIVEQC_HAS_CUDA=1",
            f"-I{ROOT / 'src'}",
            "-c",
            str(path),
            "-o",
            str(path.with_suffix(".o")),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    subprocess.run(
        [compiler, str(path.with_suffix(".o")), "-o", str(executable)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    for mode in range(14):
        result = subprocess.run(
            [str(executable), str(mode)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert result.returncode == 0, (mode, result.returncode, result.stderr)
    consumer = (ROOT / "src/methods/rccsdt_method.cpp").read_text()
    assert "execution_, system_, descriptor_, &cpu_exact_plan_," in consumer
    assert "make_unique<scf::PreparedFockPlan>" not in consumer
