"""Protect matrix Lambda defaults and explicit scalar fallback selection."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _demand_declaration(header: str) -> str:
    """Keep compiled call probes on the actual scientific demand type."""
    declaration = re.search(
        r"struct\s+DFCorrelationDemand\s*\{.*?^\};",
        header,
        re.DOTALL | re.MULTILINE,
    )
    assert declaration is not None
    return declaration.group(0) + "\n"


def test_lambda_matrix_defaults_and_explicit_benchmark_selection(
    tmp_path: Path,
) -> None:
    compiler = shutil.which("c++")
    cache = shutil.which("sccache") or shutil.which("ccache")
    if not compiler or not cache:
        pytest.skip("requires host C++ and a compiler cache")
    subprocess.run([cache, "--version"], check=True, capture_output=True)
    header = (ROOT / "src/methods/df_ccsdt_force.hpp").read_text()
    triples_header = (ROOT / "src/cc/df_triples.hpp").read_text()
    assert (
        "bool parallel_gap_reduction = true, bool include_gap_response = true"
        in triples_header
    )
    declaration = (
        "DFCCSDTResult run_df_ccsdt_native("
        + header.split("DFCCSDTResult run_df_ccsdt_native(", 1)[1].split(");", 1)[0]
        + ");\n"
    )
    # Define the extracted overload itself. Maintaining a second hand-written
    # signature silently turns new trailing selectors into an unresolved call.
    definition = re.sub(r"\s*=\s*[^,)]+", "", declaration).strip().removesuffix(";")
    definition = definition.replace(
        "const generativeqc_method_descriptor&,",
        "const generativeqc_method_descriptor& descriptor,",
    )
    implementation = (ROOT / "src/methods/df_ccsdt_force.cu").read_text()
    resolution = re.findall(
        r"^\s*ccsd_batch_limit = [^;]+;", implementation, re.MULTILINE
    )
    assert len(resolution) == 1
    definition += (
        " { "
        + resolution[0]
        + " return {!qualification.ordered_iteration,forces,!qualification.ordered_response,frame_options,"
        "descriptor.ccsd_diis_history,df_auxiliary_reduction,lambda_batch_limit,"
        "ccsd_batch_limit,derived_denominators,packed_diis,parallel_gap_reduction,"
        "request_triples_gap_cotangents,descriptor.energy_tolerance,"
        "descriptor.density_tolerance,fused_triples_scalar_response,admitted_triples_w,"
        "lambda_true_residual_interval,lambda_core_reuse,!qualification.ordered_audit,!qualification.ordered_primal,"
        "reference_experiment,lambda_serial_scratch_reuse,ccsd_mixed_precision,lambda_mixed_precision,lambda_resident_krylov,ccsd_mixed_switch_residual,demand}; }\n"
    )
    endpoint = (ROOT / "benchmarks/df_ccsdt_force_endpoint.cpp").read_text()
    selectors = (
        "if (argc <"
        + endpoint.split("if (argc <", 1)[1].split("    std::ifstream input", 1)[0]
    )
    argument_bounds = re.search(r"if \(argc < (\d+) \|\| argc > (\d+)\)", selectors)
    assert argument_bounds is not None
    assert tuple(map(int, argument_bounds.groups())) == (4, 33)
    maximum_argc = int(argument_bounds.group(2))
    descriptor_controls = "\n".join(
        line
        for line in endpoint.splitlines()
        if any(
            field in line
            for field in (
                "descriptor.ccsd_diis_history =",
                "descriptor.energy_tolerance =",
                "descriptor.density_tolerance =",
            )
        )
    )
    endpoint_call = (
        "const auto result ="
        + endpoint.split("const auto result =", 1)[1].split(");", 1)[0]
        + ");"
    )
    reference_benchmark = (ROOT / "benchmarks/df_hf_preconvergence.cpp").read_text()
    # The reference probe moves its guess out of the result. Extract the actual
    # native call without requiring a const result or duplicating its selectors.
    reference_calls = re.findall(
        r"(?:const\s+)?auto\s+result\s*=\s*"
        r"generativeqc::methods::detail::run_df_ccsdt_native\([^;]+;",
        reference_benchmark,
    )
    assert len(reference_calls) == 1
    reference_call = reference_calls[0] + "\n"
    complete_probe = (ROOT / "tests/native/df_complete_force_probe.cpp").read_text()
    probe_selection = complete_probe[
        complete_probe.index(
            "    const auto* resident_selected ="
        ) : complete_probe.index("    if (forces && resident_krylov")
    ]
    source = tmp_path / "defaults.cpp"
    source.write_text(
        r"""
#include <array>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <optional>
#include "cc/solver.hpp"
#include "cc/lambda_response.hpp"
#include "cc/df_qualification.hpp"
#include "hf/rhf_frame_response.hpp"
#include "runtime/execution_precision.hpp"
namespace generativeqc {
namespace runtime { struct ExecutionContext {}; }
namespace hf { struct RHFFrameResponseOptions; }
namespace methods::detail {
"""
        + _demand_declaration(header)
        + r"""
struct DFCCSDTReferenceExperiment {};
struct DFCCSDTResult {
  bool primal, forces, lambda;
  hf::RHFFrameResponseOptions frame;
  unsigned diis_history;
  bool reduction;
  std::size_t batch_limit, ccsd_batch_limit;
  bool derived_denominators, packed_diis, parallel_gap, request_gap;
  double reference_energy_tolerance{}, reference_density_tolerance{};
  bool fused_scalar{};
  runtime::PrecisionDirective triples_w;
  std::size_t lambda_interval;
  bool core_reuse;
  bool audit_matrix;
  bool replay_matrix;
  DFCCSDTReferenceExperiment* reference_experiment;
  bool serial_scratch_reuse;
  std::optional<bool> ccsd_mixed;
  bool lambda_mixed;
  bool resident_krylov;
  double ccsd_switch;
  DFCorrelationDemand demand;
};
"""
        + declaration
        + definition
        + f"constexpr int maximum_endpoint_argc={maximum_argc};\n"
        + r"""
}}
bool selected_lifecycle = false;
generativeqc::methods::detail::DFCCSDTResult select(int argc,const char** argv) {
  generativeqc::runtime::ExecutionContext execution;
  generativeqc::core::System orbital, auxiliary;
  generativeqc_method_descriptor descriptor{};
"""
        + selectors
        + descriptor_controls
        + "\n"
        + endpoint_call
        + r"""
  selected_lifecycle = lifecycle;
  return result;
}
void check_reference_benchmark() {
  generativeqc::runtime::ExecutionContext execution;
  generativeqc::core::System orbital, correlation;
  generativeqc_method_descriptor descriptor{};
  generativeqc::methods::detail::DFCCSDTReferenceExperiment experiment;
  const std::string endpoint = "forces";
"""
        + reference_call
        + r"""
  if(result.reference_experiment != &experiment || result.replay_matrix || result.ccsd_mixed || result.lambda_mixed ||
     result.batch_limit != 8 || result.ccsd_batch_limit != 8)
    throw std::runtime_error("reference benchmark selectors or experiment pointer changed");
}
generativeqc::methods::detail::DFCCSDTResult select_probe(bool forces) {
  namespace methods=generativeqc::methods;
  generativeqc::runtime::ExecutionContext execution;
  generativeqc_method_descriptor descriptor{};
  generativeqc::hf::RHFFrameResponseOptions options;
  struct Raw {
    generativeqc::core::System system;
    const auto& orbital() const{return system;}
    const auto& auxiliary() const{return system;}
  } raw;
  const bool triples=true,packed=false,parallel_gap=true,include_gap=false,scalar_fused=false;
"""
        + probe_selection
        + r"""
  return result;
}
void check_complete_probe() {
  for(const char* cap : {static_cast<const char*>(nullptr),"0","1","3","8","16","32"})
  for(bool resident : {false,true}) for(bool forces : {false,true}) {
    if(cap)setenv("GENERATIVEQC_TEST_CCSD_Q_CAP",cap,1);
    else unsetenv("GENERATIVEQC_TEST_CCSD_Q_CAP");
    if(resident)setenv("GENERATIVEQC_TEST_LAMBDA_RESIDENT_KRYLOV","1",1);
    else unsetenv("GENERATIVEQC_TEST_LAMBDA_RESIDENT_KRYLOV");
    const auto result=select_probe(forces);
    const auto requested=cap?std::stoull(cap):8U;
    if(result.ccsd_batch_limit!=(requested?requested:32U) ||
       result.resident_krylov!=resident || result.forces!=forces ||
       !result.serial_scratch_reuse || result.ccsd_mixed != false || result.lambda_mixed)
      throw std::runtime_error("complete probe cap and residency selectors aliased");
  }
  unsetenv("GENERATIVEQC_TEST_CCSD_Q_CAP");
  unsetenv("GENERATIVEQC_TEST_LAMBDA_RESIDENT_KRYLOV");
}
bool default_frame(const generativeqc::hf::RHFFrameResponseOptions& frame) {
  return frame.orbital_screening_tolerance == 0.0 && !frame.profile_jk &&
         frame.bilinear_derivative && frame.symmetric_polarization;
}
int main() {
  check_reference_benchmark();
  check_complete_probe();
  generativeqc::cc::LambdaOptions options;
  if(options.qualification.ordered_response || !options.df_auxiliary_reduction ||
     options.gmres.true_residual_every != 1 || options.df_mixed_precision ||
     options.serial_scratch_reuse ||
     options.df_auxiliary_batch_limit != 32 || options.qualification.ordered_primal) return 1;
  options.qualification.ordered_response=true;
  if(!options.qualification.ordered_response) return 2;
  generativeqc::runtime::ExecutionContext context;
  generativeqc::core::System system;
  generativeqc_method_descriptor descriptor{};
  using generativeqc::methods::detail::run_df_ccsdt_native;
  auto ordinary=run_df_ccsdt_native(context,system,system,descriptor);
  auto explicit_matrix=run_df_ccsdt_native(context, system, system, descriptor, true, true, true, {}, 8);
  if(!ordinary.primal || !ordinary.lambda || !explicit_matrix.lambda ||
     !ordinary.derived_denominators || !explicit_matrix.derived_denominators ||
     ordinary.packed_diis || explicit_matrix.packed_diis || !ordinary.parallel_gap ||
     !explicit_matrix.parallel_gap || ordinary.request_gap || explicit_matrix.request_gap ||
     ordinary.ccsd_mixed || explicit_matrix.ccsd_mixed ||
     ordinary.lambda_mixed || explicit_matrix.lambda_mixed ||
     !ordinary.fused_scalar || !explicit_matrix.fused_scalar ||
     !ordinary.serial_scratch_reuse || !explicit_matrix.serial_scratch_reuse ||
     ordinary.ccsd_switch != generativeqc::cc::SolverOptions{}.df_mixed_precision_switch_residual ||
     explicit_matrix.ccsd_switch != generativeqc::cc::SolverOptions{}.df_mixed_precision_switch_residual ||
     ordinary.demand.mp2 || ordinary.demand.companions ||
     explicit_matrix.demand.mp2 || explicit_matrix.demand.companions) return 3;
  if(!default_frame(ordinary.frame) || !default_frame(explicit_matrix.frame) ||
     ordinary.lambda_interval != 30 || explicit_matrix.lambda_interval != 30 ||
     ordinary.batch_limit != 32 || explicit_matrix.batch_limit != 8 ||
     !ordinary.replay_matrix || ordinary.resident_krylov || explicit_matrix.resident_krylov) return 7;
  generativeqc::hf::RHFFrameResponseOptions explicit_frame;
  explicit_frame.orbital_screening_tolerance = 1e-7;
  explicit_frame.profile_jk = true;
  explicit_frame.bilinear_derivative = true;
  explicit_frame.symmetric_polarization = false;
  auto explicit_scalar=run_df_ccsdt_native(context, system, system, descriptor, true, true, true, generativeqc::cc::DFContractionQualification{.ordered_iteration = true, .ordered_response = true}, 8, 3, explicit_frame);
  if(explicit_scalar.primal || explicit_scalar.lambda ||
     explicit_scalar.frame.orbital_screening_tolerance != 1e-7 ||
     !explicit_scalar.frame.profile_jk || !explicit_scalar.frame.bilinear_derivative ||
     explicit_scalar.frame.symmetric_polarization || explicit_scalar.ccsd_batch_limit != 3 ||
     explicit_scalar.lambda_interval != 30) return 8;
  // Both direct opt-outs must survive the promoted constructor default.
  for(bool symmetric : {false,true}) {
    auto opt_out = explicit_frame;
    opt_out.bilinear_derivative = false;
    opt_out.symmetric_polarization = symmetric;
    const auto selected=run_df_ccsdt_native(context, system, system, descriptor, true, true, true, {}, 8, 3, opt_out);
    if(selected.frame.bilinear_derivative ||
       selected.frame.symmetric_polarization != symmetric) return 54;
  }
  const auto strict_lambda=run_df_ccsdt_native(context, system, system, descriptor, true, true, true, {}, 8, 8, {}, true, false, true, false, false, {}, 1);
  if(strict_lambda.lambda_interval != 1) return 44;
  const auto resident_lambda=run_df_ccsdt_native(context, system, system, descriptor, true, true, true, {}, 8, 8, {}, true, false, true, false, false, {}, 30, true, nullptr, false, false, false, true);
  if(!resident_lambda.resident_krylov || resident_lambda.serial_scratch_reuse) return 51;
  const char* missing[]{"endpoint","input","output","1"};
  const char* matrix[]{"endpoint","input","output","1","1","1","1"};
  const char* scalar[]{"endpoint","input","output","1","1","1","0"};
  const char* invalid[]{"endpoint","input","output","1","1","1","x"};
  const auto defaults = select(4,missing);
  if(std::array<bool,3>{defaults.primal,defaults.forces,defaults.lambda} !=
     std::array<bool,3>{true,true,true}) return 4;
  if(!default_frame(defaults.frame) || defaults.diis_history != 6 ||
     defaults.batch_limit != 32 || defaults.ccsd_batch_limit != 32 || !defaults.reduction ||
     !defaults.derived_denominators || !defaults.parallel_gap || defaults.request_gap ||
     defaults.lambda_interval != 30 || defaults.ccsd_mixed || defaults.lambda_mixed) return 9;
  if(!select(7,matrix).lambda || select(7,scalar).lambda) return 5;
  try { (void)select(7,invalid);return 6; }
  catch(const std::invalid_argument&) {}
  for(const char* schedule : {"auto","0","1","2"}) {
    const char* selected[]{"endpoint","input","output","1","1","1","1","8",
                           "6","3","1e-7","1",schedule};
    const auto frame = select(13,selected).frame;
    if(frame.orbital_screening_tolerance != 1e-7 || !frame.profile_jk ||
       frame.bilinear_derivative != (std::string(schedule) == "auto" || schedule[0] == '1') ||
       frame.symmetric_polarization != (std::string(schedule) == "auto" || schedule[0] == '2')) return 10;
  }
  for(const char* token : {"", "x", "3", "-1", "+1", "AUTO", "auto0", "1.0"}) {
    const char* invalid_frame[]{"endpoint","input","output","1","1","1","1","8",
                                "6","8","0","0",token};
    try { (void)select(13,invalid_frame);return 11; }
    catch(const std::invalid_argument&) {}
  }
  // Every historical master DIIS choice retains its exact argument position.
  for(unsigned history = 0; history <= 20; ++history) {
    if(history == 1) continue;
    const auto token = std::to_string(history);
    const char* selected[]{"endpoint","input","output","0","0","0","0","3",
                           token.c_str()};
    const auto old = select(9,selected);
    if(old.diis_history != history || !default_frame(old.frame) || old.reduction ||
       old.primal || old.forces || old.lambda || old.batch_limit != 3 || old.ccsd_batch_limit != 32 || !old.derived_denominators) return 12;
  }
  // No numeric guessing: even an integer zero in argv[8] always means DIIS zero.
  // Fractional/scientific legacy screening tokens must not partially parse.
  for(const char* token : {"1","21","-2","0.0","0e-12","2e-12","2.0","6junk",""}) {
    const char* bad[]{"endpoint","input","output","1","1","1","1","8",token};
    try { (void)select(9,bad);return 13; }
    catch(const std::invalid_argument&) {}
  }
  const char* partial[]{"endpoint","input","output","1","1","1","1","8",
                        "4","3","1e-7","0"};
  for(int argc = 8; argc <= 12; ++argc) {
    const auto selected = select(argc,partial);
    if(selected.diis_history != (argc > 8 ? 4U : 6U) ||
       selected.ccsd_batch_limit != (argc > 9 ? 3U : 32U) ||
       selected.frame.orbital_screening_tolerance != (argc > 10 ? 1e-7 : 0.0) ||
       selected.frame.profile_jk || !selected.frame.symmetric_polarization ||
       !selected.frame.bilinear_derivative || !selected.derived_denominators) return 14;
  }
  for(int index : {3,4,5,6,11,12}) {
    const char* bad[]{"endpoint","input","output","1","1","1","1","8",
                      "6","8","0","0","2"};
    bad[index] = "x";
    try { (void)select(13,bad);return 15; }
    catch(const std::invalid_argument&) {}
  }
  for(const char* forces : {"0","1"}) {
    for(const char* batch : {"0","1","3","8","16","32"}) {
      const char* selected[]{"endpoint","input","output","1","1",forces,"1","8","6",batch};
      const auto actual = select(10,selected);
      const auto requested = std::stoull(batch);
      const auto expected = requested ? requested : 32U;
      if(actual.ccsd_batch_limit != expected || !default_frame(actual.frame) ||
         actual.diis_history != 6) return 17;
    }
  }
  const auto energy_default=run_df_ccsdt_native(context,system,system,descriptor,false);
  const auto force_default=run_df_ccsdt_native(context,system,system,descriptor);
  if(energy_default.ccsd_batch_limit!=32 || force_default.ccsd_batch_limit!=32) return 46;
  for(int index : {7,8,9}) {
    for(const char* token : {"-1","+2","2.0","2e-12","8junk",""}) {
      const char* bad[]{"endpoint","input","output","1","1","1","1","8","6","8"};
      bad[index] = token;
      try { (void)select(10,bad);return 18; }
      catch(const std::invalid_argument&) {}
    }
  }
  for(const char* token : {"nan","inf","-1e-7","1e-7junk",""}) {
    const char* bad[]{"endpoint","input","output","1","1","1","1","8","6","8",token};
    try { (void)select(11,bad);return 19; }
    catch(const std::invalid_argument&) {}
  }
    for(bool derived : {false,true}) {
    const auto direct=run_df_ccsdt_native(context, system, system, descriptor, true, true, true, {}, 5, 3, explicit_frame, derived);
    if(direct.derived_denominators!=derived || direct.batch_limit!=5 ||
       direct.ccsd_batch_limit!=3 || direct.frame.orbital_screening_tolerance!=1e-7 ||
       !direct.frame.profile_jk || !direct.frame.bilinear_derivative) return 20;
    for(const char* schedule : {"auto","0","1","2"}) {
      const char* selected[]{"endpoint","input","output","1","1","1","1","5",
                             "4","3","1e-7","1",schedule,derived?"1":"0"};
      const auto result=select(14,selected);
      if(result.derived_denominators!=derived || result.diis_history!=4 ||
         result.batch_limit!=5 || result.ccsd_batch_limit!=3 ||
         result.frame.orbital_screening_tolerance!=1e-7 || !result.frame.profile_jk ||
         result.frame.bilinear_derivative!=(std::string(schedule)=="auto" || schedule[0]=='1') ||
         result.frame.symmetric_polarization!=(std::string(schedule)=="auto" || schedule[0]=='2')) return 21;
      if(!select(13,selected).derived_denominators) return 22;
    }
  }
  for(const char* token : {"", "2", "-1", "+1", "true", "0.0", "1junk"}) {
    const char* bad[]{"endpoint","input","output","1","1","1","1","8",
                      "6","8","0","0","2",token};
    try { (void)select(14,bad);return 23; }
    catch(const std::invalid_argument&) {}
  }
  for(const char* inverse : {"0","1"}) for(const char* repeat : {"0","1"}) {
    const char* selected[]{"endpoint","input","output","1","1","1","1","5",
                          "4","3","1e-7","1","2","0","7",inverse,repeat};
    const auto result=select(17,selected);
    if(result.derived_denominators || result.diis_history!=4 || result.ccsd_batch_limit!=3 ||
       result.frame.gmres.true_residual_every!=7 ||
       result.frame.df_preconditioning!=(inverse[0]=='1') ||
       bool(result.frame.recycling)!=(repeat[0]=='1') ||
       result.frame.orbital_screening_tolerance!=1e-7 || !result.frame.profile_jk ||
       !result.frame.symmetric_polarization || result.packed_diis) return 24;
  }
  for(int index : {14,15,16}) for(const char* token : {"", "-1", "1junk", "1.0"}) {
    const char* bad[]{"endpoint","input","output","1","1","1","1","8",
                      "6","8","0","0","2","1","7","0","0"};
    bad[index]=token;
    try { (void)select(17,bad);return 25; } catch(const std::invalid_argument&) {}
  }
  for(bool packed : {false,true})
  for(const char* inverse : {"0","1"}) for(const char* repeat : {"0","1"}) {
    const char* selected[]{"endpoint","input","output","1","1","1","1","5",
                          "4","3","1e-7","1","2","0","7",inverse,repeat,packed?"1":"0"};
    const auto result=select(18,selected);
    if(result.derived_denominators || result.packed_diis!=packed || result.diis_history!=4 ||
       result.ccsd_batch_limit!=3 || result.frame.gmres.true_residual_every!=7 ||
       result.frame.df_preconditioning!=(inverse[0]=='1') ||
       bool(result.frame.recycling)!=(repeat[0]=='1') ||
       result.frame.orbital_screening_tolerance!=1e-7 || !result.frame.profile_jk ||
       !result.frame.symmetric_polarization) return 26;
    if(select(17,selected).packed_diis) return 27;
  }
  for(const char* token : {"", "-1", "2", "1junk", "1.0"}) {
    const char* bad[]{"endpoint","input","output","1","1","1","1","8",
                      "6","8","0","0","2","1","7","0","0",token};
    try { (void)select(18,bad);return 28; } catch(const std::invalid_argument&) {}
  }
  for(const char* ceiling : {"0", "1", "8589934592"}) {
    const char* selected[]{"endpoint","input","output","1","1","1","1","8",
                           "6","8","0","0","2","1","7","0","0","1",ceiling};
    const auto explicit_cache = select(19,selected);
    if(!explicit_cache.frame.resident_jk_maximum_bytes ||
       *explicit_cache.frame.resident_jk_maximum_bytes != std::stoull(ceiling) ||
       !explicit_cache.packed_diis || explicit_cache.frame.gmres.true_residual_every != 7)
      return 29;
    if(select(18,selected).frame.resident_jk_maximum_bytes) return 30;
  }
  for(const char* token : {"", "-1", "+1", "1junk", "1.0"}) {
    const char* bad[]{"endpoint","input","output","1","1","1","1","8",
                      "6","8","0","0","2","1","7","0","0","1",token};
    try { (void)select(19,bad);return 31; } catch(const std::invalid_argument&) {}
  }
  for(const char* parallel : {"0", "1"}) for(const char* requested : {"0", "1"}) {
    const char* selected[]{"endpoint","input","output","1","1","1","1","8",
                           "6","8","0","0","2","1","7","0","0","1","auto",
                           parallel,requested};
    const auto result = select(21,selected);
    if(result.parallel_gap != (parallel[0]=='1') || result.request_gap != (requested[0]=='1') ||
       result.frame.resident_jk_maximum_bytes || !result.packed_diis) return 32;
    const auto partial_gap = select(20,selected);
    if(partial_gap.parallel_gap != (parallel[0]=='1') || partial_gap.request_gap) return 33;
    const auto default_gap = select(19,selected);
    if(!default_gap.parallel_gap || default_gap.request_gap) return 34;
  }
  for(int index : {19,20}) for(const char* token : {"", "-1", "+1", "2", "1junk", "1.0"}) {
    const char* bad[]{"endpoint","input","output","1","1","1","1","8",
                      "6","8","0","0","2","1","7","0","0","1","auto","0","1"};
    bad[index]=token;
    try { (void)select(21,bad);return 35; } catch(const std::invalid_argument&) {}
  }
  for(const char* tolerance : {"1e-12", "1e-13"}) {
    const char* selected[]{"endpoint","input","output","1","1","1","1","8",
                           "6","8","0","0","2","1","7","0","0","1","auto",
                           "1","0",tolerance};
    const auto result = select(22,selected);
    if(result.reference_energy_tolerance != std::stod(tolerance) ||
       result.reference_density_tolerance != std::stod(tolerance) ||
       !result.parallel_gap || result.request_gap) return 36;
    const auto legacy = select(21,selected);
    if(legacy.reference_energy_tolerance != 1e-12 ||
       legacy.reference_density_tolerance != 1e-11) return 37;
  }
  for(const char* tolerance : {"", "0", "-1e-13", "nan", "inf", "1e-11", "1e-13x"}) {
    const char* bad[]{"endpoint","input","output","1","1","1","1","8",
                      "6","8","0","0","2","1","7","0","0","1","auto",
                      "0","1",tolerance};
    try { (void)select(22,bad);return 38; } catch(const std::invalid_argument&) {}
  }
  for(const char* fused : {"0", "1", "auto"}) for(const char* tolerance : {"auto", "1e-13"}) {
    const char* selected[]{"endpoint","input","output","1","1","1","1","8",
                           "6","8","0","0","2","1","7","0","0","1","auto",
                           "1","0",tolerance,fused};
    const auto result = select(23,selected);
    if(result.fused_scalar != (fused[0]!='0') || !select(22,selected).fused_scalar) return 39;
    if(std::string(tolerance)=="auto" &&
       (result.reference_energy_tolerance != 1e-12 || result.reference_density_tolerance != 1e-11))
      return 40;
  }
  for(const char* token : {"", "2", "true", "1x"}) {
    const char* bad[]{"endpoint","input","output","1","1","1","1","8",
                      "6","8","0","0","2","1","7","0","0","1","auto",
                      "1","0","auto",token};
    try { (void)select(23,bad);return 41; } catch(const std::invalid_argument&) {}
  }
  for(const char* precision : {"0", "1"}) {
    const char* selected[]{"endpoint","input","output","1","1","1","1","8",
                           "6","8","0","0","2","1","7","0","0","1","auto",
                           "1","0","auto","0",precision};
    const auto result = select(24,selected);
    if(result.triples_w.is_strict_fp64() != (precision[0]=='0') ||
       !select(23,selected).triples_w.is_strict_fp64()) return 42;
  }
  for(const char* interval : {"1", "7", "30"}) {
    const char* selected[]{"endpoint","input","output","1","1","1","1","8",
                           "6","8","0","0","2","1","7","0","0","1","auto",
                           "1","0","auto","0","1",interval};
    if(select(25,selected).lambda_interval != std::stoull(interval) ||
       select(24,selected).lambda_interval != 30) return 43;
  }
  for(const char* reuse : {"0", "1"}) {
    const char* selected[]{"endpoint","input","output","1","1","1","1","8",
                           "6","8","0","0","2","1","7","0","0","1","auto",
                           "1","0","auto","0","0","30",reuse};
    if(select(26,selected).core_reuse != (reuse[0]=='1') ||
       !select(25,selected).core_reuse) return 44;
  }
  for(const char* token : {"", "2", "true", "1x"}) {
    const char* selected[]{"endpoint","input","output","1","1","1","1","8",
                           "6","8","0","0","2","1","7","0","0","1","auto",
                           "1","0","auto","0","0","30",token};
    try { (void)select(26,selected);return 45; } catch(const std::invalid_argument&) {}
  }
  for(const char* audit : {"0", "1"}) {
    const char* selected[]{"endpoint","input","output","1","1","1","1","8",
                           "6","8","0","0","2","1","7","0","0","1","auto",
                           "1","0","auto","0","0","30","1",audit};
    if(select(27,selected).audit_matrix != (audit[0]=='1') ||
       !select(26,selected).audit_matrix) return 46;
  }
  for(const char* replay : {"0", "1"}) {
    const char* selected[]{"endpoint","input","output","1","1","1","1","8",
                           "6","8","0","0","2","1","7","0","0","1","auto",
                           "1","0","auto","0","0","30","1","1",replay};
    if(select(28,selected).replay_matrix != (replay[0]=='1') ||
       !select(27,selected).replay_matrix || !ordinary.replay_matrix) return 47;
  }
  for(const char* sharing : {"0", "1", "auto"}) {
    const char* selected[]{"endpoint","input","output","1","1","1","1","8",
                           "6","8","0","0","2","1","7","0","0","1","auto",
                           "1","0","auto","0","0","30","1","1","1",sharing};
    if(select(29,selected).serial_scratch_reuse != (sharing[0]!='0') ||
       !select(28,selected).serial_scratch_reuse || !ordinary.serial_scratch_reuse) return 48;
  }
  for(const char* sharing : {"", "2", "true", "1x"}) {
    const char* selected[]{"endpoint","input","output","1","1","1","1","8",
                           "6","8","0","0","2","1","7","0","0","1","auto",
                           "1","0","auto","0","0","30","1","1","1",sharing};
    try { (void)select(29,selected);return 49; } catch(const std::invalid_argument&) {}
  }
  for(const char* lifecycle : {"0", "1", "x"}) {
    const char* selected[]{"endpoint","input","output","1","1","1","1","8",
                           "6","8","0","0","2","1","7","0","0","1","auto",
                           "1","0","auto","0","0","30","1","1","1","1",lifecycle};
    try {
      if(!select(30,selected).serial_scratch_reuse || lifecycle[0]=='x') return 50;
    } catch(const std::invalid_argument&) {
      if(lifecycle[0]!='x') return 51;
    }
  }
  for(const char* sharing : {"0", "1"}) for(const char* lifecycle : {"0", "1"})
  for(const char* ccsd : {"0", "1"}) for(const char* lambda : {"0", "1"}) {
    const char* selected[]{"endpoint","input","output","1","1","1","1","8",
                           "6","8","0","0","2","1","7","0","0","1","auto",
                           "1","0","auto","0","0","30","1","1","1",sharing,lifecycle,ccsd,lambda};
    const auto result = select(32,selected);
    if(selected_lifecycle != (lifecycle[0]=='1')) return 52;
    const auto ccsd_only = select(31,selected);
    const auto strict = select(30,selected);
    if(result.serial_scratch_reuse != (sharing[0]=='1') ||
       ccsd_only.serial_scratch_reuse != result.serial_scratch_reuse ||
       strict.serial_scratch_reuse != result.serial_scratch_reuse ||
       selected_lifecycle != (lifecycle[0]=='1')) return 53;
    if(result.ccsd_mixed != (ccsd[0]=='1') || result.lambda_mixed != (lambda[0]=='1') ||
       ccsd_only.ccsd_mixed != (ccsd[0]=='1') || ccsd_only.lambda_mixed ||
       strict.ccsd_mixed || strict.lambda_mixed || !result.triples_w.is_strict_fp64() ||
       !result.replay_matrix || !result.audit_matrix || result.lambda_interval != 30) return 48;
  }
  for(int index : {28,29,30,31}) for(const char* token : {"", "-1", "+1", "2", "true", "1x", "1.0"}) {
    const char* bad[]{"endpoint","input","output","1","1","1","1","8",
                      "6","8","0","0","2","1","7","0","0","1","auto",
                      "1","0","auto","0","0","30","1","1","1","0","0","0","0"};
    bad[index]=token;
    try { (void)select(32,bad);return 49; } catch(const std::invalid_argument&) {}
  }
  for(const char* ccsd : {"auto","0","1"}) for(const char* target : {"1e-7","1e-4"}) {
    const char* selected[]{"endpoint","input","output","1","1","1","1","8",
                           "6","8","0","0","2","1","7","0","0","1","auto",
                           "1","0","auto","0","0","30","1","1","1","0","0",ccsd,"0",target};
    const auto result=select(33,selected);
    const std::optional<bool> expected=std::string(ccsd)=="auto"
        ? std::nullopt : std::optional<bool>{ccsd[0]=='1'};
    if(result.ccsd_mixed!=expected || result.ccsd_switch!=std::stod(target) ||
       select(32,selected).ccsd_switch!=generativeqc::cc::SolverOptions{}.df_mixed_precision_switch_residual)
      return 55;
  }
  for(const char* target : {"","nan","inf","1e-4x"}) {
    const char* selected[]{"endpoint","input","output","1","1","1","1","8",
                           "6","8","0","0","2","1","7","0","0","1","auto",
                           "1","0","auto","0","0","30","1","1","1","0","0","auto","0",target};
    try { (void)select(33,selected);return 56; } catch(const std::invalid_argument&) {}
  }
  for(int argc : {0,1,2,3,generativeqc::methods::detail::maximum_endpoint_argc+1}) {
    try { (void)select(argc,nullptr);return 16; }
    catch(const std::invalid_argument&) {}
  }
}
"""
    )
    executable = tmp_path / "defaults"
    subprocess.run(
        [
            cache,
            compiler,
            "-std=c++20",
            "-I" + str(ROOT / "src"),
            "-I" + str(ROOT / "include"),
            str(source),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )
    subprocess.run([str(executable)], check=True, capture_output=True, timeout=10)


def test_shared_state_probe_keeps_a_scalar_control() -> None:
    source = (ROOT / "benchmarks/df_lambda_shared_state.cpp").read_text()
    first = source.index("generativeqc::cc::LambdaOptions options;")
    matrix = source.index("const auto matrix =", first)
    scalar_option = source.index(
        "options.qualification.ordered_response = true;", matrix
    )
    scalar = source.index("const auto scalar =", scalar_option)
    assert first < matrix < scalar_option < scalar


def test_force_owner_forwards_denominators_after_reference_and_batch(
    tmp_path: Path,
) -> None:
    """Compile the real middle-owner call against its current RCCSD declaration."""
    compiler = shutil.which("c++")
    cache = shutil.which("sccache") or shutil.which("ccache")
    if not compiler or not cache:
        pytest.skip("requires host C++ and a compiler cache")
    subprocess.run([cache, "--version"], check=True, capture_output=True)
    header = (ROOT / "src/methods/rccsd_method.hpp").read_text()
    declaration = (
        "RccsdNativeState run_rccsd_native_state("
        + header.split("RccsdNativeState run_rccsd_native_state(", 1)[1].split(");", 1)[
            0
        ]
        + ");\n"
    )
    definition = re.sub(r"\s*=\s*[^,)]+", "", declaration).strip().removesuffix(";")
    definition += (
        " { return {cuda_reference_plan,df_auxiliary_batch_limit,derived_denominators,"
        "retain_df_response,!qualification.ordered_iteration,correlation_auxiliary,packed_diis,"
        "external_reservation_bytes,initial_density,warm_start_fallback,df_mixed_precision,df_mixed_precision_switch_residual,df_mp2_mode,convergence}; }\n"
    )
    owner = (ROOT / "src/methods/df_ccsdt_force.cu").read_text()
    call = "auto state =" + owner.split("auto state =", 1)[1].split(";", 1)[0] + ";\n"
    source = tmp_path / "forward.cpp"
    source.write_text(
        r"""
#include <memory>
#include <vector>
#include <cstddef>
#include <optional>
#include "cc/solver.hpp"
#include "methods/df_ccsdt_retry_policy.hpp"
struct generativeqc_method_descriptor {};
namespace generativeqc {
namespace runtime { struct ExecutionContext {}; }
namespace core { struct System {}; }
namespace scf { struct PreparedFockPlan {}; struct CudaRhfBucketPlan {}; }
namespace methods::detail {
"""
        + _demand_declaration((ROOT / "src/methods/df_ccsdt_force.hpp").read_text())
        + r"""
struct RccsdNativeState {
  scf::CudaRhfBucketPlan** reference_plan;
  std::size_t batch;
  bool derived, retained, matrix;
  const core::System* auxiliary;
  bool packed;
  std::size_t reserved;
  const std::vector<double>* seed;
  bool* seed_fallback;
  std::optional<bool> mixed;
  double switch_residual;
  bool factors_only;
  core::CorrelationConvergence convergence;
};
struct DFPhysicalResponseComparison { std::size_t output_bytes; };
std::size_t checked_add(std::size_t left, std::size_t right) { return left + right; }
"""
        + declaration
        + definition
        + r"""
int probe() {
  runtime::ExecutionContext execution;
  core::System system, auxiliary;
  const core::System& corr_auxiliary = auxiliary;
  generativeqc_method_descriptor descriptor;
  RccsdNativeState* replay_state=nullptr;
  struct ReferenceExperiment { bool seed_fallback{}; };
  ReferenceExperiment experiment;
  const std::vector<double> seed{1.,2.,3.};
  const std::size_t recycle_bytes=123;
  DFPhysicalResponseComparison comparison{576};
  for(auto* physical_replay : {static_cast<DFPhysicalResponseComparison*>(nullptr), &comparison})
  for(bool packed_diis : {false,true})
  for(bool derived_denominators : {false,true})
  for(bool forces : {false,true})
  for(bool df_matrix_gemm : {false,true})
  for(std::optional<bool> ccsd_mixed_precision :
      {std::optional<bool>{}, std::optional<bool>{false}, std::optional<bool>{true}})
  for(double ccsd_mixed_switch_residual : {100.0 * 1e-9, 1e-4})
  for(bool mp2 : {false,true})
  for(core::CorrelationConvergence convergence :
      {core::CorrelationConvergence{}, core::CorrelationConvergence{0.25}})
  for(std::size_t ccsd_batch_limit : {1,3,8}) {
  const cc::DFContractionQualification qualification{.ordered_iteration=!df_matrix_gemm};
  const DFCorrelationDemand demand{mp2,0};
  for(bool seeded : {false,true}) {
    const auto* reference_seed=seeded ? &seed : nullptr;
    auto* reference_experiment=seeded ? &experiment : nullptr;
    const std::size_t seed_bytes=seeded ? seed.capacity()*sizeof(double) : 0;
"""
        + call
        + r"""
    if(state.reference_plan || state.batch!=ccsd_batch_limit ||
       state.derived!=derived_denominators || state.retained!=forces ||
       state.matrix!=df_matrix_gemm || state.auxiliary!=&auxiliary || state.packed!=packed_diis ||
       state.reserved!=seed_bytes+recycle_bytes+(physical_replay ? physical_replay->output_bytes : 0) ||
       state.seed!=reference_seed ||
       state.seed_fallback!=(seeded ? &experiment.seed_fallback : nullptr) ||
       state.mixed!=ccsd_mixed_precision ||
       state.switch_residual!=ccsd_mixed_switch_residual || state.factors_only!=mp2 ||
       state.convergence!=convergence) return 1;
  }
  }
  const auto ordinary=run_rccsd_native_state(execution,system,descriptor);
  if(ordinary.reference_plan || ordinary.batch!=8 || !ordinary.derived ||
     ordinary.retained || !ordinary.matrix || ordinary.auxiliary || ordinary.packed ||
     ordinary.reserved || ordinary.mixed || ordinary.factors_only || ordinary.convergence.relaxed() ||
     ordinary.switch_residual!=cc::SolverOptions{}.df_mixed_precision_switch_residual) return 2;
  scf::CudaRhfBucketPlan resident;
  auto* reference=&resident;
  const auto explicit_state=run_rccsd_native_state(execution, system, descriptor, nullptr, nullptr, nullptr, 0, &auxiliary, true, {}, &reference, 3, false);
  if(explicit_state.reference_plan!=&reference || reference!=&resident ||
     explicit_state.batch!=3 || explicit_state.derived || explicit_state.factors_only ||
     explicit_state.switch_residual!=cc::SolverOptions{}.df_mixed_precision_switch_residual) return 3;
  // Old callers can stop after the residual; the appended MP2 selector defaults
  // independently, even when the residual is nonzero and converts to true.
  const auto residual_only=run_rccsd_native_state(execution, system, descriptor, nullptr, nullptr, nullptr, 0, &auxiliary, true, {}, nullptr, 3, false, false, false, 1e-4);
  if(residual_only.mixed!=false || residual_only.switch_residual!=1e-4 ||
     residual_only.factors_only) return 4;
  return 0;
}
}}
int main() { return generativeqc::methods::detail::probe(); }
"""
    )
    executable = tmp_path / "forward"
    subprocess.run(
        [
            cache,
            compiler,
            "-std=c++20",
            "-I" + str(ROOT / "src"),
            str(source),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )
    subprocess.run([str(executable)], check=True, capture_output=True, timeout=10)
