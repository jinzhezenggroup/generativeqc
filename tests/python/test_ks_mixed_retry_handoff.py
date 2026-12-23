"""Execute mixed-error recovery and the next device-XC dispatch without a GPU.

Only CUDA/producer work is doubled. The production retry transaction and complete
DeviceFused XC branch select whether the next action uses the fresh strict target.
This is lifecycle coverage, not a substitute for independent GPU numerical gates.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from _cpp_source_support import cpp_function_definition, cpp_record_definition

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]


def _block(source: str, condition: str) -> str:
    start = source.index(condition)
    opening = source.index("{", start)
    depth, end = 1, opening + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


@pytest.fixture(scope="module")
def retry_probe(
    tmp_path_factory: pytest.TempPathFactory, native_cxx: NativeCxx
) -> Path:
    source = (ROOT / "src/dft/cuda_ks.cpp").read_text()
    retry = _block(cpp_function_definition(source, "finish_legacy"), "if (is_failed)")
    device_xc = _block(
        cpp_function_definition(source, "stage_xc"),
        "if (options.xc_execution_schedule",
    )
    finish = cpp_function_definition(source, "finish_legacy")
    stage_start = finish.index("const bool occupied_stage =")
    stage_end = finish.index(";", stage_start) + 1
    # The intervening root detection and stopping logic are not part of this
    # handoff: this probe supplies their convergence and residual inputs.
    handoff_start = finish.index("const MixedPrecisionWarmup occupied_warmup")
    handoff_end = finish.index("if (occupied_stage) converged = false;", handoff_start)
    occupied_handoff = (
        finish[stage_start:stage_end] + "\n" + finish[handoff_start:handoff_end]
    )
    enqueue = cpp_function_definition(source, "enqueue_legacy")
    history_retirement = enqueue[
        enqueue.index("if (experimental_mixed_history") : enqueue.index(
            "std::string detail;"
        )
    ]
    folder = tmp_path_factory.mktemp("ks-mixed-retry")
    cpp, binary = folder / "retry.cpp", folder / "retry"
    cpp.write_text(
        '#include "'
        + str(ROOT / "src/dft/mixed_precision_warmup.hpp")
        + '"\n'
        + "using generativeqc::dft::MixedPrecisionWarmup;\n"
        + PREFIX.replace(
            "@OCCUPIED_DENSITY@",
            cpp_record_definition(
                (ROOT / "src/dft/cuda_xc.hpp").read_text(), "CudaXcOccupiedDensity"
            )
            + ";",
        ).replace(
            "@XC_VIEW@",
            cpp_record_definition(
                (ROOT / "src/dft/cuda_xc.hpp").read_text(), "CudaXcView"
            )
            + ";",
        )
        + "bool occupied_handoff(double residual = 1.0) { bool converged = false;\n"
        + "struct { double residual_rms; } physical{residual};\n"
        + occupied_handoff
        + "return enter_occupied_audit; }\n"
        + "bool retry() {\n"
        + retry
        + "\nreturn false;\n}\n"
        + "void retire_provisional_history() {\n"
        + history_retirement
        + "\n}\n"
        + "CudaXcView stage_xc(std::uint64_t next_generation, Phase phase) {\n"
        + device_xc
        + '\nthrow std::runtime_error("unexpected host route");\n}\n};\n'
        + MAIN
    )
    native_cxx.build_executable(
        [cpp],
        binary,
        compile_args=[
            "-std=c++20",
            "-O0",
            f"-I{ROOT / 'src'}",
            f"-I{ROOT / 'include'}",
        ],
    )
    return binary


@pytest.mark.parametrize("independent", (False, True))
@pytest.mark.parametrize(
    "component",
    range(8),
    ids=["j", "density", "xc", "range", "nlc", "all", "matrix", "occupied"],
)
@pytest.mark.parametrize("stage", range(3), ids=["seed", "frozen", "target"])
@pytest.mark.parametrize("source", range(3), ids=["absent", "mixed", "strict"])
def test_failed_mixed_operator_retries_fresh_strict_target(
    retry_probe: Path, component: int, stage: int, source: int, independent: bool
) -> None:
    result = subprocess.run(
        [
            str(retry_probe),
            str(component),
            str(stage),
            str(source),
            str(int(independent)),
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_occupied_target_epoch_uses_finite_missing_history_sentinel(
    tmp_path: Path, native_cxx: NativeCxx
) -> None:
    """A fresh strict epoch has no prior target energy, not a nonfinite result."""
    source = cpp_function_definition(
        (ROOT / "src/dft/cuda_ks.cpp").read_text(), "finish_legacy"
    )
    beginning = source.index("const bool new_target_epoch =")
    ending = source.index("diagnostic.history.push_back", beginning)
    driver = tmp_path / "history.cpp"
    driver.write_text(
        r"""
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
int main() {
  for (bool occupied_xc_executed : {false, true})
    for (bool strict_refinement : {false, true})
      for (bool mixed_precision_executed : {false, true})
        for (unsigned occupied_xc_refinement_iterations : {0U, 1U, 2U})
          for (double change : {std::numeric_limits<double>::infinity(), 0.0, 1e-9}) {
            struct { double energy_change; } output{change};
            const unsigned refinement_iterations = 1, nonlocal_seed_iterations = 0;
            const unsigned nonlocal_exact_epoch_iterations = 0;
            const bool pending_nonlocal_seed = false, pending_nonlocal_frozen = false;
"""
        + source[beginning:ending]
        + r"""
            const bool fresh = mixed_precision_executed ||
                (occupied_xc_executed && strict_refinement &&
                 occupied_xc_refinement_iterations == 1);
            const double expected = fresh && std::isinf(change) ? -1.0 : change;
            if (history_energy_change != expected) return 1;
          }
  return 0;
}
"""
    )
    executable = native_cxx.build_executable(
        [driver], tmp_path / "history", compile_args=["-std=c++20"]
    )
    subprocess.run([executable], check=True, timeout=10)


PREFIX = r"""
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include "dft/ks_execution_selection.hpp"
#include "scf/solver/occupation_policy.hpp"
using cudaStream_t = void*;
enum class CudaXcAoPrecision { Fp64 };
@OCCUPIED_DENSITY@
void require(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
int cudaMemsetAsync(void* p, int value, std::size_t n, void*) {
  std::memset(p, value, n); return 0;
}
void check(int status) { require(!status, "unexpected device failure"); }
int cudaGetLastError() { return 0; }
constexpr int cudaMemcpyDeviceToDevice=0;
int cudaMemcpyAsync(void* dst,const void* src,std::size_t n,int,void*) {
  std::memcpy(dst,src,n); return 0;
}
template<class... T> void launch_add_matrix_kernel(T...) {
  require(false, "strict retry retained a provisional AO anchor");
}
namespace generativeqc::runtime { enum class PrecisionPhase { Admitted, StrictAudit }; }
using Phase = generativeqc::runtime::PrecisionPhase;
namespace runtime::cuda_trace {
struct TraceRegion { TraceRegion(const char*, void*) {} void finish() {} };
void trace_counter(const char*, std::uint64_t) {}
template<class F> void trace_call(const char*, void*, F work) { work(); }
}
namespace scf { struct ScfOptions { enum class XcExecutionSchedule { DeviceFused }; }; }
namespace generated { constexpr double kMolecularVv10DensityThreshold = 1e-10;
                      constexpr double kMolecularVv10WeightThreshold = 1e-14; }
int domains = 0;
namespace nlc {
template<class... T> void enqueue_vv10_molecular_domain_cuda(T...) { ++domains; }
}
@XC_VIEW@
const double* expected_density = nullptr;
struct Xc {
  int semilocal = 0, features = 0, potentials = 0;
  CudaXcOccupiedDensity last_occupied{};
  struct PointBatch { std::size_t tiles = 1, device_bytes = 0; };
  PointBatch point_batch_plan() const { return {}; }
  struct Layout { std::size_t tile_points = 1024; };
  Layout layout() const { return {}; }
  std::size_t resident_ao_bytes() const { return 0; }
  struct ProviderDiagnostic { std::size_t provider_allowance = 0, matrix_bytes = 0; };
  const ProviderDiagnostic* density_provider_diagnostic() const { return nullptr; }
  struct PotentialDiagnostic : ProviderDiagnostic {
    struct { std::string_view algorithm{"incumbent"}; } candidate;
  };
  PotentialDiagnostic potential_lowering() const { return {}; }
  void enqueue(const double* density, std::size_t, std::uint64_t, Phase phase,
               CudaXcOccupiedDensity occupied = {}) {
    require(!occupied.provisional || phase == Phase::Admitted,
            "strict target received a provisional frame");
    last_occupied = occupied;
    require(density == expected_density, "XC received a delta density"); ++semilocal;
  }
  template<class... T> void enqueue_density_features(const double* density, T...) {
    require(density == expected_density, "NLC received a delta density"); ++features;
  }
  template<class... T> void enqueue_nonlocal_potential(T...) { ++potentials; }
  CudaXcView view(std::uint64_t) { return {}; }
  struct Grid { const double *weights{}, *points{}; };
  Grid grid_view() { return {}; }
};
struct Source { bool mixed; bool mixed_recurrence() const { return mixed; } };
struct Owner {
  bool occupied_xc_requested{}, occupied_xc_frame_ready{}, pending_occupied_xc{}, occupied_xc_executed{};
  bool standard_rsh_model{}, fitted_rsh_xc_warmup{};
  bool experimental_mixed_history{};
  unsigned refinement_iterations{}, occupied_xc_refinement_iterations{};
  bool is_failed = true, pending_incremental_delta = true;
  bool pending_mixed_coulomb{}, pending_mixed_density{}, pending_mixed_point{};
  bool pending_mixed_contractions{};
  bool pending_mixed_range_exchange{}, pending_mixed_nonlocal{};
  bool strict_refinement{}, phase_source_cold = true, stabilize_occupations = true;
  generativeqc::scf::solver::OpenShellRootFollowing root_following;
  bool final_closure = true, is_active{}, occupied_fitted_factor_ready = true;
  bool pending_fitted_occupied = true, final_fitted_projection_ready = true;
  bool final_occupied_factor_ready = true;
  bool nonlocal_seed_stage{}, nonlocal_frozen_stage{}, nonlocal_outer_active = true;
  std::uint64_t nonlocal_anchor_generation=999;
  double anchor_data{};
  void* nonlocal_anchor_arena=&anchor_data;
  double* nonlocal_anchor_potential=&anchor_data;
  int* nonlocal_anchor_error{};
  bool device_nonlocal = true;
  bool device_chunk_mode{};
  struct { bool any_lower_precision() const { return false; } } precision_schedule;
  double* tmp1{};
  std::size_t n{1}, spins{1}, occupations[2]{1, 0};
  unsigned final_corrections = 2, nonlocal_exact_epoch_iterations = 7;
  std::uint32_t history_count_data = 4, history_head_data = 2;
  std::uint32_t *history_count = &history_count_data, *history_head = &history_head_data;
  double previous_energy = 3, previous_energy_correction = 4;
  struct { struct { unsigned execution_retries{}; } precision;
    unsigned iterations = 5, fock_builds = 5;
    double physical_residual_rms = 1.0;
    struct {
      std::optional<generativeqc::dft::KsExecutionSelection> execution_selection{std::in_place};
    } dft_diagnostic;
  } output;
  struct { scf::ScfOptions::XcExecutionSchedule xc_execution_schedule =
    scf::ScfOptions::XcExecutionSchedule::DeviceFused;
    unsigned max_iterations = 200; } options;
  unsigned retries{}, preparations{}, retirements{}, pairs{};
  bool last_pair_mixed = true;
  std::unique_ptr<Source> phase_source;
  void retire_phase_source(bool audit) {
    require(!audit, "failed source must not be certified");
    ++retirements; phase_source.reset();
  }
  void prepare_phase_source(bool) {
    require(strict_refinement && !nonlocal_seed_stage && !nonlocal_frozen_stage &&
                !nonlocal_outer_active && nonlocal_exact_epoch_iterations == 0,
            "provisional state survived until strict source preparation");
    require(!phase_source || !phase_source->mixed_recurrence(), "mixed lease survived retirement");
    ++preparations;
  }
  void record_precision_retry() { ++retries; }
  template<class F> void run_resident_nonlocal_cuda(F work) { work(); }
  void enqueue_nonlocal_pairs(const double*, bool mixed) { ++pairs; last_pair_mixed = mixed; }
  void* stream{};
  double density_value = 8.5;
  double *density = &density_value, *nonlocal_raw_density{}, *nonlocal_raw_gradient{};
  double *nonlocal_effective_weights{}, *nonlocal_effective_density{}, *nonlocal_effective_gradient{};
  double *nonlocal_vrho{}, *nonlocal_vsigma{}, *nonlocal_energy{};
  int *nonlocal_domain_error{};
  std::size_t elements = 1;
  struct { std::size_t npoint = 24, feature_terms = 5, jets = 4, work_jets = 4;
    CudaXcAoPrecision ao_precision = CudaXcAoPrecision::Fp64; } xc_layout;
  struct { std::size_t point_ao_visits = 24, point_ao_square_sum = 24, max_active = 8; } prepared_ao_work;
  struct { std::size_t point_count() const { return 12; } } nonlocal_grid;
  std::unique_ptr<Xc> nonlocal_xc;
  unsigned merges = 0;
  void merge_nonlocal_grid(std::uint64_t) { if (nonlocal_xc) ++merges; }
  void merge_grid_views(const CudaXcView&,const CudaXcView&) {
    require(false, "strict retry reused a stale nonlocal AO anchor");
  }
  double delta_value = -2; double* incremental_delta_density = &delta_value;
  std::unique_ptr<Xc> xc = std::make_unique<Xc>();
"""

MAIN = r"""
int main(int argc, char** argv) {
 try {
  require(argc == 5, "expected component, provisional stage, lease and grid selections");
  const int component = std::stoi(argv[1]), stage = std::stoi(argv[2]), source = std::stoi(argv[3]);
  Owner p;
  const bool independent = std::stoi(argv[4]) != 0;
  if (independent) p.nonlocal_xc = std::make_unique<Xc>();
  expected_density = p.density;
  p.pending_mixed_coulomb = component == 0 || component == 5;
  p.pending_mixed_density = component == 1 || component == 5;
  p.pending_mixed_point = component == 2 || component == 5;
  p.pending_mixed_range_exchange = component == 3 || component == 5;
  p.pending_mixed_nonlocal = component == 4 || component == 5;
  p.pending_mixed_contractions = component == 5 || component == 6;
  p.pending_occupied_xc = component == 7;
  p.nonlocal_seed_stage = stage == 0; p.nonlocal_frozen_stage = stage == 1;
  if (source) p.phase_source = std::make_unique<Source>(Source{source == 1});
  require(p.root_following.observe(1, true, true, 0.01, 0.1, 0.0), "missing prior root state");
  require(p.retry() && p.is_active && !p.is_failed && p.strict_refinement, "strict retry was not selected");
  require(p.retirements == unsigned(source == 1) && p.preparations == 1, "source lifecycle changed");
  require(p.retries == 1 && p.output.precision.execution_retries == 1, "retry census changed");
  require(!p.history_count_data && !p.history_head_data, "nonlinear history survived");
  require(std::isinf(p.previous_energy) && p.previous_energy > 0 && p.previous_energy_correction == 0,
          "strict energy epoch retained an approximate baseline");
  require(!p.pending_incremental_delta && !p.stabilize_occupations && !p.root_following.active() &&
              !p.final_closure && !p.final_corrections && !p.occupied_fitted_factor_ready,
          "failed proposal state survived");
  require(p.density_value == 8.5 && p.output.iterations == 5 && p.output.fock_builds == 5,
          "retry changed density or invented completed work");
  p.stage_xc(2, Phase::StrictAudit);
  const auto& selection = p.output.dft_diagnostic.execution_selection;
  require(selection->xc_builds == 1 && !selection->occupied_xc_provisional_builds &&
              !selection->indexed_xc_builds,
          "strict retry published a provisional or indexed XC selection");
  require(domains == 1 && p.pairs == 1 && !p.last_pair_mixed, "retry did not evaluate fresh strict NLC");
  auto& target = independent ? *p.nonlocal_xc : *p.xc;
  require(p.xc->semilocal == int(independent) && target.features == 1 && target.potentials == 1 &&
              p.merges == unsigned(independent),
          "retry selected a seed-only, frozen or unmerged target");
  // A failure with no admitted mixed component remains terminal.
  Owner strict;
  require(!strict.retry() && strict.is_failed && !strict.is_active && !strict.retries,
          "strict failure was silently retried");
  require(!strict.occupied_fitted_factor_ready && !strict.pending_fitted_occupied &&
              !strict.final_fitted_projection_ready && !strict.final_occupied_factor_ready,
              "failed strict state remained reusable");
  Owner request;
  request.device_nonlocal = false;
  request.occupied_xc_requested = request.occupied_xc_frame_ready = true;
  request.tmp1 = request.density;
  expected_density = request.density;
  request.stage_xc(3, Phase::Admitted);
  require(request.pending_occupied_xc && request.xc->last_occupied.provisional &&
              !request.occupied_xc_frame_ready, "proposal did not consume its one-use frame");
  request.occupied_xc_frame_ready = true;
  request.stage_xc(4, Phase::StrictAudit);
  require(!request.pending_occupied_xc && !request.xc->last_occupied.coefficients &&
              !request.occupied_xc_frame_ready, "strict audit admitted an occupied proposal");
  request.occupied_xc_frame_ready = request.strict_refinement = true;
  request.stage_xc(5, Phase::Admitted);
  require(!request.pending_occupied_xc && !request.xc->last_occupied.coefficients,
              "strict refinement restarted provisional XC");
  request.strict_refinement = false;
  request.occupied_xc_frame_ready = true;
  request.output.physical_residual_rms = 1e-8;
  request.stage_xc(6, Phase::Admitted);
  require(!request.pending_occupied_xc && !request.xc->last_occupied.coefficients,
              "nearly stationary warm input paid for proposal admission");
  // A new proposal needs two strict submits for a target energy comparison.
  for (unsigned limit : {1U, 2U, 3U, 200U}) {
    for (unsigned completed = 0; completed < limit; ++completed) {
      Owner budget;
      budget.device_nonlocal = false;
      budget.occupied_xc_requested = budget.occupied_xc_frame_ready = true;
      budget.tmp1 = budget.density;
      budget.options.max_iterations = limit;
      budget.output.iterations = completed;
      expected_density = budget.density;
      budget.stage_xc(7, Phase::Admitted);
      const bool has_strict_tail = limit - completed > 2;
      require(budget.pending_occupied_xc == has_strict_tail &&
                  budget.occupied_xc_executed == has_strict_tail &&
                  bool(budget.xc->last_occupied.coefficients) == has_strict_tail,
              "proposal consumed the final strict iteration budget");
      require(!budget.occupied_xc_frame_ready, "budget fallback retained a borrowed frame");
    }
  }
  for (unsigned limit : {1U, 2U, 3U, 4U, 5U, 12U, 200U}) {
    Owner solve;
    solve.device_nonlocal = false;
    solve.occupied_xc_requested = true;
    solve.options.max_iterations = limit;
    solve.output.iterations = 0;
    solve.tmp1 = solve.density;
    expected_density = solve.density;
    unsigned strict_targets = 0;
    while (solve.output.iterations < limit) {
      solve.occupied_xc_frame_ready = solve.output.iterations != 0;
      solve.stage_xc(9 + solve.output.iterations, Phase::Admitted);
      if (solve.occupied_xc_executed && solve.strict_refinement) ++strict_targets;
      ++solve.output.iterations;
      if (solve.occupied_handoff()) solve.strict_refinement = true;
    }
    require(!solve.occupied_xc_executed || strict_targets >= 2,
            "proposal handoff left no finite strict energy comparison");
  }
  for (unsigned spins : {1U, 2U}) {
    for (unsigned active : {0U, 1U, 2U, 3U, 4U, 5U}) {
     for (unsigned terms : {1U, 4U, 5U}) {
      Owner capacity;
      capacity.device_nonlocal = false;
      capacity.occupied_xc_requested = capacity.occupied_xc_frame_ready = true;
      capacity.tmp1 = capacity.density;
      capacity.spins = spins;
      capacity.occupations[0] = 1;
      capacity.occupations[1] = spins == 2 ? 2 : 0;
      capacity.prepared_ao_work.max_active = active;
      capacity.xc_layout.feature_terms = terms;
      capacity.xc_layout.jets = terms == 1 ? 1 : 4;
      capacity.xc_layout.work_jets = terms == 5 ? 4 : 1;
      expected_density = capacity.density;
      capacity.stage_xc(8, Phase::Admitted);
      const bool projection_fits = active > spins * (terms == 4 ? 2 : 1);
      require(capacity.pending_occupied_xc == projection_fits &&
                  capacity.occupied_xc_executed == projection_fits,
              "matrix-only AO domains started a provisional energy epoch");
     }
    }
  }
  Owner tail;
  tail.occupied_xc_executed = true;
  tail.output.iterations = 4;
  require(tail.occupied_handoff(1e-5), "near-stationary proposals delayed the strict energy epoch");
  Owner history;
  history.occupied_xc_executed = history.strict_refinement = true;
  for (unsigned sweep = 0; sweep <= 6; ++sweep) {
    for (unsigned count = 0; count <= 64; ++count) {
      history.history_count_data = count; history.history_head_data = 2;
      history.occupied_xc_refinement_iterations = sweep;
      history.retire_provisional_history();
      require(history.history_count_data == count &&
                  history.history_head_data == 2,
                  "occupied handoff discarded the strict predictor history");
    }
  }
 } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
"""
