"""Execute the production component census without requiring a CUDA device.

This checks accounting and admission only. Numerical AUTO SCF/force acceptance
still requires the unmodified real-device gates.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]


def _method(source: str, signature: str) -> str:
    start = source.index(signature)
    opening = source.index("{", start)
    depth = 1
    end = opening + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


def test_component_precision_census_preserves_complete_inventory(
    tmp_path: Path,
    native_cxx: NativeCxx,
) -> None:
    source = (ROOT / "src/dft/cuda_ks.cpp").read_text()
    methods = "\n".join(
        _method(source, name)
        for name in (
            "  bool complete_precision_inventory_domain()",
            "  void record_precision_operator(",
            "  void record_fock_precision_work(",
            "  void record_precision_retry()",
        )
    )
    finish = _method(source, "  bool finish_legacy()")
    start = finish.index("    ++output.iterations;")
    end = finish.index("    output.precision.requested_mode", start)
    census = finish[start:end]
    publication = finish[
        finish.index("    try {", finish.rindex("    previous_energy =")) :
    ]
    submit = _method(source, "  void enqueue_legacy(")
    residual_start = submit.index("      pending_residual_matrix_products = 0;")
    residual_end = submit.index("      if (final_closure) {", residual_start)
    residual_work = submit[residual_start:residual_end]
    harness = (
        r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include "scf/solver/occupation_policy.hpp"
#include "scf/types.hpp"
namespace scf = generativeqc::scf;
namespace cuda_ks_detail { void orbital_gradient(int, int, double*, int, int) {} }
namespace runtime::cuda_trace { void trace_counter(const char*, int) {} }
int cudaGetLastError() { return 0; }
void check(int error) { assert(error == 0); }
using Kind = scf::PrecisionOperatorKind;
using Mode = scf::PrecisionArithmeticMode;
using Dtype = scf::PrecisionDtype;
struct Owner {
  bool occupied_xc_executed{}, strict_refinement{};
  unsigned occupied_xc_refinement_iterations{};
  std::uint64_t pending_residual_matrix_products{};
  bool pending_diis_executed{true};
  bool standard{}, pure_uks_orthogonal_diis{}, cold_fock_startup{};
  static constexpr unsigned kColdFockStartupIterations = 3;
  unsigned executed_products{};
  bool standard_stationarity_allowance_active() const { return standard; }
  void residual_transform() {
    int stream = 0, n = 2, enabled = 0, scalar_records = 0;
    double r[4]{1,2,3,4}, orthogonalizer[4]{2,0,0,3}, a[4]{}, b[4]{};
    double *residual = r, *x = orthogonalizer, *tmp1 = a, *tmp2 = b;
    auto multiply = [&](const double* left, bool, bool transpose, const double* right,
                        bool, double* out) {
      ++executed_products;
      for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) {
        out[2*i+j] = 0;
        for (int k = 0; k < 2; ++k)
          out[2*i+j] += left[transpose ? 2*k+i : 2*i+k] * right[2*k+j];
      }
    };
"""
        + residual_work
        + r"""
    assert(history_residual == ((!final_closure &&
        (pure_uks_orthogonal_diis || (cold_fock_startup && output.iterations >= 3))) ? tmp2 : residual));
    if (pending_residual_matrix_products) {
      assert(b[0] == 4 && b[1] == 12 && b[2] == 18 && b[3] == 36);
    }
  }
  bool pending_mixed_coulomb{}, pending_mixed_density{}, mixed_precision_executed{};
  bool pending_mixed_point{}, experimental_mixed_contractions{}, pending_mixed_exchange{};
  bool pending_mixed_contractions{};
  bool pending_mixed_resident{}, pending_mixed_range_resident{};
  bool pending_mixed_fitted_exchange{}, pending_mixed_range_fitted_exchange{};
  bool device_chunk_mode{}, has_exchange{true}, has_range_correction{true};
  struct {
    bool is_active{};
    bool active() const { return is_active; }
  } periodic_mulliken;
  bool stabilize_occupations{}, final_closure{}, is_active{}, is_failed{}, device_nonlocal{};
  generativeqc::scf::solver::OpenShellRootFollowing root_following;
  bool final_state_ready{true}, occupied_fitted_factor_ready{};
  bool pending_nonlocal_seed{}, pending_nonlocal_frozen{}, nonlocal_cache_enabled{};
  void* nonlocal_correlation{};
  unsigned refinement_iterations{};
  unsigned nonlocal_seed_iterations{}, nonlocal_exact_iterations{};
  unsigned nonlocal_exact_epoch_iterations{}, nonlocal_inner_iterations{};
  std::uint64_t owner{17}, solve_epoch{3}, generation{5}, final_generation{5};
  scf::ScfOptions options;
  scf::ScfResult output;
  Owner() { options.xc_execution_schedule = scf::ScfOptions::XcExecutionSchedule::DeviceFused; }
"""
        + methods
        + r"""
  void complete(bool coulomb, bool density, std::uint64_t mixed_coulomb_recurrences,
                std::array<std::uint64_t, 3> nonlocal_work = {},
                std::uint64_t mixed_range_recurrences = 0,
                std::array<std::uint64_t, 2> nonlocal_arithmetic = {}) {
    pending_mixed_coulomb = coulomb;
    pending_mixed_density = density;
    mixed_precision_executed |= coulomb || density || pending_mixed_point || pending_mixed_contractions ||
                                pending_mixed_range_resident ||
                                mixed_range_recurrences || nonlocal_arithmetic[0];
"""
        + census
        + r"""
  }
  bool publish() {
"""
        + publication
        + r"""
};
std::uint64_t count(const Owner& p, Kind kind, Mode mode = Mode::Strict,
                    Dtype storage = Dtype::Fp64) {
  std::uint64_t total = 0;
  for (const auto& op : p.output.precision_work.operators) {
    assert(op.accumulation == Dtype::Fp64 ||
           (op.kind == Kind::MatrixProduct && op.compute == Dtype::Fp32 &&
            op.accumulation == Dtype::Fp32 && op.arithmetic_mode == Mode::Mixed));
    assert(op.storage == Dtype::Fp64 ||
           (op.storage == Dtype::Fp32 && op.arithmetic_mode == Mode::Mixed &&
            (op.kind == Kind::CoulombJ || op.kind == Kind::ExchangeK ||
             op.kind == Kind::CoulombRecurrence)));
    assert(op.reduction == Dtype::Fp64 ||
           (op.kind == Kind::MatrixProduct && op.compute == Dtype::Fp32 &&
            op.accumulation == Dtype::Fp32 && op.reduction == Dtype::Fp32 &&
            op.arithmetic_mode == Mode::Mixed));
    assert(op.compute == (op.arithmetic_mode == Mode::Mixed ? Dtype::Fp32 : Dtype::Fp64));
    if (op.kind == kind && op.arithmetic_mode == mode && op.storage == storage) total += op.count;
  }
  return total;
}
void check_inventory(const Owner& p, bool coulomb, bool density, bool stabilized, bool closure,
                     bool has_nonlocal = false, bool diis_executed = true) {
  assert(count(p, Kind::CoulombJ) == !coulomb);
  assert(count(p, Kind::CoulombJ, Mode::Mixed) == coulomb);
  assert(count(p, Kind::MatrixProduct) == (stabilized ? 9U : 7U));
  assert(count(p, Kind::MatrixProduct, Mode::Mixed) == density);
  assert(count(p, Kind::CoulombRecurrence, Mode::Mixed) == (coulomb ? 11U : 0U));
  assert(count(p, Kind::ExchangeK) == 2 && count(p, Kind::ExchangeK, Mode::Mixed) == 0);
  assert(count(p, Kind::NonlocalCorrelation) == has_nonlocal);
  assert(count(p, Kind::NonlocalCorrelation, Mode::Mixed) == 0);
  for (const auto kind : {Kind::Xc, Kind::FockAssembly, Kind::PhysicalResidual,
                          Kind::Eigensolver, Kind::DensityBuild, Kind::Diagnostics})
    assert(count(p, kind) == 1 && count(p, kind, Mode::Mixed) == 0);
  const bool expect_diis = !closure && diis_executed;
  assert(count(p, Kind::Diis) == expect_diis);
  assert(count(p, Kind::OccupationStabilization) == stabilized);
  const auto expected_rows = 9U + expect_diis + stabilized + density + coulomb + has_nonlocal;
  assert(p.output.precision_work.operators.size() == expected_rows);
}
int main() {
  // Execute the actual submit transforms and finish census together. Orbital
  // and DIIS consumers must share the same two products, not count them twice.
  for (bool standard : {false, true}) for (bool diis : {false, true})
    for (bool seed : {false, true}) for (bool frozen : {false, true})
      for (bool closure : {false, true}) {
        Owner current;
        current.standard = standard;
        current.pure_uks_orthogonal_diis = diis;
        current.pending_nonlocal_seed = seed;
        current.pending_nonlocal_frozen = frozen;
        current.final_closure = closure;
        current.residual_transform();
        const unsigned products = ((standard && !seed && !frozen) || (diis && !closure)) ? 2 : 0;
        assert(current.executed_products == products);
        current.complete(false, false, 0);
        assert(count(current, Kind::MatrixProduct) == 7 + products);
        // A new strict sweep cannot inherit the prior optional products.
        current.standard = current.pure_uks_orthogonal_diis = false;
        current.residual_transform();
        current.complete(false, false, 0);
        assert(count(current, Kind::MatrixProduct) == 14 + products);
      }
  for (unsigned iteration : {2U, 3U}) for (bool closure : {false, true})
    for (bool stabilized : {false, true}) {
      Owner startup;
      startup.cold_fock_startup = true;
      startup.final_closure = closure;
      startup.stabilize_occupations = stabilized;
      startup.output.iterations = iteration;
      startup.residual_transform();
      const unsigned products = iteration >= 3 && !closure ? 2 : 0;
      assert(startup.executed_products == products);
      startup.complete(false, false, 0);
      assert(count(startup, Kind::MatrixProduct) == (stabilized ? 9U : 7U) + products);
    }
  // Shared contraction arithmetic is independent of the point functional.
  // The two logical products do not relabel point algebra or strict control.
  Owner contractions;
  contractions.pending_mixed_contractions = true;
  contractions.complete(false, false, 0);
  assert(count(contractions, Kind::MatrixProduct, Mode::Mixed) == 2);
  assert(count(contractions, Kind::MatrixProduct) == 7);
  assert(count(contractions, Kind::Xc) == 1);
  assert(count(contractions, Kind::Xc, Mode::Mixed) == 0);
  unsigned fp32_product_reductions = 0, fp64_product_reductions = 0;
  for (const auto& op : contractions.output.precision_work.operators) {
    if (op.kind == Kind::MatrixProduct && op.arithmetic_mode == Mode::Mixed) {
      assert(op.storage == Dtype::Fp64 && op.compute == Dtype::Fp32);
      assert(op.accumulation == Dtype::Fp32);
      fp32_product_reductions += op.reduction == Dtype::Fp32;
      fp64_product_reductions += op.reduction == Dtype::Fp64;
    }
  }
  assert(fp32_product_reductions == 1 && fp64_product_reductions == 1);
  assert(contractions.output.precision.mixed_stage_fock_builds == 1);
  assert(contractions.refinement_iterations == 0);
  contractions.pending_mixed_contractions = false;
  contractions.complete(false, false, 0);
  assert(contractions.output.precision.strict_stage_fock_builds == 1);
  assert(contractions.refinement_iterations == 1);
  assert(count(contractions, Kind::MatrixProduct, Mode::Mixed) == 2);
  assert(count(contractions, Kind::MatrixProduct) == 14);
  assert(count(contractions, Kind::Xc) == 2);
  assert(contractions.output.precision_work.events.back().phase == scf::PrecisionWorkPhase::Refinement);
  // Budget-selected point work keeps J/K strict and records the actual
  // contraction accumulator instead of inheriting the legacy AUTO census.
  for (const bool contractions : {false, true}) {
    Owner point;
    point.pending_mixed_point = true;
    point.experimental_mixed_contractions = contractions;
    point.complete(false, false, 0);
    unsigned xc_rows = 0;
    for (const auto& op : point.output.precision_work.operators) {
      assert(op.storage == Dtype::Fp64);
      if (op.kind == Kind::Xc) {
        ++xc_rows;
        assert(op.count == 1 && op.compute == Dtype::Fp32 && op.arithmetic_mode == Mode::Mixed);
        assert(op.accumulation == (contractions ? Dtype::Fp32 : Dtype::Fp64));
        assert(op.reduction == op.accumulation);
      } else {
        assert(op.compute == Dtype::Fp64 && op.accumulation == Dtype::Fp64);
        assert(op.reduction == Dtype::Fp64 && op.arithmetic_mode == Mode::Strict);
      }
    }
    assert(xc_rows == 1 && point.output.precision.mixed_stage_fock_builds == 1);
    point.pending_mixed_point = false;
    point.complete(false, false, 0);
    assert(point.output.precision.strict_stage_fock_builds == 1);
    assert(point.output.precision_work.events.back().phase == scf::PrecisionWorkPhase::Refinement);
  }
  // All four independent component settings, including density-only, must
  // retain the complete strict inventory and exact exchange arithmetic.
  for (bool coulomb : {false, true}) for (bool density : {false, true})
    for (bool stabilized : {false, true}) for (bool closure : {false, true}) {
      Owner p;
      p.stabilize_occupations = stabilized;
      p.final_closure = closure;
      p.pending_diis_executed = !closure;
      p.complete(coulomb, density, 11);
      check_inventory(p, coulomb, density, stabilized, closure);
      assert(p.output.precision_work.events.size() == 1);
      assert(p.output.precision_work.events[0].kind ==
             (coulomb || density ? scf::PrecisionWorkEventKind::MixedFock
                                 : scf::PrecisionWorkEventKind::StrictFock));
      assert(!p.output.precision_work.complete && !p.output.precision_work.operator_inventory_complete);
    }
  {
    // Cold-seed DIIS skip does not record a DIIS operator execution.
    Owner skipped;
    skipped.pending_diis_executed = false;
    skipped.complete(false, false, 0);
    check_inventory(skipped, false, false, false, false, false, false);
  }
  for (bool closure : {false, true}) {
    Owner followed;
    assert(followed.root_following.observe(1, true, true, 0.01, 0.1, 0.0));
    followed.final_closure = closure;
    followed.pending_diis_executed = !closure;
    followed.complete(false, false, 0);
    check_inventory(followed, false, false, true, closure);
  }
  Owner p;
  p.complete(false, false, 0);
  p.complete(true, false, 11);
  p.complete(true, true, 13);
  p.complete(false, true, 99); // Density-only cannot inflate the J recurrence census.
  p.complete(false, false, 0);
  assert(p.output.fock_builds == 5 && p.output.iterations == 5);
  assert(p.output.precision.mixed_stage_fock_builds == 3);
  assert(p.output.precision.strict_stage_fock_builds == 2 && p.refinement_iterations == 1);
  assert(count(p, Kind::CoulombJ) == 3 && count(p, Kind::CoulombJ, Mode::Mixed) == 2);
  assert(count(p, Kind::MatrixProduct) == 35 && count(p, Kind::MatrixProduct, Mode::Mixed) == 2);
  assert(count(p, Kind::CoulombRecurrence, Mode::Mixed) == 24);
  assert(count(p, Kind::ExchangeK) == 10);
  const auto& work = p.output.precision_work;
  for (std::size_t i = 0; i != work.events.size(); ++i) {
    const auto& event = work.events[i];
    assert(event.sequence == i && event.iteration == i + 1);
    assert(event.owner_id == p.owner && event.solve_epoch == p.solve_epoch);
    assert(event.state_generation == p.generation);
    assert(event.phase == (i == 4 ? scf::PrecisionWorkPhase::Refinement
                                 : scf::PrecisionWorkPhase::Scf));
  }
  p.record_precision_retry();
  assert(work.events.back().sequence == 5 && work.events.back().kind == scf::PrecisionWorkEventKind::Retry);
  assert(work.events.back().phase == scf::PrecisionWorkPhase::Retry);
  assert(count(p, Kind::CoulombRecurrence, Mode::Mixed) == 24);
  p.publish(); // An unconverged result must never claim a complete inventory.
  assert(!work.complete && !work.operator_inventory_complete);
  p.output.converged = true;
  p.publish();
  assert(work.complete && work.operator_inventory_complete);
  assert(work.events.back().kind == scf::PrecisionWorkEventKind::FinalAudit);
  assert(work.events.back().phase == scf::PrecisionWorkPhase::Finalization);
  assert(work.events.back().sequence == 6 && work.events.back().iteration == 5);
  assert(work.events.back().owner_id == p.owner && work.events.back().solve_epoch == p.solve_epoch);
  assert(work.events.back().state_generation == p.final_generation);
  assert(p.output.precision.final_residual_audits == 1 && p.output.precision.operator_work_counters_valid == 1);
  assert(p.output.fock_builds == 5); // FinalAudit must not invent a Fock build.
  Owner screened;
  screened.complete(true, false, 0);
  assert(count(screened, Kind::CoulombJ, Mode::Mixed) == 1);
  assert(count(screened, Kind::CoulombRecurrence, Mode::Mixed) == 0);
  Owner resident;
  resident.has_range_correction = false;
  resident.pending_mixed_exchange = resident.pending_mixed_resident = true;
  resident.record_precision_operator(Kind::CoulombRecurrence, Dtype::Fp32, Mode::Mixed,
                                      29, Dtype::Fp32);
  resident.complete(true, false, 0);
  resident.complete(true, false, 0);
  assert(count(resident, Kind::CoulombRecurrence, Mode::Mixed, Dtype::Fp32) == 29);
  assert(count(resident, Kind::CoulombJ, Mode::Mixed, Dtype::Fp32) == 2);
  assert(count(resident, Kind::ExchangeK, Mode::Mixed, Dtype::Fp32) == 2);
  resident.pending_mixed_resident = resident.pending_mixed_exchange = false;
  resident.complete(false, false, 0);
  assert(count(resident, Kind::ExchangeK) == 1);
  assert(count(resident, Kind::ExchangeK, Mode::Mixed, Dtype::Fp32) == 2);
  Owner empty_mixed;
  empty_mixed.pending_mixed_exchange = true;
  empty_mixed.complete(true, false, 0);
  assert(count(empty_mixed, Kind::ExchangeK, Mode::Mixed) == 0);
  Owner range;
  range.pending_mixed_exchange = true;
  range.complete(true, false, 11);
  assert(count(range, Kind::ExchangeK, Mode::Mixed) == 1);
  assert(count(range, Kind::ExchangeK) == 1);
  // Range-only execution and bounded nonlocal fallback must classify a Fock
  // from executed work rather than assuming mixed J accompanies every module.
  Owner range_only;
  range_only.complete(false, false, 0, {}, 17);
  assert(count(range_only, Kind::ExchangeK, Mode::Mixed) == 1);
  assert(range_only.output.precision.mixed_stage_fock_builds == 1);
  assert(range_only.refinement_iterations == 0);
  range_only.complete(false, false, 0);
  assert(range_only.output.precision.strict_stage_fock_builds == 1);
  assert(range_only.refinement_iterations == 1);
  // Replaying a mixed range source is an FP32-storage K action, not another
  // recurrence. Range-only schedules must still advance the mixed phase.
  Owner range_resident;
  range_resident.pending_mixed_range_resident = true;
  range_resident.record_precision_operator(Kind::CoulombRecurrence, Dtype::Fp32, Mode::Mixed,
                                           31, Dtype::Fp32);
  range_resident.complete(false, false, 0);
  range_resident.complete(false, false, 0);
  assert(count(range_resident, Kind::ExchangeK, Mode::Mixed, Dtype::Fp32) == 2);
  assert(count(range_resident, Kind::CoulombRecurrence, Mode::Mixed, Dtype::Fp32) == 31);
  assert(range_resident.output.precision.mixed_stage_fock_builds == 2);
  range_resident.pending_mixed_range_resident = false;
  range_resident.complete(false, false, 0);
  assert(range_resident.output.precision.strict_stage_fock_builds == 1);
  assert(range_resident.refinement_iterations == 1);
  Owner bounded_nonlocal;
  bounded_nonlocal.nonlocal_correlation = &bounded_nonlocal;
  bounded_nonlocal.device_nonlocal = true;
  bounded_nonlocal.complete(false, false, 0, {}, 0, {19, 3});
  assert(count(bounded_nonlocal, Kind::NonlocalCorrelation, Mode::Mixed) == 1);
  assert(count(bounded_nonlocal, Kind::NonlocalCorrelation) == 1);
  assert(bounded_nonlocal.output.precision.mixed_stage_fock_builds == 1);
  assert(bounded_nonlocal.refinement_iterations == 0);
  bounded_nonlocal.complete(false, false, 0, {}, 0, {0, 23});
  assert(bounded_nonlocal.output.precision.strict_stage_fock_builds == 1);
  assert(bounded_nonlocal.refinement_iterations == 1);
  assert(count(bounded_nonlocal, Kind::NonlocalCorrelation) == 2);
  Owner semilocal;
  semilocal.has_exchange = semilocal.has_range_correction = false;
  semilocal.complete(true, false, 11);
  assert(count(semilocal, Kind::ExchangeK) == 0);
  assert(count(semilocal, Kind::ExchangeK, Mode::Mixed) == 0);
  Owner nlc;
  nlc.nonlocal_correlation = &nlc;
  nlc.device_nonlocal = true;
  nlc.complete(true, false, 11);
  check_inventory(nlc, true, false, false, false, true);
  assert(count(nlc, Kind::NonlocalCorrelation) == 1);
  nlc.output.converged = true;
  nlc.publish();
  assert(nlc.output.precision_work.complete &&
         nlc.output.precision_work.operator_inventory_complete);
  assert(nlc.output.precision_work.events.back().kind ==
         scf::PrecisionWorkEventKind::FinalAudit);
  // Initializer/frozen work must stay separate from exact target iterations,
  // including the fallback receipt when no resident pair cache is active.
  for (bool cached : {false, true}) {
    Owner staged;
    staged.nonlocal_correlation = &staged;
    staged.device_nonlocal = true;
    staged.nonlocal_cache_enabled = cached;
    staged.pending_nonlocal_seed = true;
    staged.complete(false, false, 0);
    staged.pending_nonlocal_seed = false;
    staged.pending_nonlocal_frozen = true;
    staged.complete(false, false, 0);
    staged.pending_nonlocal_frozen = false;
    staged.complete(false, false, 0, {7, 11, 3});
    assert(staged.nonlocal_seed_iterations == 2 && staged.nonlocal_inner_iterations == 1);
    assert(staged.nonlocal_exact_iterations == 1 && staged.nonlocal_exact_epoch_iterations == 1);
    const std::array<std::uint64_t, 6> expected{1, 2, 1, 7, 11, cached ? 3U : 1U};
    assert(staged.output.dft_diagnostic.nonlocal_work == expected);
  }
  for (int excluded = 0; excluded < 3; ++excluded) {
    Owner partial;
    partial.device_chunk_mode = excluded == 0;
    partial.nonlocal_correlation = excluded == 1 ? &partial : nullptr;
    partial.device_nonlocal = false;
    if (excluded == 2)
      partial.options.xc_execution_schedule = scf::ScfOptions::XcExecutionSchedule::HostUnfused;
    partial.complete(true, false, 7);
    assert(partial.output.precision_work.operators.size() == 1);
    assert(count(partial, Kind::CoulombRecurrence, Mode::Mixed) == 7);
    partial.output.converged = true;
    partial.publish();
    assert(!partial.output.precision_work.complete && !partial.output.precision_work.operator_inventory_complete);
    assert(partial.output.precision_work.events.size() == 1);
  }
  Owner components;
  components.nonlocal_correlation = &components;
  components.device_nonlocal = true;
  components.record_fock_precision_work(0, 7, {11, 3});
  assert(count(components, Kind::ExchangeK, Mode::Mixed) == 1);
  assert(count(components, Kind::NonlocalCorrelation, Mode::Mixed) == 1);
  assert(count(components, Kind::NonlocalCorrelation) == 1);
  Owner overflow;
  overflow.record_precision_operator(Kind::CoulombRecurrence, Dtype::Fp32, Mode::Mixed,
                                      std::numeric_limits<std::uint64_t>::max());
  bool rejected = false;
  try { overflow.record_precision_operator(Kind::CoulombRecurrence, Dtype::Fp32, Mode::Mixed); }
  catch (const std::overflow_error&) { rejected = true; }
  assert(rejected && !overflow.output.precision_work.complete);
}
"""
    )
    cpp = tmp_path / "component_census.cpp"
    executable = tmp_path / "component_census"
    cpp.write_text(harness)
    native_cxx.build_executable(
        [cpp],
        executable,
        compile_args=(
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(ROOT / "src"),
            "-I",
            str(ROOT / "include"),
        ),
        compile_timeout=45,
    )
    subprocess.run([str(executable)], check=True, timeout=10)


def test_method_controller_defers_nonlocal_auto_to_component_schedule() -> None:
    source = (ROOT / "src/methods/dft_method.cpp").read_text(encoding="utf-8")
    assert (
        "self-consistent nonlocal correlation currently requires strict FP64"
        not in source
    )


def test_component_schedule_limits_lowering_to_qualified_density_families(
    tmp_path: Path,
    native_cxx: NativeCxx,
) -> None:
    harness = r"""
#include <cassert>
#include <optional>
#include <stdexcept>
#include "dft/cuda_ks_precision.hpp"
#include "dft/semilocal_family.hpp"
using namespace generativeqc;
using namespace generativeqc::dft;

int main() {
  using runtime::PrecisionDtype;
  assert(runtime::kExecutionPrecisionSchema == "generativeqc.compiler.execution-precision.v1");
  assert(runtime::kStrictPrecisionMathMode == "ieee-rn-no-tf32");
  for (const auto family : {SemilocalFamily::Lda, SemilocalFamily::Pbe,
                            SemilocalFamily::R2scan, SemilocalFamily::B3lyp,
                            SemilocalFamily::Wb97mv}) {
    const auto capabilities = semilocal_family_metadata(family).cuda_fast_paths;
    const auto strict = resolve_cuda_ks_precision_schedule(
        GENERATIVEQC_PRECISION_FP64, capabilities, false, false);
    assert(strict.size() == 7 && strict.is_strict_fp64() && !strict.any_lower_precision());
    assert(strict.strict_audit_dtype() == PrecisionDtype::Fp64);
    assert(strict.audit_owner() == "method-controller");
    const auto fast_fock = resolve_cuda_ks_precision_schedule(
        GENERATIVEQC_PRECISION_AUTO, capabilities, false, false, false, false, {true, true});
    assert(fast_fock.uses_lower_precision(cuda_ks_precision_region::kCoulombJ));
    assert(fast_fock.uses_lower_precision(cuda_ks_precision_region::kExactExchange));
    assert(fast_fock.uses_lower_precision(cuda_ks_precision_region::kXcMatrixContractions));
    assert(!fast_fock.uses_lower_precision(cuda_ks_precision_region::kDensityContraction));
    assert(resolve_cuda_ks_iteration_precision(fast_fock, true, true).is_strict_fp64());
    // The independently admitted DF proposal narrows only shared XC products.
    // Refinement must restore those too; no mixed J or K capability is invented.
    const auto fitted = resolve_cuda_ks_precision_schedule(
        GENERATIVEQC_PRECISION_AUTO, capabilities, true, false,
        false, false, {}, false, false, true);
    assert(fitted.uses_lower_precision(cuda_ks_precision_region::kXcMatrixContractions));
    for (const auto region : {cuda_ks_precision_region::kCoulombJ,
                             cuda_ks_precision_region::kExactExchange,
                             cuda_ks_precision_region::kDensityContraction,
                             cuda_ks_precision_region::kTau,
                             cuda_ks_precision_region::kXcPointAlgebra,
                             cuda_ks_precision_region::kFinalAudit})
      assert(!fitted.uses_lower_precision(region));
    assert(resolve_cuda_ks_iteration_precision(fitted, true, true).is_strict_fp64());
    for (const bool nonlocal_graph : {false, true}) {
      bool refused = false;
      try {
        resolve_cuda_ks_precision_schedule(
            GENERATIVEQC_PRECISION_AUTO, capabilities, true, nonlocal_graph,
            false, false, {true, false}, false, false, true);
      } catch (const std::invalid_argument&) { refused = true; }
      assert(refused);
    }
    for (const bool nonlocal_graph : {false, true}) {
      const auto pure = resolve_cuda_ks_precision_schedule(
          GENERATIVEQC_PRECISION_AUTO, capabilities, false, nonlocal_graph,
          false, false, {true, false});
      assert(pure.uses_lower_precision(cuda_ks_precision_region::kCoulombJ));
      assert(pure.uses_lower_precision(cuda_ks_precision_region::kXcMatrixContractions));
      const auto* products = pure.find(cuda_ks_precision_region::kXcMatrixContractions);
      assert(products->storage_dtype == runtime::PrecisionDtype::Fp64);
      assert(products->compute_dtype == runtime::PrecisionDtype::Fp32);
      assert(products->accumulation_dtype == runtime::PrecisionDtype::Fp32);
      assert(!pure.uses_lower_precision(cuda_ks_precision_region::kExactExchange));
      const auto hybrid = resolve_cuda_ks_precision_schedule(
          GENERATIVEQC_PRECISION_AUTO, capabilities, false, nonlocal_graph,
          false, false, {true, true}, true);
      assert(hybrid.uses_lower_precision(cuda_ks_precision_region::kExactExchange));
      assert(hybrid.uses_lower_precision(cuda_ks_precision_region::kXcMatrixContractions));
      assert(hybrid.find(cuda_ks_precision_region::kRangeExchange));
      assert(!hybrid.uses_lower_precision(cuda_ks_precision_region::kRangeExchange));
      assert(hybrid.uses_lower_precision(cuda_ks_precision_region::kNonlocalCorrelation) == nonlocal_graph);
      const auto mixed_range = resolve_cuda_ks_precision_schedule(
          GENERATIVEQC_PRECISION_AUTO, capabilities, false, nonlocal_graph,
          false, false, {true, true}, true, true);
      assert(mixed_range.uses_lower_precision(cuda_ks_precision_region::kRangeExchange));
      assert(resolve_cuda_ks_iteration_precision(mixed_range, true, true).is_strict_fp64());
      assert(resolve_cuda_ks_iteration_precision(hybrid, true, true).is_strict_fp64());
    }
    assert(strict.math_mode() == runtime::kStrictPrecisionMathMode);
    assert(!resolve_cuda_ks_precision_schedule(std::nullopt, capabilities, false, false)
                .any_lower_precision());

    const auto automatic = resolve_cuda_ks_precision_schedule(
        GENERATIVEQC_PRECISION_AUTO, capabilities, false, false);
    assert(automatic.size() == 7 && automatic.any_lower_precision());
    assert(automatic.uses_lower_precision(cuda_ks_precision_region::kCoulombJ));
    const bool density_mixed =
        cuda_xc_capability_qualified(capabilities.mixed_density_precision);
    assert(automatic.uses_lower_precision(cuda_ks_precision_region::kDensityContraction) ==
           density_mixed);
    const auto dense_execution =
        resolve_cuda_ks_iteration_precision(automatic, false, true);
    assert(dense_execution.uses_lower_precision(cuda_ks_precision_region::kCoulombJ));
    assert(dense_execution.uses_lower_precision(cuda_ks_precision_region::kDensityContraction) ==
           density_mixed);
    const auto local_execution =
        resolve_cuda_ks_iteration_precision(automatic, false, false);
    assert(local_execution.uses_lower_precision(cuda_ks_precision_region::kCoulombJ));
    assert(!local_execution.uses_lower_precision(cuda_ks_precision_region::kDensityContraction));
    // Layout fallback cannot erase a qualified J directive or mutate the input.
    const auto* executed_j = local_execution.find(cuda_ks_precision_region::kCoulombJ);
    const auto* requested_j = automatic.find(cuda_ks_precision_region::kCoulombJ);
    assert(executed_j && requested_j);
    assert(executed_j->storage_dtype == requested_j->storage_dtype);
    assert(executed_j->compute_dtype == requested_j->compute_dtype);
    assert(executed_j->accumulation_dtype == requested_j->accumulation_dtype);
    assert(executed_j->qualification == requested_j->qualification);
    assert(executed_j->math_mode == requested_j->math_mode);
    assert(local_execution.size() == automatic.size());
    assert(local_execution.audit_owner() == automatic.audit_owner());
    assert(local_execution.strict_audit_dtype() == automatic.strict_audit_dtype());
    assert(automatic.uses_lower_precision(cuda_ks_precision_region::kDensityContraction) ==
           density_mixed);
    const auto refinement =
        resolve_cuda_ks_iteration_precision(automatic, true, true);
    assert(refinement.is_strict_fp64() && refinement.size() == automatic.size());
    assert(refinement.find(cuda_ks_precision_region::kCoulombJ)->qualification.empty());
    assert(resolve_cuda_ks_iteration_precision(strict, false, true).is_strict_fp64());
    for (const auto region : {cuda_ks_precision_region::kExactExchange,
                              cuda_ks_precision_region::kTau,
                              cuda_ks_precision_region::kXcPointAlgebra,
                              cuda_ks_precision_region::kXcMatrixContractions,
                              cuda_ks_precision_region::kFinalAudit})
      assert(!automatic.uses_lower_precision(region));

    const auto* coulomb = automatic.find(cuda_ks_precision_region::kCoulombJ);
    assert(coulomb != nullptr && coulomb->storage_dtype == PrecisionDtype::Fp64 &&
           coulomb->compute_dtype == PrecisionDtype::Fp32 &&
           coulomb->accumulation_dtype == PrecisionDtype::Fp64 &&
           !coulomb->qualification.empty());
    const auto* density = automatic.find(cuda_ks_precision_region::kDensityContraction);
    assert(density != nullptr);
    assert(density->compute_dtype ==
           (density_mixed ? PrecisionDtype::Fp32 : PrecisionDtype::Fp64));
    assert(density->accumulation_dtype == PrecisionDtype::Fp64);

    const auto nonlocal =
        resolve_cuda_ks_precision_schedule(GENERATIVEQC_PRECISION_AUTO, capabilities, false, true);
    assert(nonlocal.size() == 8 && nonlocal.any_lower_precision());
    assert(nonlocal.uses_lower_precision(cuda_ks_precision_region::kCoulombJ));
    assert(!nonlocal.uses_lower_precision(cuda_ks_precision_region::kDensityContraction));
    for (const auto region : {cuda_ks_precision_region::kExactExchange,
                              cuda_ks_precision_region::kTau,
                              cuda_ks_precision_region::kXcPointAlgebra,
                              cuda_ks_precision_region::kXcMatrixContractions,
                              cuda_ks_precision_region::kNonlocalCorrelation,
                              cuda_ks_precision_region::kFinalAudit})
      assert(!nonlocal.uses_lower_precision(region));
    const auto* nonlocal_region = nonlocal.find(cuda_ks_precision_region::kNonlocalCorrelation);
    assert(nonlocal_region != nullptr &&
           nonlocal_region->compute_dtype == PrecisionDtype::Fp64 &&
           nonlocal_region->accumulation_dtype == PrecisionDtype::Fp64);

    // Nonlocal composition retains strict density even when the layout supports
    // it; strict refinement also restores the independently admitted J region.
    const auto nonlocal_execution =
        resolve_cuda_ks_iteration_precision(nonlocal, false, true);
    assert(nonlocal_execution.uses_lower_precision(cuda_ks_precision_region::kCoulombJ));
    assert(!nonlocal_execution.uses_lower_precision(cuda_ks_precision_region::kDensityContraction));
    const auto nonlocal_refinement =
        resolve_cuda_ks_iteration_precision(nonlocal, true, true);
    assert(nonlocal_refinement.size() == 8 && nonlocal_refinement.is_strict_fp64());

    for (const bool nonlocal_graph : {false, true}) {
      bool rejected = false;
      try {
        resolve_cuda_ks_precision_schedule(GENERATIVEQC_PRECISION_AUTO, capabilities, true,
                                           nonlocal_graph);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      assert(rejected);
    }
  }
  // Refinement must include future regions, not just today's J/density pair.
  auto extended = resolve_cuda_ks_precision_schedule(GENERATIVEQC_PRECISION_AUTO,
      semilocal_family_metadata(SemilocalFamily::Pbe).cuda_fast_paths, false, false);
  extended.add_region("extra.component", runtime::fp32_compute_fp64_accumulation("extra-gate"));
  const auto local = resolve_cuda_ks_iteration_precision(extended, false, false);
  assert(local.uses_lower_precision("extra.component"));
  assert(local.find("extra.component")->qualification == "extra-gate");
  const auto refinement = resolve_cuda_ks_iteration_precision(extended, true, false);
  assert(refinement.size() == 8 && refinement.is_strict_fp64());
  assert(extended.uses_lower_precision("extra.component"));
  // Strict regions never invoke the predicate or become candidates for lowering.
  unsigned visits = 0;
  const auto unchanged = refinement.filter_lower_precision([&](const runtime::PrecisionRegion&) {
    ++visits;
    return true;
  });
  assert(visits == 0 && unchanged.is_strict_fp64());
  bool rejected = false;
  try {
    resolve_cuda_ks_precision_schedule(static_cast<generativeqc_precision_mode>(999),
                                       CudaXcFastPathCapabilities{}, false, false);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
}
"""
    cpp = tmp_path / "component_schedule.cpp"
    executable = tmp_path / "component_schedule"
    cpp.write_text(harness)
    native_cxx.build_executable(
        [cpp],
        executable,
        compile_args=(
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(ROOT / "src"),
            "-I",
            str(ROOT / "include"),
        ),
        compile_timeout=45,
    )
    subprocess.run([str(executable)], check=True, timeout=10)
