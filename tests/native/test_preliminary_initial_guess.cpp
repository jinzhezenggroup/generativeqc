#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "dft/xc.hpp"
#include "generativeqc/generativeqc.hpp"
#include "molecule/basis.hpp"
#include "scf/fock_prepared.hpp"
#include "scf/initial_guess/huckel_capacity.hpp"
#include "scf/initial_guess/minao.hpp"
#include "scf/mean_field.hpp"
#include "scf/preliminary_guess.hpp"
#include "scf/reference/linalg.hpp"
#include "scf/reference/observation.hpp"

// Private shape-only resource query; deliberately not added to the stable public ABI.
extern "C" int generativeqc_resource_minao_numeric_capacity_v1(std::size_t target_aos,
                                                               const std::int32_t* atomic_numbers,
                                                               std::size_t atom_count,
                                                               std::uint64_t* output);
extern "C" int generativeqc_resource_huckel_numeric_capacity_v1(
    const std::int32_t* atomic_numbers, std::size_t atom_count, const std::uint32_t* shell_atoms,
    const std::uint32_t* angular_momenta, const std::uint64_t* primitive_counts,
    std::size_t shell_count, int representation, std::uint32_t diis_history, std::uint64_t* output);
extern "C" int generativeqc_resource_preliminary_cpu_shape_v1(
    const generativeqc_initial_guess_options*, const std::uint64_t*, std::size_t,
    const std::int32_t*, std::size_t, const generativeqc::scf::initial_guess::HuckelShellShape*,
    std::size_t, int, std::int64_t, std::uint32_t, std::uint32_t, std::uint64_t*, std::size_t);
extern "C" int generativeqc_resource_preliminary_cpu_shape_v2(
    const generativeqc_initial_guess_options*, const std::uint64_t*, std::size_t,
    const std::int32_t*, std::size_t, const generativeqc::scf::initial_guess::HuckelShellShape*,
    std::size_t, int, std::int64_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint64_t*,
    std::size_t);

namespace {
using namespace generativeqc;
using namespace scf::initial_guess;
static_assert(std::is_same_v<decltype(generativeqc_initial_guess_capabilities_v1()), uint32_t>);
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
template <class F>
void invalid(F&& action) {
  try {
    action();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("invalid preliminary request was accepted");
}
core::System water() {
  core::System s;
  s.multiplicity = 1;
  s.basis_representation = GENERATIVEQC_BASIS_CARTESIAN;
  s.atoms = {{8, {0, 0, 0}}, {1, {0, -1.43233673, 1.10715266}}, {1, {0, 1.43233673, 1.10715266}}};
  s.shells = {
      {0, 0, {{130.70932, .15432897}, {23.808861, .53532814}, {6.4436083, .44463454}}},
      {0, 0, {{5.0331513, -.09996723}, {1.1695961, .39951283}, {.3803890, .70011547}}},
      {0, 1, {{5.0331513, .15591627}, {1.1695961, .60768372}, {.3803890, .39195739}}},
      {1, 0, {{3.425250914, .1543289673}, {.6239137298, .5353281423}, {.168855404, .4446345422}}},
      {2, 0, {{3.425250914, .1543289673}, {.6239137298, .5353281423}, {.168855404, .4446345422}}},
  };
  std::string detail;
  require(molecule::validate_and_normalize(s, detail) == GENERATIVEQC_STATUS_SUCCESS,
          "bad fixture");
  return s;
}

void check_compact_preliminary_inventory() {
  const auto system = water();
  const std::array<std::int32_t, 3> elements{8, 1, 1};
  const std::array<HuckelShellShape, 5> shells{
      {{0, 0, 3}, {0, 0, 3}, {0, 1, 3}, {1, 0, 3}, {2, 0, 3}}};
  const std::array<std::uint64_t, 5> topology{7, 7, 5, 15, 1};
  std::array<std::uint64_t, 5> result{};
  for (auto kind : {GENERATIVEQC_INITIAL_GUESS_HF, GENERATIVEQC_INITIAL_GUESS_LDA,
                    GENERATIVEQC_INITIAL_GUESS_MINAO, GENERATIVEQC_INITIAL_GUESS_HUCKEL}) {
    generativeqc_initial_guess_options descriptor{};
    descriptor.struct_size = sizeof(descriptor);
    descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
    descriptor.kind = kind;
    auto policy = *preliminary_options(&descriptor);
    const auto native = cpu_direct_preliminary_inventory(system, policy, false);
    const bool huckel = kind == GENERATIVEQC_INITIAL_GUESS_HUCKEL;
    const bool topology_budget = huckel || kind == GENERATIVEQC_INITIAL_GUESS_MINAO;
    const auto query = [&](const auto& shape) {
      return generativeqc_resource_preliminary_cpu_shape_v1(
          &descriptor, shape.data(), shape.size(), elements.data(), elements.size(),
          huckel ? shells.data() : nullptr, huckel ? shells.size() : 0, system.basis_representation,
          system.electron_count, system.multiplicity, 0, result.data(), result.size());
    };
    require(query(topology) == 0 && result[0] == native.required_numeric_bytes &&
                result[1] == native.maximum_numeric_bytes && result[2] == native.seed_bytes &&
                result[3] == native.workspace_bytes && result[4] == 0,
            "compact and normalized CPU preliminary inventories disagree");
    require(result[1] == (topology_budget ? result[0] : 256U << 20),
            "zero descriptor cap did not resolve to the provider default");
    descriptor.maximum_numeric_bytes = native.required_numeric_bytes - 1;
    require(query(topology) == 0 && result[0] == native.required_numeric_bytes &&
                result[1] == descriptor.maximum_numeric_bytes && !result[2] && !result[3] &&
                result[4] == 1,
            "local cap skip charged a CPU preliminary owner");
    const auto committed = result;
    auto invalid_shape = topology;
    invalid_shape[0] = huckel ? 6 : 0;
    require(query(invalid_shape) != 0 && result == committed,
            "malformed compact CPU preliminary input changed the previous receipt");
  }

  for (const bool huckel : {false, true}) {
    generativeqc_initial_guess_options descriptor{};
    descriptor.struct_size = sizeof(descriptor);
    descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
    descriptor.kind =
        huckel ? GENERATIVEQC_INITIAL_GUESS_AUTO_HUCKEL_CPU : GENERATIVEQC_INITIAL_GUESS_AUTO_CPU;
    auto policy = *preliminary_options(&descriptor);
    policy.automatic_cpu = false;
    const auto layout = cpu_direct_preliminary_inventory(system, policy, false);
    const auto kind = static_cast<std::uint64_t>(policy.kind);
    descriptor.maximum_numeric_bytes = layout.required_numeric_bytes;
    std::array<std::uint64_t, 6> automatic{};
    const auto query = [&](const auto& numbers, unsigned spin, unsigned ecp,
                           unsigned multiplicity) {
      return generativeqc_resource_preliminary_cpu_shape_v2(
          &descriptor, topology.data(), topology.size(), numbers.data(), numbers.size(),
          huckel ? shells.data() : nullptr, huckel ? shells.size() : 0, system.basis_representation,
          system.electron_count, multiplicity, ecp, spin, automatic.data(), automatic.size());
    };
    require(
        query(elements, 1, 0, 1) == 0 &&
            automatic == std::array{layout.required_numeric_bytes, layout.required_numeric_bytes,
                                    layout.seed_bytes, layout.workspace_bytes, UINT64_C(0), kind},
        "automatic compact admission disagrees with explicit capacity");
    --descriptor.maximum_numeric_bytes;
    const auto cap = descriptor.maximum_numeric_bytes;
    require(query(elements, 1, 0, 1) == 0 &&
                automatic == std::array{layout.required_numeric_bytes, cap, UINT64_C(0),
                                        UINT64_C(0), UINT64_C(1), kind},
            "local cap skip lost the resolved provider");
    const std::array declined{UINT64_C(0), cap, UINT64_C(0), UINT64_C(0), UINT64_C(3), UINT64_C(0)};
    require(query(elements, 2, 0, 1) == 0 && automatic == declined,
            "unrestricted singlet was conflated with a restricted target");
    require(query(elements, 1, 1, 1) == 0 && automatic == declined,
            "ECP target reserved a cold seed");
    require(query(elements, 1, 0, 3) == 0 && automatic == declined,
            "nonsinglet target reserved a cold seed");
    require(query(std::array<std::int32_t, 3>{20, 1, 1}, 1, 0, 1) == 0 && automatic == declined,
            "out-of-domain element reserved a cold seed");
    require(query(elements, 0, 0, 1) != 0 && automatic == declined,
            "invalid spin metadata modified the receipt");
  }
}
void matched(const scf::ScfResult& a, const scf::ScfResult& b) {
  require(a.converged && b.converged, "SCF did not converge");
  require(std::abs(a.energy - b.energy) < 1e-8, "target energy changed");
  require(a.density.size() == b.density.size(), "target density shape changed");
  for (size_t i = 0; i < a.density.size(); ++i)
    require(std::abs(a.density[i] - b.density[i]) < 1e-6, "target SCF branch changed");
}
std::size_t observed_preparation_calls = 0;
std::size_t observe_preparation(const char*, std::size_t) noexcept {
  return ++observed_preparation_calls;
}
void finish_observation(std::size_t, int) noexcept {}
void check() {
  require(generativeqc_initial_guess_options_version() == 1,
          "provider capabilities must not change the options schema");
  require(
      generativeqc_initial_guess_capabilities_v1() ==
          (GENERATIVEQC_INITIAL_GUESS_CAPABILITY_HF | GENERATIVEQC_INITIAL_GUESS_CAPABILITY_LDA |
           GENERATIVEQC_INITIAL_GUESS_CAPABILITY_MINAO |
           GENERATIVEQC_INITIAL_GUESS_CAPABILITY_AUTO_CPU |
           GENERATIVEQC_INITIAL_GUESS_CAPABILITY_HUCKEL |
           GENERATIVEQC_INITIAL_GUESS_CAPABILITY_HUCKEL_CUDA_RHF |
           GENERATIVEQC_INITIAL_GUESS_CAPABILITY_HUCKEL_DF |
           GENERATIVEQC_INITIAL_GUESS_CAPABILITY_AUTO_HUCKEL_CPU),
      "native preliminary provider capability mask drifted");
  require(!preliminary_options(nullptr), "default must remain disabled");
  generativeqc_initial_guess_options descriptor{};
  descriptor.struct_size = sizeof(descriptor);
  descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
  descriptor.kind = GENERATIVEQC_INITIAL_GUESS_HF;
  auto parsed = preliminary_options(&descriptor);
  require(parsed && parsed->max_iterations == 32, "bounded descriptor defaults changed");
  descriptor.max_iterations = 65;
  invalid([&] { preliminary_options(&descriptor); });
  descriptor.max_iterations = 0;
  descriptor.energy_tolerance = std::numeric_limits<double>::quiet_NaN();
  invalid([&] { preliminary_options(&descriptor); });
  descriptor.energy_tolerance = 0;
  descriptor.radial_points = 8;
  invalid([&] { preliminary_options(&descriptor); });
  descriptor.radial_points = 0;
  descriptor.kind = GENERATIVEQC_INITIAL_GUESS_MINAO;
  parsed = preliminary_options(&descriptor);
  require(parsed && parsed->kind == PreliminaryKind::Minao, "MINAO descriptor was not parsed");
  descriptor.radial_points = 8;
  invalid([&] { preliminary_options(&descriptor); });
  descriptor.radial_points = 0;
  descriptor.kind = GENERATIVEQC_INITIAL_GUESS_AUTO_CPU;
  parsed = preliminary_options(&descriptor);
  require(parsed && parsed->kind == PreliminaryKind::Minao && parsed->automatic_cpu,
          "automatic CPU descriptor was not parsed");
  descriptor.kind = GENERATIVEQC_INITIAL_GUESS_HUCKEL;
  parsed = preliminary_options(&descriptor);
  require(parsed && parsed->kind == PreliminaryKind::Huckel && !parsed->automatic_cpu,
          "Huckel descriptor was not parsed");
  descriptor.kind = GENERATIVEQC_INITIAL_GUESS_AUTO_HUCKEL_CPU;
  parsed = preliminary_options(&descriptor);
  require(parsed && parsed->kind == PreliminaryKind::Huckel && parsed->automatic_cpu,
          "automatic Huckel CPU descriptor was not parsed");
  descriptor.max_iterations = 65;
  invalid([&] { preliminary_options(&descriptor); });
  descriptor.max_iterations = 0;
  descriptor.radial_points = 8;
  invalid([&] { preliminary_options(&descriptor); });
  descriptor.radial_points = 0;
  descriptor.kind = static_cast<generativeqc_initial_guess_kind>(99);
  invalid([&] { preliminary_options(&descriptor); });

  const auto system = water();
  PreliminaryOptions minao_resource_policy;
  minao_resource_policy.kind = PreliminaryKind::Minao;
  const std::int32_t z[] = {8, 1, 1};
  std::uint64_t minao_query_bytes = 0;
  const auto exact_native_bytes = preliminary_numeric_capacity(system, minao_resource_policy);
  // The same compact shape used by Python must match actual SDK preparation,
  // including repeated contractions on one atom and every admitted DIIS size.
  const std::uint32_t shell_atoms[]{0, 0, 0, 1, 2}, angular[]{0, 0, 1, 0, 0};
  const std::uint64_t primitives[]{3, 3, 3, 3, 3};
  PreliminaryOptions huckel_policy;
  huckel_policy.kind = PreliminaryKind::Huckel;
  for (unsigned history : {1U, 8U, 16U}) {
    huckel_policy.diis_history = history;
    std::uint64_t capacity = 0;
    require(generativeqc_resource_huckel_numeric_capacity_v1(z, 3, shell_atoms, angular, primitives,
                                                             5, system.basis_representation,
                                                             history, &capacity) == 0 &&
                capacity == preliminary_numeric_capacity(system, huckel_policy),
            "Huckel compact query disagrees with native preparation");
    const auto retained = capacity;
    require(generativeqc_resource_huckel_numeric_capacity_v1(z, 3, shell_atoms, angular, primitives,
                                                             5, system.basis_representation, 17,
                                                             &capacity) != 0 &&
                capacity == retained,
            "invalid Huckel query published a partial allowance");
  }
  require(generativeqc_resource_minao_numeric_capacity_v1(molecule::ao_count(system), z, 3,
                                                          &minao_query_bytes) == 0 &&
              minao_query_bytes == exact_native_bytes,
          "MINAO shape-only resource query differs from preparation admission");
  minao_query_bytes = 123;
  require(generativeqc_resource_minao_numeric_capacity_v1(0, z, 3, &minao_query_bytes) != 0 &&
              minao_query_bytes == 123,
          "invalid native MINAO AO topology overwrote the result");
  const std::int32_t unsupported[] = {19};
  require(generativeqc_resource_minao_numeric_capacity_v1(molecule::ao_count(system), unsupported,
                                                          1, &minao_query_bytes) != 0 &&
              minao_query_bytes == 123,
          "unsupported native MINAO element overwrote the result");
  require(generativeqc_resource_minao_numeric_capacity_v1(molecule::ao_count(system), nullptr, 3,
                                                          &minao_query_bytes) != 0 &&
              minao_query_bytes == 123,
          "null native MINAO atom inventory overwrote the result");
  auto spec = scf::make_global_hybrid_fock_spec(scf::FockSpin::Restricted, .25);
  scf::PreparedFockPlan plan(system, nullptr, scf::resolve_fock_build(spec, scf::FockBackend::Cpu));
  dft::AoBasis basis(system);
  dft::MolecularGrid grid(system, {1, 16, 8, 16, 3, 1e-12});
  scf::ScfOptions controls;
  controls.compute_forces = false;
  controls.precision_mode = GENERATIVEQC_PRECISION_FP64;
  controls.semilocal_exchange_scale = .75;
  const auto baseline = scf::run_pbe_rks(plan, basis, grid, controls);
  require(!baseline.preliminary_guess.requested_kind, "default ran preliminary SCF");
  require(admit_preliminary_density(plan, baseline.density) == baseline.density,
          "valid candidate was repaired instead of transferred");
  auto bad_density = baseline.density;
  for (auto& value : bad_density) value *= 1.1;
  invalid([&] { admit_preliminary_density(plan, bad_density); });
  bad_density = baseline.density;
  bad_density[1] += 1e-3;
  invalid([&] { admit_preliminary_density(plan, bad_density); });
  bad_density = baseline.density;
  bad_density[0] = std::numeric_limits<double>::quiet_NaN();
  invalid([&] { admit_preliminary_density(plan, bad_density); });
  for (auto kind : {PreliminaryKind::HartreeFock, PreliminaryKind::Lda}) {
    controls.preliminary_guess = PreliminaryOptions{};
    controls.preliminary_guess->kind = kind;
    const auto seeded = scf::run_pbe_rks(plan, basis, grid, controls);
    matched(baseline, seeded);
    require(
        seeded.preliminary_guess.outcome == PreliminaryOutcome::Used && seeded.initial_density_used,
        "preliminary provider was not used");
    require(seeded.preliminary_guess.target_attempts == 1 &&
                seeded.preliminary_guess.preliminary_iterations > 0,
            "preliminary work census missing");
    require(seeded.preliminary_guess.work_counters_complete, "completed solve has partial census");
    const auto warm = scf::run_pbe_rks(plan, basis, grid, controls, &baseline.density);
    matched(baseline, warm);
    require(warm.preliminary_guess.outcome == PreliminaryOutcome::ExplicitDensity &&
                warm.preliminary_guess.preliminary_iterations == 0 &&
                warm.preliminary_guess.preparation_seconds == 0,
            "explicit density lost priority");
    const auto exact_cap = preliminary_numeric_capacity(system, *controls.preliminary_guess);
    controls.preliminary_guess->maximum_numeric_bytes = exact_cap;
    const auto boundary = scf::run_pbe_rks(plan, basis, grid, controls);
    require(boundary.preliminary_guess.outcome == PreliminaryOutcome::Used,
            "exact numeric cap was not admitted");
    controls.preliminary_guess->maximum_numeric_bytes = exact_cap - 1;
    const auto below = scf::run_pbe_rks(plan, basis, grid, controls);
    require(below.preliminary_guess.outcome == PreliminaryOutcome::BudgetSkipped,
            "one byte below numeric cap was admitted");
    controls.preliminary_guess->maximum_numeric_bytes = 1;
    const auto budget = scf::run_pbe_rks(plan, basis, grid, controls);
    matched(baseline, budget);
    require(budget.preliminary_guess.outcome == PreliminaryOutcome::BudgetSkipped &&
                !budget.initial_density_used,
            "budget did not keep core fallback");
    controls.preliminary_guess->maximum_numeric_bytes = 256U << 20;
    controls.preliminary_guess->max_iterations = 1;
    const auto failed = scf::run_pbe_rks(plan, basis, grid, controls);
    matched(baseline, failed);
    require(failed.preliminary_guess.outcome == PreliminaryOutcome::PreparationFailed &&
                !failed.initial_density_used,
            "failed preparation did not keep core fallback");
  }

  controls.preliminary_guess = PreliminaryOptions{};
  controls.preliminary_guess->kind = PreliminaryKind::Minao;
  const auto& ints = plan.one_electron();
  const auto x = scf::reference::symmetric_orthogonalizer(ints.overlap, ints.nbf);
  const auto raw_minao = minao_density(system, ints, x);
  require(raw_minao.source_aos == 7 && raw_minao.source_primitives > 0,
          "water MINAO source inventory changed");
  require(std::abs(raw_minao.source_electrons - 10.0) < 1e-12,
          "water MINAO atomic occupations changed");
  require(raw_minao.density.size() == ints.nbf * ints.nbf &&
              std::isfinite(raw_minao.projected_electrons),
          "MINAO projection shape/trace is invalid");
  invalid([&] {
    admit_preliminary_density(plan, normalized_warm_density(system, ints, raw_minao.density));
  });
  const auto admitted_minao = admissible_minao_density(system, ints, x, raw_minao.density);
  require(admit_preliminary_density(plan, admitted_minao) == admitted_minao,
          "MINAO construction did not satisfy the unchanged strict seed gate");
  require(std::abs(raw_minao.projected_electrons - 9.860917687841592) < 1e-10,
          "raw pinned MINAO projection changed");
  unsigned eigen_calls = 0;
  const EigenOperation observed_eigen = [&](const auto& matrix, const auto* overlap,
                                            const auto* orthogonalizer, std::size_t dimension) {
    require(!overlap && !orthogonalizer && dimension == ints.nbf,
            "MINAO requested an incompatible backend eigen operation");
    ++eigen_calls;
    return scf::reference::symmetric_eigen(matrix, dimension);
  };
  PreliminaryDiagnostic injected_diagnostic;
  const auto injected = prepare_preliminary_density(plan, *controls.preliminary_guess,
                                                    injected_diagnostic, observed_eigen);
  require(injected && eigen_calls == 4 && injected_diagnostic.outcome == PreliminaryOutcome::Used &&
              injected_diagnostic.preliminary_fock_builds == 0,
          "MINAO did not route every construction and validation solve through its backend");
  for (std::size_t index = 0; index < admitted_minao.size(); ++index)
    require(std::abs((*injected)[index] - admitted_minao[index]) < 1e-10,
            "backend eigen injection changed the admitted MINAO density");
  bool product_used = false;
  const MatrixProductOperation observed_product = [&](const auto& a, const auto& b, std::size_t n,
                                                      bool ta, bool tb) {
    product_used = true;
    return scf::reference::multiply(ta ? scf::reference::transpose(a, n) : a,
                                    tb ? scf::reference::transpose(b, n) : b, n);
  };
  const auto product_seed = prepare_preliminary_density(
      plan, *controls.preliminary_guess, injected_diagnostic, observed_eigen, observed_product);
  require(product_used && product_seed && *product_seed == *injected,
          "borrowed validation products changed the MINAO seed");
  const MatrixProductOperation failed_product = [](const auto&, const auto&, std::size_t, bool,
                                                   bool) -> Matrix {
    throw std::runtime_error("injected seed product failure");
  };
  bool product_failed = false;
  try {
    (void)prepare_preliminary_density(plan, *controls.preliminary_guess, injected_diagnostic,
                                      observed_eigen, failed_product);
  } catch (const std::runtime_error&) {
    product_failed = true;
  }
  require(product_failed, "failed borrowed product silently used a reference retry");
  const EigenOperation invalid_eigen = [](const auto&, const auto*, const auto*, std::size_t) {
    return scf::reference::EigenResult{};
  };
  try {
    admissible_minao_density(system, ints, x, raw_minao.density, invalid_eigen);
    throw std::logic_error("MINAO accepted a malformed backend eigenframe");
  } catch (const std::runtime_error&) {
  }
  const auto minao = scf::run_pbe_rks(plan, basis, grid, controls);
  matched(baseline, minao);
  require(minao.preliminary_guess.outcome == PreliminaryOutcome::Used &&
              minao.preliminary_guess.preliminary_iterations == 0 &&
              minao.preliminary_guess.preliminary_fock_builds == 0 && minao.initial_density_used,
          "MINAO did not remain a zero-Fock initial-density provider");
  const auto minao_cap = preliminary_numeric_capacity(system, *controls.preliminary_guess);
  require(minao_cap > 0 && minao_cap < (256U << 20), "MINAO capacity is not bounded");
  controls.preliminary_guess->maximum_numeric_bytes = minao_cap;
  const auto minao_boundary = scf::run_pbe_rks(plan, basis, grid, controls);
  matched(baseline, minao_boundary);
  require(minao_boundary.preliminary_guess.outcome == PreliminaryOutcome::Used,
          "exact MINAO numeric cap was not admitted");
  controls.preliminary_guess->maximum_numeric_bytes = minao_cap - 1;
  scf::reference::observation::Observer observer{observe_preparation, finish_observation};
  scf::reference::observation::active = &observer;
  PreliminaryDiagnostic skipped_diagnostic;
  const auto eigen_calls_before_budget = eigen_calls;
  const auto skipped = prepare_preliminary_density(plan, *controls.preliminary_guess,
                                                   skipped_diagnostic, observed_eigen);
  scf::reference::observation::active = nullptr;
  require(!skipped && eigen_calls == eigen_calls_before_budget && observed_preparation_calls == 0 &&
              skipped_diagnostic.outcome == PreliminaryOutcome::BudgetSkipped &&
              skipped_diagnostic.preparation_numeric_capacity == minao_cap,
          "MINAO budget was not checked before numeric preparation");
  const auto minao_budget = scf::run_pbe_rks(plan, basis, grid, controls);
  matched(baseline, minao_budget);
  require(minao_budget.preliminary_guess.outcome == PreliminaryOutcome::BudgetSkipped &&
              !minao_budget.initial_density_used,
          "MINAO budget did not keep core fallback");
  controls.preliminary_guess->maximum_numeric_bytes = 256U << 20;

  unsigned calls = 0;
  // Explicit control-flow doubles, not numerical evidence: discarded attempts
  // must never publish success or leave a proposed density attached to retry.
  auto retried = run_with_preliminary_guess(plan, controls, nullptr, 0, [&](const auto* seed) {
    ++calls;
    require((calls == 1) == (seed != nullptr), "core retry retained candidate seed");
    auto r = baseline;
    r.converged = calls == 2;
    r.dft_diagnostic.coulomb_exchange_work = {true, calls, 0};
    return r;
  });
  require(calls == 2 && retried.converged && retried.preliminary_guess.target_attempts == 2 &&
              retried.preliminary_guess.outcome == PreliminaryOutcome::TargetRetried &&
              retried.preliminary_guess.discarded_target_iterations == baseline.iterations,
          "nonconvergence retry was not bounded/counted");
  require(retried.dft_diagnostic.coulomb_exchange_work.complete &&
              retried.dft_diagnostic.coulomb_exchange_work.coulomb_applications == 3 &&
              retried.dft_diagnostic.coulomb_exchange_work.exchange_applications == 0,
          "discarded target provider work was lost");
  calls = 0;
  retried = run_with_preliminary_guess(plan, controls, nullptr, 0, [&](const auto*) {
    if (++calls == 1) throw std::runtime_error("synthetic numerical failure");
    auto returned = baseline;
    returned.dft_diagnostic.coulomb_exchange_work = {true, 2, 0};
    return returned;
  });
  require(calls == 2 && !retried.preliminary_guess.work_counters_complete,
          "exception census was certified");
  require(!retried.dft_diagnostic.coulomb_exchange_work.complete,
          "cold retry repaired missing discarded target provider work");
  calls = 0;
  try {
    (void)run_with_preliminary_guess(plan, controls, nullptr, 0,
                                     [&](const auto*) -> scf::ScfResult {
                                       ++calls;
                                       throw std::bad_alloc();
                                     });
    throw std::runtime_error("allocation failure swallowed");
  } catch (const std::bad_alloc&) {
    require(calls == 1, "allocation failure retried");
  }
  for (const auto kind : {PreliminaryKind::Minao, PreliminaryKind::Huckel}) {
    auto typed_controls = controls;
    typed_controls.preliminary_guess->kind = kind;
    for (const auto status : {GENERATIVEQC_STATUS_CUDA_ERROR, GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                              GENERATIVEQC_STATUS_NOT_IMPLEMENTED}) {
      calls = 0;
      try {
        (void)run_with_preliminary_guess(
            plan, typed_controls, nullptr, 0, [&](const auto*) -> scf::ScfResult {
              ++calls;
              throw generativeqc::Error(status, "typed target failure");
            });
        throw std::logic_error("typed target failure swallowed");
      } catch (const generativeqc::Error& error) {
        require(error.status() == status && calls == 1,
                "terminal target status was changed or retried");
      }
      calls = 0;
      const EigenOperation failed_eigen = [&](const auto&, const auto*, const auto*,
                                              auto) -> scf::reference::EigenResult {
        throw generativeqc::Error(status, "typed seed admission failure");
      };
      try {
        (void)run_with_preliminary_guess(
            plan, typed_controls, nullptr, 0,
            [&](const auto*) {
              ++calls;
              return baseline;
            },
            failed_eigen);
        throw std::logic_error("typed seed failure swallowed");
      } catch (const generativeqc::Error& error) {
        require(error.status() == status && calls == 0,
                "terminal seed status started an Hcore target");
      }
    }
  }
  auto force = controls;
  force.compute_forces = true;
  validate_preliminary_target(system, plan.strategy(), force);
  force.preliminary_guess->kind = PreliminaryKind::HartreeFock;
  invalid([&] { validate_preliminary_target(system, plan.strategy(), force); });
  auto spin = system;
  spin.multiplicity = 3;
  invalid([&] { validate_preliminary_target(spin, plan.strategy(), controls); });
  auto ecp = system;
  ecp.atoms[0].ecp_core = 2;
  invalid([&] { validate_preliminary_target(ecp, plan.strategy(), controls); });
  auto mixed = controls;
  mixed.precision_mode = GENERATIVEQC_PRECISION_AUTO;
  invalid([&] { validate_preliminary_target(system, plan.strategy(), mixed); });

  auto fitted = scf::resolve_fock_build(
      scf::make_hf_fock_spec(scf::FockSpin::Restricted, scf::FockApproximation::DensityFitted),
      scf::FockBackend::Cpu);
  auto huckel = controls;
  huckel.preliminary_guess->kind = PreliminaryKind::Huckel;
  validate_preliminary_target(system, fitted, huckel);
  invalid([&] { validate_preliminary_target(system, fitted, controls); });

  // The exact same optional policy is shared by the ordinary RHF target.
  spec = scf::make_hf_fock_spec(scf::FockSpin::Restricted);
  spec.derivative_order = 0;
  scf::PreparedFockPlan hf(system, nullptr, scf::resolve_fock_build(spec, scf::FockBackend::Cpu));
  controls.resolved_fock_build = hf.strategy();
  controls.preliminary_guess.reset();
  const auto cold_hf = scf::run_prepared_fock_strategy(hf, controls);
  controls.preliminary_guess = PreliminaryOptions{};
  matched(cold_hf, scf::run_prepared_fock_strategy(hf, controls));
}
}  // namespace
void check_automatic_policy() {
  generativeqc_initial_guess_auto_policy request{};
  request.struct_size = sizeof(request);
  request.abi_version = GENERATIVEQC_ABI_VERSION;
  request.method = GENERATIVEQC_METHOD_RHF;
  request.backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
  request.precision_mode = GENERATIVEQC_PRECISION_FP64;
  request.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
  request.restricted = 1;
  uint32_t kind = 99;
  const auto resolve = [&] {
    require(generativeqc_initial_guess_auto_kind_v1(&request, &kind) == GENERATIVEQC_STATUS_SUCCESS,
            "automatic policy query failed");
    return kind;
  };
  require(resolve() == GENERATIVEQC_INITIAL_GUESS_MINAO, "CPU RHF model declined");
  const int32_t water_numbers[] = {8, 1, 1};
  request.atomic_numbers = water_numbers;
  request.atom_count = 3;
  require(resolve() == GENERATIVEQC_INITIAL_GUESS_MINAO, "H-Ar system declined");
  const auto resolve_system = [&](int64_t electrons, uint32_t multiplicity) {
    require(generativeqc_initial_guess_auto_system_kind_v1(&request, electrons, multiplicity,
                                                           &kind) == GENERATIVEQC_STATUS_SUCCESS,
            "automatic system policy query failed");
    return kind;
  };
  require(resolve_system(10, 1) == GENERATIVEQC_INITIAL_GUESS_MINAO, "singlet population declined");
  require(resolve_system(0, 1) == 0, "zero-electron MINAO admitted");
  require(resolve_system(9, 2) == 0, "open-shell MINAO admitted");
  require(resolve_system(10, 3) == 0, "triplet MINAO admitted");
  for (const auto population : {std::pair<int64_t, uint32_t>{-1, 1}, {10, 0}}) {
    kind = 99;
    require(generativeqc_initial_guess_auto_system_kind_v1(&request, population.first,
                                                           population.second, &kind) ==
                    GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
                kind == 99,
            "invalid system population changed output");
  }
  const int32_t mixed_numbers[] = {2, 20};
  request.atomic_numbers = mixed_numbers;
  request.atom_count = 2;
  require(resolve() == 0, "heavy element admitted");
  request.atomic_numbers = water_numbers;
  request.atom_count = 3;
  request.has_ecp = 1;
  require(resolve() == 0, "ECP admitted");
  request.has_ecp = 0;
  request.restricted = 0;
  require(resolve() == 0, "unrestricted spin admitted");
  request.restricted = 1;
  request.method = GENERATIVEQC_METHOD_UHF;
  require(resolve() == 0, "UHF carrier admitted");
  request.method = GENERATIVEQC_METHOD_MP2;
  require(resolve() == 0, "correlated method admitted");
  request.method = GENERATIVEQC_METHOD_RHF;
  request.backend = GENERATIVEQC_BACKEND_CUDA;
  require(resolve() == 0, "CUDA HF admitted");
  request.method = GENERATIVEQC_METHOD_PBE_RKS;
  require(resolve() == GENERATIVEQC_INITIAL_GUESS_MINAO, "CUDA KS policy declined");
  request.precision_mode = GENERATIVEQC_PRECISION_AUTO;
  require(resolve() == 0, "mixed precision admitted");
  request.precision_mode = GENERATIVEQC_PRECISION_FP64;
  request.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CUDA;
  require(resolve() == 0, "DF admitted");
  request.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
  require(resolve() == 0, "CPU DF admitted");
  request.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_AUTO;
  require(resolve() == 0, "automatic DF admitted");
  request.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;

  const auto failure = [&](generativeqc_status expected) {
    kind = 99;
    require(generativeqc_initial_guess_auto_kind_v1(&request, &kind) == expected,
            "invalid automatic policy status");
    require(kind == 99, "failed policy query modified output");
  };
  request.restricted = 2;
  failure(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  request.restricted = 1;
  request.has_ecp = 2;
  failure(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  request.has_ecp = 0;
  request.backend = -1;
  failure(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  request.backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
  request.precision_mode = -1;
  failure(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  request.precision_mode = GENERATIVEQC_PRECISION_FP64;
  request.density_fitting_mode = -1;
  failure(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  request.density_fitting_mode = GENERATIVEQC_DENSITY_FITTING_NONE;
  const int32_t invalid_numbers[] = {0, 119};
  request.atomic_numbers = invalid_numbers;
  request.atom_count = 1;
  failure(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  request.atomic_numbers = invalid_numbers + 1;
  failure(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  request.atomic_numbers = nullptr;
  failure(GENERATIVEQC_STATUS_INVALID_ARGUMENT);
  request.atom_count = 0;
  kind = 99;
  require(generativeqc_initial_guess_auto_system_kind_v1(&request, 2, 1, &kind) ==
                  GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              kind == 99,
          "system policy accepted model-only input");
  request.struct_size = 0;
  failure(GENERATIVEQC_STATUS_ABI_MISMATCH);
  request.struct_size = sizeof(request);
  request.abi_version = GENERATIVEQC_ABI_VERSION + 1;
  failure(GENERATIVEQC_STATUS_ABI_MISMATCH);
  request.abi_version = GENERATIVEQC_ABI_VERSION;
  request.method = -1;
  failure(GENERATIVEQC_STATUS_NOT_IMPLEMENTED);
  require(generativeqc_initial_guess_auto_kind_v1(nullptr, &kind) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "null policy request accepted");
  require(generativeqc_initial_guess_auto_kind_v1(&request, nullptr) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "null policy output accepted");
  require(generativeqc_initial_guess_auto_system_kind_v1(nullptr, 2, 1, &kind) ==
              GENERATIVEQC_STATUS_INVALID_ARGUMENT,
          "null system policy request accepted");
}

void check_huckel_automatic_policy() {
  generativeqc_initial_guess_auto_policy request{};
  request.struct_size = sizeof(request);
  request.abi_version = GENERATIVEQC_ABI_VERSION;
  request.method = GENERATIVEQC_METHOD_RHF;
  request.backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
  request.precision_mode = GENERATIVEQC_PRECISION_FP64;
  request.restricted = 1;
  const int32_t numbers[] = {8, 1, 1};
  request.atomic_numbers = numbers;
  request.atom_count = 3;
  uint32_t kind = 99;
  for (auto backend : {GENERATIVEQC_BACKEND_CPU_REFERENCE, GENERATIVEQC_BACKEND_CUDA}) {
    request.backend = backend;
    for (auto fitting :
         {GENERATIVEQC_DENSITY_FITTING_NONE, GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE,
          GENERATIVEQC_DENSITY_FITTING_CUDA, GENERATIVEQC_DENSITY_FITTING_AUTO}) {
      request.density_fitting_mode = fitting;
      require(
          generativeqc_initial_guess_auto_kind_v2(&request, &kind) == GENERATIVEQC_STATUS_SUCCESS &&
              kind == GENERATIVEQC_INITIAL_GUESS_HUCKEL,
          "Huckel exact/DF model declined");
      require(generativeqc_initial_guess_auto_system_kind_v2(&request, 10, 1, &kind) ==
                      GENERATIVEQC_STATUS_SUCCESS &&
                  kind == GENERATIVEQC_INITIAL_GUESS_HUCKEL,
              "Huckel closed-shell system declined");
      require(generativeqc_initial_guess_auto_system_kind_v2(&request, 9, 2, &kind) ==
                      GENERATIVEQC_STATUS_SUCCESS &&
                  kind == 0,
              "Huckel open-shell population admitted");
    }
  }
  request.precision_mode = GENERATIVEQC_PRECISION_AUTO;
  require(generativeqc_initial_guess_auto_kind_v2(&request, &kind) == GENERATIVEQC_STATUS_SUCCESS &&
              kind == 0,
          "Huckel mixed precision admitted");
  request.precision_mode = GENERATIVEQC_PRECISION_FP64;
  request.has_ecp = 1;
  require(generativeqc_initial_guess_auto_kind_v2(&request, &kind) == GENERATIVEQC_STATUS_SUCCESS &&
              kind == 0,
          "Huckel ECP admitted");
  request.has_ecp = 0;
  request.struct_size = 0;
  kind = 99;
  require(generativeqc_initial_guess_auto_kind_v2(&request, &kind) ==
                  GENERATIVEQC_STATUS_ABI_MISMATCH &&
              kind == 99,
          "Huckel invalid request overwrote output");
}

void check_default_initial_guess_kind() {
  generativeqc_initial_guess_auto_policy request{};
  request.struct_size = sizeof(request);
  request.abi_version = GENERATIVEQC_ABI_VERSION;
  request.method = GENERATIVEQC_METHOD_RHF;
  request.precision_mode = GENERATIVEQC_PRECISION_FP64;
  request.restricted = 1;
  const auto selected = [&](uint32_t expected) {
    uint32_t kind = 99;
    require(generativeqc_initial_guess_default_kind_v1(&request, &kind) ==
                    GENERATIVEQC_STATUS_SUCCESS &&
                kind == expected,
            "automatic model discovery returned the wrong descriptor kind");
  };
  for (const auto backend : {GENERATIVEQC_BACKEND_CPU_REFERENCE, GENERATIVEQC_BACKEND_CUDA}) {
    request.backend = backend;
    const uint32_t expected = backend == GENERATIVEQC_BACKEND_CPU_REFERENCE
                                  ? GENERATIVEQC_INITIAL_GUESS_AUTO_HUCKEL_CPU
                                  : GENERATIVEQC_INITIAL_GUESS_HUCKEL;
    for (const auto method : {GENERATIVEQC_METHOD_RHF, GENERATIVEQC_METHOD_PBE_RKS}) {
      request.method = method;
      for (const auto fitting :
           {GENERATIVEQC_DENSITY_FITTING_NONE, GENERATIVEQC_DENSITY_FITTING_AUTO}) {
        request.density_fitting_mode = fitting;
        selected(expected);
      }
    }
    request.restricted = 0;
    selected(0);
    request.restricted = 1;
    request.has_ecp = 1;
    selected(0);
    request.has_ecp = 0;
    request.precision_mode = GENERATIVEQC_PRECISION_AUTO;
    selected(0);
    request.precision_mode = GENERATIVEQC_PRECISION_FP64;
    request.method = GENERATIVEQC_METHOD_MP2;
    selected(0);
  }
  const int32_t helium = 2;
  request.atomic_numbers = &helium;
  request.atom_count = 1;
  uint32_t kind = 99;
  require(generativeqc_initial_guess_default_kind_v1(&request, &kind) ==
                  GENERATIVEQC_STATUS_INVALID_ARGUMENT &&
              kind == 99,
          "the model-only query accepted topology or modified a failed receipt");
  request.atomic_numbers = nullptr;
  request.atom_count = 0;
  request.struct_size = 0;
  require(generativeqc_initial_guess_default_kind_v1(&request, &kind) ==
                  GENERATIVEQC_STATUS_ABI_MISMATCH &&
              kind == 99,
          "the model-only query modified output after an ABI mismatch");
}

void check_sdk_diagnostic_lifetime() {
  // The public C++ adapter must distinguish no execution from a recorded
  // bounded fallback, and its copied diagnostic must survive owner teardown.
  std::optional<generativeqc_initial_guess_diagnostic> saved;
  {
    generativeqc_context_descriptor context_descriptor{};
    context_descriptor.struct_size = sizeof(context_descriptor);
    context_descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
    context_descriptor.backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
    generativeqc::Context context(context_descriptor);
    const std::array<generativeqc_atom, 2> atoms{{{1, 0, 0, -0.7}, {1, 0, 0, 0.7}}};
    generativeqc::System system(context, atoms, "sto-3g");
    auto method = generativeqc::default_method_descriptor("rhf");
    method.precision_mode = GENERATIVEQC_PRECISION_FP64;
    generativeqc_initial_guess_options guess{};
    guess.struct_size = sizeof(guess);
    guess.abi_version = GENERATIVEQC_ABI_VERSION;
    const generativeqc_initial_guess_auto_policy request{sizeof(request),
                                                         GENERATIVEQC_ABI_VERSION,
                                                         method.method,
                                                         context_descriptor.backend,
                                                         method.precision_mode,
                                                         method.density_fitting_mode,
                                                         1,
                                                         0,
                                                         nullptr,
                                                         0};
    uint32_t kind{};
    generativeqc::check(generativeqc_initial_guess_default_kind_v1(&request, &kind));
    require(kind == GENERATIVEQC_INITIAL_GUESS_AUTO_HUCKEL_CPU, "unexpected SDK default policy");
    guess.kind = static_cast<generativeqc_initial_guess_kind>(kind);
    guess.maximum_numeric_bytes = 1;
    method.initial_guess = &guess;
    generativeqc::Calculation original(context, system, method);
    require(!original.initial_guess_diagnostic(), "unexecuted SDK owner invented a diagnostic");
    generativeqc::Calculation moved(std::move(original));
    const auto result = moved.execute();
    require(std::abs(result.energy - (-1.1167143251757508)) < 1e-8,
            "bounded SDK fallback changed independent H2 energy");
    saved = moved.initial_guess_diagnostic();
  }
  require(saved && saved->outcome == 4 && saved->preliminary_fock_builds == 0 &&
              saved->preparation_numeric_capacity > 1,
          "copied SDK diagnostic lost bounded fallback or owner lifetime");
}

int main() {
  try {
    check_sdk_diagnostic_lifetime();
    check_compact_preliminary_inventory();
    check_automatic_policy();
    check_huckel_automatic_policy();
    check_default_initial_guess_kind();
    check();
    std::cout << "preliminary SCF contracts passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
