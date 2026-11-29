#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "generativeqc/generativeqc.hpp"
#include "scf/solver/final_state.hpp"
#ifdef GENERATIVEQC_TEST_DEVICE_FINAL_STATE
#include <cuda_runtime_api.h>

#include <memory>

#include "scf/cuda_density_fitting.hpp"
#include "scf/cuda_density_fitting_final_state.hpp"
#endif

namespace {
using namespace generativeqc::scf;
using namespace generativeqc::scf::solver;
using reference::Matrix;
const FinalStateOperations* backend = nullptr;
void require(bool value, const char* detail) {
  if (!value) throw std::runtime_error(detail);
}
void near(double actual, double expected, const char* detail) {
  require(std::isfinite(actual) && std::abs(actual - expected) < 1e-12, detail);
}

// All expected frames, densities, energies and W below are analytic. These
// tests never call either the production or reference eigensolver.
struct Fixture {
  FinalStateIdentity id{
      {11, 23, 7, 9},
      5,
      resolve_fock_build(make_hf_fock_spec(FockSpin::Restricted), FockBackend::Cpu),
      {1}};
  Matrix s{2, 0, 0, 4}, h{-4, 0, 0, 8}, x{1 / std::sqrt(2.0), 0, 0, .5};
  std::vector<Matrix> d{{1, 0, 0, 0}};
  PhysicalFockFrame f{id, true, {{-2, 0, 0, 12}}};
  FinalFrameCandidate c{id, 8, true, {{{-1, 3}, x}}};
  FinalStateLimits limits;
  double nuclear{.3};

  bool valid() const {
    FinalStateDiagnostic diagnostic;
    std::string detail;
    return validate_final_state(id, s, h, nuclear, d, f, c, limits, diagnostic, detail, backend);
  }
  PhysicalFockOperation physical() const {
    return [this](const FinalStateIdentity& current, const std::vector<Matrix>& density) {
      require(density.size() == d.size(), "provider lost a spin density");
      return PhysicalFockFrame{current, true, f.spins};
    };
  }
  initial_guess::EigenOperation eigen() const {
    return [this](const Matrix& input, const Matrix* overlap, const Matrix* orthogonalizer,
                  std::size_t n) {
      require(input == f.spins[0] && overlap && *overlap == s && orthogonalizer &&
                  *orthogonalizer == x && n == 2,
              "correction lost its actual F/S/X inputs");
      return c.spins[0];
    };
  }
  FinalStateSelection select(bool weighted = false, bool force = false) const {
    return select_final_state(id, s, h, x, nuclear, d, &c, physical(), eigen(), limits, weighted,
                              force, backend);
  }
};

void analytic_spin_states() {
  for (const int beta : {-1, 0, 1}) {
    Fixture a;
    if (beta >= 0) {
      a.id.model = resolve_fock_build(make_hf_fock_spec(FockSpin::Unrestricted), FockBackend::Cpu);
      a.id.occupied = {1, static_cast<std::size_t>(beta)};
      a.d = {{.5, 0, 0, 0}, {.5 * beta, 0, 0, 0}};
      a.f.identity = a.c.identity = a.id;
      a.f.spins.push_back(a.f.spins[0]);
      a.c.spins.push_back(a.c.spins[0]);
    }
    require(a.valid(), "analytic physical spin state rejected");
    const auto energy = a.select();
    const auto force = a.select(true);
    require(energy.state && force.state && energy.reused && force.reused,
            "valid candidate was not reused");
    require(energy.fock_evaluations == 1 && energy.eigen_solves == 0 &&
                energy.density_updates == 0 && energy.state->weighted_density.empty(),
            "energy-only reuse performed unnecessary work");
    near(energy.state->diagnostic.energy, beta == 0 ? -1.2 : -2.7, "wrong spin energy");
    near(force.state->weighted_density[0][0], beta < 0 ? -1 : -.5, "wrong Pulay weight");
    if (beta >= 0) near(force.state->weighted_density[1][0], -.5 * beta, "wrong beta W");
    const auto rebuilt = a.select(true, true);
    require(rebuilt.state && !rebuilt.reused && rebuilt.fock_evaluations == 2 &&
                rebuilt.eigen_solves == 2 * a.d.size() && rebuilt.density_updates == 1 &&
                rebuilt.fixed_point_checks == 1 && rebuilt.fixed_point_eigen_solves == a.d.size(),
            "forced rebuild did not solve, project and evaluate the new D");
    near(rebuilt.state->diagnostic.energy, energy.state->diagnostic.energy,
         "rebuild energy changed");
    require(
        rebuilt.state->identity.factor.density_generation == a.id.factor.density_generation + 1 &&
            rebuilt.state->identity.factor.orbital_generation == a.id.factor.orbital_generation + 1,
        "correction did not advance determinant identity");
    for (std::size_t spin = 0; spin < a.d.size(); ++spin)
      for (std::size_t k = 0; k < 4; ++k)
        near(rebuilt.state->weighted_density[spin][k], force.state->weighted_density[spin][k],
             "forced rebuild W disagrees with analytic reuse");
  }
}

void projector_checked_rhf_determinant_reuse() {
  // An occupied rotation preserves D but not canonical columns. Retain the
  // original determinant only after a fresh, independently supplied physical
  // eigenframe proves its projector; W must use F[D], never lagged eigenvalues.
  const Matrix identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
  const Matrix fock{-3, 0, 0, 0, -2, 0, 0, 0, 1};
  const std::vector<Matrix> density{{2, 0, 0, 0, 2, 0, 0, 0, 0}};
  const double t = std::sqrt(.5);
  const Matrix rotated{t, -t, 0, t, t, 0, 0, 0, 1};
  const FinalStateIdentity id{
      {41, 43, 5, 7},
      11,
      resolve_fock_build(make_hf_fock_spec(FockSpin::Restricted), FockBackend::Cpu),
      {2}};
  const FinalFrameCandidate candidate{id, 6, true, {{{-3, -2, 1}, rotated}}};
  const PhysicalFockOperation evaluate = [&](const auto& current, const auto& d) {
    require(d == density, "physical projector changed the stationary determinant");
    return PhysicalFockFrame{current, true, {fock}};
  };
  const initial_guess::EigenOperation canonical = [&](const auto& input, const auto* overlap,
                                                      const auto* x, auto n) {
    require(input == fock && overlap && *overlap == identity && x && *x == identity && n == 3,
            "projector probe lost its physical F/S/X inputs");
    return reference::EigenResult{{-3, -2, 1}, identity};
  };
  FinalStateLimits limits;
  limits.allow_projector_checked_reuse = true;
  const auto selected = select_final_state(id, identity, fock, identity, 0, density, &candidate,
                                           evaluate, canonical, limits, true, false, nullptr);
  require(selected.state && selected.reused && selected.state->identity == id &&
              selected.state->density == density && selected.fixed_point_checks == 1 &&
              selected.density_updates == 0,
          "physical-projector proof failed to retain a valid RHF determinant");
  near(selected.state->weighted_density[0][0], -6, "wrong first occupied Pulay weight");
  near(selected.state->weighted_density[0][4], -4, "wrong second occupied Pulay weight");
  for (const int route : {0, 1, 2, 3}) {
    limits.require_canonicality = route == 1;
    const auto corrected = select_final_state(id, identity, fock, identity, 0, density,
                                              route == 2 ? nullptr : &candidate, evaluate,
                                              canonical, limits, route != 3, route == 0, nullptr);
    require(corrected.state && !corrected.reused && corrected.density_updates > 0,
            "projector reuse bypassed forced, reference, missing-frame or energy-only correction");
    require(corrected.state->density == density, "canonical correction changed the determinant");
    near(corrected.state->diagnostic.energy, selected.state->diagnostic.energy,
         "canonical correction changed the physical energy");
  }
}

void stationary_uhf_determinant_reuse() {
  // A physical HF determinant is defined by its occupied subspace, not by a
  // unique canonical gauge inside that subspace. Rotating two occupied alpha
  // orbitals preserves D and [F, D] while individual columns no longer solve
  // F C = S C eps. The ordinary retained-state path may consume that proven
  // stationary determinant; reference export and correction remain canonical.
  const Matrix identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
  const Matrix fock{-3, 0, 0, 0, -2, 0, 0, 0, 1};
  const Matrix alpha_density{1, 0, 0, 0, 1, 0, 0, 0, 0};
  const Matrix beta_density{1, 0, 0, 0, 0, 0, 0, 0, 0};
  const double t = std::sqrt(.5);
  const Matrix alpha_coefficients{t, -t, 0, t, t, 0, 0, 0, 1};

  FinalStateIdentity id{
      {41, 43, 5, 7},
      11,
      resolve_fock_build(make_hf_fock_spec(FockSpin::Unrestricted), FockBackend::Cpu),
      {2, 1}};
  const std::vector<Matrix> density{alpha_density, beta_density};
  const PhysicalFockFrame physical{id, true, {fock, fock}};
  const FinalFrameCandidate candidate{
      id, 6, true, {{{-3, -2, 1}, alpha_coefficients}, {{-3, -2, 1}, identity}}};

  FinalStateLimits limits;
  FinalStateDiagnostic diagnostic;
  std::string detail;
  require(!validate_final_state(id, identity, fock, 0, density, physical, candidate, limits,
                                diagnostic, detail, nullptr),
          "noncanonical retained determinant bypassed the default eigenframe gate");

  limits.allow_stationary_reuse = true;
  require(validate_final_state(id, identity, fock, 0, density, physical, candidate, limits,
                               diagnostic, detail, nullptr),
          "physical stationary UHF determinant was rejected by the reuse contract");

  unsigned unexpected_solves = 0;
  const PhysicalFockOperation evaluate = [&](const auto& current, const auto& d) {
    require(d == density, "stationary reuse changed the SCF determinant");
    return PhysicalFockFrame{current, true, {fock, fock}};
  };
  const initial_guess::EigenOperation eigen = [&](const auto&, const auto*, const auto*, auto) {
    ++unexpected_solves;
    return reference::EigenResult{};
  };
  const auto selected = select_final_state(id, identity, fock, identity, 0, density, &candidate,
                                           evaluate, eigen, limits, true, false, nullptr);
  require(selected.state && selected.reused && unexpected_solves == 0 &&
              selected.eigen_solves == 0 && selected.density_updates == 0 &&
              selected.fixed_point_checks == 0,
          "stationary retained determinant performed a canonical correction or projector probe");
  near(selected.state->weighted_density[0][0], -3, "wrong alpha stationary Pulay weight");
  near(selected.state->weighted_density[0][4], -2, "wrong alpha stationary Pulay weight");
  near(selected.state->weighted_density[1][0], -3, "wrong beta stationary Pulay weight");

  limits.require_canonicality = true;
  require(!validate_final_state(id, identity, fock, 0, density, physical, candidate, limits,
                                diagnostic, detail, nullptr),
          "physical-reference export accepted a noncanonical determinant frame");

  // Opting into stationary reuse must not remove the canonical correction or
  // force projector check for forced rebuild, export, or an absent candidate.
  const initial_guess::EigenOperation canonical = [&](const auto& input, const auto* overlap,
                                                      const auto* x, auto n) {
    require(input == fock && overlap && *overlap == identity && x && *x == identity && n == 3,
            "canonical correction lost its actual F/S/X inputs");
    return reference::EigenResult{{-3, -2, 1}, identity};
  };
  for (const bool weighted : {false, true}) {
    for (const int route : {0, 1, 2}) {
      limits.require_canonicality = route == 1;
      const auto corrected = select_final_state(id, identity, fock, identity, 0, density,
                                                route == 2 ? nullptr : &candidate, evaluate,
                                                canonical, limits, weighted, route == 0, nullptr);
      require(corrected.state && !corrected.reused && corrected.fock_evaluations == 2 &&
                  corrected.density_updates == 1 &&
                  corrected.fixed_point_checks == unsigned(weighted) &&
                  corrected.eigen_solves == 2U * (1U + unsigned(weighted)) &&
                  corrected.fixed_point_eigen_solves == 2U * unsigned(weighted),
              "stationary reuse bypassed canonical correction or accepted force probe");
      near(corrected.state->diagnostic.energy, selected.state->diagnostic.energy,
           "canonical correction changed the stationary energy");
      require(corrected.state->density == density,
              "canonical correction changed the stationary determinant");
      if (weighted) {
        require(corrected.state->weighted_density == selected.state->weighted_density,
                "canonical correction changed the stationary Pulay weight");
      } else {
        require(corrected.state->weighted_density.empty(), "energy-only correction constructed W");
      }
    }
  }
}

void explicit_stationarity_budget() {
  Fixture fixture;
  FinalStateDiagnostic diagnostic;
  std::string detail;
  require(validate_final_state(fixture.id, fixture.s, fixture.h, fixture.nuclear, fixture.d,
                               fixture.f, fixture.c, fixture.limits, diagnostic, detail, backend),
          "analytic final state failed before budget testing");
  diagnostic.maximum_commutator = 2e-6;
  diagnostic.density_rms = 1e-6;
  diagnostic.maximum_density_error = 3e-6;
  fixture.limits.density_tolerance = 1e-5;
  fixture.limits.require_canonicality = true;
  require(!accept_final_state_products(fixture.id, 2, fixture.limits, diagnostic, detail),
          "loose density alone weakened strict stationarity");
  fixture.limits.stationarity_tolerance = 1e-5;
  require(accept_final_state_products(fixture.id, 2, fixture.limits, diagnostic, detail),
          "explicit physical stationarity allowance was ignored");
  auto relaxed = diagnostic;
  relaxed.maximum_commutator = 5e-5;
  relaxed.density_rms = 3e-5;
  relaxed.maximum_density_error = 6e-5;
  require(!accept_final_state_products(fixture.id, 2, fixture.limits, relaxed, detail),
          "the tighter physical allowance accepted a relaxed state");
  fixture.limits.stationarity_tolerance = 1e-4;
  require(!accept_final_state_products(fixture.id, 2, fixture.limits, relaxed, detail),
          "physical allowance overrode the caller's stricter density tolerance");
  fixture.limits.density_tolerance = 1e-4;
  require(accept_final_state_products(fixture.id, 2, fixture.limits, relaxed, detail),
          "authenticated relaxed final products required an unnecessary correction");
  fixture.limits.density_tolerance = 1e-5;
  for (const auto invalid : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()}) {
    fixture.limits.stationarity_tolerance = invalid;
    require(!accept_final_state_products(fixture.id, 2, fixture.limits, diagnostic, detail),
            "invalid stationarity allowance was accepted");
  }
  fixture.limits.stationarity_tolerance = 1e-5;
  for (auto member : {&FinalStateDiagnostic::maximum_trace_error,
                      &FinalStateDiagnostic::maximum_idempotency_error,
                      &FinalStateDiagnostic::maximum_canonical_error}) {
    auto invalid = diagnostic;
    invalid.*member = 1e-6;
    require(!accept_final_state_products(fixture.id, 2, fixture.limits, invalid, detail),
            "physical budget weakened determinant algebra or diagonalization");
  }
  auto legacy = diagnostic;
  legacy.maximum_commutator = 0;
  legacy.density_rms = 0;
  legacy.maximum_density_error = 1e-9;
  fixture.limits.density_tolerance = 1e-10;
  fixture.limits.stationarity_tolerance.reset();
  require(accept_final_state_products(fixture.id, 2, fixture.limits, legacy, detail),
          "absent physical allowance changed the legacy canonical-density gate");
  fixture.limits.stationarity_tolerance = 1e-10;
  require(!accept_final_state_products(fixture.id, 2, fixture.limits, legacy, detail),
          "explicit physical allowance failed to constrain canonical density");
  require(detail ==
              "final state failed: maximum_density_error 1e-09 > 1e-10 (requested canonicality)",
          detail.c_str());
}

void final_state_failure_details() {
  Fixture fixture;
  FinalStateDiagnostic diagnostic;
  std::string detail;
  require(validate_final_state(fixture.id, fixture.s, fixture.h, fixture.nuclear, fixture.d,
                               fixture.f, fixture.c, fixture.limits, diagnostic, detail, backend),
          "analytic final state failed before failure detail testing");
  fixture.limits.density_tolerance = 4e-8;
  fixture.limits.stationarity_tolerance = 2e-8;
  fixture.limits.require_canonicality = true;
  auto invalid = diagnostic;
  invalid.energy = std::numeric_limits<double>::infinity();
  invalid.maximum_commutator = 3e-8;
  invalid.density_rms = 4e-8;
  invalid.maximum_trace_error = 5e-8;
  invalid.maximum_idempotency_error = 6e-8;
  invalid.maximum_density_error = 7e-8;
  invalid.maximum_canonical_error = 3.2e-8;
  require(!accept_final_state_products(fixture.id, 2, fixture.limits, invalid, detail),
          "invalid final state was accepted");
  require(detail ==
              "final state failed: energy inf (must be finite); maximum_commutator 3e-08 > 2e-08; "
              "density_rms 4e-08 > 2e-08; maximum_trace_error 5e-08 > 1e-08; "
              "maximum_idempotency_error 6e-08 > 1e-08; "
              "maximum_density_error 7e-08 > 2e-08 (requested canonicality); "
              "maximum_canonical_error 3.2e-08 > 1e-08 (requested canonicality)",
          detail.c_str());

  diagnostic.maximum_density_error = invalid.maximum_density_error;
  diagnostic.maximum_canonical_error = invalid.maximum_canonical_error;
  diagnostic.maximum_trace_error = invalid.maximum_trace_error;
  fixture.limits.require_canonicality = false;
  require(!accept_final_state_products(fixture.id, 2, fixture.limits, diagnostic, detail),
          "invalid trace was accepted without canonicality requested");
  require(detail == "final state failed: maximum_trace_error 5e-08 > 1e-08", detail.c_str());
}

void canonical_density_lowdin_metric(
    const std::function<FinalStateOperations(const Matrix&)>& make_operations = {}) {
  // An exact rotated determinant isolates the density comparison: trace,
  // idempotency and the AO commutator pass for all perturbations below.
  const auto check = [&](const char* name, double overlap, double ao_error, bool expected) {
    const auto require_case = [name](bool result, const std::string& message) {
      if (!result) throw std::runtime_error(std::string(name) + ": " + message);
    };
    Fixture a;
    const double root = std::sqrt(overlap);
    a.s = {1, 0, 0, overlap};
    a.x = {1, 0, 0, 1 / root};
    // The retained rotation must pass the 1e-12 scaled eigen-residual gate.
    // A small nonzero gap does that while keeping the fresh projector unique.
    const Matrix energies{-1, -1 + 1e-5};
    a.f.spins[0] = a.h = {energies[0], 0, 0, energies[1] * overlap};
    a.c.spins[0] = {energies, a.x};
    const double sine = ao_error * root / 2;
    const double cosine = std::sqrt(1 - sine * sine);
    a.d = {{2 * cosine * cosine, ao_error * cosine, ao_error * cosine,
            2 * (sine / root) * (sine / root)}};
    a.limits.require_canonicality = true;
    a.limits.maximum_corrections = 0;
    const auto operations = make_operations ? make_operations(a.x) : FinalStateOperations{};
    const auto* provider = make_operations ? &operations : nullptr;
    FinalStateDiagnostic diagnostic;
    std::string detail;
    const auto validate = [&](const FinalFrameCandidate& candidate) {
      return validate_final_state(a.id, a.s, a.h, a.nuclear, a.d, a.f, candidate, a.limits,
                                  diagnostic, detail, provider);
    };
    const auto select = [&](const FinalFrameCandidate& candidate) {
      return select_final_state(a.id, a.s, a.h, a.x, a.nuclear, a.d, &candidate, a.physical(),
                                a.eigen(), a.limits, true, false, provider);
    };
    require(validate(a.c) == expected, "Löwdin reconstruction gate returned the wrong verdict");
    require(std::abs(diagnostic.maximum_density_error - root * a.d[0][1]) < 1e-15,
            "wrong Löwdin reconstruction error");
    require(diagnostic.density_rms < 1e-8 && diagnostic.maximum_commutator < 1e-8 &&
                diagnostic.maximum_trace_error < 1e-8 &&
                diagnostic.maximum_idempotency_error < 1e-8,
            "Löwdin fixture did not isolate the canonical reconstruction maximum");
    const auto force = select(a.c);
    require(bool(force.state) == expected, "Löwdin projector gate returned the wrong verdict");
    if (expected)
      require(std::abs(force.state->diagnostic.maximum_fixed_point_density_error -
                       root * a.d[0][1]) < 1e-15,
              "wrong Löwdin fixed-point error");
    const FinalFrameCandidate retained{a.id,
                                       a.c.fock_density_generation,
                                       true,
                                       {{energies, {cosine, -sine, sine / root, cosine / root}}}};
    const bool retained_valid = validate(retained);
    require_case(retained_valid, "retained frame validation failed: " + detail);
    const auto probed = select(retained);
    require_case(probed.fixed_point_checks == 1,
                 "expected one fresh projector check for the retained frame, got " +
                     std::to_string(probed.fixed_point_checks) + ". " + probed.detail);
    require_case(probed.fixed_point_rejections == unsigned(!expected),
                 "expected " + std::to_string(unsigned(!expected)) +
                     " fresh projector rejections, got " +
                     std::to_string(probed.fixed_point_rejections) + ". " + probed.detail);
    require_case(probed.state.has_value() == expected,
                 "expected a published state flag of " + std::to_string(expected) + ", got " +
                     std::to_string(probed.state.has_value()) + ". " + probed.detail);
    a.limits.require_canonicality = false;
    require(validate(a.c), "noncanonical reconstruction applied the requested-canonicality gate");
    require(bool(select(a.c).state) == (ao_error < 1e-8),
            "noncanonical fixed-point gate changed its AO comparison");
  };

  check("diffuse overlap pass", 1e-8, 1.2e-8, true);
  check("Löwdin amplification rejection", 4, .75e-8, false);
  check("identity overlap pass", 1, .75e-8, true);
  check("identity overlap rejection", 1, 1.2e-8, false);
}

void identity_and_physical_origin() {
  const std::vector<std::function<void(FinalStateIdentity&)>> changes{
      [](auto& id) { ++id.factor.basis; },
      [](auto& id) { ++id.factor.reference; },
      [](auto& id) { ++id.factor.orbital_generation; },
      [](auto& id) { ++id.factor.density_generation; },
      [](auto& id) { ++id.solve_epoch; },
      [](auto& id) { id.occupied[0] = 0; },
      [](auto& id) { id.model.screening_tolerance *= 2; },
      [](auto& id) {
        id.model = resolve_fock_build(
            make_hf_fock_spec(FockSpin::Restricted, FockApproximation::DensityFitted),
            FockBackend::Cuda);
      }};
  for (const auto& change : changes) {
    Fixture a;
    change(a.c.identity);
    require(!a.valid(), "stale candidate identity accepted numerically identical data");
    a.limits.allow_projector_checked_reuse = true;
    a.limits.maximum_corrections = 0;
    require(!a.select(true).state,
            "physical-projector reuse accepted a stale candidate without correction");
    a = Fixture{};
    change(a.f.identity);
    require(!a.valid(), "stale Fock identity accepted numerically identical data");
  }
  Fixture a;
  a.c.physical_origin = false;
  require(!a.valid(), "effective/DIIS-origin frame passed");
  a.limits.allow_projector_checked_reuse = true;
  auto corrected = a.select();
  require(corrected.state && corrected.eigen_solves == 1 && corrected.candidate_rejections == 1,
          "effective-origin frame did not require a physical correction");
  a = Fixture{};
  a.f.physical = false;
  require(!a.valid(), "nonphysical target Fock passed");
  for (const std::uint64_t origin : {0ULL, 10ULL}) {
    a = Fixture{};
    a.c.fock_density_generation = origin;
    require(!a.valid(), "unknown/future Fock origin generation passed");
  }
  // Old input-D provenance alone neither rejects a converged frame nor
  // authorizes it: the current Fock residual must still pass.
  a = Fixture{};
  a.f.spins[0][0] += 1e-5;
  require(!a.valid(), "F[D_old] frame passed mismatching current physical F");
}

void malformed_states_and_strict_gates() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<std::function<void(Fixture&)>> changes{
      [](auto& a) { a.id.factor.basis = 0; },
      [](auto& a) { a.id.factor.reference = 0; },
      [](auto& a) { a.id.solve_epoch = 0; },
      [](auto& a) { a.id.factor.orbital_generation = 0; },
      [](auto& a) { a.id.factor.density_generation = 0; },
      [](auto& a) { a.id.model.spec.spin = static_cast<FockSpin>(99); },
      [](auto& a) { a.id.model.precision = static_cast<FockPrecision>(99); },
      [](auto& a) { a.id.occupied = {3}; },
      [](auto& a) { a.d.clear(); },
      [](auto& a) { a.s.pop_back(); },
      [](auto& a) { a.h[1] = .1; },
      [](auto& a) { a.f.spins[0][1] = .1; },
      [](auto& a) { a.d[0] = {0, 0, 0, .5}; },
      [](auto& a) { a.d[0] = {.5, 0, 0, .25}; },
      [](auto& a) { a.d[0][0] += 1e-6; },
      [](auto& a) { a.c.spins[0].values[0] += 1e-6; },
      [](auto& a) { a.c.spins[0].vectors[0] *= 1.01; },
      [](auto& a) { a.c.spins.clear(); },
      [](auto& a) { a.c.spins[0].values.pop_back(); },
      [](auto& a) { a.c.spins[0].vectors.assign(4, std::numeric_limits<double>::max()); },
      [nan](auto& a) { a.d[0][0] = nan; },
      [nan](auto& a) { a.nuclear = nan; },
      [nan](auto& a) { a.limits.energy_tolerance = nan; },
      [](auto& a) { a.limits.density_tolerance = 0; },
      [](auto& a) { a.limits.maximum_corrections = std::numeric_limits<unsigned>::max(); }};
  for (const auto& change : changes) {
    Fixture a;
    change(a);
    require(!a.valid(), "malformed/inconsistent state passed");
  }
  Fixture a;
  a.d[0][0] += 1e-10;
  require(a.valid(), "default gate rejected a sub-tolerance density perturbation");
  a.limits.density_tolerance = 1e-12;
  require(!a.valid(), "tighter requested density tolerance was ignored");
  a = Fixture{};
  a.limits.density_tolerance = 1;
  a.d[0][0] += 1e-6;
  require(!a.valid(), "caller loosened the physical-reference absolute gates");
}

void degenerate_gauge() {
  Fixture a;
  a.id.occupied = {2};
  a.d = {{1, 0, 0, .5}};
  a.f = {a.id, true, {{-2, 0, 0, -4}}};
  const double t = std::sqrt(.5);
  a.c = {a.id, 8, true, {{{-1, -1}, {.5, -.5, .5 * t, .5 * t}}}};
  require(a.valid(), "occupied degenerate rotation failed gauge-invariant validation");
  const auto result = a.select(true);
  require(result.state.has_value(), "rotated degenerate state could not be selected");
  near(result.state->weighted_density[0][0], -1, "degenerate W changed with gauge");
  near(result.state->weighted_density[0][3], -.5, "degenerate W changed with gauge");
}

void malformed_candidates_and_provider_dimensions() {
  const Fixture a;
  for (const bool values : {false, true}) {
    auto candidate = a.c;
    (values ? candidate.spins[0].values : candidate.spins[0].vectors).pop_back();
    // A detached candidate can be replaced by a fresh, independently checked
    // solve. The same malformed dimensions from that solve are a hard failure.
    const auto corrected =
        select_final_state(a.id, a.s, a.h, a.x, a.nuclear, a.d, &candidate, a.physical(), a.eigen(),
                           a.limits, true, false, backend);
    require(corrected.state && !corrected.reused && corrected.candidate_rejections == 1 &&
                corrected.eigen_solves == 2 && corrected.density_updates == 1 &&
                corrected.fixed_point_eigen_solves == 1,
            "malformed detached candidate bypassed bounded correction");
    const initial_guess::EigenOperation malformed = [&](const auto&, const auto*, const auto*,
                                                        auto) { return candidate.spins[0]; };
    const auto failed = select_final_state(a.id, a.s, a.h, a.x, a.nuclear, a.d, nullptr,
                                           a.physical(), malformed, a.limits, true, false, backend);
    require(!failed.state && failed.status == FinalStateStatus::ProviderFailure &&
                failed.eigen_solves == 1 && failed.density_updates == 0,
            "malformed eigen provider projected a density or published a state");
  }
}

void physical_reference_caps() {
  Fixture a;
  a.s = {1e-8, 0, 0, 1};
  a.x = {1e4, 0, 0, 1};
  a.c.spins[0] = {{-1, 3}, a.x};
  a.f.spins[0] = {-1e-8 + 1e-15, 0, 0, 3};
  a.d = {{2e8, 0, 0, 0}};
  require(a.valid(), "analytic scaled-residual fixture failed the generic contract");
  const auto ill_conditioned_force = a.select(true);
  require(ill_conditioned_force.state.has_value(), "ill-conditioned accepted state lost W");
  require(std::abs(ill_conditioned_force.state->weighted_density[0][0] - (-2e8 + 20)) < 1e-7,
          "ill-conditioned W used lagged eigenvalues instead of the physical Fock");
  a.limits.require_canonicality = true;
  require(!a.valid(), "physical-reference CFC amplification escaped absolute canonicality");
  a = Fixture{};
  a.s = a.x = {1, 0, 0, 1};
  a.c.spins[0] = {{-1, -.9}, a.x};
  a.f.spins[0] = {-1, 0, 0, -.9};
  // The occupied/virtual perturbation cancels to first order in idempotency
  // and has sub-gate RMS/commutator, but exceeds export's maximum D drift.
  a.d = {{2, 1.1e-8, 1.1e-8, 0}};
  require(a.valid(), "analytic maximum-density fixture failed the generic contract");
  a.limits.require_canonicality = true;
  require(!a.valid(), "physical-reference maximum density drift was replaced by RMS");
  a = Fixture{};
  a.limits.require_canonicality = true;
  require(a.select(true).state.has_value(), "canonical analytic state could not supply W/export");
}

void corrections_and_factor_invalidation() {
  Fixture a;
  // The first projection reaches the stationary D, but its energy differs
  // from the supplied D. A second evaluation confirms energy convergence.
  a.d[0] = {0, 0, 0, .5};
  a.limits.maximum_corrections = 1;
  auto result = a.select(true);
  require(!result.state && result.status == FinalStateStatus::NumericalFailure &&
              result.fock_evaluations == 2 && result.density_updates == 1,
          "one physical rebuild bypassed the energy-change gate");
  a.limits.maximum_corrections = 2;
  result = a.select(true);
  require(result.state && result.fock_evaluations == 3 && result.eigen_solves == 3 &&
              result.fixed_point_eigen_solves == 1,
          "bounded correction did not reach a consistent analytic state");
  near(result.state->diagnostic.energy, -2.7, "energy was not evaluated at returned D");
  require(result.state->identity.factor.density_generation == 11,
          "repeated corrections lost density generation");
  Fixture original;
  const Matrix occupied{original.x[0], 0}, occupations{2};
  OccupiedDensityFactor factor(original.id.factor, DensityFactorSpin::Restricted, 2, occupied,
                               occupations);
  require(factor.matches(original.id.factor, DensityFactorSpin::Restricted, factor.density()),
          "factor fixture is invalid");
  require(!factor.matches(result.state->identity.factor, DensityFactorSpin::Restricted,
                          factor.density()),
          "old factor survived corrected generations");
  original.limits.maximum_corrections = 0;
  require(original.select().state.has_value(), "validation-only mode rejected reuse");
  require(!original.select(false, true).state, "zero correction budget allowed forced rebuild");
  for (const bool orbital : {false, true}) {
    Fixture exhausted;
    auto& generation =
        orbital ? exhausted.id.factor.orbital_generation : exhausted.id.factor.density_generation;
    generation = std::numeric_limits<std::uint64_t>::max();
    exhausted.f.identity = exhausted.c.identity = exhausted.id;
    const auto failure = exhausted.select(false, true);
    require(!failure.state && failure.eigen_solves == 0, "generation overflow allowed correction");
  }
  require(Fixture{}.select().state.has_value(), "failed correction poisoned independent reuse");
}

void physical_fixed_point_and_consistent_weight(bool projector_reuse) {
  // A small physical gap makes the old commutator/eigenframe gates pass even
  // though the occupied projector changes by more than the requested tolerance.
  // All matrices and the physical eigenvectors are analytic, including UHF's
  // empty beta channel. The probe must be reused when it triggers correction.
  for (const int beta : {-1, 0, 1}) {
    Fixture a;
    a.limits.allow_projector_checked_reuse = projector_reuse;
    const double weight = beta < 0 ? 2 : 1;
    const double theta = 1.2e-10 / weight, c = std::cos(theta), s = std::sin(theta);
    a.s = a.x = {1, 0, 0, 1};
    a.h = {-1, 0, 0, -.99};
    a.f.spins = {a.h};
    a.c.spins = {{{-1, -.99}, {c, -s, s, c}}};
    a.d = {{weight * c * c, weight * c * s, weight * c * s, weight * s * s}};
    a.limits.density_tolerance = 1e-10;
    a.limits.energy_tolerance = 1e-12;
    if (beta >= 0) {
      a.id.model = resolve_fock_build(make_hf_fock_spec(FockSpin::Unrestricted), FockBackend::Cpu);
      a.id.occupied = {1, static_cast<std::size_t>(beta)};
      a.d.push_back({static_cast<double>(beta), 0, 0, 0});
      a.f.spins.push_back(a.h);
      a.c.spins.push_back({{-1, -.99}, a.x});
    }
    a.f.identity = a.c.identity = a.id;
    require(a.valid(), "small-gap fixture does not isolate the missing physical projector gate");
    const initial_guess::EigenOperation exact = [&](const Matrix& f, const Matrix*, const Matrix*,
                                                    std::size_t) {
      require(f == a.h, "fixed-point probe did not solve the actual physical Fock");
      return reference::EigenResult{{-1, -.99}, a.x};
    };
    const auto selected = select_final_state(a.id, a.s, a.h, a.x, a.nuclear, a.d, &a.c,
                                             a.physical(), exact, a.limits, true, false, backend);
    require(selected.state && !selected.reused && selected.fock_evaluations == 2 &&
                selected.density_updates == 1 && selected.fixed_point_checks == 2 &&
                selected.fixed_point_rejections == 1 && selected.eigen_solves == 2 * a.d.size() &&
                selected.fixed_point_eigen_solves == selected.eigen_solves,
            "physical fixed-point correction was skipped, duplicated or not counted");
    near(selected.state->density[0][1], 0, "force retained the nonstationary density");
    near(selected.state->weighted_density[0][0], -weight, "physical Pulay weight is incorrect");
    require(
        selected.state->identity.factor.density_generation == a.id.factor.density_generation + 1,
        "fixed-point correction retained an old occupied-factor generation");
    a.limits.maximum_corrections = 0;
    const auto exhausted = select_final_state(a.id, a.s, a.h, a.x, a.nuclear, a.d, &a.c,
                                              a.physical(), exact, a.limits, true, false, backend);
    require(
        !exhausted.state && exhausted.fixed_point_rejections == 1 && exhausted.density_updates == 0,
        "zero correction budget published a nonstationary force state");
  }
  Fixture a;
  a.s = a.x = {1, 0, 0, 1};
  a.d = {{2, 0, 0, 0}};
  a.f.spins[0] = {-1 + 1e-12, 0, 0, 3};
  a.c.spins[0] = {{-1, 3}, a.x};
  // Density is already a fixed point. A sub-gate diagonal eigenvalue lag must
  // not leak into the derivative weight when the current physical F is known.
  const auto selected = a.select(true);
  require(selected.state && selected.reused, "stationary density was needlessly replaced");
  near(selected.state->weighted_density[0][0], -2 + 2e-12,
       "force weight was built from lagged orbital eigenvalues");
}

void provider_failure_and_nonlinear_exhaustion() {
  Fixture a;
  for (const int fault : {0, 1, 2, 3, 4}) {
    const PhysicalFockOperation faulty = [&](const auto& id, const auto&) -> PhysicalFockFrame {
      if (fault == 0) throw std::runtime_error("physical evaluation failed");
      if (fault == 1) throw std::bad_alloc();
      if (fault == 2) throw 7;
      auto f = a.f;
      f.identity = id;
      if (fault == 3) --f.identity.factor.density_generation;
      if (fault == 4) f.physical = false;
      return f;
    };
    auto result = select_final_state(a.id, a.s, a.h, a.x, a.nuclear, a.d, &a.c, faulty, a.eigen(),
                                     a.limits, true, false, backend);
    require(!result.state && result.fock_evaluations == 1 && result.eigen_solves == 0 &&
                result.status == (fault == 1 ? FinalStateStatus::OutOfMemory
                                             : FinalStateStatus::ProviderFailure),
            "invalid physical provider published a state or silently fell back");
  }
  for (const auto status : {GENERATIVEQC_STATUS_CUDA_ERROR, GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                            GENERATIVEQC_STATUS_OUT_OF_MEMORY}) {
    const PhysicalFockOperation typed = [&](const auto&, const auto&) -> PhysicalFockFrame {
      throw generativeqc::Error(status, "typed provider failure");
    };
    const auto result = select_final_state(a.id, a.s, a.h, a.x, a.nuclear, a.d, &a.c, typed,
                                           a.eigen(), a.limits, true, false, backend);
    require(!result.state && result.provider_exception && result.fock_evaluations == 1,
            "typed provider failure lost its original exception or published a state");
    try {
      std::rethrow_exception(result.provider_exception);
    } catch (const generativeqc::Error& error) {
      require(error.status() == status, "provider failure changed its native status");
      continue;
    }
    require(false, "typed provider failure did not survive selection");
  }
  for (const bool throws : {false, true}) {
    const initial_guess::EigenOperation bad = [&](const auto&, const auto*, const auto*,
                                                  auto) -> reference::EigenResult {
      if (throws) throw std::runtime_error("eigen provider failed");
      auto c = a.c.spins[0];
      c.values[0] += .1;
      return c;
    };
    const auto result = select_final_state(a.id, a.s, a.h, a.x, a.nuclear, a.d, nullptr,
                                           a.physical(), bad, a.limits, true, false, backend);
    require(!result.state && result.status == FinalStateStatus::ProviderFailure &&
                result.eigen_solves == 1 && result.density_updates == 0,
            "failed eigen provider projected D or published a state");
  }
  // F[D] raises the occupied level, so each exact diagonalization swaps the
  // determinant. Every returned frame then fails against the newly evaluated
  // physical F: a small energy change cannot authorize this two-cycle.
  a.s = a.x = {1, 0, 0, 1};
  a.h = {0, 0, 0, 0};
  a.d = {{2, 0, 0, 0}};
  const PhysicalFockOperation oscillating = [](const auto& id, const auto& d) {
    return PhysicalFockFrame{id, true, {d[0]}};
  };
  const initial_guess::EigenOperation diagonal = [](const Matrix& f, const auto*, const auto*,
                                                    auto) {
    return f[0] > f[3] ? reference::EigenResult{{f[3], f[0]}, {0, 1, 1, 0}}
                       : reference::EigenResult{{f[0], f[3]}, {1, 0, 0, 1}};
  };
  const auto result = select_final_state(a.id, a.s, a.h, a.x, a.nuclear, a.d, nullptr, oscillating,
                                         diagonal, a.limits, true, false, backend);
  require(!result.state && result.status == FinalStateStatus::NumericalFailure &&
              result.fock_evaluations == 5 && result.eigen_solves == 4 &&
              result.density_updates == 4 && result.candidate_rejections == 4,
          "nonlinear correction cycle bypassed the strict physical residual");
  // The CPU UHF force caller uses 32 corrections. A larger finite budget must
  // still fail closed on a nonstationary two-cycle and report every failed step.
  a.id.model = resolve_fock_build(make_hf_fock_spec(FockSpin::Unrestricted), FockBackend::Cpu);
  a.id.occupied = {1, 1};
  a.d = {{1, 0, 0, 0}, {1, 0, 0, 0}};
  const PhysicalFockOperation spin_cycle = [](const auto& id, const auto& d) {
    return PhysicalFockFrame{id, true, d};
  };
  for (unsigned budget : {0U, 32U}) {
    a.limits.maximum_corrections = budget;
    const auto failed = select_final_state(a.id, a.s, a.h, a.x, a.nuclear, a.d, nullptr, spin_cycle,
                                           diagonal, a.limits, true, false, backend);
    require(
        !failed.state && failed.status == FinalStateStatus::NumericalFailure &&
            failed.detail == "strict final-state correction exhausted without a consistent state" &&
            failed.fock_evaluations == budget + 1 && failed.eigen_solves == 2 * budget &&
            failed.density_updates == budget && failed.candidate_rejections == budget &&
            failed.fixed_point_checks == 0 && failed.fixed_point_eigen_solves == 0,
        "bounded UHF exhaustion published a state or miscounted failed work");
  }
}
}  // namespace

int main() {
  try {
#ifdef GENERATIVEQC_TEST_DEVICE_FINAL_STATE
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    CudaDensityFittingJkPlan* raw{};
    std::vector<CudaDensityFittingMetricDiagnostic> metric;
    std::string detail;
    const auto status = create_cuda_density_fitting_jk_plan_tiled(
        0, 1, 2, 1, {1}, Matrix(4, 0), 1e-10, 1, 4, &raw, metric, detail);
    require(status == GENERATIVEQC_STATUS_SUCCESS, detail.c_str());
    std::unique_ptr<CudaDensityFittingJkPlan, decltype(&destroy_cuda_density_fitting_jk_plan)> plan(
        raw, destroy_cuda_density_fitting_jk_plan);
    const auto operations = cuda_density_fitting_final_state_operations(raw);
    backend = &operations;
#endif
    analytic_spin_states();
    stationary_uhf_determinant_reuse();
    projector_checked_rhf_determinant_reuse();
    identity_and_physical_origin();
    explicit_stationarity_budget();
#ifdef GENERATIVEQC_TEST_DEVICE_FINAL_STATE
    canonical_density_lowdin_metric(
        [raw](const Matrix& x) { return cuda_density_fitting_final_state_operations(raw, &x); });
#else
    canonical_density_lowdin_metric();
#endif
    final_state_failure_details();
    malformed_states_and_strict_gates();
    degenerate_gauge();
    malformed_candidates_and_provider_dimensions();
    physical_reference_caps();
    corrections_and_factor_invalidation();
    physical_fixed_point_and_consistent_weight(false);
    physical_fixed_point_and_consistent_weight(true);
    provider_failure_and_nonlinear_exhaustion();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
