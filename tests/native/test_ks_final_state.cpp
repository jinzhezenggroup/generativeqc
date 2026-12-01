#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

#include "cc/reference_input.hpp"
#include "dft/ks_final_state.hpp"
#include "dft/semilocal_family.hpp"
#include "libxc_semilocal_cpu/generated_libxc_semilocal_registry.hpp"
#include "scf/mean_field.hpp"
#include "scf/reference/mean_field.hpp"

#if GENERATIVEQC_HAS_CUDA
#include "dft/split_hybrid_cuda_domain.hpp"
#include "libxc_semilocal_cuda/generated_libxc_semilocal_cuda_registry.hpp"
#endif

namespace {
using namespace generativeqc;
using namespace generativeqc::dft;
using namespace generativeqc::scf;
namespace solver = generativeqc::scf::solver;
using reference::Matrix;

void require(bool value, const char* detail) {
  if (!value) throw std::runtime_error(detail);
}
void near(double actual, double expected, const char* detail) {
  require(std::isfinite(actual) && std::abs(actual - expected) < 1e-12, detail);
}

ResolvedFockBuild ks_fock(FockSpin spin) {
  FockBuildSpec spec;
  spec.spin = spin;
  spec.derivative_order = 0;
  spec.exchange.present = false;
  return resolve_fock_build(spec, FockBackend::Cuda);
}

ResolvedFockBuild cuda_global_hybrid_fock(FockSpin spin, double exact_exchange) {
  FockBuildSpec spec;
  spec.spin = spin;
  spec.derivative_order = 0;
  spec.exchange.present = true;
  spec.exchange.coefficient = (spin == FockSpin::Restricted ? -0.5 : -1.0) * exact_exchange;
  return resolve_fock_build(spec, FockBackend::Cuda);
}

struct Fixture {
  KsFinalStateIdentity id{{{11, 23, 7, 9}, 5, ks_fock(FockSpin::Restricted), {1}},
                          {1, 1, {}, 256, false, 1, 0, 31}};
  Matrix s{2, 0, 0, 4}, h{-4, 0, 0, 8};
  KsPhysicalState physical{id, true, {{1, 0, 0, 0}}, {{-2, 0, 0, 12}}, {.3, -2, .4, -.1}, -1.4, 0};
  KsFinalStateCandidate candidate{id, 9, true, {{{-1, 3}, {1 / std::sqrt(2.0), 0, 0, .5}}}};
  solver::FinalStateLimits limits;

  bool validate(bool weighted = false, VerifiedKsFinalState* retained = nullptr,
                const solver::FinalStateOperations* operations = nullptr) const {
    VerifiedKsFinalState state;
    std::string detail;
    const bool valid = validate_ks_final_state(id, s, h, physical, candidate, limits, weighted,
                                               state, detail, operations);
    if (valid && retained) *retained = std::move(state);
    return valid;
  }
  void sync() { physical.identity = candidate.identity = id; }
};

void backend_product_policy() {
  Fixture fixture;
  fixture.limits.require_canonicality = true;
  solver::FinalStateOperations operations;
  unsigned calls = 0;
  operations.products = [&](const auto& identity, const auto& metric, const auto& core,
                            double nuclear, const auto& densities, const auto& fock,
                            const auto& orbitals, const auto& limits, auto& diagnostic,
                            auto& detail) {
    ++calls;
    require(identity == fixture.id.determinant && metric == fixture.s && core == fixture.h &&
                densities == fixture.physical.density && fock.spins == fixture.physical.fock &&
                orbitals.spins[0].vectors == fixture.candidate.spins[0].vectors,
            "KS validation lost its physical products");
    return solver::validate_final_state(identity, metric, core, nuclear, densities, fock, orbitals,
                                        limits, diagnostic, detail);
  };
  operations.weighted = [](const auto&, const auto&, const auto&) -> std::vector<Matrix> {
    throw std::runtime_error("KS must not substitute the HF physical-Fock weighted callback");
  };
  VerifiedKsFinalState state;
  require(fixture.validate(true, &state, &operations) && calls == 1,
          "KS did not delegate validation products");
  near(state.diagnostic.component_energy, -1.4, "backend replaced the KS component energy");
  near(state.weighted_density[0][0], -1, "backend changed orbital-energy KS weights");

  Fixture stale = fixture;
  ++stale.candidate.identity.determinant.factor.density_generation;
  require(!stale.validate(false, nullptr, &operations) && calls == 1,
          "stale identity reached backend products");
  operations.products = [](const auto&, const auto&, const auto&, double, const auto&, const auto&,
                           const auto&, const auto&, auto& diagnostic, auto&) {
    diagnostic.eigenframes.resize(1);
    diagnostic.maximum_canonical_error = 2e-8;
    return true;
  };
  require(!fixture.validate(false, nullptr, &operations),
          "backend products waived the shared canonicality gate");
  operations.products = [](const auto&, const auto&, const auto&, double, const auto&, const auto&,
                           const auto&, const auto&, auto& diagnostic, auto&) {
    diagnostic.eigenframes.resize(1);
    diagnostic.maximum_density_error = std::numeric_limits<double>::quiet_NaN();
    return true;
  };
  require(!fixture.validate(false, nullptr, &operations),
          "nonfinite backend products passed the shared gates");
  operations.products = [](const auto&, const auto&, const auto&, double, const auto&, const auto&,
                           const auto&, const auto&, auto&, auto&) -> bool {
    throw std::runtime_error("injected backend product failure");
  };
  bool failed = false;
  try {
    fixture.validate(false, nullptr, &operations);
  } catch (const std::runtime_error&) {
    failed = true;
  }
  require(failed, "KS silently fell back after a backend product failure");
}

void explicit_physical_stationarity_budget() {
  Fixture fixture;
  fixture.physical.physical_residual = 2e-6;
  fixture.limits.density_tolerance = 1e-5;
  require(!fixture.validate(), "loose density controls bypassed strict KS metadata gate");
  fixture.limits.stationarity_tolerance = 1e-5;
  VerifiedKsFinalState retained;
  require(fixture.validate(true, &retained), "explicit KS physical allowance was ignored");
  require(retained.stationarity_tolerance == fixture.limits.stationarity_tolerance,
          "verified KS handoff lost its authenticated allowance");
  fixture.physical.physical_residual = 2e-5;
  require(!fixture.validate(), "KS physical allowance admitted an excessive residual");
}

void residual_norm_contract() {
  for (double tolerance : {1e-12, 1e-10, 1e-7}) {
    const double gate = std::min(1e-8, tolerance);
    Matrix sparse(4096, 0.0);
    sparse[1] = gate;
    sparse[64] = -gate;
    require(
        reference::residual_rms(sparse) < tolerance && reference::residual_max_abs(sparse) == gate,
        "sparse maximum commutator was diluted into RMS or lost inclusive boundary");
    sparse[1] = std::nextafter(gate, 1.0);
    require(reference::residual_max_abs(sparse) > gate,
            "maximum commutator accepted above the unchanged boundary");
  }
  require(reference::residual_max_abs({}) == 0 && reference::residual_max_abs({-0.0, 0.0}) == 0,
          "empty/zero residual norm changed");
  for (double value :
       {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity()})
    require(!std::isfinite(reference::residual_max_abs({0, value})),
            "nonfinite maximum commutator did not fail closed");
}

void resident_evidence_contract() {
  Fixture fixture;
  fixture.limits.require_canonicality = true;
  VerifiedKsFinalState detached;
  require(fixture.validate(false, &detached), "resident evidence fixture failed");
  const KsFinalStateEvidence evidence{fixture.id,
                                      fixture.candidate.fock_density_generation,
                                      true,
                                      fixture.physical.components,
                                      fixture.physical.reported_energy,
                                      fixture.physical.physical_residual};
  KsFinalStateDiagnostic accepted;
  std::string detail;
  const auto validate = [&](const auto& witness, const auto& products, const auto& limits) {
    accepted.reported_energy_error = 99;
    return validate_ks_final_state_evidence(fixture.id, 2, witness, limits, products, accepted,
                                            detail);
  };
  require(validate(evidence, detached.diagnostic.determinant, fixture.limits), detail.c_str());
  near(accepted.component_energy, detached.diagnostic.component_energy,
       "resident evidence changed the KS energy convention");
  const std::vector<std::function<void(KsFinalStateEvidence&)>> mutations{
      [](auto& value) { ++value.identity.model.owner; },
      [](auto& value) { value.physical_origin = false; },
      [](auto& value) { --value.fock_density_generation; },
      [](auto& value) { value.reported_energy += 1e-5; },
      [](auto& value) { value.physical_residual = 2e-9; },
      [](auto& value) { value.components.xc = std::numeric_limits<double>::quiet_NaN(); }};
  for (const auto& mutation : mutations) {
    auto invalid = evidence;
    mutation(invalid);
    require(!validate(invalid, detached.diagnostic.determinant, fixture.limits) &&
                accepted.reported_energy_error == 0 && accepted.determinant.eigenframes.empty(),
            "invalid resident evidence published diagnostics");
  }
  const std::vector<std::function<void(solver::FinalStateDiagnostic&)>> product_mutations{
      [](auto& value) { value.eigenframes.clear(); },
      [](auto& value) { value.eigenframes[0].solver_info = 1; },
      [](auto& value) { value.eigenframes[0].maximum_metric_error = 1e-7; },
      [](auto& value) { value.eigenframes[0].scaled_eigen_residual = 1e-11; },
      [](auto& value) { value.maximum_trace_error = 1e-7; },
      [](auto& value) { value.maximum_idempotency_error = 1e-7; },
      [](auto& value) { value.maximum_density_error = 1e-7; },
      [](auto& value) { value.maximum_canonical_error = 1e-7; },
      [](auto& value) { value.maximum_commutator = 1e-7; },
      [](auto& value) { value.density_rms = 1e-7; },
      [](auto& value) { value.maximum_commutator = -1; },
      [](auto& value) { value.energy = std::numeric_limits<double>::infinity(); }};
  for (const auto& mutation : product_mutations) {
    auto invalid = detached.diagnostic.determinant;
    mutation(invalid);
    require(!validate(evidence, invalid, fixture.limits), "invalid resident products passed");
  }
  auto limits = fixture.limits;
  limits.require_canonicality = false;
  require(!validate(evidence, detached.diagnostic.determinant, limits),
          "resident evidence admitted noncanonical products");
  limits = fixture.limits;
  limits.density_tolerance = std::numeric_limits<double>::quiet_NaN();
  require(!validate(evidence, detached.diagnostic.determinant, limits),
          "resident evidence accepted a nonfinite tolerance");
  auto boundary = detached.diagnostic.determinant;
  boundary.maximum_commutator = std::min(1e-8, fixture.limits.density_tolerance);
  require(validate(evidence, boundary, fixture.limits), "resident inclusive boundary failed");
  boundary.maximum_commutator = std::nextafter(boundary.maximum_commutator, 1.0);
  require(!validate(evidence, boundary, fixture.limits), "resident boundary widened");
}

void analytic_rks_and_uks() {
  Fixture rks;
  VerifiedKsFinalState energy, gradient;
  require(rks.validate(false, &energy) && rks.validate(true, &gradient),
          "analytic RKS state rejected");
  require(energy.weighted_density.empty() && gradient.weighted_density.size() == 1,
          "energy-only validation constructed W or gradient validation omitted it");
  near(gradient.weighted_density[0][0], -1, "wrong restricted W");
  near(gradient.diagnostic.component_energy, -1.4, "wrong KS component energy");
  near(gradient.diagnostic.reported_energy_error, 0, "identical KS energies disagreed");
  const auto rks_reference = electronic_reference(gradient, rks.s, rks.h);
  require(core::electronic_reference_shape_valid(rks_reference) && rks_reference.restricted() &&
              rks_reference.channels[0].coefficients.data() == gradient.orbitals[0].vectors.data(),
          "RKS common electronic reference copied or changed orbital ownership");

  const auto rks_input = cc::prepare_canonical_reference_input(rks_reference);
  require(rks_input.occupied == 1 && rks_input.virtuals == 1 &&
              rks_input.orbital_energies.data() == gradient.orbitals[0].values.data() &&
              rks_input.reference_energy == gradient.diagnostic.component_energy,
          "validated RKS reference did not satisfy the common canonical input contract");
  near(rks_input.fock_mo[0], -1, "RKS common MO Fock occupied diagonal");
  near(rks_input.fock_mo[3], 3, "RKS common MO Fock virtual diagonal");

  Fixture cpu;
  // Resolve the complete CPU strategy, including its schedule; relabeling a
  // CUDA backend alone must remain invalid under the shared provider contract.
  cpu.id.determinant.model = resolve_fock_build(cpu.id.determinant.model.spec, FockBackend::Cpu);
  cpu.id.model.device = -1;
  cpu.sync();
  require(cpu.validate(true, &gradient), "CPU RKS state with explicit host device rejected");
  near(gradient.weighted_density[0][0], -1, "wrong CPU RKS W");
  cpu.id.model.device = 0;
  cpu.sync();
  require(!cpu.validate(), "CPU accepted a CUDA device ordinal");

  for (const std::size_t beta : {0U, 1U}) {
    Fixture uks;
    uks.id.determinant.model = ks_fock(FockSpin::Unrestricted);
    uks.id.determinant.occupied = {1, beta};
    uks.id.model.spins = 2;
    uks.physical.density = {{.5, 0, 0, 0}, {.5 * beta, 0, 0, 0}};
    uks.physical.fock.push_back(uks.physical.fock[0]);
    uks.candidate.spins.push_back(uks.candidate.spins[0]);
    uks.sync();
    VerifiedKsFinalState state;
    require(uks.validate(true, &state), "analytic UKS state rejected");
    require(state.weighted_density.size() == 2, "UKS lost a spin W block");
    near(state.weighted_density[0][0], -.5, "wrong alpha W");
    near(state.weighted_density[1][0], -.5 * beta, "wrong beta W");
    const auto uks_reference = electronic_reference(state, uks.s, uks.h);
    require(core::electronic_reference_shape_valid(uks_reference) &&
                uks_reference.spin_channels == 2 && uks_reference.channels[0].occupied == 1 &&
                uks_reference.channels[1].occupied == beta,
            "UKS common electronic reference lost spin occupations");

    bool restricted_only = false;
    try {
      (void)cc::prepare_canonical_reference_input(uks_reference);
    } catch (const std::invalid_argument&) {
      restricted_only = true;
    }
    require(restricted_only, "RCCSD accepted a two-spin UKS reference");
    Fixture cpu_uks = uks;
    cpu_uks.id.determinant.model =
        resolve_fock_build(cpu_uks.id.determinant.model.spec, FockBackend::Cpu);
    cpu_uks.id.model.device = -1;
    cpu_uks.sync();
    require(cpu_uks.validate(true, &state), "CPU UKS final-state proof rejected");
    require(state.weighted_density.size() == 2, "CPU UKS lost a spin W block");
  }
}

void cpu_uks_inverted_frontier_requires_root_following() {
  Fixture uks;
  uks.id.model.spins = 2;
  uks.id.model.device = -1;
  uks.id.determinant.model =
      resolve_fock_build(ks_fock(FockSpin::Unrestricted).spec, FockBackend::Cpu);
  uks.id.determinant.occupied = {1, 1};
  uks.physical.density = {{.5, 0, 0, 0}, {.5, 0, 0, 0}};
  uks.physical.fock.push_back({6, 0, 0, -4});
  auto beta = uks.candidate.spins.front();
  beta.values = {3, -1};
  uks.candidate.spins.push_back(std::move(beta));
  uks.sync();

  VerifiedKsFinalState state;
  std::string detail;
  require(!validate_ks_final_state(uks.id, uks.s, uks.h, uks.physical, uks.candidate, uks.limits,
                                   true, state, detail),
          "untracked CPU UKS admitted an inverted frontier");
  require(
      detail.find("unordered eigenvalues") != std::string::npos && state.weighted_density.empty(),
      "untracked CPU UKS did not refuse orbital ordering before publishing W");
  uks.physical.root_followed = true;
  require(uks.validate(true, &state),
          "root-followed CPU UKS rejected a physical inverted frontier");
  near(state.weighted_density[1][0], 1.5, "root-followed beta W lost its occupied eigenvalue");
}

void automatic_empty_spin_identity() {
  // A nonorthogonal, exactly solvable two-orbital state isolates model
  // admission from SCF convergence. Validate the same zero-spin shape under
  // the incumbent CPU contract, then require CUDA to reject its unqualified
  // physical-birth semantics even when handed otherwise valid detached data.
  const auto entry = generated::automatic_libxc_entry("MGGA_C_TPSS");
  require(static_cast<bool>(entry), "automatic TPSS CPU registry is unavailable");
  for (const unsigned empty : {0U, 1U, 2U}) {
    Fixture uks;
    uks.id.model.functional = entry.functional_code;
    uks.id.model.scf_domain_version = entry.program->domain_version;
    uks.id.model.spins = 2;
    uks.id.determinant.model = ks_fock(FockSpin::Unrestricted);
    uks.id.determinant.occupied = {empty == 0 ? 0U : 1U, empty == 1 ? 0U : 1U};
    uks.physical.density = {{empty == 0 ? 0.0 : .5, 0, 0, 0}, {empty == 1 ? 0.0 : .5, 0, 0, 0}};
    uks.physical.fock.push_back(uks.physical.fock[0]);
    uks.candidate.spins.push_back(uks.candidate.spins[0]);
    auto cpu = uks;
    cpu.id.determinant.model = resolve_fock_build(cpu.id.determinant.model.spec, FockBackend::Cpu);
    cpu.id.model.device = -1;
    cpu.sync();
    require(cpu.validate(), "empty-spin admission repair changed the CPU work-domain contract");
#if GENERATIVEQC_HAS_CUDA
    if (generated::automatic_cuda_point_entry(entry.functional_code)) {
      uks.sync();
      require(uks.validate() == (empty == 2),
              "detached automatic CUDA state bypassed its empty-spin admission boundary");
    }
#endif
  }
}

void cuda_range_exchange_identity() {
  // Analytic nonorthogonal densities/orbitals exercise the complete final-state
  // proof independently of SCF. Only provider identity changes across cases.
  for (const auto spin : {FockSpin::Restricted, FockSpin::Unrestricted}) {
    for (const auto primary : {FockApproximation::Exact, FockApproximation::DensityFitted}) {
      for (const double short_range : {0.0, 0.2}) {
        Fixture state;
        auto spec = make_rsh_primary_fock_spec(spin, short_range);
        spec.exchange.present = short_range != 0.0;
        spec.coulomb.approximation = spec.exchange.approximation = primary;
        state.id.determinant.model = resolve_fock_build(spec, FockBackend::Cuda, 1e-12);
        state.id.model.functional = semilocal_family_code(SemilocalFamily::Pbe);
        state.id.model.range_correction = resolve_fock_build(
            make_rsh_correction_fock_spec(spin, short_range, 1.0, 0.3), FockBackend::Cuda, 1e-12);
        if (spin == FockSpin::Unrestricted) {
          state.id.determinant.occupied = {1, 0};
          state.id.model.spins = 2;
          state.physical.density = {{.5, 0, 0, 0}, {0, 0, 0, 0}};
          state.physical.fock.push_back(state.physical.fock[0]);
          state.candidate.spins.push_back(state.candidate.spins[0]);
        }
        state.sync();
        state.limits.require_canonicality = true;
        VerifiedKsFinalState retained;
        require(state.validate(true, &retained),
                "CUDA RSH matched primary/exact LR state rejected");
        require(retained.identity == state.id &&
                    retained.weighted_density.size() == state.id.model.spins,
                "CUDA RSH proof lost its provider identities or spin weights");

        auto fitted = state;
        const auto fitted_lr = make_rsh_correction_fock_spec(spin, short_range, 1.0, 0.33,
                                                             FockApproximation::DensityFitted);
        fitted.id.model.range_correction = resolve_fock_build(fitted_lr, FockBackend::Cuda, 1e-12);
        fitted.sync();
        require(fitted.validate() == (primary == FockApproximation::DensityFitted),
                "fitted CUDA PBE LR requires a matched fitted primary");
        fitted.id.model.range_correction =
            resolve_fock_build(fitted_lr, FockBackend::Cuda, 1e-12, 1e-8);
        fitted.sync();
        require(!fitted.validate(), "fitted CUDA PBE LR accepted a different metric cutoff");

        const std::vector<std::function<void(Fixture&)>> invalid = {
            [](auto& a) { a.id.model.range_correction->backend = FockBackend::Cpu; },
            [](auto& a) {
              a.id.model.range_correction->spec.spin =
                  a.id.determinant.model.spec.spin == FockSpin::Restricted ? FockSpin::Unrestricted
                                                                           : FockSpin::Restricted;
            },
            [](auto& a) { a.id.model.range_correction->spec.derivative_order = 1; },
            [](auto& a) { a.id.model.range_correction->spec.coulomb.present = true; },
            [](auto& a) { a.id.model.range_correction->spec.exchange.present = false; },
            [](auto& a) {
              a.id.model.range_correction->spec.exchange.approximation =
                  FockApproximation::DensityFitted;
            },
            [](auto& a) {
              a.id.model.range_correction->spec.exchange.op = FockOperator::FullRange;
            },
            [](auto& a) { a.id.model.range_correction->spec.exchange.omega = 0.0; },
            [](auto& a) { a.id.model.range_correction->screening_tolerance = 1e-10; },
            [](auto& a) { a.id.model.semilocal_exchange_scale = 0.75; },
            [](auto& a) { a.physical.reported_energy += 1e-5; },
        };
        for (const auto& mutate : invalid) {
          auto bad = state;
          mutate(bad);
          bad.sync();
          require(!bad.validate(), "CUDA RSH accepted an incompatible provider or physical state");
        }
        if (spec.exchange.present) {
          auto mismatch = state;
          auto incompatible = spec;
          incompatible.exchange.approximation = primary == FockApproximation::Exact
                                                    ? FockApproximation::DensityFitted
                                                    : FockApproximation::Exact;
          mismatch.id.determinant.model =
              resolve_fock_build(incompatible, FockBackend::Cuda, 1e-12);
          mismatch.sync();
          require(!mismatch.validate(), "CUDA RSH accepted mismatched primary J/K approximations");
        }
      }
    }
  }
}

void cpu_composed_global_hybrid_identity() {
  for (const double fraction : {0.2, 0.37}) {
    for (const bool unrestricted : {false, true}) {
      Fixture composed;
      const auto spin = unrestricted ? FockSpin::Unrestricted : FockSpin::Restricted;
      composed.id.determinant.model =
          resolve_fock_build(make_global_hybrid_fock_spec(spin, fraction), FockBackend::Cpu);
      composed.id.model.device = -1;
      composed.id.model.functional = semilocal_family_code(SemilocalFamily::B3lyp);
      composed.id.model.scf_domain_version =
          semilocal_family_domain_version(SemilocalFamily::B3lyp);
      if (unrestricted) {
        composed.id.determinant.occupied = {1, 0};
        composed.id.model.spins = 2;
        composed.physical.density = {{.5, 0, 0, 0}, {0, 0, 0, 0}};
        composed.physical.fock.push_back(composed.physical.fock[0]);
        composed.candidate.spins.push_back(composed.candidate.spins[0]);
      }
      composed.sync();
      require(composed.validate(), "CPU composed full-range identity was rejected");

      auto stale = composed;
      stale.physical.identity.determinant.model.spec.exchange.coefficient -= 0.01;
      require(!stale.validate(), "CPU composed final state accepted another K coefficient");
      stale = composed;
      stale.candidate.identity.determinant.model.spec.exchange.coefficient -= 0.01;
      require(!stale.validate(), "CPU composed eigenframe accepted another K coefficient");
      stale = composed;
      stale.id.model.semilocal_exchange_scale = 0.75;
      stale.sync();
      require(!stale.validate(), "CPU composed B3 family accepted changed semilocal scales");
    }
  }
}

void cuda_global_hybrid_identity() {
  for (const bool unrestricted : {false, true}) {
    const auto spin = unrestricted ? FockSpin::Unrestricted : FockSpin::Restricted;
    for (const bool b3lyp : {false, true}) {
      Fixture hybrid;
      hybrid.id.determinant.model = cuda_global_hybrid_fock(spin, b3lyp ? 0.2 : 0.25);
      hybrid.id.model.functional =
          semilocal_family_code(b3lyp ? SemilocalFamily::B3lyp : SemilocalFamily::Pbe);
      hybrid.id.model.scf_domain_version =
          semilocal_family_domain_version(b3lyp ? SemilocalFamily::B3lyp : SemilocalFamily::Pbe);
      hybrid.id.model.semilocal_exchange_scale = b3lyp ? 1.0 : 0.75;
      hybrid.id.model.semilocal_correlation_scale = 1.0;
      if (unrestricted) {
        hybrid.id.determinant.occupied = {1, 0};
        hybrid.id.model.spins = 2;
        hybrid.physical.density = {{.5, 0, 0, 0}, {0, 0, 0, 0}};
        hybrid.physical.fock.push_back(hybrid.physical.fock[0]);
        hybrid.candidate.spins.push_back(hybrid.candidate.spins[0]);
      }
      hybrid.sync();
      require(hybrid.validate(), b3lyp ? "CUDA B3LYP final-state identity rejected"
                                       : "CUDA PBE0 final-state identity rejected");

      const auto exact = hybrid;
      for (const auto j : {FockApproximation::Exact, FockApproximation::DensityFitted})
        for (const auto k : {FockApproximation::Exact, FockApproximation::DensityFitted}) {
          auto spec = exact.id.determinant.model.spec;
          spec.coulomb.approximation = j;
          spec.exchange.approximation = k;
          hybrid = exact;
          hybrid.id.determinant.model = resolve_fock_build(spec, FockBackend::Cuda, 0.0, 1e-10);
          hybrid.sync();
          const bool admitted = j == k;
          require(hybrid.validate() == admitted, "CUDA hybrid accepted an unqualified J/K pair");
          if (admitted) {
            if (b3lyp && j == FockApproximation::DensityFitted) {
              hybrid.limits.require_canonicality = true;
              VerifiedKsFinalState force_ready;
              require(hybrid.validate(true, &force_ready),
                      "CUDA DF B3LYP rejected its weighted final state");
              require(force_ready.identity == hybrid.id &&
                          force_ready.identity.model.functional ==
                              semilocal_family_code(SemilocalFamily::B3lyp) &&
                          force_ready.identity.model.scf_domain_version ==
                              semilocal_family_domain_version(SemilocalFamily::B3lyp) &&
                          force_ready.identity.determinant.model.spec.coulomb.approximation ==
                              FockApproximation::DensityFitted &&
                          force_ready.identity.determinant.model.spec.exchange.approximation ==
                              FockApproximation::DensityFitted &&
                          force_ready.weighted_density.size() == hybrid.id.model.spins,
                      "CUDA DF B3LYP force publication changed its functional, DF owner or W");

              const KsFinalStateEvidence evidence{hybrid.id,
                                                  hybrid.candidate.fock_density_generation,
                                                  true,
                                                  hybrid.physical.components,
                                                  hybrid.physical.reported_energy,
                                                  hybrid.physical.physical_residual};
              KsFinalStateDiagnostic accepted;
              std::string detail;
              require(validate_ks_final_state_evidence(hybrid.id, 2, evidence, hybrid.limits,
                                                       force_ready.diagnostic.determinant, accepted,
                                                       detail),
                      detail.c_str());
              auto stale = evidence;
              --stale.identity.model.scf_domain_version;
              require(!validate_ks_final_state_evidence(hybrid.id, 2, stale, hybrid.limits,
                                                        force_ready.diagnostic.determinant,
                                                        accepted, detail) &&
                          accepted.determinant.eigenframes.empty(),
                      "CUDA DF B3LYP accepted stale functional evidence");
              stale = evidence;
              stale.identity.determinant.model.spec.exchange.approximation =
                  FockApproximation::Exact;
              require(!validate_ks_final_state_evidence(hybrid.id, 2, stale, hybrid.limits,
                                                        force_ready.diagnostic.determinant,
                                                        accepted, detail),
                      "CUDA DF B3LYP accepted a switched final-state Hamiltonian");
              auto wrong_version = hybrid;
              --wrong_version.id.model.scf_domain_version;
              wrong_version.sync();
              require(!wrong_version.validate(true),
                      "CUDA DF B3LYP accepted an unsupported functional version");
            }
            spec.exchange.coefficient -= 0.01;
            hybrid.id.determinant.model = resolve_fock_build(spec, FockBackend::Cuda, 0.0, 1e-10);
            hybrid.sync();
            require(!hybrid.validate(),
                    "CUDA hybrid accepted wrong matched-provider exchange fraction");
          }
        }
      hybrid = exact;

      hybrid.id.determinant.model = cuda_global_hybrid_fock(spin, (b3lyp ? 0.2 : 0.25) + 0.01);
      hybrid.sync();
      require(!hybrid.validate(), b3lyp ? "CUDA B3LYP accepted wrong exact-exchange fraction"
                                        : "CUDA PBE0 accepted wrong exact-exchange fraction");
    }
  }

  Fixture scaled_pbe;
  scaled_pbe.id.determinant.model = cuda_global_hybrid_fock(FockSpin::Restricted, 0.25);
  scaled_pbe.id.model.semilocal_exchange_scale = 0.8;
  scaled_pbe.sync();
  require(!scaled_pbe.validate(), "CUDA accepted an unqualified scaled PBE hybrid");
}

#if GENERATIVEQC_HAS_CUDA
void cuda_split_hybrid_identity() {
  struct Method {
    std::uint32_t code;
    double fraction;
    std::uint32_t linked_variational_domain;
  };
  // Stable Libxc-encoded M06-2X/MN15 identities, with independent expectations.
  for (const bool unrestricted : {false, true}) {
    for (const auto method :
         {Method{0x201c2U, 27.0 / 50.0, kCudaM062XVariational ? kCudaM062XVariationalDomain : 0},
          Method{0x2010cU, 11.0 / 25.0, kCudaMN15Variational ? kCudaMN15VariationalDomain : 0}}) {
      Fixture original;
      original.id.determinant.model = cuda_global_hybrid_fock(
          unrestricted ? FockSpin::Unrestricted : FockSpin::Restricted, method.fraction);
      original.id.model.functional = method.code;
      original.id.model.scf_domain_version = 4;
      if (unrestricted) {
        original.id.determinant.occupied = {1, 0};
        original.id.model.spins = 2;
        original.physical.density = {{.5, 0, 0, 0}, {0, 0, 0, 0}};
        original.physical.fock.push_back(original.physical.fock[0]);
        original.candidate.spins.push_back(original.candidate.spins[0]);
      }
      original.limits.require_canonicality = true;
      for (const auto j : {FockApproximation::Exact, FockApproximation::DensityFitted}) {
        for (const auto k : {FockApproximation::Exact, FockApproximation::DensityFitted}) {
          auto state = original;
          auto spec = state.id.determinant.model.spec;
          spec.coulomb.approximation = j;
          spec.exchange.approximation = k;
          state.id.determinant.model = resolve_fock_build(spec, FockBackend::Cuda, 0.0, 1e-10);
          state.sync();
          const bool admitted = j == k;
          VerifiedKsFinalState verified;
          require(state.validate(true, &verified) == admitted,
                  "split-hybrid final-state admission disagrees with its physical J/K model");
          if (method.linked_variational_domain) {
            auto variational = state;
            variational.id.model.scf_domain_version = method.linked_variational_domain;
            variational.sync();
            require(variational.validate(true) == admitted,
                    "split-hybrid Hessian state requires the same matched physical J/K model");
            variational.id.model.grid.partition_iterations = 2;
            variational.sync();
            require(!variational.validate(true),
                    "split-hybrid Hessian state accepted the wrong partition order");
          }
          if (!admitted) continue;
          require(verified.identity == state.id &&
                      verified.weighted_density.size() == state.id.model.spins,
                  "split-hybrid force snapshot lost provider identity or weighted density");
          const KsFinalStateEvidence evidence{state.id,
                                              state.candidate.fock_density_generation,
                                              true,
                                              state.physical.components,
                                              state.physical.reported_energy,
                                              0.0};
          KsFinalStateDiagnostic accepted;
          std::string detail;
          require(
              validate_ks_final_state_evidence(state.id, 2, evidence, state.limits,
                                               verified.diagnostic.determinant, accepted, detail),
              "split-hybrid resident final-state evidence rejected");
          auto stale = evidence;
          --stale.identity.model.scf_domain_version;
          require(
              !validate_ks_final_state_evidence(state.id, 2, stale, state.limits,
                                                verified.diagnostic.determinant, accepted, detail),
              "split-hybrid accepted stale functional evidence");
          stale = evidence;
          stale.identity.determinant.model.spec.exchange.approximation =
              k == FockApproximation::Exact ? FockApproximation::DensityFitted
                                            : FockApproximation::Exact;
          require(
              !validate_ks_final_state_evidence(state.id, 2, stale, state.limits,
                                                verified.diagnostic.determinant, accepted, detail),
              "split-hybrid accepted switched physical provider evidence");
          auto invalid = state;
          invalid.id.determinant.model.spec.exchange.coefficient -= 0.01;
          invalid.id.determinant.model =
              resolve_fock_build(invalid.id.determinant.model.spec, FockBackend::Cuda, 0.0, 1e-10);
          invalid.sync();
          require(!invalid.validate(true), "split-hybrid accepted a modified exchange fraction");
          invalid = state;
          invalid.id.model.semilocal_exchange_scale = 0.9;
          invalid.sync();
          require(!invalid.validate(true), "split-hybrid accepted modified semilocal scaling");
          invalid = state;
          --invalid.id.model.scf_domain_version;
          invalid.sync();
          require(!invalid.validate(true), "split-hybrid accepted an unsupported domain version");
        }
      }
    }
  }
}
#endif

void identity_rejection() {
  const std::vector<std::function<void(KsFinalStateIdentity&)>> changes{
      [](auto& id) { ++id.determinant.factor.basis; },
      [](auto& id) { ++id.determinant.factor.reference; },
      [](auto& id) { ++id.determinant.factor.orbital_generation; },
      [](auto& id) { ++id.determinant.factor.density_generation; },
      [](auto& id) { ++id.determinant.solve_epoch; },
      [](auto& id) { ++id.model.owner; },
      [](auto& id) { ++id.model.grid.radial_points; },
      [](auto& id) { id.model.functional = (id.model.functional + 1U) % 3U; },
      [](auto& id) { ++id.model.tile_points; },
      [](auto& id) { ++id.model.device; },
      [](auto& id) { ++id.model.scf_domain_version; },
      [](auto& id) { id.determinant.model.screening_tolerance *= 2; }};
  for (const auto& change : changes) {
    Fixture a;
    change(a.physical.identity);
    require(!a.validate(), "stale physical KS identity passed");
    a = Fixture{};
    change(a.candidate.identity);
    require(!a.validate(), "stale orbital KS identity passed");
  }
}

void preflight_failure_diagnostics() {
  const std::vector<std::pair<std::function<void(Fixture&)>, const char*>> changes{
      {[](auto& a) { ++a.physical.identity.model.owner; }, "physical identity mismatch"},
      {[](auto& a) { ++a.candidate.identity.model.owner; }, "orbital identity mismatch"},
      {[](auto& a) { a.physical.physical = false; }, "physical state not established"},
      {[](auto& a) { a.physical.density.clear(); }, "density spin shape mismatch"},
      {[](auto& a) { a.physical.fock.clear(); }, "Fock spin shape mismatch"},
      {[](auto& a) { a.candidate.spins.clear(); }, "orbital spin shape mismatch"},
      {[](auto& a) { ++a.candidate.fock_density_generation; }, "Fock-density generation mismatch"}};
  for (const auto& [change, expected] : changes) {
    Fixture a;
    change(a);
    VerifiedKsFinalState output;
    output.density = {{123.0}};
    std::string detail;
    require(!validate_ks_final_state(a.id, a.s, a.h, a.physical, a.candidate, a.limits, false,
                                     output, detail),
            "invalid preflight evidence passed");
    require(detail.find(expected) != std::string::npos,
            "KS rejection did not identify the failed preflight predicate");
    require(output.density.empty(), "rejected KS evidence retained previous output");
  }
}

void model_and_state_rejection() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<std::function<void(Fixture&)>> changes{
      [](auto& a) { a.id.model.owner = 0; },
      [](auto& a) { a.id.model.tile_points = 0; },
      [](auto& a) { a.id.model.version = 2; },
      [](auto& a) { a.id.model.scf_domain_version = 2; },
      [](auto& a) { a.id.model.functional = 3; },
      [](auto& a) { a.id.model.spins = 2; },
      [](auto& a) { a.id.model.device = -1; },
      [](auto& a) { a.id.model.grid.version = 99; },
      [](auto& a) { a.id.determinant.model.backend = FockBackend::Cpu; },
      [](auto& a) { a.id.determinant.model.spec.derivative_order = 1; },
      [](auto& a) { a.id.determinant.model.spec.exchange.present = true; },
      [](auto& a) { a.id.determinant.model.spec.coulomb.coefficient = .5; },
      [](auto& a) { a.physical.physical = false; },
      [](auto& a) { a.candidate.physical_origin = false; },
      [](auto& a) { a.candidate.fock_density_generation = 0; },
      [](auto& a) { --a.candidate.fock_density_generation; },
      [](auto& a) { ++a.candidate.fock_density_generation; },
      [](auto& a) { a.physical.density[0][0] += 1e-5; },
      [](auto& a) { a.physical.fock[0][0] += 1e-5; },
      [](auto& a) { a.candidate.spins[0].values[0] += 1e-5; },
      [](auto& a) { a.physical.physical_residual = 2e-9; },
      [](auto& a) { a.physical.physical_residual = -1e-12; },
      [](auto& a) { a.physical.reported_energy += 1e-5; },
      [nan](auto& a) { a.physical.components.xc = nan; },
      [nan](auto& a) { a.physical.components.exact_exchange = nan; },
      [nan](auto& a) { a.physical.physical_residual = nan; }};
  for (const auto& change : changes) {
    Fixture a;
    change(a);
    a.sync();
    require(!a.validate(), "invalid KS model or final state passed");
  }
}

}  // namespace

int main() {
  try {
    explicit_physical_stationarity_budget();
    residual_norm_contract();
    resident_evidence_contract();
    backend_product_policy();
    analytic_rks_and_uks();
    cpu_uks_inverted_frontier_requires_root_following();
    automatic_empty_spin_identity();
    cuda_range_exchange_identity();
    cpu_composed_global_hybrid_identity();
    cuda_global_hybrid_identity();
#if GENERATIVEQC_HAS_CUDA
    cuda_split_hybrid_identity();
#endif
    identity_rejection();
    preflight_failure_diagnostics();
    model_and_state_rejection();
    std::cout << "KS final-state contract tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
