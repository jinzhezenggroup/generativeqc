#include "dft/ks_final_state.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string_view>

#include "dft/cosx_ks_model.hpp"
#include "dft/global_hybrid_fock.hpp"
#include "dft/host_range_program.hpp"
#include "dft/r2scan_rvv10_model.hpp"
#include "dft/semilocal_family.hpp"
#include "dft/xc_user_expression_ks_abi.hpp"
#include "generated_m06_2x_stationary_host.hpp"
#include "generated_mn15_stationary_host.hpp"
#include "libxc_semilocal_cpu/generated_libxc_semilocal_registry.hpp"
#include "r2scan_cuda_domain.hpp"
#include "scf/mean_field.hpp"
#include "scf/reference/mean_field.hpp"

#if GENERATIVEQC_HAS_CUDA
#include "dft/split_hybrid_cuda_selection.hpp"
#include "generated_libxc_semilocal_cuda_registry.hpp"
#include "generated_split_hybrid_registry.cuh"
#endif

namespace generativeqc::dft {
namespace {

bool finite(const auto& values) {
  return std::all_of(values.begin(), values.end(),
                     [](double value) { return std::isfinite(value); });
}

bool valid_model(const KsFinalStateIdentity& identity) {
  const auto& model = identity.model;
  const auto& fock = identity.determinant.model;
  const bool cosx_exchange =
      fock.backend == scf::FockBackend::Cuda &&
      fock.spec.exchange.approximation == scf::FockApproximation::SeminumericalCosx;
  const auto host_split_fraction = [&] {
    using namespace generated;
    if (fock.backend != scf::FockBackend::Cpu && !cosx_exchange) return 0.0;
    if (model.functional == m06_2x_stationary_code &&
        model.scf_domain_version == m06_2x_stationary_program.domain_version)
      return m06_2x_stationary_exchange;
    if (model.functional == mn15_stationary_code &&
        model.scf_domain_version == mn15_stationary_program.domain_version)
      return mn15_stationary_exchange;
    return 0.0;
  }();
  const bool host_split = host_split_fraction != 0.0;
  if (host_split &&
      (model.range_correction || model.nonlocal_correlation || model.nonlocal_grid ||
       !fock.spec.exchange.present || fock.spec.exchange.omega != 0.0 ||
       fock.spec.exchange.coefficient != -host_split_fraction / (model.spins == 1 ? 2.0 : 1.0) ||
       model.semilocal_exchange_scale != 1.0 || model.semilocal_correlation_scale != 1.0))
    return false;
  const auto* host_range = generated::host_range_point(model.functional);
  if (host_range) {
    bool linked_provider = fock.backend == scf::FockBackend::Cpu;
#if GENERATIVEQC_HAS_CUDA
    if (fock.backend == scf::FockBackend::Cuda) {
      const auto* program = generated::automatic_cuda_point_entry(model.functional);
      linked_provider =
          program && program->matches_cpu_science(host_range->program->expression_identity, "",
                                                  host_range->program->ingredient_mask,
                                                  host_range->program->domain_version);
    }
#endif
    if (!linked_provider ||
        !generated::range_point_fock_matches(
            *host_range, fock.spec, model.range_correction ? &*model.range_correction : nullptr) ||
        model.nonlocal_correlation != host_range->nonlocal ||
        (host_range->nonlocal &&
         model.nonlocal_density_domain != nlc::Vv10DensityDomain::MolecularV1) ||
        model.scf_domain_version != host_range->program->domain_version ||
        model.semilocal_exchange_scale != 1 || model.semilocal_correlation_scale != 1)
      return false;
  }
#if GENERATIVEQC_HAS_CUDA
  const bool split_hybrid = host_split || generated::split_hybrid_registered(model.functional);
  const auto variational_domain = cuda_split_hybrid_variational_domain(model.functional);
  const bool variational =
      variational_domain && model.scf_domain_version == variational_domain &&
      !model.range_correction && !model.nonlocal_correlation && !model.nonlocal_grid &&
      cuda_split_hybrid_variational_model(model.functional, fock, model.spins, model.grid,
                                          model.semilocal_exchange_scale,
                                          model.semilocal_correlation_scale);
  const auto split_domain =
      host_split ? model.scf_domain_version : (variational ? variational_domain : 4U);
#else
  const bool split_hybrid = host_split;
  const auto split_domain = host_split ? model.scf_domain_version : 4U;
#endif
  const auto automatic_entry = generated::automatic_libxc_entry(model.functional);
  const bool automatic_libxc = static_cast<bool>(automatic_entry);
  const bool user_xc = model.functional == user_expression::kFunctionalCode;
  if (user_xc) {
    const auto& expression = model.user_expression_identity;
    const bool user_fitted =
        (fock.backend == scf::FockBackend::Cpu || fock.backend == scf::FockBackend::Cuda) &&
        (model.spins == 1 || model.spins == 2) &&
        fock.spec.coulomb.approximation == scf::FockApproximation::DensityFitted;
    if (expression.size() != 64 ||
        expression.find_first_not_of("0123456789abcdef") != std::string::npos ||
        fock.spec.exchange.present ||
        (fock.spec.coulomb.approximation != scf::FockApproximation::Exact && !user_fitted) ||
        model.range_correction || model.nonlocal_correlation || model.nonlocal_grid)
      return false;
  } else if (!model.user_expression_identity.empty()) {
    return false;
  }
  // Detached evidence cannot reopen a product rejected by live preparation.
  // This checks the determinant's occupations, not a display name or a zeroed
  // potential: empty-spin raw-work coefficients remain available to XC users.
  if ((automatic_libxc || host_range) && fock.backend == scf::FockBackend::Cuda &&
      model.spins == 2 &&
      std::any_of(identity.determinant.occupied.begin(), identity.determinant.occupied.end(),
                  [](auto occupied) { return occupied == 0; }))
    return false;
  bool automatic_backend_valid = fock.backend == scf::FockBackend::Cpu || cosx_exchange;
#if GENERATIVEQC_HAS_CUDA
  if (automatic_libxc && fock.backend == scf::FockBackend::Cuda && !cosx_exchange) {
    const auto* program = generated::automatic_cuda_point_entry(model.functional);
    const auto& cpu = *automatic_entry.program;
    const auto* restricted = generated::automatic_restricted_libxc_program(cpu.identifier);
    // A CUDA ordinal alone cannot authorize a detached automatic state. Bind
    // the installed provider to the same canonical science as CPU execution.
    automatic_backend_valid =
        program && program->functional_code == model.functional &&
        program->matches_cpu_science(cpu.expression_identity,
                                     restricted ? restricted->expression_identity : "",
                                     cpu.ingredient_mask, cpu.domain_version) &&
        (!restricted || (restricted->ingredient_mask == cpu.ingredient_mask &&
                         restricted->domain_version == cpu.domain_version));
  }
#endif
  const bool point_program = automatic_libxc || host_range || user_xc;
  const auto* family_metadata = split_hybrid || point_program
                                    ? nullptr
                                    : semilocal_family_metadata_from_code(model.functional);
  if (!split_hybrid && !point_program && !family_metadata) return false;
  const auto family = split_hybrid
                          ? SemilocalFamily::R2scan
                          : (point_program ? SemilocalFamily::Lda : family_metadata->family);
  const bool scalable_semilocal =
      family_metadata && family_metadata->component_coefficients_are_native_scales;
  const bool wb97mv = family_metadata && family == SemilocalFamily::Wb97mv;
  const bool gqc_rxn3c = family_metadata && family == SemilocalFamily::GqcRxn3c;
  const bool revised =
      family_metadata && model.nonlocal_correlation &&
      (fock.backend == scf::FockBackend::Cpu
           ? r2scan_rvv10_electronic_model_matches(
                 family, *model.nonlocal_correlation, model.semilocal_exchange_scale,
                 model.semilocal_correlation_scale,
                 fock.spec.exchange.present || model.range_correction.has_value())
           : r2scan_rvv10_model_matches(
                 family, *model.nonlocal_correlation, model.semilocal_exchange_scale,
                 model.semilocal_correlation_scale,
                 fock.spec.exchange.present || model.range_correction.has_value()));
  const auto hybrid = global_hybrid_composition(model.functional);
  const bool canonical_global_hybrid = hybrid.present && hybrid.fixed_semilocal;
  // CPU authenticates the physical K coefficient in the determinant's immutable
  // Fock identity. The fixed semilocal graph does not require a named fraction.
  // CUDA retains its independently qualified matched-composition restriction.
  const bool cpu_composed_global_hybrid = canonical_global_hybrid && family_metadata &&
                                          fock.backend == scf::FockBackend::Cpu &&
                                          !model.range_correction && !model.nonlocal_correlation;
  const bool cuda_matched_global_hybrid =
      fock.backend == scf::FockBackend::Cuda && !model.range_correction &&
      !model.nonlocal_correlation &&
      cuda_global_hybrid_jk_match(fock.spec, model.functional, model.spins,
                                  model.semilocal_exchange_scale,
                                  model.semilocal_correlation_scale);
  const bool cuda_scaled_global_hybrid = scalable_semilocal && cuda_matched_global_hybrid;
  const bool cuda_global_hybrid_cosx =
      !model.range_correction && !model.nonlocal_correlation &&
      cosx_ks_fock_matches(fock, model.functional, model.spins, model.semilocal_exchange_scale,
                           model.semilocal_correlation_scale) &&
      fock.spec.derivative_order == 1 &&
      fock.spec.coulomb.approximation == scf::FockApproximation::DensityFitted &&
      fock.spec.exchange.cosx == public_cosx_v1_spec() && fock.screening_tolerance == 1e-12 &&
      fock.metric_relative_threshold == 1e-10;
  // Ordinary semilocal K remains Direct-only; global hybrids, regardless of
  // whether their XC is GGA or meta-GGA, use the same exact/DF provider rule.
  const bool cuda_primary_exchange =
      fock.backend == scf::FockBackend::Cuda && !model.range_correction &&
      !model.nonlocal_correlation &&
      (hybrid.present ? cuda_matched_global_hybrid
                      : (!split_hybrid && semilocal_family_has_cuda_ks(family) &&
                         fock.spec.coulomb.approximation == scf::FockApproximation::Exact &&
                         fock.spec.exchange.approximation == scf::FockApproximation::Exact));
  const bool cuda_range_exchange = [&] {
    if (!family_metadata || !family_metadata->native_range_exchange || wb97mv ||
        fock.backend != scf::FockBackend::Cuda || !model.range_correction ||
        model.nonlocal_correlation || model.semilocal_exchange_scale != 1.0 ||
        model.semilocal_correlation_scale != 1.0)
      return false;
    const auto& correction = *model.range_correction;
    // A separate fitted LR owner must use the same cutoff convention as the
    // fitted primary. Its factorization and actual rank are independent.
    const auto primary = fock.spec.coulomb.approximation;
    const auto range = correction.spec.exchange.approximation;
    const bool fitted_range =
        (family == SemilocalFamily::Pbe || family == SemilocalFamily::GqcRxn3c) &&
        primary == scf::FockApproximation::DensityFitted &&
        range == scf::FockApproximation::DensityFitted &&
        correction.metric_relative_threshold == fock.metric_relative_threshold;
    return (primary == scf::FockApproximation::Exact ||
            primary == scf::FockApproximation::DensityFitted) &&
           (!fock.spec.exchange.present ||
            (fock.spec.exchange.approximation == primary &&
             fock.spec.exchange.op == scf::FockOperator::FullRange)) &&
           correction.backend == scf::FockBackend::Cuda && correction.spec.spin == fock.spec.spin &&
           correction.spec.derivative_order == 0 && !correction.spec.coulomb.present &&
           correction.spec.exchange.present &&
           (range == scf::FockApproximation::Exact || fitted_range) &&
           correction.spec.exchange.op == scf::FockOperator::LongRange &&
           correction.spec.exchange.omega > 0.0 &&
           correction.screening_tolerance == fock.screening_tolerance;
  }();
  const std::uint32_t expected_domain_version =
      user_xc           ? user_expression::kDomainVersion
      : host_range      ? host_range->program->domain_version
      : automatic_libxc ? automatic_entry.program->domain_version
      : split_hybrid    ? split_domain
      : (kCudaR2scanVariational && fock.backend == scf::FockBackend::Cuda &&
         family == SemilocalFamily::R2scan &&
         model.scf_domain_version == kCudaR2scanVariationalDomain)
          ? kCudaR2scanVariationalDomain
          : semilocal_family_domain_version(family);
  if (model.version != 1 || model.scf_domain_version != expected_domain_version ||
      (split_hybrid && !host_split && fock.backend != scf::FockBackend::Cuda) ||
      !model.tile_points || !model.owner || (model.spins != 1 && model.spins != 2) ||
      !((fock.backend == scf::FockBackend::Cpu && model.device == -1) ||
        (fock.backend == scf::FockBackend::Cuda && model.device >= 0)) ||
      identity.determinant.occupied.size() != model.spins ||
      (fock.spec.spin == scf::FockSpin::Restricted ? 1U : 2U) != model.spins ||
      fock.precision != scf::FockPrecision::Float64 ||
      (fock.spec.derivative_order != 0 && !cuda_global_hybrid_cosx) || !fock.spec.coulomb.present ||
      fock.spec.coulomb.coefficient != 1.0 ||
      (fock.spec.coulomb.approximation != scf::FockApproximation::Exact &&
       fock.spec.coulomb.approximation != scf::FockApproximation::DensityFitted) ||
      fock.spec.coulomb.op != scf::FockOperator::FullRange ||
      !std::isfinite(model.semilocal_exchange_scale) || model.semilocal_exchange_scale < 0 ||
      !std::isfinite(model.semilocal_correlation_scale) || model.semilocal_correlation_scale < 0 ||
      (automatic_libxc &&
       (!automatic_backend_valid || (fock.spec.exchange.present && !canonical_global_hybrid) ||
        model.range_correction || model.nonlocal_correlation ||
        model.semilocal_exchange_scale != 1.0 || model.semilocal_correlation_scale != 1.0)) ||
      (fock.spec.exchange.present &&
       (fock.spec.exchange.op != scf::FockOperator::FullRange ||
        (fock.spec.exchange.approximation != scf::FockApproximation::Exact &&
         fock.spec.exchange.approximation != scf::FockApproximation::DensityFitted &&
         !cuda_global_hybrid_cosx) ||
        fock.spec.exchange.coefficient >= 0)) ||
      (family_metadata && model.nonlocal_correlation &&
       !family_metadata->native_nonlocal_correlation && !revised) ||
      (family_metadata && model.range_correction && !family_metadata->native_range_exchange) ||
      (family_metadata && fock.backend == scf::FockBackend::Cuda && model.nonlocal_correlation &&
       !family_metadata->cuda_nonlocal_correlation && !revised) ||
      (revised &&
       ((fock.backend == scf::FockBackend::Cuda &&
         (model.scf_domain_version != kCudaR2scanVariationalDomain ||
          model.grid.partition_iterations != 3 ||
          (model.nonlocal_grid && model.nonlocal_grid->partition_iterations != 3))) ||
        (fock.backend != scf::FockBackend::Cuda && fock.backend != scf::FockBackend::Cpu) ||
        model.nonlocal_density_domain != nlc::Vv10DensityDomain::MolecularV1)) ||
      (!canonical_global_hybrid && !host_split && !wb97mv && !gqc_rxn3c && !host_range &&
       (!scalable_semilocal ||
        (fock.backend == scf::FockBackend::Cuda && !cuda_scaled_global_hybrid &&
         !cuda_range_exchange && !cuda_global_hybrid_cosx)) &&
       (model.semilocal_exchange_scale != 1 || model.semilocal_correlation_scale != 1 ||
        (fock.spec.exchange.present && !cuda_primary_exchange && !cuda_range_exchange) ||
        (model.range_correction && !cuda_range_exchange))) ||
      (canonical_global_hybrid && !host_split &&
       (model.semilocal_exchange_scale != hybrid.semilocal_exchange_scale ||
        model.semilocal_correlation_scale != hybrid.semilocal_correlation_scale ||
        (!cpu_composed_global_hybrid &&
         (!fock.spec.exchange.present ||
          fock.spec.exchange.coefficient !=
              -hybrid.exact_exchange / (model.spins == 1 ? 2.0 : 1.0))) ||
        (fock.backend == scf::FockBackend::Cuda && !cuda_matched_global_hybrid &&
         !cuda_global_hybrid_cosx))))
    return false;
  try {
    if (wb97mv) {
      if (!model.range_correction || !model.nonlocal_correlation ||
          model.nonlocal_density_domain != nlc::Vv10DensityDomain::MolecularV1 ||
          model.semilocal_exchange_scale != 1.0 || model.semilocal_correlation_scale != 1.0)
        return false;
      scf::require_wb97mv_composition(fock, *model.range_correction, *model.nonlocal_correlation);
    }
    if (gqc_rxn3c) {
      if (!model.range_correction || model.nonlocal_correlation ||
          model.semilocal_exchange_scale != 1.0 || model.semilocal_correlation_scale != 1.0)
        return false;
      scf::require_gqc_rxn3c_composition(fock, *model.range_correction);
    }
    validate_grid_spec(model.grid);
    if (model.nonlocal_grid) {
      if (!model.nonlocal_correlation || *model.nonlocal_grid == model.grid) return false;
      validate_grid_spec(*model.nonlocal_grid);
    }
    scf::validate_resolved_fock_build(fock);
    if (model.range_correction) scf::validate_resolved_fock_build(*model.range_correction);
  } catch (const std::invalid_argument&) {
    return false;
  }
  return true;
}

bool finite_components(const EnergyComponents& components) {
  return std::isfinite(components.nuclear) && std::isfinite(components.one_electron) &&
         std::isfinite(components.hartree) && std::isfinite(components.xc) &&
         std::isfinite(components.exact_exchange) && std::isfinite(components.total());
}

}  // namespace

core::ElectronicReferenceView electronic_reference(const VerifiedKsFinalState& state,
                                                   const scf::reference::Matrix& overlap,
                                                   const scf::reference::Matrix& hcore) {
  const auto spins = state.orbitals.size();
  if (!spins || spins > 2 || state.identity.determinant.occupied.size() != spins ||
      state.density.size() != spins || state.fock.size() != spins ||
      (!state.weighted_density.empty() && state.weighted_density.size() != spins))
    throw std::invalid_argument("invalid verified KS reference shape");

  core::ElectronicReferenceView view;
  view.basis_functions = state.orbitals.front().values.size();
  view.spin_channels = spins;
  view.overlap = overlap;
  view.hcore = hcore;
  view.energy = state.diagnostic.component_energy;
  for (std::size_t spin = 0; spin < spins; ++spin) {
    const auto& orbital = state.orbitals[spin];
    view.channels[spin] = {state.identity.determinant.occupied[spin],
                           orbital.vectors,
                           orbital.values,
                           state.density[spin],
                           state.fock[spin],
                           state.weighted_density.empty()
                               ? std::span<const double>{}
                               : std::span<const double>{state.weighted_density[spin]}};
  }
  core::validate_electronic_reference_shape(view);
  return view;
}

namespace {
bool valid_evidence_metadata(const KsFinalStateIdentity& current,
                             const KsFinalStateEvidence& evidence,
                             const scf::solver::FinalStateLimits& limits, std::string& detail) {
  if (!valid_model(current)) {
    detail =
        "invalid KS final-state model for functional " + std::to_string(current.model.functional);
    return false;
  }
  if (evidence.identity != current || !evidence.physical_origin ||
      evidence.fock_density_generation != current.determinant.factor.density_generation) {
    detail = "invalid KS final-state physical identity or generation";
    return false;
  }
  if (!finite_components(evidence.components) || !std::isfinite(evidence.reported_energy) ||
      !std::isfinite(evidence.physical_residual)) {
    detail = "nonfinite KS final-state physical evidence";
    return false;
  }
  const double energy_error = std::abs(evidence.components.total() - evidence.reported_energy);
  const double residual_gate =
      std::min(limits.stationarity_tolerance.value_or(1e-9), limits.density_tolerance);
  if (energy_error > limits.energy_tolerance || evidence.physical_residual < 0.0 ||
      evidence.physical_residual > residual_gate) {
    detail = "KS final state failed component-energy or physical-residual consistency";
    return false;
  }
  return true;
}
}  // namespace

bool validate_ks_final_state_evidence(const KsFinalStateIdentity& current, std::size_t dimension,
                                      const KsFinalStateEvidence& evidence,
                                      const scf::solver::FinalStateLimits& limits,
                                      const scf::solver::FinalStateDiagnostic& products,
                                      KsFinalStateDiagnostic& output, std::string& detail) {
  output = {};
  detail.clear();
  if (!limits.require_canonicality) {
    detail = "resident KS final-state evidence requires canonical products";
    return false;
  }
  if (!valid_evidence_metadata(current, evidence, limits, detail) ||
      !scf::solver::accept_final_state_products(current.determinant, dimension, limits, products,
                                                detail))
    return false;
  auto determinant = products;
  determinant.energy = evidence.components.total();
  determinant.energy_change = 0;
  output = {std::move(determinant), evidence.components.total(),
            std::abs(evidence.components.total() - evidence.reported_energy),
            evidence.physical_residual};
  return true;
}

bool validate_ks_final_state(const KsFinalStateIdentity& current,
                             const scf::reference::Matrix& overlap,
                             const scf::reference::Matrix& hcore, const KsPhysicalState& physical,
                             const KsFinalStateCandidate& candidate,
                             const scf::solver::FinalStateLimits& limits,
                             bool compute_weighted_density, VerifiedKsFinalState& output,
                             std::string& detail,
                             const scf::solver::FinalStateOperations* operations,
                             const scf::reference::Matrix* overlap_root) {
  output = {};
  detail.clear();
  if (physical.identity != current) {
    detail = "invalid KS final state: physical identity mismatch";
    return false;
  }
  if (candidate.identity != current) {
    detail = "invalid KS final state: orbital identity mismatch";
    return false;
  }
  if (!physical.physical) {
    detail = "invalid KS final state: physical state not established";
    return false;
  }
  if (physical.density.size() != current.model.spins) {
    detail = "invalid KS final state: density spin shape mismatch";
    return false;
  }
  if (physical.fock.size() != current.model.spins) {
    detail = "invalid KS final state: Fock spin shape mismatch";
    return false;
  }
  if (candidate.spins.size() != current.model.spins) {
    detail = "invalid KS final state: orbital spin shape mismatch";
    return false;
  }
  if (candidate.fock_density_generation != current.determinant.factor.density_generation) {
    detail = "invalid KS final state: Fock-density generation mismatch";
    return false;
  }

  const KsFinalStateEvidence evidence{current,
                                      candidate.fock_density_generation,
                                      candidate.physical_origin,
                                      physical.components,
                                      physical.reported_energy,
                                      physical.physical_residual};
  if (!valid_evidence_metadata(current, evidence, limits, detail)) return false;
  const double component_energy = physical.components.total();
  const double energy_error = std::abs(component_energy - physical.reported_energy);

  scf::solver::PhysicalFockFrame fock{current.determinant, true, physical.fock};
  scf::solver::FinalFrameCandidate orbitals{candidate.identity.determinant,
                                            candidate.fock_density_generation,
                                            candidate.physical_origin, candidate.spins};
  scf::solver::FinalStateDiagnostic determinant;
  const auto validate = current.model.spins == 2 && physical.root_followed
                            ? scf::solver::validate_occupation_ordered_final_state
                            : scf::solver::validate_final_state;
  if (!validate(current.determinant, overlap, hcore, physical.components.nuclear, physical.density,
                fock, orbitals, limits, determinant, detail, operations, overlap_root))
    return false;
  determinant.energy = component_energy;
  determinant.energy_change = 0;

  VerifiedKsFinalState verified{
      current,
      physical.density,
      physical.fock,
      {},
      candidate.spins,
      physical.components,
      {determinant, component_energy, energy_error, physical.physical_residual}};
  if (compute_weighted_density) {
    const double weight = current.model.spins == 1 ? 2.0 : 1.0;
    const auto n = static_cast<std::size_t>(std::sqrt(overlap.size()));
    for (std::size_t spin = 0; spin < current.model.spins; ++spin) {
      auto weighted = scf::reference::energy_weighted_density(
          verified.orbitals[spin].vectors, verified.orbitals[spin].values, n,
          current.determinant.occupied[spin], weight);
      if (!finite(weighted)) {
        detail = "nonfinite validated KS energy-weighted density";
        return false;
      }
      verified.weighted_density.push_back(std::move(weighted));
    }
  }
  verified.stationarity_tolerance = limits.stationarity_tolerance;
  output = std::move(verified);
  return true;
}

}  // namespace generativeqc::dft
