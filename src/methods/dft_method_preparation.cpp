#include "methods/dft_method_preparation.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "core/types.hpp"
#include "dft/application_precision.hpp"
#include "dft/cosx_ks_model.hpp"
#include "dft/global_hybrid_fock.hpp"
#include "dft/host_range_program.hpp"
#include "dft/r2scan_rvv10_model.hpp"
#include "dft/xc.hpp"
#include "dft/xc_user_expression_ks_abi.hpp"
#include "generated_m06_2x_stationary_host.hpp"
#include "generated_method_parameters.hpp"
#include "generated_mn15_stationary_host.hpp"
#include "libxc_semilocal_cpu/generated_libxc_semilocal_registry.hpp"
#include "methods/method.hpp"
#include "methods/scf_common_options.hpp"
#include "scf/mean_field.hpp"

#if GENERATIVEQC_HAS_CUDA
#include "generated_libxc_semilocal_cuda_registry.hpp"
#include "generated_split_hybrid_registry.cuh"
#endif

namespace generativeqc::methods::detail {
namespace {

// Descriptor interpretation is deliberately kept out of mutable execution
// owners. Every owner receives an already-validated, immutable plan.
std::optional<NativeKsExecutionPlan> legacy_ks_execution_plan(generativeqc_method method) noexcept {
  switch (method) {
    case GENERATIVEQC_METHOD_LDA_RKS:
      return NativeKsExecutionPlan{1, dft::SemilocalFamily::Lda, false};
    case GENERATIVEQC_METHOD_LDA_UKS:
      return NativeKsExecutionPlan{2, dft::SemilocalFamily::Lda, false};
    case GENERATIVEQC_METHOD_PBE_D4_RKS:
      return NativeKsExecutionPlan{1, dft::SemilocalFamily::Pbe, false, true};
    case GENERATIVEQC_METHOD_PBE_RKS:
      return NativeKsExecutionPlan{1, dft::SemilocalFamily::Pbe, false};
    case GENERATIVEQC_METHOD_PBE_UKS:
      return NativeKsExecutionPlan{2, dft::SemilocalFamily::Pbe, false};
    case GENERATIVEQC_METHOD_R2SCAN_RKS:
      return NativeKsExecutionPlan{1, dft::SemilocalFamily::R2scan, false};
    case GENERATIVEQC_METHOD_R2SCAN_UKS:
      return NativeKsExecutionPlan{2, dft::SemilocalFamily::R2scan, false};
    default:
      return std::nullopt;
  }
}

std::optional<double> semilocal_component(const generativeqc_ks_options& input,
                                          std::string_view component_id) {
  std::optional<double> value;
  for (std::uint32_t i = 0; i < input.semilocal_component_count; ++i) {
    const auto& term = input.semilocal_components[i];
    if (!term.component_id || !*term.component_id || !std::isfinite(term.coefficient))
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "invalid KS semilocal component");
    if (std::string_view(term.component_id) == component_id) {
      if (value)
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "duplicate KS semilocal component");
      value = term.coefficient;
    }
  }
  return value;
}

struct SemilocalAdmission {
  dft::SemilocalFamily family{dft::SemilocalFamily::Lda};
  double exchange_scale{1.0};
  double correlation_scale{1.0};
  std::uint32_t functional{};
  bool generated_split_hybrid{};
  const dft::SemilocalPointProgram* automatic_program{};
  const dft::RestrictedSemilocalPointProgram* automatic_restricted_program{};
};

std::optional<SemilocalAdmission> admit_curated_semilocal(const generativeqc_ks_options& input) {
  for (const auto& metadata : dft::kSemilocalFamilyMetadata) {
    if (input.semilocal_component_count != metadata.component_count ||
        input.semilocal_range_omega != metadata.range_omega)
      continue;
    double exchange_scale = 1.0;
    double correlation_scale = 1.0;
    bool matches = true;
    for (std::uint32_t i = 0; i < metadata.component_count; ++i) {
      const auto coefficient = semilocal_component(input, metadata.component_ids[i]);
      if (!coefficient) {
        matches = false;
        break;
      }
      if (metadata.component_coefficients_are_native_scales) {
        // Native scales are nonnegative. Signed combinations must instead pass
        // the automatic registry's exact match on the whole electronic graph.
        if (*coefficient < 0.0) {
          matches = false;
          break;
        }
        if (i == 0)
          exchange_scale = *coefficient;
        else if (i == 1)
          correlation_scale = *coefficient;
      } else if (*coefficient != metadata.component_coefficients[i]) {
        matches = false;
        break;
      }
    }
    if (matches) return SemilocalAdmission{metadata.family, exchange_scale, correlation_scale};
  }
  return std::nullopt;
}

/** Bind a native CPU point only for the complete compiler-generated hybrid recipe. */
std::optional<SemilocalAdmission> admit_host_split_hybrid(const generativeqc_ks_options& input) {
  if (input.semilocal_component_count != 2 || input.semilocal_range_omega != 0 ||
      input.has_nonlocal_correlation || input.exchange_term_count != 1)
    return std::nullopt;
  const auto& exchange = input.exchange_terms[0];
  if (exchange.operator_kind != GENERATIVEQC_KS_EXCHANGE_FULL_RANGE || exchange.omega != 0)
    return std::nullopt;
  const auto match = [&](const std::string_view(&components)[2], double fraction) {
    return exchange.coefficient == fraction && semilocal_component(input, components[0]) == 1.0 &&
           semilocal_component(input, components[1]) == 1.0;
  };
  using namespace dft::generated;
  if (match(m06_2x_stationary_components, m06_2x_stationary_exchange))
    return SemilocalAdmission{dft::SemilocalFamily::R2scan, 1,     1,
                              m06_2x_stationary_code,       false, &m06_2x_stationary_program};
  if (match(mn15_stationary_components, mn15_stationary_exchange))
    return SemilocalAdmission{dft::SemilocalFamily::R2scan, 1,     1,
                              mn15_stationary_code,         false, &mn15_stationary_program};
  return std::nullopt;
}

const dft::generated::HostRangePoint* admit_host_range(const generativeqc_ks_options& input) {
  if (!input.has_nonlocal_correlation && input.semilocal_range_omega <= 0) return nullptr;
  for (const auto& entry : dft::generated::host_range_points()) {
    if (input.semilocal_range_omega != entry.omega ||
        input.semilocal_component_count != entry.components.size() ||
        input.exchange_term_count != (entry.sr != 0   ? 2U
                                      : entry.lr != 0 ? 1U
                                                      : 0U) ||
        input.has_nonlocal_correlation != unsigned(entry.nonlocal.has_value()))
      continue;
    if (entry.nonlocal &&
        (input.nonlocal_variant != GENERATIVEQC_NONLOCAL_VV10 ||
         input.nonlocal_b != entry.nonlocal->b || input.nonlocal_c != entry.nonlocal->c ||
         input.nonlocal_coefficient != entry.nonlocal->coefficient))
      continue;
    if (!std::ranges::all_of(entry.components, [&](const auto& term) {
          return semilocal_component(input, term.component_id) == term.coefficient;
        }))
      continue;
    bool short_range = entry.sr == 0, long_range = entry.lr == 0;
    for (unsigned index = 0; index < input.exchange_term_count; ++index) {
      const auto& term = input.exchange_terms[index];
      if (term.omega != entry.omega) break;
      if (term.operator_kind == GENERATIVEQC_KS_EXCHANGE_SHORT_RANGE &&
          term.coefficient == entry.sr)
        short_range = true;
      if (term.operator_kind == GENERATIVEQC_KS_EXCHANGE_LONG_RANGE && term.coefficient == entry.lr)
        long_range = true;
    }
    if (short_range && long_range) return &entry;
  }
  return nullptr;
}

SemilocalAdmission admit_semilocal(const generativeqc_ks_options& input,
                                   generativeqc_backend backend, bool cosx_v1 = false) {
  if (!input.semilocal_components || !input.semilocal_component_count)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "KS execution plan requires semilocal components");
  if (!std::isfinite(input.semilocal_range_omega) || input.semilocal_range_omega < 0.0)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "invalid semilocal range parameter");

  if (backend == GENERATIVEQC_BACKEND_CPU_REFERENCE || backend == GENERATIVEQC_BACKEND_CUDA)
    if (const auto* entry = admit_host_range(input))
      return {dft::SemilocalFamily::Pbe, 1, 1, entry->code, false, entry->program};

  if (auto curated = admit_curated_semilocal(input)) return *curated;

  if (backend == GENERATIVEQC_BACKEND_CPU_REFERENCE || cosx_v1)
    if (const auto split = admit_host_split_hybrid(input)) return *split;

  if (input.semilocal_component_count == 1 && input.semilocal_range_omega == 0.0 &&
      input.exchange_term_count == 0 && !input.has_nonlocal_correlation) {
    const auto& component = input.semilocal_components[0];
    if (!component.component_id || !*component.component_id ||
        !std::isfinite(component.coefficient) || component.coefficient < 0.0)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "invalid KS semilocal component");
    if (component.coefficient == 1.0) {
      const auto automatic =
          dft::generated::automatic_libxc_entry(std::string_view(component.component_id));
      if (automatic)
        return {dft::SemilocalFamily::Lda,
                1.0,
                1.0,
                automatic.functional_code,
                false,
                automatic.program,
                dft::generated::automatic_restricted_libxc_program(
                    std::string_view(component.component_id))};
    }
  }

  if (const auto automatic = dft::generated::automatic_libxc_composition(input))
    return {dft::SemilocalFamily::Lda,
            1.0,
            1.0,
            automatic.functional_code,
            false,
            automatic.program,
            dft::generated::automatic_restricted_libxc_program(automatic.program->identifier)};

#if GENERATIVEQC_HAS_CUDA
  if (input.semilocal_component_count == 2 && input.semilocal_range_omega == 0.0) {
    const auto& first = input.semilocal_components[0];
    const auto& second = input.semilocal_components[1];
    if (first.component_id && second.component_id && *first.component_id && *second.component_id &&
        first.coefficient == 1.0 && second.coefficient == 1.0) {
      const auto functional = dft::generated::split_hybrid_functional_code(
          std::string_view(first.component_id), std::string_view(second.component_id));
      if (functional) return {dft::SemilocalFamily::R2scan, 1.0, 1.0, functional, true};
    }
  }
#endif

  throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                    "KS semilocal primitive graph has no qualified native lowerer");
}

std::string_view expected_scf_domain(const NativeKsExecutionPlan& plan) noexcept {
  if (plan.user_point) return dft::user_expression::kScfDomain;
  if (ks_scf_domain_version(plan) == dft::kCudaM062XVariationalDomain ||
      ks_scf_domain_version(plan) == dft::kCudaMN15VariationalDomain)
    return "libxc-7.0/split-global-hybrid-v1";
  if (dft::generated::host_range_point(plan.functional)) return dft::generated::kHostRangeDomain;
  if (plan.automatic_program)
    return ks_scf_domain_version(plan) == 5U ? dft::generated::kAutomaticDensityLibxcScfDomain
                                             : dft::generated::kAutomaticLibxcScfDomain;
  if (plan.generated_split_hybrid) return "libxc-7.0/split-global-hybrid-v1";
  return dft::semilocal_family_scf_domain(plan.semilocal_family);
}

std::optional<double> incremental_direct_jk_benchmark_density_rms_threshold(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr) return std::nullopt;
  errno = 0;
  char* end = nullptr;
  const double parsed = std::strtod(value, &end);
  if (errno == ERANGE || end == value || *end != '\0' || !std::isfinite(parsed) || parsed < 0.0)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      std::string(name) + " must be finite and nonnegative");
  return parsed;
}
}  // namespace

bool ks_is_unrestricted(const NativeKsExecutionPlan& plan) noexcept {
  return plan.spin_channels == 2;
}

bool cuda_ks_r2scan_rvv10_model_matches(const NativeKsExecutionPlan& plan,
                                        const scf::ScfOptions& options) noexcept {
  return dft::r2scan_rvv10_model_matches(
      plan.semilocal_family, plan.nonlocal_parameters, options.semilocal_exchange_scale,
      options.semilocal_correlation_scale, plan.full_range_exchange != 0.0);
}

bool cuda_ks_fitted_host_eligible(const generativeqc_method_descriptor& descriptor,
                                  const NativeKsExecutionPlan& plan,
                                  const scf::ScfOptions& options) noexcept {
  const bool lda_carrier = (descriptor.method == GENERATIVEQC_METHOD_LDA_RKS ||
                            descriptor.method == GENERATIVEQC_METHOD_LDA_UKS) &&
                           plan.semilocal_family == dft::SemilocalFamily::Lda;
  const bool pbe_carrier = (descriptor.method == GENERATIVEQC_METHOD_PBE_RKS ||
                            descriptor.method == GENERATIVEQC_METHOD_PBE_UKS);
  const bool r2scan_carrier = (descriptor.method == GENERATIVEQC_METHOD_R2SCAN_RKS ||
                               descriptor.method == GENERATIVEQC_METHOD_R2SCAN_UKS) &&
                              plan.semilocal_family == dft::SemilocalFamily::R2scan;
  const bool restricted_carrier = descriptor.method == GENERATIVEQC_METHOD_LDA_RKS ||
                                  descriptor.method == GENERATIVEQC_METHOD_PBE_RKS ||
                                  descriptor.method == GENERATIVEQC_METHOD_R2SCAN_RKS;
  const bool unrestricted_carrier = descriptor.method == GENERATIVEQC_METHOD_LDA_UKS ||
                                    descriptor.method == GENERATIVEQC_METHOD_PBE_UKS ||
                                    descriptor.method == GENERATIVEQC_METHOD_R2SCAN_UKS;
  const bool spin_matches_carrier = (restricted_carrier && plan.spin_channels == 1) ||
                                    (unrestricted_carrier && plan.spin_channels == 2);
  const bool canonical_r2scan_rvv10 =
      pbe_carrier && plan.nonlocal_correlation && !plan.range_exchange &&
      dft::r2scan_rvv10_model_matches(
          plan.semilocal_family, plan.nonlocal_parameters, options.semilocal_exchange_scale,
          options.semilocal_correlation_scale, plan.full_range_exchange != 0.0);
  const bool canonical_wb97mv =
      pbe_carrier && plan.semilocal_family == dft::SemilocalFamily::Wb97mv && plan.range_exchange &&
      plan.nonlocal_correlation && plan.full_range_exchange == 0.0 && plan.range_omega > 0.0 &&
      options.semilocal_exchange_scale == 1.0 && options.semilocal_correlation_scale == 1.0;
  const bool canonical_gqc_rxn3c =
      pbe_carrier && plan.semilocal_family == dft::SemilocalFamily::GqcRxn3c &&
      plan.range_exchange && !plan.nonlocal_correlation && plan.full_range_exchange == 0.0 &&
      plan.range_omega > 0.0 && options.semilocal_exchange_scale == 1.0 &&
      options.semilocal_correlation_scale == 1.0;
  const bool canonical_range_pbe =
      pbe_carrier && plan.full_range_exchange == 0.0 && ks_is_range_pbe(plan, options);
  const bool canonical_semilocal =
      !plan.nonlocal_correlation && !plan.range_exchange &&
      (lda_carrier || r2scan_carrier ||
       (pbe_carrier && plan.semilocal_family == dft::SemilocalFamily::Pbe &&
        plan.full_range_exchange == 0.0));
  const bool canonical_global_hybrid = !plan.nonlocal_correlation && !plan.range_exchange &&
                                       pbe_carrier &&
                                       (plan.semilocal_family == dft::SemilocalFamily::Pbe ||
                                        plan.semilocal_family == dft::SemilocalFamily::B3lyp) &&
                                       plan.full_range_exchange != 0.0;
  // Fitted CUDA targets only admit explicit restricted Huckel cold guesses
  // (MINAO is exact-only; automatic_cpu is CPU-only).
  const bool explicit_huckel_guess =
      options.preliminary_guess.has_value() && !options.preliminary_guess->automatic_cpu &&
      options.preliminary_guess->kind == scf::initial_guess::PreliminaryKind::Huckel &&
      plan.spin_channels == 1;
  const bool guess_allowed = (!descriptor.initial_guess && !options.preliminary_guess) ||
                             (descriptor.initial_guess != nullptr && explicit_huckel_guess);
  const bool radial_model = canonical_wb97mv || canonical_gqc_rxn3c || canonical_range_pbe;
  const bool nonlocal_model = canonical_r2scan_rvv10 || canonical_wb97mv;
  if ((!canonical_semilocal && !canonical_global_hybrid && !canonical_r2scan_rvv10 &&
       !radial_model) ||
      !spin_matches_carrier || !guess_allowed || plan.d4_correction || plan.dispersion.kind ||
      plan.dispersion.composite_profile || plan.generated_split_hybrid || plan.automatic_program ||
      plan.automatic_restricted_program || plan.cosx_v1 ||
      (!radial_model &&
       (plan.density_fitted_range_exchange || plan.automatic_density_fitted_range_exchange ||
        plan.short_range_exchange != 0.0 || plan.long_range_exchange != 0.0 ||
        plan.range_omega != 0.0)) ||
      (!nonlocal_model && options.nonlocal_grid_spec) ||
      options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_CUDA ||
      options.precision_mode != GENERATIVEQC_PRECISION_FP64 || options.incremental_direct_jk ||
      options.incremental_direct_jk_auto ||
      options.xc_execution_schedule != scf::ScfOptions::XcExecutionSchedule::DeviceFused ||
      options.application_precision_budget != std::array<double, 3>{} ||
      !options.resolved_fock_build)
    return false;

  const auto& strategy = *options.resolved_fock_build;
  const auto& spec = strategy.spec;
  const auto expected_spin =
      plan.spin_channels == 1 ? scf::FockSpin::Restricted : scf::FockSpin::Unrestricted;
  if (strategy.backend != scf::FockBackend::Cuda || spec.spin != expected_spin ||
      spec.derivative_order != 0 || !spec.coulomb.present || spec.coulomb.coefficient != 1.0 ||
      spec.coulomb.op != scf::FockOperator::FullRange || spec.coulomb.omega != 0.0 ||
      spec.coulomb.approximation != scf::FockApproximation::DensityFitted ||
      spec.coulomb.cosx.version != 0)
    return false;
  if (canonical_semilocal || canonical_r2scan_rvv10) {
    return options.semilocal_exchange_scale == 1.0 && options.semilocal_correlation_scale == 1.0 &&
           !spec.exchange.present;
  }
  if (radial_model) {
    if (spec.exchange.present) {
      return spec.exchange.approximation == scf::FockApproximation::DensityFitted &&
             spec.exchange.op == scf::FockOperator::FullRange && spec.exchange.omega == 0.0 &&
             spec.exchange.cosx.version == 0 && plan.short_range_exchange != 0.0;
    }
    return canonical_range_pbe && plan.short_range_exchange == 0.0;
  }
  return spec.exchange.present &&
         spec.exchange.approximation == scf::FockApproximation::DensityFitted &&
         spec.exchange.cosx.version == 0 &&
         dft::cuda_global_hybrid_jk_match(spec, ks_xc_functional_code(plan), plan.spin_channels,
                                          options.semilocal_exchange_scale,
                                          options.semilocal_correlation_scale);
}

bool ks_is_range_pbe(const NativeKsExecutionPlan& plan, const scf::ScfOptions& options) noexcept {
  return plan.range_exchange && !plan.automatic_program &&
         plan.semilocal_family == dft::SemilocalFamily::Pbe && !plan.nonlocal_correlation &&
         options.semilocal_exchange_scale == 1 && options.semilocal_correlation_scale == 1 &&
         plan.range_omega > 0 && plan.short_range_exchange != plan.long_range_exchange;
}

std::uint32_t ks_scf_domain_version(const NativeKsExecutionPlan& plan) noexcept {
  if (!ks_is_unrestricted(plan) && plan.automatic_restricted_program)
    return plan.automatic_restricted_program->domain_version;
  if (plan.automatic_program) return plan.automatic_program->domain_version;
  return plan.generated_split_hybrid ? 4U
                                     : dft::semilocal_family_domain_version(plan.semilocal_family);
}

std::uint32_t ks_xc_functional_code(const NativeKsExecutionPlan& plan) noexcept {
  return plan.functional ? plan.functional : dft::semilocal_family_code(plan.semilocal_family);
}

const char* ks_semilocal_family_name(const NativeKsExecutionPlan& plan) noexcept {
  if (plan.automatic_program) return plan.automatic_program->identifier;
  return plan.generated_split_hybrid ? "generated split global hybrid"
                                     : dft::semilocal_family_name(plan.semilocal_family);
}

bool ks_is_wb97x_rks(const NativeKsExecutionPlan& plan) noexcept {
  return plan.spin_channels == 1 &&
         dft::generated::is_wb97x_point(dft::generated::host_range_point(plan.functional)) &&
         !plan.d4_correction && !plan.dispersion.kind && !plan.dispersion.composite_profile;
}

bool ks_is_host_split_hybrid(const NativeKsExecutionPlan& plan) noexcept {
  return plan.automatic_program == &dft::generated::m06_2x_stationary_program ||
         plan.automatic_program == &dft::generated::mn15_stationary_program;
}

KsRangeExchangePolicy ks_range_exchange_policy(bool fitted_primary,
                                               KsRangeExchangePolicy default_policy) {
  const char* value = std::getenv("GENERATIVEQC_DF_RANGE_EXCHANGE");
  if (!value) return fitted_primary ? default_policy : KsRangeExchangePolicy::Exact;
  const std::string_view selection = value;
  if (selection != "auto" && selection != "df" && selection != "direct")
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "GENERATIVEQC_DF_RANGE_EXCHANGE must be auto, df or direct");
  if (!fitted_primary && selection == "df")
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "GENERATIVEQC_DF_RANGE_EXCHANGE=df requires density fitting");
  if (!fitted_primary || selection == "direct") return KsRangeExchangePolicy::Exact;
  return selection == "auto" ? KsRangeExchangePolicy::Automatic : KsRangeExchangePolicy::Fitted;
}

std::size_t ks_fitted_radial_budget(std::size_t bytes, bool split, bool long_range) {
  if (!split || !bytes) return bytes;
  if (bytes < 2U) throw std::bad_alloc();
  const auto primary = bytes / 2U;
  return long_range ? bytes - primary : primary;
}

scf::ScfOptions dft_options(const generativeqc_method_descriptor& descriptor,
                            generativeqc_backend backend, NativeKsExecutionPlan& execution_plan,
                            std::shared_ptr<const dft::SemilocalPointProgram> user_point) {
  if (!std::isfinite(descriptor.energy_tolerance) || !std::isfinite(descriptor.density_tolerance) ||
      !std::isfinite(descriptor.screening_tolerance))
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "DFT tolerances must be finite");
  scf::ScfOptions options = common_scf_options(descriptor);

  const auto legacy_plan = legacy_ks_execution_plan(descriptor.method);
  const auto mode = checked_density_fitting_mode(descriptor);
  // The compiled point producer owns XC only. Reuse the fitted Coulomb
  // owner for explicitly bound CPU/CUDA DF-J (RKS and UKS); never substitute
  // Direct or automatic fitting.
  const bool user_direct =
      mode == GENERATIVEQC_DENSITY_FITTING_NONE && !descriptor.density_fitting_auxiliary_basis;
  const bool user_fitted =
      descriptor.density_fitting_auxiliary_basis &&
      ((mode == GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE &&
        backend == GENERATIVEQC_BACKEND_CPU_REFERENCE) ||
       (mode == GENERATIVEQC_DENSITY_FITTING_CUDA && backend == GENERATIVEQC_BACKEND_CUDA));
  if (user_point && ((backend != GENERATIVEQC_BACKEND_CPU_REFERENCE &&
                      (backend != GENERATIVEQC_BACKEND_CUDA || !user_point->cuda_program)) ||
                     !descriptor.ks_options ||
                     (descriptor.method != GENERATIVEQC_METHOD_LDA_RKS &&
                      descriptor.method != GENERATIVEQC_METHOD_LDA_UKS) ||
                     (!user_direct && !user_fitted) ||
                     checked_precision_mode(descriptor) != GENERATIVEQC_PRECISION_FP64 ||
                     descriptor.initial_guess))
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "user XC requires Direct FP64 KS or explicit CPU/CUDA FP64 DF-J with "
                      "explicit auxiliary basis, without preliminary SCF");
  const generativeqc_ks_options* ks_input = nullptr;
  bool cosx_v1 = false;
  SemilocalAdmission semilocal;
  if (descriptor.ks_options) {
    ks_input = descriptor.ks_options;
    if (ks_input->struct_size < sizeof(generativeqc_ks_options) ||
        ks_input->abi_version != GENERATIVEQC_ABI_VERSION)
      throw MethodError(GENERATIVEQC_STATUS_ABI_MISMATCH, "KS execution-plan ABI mismatch");
    if (ks_input->struct_size != sizeof(generativeqc_ks_options) &&
        ks_input->struct_size != sizeof(generativeqc_ks_precision_options) &&
        ks_input->struct_size != sizeof(generativeqc_ks_nonlocal_grid_options) &&
        ks_input->struct_size != sizeof(generativeqc_ks_cpu_ao_cache_options) &&
        ks_input->struct_size != sizeof(generativeqc_ks_exchange_provider_options))
      throw MethodError(GENERATIVEQC_STATUS_ABI_MISMATCH,
                        "unknown or incomplete KS options extension");
    const generativeqc_ks_cpu_ao_cache_options* ao_cache_options = nullptr;
    if (ks_input->struct_size == sizeof(generativeqc_ks_exchange_provider_options)) {
      const auto& policy =
          *reinterpret_cast<const generativeqc_ks_exchange_provider_options*>(ks_input);
      if (policy.reserved ||
          (policy.exchange_provider != GENERATIVEQC_KS_EXCHANGE_PROVIDER_DEFAULT &&
           policy.exchange_provider != GENERATIVEQC_KS_EXCHANGE_PROVIDER_COSX_V1))
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "unknown KS exchange provider");
      cosx_v1 = policy.exchange_provider == GENERATIVEQC_KS_EXCHANGE_PROVIDER_COSX_V1;
    }
    if (ks_input->struct_size == sizeof(generativeqc_ks_cpu_ao_cache_options)) {
      const auto& capacity =
          *reinterpret_cast<const generativeqc_ks_cpu_ao_cache_options*>(ks_input);
      if (backend != GENERATIVEQC_BACKEND_CPU_REFERENCE ||
          capacity.ao_cache_bytes > std::numeric_limits<std::size_t>::max())
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          "invalid CPU KS AO cache allowance");
      options.cpu_rks_ao_cache_bytes = static_cast<std::size_t>(capacity.ao_cache_bytes);
      ao_cache_options = &capacity;
    }
    if (ks_input->struct_size == sizeof(generativeqc_ks_precision_options) ||
        ks_input->struct_size == sizeof(generativeqc_ks_nonlocal_grid_options) ||
        ks_input->struct_size == sizeof(generativeqc_ks_cpu_ao_cache_options)) {
      const auto& application =
          *reinterpret_cast<const generativeqc_ks_precision_options*>(ks_input);
      const std::array<double, 3> legacy_budget{application.energy, application.maximum_force,
                                                application.rms_force};
      bool requested = false;
      for (const auto allowance : legacy_budget) {
        if (!std::isfinite(allowance) || allowance < 0.0)
          throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                            "application precision allowances must be finite and nonnegative");
        requested = requested || allowance != 0.0;
      }
      if (requested && options.application_precision_budget != std::array<double, 3>{})
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          "application precision must have one method/KS transport owner");
      if (requested && (legacy_budget[0] == 0.0 ||
                        checked_precision_mode(descriptor) != GENERATIVEQC_PRECISION_AUTO))
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          "application precision requires AUTO and an energy allowance");
      if (requested) options.application_precision_budget = legacy_budget;
    }
    if ((ks_input->spin_channels != 1 && ks_input->spin_channels != 2) ||
        (ks_input->exchange_terms == nullptr) != (ks_input->exchange_term_count == 0))
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "invalid compiler KS execution plan");
    if (user_point) {
      // CPU AO capacity controls storage, not the admitted XC composition.
      const bool base_options = ks_input->struct_size == sizeof(generativeqc_ks_options);
      const bool ao_cache_only = ao_cache_options && ao_cache_options->base.version == 0 &&
                                 ao_cache_options->base.reserved == 0 &&
                                 ao_cache_options->base.grid == nullptr;
      if ((!base_options && !ao_cache_only) ||
          ks_input->spin_channels != legacy_plan->spin_channels ||
          ks_input->semilocal_component_count || ks_input->exchange_term_count ||
          ks_input->semilocal_range_omega || ks_input->has_nonlocal_correlation)
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          "user XC cannot be combined with a built-in KS composition");
      dft::validate_semilocal_point_program(*user_point);
      semilocal.functional = dft::user_expression::kFunctionalCode;
      semilocal.automatic_program = user_point.get();
    } else {
      semilocal = admit_semilocal(*ks_input, backend, cosx_v1);
    }
    execution_plan = {ks_input->spin_channels, semilocal.family, true,
                      descriptor.method == GENERATIVEQC_METHOD_PBE_D4_RKS};
    execution_plan.functional = semilocal.functional;
    execution_plan.generated_split_hybrid = semilocal.generated_split_hybrid;
    execution_plan.automatic_program = semilocal.automatic_program;
    execution_plan.automatic_restricted_program = semilocal.automatic_restricted_program;
    execution_plan.user_point = std::move(user_point);
    if (execution_plan.automatic_program && !execution_plan.user_point) {
      if ((backend != GENERATIVEQC_BACKEND_CPU_REFERENCE && backend != GENERATIVEQC_BACKEND_CUDA) ||
          (ks_input->has_nonlocal_correlation != 0 &&
           !dft::generated::host_range_point(execution_plan.functional)))
        throw MethodError(
            GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "automatic Libxc KS requires CPU/CUDA semilocal or global-hybrid execution");
#if GENERATIVEQC_HAS_CUDA
      if (backend == GENERATIVEQC_BACKEND_CUDA && !cosx_v1) {
        const auto* program = dft::generated::automatic_cuda_point_entry(execution_plan.functional);
        if (!program)
          throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                            "automatic Libxc CUDA KS requires a static provider; build with "
                            "GENERATIVEQC_ENABLE_AUTOMATIC_XC_CUDA_AOT=ON");
        // Authenticate individual CPU spin contracts; the CUDA expression
        // identity combines both layouts and cannot equal either part's hash.
        const auto& cpu = *execution_plan.automatic_program;
        const auto* restricted = execution_plan.automatic_restricted_program;
        if (!program->matches_cpu_science(cpu.expression_identity,
                                          restricted ? restricted->expression_identity : "",
                                          cpu.ingredient_mask, cpu.domain_version) ||
            (restricted && (restricted->ingredient_mask != cpu.ingredient_mask ||
                            restricted->domain_version != cpu.domain_version)))
          throw MethodError(GENERATIVEQC_STATUS_ABI_MISMATCH,
                            "automatic Libxc CPU/CUDA scientific identity mismatch");
      }
#endif
    }
    if (execution_plan.generated_split_hybrid && backend != GENERATIVEQC_BACKEND_CUDA)
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "generated split-global-hybrid KS currently requires CUDA");
  } else {
    if (!legacy_plan)
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "DFT execution requires a compiler-resolved KS plan");
    execution_plan = *legacy_plan;
    semilocal = {execution_plan.semilocal_family, 1.0, 1.0};
  }

  options.density_fitting_mode = mode;
  if ((mode == GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE &&
       backend != GENERATIVEQC_BACKEND_CPU_REFERENCE) ||
      (mode == GENERATIVEQC_DENSITY_FITTING_CUDA && backend != GENERATIVEQC_BACKEND_CUDA))
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "DFT density-fitting backend must match the calculation backend");
  if (descriptor.density_fitting_auxiliary_basis != nullptr &&
      options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "DFT auxiliary basis requires density fitting");
  if (descriptor.density_fitting_relative_threshold != 0.0)
    options.density_fitting_relative_threshold = descriptor.density_fitting_relative_threshold;
  options.density_fitting_memory_budget_bytes = descriptor.density_fitting_memory_budget_bytes;
  const auto precision_mode = checked_precision_mode(descriptor);
  if (precision_mode == GENERATIVEQC_PRECISION_AUTO && backend != GENERATIVEQC_BACKEND_CUDA)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "DFT automatic precision currently requires CUDA");
  options.precision_mode = precision_mode;

  scf::FockBuildSpec fock;
  fock.spin =
      ks_is_unrestricted(execution_plan) ? scf::FockSpin::Unrestricted : scf::FockSpin::Restricted;
  if (options.preliminary_guess && !options.preliminary_guess->automatic_cpu &&
      fock.spin != scf::FockSpin::Restricted)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "preliminary SCF requires a restricted target");
  fock.derivative_order = 0;
  fock.exchange.present = false;
  options.semilocal_exchange_scale = semilocal.exchange_scale;
  options.semilocal_correlation_scale = semilocal.correlation_scale;

  const generativeqc_ks_exchange_term* full_range = nullptr;
  const generativeqc_ks_exchange_term* short_range = nullptr;
  const generativeqc_ks_exchange_term* long_range = nullptr;
  if (ks_input) {
    const double divisor = ks_is_unrestricted(execution_plan) ? 1.0 : 2.0;
    for (std::uint32_t i = 0; i < ks_input->exchange_term_count; ++i) {
      const auto& term = ks_input->exchange_terms[i];
      if (!std::isfinite(term.coefficient) || term.coefficient < 0.0 ||
          !std::isfinite(term.omega) || term.omega < 0.0 || !std::isfinite(term.fock_coefficient) ||
          term.fock_coefficient != -term.coefficient / divisor)
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          "invalid KS exact-exchange contribution");
      switch (term.operator_kind) {
        case GENERATIVEQC_KS_EXCHANGE_FULL_RANGE:
          if (full_range || term.omega != 0.0)
            throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                              "invalid full-range exchange plan");
          full_range = &term;
          break;
        case GENERATIVEQC_KS_EXCHANGE_SHORT_RANGE:
          if (short_range || term.omega <= 0.0)
            throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                              "invalid short-range exchange plan");
          short_range = &term;
          break;
        case GENERATIVEQC_KS_EXCHANGE_LONG_RANGE:
          if (long_range || term.omega <= 0.0)
            throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                              "invalid long-range exchange plan");
          long_range = &term;
          break;
        default:
          throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "unknown KS exchange operator");
      }
    }
    if (full_range && (short_range || long_range))
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "KS execution cannot mix full- and range-separated exchange");
    if ((short_range && !long_range) ||
        (long_range && !short_range &&
         !dft::generated::host_range_point(execution_plan.functional)))
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "range-separated exchange requires short- and long-range terms");
    if (short_range &&
        (ks_input->exchange_term_count != 2 || short_range->omega != long_range->omega))
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "range-separated exchange requires one shared omega");
    if (full_range && ks_input->exchange_term_count != 1)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "full-range exchange requires one contribution");
    if (full_range) {
      execution_plan.full_range_exchange = full_range->coefficient;
      fock.exchange.present = full_range->coefficient != 0.0;
      fock.exchange.coefficient = full_range->fock_coefficient;
    } else if (long_range) {
      execution_plan.range_exchange = true;
      execution_plan.short_range_exchange = short_range ? short_range->coefficient : 0.0;
      execution_plan.long_range_exchange = long_range->coefficient;
      execution_plan.range_omega = long_range->omega;
      fock.exchange.present = short_range && short_range->coefficient != 0.0;
      fock.exchange.coefficient = short_range ? short_range->fock_coefficient : 0.0;
    }

    if (ks_input->has_nonlocal_correlation > 1)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "invalid nonlocal-correlation presence flag");
    if (ks_input->has_nonlocal_correlation) {
      dft::nlc::Vv10Variant variant;
      if (ks_input->nonlocal_variant == GENERATIVEQC_NONLOCAL_VV10)
        variant = dft::nlc::Vv10Variant::vv10;
      else if (ks_input->nonlocal_variant == GENERATIVEQC_NONLOCAL_RVV10)
        variant = dft::nlc::Vv10Variant::rvv10;
      else
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          "invalid KS nonlocal-correlation variant");
      if (!std::isfinite(ks_input->nonlocal_b) || ks_input->nonlocal_b <= 0.0 ||
          !std::isfinite(ks_input->nonlocal_c) || ks_input->nonlocal_c <= 0.0 ||
          !std::isfinite(ks_input->nonlocal_coefficient) || ks_input->nonlocal_coefficient <= 0.0 ||
          !ks_input->nonlocal_maximum_bytes)
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          "invalid KS nonlocal-correlation parameters or budget");
      execution_plan.nonlocal_correlation = true;
      execution_plan.nonlocal_parameters = {variant, ks_input->nonlocal_b, ks_input->nonlocal_c,
                                            ks_input->nonlocal_coefficient};
      execution_plan.nonlocal_maximum_bytes = ks_input->nonlocal_maximum_bytes;
    }
  }

  const auto& semilocal_metadata = dft::semilocal_family_metadata(execution_plan.semilocal_family);
  const bool r2scan_rvv10_electronic =
      execution_plan.nonlocal_correlation &&
      dft::r2scan_rvv10_electronic_model_matches(
          execution_plan.semilocal_family, execution_plan.nonlocal_parameters,
          options.semilocal_exchange_scale, options.semilocal_correlation_scale,
          fock.exchange.present || execution_plan.range_exchange);
  const bool r2scan_rvv10 =
      execution_plan.nonlocal_correlation &&
      dft::r2scan_rvv10_model_matches(
          execution_plan.semilocal_family, execution_plan.nonlocal_parameters,
          options.semilocal_exchange_scale, options.semilocal_correlation_scale,
          fock.exchange.present || execution_plan.range_exchange);
  const bool complete_cuda_nonlocal =
      execution_plan.nonlocal_correlation &&
      ((semilocal_metadata.cuda_nonlocal_correlation && execution_plan.range_exchange) ||
       (r2scan_rvv10 && options.precision_mode == GENERATIVEQC_PRECISION_FP64) ||
       dft::generated::host_range_point(execution_plan.functional));
  const bool cuda_nonlocal = backend == GENERATIVEQC_BACKEND_CUDA && complete_cuda_nonlocal;
  const bool scaled_or_hybrid = options.semilocal_exchange_scale != 1.0 ||
                                options.semilocal_correlation_scale != 1.0 || fock.exchange.present;
  // AUTO is admitted per component by CudaKsPlan: Direct Coulomb J may use
  // mixed arithmetic while exact exchange K remains strict FP64. Density-fitted
  // global hybrids retain their separate strict-FP64 admission.
  const bool cuda_global_hybrid =
      backend == GENERATIVEQC_BACKEND_CUDA && !execution_plan.range_exchange &&
      !execution_plan.nonlocal_correlation &&
      (options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE ||
       options.precision_mode != GENERATIVEQC_PRECISION_AUTO) &&
      fock.exchange.present;
  // A single source-derived composition check covers both curated and split
  // global hybrids. XC evaluation differs; full-range J/K does not.
  const auto functional = ks_xc_functional_code(execution_plan);
  const bool cuda_matched_global_hybrid =
      cuda_global_hybrid &&
      dft::global_hybrid_coefficients_match(fock, functional, execution_plan.spin_channels,
                                            options.semilocal_exchange_scale,
                                            options.semilocal_correlation_scale) &&
      (options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE ||
       dft::cuda_global_hybrid_df_admitted(functional));
  if (scaled_or_hybrid && backend == GENERATIVEQC_BACKEND_CUDA && !execution_plan.range_exchange &&
      !cuda_matched_global_hybrid && !cuda_nonlocal)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "CUDA scaled/global-hybrid KS composition is not qualified");
  if (execution_plan.nonlocal_correlation && !semilocal_metadata.native_nonlocal_correlation &&
      !dft::generated::host_range_point(execution_plan.functional) &&
      !(r2scan_rvv10 && cuda_nonlocal) &&
      !(r2scan_rvv10_electronic && backend == GENERATIVEQC_BACKEND_CPU_REFERENCE))
    throw MethodError(
        GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
        "self-consistent nonlocal correlation has no lowerer for this semilocal graph");
  if (execution_plan.nonlocal_correlation && backend != GENERATIVEQC_BACKEND_CPU_REFERENCE &&
      !cuda_nonlocal)
    throw MethodError(
        GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
        "CUDA self-consistent nonlocal correlation lacks a qualified family capability");
  if (execution_plan.range_exchange && !semilocal_metadata.native_range_exchange)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "native KS range exchange has no lowerer for this semilocal graph");
  if (options.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE) {
    // AUTO DF has a separate pure-J proposal capability. The fitted provider
    // stays strict; actual grid/shape admission and final FP64 closure belong
    // to CudaKsPlan, which alone chooses the executed XC schedule.
    const bool local_rks = backend == GENERATIVEQC_BACKEND_CUDA &&
                           execution_plan.spin_channels == 1 && !execution_plan.range_exchange &&
                           !execution_plan.nonlocal_correlation && !scaled_or_hybrid;
    const bool pbe = functional == dft::semilocal_family_code(dft::SemilocalFamily::Pbe);
    const bool fitted_rsh_rks =
        backend == GENERATIVEQC_BACKEND_CUDA && fock.spin == scf::FockSpin::Restricted &&
        execution_plan.range_exchange && !execution_plan.nonlocal_correlation &&
        options.semilocal_exchange_scale == 1.0 && options.semilocal_correlation_scale == 1.0 &&
        (!ks_input || ks_input->xc_execution_schedule == GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED);
    const bool ordinary_auto =
        (local_rks && pbe && options.application_precision_budget[0] == 0.0 &&
         (!ks_input ||
          ks_input->xc_execution_schedule == GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED)) ||
        (fitted_rsh_rks && options.application_precision_budget[0] == 0.0);
    const bool df_xc_budget = dft::admit_application_df_xc_budget(
        options.application_precision_budget,
        (local_rks &&
         (pbe || functional == dft::semilocal_family_code(dft::SemilocalFamily::R2scan))) ||
            fitted_rsh_rks);
    if (options.precision_mode == GENERATIVEQC_PRECISION_AUTO && !df_xc_budget && !ordinary_auto)
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "DFT density fitting requires FP64 execution");
    fock.coulomb.approximation = scf::FockApproximation::DensityFitted;
    if (fock.exchange.present) fock.exchange.approximation = scf::FockApproximation::DensityFitted;
  }
  if (cosx_v1) {
    if (options.preliminary_guess)
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "COSX-v1 supports only the native Hcore cold guess");
    const bool host_xc_available =
        dft::cosx_ks_family_admitted(execution_plan.semilocal_family) ||
        (execution_plan.automatic_program != nullptr && !execution_plan.user_point);
    if (backend != GENERATIVEQC_BACKEND_CUDA || precision_mode != GENERATIVEQC_PRECISION_FP64 ||
        mode != GENERATIVEQC_DENSITY_FITTING_CUDA || !descriptor.density_fitting_auxiliary_basis ||
        !host_xc_available || execution_plan.generated_split_hybrid ||
        execution_plan.range_exchange || execution_plan.nonlocal_correlation ||
        execution_plan.d4_correction || !cuda_matched_global_hybrid ||
        !dft::cosx_ks_functional_admitted(functional) || options.screening_tolerance != 1e-12 ||
        options.density_fitting_relative_threshold != 1e-10 ||
        options.application_precision_budget != std::array<double, 3>{})
      throw MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "COSX-v1 requires a qualified full-range global hybrid with host XC, "
          "FP64 CUDA, explicit CUDA RI-J and default screening and metric thresholds");
    // Reserve first derivatives with the value owner; energy and force replay
    // must never select separate exchange grids or fitted Coulomb models.
    fock.derivative_order = 1;
    fock.exchange.approximation = scf::FockApproximation::SeminumericalCosx;
    fock.exchange.cosx = dft::public_cosx_v1_spec();
    execution_plan.cosx_v1 = true;
  }
  options.resolved_fock_build = scf::resolve_fock_build(
      fock, backend == GENERATIVEQC_BACKEND_CUDA ? scf::FockBackend::Cuda : scf::FockBackend::Cpu,
      options.screening_tolerance, options.density_fitting_relative_threshold);
  const bool generic_incremental_direct_jk =
      incremental_direct_jk_benchmark_requested("GENERATIVEQC_KS_INCREMENTAL_DIRECT_JK");
  const bool legacy_pbe0_incremental_direct_jk =
      incremental_direct_jk_benchmark_requested("GENERATIVEQC_PBE0_INCREMENTAL_DIRECT_JK");
  if (generic_incremental_direct_jk || legacy_pbe0_incremental_direct_jk) {
    const bool strict_exact_cuda_ks =
        backend == GENERATIVEQC_BACKEND_CUDA &&
        options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE &&
        options.precision_mode == GENERATIVEQC_PRECISION_FP64 &&
        scf::direct_jk_incremental_exact_eligible(*options.resolved_fock_build);
    if (!strict_exact_cuda_ks)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "KS incremental Direct-J/K benchmark mode requires strict-FP64 "
                        "exact-direct CUDA KS");
    if (legacy_pbe0_incremental_direct_jk) {
      const bool strict_exact_pbe0_rks =
          cuda_matched_global_hybrid && fock.spin == scf::FockSpin::Restricted &&
          execution_plan.semilocal_family == dft::SemilocalFamily::Pbe;
      if (!strict_exact_pbe0_rks)
        throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                          "legacy PBE0 incremental Direct-J/K selector requires CUDA RKS PBE0");
    }
    options.incremental_direct_jk = true;
    auto interval = incremental_direct_jk_benchmark_rebuild_interval(
        "GENERATIVEQC_KS_INCREMENTAL_DIRECT_JK_REBUILD_INTERVAL");
    if (!interval)
      interval = incremental_direct_jk_benchmark_rebuild_interval(
          "GENERATIVEQC_PBE0_INCREMENTAL_DIRECT_JK_REBUILD_INTERVAL");
    if (interval) options.incremental_direct_jk_rebuild_interval = *interval;
    auto threshold = incremental_direct_jk_benchmark_density_rms_threshold(
        "GENERATIVEQC_KS_INCREMENTAL_DIRECT_JK_DENSITY_RMS_THRESHOLD");
    if (!threshold)
      threshold = incremental_direct_jk_benchmark_density_rms_threshold(
          "GENERATIVEQC_PBE0_INCREMENTAL_DIRECT_JK_DENSITY_RMS_THRESHOLD");
    if (threshold) options.incremental_direct_jk_density_rms_threshold = *threshold;
  }
  // Preparation bounds automatic Direct storage and the eligible operators.
  // Each solve selects the active controller from its own seed provenance.
  // Explicit 0/off disables auto; 1/on keeps the native experimental checks.
  if (!std::getenv("GENERATIVEQC_KS_INCREMENTAL_DIRECT_JK") &&
      !std::getenv("GENERATIVEQC_PBE0_INCREMENTAL_DIRECT_JK")) {
    const bool pure_coulomb =
        !fock.exchange.present &&
        (functional == dft::semilocal_family_code(dft::SemilocalFamily::Pbe) ||
         functional == dft::semilocal_family_code(dft::SemilocalFamily::R2scan));
    options.incremental_direct_jk_auto =
        backend == GENERATIVEQC_BACKEND_CUDA &&
        ((cuda_matched_global_hybrid && fock.exchange.present) || pure_coulomb) &&
        fock.spin == scf::FockSpin::Restricted &&
        options.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE &&
        options.precision_mode == GENERATIVEQC_PRECISION_FP64 && !execution_plan.range_exchange &&
        !execution_plan.nonlocal_correlation && (pure_coulomb || !execution_plan.d4_correction) &&
        options.energy_tolerance == 1e-9 && options.density_tolerance == 1e-5 &&
        options.screening_tolerance == 1e-12 &&
        scf::direct_jk_incremental_exact_eligible(*options.resolved_fock_build);
  }
  const bool wb97mv = execution_plan.semilocal_family == dft::SemilocalFamily::Wb97mv;
  const bool gqc_rxn3c = execution_plan.semilocal_family == dft::SemilocalFamily::GqcRxn3c;
  const bool range_pbe =
      backend == GENERATIVEQC_BACKEND_CUDA && ks_is_range_pbe(execution_plan, options);
  const bool cuda_wb97x_rks =
      backend == GENERATIVEQC_BACKEND_CUDA && ks_is_wb97x_rks(execution_plan);
  // Host-range CUDA recipes (e.g. WB97X UKS, CAM-B3LYP, WB97X-D/V, WB97) share
  // the same independent CUDA DF full-range + erf-LR Fock providers as WB97M-V.
  const bool cuda_host_range =
      backend == GENERATIVEQC_BACKEND_CUDA && execution_plan.range_exchange &&
      dft::generated::host_range_point(execution_plan.functional) != nullptr;
  if (cuda_wb97x_rks && mode != GENERATIVEQC_DENSITY_FITTING_NONE) {
    if (mode != GENERATIVEQC_DENSITY_FITTING_CUDA)
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "CUDA WB97X RKS requires explicit CUDA density fitting");
    // The public fitted recipe first prepares both fits. An initial erf
    // response refusal may select the exact LR operator for every property.
    execution_plan.density_fitted_range_exchange = true;
    execution_plan.automatic_density_fitted_range_exchange = true;
  } else if (wb97mv || gqc_rxn3c || range_pbe || cuda_host_range) {
    if (wb97mv && (!execution_plan.range_exchange || !execution_plan.nonlocal_correlation))
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "WB97M-V requires complete B97M + SR/LR + VV10 primitives");
    if (gqc_rxn3c && (!execution_plan.range_exchange || execution_plan.nonlocal_correlation))
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "GQC-Rxn-3c requires complete B97M-RSH without VV10 nonlocal correlation");
    const auto range_policy = ks_range_exchange_policy(
        fock.coulomb.approximation == scf::FockApproximation::DensityFitted,
        (wb97mv || gqc_rxn3c || cuda_host_range) ? KsRangeExchangePolicy::Automatic
                                                 : KsRangeExchangePolicy::Exact);
    // Select the Hamiltonian before the first energy, independently of the
    // requested property. Existing range-PBE calculations default to exact LR;
    // WB97M-V, GQC-Rxn-3c, and CUDA host-range recipes default to automatic
    // complete RI-J/K when density fitting is active.
    execution_plan.automatic_density_fitted_range_exchange =
        range_policy == KsRangeExchangePolicy::Automatic;
    execution_plan.density_fitted_range_exchange = range_policy != KsRangeExchangePolicy::Exact;
    if (wb97mv || gqc_rxn3c) {
      const auto correction_backend =
          backend == GENERATIVEQC_BACKEND_CUDA ? scf::FockBackend::Cuda : scf::FockBackend::Cpu;
      const auto correction = scf::resolve_fock_build(
          scf::make_rsh_correction_fock_spec(
              fock.spin, execution_plan.short_range_exchange, execution_plan.long_range_exchange,
              execution_plan.range_omega,
              execution_plan.density_fitted_range_exchange ? scf::FockApproximation::DensityFitted
                                                           : scf::FockApproximation::Exact),
          correction_backend, options.screening_tolerance,
          options.density_fitting_relative_threshold);
      if (wb97mv) {
        scf::require_wb97mv_composition(*options.resolved_fock_build, correction,
                                        execution_plan.nonlocal_parameters);
      } else {
        scf::require_gqc_rxn3c_composition(*options.resolved_fock_build, correction);
      }
    }
  } else if (execution_plan.range_exchange) {
    // Validate GENERATIVEQC_DF_RANGE_EXCHANGE on every range-separated path so
    // an explicit `df` request fails explicitly rather than silently running
    // exact LR exchange when DF LR is unsupported for this method/backend.
    const auto range_policy = ks_range_exchange_policy(
        fock.coulomb.approximation == scf::FockApproximation::DensityFitted,
        KsRangeExchangePolicy::Exact);
    if (range_policy == KsRangeExchangePolicy::Fitted)
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "GENERATIVEQC_DF_RANGE_EXCHANGE=df is not supported for this "
                        "range-separated method and backend");
  }
  options.compute_forces = false;
  return options;
}

/** Copy every pointee before constructing scientific owners. The public entry
 * has already admitted a complete current descriptor. A null KS-options pointer
 * retains the existing default GridSpec and tile values; production callers pass
 * the compiler-resolved grid, not a second native production profile. */
dft::GridSpec ks_grid_options(const generativeqc_method_descriptor& descriptor,
                              scf::ScfOptions& options,
                              const NativeKsExecutionPlan& execution_plan) {
  dft::GridSpec grid = dft::default_grid_spec();
  if (!descriptor.ks_options) {
    options.automatic_xc_tile_points = true;
    return grid;
  }
  // Explicit legacy descriptors must not inherit the default's Bragg radii.
  if (descriptor.ks_options->grid_version != 4) grid = dft::GridSpec{};
  const auto& input = *descriptor.ks_options;
  if (input.struct_size < sizeof(generativeqc_ks_options) ||
      input.abi_version != GENERATIVEQC_ABI_VERSION)
    throw MethodError(GENERATIVEQC_STATUS_ABI_MISMATCH, "KS execution-plan ABI mismatch");
  if (!input.scf_domain ||
      std::string_view(input.scf_domain) != expected_scf_domain(execution_plan))
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "unsupported KS tail/spin domain policy");
  if (input.tile_points > static_cast<std::uint64_t>(INT_MAX))
    throw std::invalid_argument("invalid KS XC tile points");
  options.automatic_xc_tile_points = input.tile_points == 0;
  options.xc_tile_points = input.tile_points ? input.tile_points : 256;
  if (input.force_tile_points > static_cast<std::uint64_t>(INT_MAX))
    throw std::invalid_argument("invalid KS stationary force tile points");
  options.xc_force_tile_points = input.force_tile_points;
  switch (input.xc_execution_schedule) {
    case GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED:
      options.xc_execution_schedule = scf::ScfOptions::XcExecutionSchedule::DeviceFused;
      break;
    case GENERATIVEQC_XC_EXECUTION_HOST_UNFUSED:
      options.xc_execution_schedule = scf::ScfOptions::XcExecutionSchedule::HostUnfused;
      break;
    default:
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "unknown KS XC execution schedule");
  }
  grid.version = input.grid_version;
  grid.radial_points = input.radial_points;
  grid.angular_polar = input.angular_polar;
  grid.angular_azimuth = input.angular_azimuth;
  grid.partition_iterations = input.partition_iterations;
  grid.coincident_tolerance = input.coincident_tolerance;
  if ((input.element_radii == nullptr) != (input.element_radius_count == 0) ||
      (input.element_radii && input.element_radius_count != grid.element_radii.size()))
    throw std::invalid_argument("KS element radii require 119 entries or NULL/zero");
  if (input.element_radii) {
    for (std::size_t z = 1; z < grid.element_radii.size(); ++z) {
      const double radius = input.element_radii[z];
      if (!std::isfinite(radius) || (grid.version == 1 ? radius <= 0.0 : radius < 0.0))
        throw std::invalid_argument("invalid KS element radius");
      grid.element_radii[z] = grid.version == 1 && radius == 1.0 ? 0.0 : radius;
    }
  }
  dft::validate_grid_spec(grid);
  if (input.struct_size >= sizeof(generativeqc_ks_nonlocal_grid_options)) {
    const auto& extension = *reinterpret_cast<const generativeqc_ks_nonlocal_grid_options*>(&input);
    if (input.struct_size == sizeof(generativeqc_ks_cpu_ao_cache_options) && !extension.grid &&
        extension.version == 0 && extension.reserved == 0)
      return grid;
    if (extension.version != 1 || extension.reserved != 0 || !extension.grid ||
        extension.grid->struct_size != sizeof(generativeqc_ks_options))
      throw MethodError(GENERATIVEQC_STATUS_ABI_MISMATCH, "invalid nonlocal grid extension");
    if (!execution_plan.nonlocal_correlation)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "a nonlocal grid requires a nonlocal correlation term");
    auto nonlocal_descriptor = descriptor;
    nonlocal_descriptor.ks_options = extension.grid;
    auto nonlocal_options = options;
    const auto nonlocal_grid =
        ks_grid_options(nonlocal_descriptor, nonlocal_options, execution_plan);
    if (nonlocal_grid != grid) options.nonlocal_grid_spec = nonlocal_grid;
  }
  return grid;
}

void validate_ks_spin_state(const NativeKsExecutionPlan& execution_plan, const core::System& system,
                            generativeqc_backend backend) {
  if (!ks_is_unrestricted(execution_plan)) {
    if (system.electron_count <= 0 || system.electron_count % 2 || system.multiplicity != 1)
      throw std::invalid_argument(
          "RKS requires a positive even electron count and spin multiplicity 1");
    return;
  }
  const int spin_excess = static_cast<int>(system.multiplicity) - 1;
  if (system.electron_count <= 0 || spin_excess < 0 || spin_excess > system.electron_count ||
      (system.electron_count - spin_excess) % 2 != 0)
    throw std::invalid_argument(
        "UKS requires electron count and multiplicity to define integer "
        "nonnegative spin occupations");
  // Automatic providers export interior derivatives at projected Libxc work
  // inputs. At an empty spin these are not derivatives of the original-density
  // weighted energy under a physical spin birth. Preserve that point contract,
  // but don't advertise complete CUDA KS at that boundary. User programs
  // differentiate the unprojected spin features, including the empty spin.
  if (backend == GENERATIVEQC_BACKEND_CUDA && execution_plan.automatic_program &&
      !execution_plan.user_point && system.electron_count == spin_excess)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "automatic CUDA KS has no empty-spin physical-birth derivative "
                      "qualification; both spin occupations must be nonzero");
}

generativeqc_status validate_dft_system(generativeqc_method, const core::System& system,
                                        std::string& detail) {
  if (system.shells.empty()) {
    detail = "DFT requires an explicit Gaussian orbital basis";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (system.periodic.enabled && system.periodic.is_smeared() && system.multiplicity == 1u &&
      system.electron_count > 0) {
    return GENERATIVEQC_STATUS_SUCCESS;
  }
  const int spin_excess = static_cast<int>(system.multiplicity) - 1;
  if (system.electron_count > 0 && spin_excess >= 0 && spin_excess <= system.electron_count &&
      (system.electron_count - spin_excess) % 2 == 0)
    return GENERATIVEQC_STATUS_SUCCESS;
  detail =
      "DFT requires electron count and multiplicity to define integer nonnegative spin occupations";
  return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
}

}  // namespace generativeqc::methods::detail
