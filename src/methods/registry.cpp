#include <algorithm>
#include <array>
#include <string>
#include <utility>

#include "dft/application_precision.hpp"
#include "methods/application_precision.hpp"
#include "methods/df_rccsdt_method.hpp"
#include "methods/dft_admission.hpp"
#include "methods/dft_method.hpp"
#include "methods/generated_method_manifest.hpp"
#include "methods/hf_method.hpp"
#include "methods/method.hpp"
#include "methods/mp2_method.hpp"
#include "methods/provider_initialization_intent.hpp"
#include "methods/rccsd_method.hpp"
#include "methods/rccsdt_method.hpp"
#include "methods/uccsd_method.hpp"
#include "methods/ump2_method.hpp"
#include "methods/xtb_method.hpp"
#include "runtime/provider_registry.hpp"
#include "scf/initial_guess/automatic_policy.hpp"

namespace generativeqc::methods {
namespace {

using ValidateSystem = generativeqc_status (*)(generativeqc_method, const core::System&,
                                               std::string&);
using PrepareCalculation = std::unique_ptr<PreparedCalculation> (*)(
    const Capabilities&, core::ContextState&, const core::System&,
    const generativeqc_method_descriptor&, const core::System*);
using PrepareBatch = std::unique_ptr<PreparedBatch> (*)(const Capabilities&, core::ContextState&,
                                                        std::vector<core::System>,
                                                        const generativeqc_method_descriptor&,
                                                        generativeqc_batch_flags,
                                                        const core::System*);

using MethodProviderRegistration = runtime::ProviderDescriptor<Capabilities>;

struct MethodDefinition {
  MethodProviderRegistration provider;
  ValidateSystem validate_system{};
  PrepareCalculation prepare_calculation{};
  PrepareBatch prepare_batch{};
};

constexpr MethodDefinition register_method(const generated::MethodManifestEntry& manifest) {
  ValidateSystem validate = nullptr;
  PrepareCalculation prepare = nullptr;
  PrepareBatch batch = nullptr;
  switch (manifest.provider) {
    case generated::PublicProvider::Hf:
      validate = detail::validate_hf_system;
      prepare = detail::prepare_hf_calculation;
      batch = detail::prepare_hf_batch;
      break;
    case generated::PublicProvider::Mp2:
      validate = detail::validate_mp2_system;
      prepare = detail::prepare_mp2_calculation;
      batch = detail::prepare_mp2_batch;
      break;
    case generated::PublicProvider::Ump2:
      validate = detail::validate_ump2_system;
      prepare = detail::prepare_ump2_calculation;
      batch = detail::prepare_ump2_batch;
      break;
    case generated::PublicProvider::Rccsd:
      validate = detail::validate_rccsd_system;
      prepare = detail::prepare_rccsd_calculation;
      batch = detail::prepare_rccsd_batch;
      break;
    case generated::PublicProvider::Rccsdt:
      validate = detail::validate_rccsdt_system;
      prepare = detail::prepare_rccsdt_calculation;
      batch = detail::prepare_rccsdt_batch;
      break;
    case generated::PublicProvider::Uccsd:
      validate = detail::validate_uccsd_system;
      prepare = detail::prepare_uccsd_calculation;
      batch = nullptr;
      break;
    case generated::PublicProvider::DfRccsdt:
      validate = detail::validate_df_rccsdt_system;
      prepare = detail::prepare_df_rccsdt_calculation;
      batch = nullptr;
      break;
    case generated::PublicProvider::Dft:
      validate = detail::validate_dft_system;
      prepare = detail::prepare_dft_calculation;
      batch = detail::prepare_dft_batch;
      break;
    case generated::PublicProvider::Xtb:
      validate = detail::validate_xtb_system;
      prepare = detail::prepare_xtb_calculation;
      batch = detail::prepare_xtb_batch;
      break;
    case generated::PublicProvider::Reserved:
      break;
  }

  const bool executable = validate != nullptr && prepare != nullptr;
  const bool supports_batch = executable && batch != nullptr;
  if (manifest.supports_batch != supports_batch)
    throw "public method manifest batch capability disagrees with native provider";
  if ((manifest.properties != 0) != executable)
    throw "public method manifest properties disagree with native provider";
  const auto availability = executable ? runtime::ProviderAvailability::Executable
                                       : runtime::ProviderAvailability::Reserved;
  const auto registered_properties =
      executable ? manifest.properties : generativeqc_property_flags{};
  return {{{"methods", manifest.name, 1, runtime::ProviderBackend::Any},
           {manifest.method, manifest.family, registered_properties, executable, supports_batch},
           availability,
           runtime::ProviderFallback::None,
           runtime::ProviderRequirement::PreparedState,
           manifest.unavailable_reason,
           "manifests/public_methods.json"},
          validate,
          prepare,
          batch};
}

constexpr auto build_methods() {
  std::array<MethodDefinition, generated::kMethodManifest.size()> result{};
  for (std::size_t i = 0; i < generated::kMethodManifest.size(); ++i)
    result[i] = register_method(generated::kMethodManifest[i]);
  return result;
}

constexpr auto kMethods = build_methods();

const MethodDefinition* find_definition(generativeqc_method method) noexcept {
  const auto found = std::find_if(
      kMethods.begin(), kMethods.end(),
      [method](const MethodDefinition& item) { return item.provider.domain.method == method; });
  return found == kMethods.end() ? nullptr : &*found;
}

const MethodDefinition& require_available(generativeqc_method method) {
  const MethodDefinition* definition = find_definition(method);
  if (definition == nullptr) {
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "unknown method identifier");
  }
  if (!runtime::provider_executable(definition->provider)) {
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      runtime::provider_diagnostic(definition->provider, "method preparation"));
  }
  if (definition->validate_system == nullptr || definition->prepare_calculation == nullptr) {
    throw MethodError(GENERATIVEQC_STATUS_INTERNAL_ERROR,
                      "available method has an incomplete registry definition");
  }
  return *definition;
}

void validate_system(const MethodDefinition& definition, const core::System& system) {
  if (system.periodic.enabled &&
      definition.provider.domain.method != GENERATIVEQC_METHOD_GFN2_XTB &&
      definition.provider.domain.method != GENERATIVEQC_METHOD_PBE_RKS &&
      definition.provider.domain.method != GENERATIVEQC_METHOD_R2SCAN_RKS &&
      definition.provider.domain.method != GENERATIVEQC_METHOD_PBE_UKS &&
      definition.provider.domain.method != GENERATIVEQC_METHOD_R2SCAN_UKS) {
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "periodic boundary conditions are not yet admitted for this method");
  }
  if (system.external_electrostatics.active()) {
    if (system.periodic.enabled) {
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        "external electrostatics is not supported on periodic PBC systems");
    }
    const auto family = definition.provider.domain.family;
    if (family != GENERATIVEQC_METHOD_FAMILY_HARTREE_FOCK &&
        family != GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL) {
      throw MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "external electrostatics is currently supported only for HF and DFT methods");
    }
  }
  std::string detail;
  const generativeqc_status status =
      definition.validate_system(definition.provider.domain.method, system, detail);
  if (status != GENERATIVEQC_STATUS_SUCCESS) {
    throw MethodError(status, detail.empty() ? "method rejected the system" : detail);
  }
}

void validate_preliminary_system(const generativeqc_method_descriptor& descriptor,
                                 const core::System& system) {
  if (!descriptor.initial_guess) return;
  // Periodic solvers always build their own periodic H_core(k) initial guess
  // rather than molecular preliminary density seeds.
  if (system.periodic.enabled) return;
  // Automatic domain misses belong to each prepared item, not shared batch admission.
  if (descriptor.initial_guess->kind == GENERATIVEQC_INITIAL_GUESS_AUTO_CPU ||
      descriptor.initial_guess->kind == GENERATIVEQC_INITIAL_GUESS_AUTO_HUCKEL_CPU)
    return;
  if (system.multiplicity != 1 || system.electron_count <= 0 || system.electron_count % 2 ||
      !system.ecp_terms.empty() ||
      std::any_of(system.atoms.begin(), system.atoms.end(),
                  [](const auto& atom) { return atom.ecp_core != 0; }))
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "initial-density preparation requires an all-electron restricted singlet");
  if ((descriptor.initial_guess->kind == GENERATIVEQC_INITIAL_GUESS_MINAO ||
       descriptor.initial_guess->kind == GENERATIVEQC_INITIAL_GUESS_HUCKEL) &&
      std::any_of(system.atoms.begin(), system.atoms.end(), [](const auto& atom) {
        return !scf::initial_guess::automatic_minao_element_eligible(atom.atomic_number);
      }))
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "MINAO/Huckel initial guess is currently qualified for H-Ar");
}

void validate_option_family(const MethodDefinition& definition,
                            const generativeqc_method_descriptor& descriptor,
                            generativeqc_backend backend) {
  const auto budget = detail::application_precision_budget(descriptor);
  const auto preconvergence = detail::correlation_preconvergence(descriptor);
  if (preconvergence != core::DfPreconvergence::Legacy &&
      (descriptor.method != GENERATIVEQC_METHOD_DF_RCCSD_T || backend != GENERATIVEQC_BACKEND_CUDA))
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "explicit correlated preconvergence requires CUDA DF-CCSD(T)");
  const auto family = definition.provider.domain.family;
  const bool correlated_convergence = descriptor.method == GENERATIVEQC_METHOD_MP2 ||
                                      descriptor.method == GENERATIVEQC_METHOD_RCCSD ||
                                      descriptor.method == GENERATIVEQC_METHOD_RCCSD_T ||
                                      descriptor.method == GENERATIVEQC_METHOD_DF_RCCSD_T;
  if (correlated_convergence && budget[0] > 0 && descriptor.method == GENERATIVEQC_METHOD_MP2 &&
      descriptor.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE &&
      descriptor.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_CORRELATION_CUDA &&
      descriptor.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_FULL_CUDA)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "correlated convergence budgets exclude legacy RI-MP2");
  if (!correlated_convergence &&
      ((budget[0] > 0.0 && backend != GENERATIVEQC_BACKEND_CUDA) ||
       (descriptor.struct_size > sizeof(generativeqc_method_descriptor) &&
        family != GENERATIVEQC_METHOD_FAMILY_HARTREE_FOCK &&
        family != GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL)))
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "application precision transport requires CUDA HF/KS");
  if (descriptor.initial_guess) {
    const bool automatic =
        descriptor.initial_guess->kind == GENERATIVEQC_INITIAL_GUESS_AUTO_CPU ||
        descriptor.initial_guess->kind == GENERATIVEQC_INITIAL_GUESS_AUTO_HUCKEL_CPU;
    const bool minao = descriptor.initial_guess->kind == GENERATIVEQC_INITIAL_GUESS_MINAO;
    const bool huckel = descriptor.initial_guess->kind == GENERATIVEQC_INITIAL_GUESS_HUCKEL;
    const bool strict_application_seed =
        (family == GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL ||
         family == GENERATIVEQC_METHOD_FAMILY_HARTREE_FOCK) &&
        backend == GENERATIVEQC_BACKEND_CUDA &&
        descriptor.precision_mode == GENERATIVEQC_PRECISION_AUTO &&
        (budget[0] > 0.0 || dft::application_precision_requested(descriptor.ks_options) ||
         (huckel && family == GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL &&
          descriptor.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE));
    const auto seed_precision =
        strict_application_seed ? GENERATIVEQC_PRECISION_FP64 : descriptor.precision_mode;
    const bool admitted =
        automatic ? backend == GENERATIVEQC_BACKEND_CPU_REFERENCE &&
                        (family == GENERATIVEQC_METHOD_FAMILY_HARTREE_FOCK ||
                         family == GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL)
        : huckel  ? scf::initial_guess::automatic_huckel_model_eligible(
                        descriptor.method, family, backend, seed_precision,
                        descriptor.density_fitting_mode, true, false)
        : minao   ? scf::initial_guess::automatic_minao_model_eligible(
                        descriptor.method, family, backend, seed_precision,
                        descriptor.density_fitting_mode, true, false)
                  : (family == GENERATIVEQC_METHOD_FAMILY_HARTREE_FOCK ||
                     family == GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL) &&
                        backend == GENERATIVEQC_BACKEND_CPU_REFERENCE &&
                        descriptor.precision_mode == GENERATIVEQC_PRECISION_FP64 &&
                        descriptor.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE &&
                        (family != GENERATIVEQC_METHOD_FAMILY_HARTREE_FOCK ||
                         descriptor.method == GENERATIVEQC_METHOD_RHF);
    if (!admitted)
      throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                        automatic ? "automatic per-system initial guess requires CPU HF/KS"
                        : huckel  ? "Huckel requires FP64 restricted CPU/CUDA HF/KS"
                        : minao   ? "MINAO requires FP64 exact restricted CPU HF/KS or CUDA KS"
                                  : "preliminary SCF requires CPU FP64 exact restricted HF/KS");
  }
  if (detail::correlation_auxiliary_handle(descriptor)) {
    if (descriptor.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_NONE)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "correlation_auxiliary_basis requires density fitting");
    if (descriptor.method == GENERATIVEQC_METHOD_DF_RCCSD_T) {
      if (descriptor.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_FULL_CUDA)
        throw MethodError(
            GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "separate correlation_auxiliary_basis requires a density-fitted HF reference "
            "(full_cuda)");
    } else if (descriptor.method == GENERATIVEQC_METHOD_MP2) {
      if (descriptor.density_fitting_mode == GENERATIVEQC_DENSITY_FITTING_CORRELATION_CUDA)
        throw MethodError(
            GENERATIVEQC_STATUS_INVALID_ARGUMENT,
            "separate correlation_auxiliary_basis requires a density-fitted HF reference");
    } else if (descriptor.method == GENERATIVEQC_METHOD_UMP2 ||
               descriptor.method == GENERATIVEQC_METHOD_UCCSD ||
               descriptor.method == GENERATIVEQC_METHOD_UCCSD_T) {
      throw MethodError(
          GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
          "separate correlation_auxiliary_basis is not yet implemented for unrestricted methods");
    } else {
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "correlation_auxiliary_basis requires a density-fitted correlated method");
    }
  }
  if (descriptor.ks_options &&
      definition.provider.domain.family != GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "KS options require the DFT method family");
  if (definition.provider.domain.family == GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL) {
    std::string detail;
    const auto status = detail::validate_split_hybrid_descriptor(descriptor, backend, detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) throw MethodError(status, detail);
  }
}

}  // namespace

const Capabilities* find_capabilities(generativeqc_method method) noexcept {
  const MethodDefinition* definition = find_definition(method);
  return definition == nullptr ? nullptr : &definition->provider.domain;
}

std::unique_ptr<PreparedCalculation> prepare_calculation(
    core::ContextState& context, const core::System& system,
    const generativeqc_method_descriptor& descriptor, const core::System* auxiliary_basis,
    const named_ks::Dispersion* dispersion, std::uint64_t dispersion_bytes,
    std::uint64_t cpu_packed_eri_bytes, std::uint64_t cpu_shell_eri_cache_bytes,
    const core::System* correlation_auxiliary_basis, const named_ks::Pt2Correlation* pt2) {
  const MethodDefinition& definition = require_available(descriptor.method);
  validate_option_family(definition, descriptor, context.requested_backend);
  if (detail::correlation_auxiliary_handle(descriptor) != nullptr &&
      correlation_auxiliary_basis == nullptr)
    throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                      "correlation auxiliary basis must be resolved at the API boundary");
  validate_system(definition, system);
  validate_preliminary_system(descriptor, system);
  if (dispersion || pt2 || cpu_packed_eri_bytes || cpu_shell_eri_cache_bytes) {
    if (definition.provider.domain.family != GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "named KS resources require a DFT carrier");
    return detail::prepare_composed_dft_calculation(
        definition.provider.domain, context, system, descriptor, auxiliary_basis, dispersion,
        dispersion_bytes, cpu_packed_eri_bytes, cpu_shell_eri_cache_bytes, pt2);
  }
  if (descriptor.method == GENERATIVEQC_METHOD_DF_RCCSD_T)
    return detail::prepare_df_rccsdt_calculation_with_correlation_auxiliary(
        definition.provider.domain, context, system, descriptor, auxiliary_basis,
        correlation_auxiliary_basis);
  if (descriptor.method == GENERATIVEQC_METHOD_MP2)
    return detail::prepare_mp2_calculation_with_correlation_auxiliary(
        definition.provider.domain, context, system, descriptor, auxiliary_basis,
        correlation_auxiliary_basis);
  return definition.prepare_calculation(definition.provider.domain, context, system, descriptor,
                                        auxiliary_basis);
}

void prepare_calculation_with_provider_initialization_intent_into(
    core::ContextState& context, const core::System& system,
    const generativeqc_method_descriptor& descriptor, const core::System* auxiliary_basis,
    scf::ProviderInitializationIntent intent, std::unique_ptr<PreparedCalculation>& destination) {
  require_provider_initialization_intent_scope(context, system, descriptor);
  const MethodDefinition& definition = require_available(descriptor.method);
  validate_option_family(definition, descriptor, context.requested_backend);
  validate_system(definition, system);
  validate_preliminary_system(descriptor, system);
  if (descriptor.method == GENERATIVEQC_METHOD_MP2) {
    detail::prepare_mp2_calculation_with_provider_initialization_intent_into(
        definition.provider.domain, context, system, descriptor, auxiliary_basis, intent,
        destination);
  } else {
    detail::prepare_rccsd_calculation_with_provider_initialization_intent_into(
        definition.provider.domain, context, system, descriptor, auxiliary_basis, intent,
        destination);
  }
}

std::unique_ptr<PreparedBatch> prepare_batch(
    core::ContextState& context, std::vector<core::System> systems,
    const generativeqc_method_descriptor& descriptor, generativeqc_batch_flags flags,
    const core::System* auxiliary_basis, const named_ks::Dispersion* dispersion,
    std::uint64_t dispersion_bytes, std::uint64_t cpu_packed_eri_bytes,
    const scf::RksColdFockDamping* cold_damping, std::uint64_t cpu_shell_eri_cache_bytes,
    std::shared_ptr<const dft::SemilocalPointProgram> user_point,
    const named_ks::Pt2Correlation* pt2) {
  const MethodDefinition& definition = require_available(descriptor.method);
  validate_option_family(definition, descriptor, context.requested_backend);
  if (detail::correlation_auxiliary_handle(descriptor) != nullptr)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "prepared batches do not support separate correlation auxiliary bases");
  if (!definition.provider.domain.supports_batch || definition.prepare_batch == nullptr) {
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "requested method does not support prepared batches");
  }
  for (const core::System& system : systems) {
    validate_system(definition, system);
    validate_preliminary_system(descriptor, system);
  }
  if (cold_damping && !dispersion)
    throw MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                      "cold Fock damping requires the composed B3LYP-D3(BJ) RKS program");
  if (dispersion || pt2 || cpu_packed_eri_bytes || cpu_shell_eri_cache_bytes || user_point) {
    if (definition.provider.domain.family != GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL)
      throw MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                        "named KS resources require a DFT carrier");
    return detail::prepare_composed_dft_batch(
        definition.provider.domain, context, std::move(systems), descriptor, flags, auxiliary_basis,
        dispersion, dispersion_bytes, cpu_packed_eri_bytes, cold_damping, cpu_shell_eri_cache_bytes,
        std::move(user_point), pt2);
  }
  return definition.prepare_batch(definition.provider.domain, context, std::move(systems),
                                  descriptor, flags, auxiliary_basis);
}

}  // namespace generativeqc::methods
