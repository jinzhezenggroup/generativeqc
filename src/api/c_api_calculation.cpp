#include <algorithm>
#include <memory>

#include "api/device_resources.hpp"
#include "api/error.hpp"
#include "api/handles.hpp"
#include "api/hf_cpu_host_budget.hpp"
#include "api/host_resources.hpp"
#include "api/initial_guess_diagnostic.hpp"
#include "api/ks_cpu_df_host_budget.hpp"
#include "api/ks_diagnostic.hpp"
#include "api/named_ks_inputs.hpp"
#include "api/native_method_inputs.hpp"
#include "api/precision.hpp"
#include "api/prepared_publication.hpp"
#include "api/provider_initialization_intent.hpp"
#include "api/provider_initialization_lifetime.hpp"
#include "generativeqc/electronic_properties.h"
#include "generativeqc/generativeqc.h"
#include "generativeqc/provider_initialization.h"
#include "methods/dft_method.hpp"
#include "methods/method.hpp"
#include "methods/provider_initialization_intent.hpp"
#include "molecule/basis_template.hpp"
#include "runtime/host_component_trace.hpp"
#include "scf/initial_guess/automatic_policy.hpp"

namespace generativeqc::api {
namespace {
generativeqc_status prepare_candidate(
    generativeqc_context* context, const generativeqc_system* system,
    const generativeqc_method_descriptor* descriptor, generativeqc_calculation** calculation,
    const std::optional<scf::ProviderInitializationIntent>& pending,
    const std::shared_ptr<runtime::DeviceResourceLedger>& resource_owner,
    const generativeqc_named_ks_descriptor* named = nullptr,
    const generativeqc_host_resources* hf_host_resources = nullptr) {
  generativeqc::runtime::host_trace::Region trace("calculation_prepare");
  if (context == nullptr || system == nullptr || descriptor == nullptr || calculation == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  *calculation = nullptr;
  if (!generativeqc::api::valid_descriptor(descriptor) ||
      !generativeqc::methods::detail::valid_method_descriptor_layout(*descriptor) ||
      (descriptor->initial_guess &&
       !generativeqc::api::valid_descriptor(descriptor->initial_guess))) {
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  std::lock_guard<std::recursive_mutex> context_lock(context->mutex);
  try {
    if (resource_owner) {
      if (context->state.executed_backend != generativeqc::core::kCudaBackend)
        return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
      if (context->state.device_id != resource_owner->device)
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    generativeqc::runtime::DeviceResourceScope resources(resource_owner);
    std::optional<generativeqc::api::NamedKsInputs> named_inputs;
    if (named) {
      named_inputs.emplace(*descriptor, named, context->state.executed_backend);
      descriptor = &named_inputs->method.base;
      generativeqc::methods::named_ks::validate_bound_basis(*named_inputs->program, system->data);
    }
    if (!generativeqc::api::valid_system_roles(*system, *descriptor,
                                               context->state.executed_backend)) {
      context->last_detail =
          "auxiliary handle role requires its matching method and density-fitting backend";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    generativeqc_property_flags admitted_properties{};
    std::unique_lock<std::mutex> host_workspace;
    std::shared_ptr<runtime::HostResourceLease> host_lease;
    if (named_inputs && named_inputs->selection.cpu_df_host_properties) {
      generativeqc::api::CpuKsHostAdmission admission(*named_inputs,
                                                      context->state.executed_backend);
      admission.append(system->data, generativeqc::api::native_auxiliary_basis(*descriptor));
      admitted_properties = admission.properties();
      host_workspace = admission.use_workspace();
      host_lease = admission.reserve();
    } else if (hf_host_resources) {
      generativeqc::api::CpuHfHostAdmission admission(context->state.executed_backend, *descriptor,
                                                      *hf_host_resources);
      admission.append(system->data, generativeqc::api::native_auxiliary_basis(*descriptor));
      host_workspace = admission.use_workspace();
      host_lease = admission.reserve();
    }
    auto candidate = std::make_unique<generativeqc_calculation>();
    candidate->context = context;
    candidate->resource_ledger = resource_owner;
    candidate->host_lease = std::move(host_lease);
    candidate->cpu_df_host_properties = admitted_properties;
    if (pending) {
      if (context->provider_initialization_calculation)
        throw std::runtime_error("context retains an explicit provider owner");
      candidate->pending_provider_initialization = true;
      context->provider_initialization_calculation = candidate.get();
      try {
        generativeqc::methods::prepare_calculation_with_provider_initialization_intent_into(
            context->state, system->data, *descriptor,
            generativeqc::api::native_auxiliary_basis(*descriptor), *pending, candidate->plan);
      } catch (...) {
        if (generativeqc::api::close_provider_initialization_current(candidate.get()) !=
            GENERATIVEQC_STATUS_SUCCESS) {
          context->provider_initialization_failed_candidate = true;
          (void)candidate.release();
        } else
          context->provider_initialization_calculation = nullptr;
        throw;
      }
    } else {
      candidate->plan = generativeqc::methods::prepare_calculation(
          context->state, system->data, *descriptor,
          generativeqc::api::native_auxiliary_basis(*descriptor),
          named_inputs && named_inputs->program->dispersion.kind
              ? &named_inputs->program->dispersion
              : nullptr,
          named_inputs ? named_inputs->selection.dispersion_maximum_bytes : 0,
          named_inputs ? named_inputs->selection.cpu_packed_eri_maximum_bytes : 0,
          named_inputs ? named_inputs->selection.cpu_shell_eri_cache_maximum_bytes : 0,
          generativeqc::api::native_correlation_auxiliary_basis(*descriptor),
          named_inputs && named_inputs->program->pt2.active() ? &named_inputs->program->pt2
                                                              : nullptr);
    }
    if (admitted_properties &&
        (candidate->plan->supported_properties() & admitted_properties) != admitted_properties)
      throw methods::MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                                 "prepared CPU DF KS owner lacks a budgeted property");
    *calculation = candidate.release();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}
}  // namespace

generativeqc_status prepare_calculation_with_provider_initialization_intent(
    generativeqc_context* context, const generativeqc_system* system,
    const generativeqc_method_descriptor* descriptor, scf::ProviderInitializationIntent pending,
    generativeqc_calculation** calculation) noexcept {
  return prepare_candidate(context, system, descriptor, calculation, pending, {});
}

std::uint32_t provider_initialization_intent_capabilities() noexcept {
  return 0;  // SDK registration and source-matched device acceptance remain held.
}
}  // namespace generativeqc::api

extern "C" {

uint32_t generativeqc_initial_guess_options_version(void) { return 1; }

uint32_t generativeqc_initial_guess_capabilities_v1(void) {
  return GENERATIVEQC_INITIAL_GUESS_CAPABILITY_HF | GENERATIVEQC_INITIAL_GUESS_CAPABILITY_LDA |
         GENERATIVEQC_INITIAL_GUESS_CAPABILITY_MINAO |
         GENERATIVEQC_INITIAL_GUESS_CAPABILITY_AUTO_CPU |
         GENERATIVEQC_INITIAL_GUESS_CAPABILITY_HUCKEL |
         GENERATIVEQC_INITIAL_GUESS_CAPABILITY_HUCKEL_CUDA_RHF |
         GENERATIVEQC_INITIAL_GUESS_CAPABILITY_HUCKEL_DF |
         GENERATIVEQC_INITIAL_GUESS_CAPABILITY_AUTO_HUCKEL_CPU;
}

generativeqc_status generativeqc_initial_guess_auto_kind_v1(
    const generativeqc_initial_guess_auto_policy* request, uint32_t* resolved_kind) {
  if (!request || !resolved_kind) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(request)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if ((request->backend != GENERATIVEQC_BACKEND_CPU_REFERENCE &&
       request->backend != GENERATIVEQC_BACKEND_CUDA) ||
      (request->precision_mode != GENERATIVEQC_PRECISION_FP64 &&
       request->precision_mode != GENERATIVEQC_PRECISION_AUTO) ||
      (request->density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE &&
       request->density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE &&
       request->density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_CUDA &&
       request->density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_AUTO &&
       request->density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_CORRELATION_CUDA &&
       request->density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_FULL_CUDA) ||
      request->restricted > 1 || request->has_ecp > 1 ||
      (request->atomic_numbers == nullptr) != (request->atom_count == 0))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto* capabilities = generativeqc::methods::find_capabilities(request->method);
  if (!capabilities) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  bool elements_eligible = true;
  for (size_t index = 0; index < request->atom_count; ++index) {
    const auto atomic_number = request->atomic_numbers[index];
    if (atomic_number < 1 || atomic_number > 118) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    elements_eligible =
        elements_eligible &&
        generativeqc::scf::initial_guess::automatic_minao_element_eligible(atomic_number);
  }
  const bool eligible = generativeqc::scf::initial_guess::automatic_minao_model_eligible(
      request->method, capabilities->family, request->backend, request->precision_mode,
      request->density_fitting_mode, request->restricted != 0, request->has_ecp != 0);
  *resolved_kind = eligible && elements_eligible ? GENERATIVEQC_INITIAL_GUESS_MINAO : 0;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_initial_guess_auto_system_kind_v1(
    const generativeqc_initial_guess_auto_policy* request, int64_t electron_count,
    uint32_t multiplicity, uint32_t* resolved_kind) {
  if (!request || !resolved_kind) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(request)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if (!request->atom_count || electron_count < 0 || !multiplicity)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  uint32_t kind = 0;
  const auto status = generativeqc_initial_guess_auto_kind_v1(request, &kind);
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  *resolved_kind = generativeqc::scf::initial_guess::automatic_minao_population_eligible(
                       electron_count, multiplicity)
                       ? kind
                       : 0;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_initial_guess_auto_kind_v2(
    const generativeqc_initial_guess_auto_policy* request, uint32_t* resolved_kind) {
  if (!resolved_kind) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  uint32_t compatibility_kind = 0;
  const auto status = generativeqc_initial_guess_auto_kind_v1(request, &compatibility_kind);
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  const auto* capabilities = generativeqc::methods::find_capabilities(request->method);
  bool elements_eligible = true;
  for (size_t index = 0; index < request->atom_count; ++index)
    elements_eligible =
        elements_eligible && generativeqc::scf::initial_guess::automatic_minao_element_eligible(
                                 request->atomic_numbers[index]);
  const bool eligible = generativeqc::scf::initial_guess::automatic_huckel_model_eligible(
      request->method, capabilities->family, request->backend, request->precision_mode,
      request->density_fitting_mode, request->restricted != 0, request->has_ecp != 0);
  *resolved_kind = eligible && elements_eligible ? GENERATIVEQC_INITIAL_GUESS_HUCKEL : 0;
  return GENERATIVEQC_STATUS_SUCCESS;
}

/** Private allocation-free query for a fleet sharing one CUDA seed descriptor.
 * An ineligible item disables the selected provider for the whole fleet; it
 * never switches providers. Validation errors preserve the caller's output. */
GENERATIVEQC_API generativeqc_status generativeqc_initial_guess_auto_cuda_fleet_kind_v1(
    const generativeqc_initial_guess_auto_policy* requests, size_t count, uint32_t selected_kind,
    uint32_t* resolved_kind) {
  if (!requests || !count || !resolved_kind ||
      (selected_kind != GENERATIVEQC_INITIAL_GUESS_MINAO &&
       selected_kind != GENERATIVEQC_INITIAL_GUESS_HUCKEL))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

  const auto query = selected_kind == GENERATIVEQC_INITIAL_GUESS_HUCKEL
                         ? generativeqc_initial_guess_auto_kind_v2
                         : generativeqc_initial_guess_auto_kind_v1;
  bool eligible = true;
  for (size_t index = 0; index < count; ++index) {
    const auto& request = requests[index];
    if (!generativeqc::api::valid_descriptor(&request)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
    if (request.backend != GENERATIVEQC_BACKEND_CUDA || !request.atom_count ||
        request.method != requests[0].method ||
        request.precision_mode != requests[0].precision_mode ||
        request.density_fitting_mode != requests[0].density_fitting_mode ||
        request.restricted != requests[0].restricted)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    uint32_t item_kind = 0;
    const auto status = query(&request, &item_kind);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    eligible = eligible && item_kind == selected_kind;
  }
  *resolved_kind = eligible ? selected_kind : 0;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_initial_guess_default_kind_v1(
    const generativeqc_initial_guess_auto_policy* request, uint32_t* descriptor_kind) {
  if (!request || !descriptor_kind) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(request)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if (request->atomic_numbers || request->atom_count) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

  uint32_t provider = 0;
  auto status = generativeqc_initial_guess_auto_kind_v2(request, &provider);
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  const auto capabilities = generativeqc_initial_guess_capabilities_v1();
  const bool cpu = request->backend == GENERATIVEQC_BACKEND_CPU_REFERENCE;
  const bool fitted = request->density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE;
  // Discovery returns the execution descriptor, not just an eligible provider:
  // only the CPU automatic kinds can be shared across heterogeneous systems.
  uint32_t huckel = GENERATIVEQC_INITIAL_GUESS_CAPABILITY_HUCKEL;
  if (cpu)
    huckel |= GENERATIVEQC_INITIAL_GUESS_CAPABILITY_AUTO_HUCKEL_CPU;
  else if (request->method == GENERATIVEQC_METHOD_RHF)
    huckel |= GENERATIVEQC_INITIAL_GUESS_CAPABILITY_HUCKEL_CUDA_RHF;
  if (fitted) huckel |= GENERATIVEQC_INITIAL_GUESS_CAPABILITY_HUCKEL_DF;
  if (provider == GENERATIVEQC_INITIAL_GUESS_HUCKEL && (capabilities & huckel) == huckel) {
    *descriptor_kind =
        cpu ? GENERATIVEQC_INITIAL_GUESS_AUTO_HUCKEL_CPU : GENERATIVEQC_INITIAL_GUESS_HUCKEL;
    return GENERATIVEQC_STATUS_SUCCESS;
  }

  status = generativeqc_initial_guess_auto_kind_v1(request, &provider);
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  uint32_t minao = GENERATIVEQC_INITIAL_GUESS_CAPABILITY_MINAO;
  if (cpu) minao |= GENERATIVEQC_INITIAL_GUESS_CAPABILITY_AUTO_CPU;
  *descriptor_kind =
      provider == GENERATIVEQC_INITIAL_GUESS_MINAO && (capabilities & minao) == minao
          ? (cpu ? GENERATIVEQC_INITIAL_GUESS_AUTO_CPU : GENERATIVEQC_INITIAL_GUESS_MINAO)
          : 0;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_initial_guess_auto_system_kind_v2(
    const generativeqc_initial_guess_auto_policy* request, int64_t electron_count,
    uint32_t multiplicity, uint32_t* resolved_kind) {
  if (!request || !resolved_kind) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(request)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if (!request->atom_count || electron_count < 0 || !multiplicity)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  uint32_t kind = 0;
  const auto status = generativeqc_initial_guess_auto_kind_v2(request, &kind);
  if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  *resolved_kind = generativeqc::scf::initial_guess::automatic_minao_population_eligible(
                       electron_count, multiplicity)
                       ? kind
                       : 0;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_calculation_get_initial_guess_diagnostic(
    const generativeqc_calculation* calculation, generativeqc_initial_guess_diagnostic* out) {
  if (!calculation) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  return generativeqc::api::copy_initial_guess_diagnostic(calculation->initial_guess, out);
}

generativeqc_status generativeqc_calculation_prepare(
    generativeqc_context* context, const generativeqc_system* system,
    const generativeqc_method_descriptor* descriptor, generativeqc_calculation** calculation) {
  return generativeqc::api::prepare_candidate(context, system, descriptor, calculation, {}, {});
}

generativeqc_status generativeqc_calculation_prepare_with_host_resources_v1(
    generativeqc_context* context, const generativeqc_system* system,
    const generativeqc_method_descriptor* descriptor, const generativeqc_host_resources* resources,
    generativeqc_calculation** calculation) {
  if (calculation) *calculation = nullptr;
  if (!resources) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  return generativeqc::api::prepare_candidate(context, system, descriptor, calculation, {}, {},
                                              nullptr, resources);
}

generativeqc_status generativeqc_calculation_prepare_named_ks_v1(
    generativeqc_context* context, const generativeqc_system* system,
    const generativeqc_method_descriptor* descriptor, const generativeqc_named_ks_descriptor* name,
    generativeqc_calculation** calculation) {
  if (calculation) *calculation = nullptr;
  if (!name) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  return generativeqc::api::prepare_candidate(context, system, descriptor, calculation, {}, {},
                                              name);
}

generativeqc_status generativeqc_calculation_prepare_named_ks_with_device_resources_v1(
    generativeqc_context* context, const generativeqc_system* system,
    const generativeqc_method_descriptor* descriptor, const generativeqc_named_ks_descriptor* name,
    const generativeqc_device_resources* resources, generativeqc_calculation** calculation) {
  if (calculation) *calculation = nullptr;
  if (!name || !resources) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  return generativeqc::api::prepare_candidate(context, system, descriptor, calculation, {},
                                              generativeqc::api::device_resource_owner(resources),
                                              name);
}

generativeqc_status generativeqc_system_create_named_ks_v1(
    generativeqc_context* context, const generativeqc_system_descriptor* input,
    const generativeqc_named_ks_descriptor* named, generativeqc_system** system) {
  if (system) *system = nullptr;
  if (!context || !input || !named || !system) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(input)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if (!input->atoms || !input->atom_count || input->shells || input->shell_count ||
      input->primitives || input->primitive_count)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(context->mutex);
  try {
    const auto selection = generativeqc::api::copy_named_ks_descriptor(named);
    const auto& program =
        generativeqc::api::named_ks_program(selection, context->state.executed_backend);
    if (!program.bound_basis)
      throw generativeqc::methods::MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                                               "named method does not define an orbital basis");
    const auto expanded = generativeqc::molecule::expand_basis_template(
        *program.bound_basis, std::span(input->atoms, input->atom_count),
        GENERATIVEQC_BASIS_SPHERICAL);
    auto descriptor = *input;
    descriptor.struct_size = sizeof(descriptor);
    descriptor.shells = expanded.shells.data();
    descriptor.shell_count = expanded.shells.size();
    descriptor.primitives = expanded.primitives.data();
    descriptor.primitive_count = expanded.primitives.size();
    descriptor.basis_representation = GENERATIVEQC_BASIS_SPHERICAL;
    if (!expanded.ecp_terms.empty())
      return generativeqc_system_create_ecp(context, &descriptor, expanded.core_electrons.data(),
                                            expanded.ecp_terms.data(), expanded.ecp_terms.size(),
                                            system);
    return generativeqc_system_create(context, &descriptor, system);
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

generativeqc_status generativeqc_calculation_prepare_with_device_resources(
    generativeqc_context* context, const generativeqc_system* system,
    const generativeqc_method_descriptor* descriptor,
    const generativeqc_device_resources* resources, generativeqc_calculation** calculation) {
  if (!resources) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  return generativeqc::api::prepare_candidate(context, system, descriptor, calculation, {},
                                              generativeqc::api::device_resource_owner(resources));
}

generativeqc_status generativeqc_calculation_get_device_resources(
    const generativeqc_calculation* calculation, generativeqc_device_resources** resources) {
  if (!calculation || !resources || *resources) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  if (!calculation->resource_ledger) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  try {
    auto handle =
        std::make_unique<generativeqc::api::DeviceResourceHandle>(calculation->resource_ledger);
    *resources = generativeqc::api::device_resource_handle(handle.release());
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&calculation->context->last_detail);
  }
}

void generativeqc_calculation_destroy(generativeqc_calculation* calculation) {
  generativeqc::runtime::host_trace::Region trace("calculation_destroy");
  if (!calculation) return;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  if (generativeqc::api::close_provider_initialization_current(calculation) !=
      GENERATIVEQC_STATUS_SUCCESS)
    return;
  if (calculation->context->provider_initialization_calculation == calculation) {
    calculation->context->provider_initialization_calculation = nullptr;
    calculation->context->provider_initialization_failed_candidate = false;
  }
  delete calculation;
}

generativeqc_status generativeqc_calculation_get_supported_properties_v1(
    const generativeqc_calculation* calculation, generativeqc_property_flags* properties) {
  if (!calculation || !properties) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  *properties = calculation->plan->supported_properties();
  if (calculation->cpu_df_host_properties) *properties &= calculation->cpu_df_host_properties;
  return GENERATIVEQC_STATUS_SUCCESS;
}

static generativeqc_status execute_calculation(generativeqc_calculation* calculation,
                                               generativeqc_result_descriptor* output,
                                               generativeqc_result_descriptor* hf,
                                               generativeqc_result_descriptor* mp2, double* density,
                                               size_t density_count, bool capture_density,
                                               generativeqc_periodic_stress_v1* stress = nullptr);

generativeqc_status generativeqc_calculation_execute(generativeqc_calculation* calculation,
                                                     generativeqc_result_descriptor* output) {
  return generativeqc_calculation_execute_components_v1(calculation, output, nullptr, nullptr);
}

generativeqc_status generativeqc_calculation_execute_periodic_v1(
    generativeqc_calculation* calculation, generativeqc_result_descriptor* output,
    generativeqc_periodic_stress_v1* stress) {
  return execute_calculation(calculation, output, nullptr, nullptr, nullptr, 0, false, stress);
}

generativeqc_status generativeqc_calculation_execute_components_v1(
    generativeqc_calculation* calculation, generativeqc_result_descriptor* output,
    generativeqc_result_descriptor* hf, generativeqc_result_descriptor* mp2) {
  return execute_calculation(calculation, output, hf, mp2, nullptr, 0, false);
}

generativeqc_status generativeqc_calculation_execute_density_v1(
    generativeqc_calculation* calculation, generativeqc_result_descriptor* output, double* density,
    size_t density_count) {
  return execute_calculation(calculation, output, nullptr, nullptr, density, density_count, true);
}

static generativeqc_status execute_calculation(generativeqc_calculation* calculation,
                                               generativeqc_result_descriptor* output,
                                               generativeqc_result_descriptor* hf,
                                               generativeqc_result_descriptor* mp2, double* density,
                                               size_t density_count, bool capture_density,
                                               generativeqc_periodic_stress_v1* stress) {
  generativeqc::runtime::host_trace::Region trace("calculation_execute");
  if (calculation == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> context_lock(calculation->context->mutex);
  std::optional<generativeqc::runtime::DeviceResourceScope> resource_scope;
  generativeqc::api::PreparedPublication publication(*calculation->plan);
  calculation->precision_work.reset();
  calculation->initial_guess.reset();
  calculation->mp2_component_diagnostic.reset();
  calculation->precision = {};
  calculation->incremental_direct_jk = {};
  calculation->precision_available = false;
  calculation->scf_diagnostic.reset();
  calculation->spin_squared.reset();
  calculation->gfn2_periodic_energy_diagnostic.reset();
  calculation->periodic_occupation_diagnostic.reset();
  calculation->ks_diagnostic.reset();
  calculation->external_point_forces.clear();
  calculation->mulliken_charges.clear();
  calculation->qmmm_result_available = false;
  // An attempted execution revokes any internal final-state token even if
  // the output descriptor is rejected before the method can run.
  try {
    resource_scope.emplace(calculation->resource_ledger);
    calculation->plan->invalidate_result();
  } catch (...) {
    return generativeqc::api::map_exception(&calculation->context->last_detail);
  }
  if (output == nullptr) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(output)) {
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (stress != nullptr) {
    if (!generativeqc::api::valid_descriptor(stress)) {
      return GENERATIVEQC_STATUS_ABI_MISMATCH;
    }
    if ((calculation->plan->supported_properties() & GENERATIVEQC_PROPERTY_STRESS) == 0u) {
      calculation->context->last_detail =
          "prepared calculation does not support periodic Cauchy stress";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
  }
  const bool omit_forces = output->forces == nullptr && output->force_count == 0;
  if (!generativeqc::api::cpu_df_host_replay_allowed(calculation->cpu_df_host_properties,
                                                     !omit_forces)) {
    calculation->context->last_detail = "replay is outside the admitted CPU DF KS host budget";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  if (output->forces == nullptr && !omit_forces) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!omit_forces && output->force_count < calculation->plan->atom_count() * 3) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  for (auto* companion : {hf, mp2}) {
    if (!companion) continue;
    if (!generativeqc::api::valid_descriptor(companion)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
    const bool companion_omits = !companion->forces && companion->force_count == 0;
    if (companion == output || (hf && mp2 && hf == mp2) || companion_omits != omit_forces ||
        (!omit_forces &&
         (!companion->forces || companion->force_count < calculation->plan->atom_count() * 3)))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const auto method = calculation->plan->capabilities().method;
  if (capture_density && (!density || !density_count)) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto family = calculation->plan->capabilities().family;
  if (density && family != GENERATIVEQC_METHOD_FAMILY_HARTREE_FOCK &&
      family != GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL)
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (!omit_forces) {
    const auto bytes = calculation->plan->atom_count() * 3 * sizeof(double);
    for (const auto& pair : {std::pair{output, hf}, std::pair{output, mp2}, std::pair{hf, mp2}}) {
      if (!pair.first || !pair.second) continue;
      const auto first = reinterpret_cast<std::uintptr_t>(pair.first->forces);
      const auto second = reinterpret_cast<std::uintptr_t>(pair.second->forces);
      if ((first < second ? second - first : first - second) < bytes)
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
  }
  const bool ccsdt = method == GENERATIVEQC_METHOD_RCCSD_T ||
                     method == GENERATIVEQC_METHOD_DF_RCCSD_T ||
                     method == GENERATIVEQC_METHOD_UCCSD_T;
  if ((hf || mp2) && method != GENERATIVEQC_METHOD_MP2 && method != GENERATIVEQC_METHOD_UMP2 &&
      !ccsdt)
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (mp2 && !ccsdt) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;

  try {
    auto host_workspace = calculation->host_lease ? calculation->host_lease->use_workspace()
                                                  : std::unique_lock<std::mutex>{};
    // NULL/zero is an execution request, not merely a copy-out choice: the
    // backend must not launch or assemble analytic-force work in this mode.
    generativeqc::methods::Result native =
        stress != nullptr ? calculation->plan->execute_periodic(!omit_forces, true)
                          : calculation->plan->execute(
                                !omit_forces, (hf ? generativeqc::methods::kHfComponent : 0) |
                                                  (mp2 ? generativeqc::methods::kMp2Component : 0));
    auto record_completed_state = [&]() {
      // A normal return (converged or not) is a completed run: record what ran.
      calculation->precision = native.precision;
      calculation->incremental_direct_jk = native.incremental_direct_jk;
      calculation->precision_available = true;
      calculation->ks_diagnostic = std::move(native.ks_diagnostic);
      if (native.preliminary_guess.requested_kind)
        calculation->initial_guess = native.preliminary_guess;
      if (native.physical_residual_rms) {
        calculation->scf_diagnostic = generativeqc_scf_diagnostic{
            sizeof(generativeqc_scf_diagnostic), GENERATIVEQC_ABI_VERSION,
            native.convergence.residual_rms, *native.physical_residual_rms};
      }
      output->energy = native.energy;
      output->iterations = native.convergence.iterations;
      output->energy_change = native.convergence.energy_change;
      output->density_rms = native.convergence.residual_rms;
      output->converged = native.convergence.converged ? 1 : 0;
      output->executed_backend = native.executed_backend;
    };
    if (!native.convergence.converged) {
      // A retained context may still hold an earlier, unrelated failure.
      // This completed nonconverged run is a new failure and replaces it;
      // successful calls continue to preserve borrowed diagnostic strings.
      // Use a method-accurate label so post-HF/CC nonconvergence is not
      // misreported as an SCF failure (including CBS component executes).
      calculation->context->last_detail =
          ccsdt ? "CCSD(T) did not converge"
          : (method == GENERATIVEQC_METHOD_RCCSD || method == GENERATIVEQC_METHOD_UCCSD)
              ? "CCSD did not converge"
          : (method == GENERATIVEQC_METHOD_MP2 || method == GENERATIVEQC_METHOD_UMP2)
              ? "MP2 did not converge"
              : "SCF did not converge";
      if (hf || mp2) {
        // Component-group execution is all-or-nothing: a nonconverged
        // correlated run must not mutate caller output descriptors or expose
        // partial companion state.
        return GENERATIVEQC_STATUS_NOT_CONVERGED;
      }
      record_completed_state();
      calculation->precision_work = std::move(native.precision_work);
      publication.commit();
      return GENERATIVEQC_STATUS_NOT_CONVERGED;
    }
    if (density) {
      if (family == GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL) {
        generativeqc::dft::CudaKsFinalStateToken token;
        auto status = generativeqc::methods::detail::dft_final_state_token(
            *calculation->plan, token, calculation->context->last_detail);
        if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
        generativeqc::dft::VerifiedKsFinalState state;
        status = generativeqc::methods::detail::read_dft_final_state(
            *calculation->plan, token, false, state, calculation->context->last_detail);
        if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
        for (const auto& matrix : state.density)
          native.density.insert(native.density.end(), matrix.begin(), matrix.end());
      }
      if (native.density.empty()) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
      if (native.density.size() != density_count) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      std::copy(native.density.begin(), native.density.end(), density);
    }
    if ((hf || mp2) && !omit_forces && native.forces.size() != calculation->plan->atom_count() * 3)
      throw std::runtime_error("native endpoint returned incomplete primary forces");
    for (const auto& pair :
         {std::pair{hf, &native.hf_component}, std::pair{mp2, &native.mp2_component}}) {
      if (pair.first &&
          (!*pair.second ||
           (!omit_forces && (*pair.second)->forces.size() != calculation->plan->atom_count() * 3)))
        throw std::runtime_error("native endpoint returned an incomplete companion");
    }
    record_completed_state();
    if (!omit_forces) {
      if (native.forces.size() > output->force_count) {
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      std::copy(native.forces.begin(), native.forces.end(), output->forces);
    }
    if (stress != nullptr) {
      if (!native.stress.has_value()) {
        return GENERATIVEQC_STATUS_INTERNAL_ERROR;
      }
      std::copy(native.stress->begin(), native.stress->end(), stress->stress);
    }
    for (const auto& pair :
         {std::pair{hf, &native.hf_component}, std::pair{mp2, &native.mp2_component}}) {
      if (!pair.first) continue;
      auto& target = *pair.first;
      auto* force_buffer = target.forces;
      const auto capacity = target.force_count;
      target = *output;
      target.forces = force_buffer;
      target.force_count = capacity;
      target.energy = (*pair.second)->energy;
      if (!omit_forces)
        std::copy((*pair.second)->forces.begin(), (*pair.second)->forces.end(), target.forces);
    }
    if (native.mp2_component)
      calculation->mp2_component_diagnostic = native.mp2_component->correlation;
    if (native.spin_squared.has_value()) calculation->spin_squared = *native.spin_squared;
    if (native.gfn2_periodic_energy_diagnostic.has_value())
      calculation->gfn2_periodic_energy_diagnostic = *native.gfn2_periodic_energy_diagnostic;
    if (native.periodic_occupation_diagnostic.has_value())
      calculation->periodic_occupation_diagnostic = *native.periodic_occupation_diagnostic;
    calculation->external_point_forces = std::move(native.external_point_forces);
    calculation->mulliken_charges = std::move(native.mulliken_charges);
    calculation->qmmm_result_available =
        !calculation->mulliken_charges.empty() || !calculation->external_point_forces.empty();
    calculation->precision_work = std::move(native.precision_work);
    publication.commit();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&calculation->context->last_detail);
  }
}

generativeqc_status generativeqc_calculation_get_mp2_component_diagnostic_v1(
    const generativeqc_calculation* calculation, generativeqc_correlation_diagnostic* out) {
  if (!calculation) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (out && !generativeqc::api::valid_descriptor(out)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  if (!calculation->mp2_component_diagnostic) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (out) *out = *calculation->mp2_component_diagnostic;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_calculation_get_qmmm_result_v1(
    const generativeqc_calculation* calculation, generativeqc_qmmm_result_descriptor_v1* out) {
  if (!calculation || !out) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(out)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if ((!out->point_forces_hartree_bohr && out->point_force_capacity != 0) ||
      (!out->mulliken_charges && out->mulliken_charge_capacity != 0)) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  if (!calculation->qmmm_result_available) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  const size_t pf_count = calculation->external_point_forces.size();
  const size_t q_count = calculation->mulliken_charges.size();
  if ((out->point_forces_hartree_bohr && out->point_force_capacity < pf_count) ||
      (out->mulliken_charges && out->mulliken_charge_capacity < q_count)) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  out->point_force_count = pf_count;
  out->mulliken_charge_count = q_count;
  if (out->point_forces_hartree_bohr && pf_count > 0) {
    std::copy(calculation->external_point_forces.begin(), calculation->external_point_forces.end(),
              out->point_forces_hartree_bohr);
  }
  if (out->mulliken_charges && q_count > 0) {
    std::copy(calculation->mulliken_charges.begin(), calculation->mulliken_charges.end(),
              out->mulliken_charges);
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_calculation_get_scf_diagnostic(
    const generativeqc_calculation* calculation, generativeqc_scf_diagnostic* out) {
  if (!calculation) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (out && !generativeqc::api::valid_descriptor(out)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  if (!calculation->scf_diagnostic) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (out) *out = *calculation->scf_diagnostic;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_calculation_get_spin_squared_v1(
    const generativeqc_calculation* calculation, double* spin_squared) {
  if (!calculation) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  if (!calculation->spin_squared) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (spin_squared) *spin_squared = *calculation->spin_squared;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_calculation_get_gfn2_periodic_energy_diagnostic_v1(
    const generativeqc_calculation* calculation,
    generativeqc_gfn2_periodic_energy_diagnostic_v1* diagnostic) {
  if (!calculation) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (diagnostic && !generativeqc::api::valid_descriptor(diagnostic))
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  if (!calculation->gfn2_periodic_energy_diagnostic) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (diagnostic) *diagnostic = *calculation->gfn2_periodic_energy_diagnostic;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_calculation_get_periodic_occupation_diagnostic_v1(
    const generativeqc_calculation* calculation,
    generativeqc_periodic_occupation_diagnostic_v1* diagnostic) {
  if (!calculation) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (diagnostic && !generativeqc::api::valid_descriptor(diagnostic))
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  if (!calculation->periodic_occupation_diagnostic) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (diagnostic) *diagnostic = *calculation->periodic_occupation_diagnostic;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_calculation_eval_periodic_bands_v1(
    const generativeqc_calculation* calculation, const double* kpoints_fractional,
    uint32_t kpoint_count, generativeqc_periodic_band_output_v1* output) {
  if (!calculation || !output) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(output)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if (output->reserved != 0u) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  try {
    const auto cap = calculation->plan->periodic_band_capacity();
    if (!cap) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const std::size_t natoms = calculation->plan->atom_count();
    if (output->band_capacity == 0u) {
      output->band_count = static_cast<uint32_t>(*cap);
      output->atom_count = static_cast<uint32_t>(natoms);
      return GENERATIVEQC_STATUS_SUCCESS;
    }
    if (!kpoints_fractional || kpoint_count == 0u || !output->eigenvalues) {
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    std::vector<generativeqc::core::PeriodicKPoint> band_kpoints;
    band_kpoints.reserve(kpoint_count);
    const double weight = 1.0 / static_cast<double>(kpoint_count);
    for (uint32_t i = 0; i < kpoint_count; ++i) {
      const double kx = kpoints_fractional[3u * i + 0u];
      const double ky = kpoints_fractional[3u * i + 1u];
      const double kz = kpoints_fractional[3u * i + 2u];
      if (!std::isfinite(kx) || !std::isfinite(ky) || !std::isfinite(kz)) {
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      band_kpoints.push_back(generativeqc::core::PeriodicKPoint{{kx, ky, kz}, weight});
    }
    const bool want_proj = (output->atom_projections != nullptr);
    const auto eval = calculation->plan->evaluate_periodic_bands(band_kpoints, want_proj);
    if (eval.n_bands > output->band_capacity) {
      calculation->context->last_detail =
          "band_capacity is smaller than the evaluated periodic band count";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    output->band_count = static_cast<uint32_t>(eval.n_bands);
    output->atom_count = static_cast<uint32_t>(eval.n_atoms);
    std::copy(eval.eigenvalues.begin(), eval.eigenvalues.end(), output->eigenvalues);
    if (want_proj) {
      std::copy(eval.atom_projections.begin(), eval.atom_projections.end(),
                output->atom_projections);
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&calculation->context->last_detail);
  }
}

generativeqc_status generativeqc_calculation_get_ks_diagnostic(
    const generativeqc_calculation* calculation, generativeqc_ks_diagnostic* out,
    generativeqc_ks_iteration* history, uint32_t history_capacity) {
  if (!calculation) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  return generativeqc::api::copy_ks_diagnostic(calculation->ks_diagnostic, out, history,
                                               history_capacity);
}

generativeqc_status generativeqc_calculation_get_ks_coulomb_exchange_work_v1(
    const generativeqc_calculation* calculation, generativeqc_ks_coulomb_exchange_work_v1* out) {
  if (!calculation) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  return generativeqc::api::copy_ks_coulomb_exchange_work(calculation->ks_diagnostic, out);
}

/** Selected radial operator of the completed KS state. */
extern "C" GENERATIVEQC_API generativeqc_status
generativeqc_internal_calculation_get_ks_range_exchange_route_v1(
    const generativeqc_calculation* calculation, uint32_t* out) {
  if (!calculation || !out) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  const auto& diagnostic = calculation->ks_diagnostic;
  if (!diagnostic ||
      diagnostic->range_exchange_route == generativeqc::dft::RangeExchangeRoute::Absent)
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  *out = static_cast<uint32_t>(diagnostic->range_exchange_route);
  return GENERATIVEQC_STATUS_SUCCESS;
}

/** Copy an eager KS result's host-side selections without another device read. */
extern "C" GENERATIVEQC_API generativeqc_status
generativeqc_internal_calculation_get_ks_execution_selection_v1(
    const generativeqc_calculation* calculation, uint64_t* out, size_t count) {
  if (!calculation) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  return generativeqc::api::copy_ks_execution_selection(calculation->ks_diagnostic, out, count);
}

generativeqc_status generativeqc_calculation_get_ks_transport_diagnostic(
    const generativeqc_calculation* calculation, generativeqc_ks_transport_diagnostic* out) {
  if (!calculation) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (out && !generativeqc::api::valid_descriptor(out)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  try {
    const auto source = calculation->plan->ks_transport_diagnostic();
    if (!source) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    if (out)
      *out = {sizeof(*out),
              GENERATIVEQC_ABI_VERSION,
              source->setup_h2d_bytes,
              source->density_h2d_bytes,
              source->scalar_d2h_bytes,
              source->matrix_d2h_bytes,
              source->synchronizations,
              source->iterations,
              source->occupation_stabilized_proposals};
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&calculation->context->last_detail);
  }
}

generativeqc_status generativeqc_calculation_get_precision_provenance(
    const generativeqc_calculation* calculation, generativeqc_precision_provenance* out) {
  if (calculation == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  // A completed run (converged or not) populates \p precision and sets
  // \p precision_available; execute() resets it to false before the run so a
  // failed or not-yet-run execution never exposes a stale record. Gate both the
  // availability query (a NULL \p out) and the copy-out on it so callers see
  // an honest non-success result until a run has actually resolved.
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  if (!calculation->precision_available) {
    return GENERATIVEQC_STATUS_PRECISION_UNAVAILABLE;
  }
  return generativeqc::api::copy_precision_provenance(calculation->precision, out);
}

generativeqc_status generativeqc_calculation_get_incremental_direct_jk_diagnostic(
    const generativeqc_calculation* calculation,
    generativeqc_incremental_direct_jk_diagnostic* out) {
  if (calculation == nullptr) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  if (!calculation->precision_available) return GENERATIVEQC_STATUS_PRECISION_UNAVAILABLE;
  return generativeqc::api::copy_incremental_direct_jk_diagnostic(
      calculation->incremental_direct_jk, out);
}

generativeqc_status generativeqc_calculation_get_precision_work(
    const generativeqc_calculation* calculation, uint32_t detail_version,
    generativeqc_precision_work_detail* out, generativeqc_precision_work_event* events,
    uint32_t event_capacity, generativeqc_precision_operator_record* operators,
    uint32_t operator_capacity) {
  if (calculation == nullptr) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  if (!calculation->precision_work.has_value()) return GENERATIVEQC_STATUS_PRECISION_UNAVAILABLE;
  return generativeqc::api::copy_precision_work(*calculation->precision_work, detail_version, out,
                                                events, event_capacity, operators,
                                                operator_capacity);
}

generativeqc_status generativeqc_calculation_get_correlation_diagnostic(
    const generativeqc_calculation* calculation, generativeqc_correlation_diagnostic* diagnostic) {
  if (!calculation || !diagnostic) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  if (!generativeqc::api::valid_descriptor(diagnostic)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  const auto value = calculation->plan->correlation_diagnostic();
  if (!value) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  *diagnostic = *value;
  return GENERATIVEQC_STATUS_SUCCESS;
}

// Private v1 telemetry: six copied counters, independent of the frozen public
// performance descriptor. Query while the calculation and its owner are alive.
generativeqc_status generativeqc_calculation_get_cc_precision_v1(
    const generativeqc_calculation* calculation, uint64_t* values, uint32_t count) {
  if (!calculation || !values || count != 6) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  try {
    const auto value = calculation->plan->cc_performance_diagnostic();
    if (!value) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    values[0] = value->ccsd_fp32_requested;
    values[1] = value->ccsd_fp32_executed;
    values[2] = value->ccsd_fp32_refused;
    values[3] = value->ccsd_fp32_evaluations;
    values[4] = value->ccsd_fp32_gemm_calls;
    values[5] = value->ccsd_fp32_cast_elements;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&calculation->context->last_detail);
  }
}

// Private additive DF response extension. Availability is distinct from a zero
// measurement, and both output spans are validated before dereferencing a handle.
generativeqc_status generativeqc_calculation_get_df_response_v1(
    const generativeqc_calculation* calculation, uint64_t* counts, uint32_t count, double* seconds,
    uint32_t phases) {
  if (!calculation || !counts || count != 12 || !seconds || phases != 3)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  try {
    const auto value = calculation->plan->cc_performance_diagnostic();
    if (!value || !value->df_response_available) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    counts[0] = value->lambda_fp32_requested;
    counts[1] = value->lambda_fp32_executed;
    counts[2] = value->lambda_fp32_refused;
    counts[3] = value->lambda_fp32_iterations;
    counts[4] = value->lambda_fp64_iterations;
    counts[5] = value->lambda_fp32_actions;
    counts[6] = value->lambda_fp64_actions;
    counts[7] = value->lambda_fp32_gemm_calls;
    counts[8] = value->lambda_fp32_cast_elements;
    counts[9] = value->lambda_auxiliary_batch_size;
    counts[10] = value->lambda_numeric_capacity_bytes;
    counts[11] = value->lambda_owned_device_bytes;
    seconds[0] = value->lambda_seconds;
    seconds[1] = value->source_response_seconds;
    seconds[2] = value->orbital_seconds;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&calculation->context->last_detail);
  }
}

generativeqc_status generativeqc_calculation_get_cc_performance_diagnostic(
    const generativeqc_calculation* calculation, generativeqc_cc_performance_diagnostic* out) {
  if (!calculation) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (out && !generativeqc::api::valid_descriptor(out)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  try {
    const auto value = calculation->plan->cc_performance_diagnostic();
    if (!value) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    if (out)
      *out = {sizeof(*out),
              GENERATIVEQC_ABI_VERSION,
              value->reference_seconds,
              value->problem_seconds,
              value->provider_seconds,
              value->source_seconds,
              value->solver_seconds,
              value->iteration_seconds,
              value->replay_seconds,
              value->update_seconds,
              value->diis_seconds,
              value->triples_seconds,
              value->source_scans,
              value->source_reads,
              value->source_values,
              value->transform_fmas,
              value->transform_stages,
              value->mo_blocks,
              value->cuda_transform_calls,
              value->cuda_batch_calls,
              value->iteration_graph_calls,
              value->replay_graph_calls,
              value->update_calls,
              value->generated_error_checks,
              value->diis_gram_calls,
              value->diis_coefficient_calls,
              value->diis_combine_calls};
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&calculation->context->last_detail);
  }
}

generativeqc_status generativeqc_calculation_get_cc_t1_diagnostic_v1(
    const generativeqc_calculation* calculation, generativeqc_cc_t1_diagnostic_v1* out) {
  if (!calculation) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (out && !generativeqc::api::valid_descriptor(out)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(calculation->context->mutex);
  try {
    const auto value = calculation->plan->cc_t1_diagnostic();
    if (!value) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    if (out)
      *out = {sizeof(*out),
              GENERATIVEQC_ABI_VERSION,
              value->unrestricted ? 1 : 0,
              value->correlated_electrons,
              value->t1_norm,
              value->t1_diagnostic,
              value->t1_alpha_norm,
              value->t1_beta_norm};
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&calculation->context->last_detail);
  }
}

}  // extern "C"
