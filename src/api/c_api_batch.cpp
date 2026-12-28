#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

#include "api/device_resources.hpp"
#include "api/error.hpp"
#include "api/handles.hpp"
#include "api/hf_cpu_host_budget.hpp"
#include "api/host_resources.hpp"
#include "api/initial_guess_diagnostic.hpp"
#include "api/ks_batch_capabilities.hpp"
#include "api/ks_cpu_df_host_budget.hpp"
#include "api/ks_cpu_direct_host_budget.hpp"
#include "api/ks_cuda_host_budget.hpp"
#include "api/ks_diagnostic.hpp"
#include "api/ks_dispersion.hpp"
#include "api/named_ks_inputs.hpp"
#include "api/native_method_inputs.hpp"
#include "api/precision.hpp"
#include "api/prepared_publication.hpp"
#include "dft/cuda_ks_hessian_reference_scope.hpp"
#include "dft/xc.hpp"
#include "dft/xc_user_expression_ks_abi.hpp"
#include "generativeqc/generativeqc.h"
#include "methods/batch_capabilities.hpp"
#include "methods/method.hpp"
#include "runtime/host_component_trace.hpp"
#include "scf/rks_cold_fock.hpp"

#if GENERATIVEQC_HAS_CUDA
#include "dft/cuda_xc_point_program.hpp"
#endif

namespace {

struct UserPointArtifact {
  const char* path;
  const char* expression_identity;
  unsigned ingredient_mask;
  const char* cuda_path;
};

std::shared_ptr<const generativeqc::dft::SemilocalPointProgram> load_user_point(
    const UserPointArtifact& artifact, int device) {
  using namespace generativeqc;
#if defined(__unix__) || defined(__APPLE__)
  const std::string_view expected(artifact.expression_identity);
  if (expected.size() != 64 || expected.find_first_not_of("0123456789abcdef") != expected.npos ||
      artifact.path[0] != '/')
    throw methods::MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                               "user XC requires an absolute artifact path and canonical identity");
  struct PointOwner {
    std::shared_ptr<void> library;
    std::shared_ptr<void> cuda_library;
    dft::SemilocalPointProgram program;
  };
  auto owner = std::make_shared<PointOwner>();
  owner->library = {dlopen(artifact.path, RTLD_NOW | RTLD_LOCAL), [](void* handle) {
                      if (handle) dlclose(handle);
                    }};
  if (!owner->library)
    throw methods::MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                               "cannot load compiled user XC module");
  using ReadIdentity = const char* (*)() noexcept;
  const auto read_identity =
      reinterpret_cast<ReadIdentity>(dlsym(owner->library.get(), "xc_user_expression_identity_v1"));
  using ReadIngredients = unsigned (*)() noexcept;
  const auto read_ingredients = reinterpret_cast<ReadIngredients>(
      dlsym(owner->library.get(), "xc_user_expression_ingredients_v1"));
  const auto evaluate = reinterpret_cast<dft::SemilocalPointEvaluator>(
      dlsym(owner->library.get(), "xc_user_expression_point_v1"));
  const char* actual = read_identity ? read_identity() : nullptr;
  if (!evaluate || !actual || expected != actual || !read_ingredients ||
      read_ingredients() != artifact.ingredient_mask)
    throw methods::MethodError(GENERATIVEQC_STATUS_ABI_MISMATCH,
                               "compiled user XC point ABI or expression identity mismatch");
  owner->program = {"user-expression semilocal polynomial", actual, artifact.ingredient_mask,
                    dft::user_expression::kDomainVersion, evaluate};
  if (device < 0 && artifact.ingredient_mask == 1)
    owner->program.lda_response = reinterpret_cast<dft::UserLdaResponse>(
        dlsym(owner->library.get(), "xc_user_expression_lda_response_v1"));
  if (device >= 0) {
#if GENERATIVEQC_HAS_CUDA
    if (!artifact.cuda_path || artifact.cuda_path[0] != '/')
      throw methods::MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                                 "CUDA user XC requires an explicitly compiled CUDA artifact");
    owner->cuda_library = {dlopen(artifact.cuda_path, RTLD_NOW | RTLD_LOCAL), [](void* handle) {
                             if (handle) dlclose(handle);
                           }};
    if (!owner->cuda_library)
      throw methods::MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                                 "cannot load compiled CUDA user XC module");
    using ReadProgram = const dft::CudaXcPointProgram* (*)() noexcept;
    const auto read_program = reinterpret_cast<ReadProgram>(
        dlsym(owner->cuda_library.get(), "xc_user_expression_cuda_point_v1"));
    const auto read_target = reinterpret_cast<ReadIdentity>(
        dlsym(owner->cuda_library.get(), "xc_user_expression_cuda_target_v1"));
    const auto* program = read_program ? read_program() : nullptr;
    int major{}, minor{};
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess)
      throw methods::MethodError(GENERATIVEQC_STATUS_CUDA_ERROR,
                                 "cannot determine CUDA user XC target architecture");
    if (major != 12 || minor != 0)
      throw methods::MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                                 "CUDA user XC is qualified on sm_120 devices only");
    const char* target = read_target ? read_target() : nullptr;
    if (!target || target != "sm_" + std::to_string(major) + std::to_string(minor) || !program ||
        program->functional_code != dft::user_expression::kFunctionalCode ||
        !program->matches_cpu_science(expected, "", artifact.ingredient_mask,
                                      dft::user_expression::kDomainVersion) ||
        program->feature_terms != (artifact.ingredient_mask == 1   ? 1U
                                   : artifact.ingredient_mask == 7 ? 4U
                                                                   : 5U) ||
        !program->launch || !program->launch_stationary)
      throw methods::MethodError(GENERATIVEQC_STATUS_ABI_MISMATCH,
                                 "CUDA user XC point identity, layout or target mismatch");
    owner->program.cuda_program = program;
#else
    throw methods::MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "CUDA user XC is not built");
#endif
  }
  return {owner, &owner->program};
#else
  (void)artifact;
  (void)device;
  throw methods::MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                             "compiled user XC requires POSIX dynamic loading");
#endif
}

}  // namespace

extern "C" {

generativeqc_status generativeqc_ks_batch_composite_correction_result_v1(
    const generativeqc_batch* batch, uint32_t index,
    generativeqc_ks_composite_correction_result_v1* out) {
  if (!batch || !out || index >= batch->dispersion.size())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(out)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  if (batch->plan->execution_lifecycle().state() !=
          generativeqc::runtime::CompiledExecutionState::Warm ||
      !batch->dispersion[index] || !batch->dispersion[index]->composite)
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  const auto& result = *batch->dispersion[index]->composite;
  const auto count = 3ull * batch->atom_counts[index];
  if ((!out->gradient && out->gradient_count) || (!out->gcp_gradient && out->gcp_gradient_count) ||
      (out->gradient && out->gradient_count != count) ||
      (out->gcp_gradient && out->gcp_gradient_count != count))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if ((out->gradient && result.gradient.size() != count) ||
      (out->gcp_gradient && result.gcp_gradient.size() != count))
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (out->gradient) std::copy(result.gradient.begin(), result.gradient.end(), out->gradient);
  if (out->gcp_gradient)
    std::copy(result.gcp_gradient.begin(), result.gcp_gradient.end(), out->gcp_gradient);
  out->energy = result.energy;
  out->gcp_energy = result.gcp_energy;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_ks_batch_dispersion_result_v1(
    const generativeqc_batch* batch, uint32_t index,
    generativeqc_d4_batch_item_result_descriptor* out) {
  if (!batch || !out || index >= batch->dispersion.size())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(out)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  if (batch->plan->execution_lifecycle().state() !=
          generativeqc::runtime::CompiledExecutionState::Warm ||
      !batch->dispersion[index])
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  const auto& result = *batch->dispersion[index];
  if ((!out->gradient && out->gradient_count) || (!out->charges && out->charge_count) ||
      (out->gradient && out->gradient_count != 3 * batch->atom_counts[index]) ||
      (out->charges && out->charge_count != batch->atom_counts[index]))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if ((out->gradient && result.gradient.size() != out->gradient_count) ||
      (out->charges && result.charges.size() != out->charge_count))
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (out->gradient) std::copy(result.gradient.begin(), result.gradient.end(), out->gradient);
  if (out->charges) std::copy(result.charges.begin(), result.charges.end(), out->charges);
  out->status = GENERATIVEQC_STATUS_SUCCESS;
  out->energy = result.two_body_energy + result.atm_energy;
  out->two_body_energy = result.two_body_energy;
  out->atm_energy = result.atm_energy;
  out->executed_backend = batch->context->state.executed_backend;
  return GENERATIVEQC_STATUS_SUCCESS;
}

const char* generativeqc_ks_batch_dispersion_variant_v1(const generativeqc_batch* batch,
                                                        uint32_t index) {
  if (!batch || index >= batch->dispersion.size()) return nullptr;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  return batch->plan->execution_lifecycle().state() ==
                     generativeqc::runtime::CompiledExecutionState::Warm &&
                 batch->dispersion[index]
             ? batch->dispersion[index]->variant
             : nullptr;
}

generativeqc_status generativeqc_ks_batch_d3_diagnostic_v1(
    const generativeqc_batch* batch, uint32_t index, generativeqc_d3_runtime_diagnostic* out) {
  if (!batch || !out) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(out)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  const auto* diagnostic =
      dynamic_cast<const generativeqc::methods::BatchDispersionDiagnostics*>(batch->plan.get());
  return diagnostic ? diagnostic->dispersion_diagnostic(index, out, nullptr)
                    : GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
}

generativeqc_status generativeqc_ks_batch_d4_diagnostic_v1(
    const generativeqc_batch* batch, uint32_t index, generativeqc_d4_runtime_diagnostic* out) {
  if (!batch || !out) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(out)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  const auto* diagnostic =
      dynamic_cast<const generativeqc::methods::BatchDispersionDiagnostics*>(batch->plan.get());
  return diagnostic ? diagnostic->dispersion_diagnostic(index, nullptr, out)
                    : GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
}

/** Private v1 bridge: expose the *prepared item* capability rather than
 * copying method/backend/DF/spin qualification logic into Python. No mutation,
 * SCF, compiler or DFT source evaluation. Unqualified items return ENERGY
 * without a FORCES bit; non-KS methods reject this private query. */
generativeqc_status generativeqc_ks_batch_supported_properties_v1(
    const generativeqc_batch* batch, std::uint32_t index, generativeqc_property_flags* output) {
  if (!batch || !output || index >= batch->plan->size())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  const auto value = batch->plan->supported_properties(index);
  if (!value) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (batch->cuda_ks_host_budgeted) {
    *output = *value & GENERATIVEQC_PROPERTY_ENERGY;
    if (batch->cuda_ks_host_force_admitted) *output |= *value & GENERATIVEQC_PROPERTY_FORCES;
    return GENERATIVEQC_STATUS_SUCCESS;
  }
  auto admitted = batch->cpu_df_host_properties;
  if (batch->cpu_hessian_host_properties) admitted = batch->cpu_hessian_host_properties;
  if (batch->cpu_direct_host_properties) admitted = batch->cpu_direct_host_properties;
  *output = admitted ? *value & admitted : *value;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_batch_get_initial_guess_diagnostic(
    const generativeqc_batch* batch, uint32_t index, generativeqc_initial_guess_diagnostic* out) {
  if (!batch || index >= batch->plan->size()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  return generativeqc::api::copy_initial_guess_diagnostic(batch->initial_guesses[index], out);
}

struct HostHessianAdmission {
  const generativeqc_host_resources& resources;
  std::uint64_t limit, derivative_workspace;
  bool forces;
  std::uint64_t derivative_ceiling{};
  bool reserve_seed_restore{};
  bool saddle_ecp_forces{};
};

struct CudaKsHostAdmission {
  const generativeqc_host_resources& resources;
  std::uint64_t limit;
  bool forces;
};

struct DirectCpuKsHostAdmission {
  const generativeqc_host_resources& resources;
  std::uint64_t limit;
  generativeqc_property_flags properties;
};

struct CpuHfHostAdmissionRequest {
  const generativeqc_host_resources& resources;
  std::uint64_t limit;
};

static generativeqc_status prepare_batch(
    generativeqc_context* context, const generativeqc_system* const* systems, uint32_t system_count,
    const generativeqc_method_descriptor* descriptor, generativeqc_batch_flags flags,
    const std::shared_ptr<generativeqc::runtime::DeviceResourceLedger>& resource_owner,
    generativeqc_batch** batch, const generativeqc_named_ks_descriptor* named,
    const generativeqc::scf::RksColdFockDamping* cold_damping = nullptr,
    const HostHessianAdmission* hessian_admission = nullptr,
    const CudaKsHostAdmission* cuda_host = nullptr,
    const DirectCpuKsHostAdmission* direct_cpu_host = nullptr,
    const UserPointArtifact* user_point = nullptr,
    const CpuHfHostAdmissionRequest* hf_host = nullptr) {
  generativeqc::runtime::host_trace::Region trace("batch_prepare");
  if (context == nullptr || systems == nullptr || system_count == 0 || descriptor == nullptr ||
      batch == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  *batch = nullptr;
  if (!generativeqc::api::valid_descriptor(descriptor) ||
      !generativeqc::methods::detail::valid_method_descriptor_layout(*descriptor) ||
      (descriptor->initial_guess &&
       !generativeqc::api::valid_descriptor(descriptor->initial_guess))) {
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (direct_cpu_host && !named) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

  std::lock_guard<std::recursive_mutex> context_lock(context->mutex);
  try {
    if (user_point && context->state.executed_backend != context->state.requested_backend)
      throw generativeqc::methods::MethodError(GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
                                               "compiled user XC forbids backend fallback");
    if (resource_owner) {
      if (context->state.executed_backend != generativeqc::core::kCudaBackend)
        return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
      if (context->state.device_id != resource_owner->device)
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    generativeqc::runtime::DeviceResourceScope resources(resource_owner);
    std::optional<generativeqc::api::NamedKsInputs> named_inputs;
    std::optional<generativeqc::api::CpuKsHostAdmission> cpu_host_admission;
    std::optional<generativeqc::api::CpuKsDirectHostAdmission> direct_cpu_host_admission;
    std::optional<generativeqc::api::CudaKsHostInventory> cuda_host_inventory;
    std::optional<generativeqc::api::CpuHfHostAdmission> cpu_hf_host_admission;
    if (hf_host) {
      if (named || resource_owner)
        throw generativeqc::methods::MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                                                 "CPU HF host lease excludes named KS and device "
                                                 "resource ledgers");
      cpu_hf_host_admission.emplace(context->state.executed_backend, *descriptor,
                                    hf_host->resources, hf_host->limit);
    }
    if (cuda_host) {
      const auto* capabilities = generativeqc::methods::find_capabilities(descriptor->method);
      if (!resource_owner ||
          resource_owner->admission !=
              generativeqc::runtime::DeviceResourceAdmission::SelectedInventory ||
          !capabilities || capabilities->family != GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL)
        throw generativeqc::methods::MethodError(
            GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
            "CUDA KS shared host resources require a selected device inventory");
      cuda_host_inventory.emplace(*descriptor, cuda_host->forces);
    }
    if (named) {
      named_inputs.emplace(*descriptor, named, context->state.executed_backend);
      descriptor = &named_inputs->method.base;
      if (named_inputs->selection.cpu_shell_eri_cache_maximum_bytes &&
          (direct_cpu_host || hessian_admission || cuda_host))
        throw generativeqc::methods::MethodError(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                                                 "shell ERI cache excludes explicit host leases");
      if (direct_cpu_host)
        direct_cpu_host_admission.emplace(*named_inputs, context->state.executed_backend,
                                          direct_cpu_host->resources, direct_cpu_host->limit,
                                          direct_cpu_host->properties);
      else if (hessian_admission)
        cpu_host_admission.emplace(
            *named_inputs, context->state.executed_backend, hessian_admission->resources,
            hessian_admission->limit, hessian_admission->derivative_workspace,
            hessian_admission->forces, hessian_admission->reserve_seed_restore,
            hessian_admission->saddle_ecp_forces);
      else if (named_inputs->selection.cpu_df_host_properties)
        cpu_host_admission.emplace(*named_inputs, context->state.executed_backend);
    }

    std::unique_lock<std::mutex> host_workspace;
    std::shared_ptr<generativeqc::runtime::HostResourceLease> host_lease;
    std::vector<generativeqc::core::System> native_systems;
    native_systems.reserve(system_count);
    std::vector<std::uint32_t> atom_counts;
    atom_counts.reserve(system_count);
    for (std::uint32_t i = 0; i < system_count; ++i) {
      if (systems[i] == nullptr) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      if (named_inputs)
        generativeqc::methods::named_ks::validate_bound_basis(*named_inputs->program,
                                                              systems[i]->data);
      if (!generativeqc::api::valid_system_roles(*systems[i], *descriptor,
                                                 context->state.executed_backend)) {
        context->last_detail =
            "auxiliary handle role requires its matching method and density-fitting backend";
        return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
      }
      if (cpu_host_admission)
        cpu_host_admission->append(
            systems[i]->data, generativeqc::api::native_auxiliary_basis(*descriptor), cold_damping);
      else if (direct_cpu_host_admission)
        direct_cpu_host_admission->append(systems[i]->data);
      else if (cuda_host_inventory)
        cuda_host_inventory->append(systems[i]->data,
                                    generativeqc::api::native_auxiliary_basis(*descriptor));
      else if (cpu_hf_host_admission)
        cpu_hf_host_admission->append(systems[i]->data,
                                      generativeqc::api::native_auxiliary_basis(*descriptor));
      else
        native_systems.push_back(systems[i]->data);
      atom_counts.push_back(static_cast<std::uint32_t>(systems[i]->data.atoms.size()));
    }
    if (cpu_host_admission) {
      host_workspace = cpu_host_admission->use_workspace();
      if (hessian_admission && hessian_admission->derivative_ceiling)
        cpu_host_admission->select_derivative_workspace(hessian_admission->derivative_ceiling);
      host_lease = cpu_host_admission->reserve();
    } else if (direct_cpu_host_admission) {
      host_workspace = direct_cpu_host_admission->use_workspace();
      host_lease = direct_cpu_host_admission->reserve();
    } else if (cpu_hf_host_admission) {
      host_workspace = cpu_hf_host_admission->use_workspace();
      host_lease = cpu_hf_host_admission->reserve();
    } else if (cuda_host_inventory) {
      const auto [retained, workspace] = cuda_host_inventory->capacity();
      if (retained > cuda_host->limit || workspace > cuda_host->limit - retained)
        throw generativeqc::methods::MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                                 "CUDA KS fleet exceeds the local host limit");
      const auto& ledger = cuda_host->resources.ledger;
      host_workspace = ledger->use_workspace();
      try {
        host_lease =
            std::make_shared<generativeqc::runtime::HostResourceLease>(ledger, retained, workspace);
      } catch (const std::bad_alloc&) {
        throw generativeqc::methods::MethodError(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                                 "CUDA KS shared host capacity exceeded");
      }
    }
    if (cpu_host_admission || direct_cpu_host_admission || cuda_host_inventory ||
        cpu_hf_host_admission) {
      for (std::uint32_t i = 0; i < system_count; ++i) native_systems.push_back(systems[i]->data);
    }
    auto candidate = std::make_unique<generativeqc_batch>();
    candidate->context = context;
    candidate->resource_ledger = resource_owner;
    candidate->host_lease = host_lease;
    candidate->cuda_ks_host_budgeted = cuda_host != nullptr;
    candidate->cuda_ks_host_force_admitted = cuda_host && cuda_host->forces;
    if (direct_cpu_host_admission) {
      candidate->cpu_direct_host_properties = direct_cpu_host_admission->properties();
    } else if (hessian_admission) {
      candidate->cpu_hessian_workspace_bytes = cpu_host_admission->derivative_workspace();
      candidate->cpu_hessian_host_properties = cpu_host_admission->properties();
    } else if (cpu_host_admission) {
      candidate->cpu_df_host_properties = cpu_host_admission->properties();
    }
    candidate->flags = flags;
    candidate->atom_counts = std::move(atom_counts);
    candidate->last_fock_builds.resize(system_count);
    candidate->item_failure_details.resize(system_count);
    candidate->precision.resize(system_count);
    candidate->incremental_direct_jk.resize(system_count);
    candidate->precision_work.resize(system_count);
    candidate->scf_diagnostics.resize(system_count);
    candidate->spin_squared.resize(system_count);
    candidate->gfn2_periodic_energy_diagnostics.resize(system_count);
    candidate->ks_diagnostics.resize(system_count);
    candidate->initial_guesses.resize(system_count);
    candidate->dispersion.resize(system_count);
    candidate->gfn2_scc_states.resize(system_count);
    candidate->external_point_forces.resize(system_count);
    candidate->mulliken_charges.resize(system_count);
    candidate->qmmm_result_available.assign(system_count, 0u);
    candidate->plan = generativeqc::methods::prepare_batch(
        context->state, std::move(native_systems), *descriptor, flags,
        generativeqc::api::native_auxiliary_basis(*descriptor),
        named_inputs && named_inputs->program->dispersion.kind ? &named_inputs->program->dispersion
                                                               : nullptr,
        named_inputs ? named_inputs->selection.dispersion_maximum_bytes : 0,
        named_inputs ? named_inputs->selection.cpu_packed_eri_maximum_bytes : 0, cold_damping,
        named_inputs ? named_inputs->selection.cpu_shell_eri_cache_maximum_bytes : 0,
        user_point ? load_user_point(*user_point,
                                     context->state.executed_backend == GENERATIVEQC_BACKEND_CUDA
                                         ? context->state.device_id
                                         : -1)
                   : nullptr,
        named_inputs && named_inputs->program->pt2.active() ? &named_inputs->program->pt2
                                                            : nullptr);
    if ((cpu_host_admission && cpu_host_admission->forces()) ||
        (direct_cpu_host_admission && direct_cpu_host_admission->forces())) {
      for (std::uint32_t index = 0; index < system_count; ++index) {
        const auto properties = candidate->plan->supported_properties(index);
        if (!properties || !(*properties & GENERATIVEQC_PROPERTY_FORCES))
          throw generativeqc::methods::MethodError(
              GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
              "prepared CPU KS item lacks admitted analytic forces");
      }
    }
    if (cuda_host && cuda_host->forces) {
      for (std::uint32_t index = 0; index < system_count; ++index) {
        const auto properties = candidate->plan->supported_properties(index);
        if (!properties || !(*properties & GENERATIVEQC_PROPERTY_FORCES))
          throw generativeqc::methods::MethodError(
              GENERATIVEQC_STATUS_NOT_IMPLEMENTED,
              "prepared CUDA KS item lacks native analytic forces");
      }
    }
    *batch = candidate.release();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

generativeqc_status generativeqc_batch_prepare(generativeqc_context* context,
                                               const generativeqc_system* const* systems,
                                               uint32_t system_count,
                                               const generativeqc_method_descriptor* descriptor,
                                               generativeqc_batch_flags flags,
                                               generativeqc_batch** batch) {
  return prepare_batch(context, systems, system_count, descriptor, flags, {}, batch, nullptr);
}

/** Internal bridge for the trusted explicit Python compiler output, not an
 * external plugin ABI. Native preparation checks and retains the loaded point. */
GENERATIVEQC_API generativeqc_status generativeqc_internal_batch_prepare_user_xc_v1(
    generativeqc_context* context, const generativeqc_system* const* systems, uint32_t system_count,
    const generativeqc_method_descriptor* descriptor, const char* artifact_path,
    const char* expression_identity, unsigned ingredient_mask, const char* cuda_path,
    generativeqc_batch_flags flags, generativeqc_batch** batch) {
  if (!artifact_path || !expression_identity ||
      (ingredient_mask != 1 && ingredient_mask != 7 && ingredient_mask != 15)) {
    if (batch) *batch = nullptr;
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  const UserPointArtifact point{artifact_path, expression_identity, ingredient_mask, cuda_path};
  return prepare_batch(context, systems, system_count, descriptor, flags, {}, batch, nullptr,
                       nullptr, nullptr, nullptr, nullptr, &point);
}

generativeqc_status generativeqc_batch_prepare_named_ks_v1(
    generativeqc_context* context, const generativeqc_system* const* systems, uint32_t system_count,
    const generativeqc_method_descriptor* descriptor, const generativeqc_named_ks_descriptor* name,
    generativeqc_batch_flags flags, generativeqc_batch** batch) {
  if (batch) *batch = nullptr;
  if (!name) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  return prepare_batch(context, systems, system_count, descriptor, flags, {}, batch, name);
}

generativeqc_status generativeqc_batch_prepare_named_ks_with_host_hessian_resources_v1(
    generativeqc_context* context, const generativeqc_system* const* systems, uint32_t system_count,
    const generativeqc_method_descriptor* descriptor, const generativeqc_named_ks_descriptor* name,
    generativeqc_batch_flags flags, const generativeqc_host_resources* resources,
    uint64_t maximum_bytes, uint64_t derivative_workspace_bytes, generativeqc_batch** batch) {
  if (batch) *batch = nullptr;
  if (!resources || !name || !derivative_workspace_bytes ||
      derivative_workspace_bytes > std::numeric_limits<std::size_t>::max())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  constexpr auto force_flag = GENERATIVEQC_BATCH_RESERVE_HOST_HESSIAN_FORCES;
  if (flags & ~(GENERATIVEQC_BATCH_ENABLE_WARM_STARTS | force_flag))
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  const HostHessianAdmission host{*resources, maximum_bytes, derivative_workspace_bytes,
                                  bool(flags & force_flag)};
  return prepare_batch(context, systems, system_count, descriptor, flags & ~force_flag, {}, batch,
                       name, nullptr, &host);
}

generativeqc_status generativeqc_batch_prepare_named_ks_with_direct_host_resources_v1(
    generativeqc_context* context, const generativeqc_system* const* systems,
    std::uint32_t system_count, const generativeqc_method_descriptor* descriptor,
    const generativeqc_named_ks_descriptor* name, generativeqc_batch_flags flags,
    const generativeqc_host_resources* resources, std::uint64_t maximum_bytes,
    generativeqc_property_flags properties, generativeqc_batch** batch) {
  if (batch) *batch = nullptr;
  if (!resources || !resources->ledger || !name || !batch)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  constexpr auto warm = GENERATIVEQC_BATCH_ENABLE_WARM_STARTS;
  constexpr auto no_export = GENERATIVEQC_BATCH_DISABLE_KS_EXPORT;
  if (flags & ~(warm | no_export)) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if ((properties & GENERATIVEQC_PROPERTY_FORCES) && (flags & no_export))
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  const DirectCpuKsHostAdmission admission{*resources, maximum_bytes, properties};
  return prepare_batch(context, systems, system_count, descriptor, flags, {}, batch, name, nullptr,
                       nullptr, nullptr, &admission);
}

generativeqc_status generativeqc_batch_prepare_with_host_resources_v1(
    generativeqc_context* context, const generativeqc_system* const* systems,
    std::uint32_t system_count, const generativeqc_method_descriptor* descriptor,
    generativeqc_batch_flags flags, const generativeqc_host_resources* resources,
    std::uint64_t maximum_bytes, generativeqc_batch** batch) {
  if (batch) *batch = nullptr;
  if (!resources || !resources->ledger || !batch) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const CpuHfHostAdmissionRequest admission{*resources, maximum_bytes};
  return prepare_batch(context, systems, system_count, descriptor, flags, {}, batch, nullptr,
                       nullptr, nullptr, nullptr, nullptr, nullptr, &admission);
}

static generativeqc_status decode_cold_damping(
    const generativeqc_rks_cold_fock_options_v1* cold,
    std::optional<generativeqc::scf::RksColdFockDamping>& damping) {
  if (!cold) return GENERATIVEQC_STATUS_SUCCESS;
  if (!generativeqc::api::valid_descriptor(cold)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if (cold->reserved || cold->maximum_bytes > std::numeric_limits<std::size_t>::max())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  damping = generativeqc::scf::RksColdFockDamping{cold->prefix_iterations, cold->previous_weight,
                                                  static_cast<std::size_t>(cold->maximum_bytes)};
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_saddle_prepare_cpu_host_batch_v1(
    generativeqc_context* context, const generativeqc_system* system,
    const generativeqc_method_descriptor* descriptor, const generativeqc_named_ks_descriptor* name,
    const generativeqc_rks_cold_fock_options_v1* cold, generativeqc_batch_flags flags,
    const generativeqc_host_resources* resources, std::uint64_t maximum_bytes, std::size_t floor,
    std::size_t ceiling, generativeqc_batch** batch, std::size_t* selected_workspace) {
  if (batch) *batch = nullptr;
  if (!resources || !system || !name || !batch || !selected_workspace || !floor || floor > ceiling)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  constexpr auto warm = GENERATIVEQC_BATCH_ENABLE_WARM_STARTS;
  if ((flags & ~warm) || (cold && !(flags & warm))) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::optional<generativeqc::scf::RksColdFockDamping> damping;
  if (const auto status = decode_cold_damping(cold, damping); status != GENERATIVEQC_STATUS_SUCCESS)
    return status;
  // The adapter enforces the separately qualified ECP protocols, which
  // require accepted-frame warm starts.
  const HostHessianAdmission host{*resources,         maximum_bytes,     floor, true, ceiling,
                                  bool(flags & warm), bool(flags & warm)};
  const generativeqc_system* systems[]{system};
  const auto status = prepare_batch(context, systems, 1, descriptor, flags, {}, batch, name,
                                    damping ? &*damping : nullptr, &host);
  if (status == GENERATIVEQC_STATUS_SUCCESS)
    *selected_workspace = (*batch)->cpu_hessian_workspace_bytes;
  return status;
}

generativeqc_status generativeqc_batch_prepare_named_ks_cold_rks_v1(
    generativeqc_context* context, const generativeqc_system* const* systems, uint32_t system_count,
    const generativeqc_method_descriptor* descriptor, const generativeqc_named_ks_descriptor* name,
    const generativeqc_rks_cold_fock_options_v1* cold, generativeqc_batch_flags flags,
    generativeqc_batch** batch) {
  if (batch) *batch = nullptr;
  if (!name || !cold || system_count != 1) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::optional<generativeqc::scf::RksColdFockDamping> damping;
  if (const auto status = decode_cold_damping(cold, damping); status != GENERATIVEQC_STATUS_SUCCESS)
    return status;
  return prepare_batch(context, systems, system_count, descriptor, flags, {}, batch, name,
                       &*damping);
}

generativeqc_status generativeqc_batch_prepare_with_device_resources(
    generativeqc_context* context, const generativeqc_system* const* systems, uint32_t system_count,
    const generativeqc_method_descriptor* descriptor, generativeqc_batch_flags flags,
    const generativeqc_device_resources* resources, generativeqc_batch** batch) {
  if (!resources) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  return prepare_batch(context, systems, system_count, descriptor, flags,
                       generativeqc::api::device_resource_owner(resources), batch, nullptr);
}

generativeqc_status generativeqc_batch_prepare_named_ks_with_device_resources_v1(
    generativeqc_context* context, const generativeqc_system* const* systems, uint32_t system_count,
    const generativeqc_method_descriptor* descriptor, const generativeqc_named_ks_descriptor* name,
    generativeqc_batch_flags flags, const generativeqc_device_resources* resources,
    generativeqc_batch** batch) {
  if (batch) *batch = nullptr;
  if (!name || !resources) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  return prepare_batch(context, systems, system_count, descriptor, flags,
                       generativeqc::api::device_resource_owner(resources), batch, name);
}

/** Opt-in bridge for a Direct CUDA KS fleet; Python never supplies byte counts. */
static generativeqc_status prepare_cuda_ks_batch_with_host_device(
    generativeqc_context* context, const generativeqc_system* const* systems,
    std::uint32_t system_count, const generativeqc_method_descriptor* descriptor,
    generativeqc_batch_flags flags, const generativeqc_device_resources* device,
    const generativeqc_host_resources* host, std::uint64_t host_limit, bool forces,
    generativeqc_batch** batch) {
  if (batch) *batch = nullptr;
  if (!device || !host || !host->ledger || !host_limit) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto& owner = generativeqc::api::device_resource_owner(device);
  if (!owner) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const CudaKsHostAdmission admission{*host, host_limit, forces};
  return prepare_batch(context, systems, system_count, descriptor, flags, owner, batch, nullptr,
                       nullptr, nullptr, &admission);
}

GENERATIVEQC_API generativeqc_status generativeqc_internal_ks_batch_prepare_with_host_device_v1(
    generativeqc_context* context, const generativeqc_system* const* systems,
    std::uint32_t system_count, const generativeqc_method_descriptor* descriptor,
    generativeqc_batch_flags flags, const generativeqc_device_resources* device,
    const generativeqc_host_resources* host, std::uint64_t host_limit, generativeqc_batch** batch) {
  return prepare_cuda_ks_batch_with_host_device(context, systems, system_count, descriptor, flags,
                                                device, host, host_limit, false, batch);
}

GENERATIVEQC_API generativeqc_status generativeqc_internal_ks_batch_prepare_with_host_device_v2(
    generativeqc_context* context, const generativeqc_system* const* systems,
    std::uint32_t system_count, const generativeqc_method_descriptor* descriptor,
    generativeqc_batch_flags flags, const generativeqc_device_resources* device,
    const generativeqc_host_resources* host, std::uint64_t host_limit, std::uint32_t forces,
    generativeqc_batch** batch) {
  if (forces > 1) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  return prepare_cuda_ks_batch_with_host_device(context, systems, system_count, descriptor, flags,
                                                device, host, host_limit, forces != 0, batch);
}

generativeqc_status generativeqc_batch_get_device_resources(
    const generativeqc_batch* batch, generativeqc_device_resources** resources) {
  if (!batch || !resources || *resources) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  if (!batch->resource_ledger) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  try {
    auto handle = std::make_unique<generativeqc::api::DeviceResourceHandle>(batch->resource_ledger);
    *resources = generativeqc::api::device_resource_handle(handle.release());
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

void generativeqc_batch_destroy(generativeqc_batch* batch) {
  generativeqc::runtime::host_trace::Region trace("batch_destroy");
  delete batch;
}

uint32_t generativeqc_batch_get_system_count(const generativeqc_batch* batch) {
  return batch == nullptr ? 0 : static_cast<std::uint32_t>(batch->plan->size());
}

generativeqc_status generativeqc_batch_get_item_failure_detail_v1(const generativeqc_batch* batch,
                                                                  uint32_t index, char* detail,
                                                                  size_t detail_capacity,
                                                                  size_t* required_size) {
  if (!batch || index >= batch->item_failure_details.size() || !required_size ||
      (!detail && detail_capacity))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  *required_size = 0;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  const auto& message = batch->item_failure_details[index];
  if (batch->plan->execution_lifecycle().state() !=
          generativeqc::runtime::CompiledExecutionState::Warm ||
      message.empty())
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  *required_size = message.size() + 1;
  if (detail) {
    if (detail_capacity < *required_size) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    std::memcpy(detail, message.c_str(), *required_size);
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_batch_get_scf_diagnostic(const generativeqc_batch* batch,
                                                          uint32_t index,
                                                          generativeqc_scf_diagnostic* out) {
  if (!batch || index >= batch->plan->size()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (out && !generativeqc::api::valid_descriptor(out)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  if (!batch->scf_diagnostics[index]) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (out) *out = *batch->scf_diagnostics[index];
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_batch_get_spin_squared_v1(const generativeqc_batch* batch,
                                                           uint32_t index, double* spin_squared) {
  if (!batch || index >= batch->plan->size() || index >= batch->spin_squared.size())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  if (!batch->spin_squared[index]) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (spin_squared) *spin_squared = *batch->spin_squared[index];
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_batch_get_gfn2_periodic_energy_diagnostic_v1(
    const generativeqc_batch* batch, uint32_t index,
    generativeqc_gfn2_periodic_energy_diagnostic_v1* diagnostic) {
  if (!batch || index >= batch->plan->size() ||
      index >= batch->gfn2_periodic_energy_diagnostics.size())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (diagnostic && !generativeqc::api::valid_descriptor(diagnostic))
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  if (!batch->gfn2_periodic_energy_diagnostics[index]) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (diagnostic) *diagnostic = *batch->gfn2_periodic_energy_diagnostics[index];
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_batch_get_correlation_diagnostic(
    const generativeqc_batch* batch, uint32_t index,
    generativeqc_correlation_diagnostic* diagnostic) {
  if (!batch || !diagnostic || index >= batch->plan->size())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(diagnostic)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    const auto* capability =
        dynamic_cast<const generativeqc::methods::BatchCorrelationDiagnostics*>(batch->plan.get());
    if (!capability) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const auto value = capability->correlation_diagnostic(index);
    if (!value) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    *diagnostic = *value;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_batch_get_cc_performance_diagnostic(
    const generativeqc_batch* batch, uint32_t index, generativeqc_cc_performance_diagnostic* out) {
  if (!batch || index >= batch->plan->size()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (out && !generativeqc::api::valid_descriptor(out)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    const auto* capability =
        dynamic_cast<const generativeqc::methods::BatchCcPerformanceDiagnostics*>(
            batch->plan.get());
    if (!capability) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const auto value = capability->cc_performance_diagnostic(index);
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
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_batch_get_cc_t1_diagnostic_v1(
    const generativeqc_batch* batch, uint32_t index, generativeqc_cc_t1_diagnostic_v1* out) {
  if (!batch || index >= batch->plan->size()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (out && !generativeqc::api::valid_descriptor(out)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    const auto* capability =
        dynamic_cast<const generativeqc::methods::BatchCcPerformanceDiagnostics*>(
            batch->plan.get());
    if (!capability) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const auto value = capability->cc_t1_diagnostic(index);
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
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_batch_get_ks_diagnostic(const generativeqc_batch* batch,
                                                         uint32_t index,
                                                         generativeqc_ks_diagnostic* out,
                                                         generativeqc_ks_iteration* history,
                                                         uint32_t history_capacity) {
  if (!batch || index >= batch->plan->size()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  return generativeqc::api::copy_ks_diagnostic(batch->ks_diagnostics[index], out, history,
                                               history_capacity);
}

generativeqc_status generativeqc_batch_get_ks_coulomb_exchange_work_v1(
    const generativeqc_batch* batch, uint32_t index,
    generativeqc_ks_coulomb_exchange_work_v1* out) {
  if (!batch || index >= batch->ks_diagnostics.size()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  return generativeqc::api::copy_ks_coulomb_exchange_work(batch->ks_diagnostics[index], out);
}

/** Selected radial operator of the completed KS state. */
extern "C" GENERATIVEQC_API generativeqc_status
generativeqc_internal_batch_get_ks_range_exchange_route_v1(const generativeqc_batch* batch,
                                                           uint32_t index, uint32_t* out) {
  if (!batch || !out || index >= batch->ks_diagnostics.size())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  const auto& diagnostic = batch->ks_diagnostics[index];
  if (!diagnostic ||
      diagnostic->range_exchange_route == generativeqc::dft::RangeExchangeRoute::Absent)
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  *out = static_cast<uint32_t>(diagnostic->range_exchange_route);
  return GENERATIVEQC_STATUS_SUCCESS;
}

/** Use the ordinary result record, including the singleton batch adapter. */
extern "C" GENERATIVEQC_API generativeqc_status
generativeqc_internal_batch_get_ks_execution_selection_v1(const generativeqc_batch* batch,
                                                          uint32_t index, uint64_t* out,
                                                          size_t count) {
  if (!batch || index >= batch->ks_diagnostics.size()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  return generativeqc::api::copy_ks_execution_selection(batch->ks_diagnostics[index], out, count);
}

/** Copy the optional VV10 work receipt without another device read or fence. */
extern "C" GENERATIVEQC_API generativeqc_status generativeqc_internal_batch_get_nonlocal_work_v1(
    const generativeqc_batch* batch, uint32_t index, uint64_t* values, size_t count) {
  if (!batch || !values || count != 6 || index >= batch->ks_diagnostics.size())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  const auto& diagnostic = batch->ks_diagnostics[index];
  if (!diagnostic || !diagnostic->nonlocal_work[0]) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  std::copy(diagnostic->nonlocal_work.begin(), diagnostic->nonlocal_work.end(), values);
  return GENERATIVEQC_STATUS_SUCCESS;
}

/** Preserve interleaved provisional/physical history without changing public ABI. */
extern "C" GENERATIVEQC_API generativeqc_status
generativeqc_internal_batch_get_nonlocal_history_scopes_v1(const generativeqc_batch* batch,
                                                           uint32_t index, uint64_t* values,
                                                           size_t count) {
  if (!batch || !values || index >= batch->ks_diagnostics.size())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  const auto& diagnostic = batch->ks_diagnostics[index];
  if (!diagnostic || !diagnostic->nonlocal_work[0]) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (count != diagnostic->history.size()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  for (size_t i = 0; i < count; ++i) values[i] = diagnostic->history[i].nonlocal_operator_scope;
  return GENERATIVEQC_STATUS_SUCCESS;
}

/** Narrow GFN2 SCC warm-state vs workspace-reuse provenance.
 * Writes 4 uint32 values: [workspace_reused, warm_scc_state_used,
 * warm_scc_fallback, disposition]. Returns NOT_IMPLEMENTED for other methods
 * or before execution. */
extern "C" GENERATIVEQC_API generativeqc_status generativeqc_internal_batch_get_gfn2_scc_state_v1(
    const generativeqc_batch* batch, uint32_t index, uint32_t* values, size_t count) {
  if (!batch || !values || count != 4 || index >= batch->gfn2_scc_states.size())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  const auto& diagnostic = batch->gfn2_scc_states[index];
  if (!diagnostic) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  values[0] = diagnostic->workspace_reused ? 1u : 0u;
  values[1] = diagnostic->warm_scc_state_used ? 1u : 0u;
  values[2] = diagnostic->warm_scc_fallback ? 1u : 0u;
  values[3] = diagnostic->disposition;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_batch_get_ks_ao_selection_diagnostic_v1(
    const generativeqc_batch* batch, uint32_t index,
    generativeqc_ks_ao_selection_diagnostic_v1* out) {
  if (!batch || !out || index >= batch->ks_diagnostics.size())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(out)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  if (!batch->ks_diagnostics[index]) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  const auto& work = batch->ks_diagnostics[index]->cuda_ao_selection;
  // CPU/host-unfused owners have no device XC submission evidence. Preserve
  // unavailable rather than publishing their default-initialized zero counts.
  if (!work.xc_evaluations) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  *out = {sizeof(*out),
          GENERATIVEQC_ABI_VERSION,
          work.requested,
          work.selected,
          work.tiles,
          work.empty_tiles,
          work.min_active,
          work.max_active,
          work.active_sum,
          work.discovery_ao_jet_values,
          work.point_ao_visits,
          work.point_ao_square_sum,
          work.dense_point_ao_square_sum,
          work.discovery_d2h_bytes,
          work.reserved_device_bytes,
          work.host_peak_bytes,
          work.xc_evaluations,
          work.cutoff,
          work.discovery_seconds};
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_batch_get_ks_transport_diagnostic(
    const generativeqc_batch* batch, uint32_t index, generativeqc_ks_transport_diagnostic* out) {
  if (!batch || index >= batch->plan->size()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (out && !generativeqc::api::valid_descriptor(out)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    const auto* capability =
        dynamic_cast<const generativeqc::methods::BatchKsTransportDiagnostics*>(batch->plan.get());
    if (!capability) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const auto source = capability->ks_transport_diagnostic(index);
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
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_batch_get_last_shell_class_profile(
    const generativeqc_batch* batch, generativeqc_shell_class_profile_entry* entries,
    uint32_t entry_count) {
  if (batch == nullptr || entries == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> context_lock(batch->context->mutex);
  try {
    const auto* capability =
        dynamic_cast<const generativeqc::methods::BatchDirectQueueProfiles*>(batch->plan.get());
    if (!capability) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const auto profile = capability->last_direct_shell_class_profile();
    if (!profile.has_value()) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    if (entry_count < profile->size()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    for (std::size_t index = 0; index < profile->size(); ++index) {
      const generativeqc::methods::DirectShellClassProfileEntry& source = (*profile)[index];
      entries[index] = {source.shell_quartets, source.tiles, source.ao_quartets,
                        source.primitive_quartets};
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_batch_get_last_ppps_queue_profile(
    const generativeqc_batch* batch, generativeqc_ppps_queue_profile* profile) {
  if (batch == nullptr || profile == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> context_lock(batch->context->mutex);
  try {
    const auto* capability =
        dynamic_cast<const generativeqc::methods::BatchDirectQueueProfiles*>(batch->plan.get());
    if (!capability) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const auto source = capability->last_direct_ppps_queue_profile();
    if (!source.has_value()) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    *profile = {};
    profile->descriptor_slots = source->descriptor_slots;
    profile->non_empty_descriptors = source->non_empty_descriptors;
    profile->empty_descriptors = source->empty_descriptors;
    profile->tasks = source->tasks;
    profile->primitive_work = source->primitive_work;
    profile->ket_count_min = source->ket_count_min;
    profile->ket_count_median = source->ket_count_median;
    profile->ket_count_p90 = source->ket_count_p90;
    profile->ket_count_p99 = source->ket_count_p99;
    profile->ket_count_max = source->ket_count_max;
    std::copy(source->lane_efficiency.begin(), source->lane_efficiency.end(),
              profile->lane_efficiency);
    profile->primitive_warp_efficiency = source->primitive_warp_efficiency;
    std::copy(source->task_tail_imbalance.begin(), source->task_tail_imbalance.end(),
              profile->task_tail_imbalance);
    std::copy(source->primitive_tail_imbalance.begin(), source->primitive_tail_imbalance.end(),
              profile->primitive_tail_imbalance);
    std::copy(source->orientation_tasks.begin(), source->orientation_tasks.end(),
              profile->orientation_tasks);
    std::copy(source->orientation_primitive_work.begin(), source->orientation_primitive_work.end(),
              profile->orientation_primitive_work);
    std::copy(source->bra_primitive_tasks.begin(), source->bra_primitive_tasks.end(),
              profile->bra_primitive_tasks);
    std::copy(source->bra_primitive_work.begin(), source->bra_primitive_work.end(),
              profile->bra_primitive_work);
    std::copy(source->ket_primitive_tasks.begin(), source->ket_primitive_tasks.end(),
              profile->ket_primitive_tasks);
    std::copy(source->ket_primitive_work.begin(), source->ket_primitive_work.end(),
              profile->ket_primitive_work);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_batch_get_last_eigensolver_diagnostics(
    const generativeqc_batch* batch, generativeqc_eigensolver_diagnostic* entries,
    uint32_t entry_count, uint32_t* written_count) {
  if (batch == nullptr || written_count == nullptr || (entries == nullptr && entry_count != 0U)) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  *written_count = 0U;
  std::lock_guard<std::recursive_mutex> context_lock(batch->context->mutex);
  try {
    const auto* capability =
        dynamic_cast<const generativeqc::methods::BatchEigensolverProfiles*>(batch->plan.get());
    if (!capability) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const auto source = capability->last_eigensolver_diagnostics();
    if (source.empty()) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    if (source.size() > std::numeric_limits<std::uint32_t>::max()) {
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    }
    *written_count = static_cast<std::uint32_t>(source.size());
    if (entries == nullptr) return GENERATIVEQC_STATUS_SUCCESS;
    if (entry_count < source.size()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    for (std::size_t index = 0; index < source.size(); ++index) {
      const generativeqc::methods::EigensolverDiagnostic& input = source[index];
      generativeqc_eigensolver_diagnostic& output = entries[index];
      output = {};
      output.bucket_id = input.bucket_id;
      output.ordinary_family = static_cast<std::int32_t>(input.ordinary_family);
      output.graph_family = static_cast<std::int32_t>(input.graph_family);
      output.selection_source = static_cast<std::int32_t>(input.selection_source);
      output.matrix_dimension = input.matrix_dimension;
      output.physical_system_count = input.physical_system_count;
      output.solver_batch_count = input.solver_batch_count;
      output.api_eligible = input.api_eligible ? 1 : 0;
      output.api_reason = static_cast<std::int32_t>(input.api_reason);
      output.matrix_batch_product = input.matrix_batch_product;
      output.probe_failure_stage = static_cast<std::int32_t>(input.probe_failure_stage);
      output.device_workspace_bytes = input.device_workspace_bytes;
      output.host_workspace_bytes = input.host_workspace_bytes;
      output.available_device_bytes = input.available_device_bytes;
      output.device_id = input.device_id;
      std::copy(input.device_uuid.begin(), input.device_uuid.end(), output.device_uuid);
      std::copy(input.device_name.begin(), input.device_name.end(), output.device_name);
      output.compute_capability_major = input.compute_capability_major;
      output.compute_capability_minor = input.compute_capability_minor;
      output.cuda_runtime_version = input.cuda_runtime_version;
      output.cuda_driver_version = input.cuda_driver_version;
      output.cusolver_version = input.cusolver_version;
      output.cuda_error = input.cuda_error;
      output.cusolver_error = input.cusolver_error;
      output.ordinary_execution_passed = input.ordinary_execution_passed ? 1 : 0;
      output.graph_capture_passed = input.graph_capture_passed ? 1 : 0;
      output.host_graph_replay_passed = input.host_graph_replay_passed ? 1 : 0;
      output.device_tail_replay_passed = input.device_tail_replay_passed ? 1 : 0;
      output.graph_eligible = input.graph_eligible ? 1 : 0;
      output.maximum_eigenvalue_error = input.maximum_eigenvalue_error;
      output.maximum_residual = input.maximum_residual;
      output.maximum_orthogonality_error = input.maximum_orthogonality_error;
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_batch_get_last_density_fitting_metric_diagnostics(
    const generativeqc_batch* batch, generativeqc_density_fitting_metric_diagnostic* entries,
    uint32_t entry_count, uint32_t* written_count) {
  if (batch == nullptr || written_count == nullptr || (entries == nullptr && entry_count != 0U)) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  *written_count = 0U;
  std::lock_guard<std::recursive_mutex> context_lock(batch->context->mutex);
  try {
    const auto* capability =
        dynamic_cast<const generativeqc::methods::BatchDfMetricDiagnostics*>(batch->plan.get());
    if (!capability) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const auto& source = capability->last_density_fitting_metric_diagnostics();
    if (source.empty()) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    if (source.size() > std::numeric_limits<uint32_t>::max()) {
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    }
    *written_count = static_cast<uint32_t>(source.size());
    if (entries == nullptr) return GENERATIVEQC_STATUS_SUCCESS;
    if (entry_count < source.size()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    for (std::size_t index = 0; index < source.size(); ++index) {
      const auto& input = source[index];
      auto& output = entries[index];
      output = {};
      output.bucket_id = static_cast<uint32_t>(input.bucket_id);
      output.system_index = static_cast<uint32_t>(input.system_index);
      output.effective_rank = input.effective_rank;
      output.absolute_threshold = input.absolute_threshold;
      output.condition_number = input.condition_number;
      output.solver_device_workspace_bytes = input.solver_device_workspace_bytes;
      output.solver_host_workspace_bytes = input.solver_host_workspace_bytes;
      output.device_resident_bytes = input.device_resident_bytes;
      output.peak_device_bytes = input.peak_device_bytes;
      output.host_resident_bytes = input.host_resident_bytes;
      output.peak_host_bytes = input.peak_host_bytes;
      output.auxiliary_tile = input.auxiliary_tile;
      output.streamed = input.streamed ? 1 : 0;
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_batch_get_last_inactive_eigensolver_profile(
    const generativeqc_batch* batch, generativeqc_inactive_eigensolver_profile_entry* entries,
    uint32_t entry_count, uint32_t* written_count) {
  if (batch == nullptr || written_count == nullptr || (entries == nullptr && entry_count != 0U)) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  *written_count = 0U;
  std::lock_guard<std::recursive_mutex> context_lock(batch->context->mutex);
  try {
    const auto* capability =
        dynamic_cast<const generativeqc::methods::BatchEigensolverProfiles*>(batch->plan.get());
    if (!capability) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const auto source = capability->last_inactive_eigensolver_profile();
    if (source.empty()) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    if (source.size() > std::numeric_limits<std::uint32_t>::max()) {
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    }
    *written_count = static_cast<std::uint32_t>(source.size());
    if (entries == nullptr) return GENERATIVEQC_STATUS_SUCCESS;
    if (entry_count < source.size()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    for (std::size_t index = 0; index < source.size(); ++index) {
      const generativeqc::methods::InactiveEigensolverProfileEntry& input = source[index];
      generativeqc_inactive_eigensolver_profile_entry& output = entries[index];
      output = {};
      output.bucket_id = input.bucket_id;
      output.iteration = input.iteration;
      output.family = static_cast<std::int32_t>(input.family);
      output.physical_system_count = input.physical_system_count;
      output.solver_batch_count = input.solver_batch_count;
      output.active_physical_count = input.active_physical_count;
      output.active_solver_count = input.active_solver_count;
      output.solver_elapsed_nanoseconds = input.solver_elapsed_nanoseconds;
      output.inactive_input_nonfinite_count = input.inactive_input_nonfinite_count;
      output.inactive_submission_nonfinite_count = input.inactive_submission_nonfinite_count;
      output.inactive_info_nonzero_count = input.inactive_info_nonzero_count;
      output.inactive_touch_flags = input.inactive_touch_flags;
      output.provider_invoked = input.provider_invoked ? 1 : 0;
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_batch_clear_warm_starts(generativeqc_batch* batch) {
  if (batch == nullptr) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> context_lock(batch->context->mutex);
  try {
    batch->plan->reset_execution();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_batch_set_warm_start_updates(generativeqc_batch* batch,
                                                              int32_t enabled) {
  if (batch == nullptr || (enabled != 0 && enabled != 1)) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> context_lock(batch->context->mutex);
  try {
    auto* capability =
        dynamic_cast<generativeqc::methods::BatchWarmStartControls*>(batch->plan.get());
    if (!capability) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    capability->set_warm_start_updates(enabled != 0);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_batch_get_hf_warm_state(const generativeqc_batch* batch,
                                                         uint32_t index,
                                                         generativeqc_hf_warm_state* state) {
  if (!batch || !state || index >= batch->plan->size()) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(state)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    const auto* capability =
        dynamic_cast<const generativeqc::methods::BatchWarmStarts*>(batch->plan.get());
    if (!capability) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const auto& source = capability->warm_state(index);
    if (!source) {
      state->present = 0;
      state->density_count = state->coordinate_count = 0;
      return GENERATIVEQC_STATUS_SUCCESS;
    }
    const bool query = !state->density && !state->coordinates;
    if (!query &&
        (!state->density || !state->coordinates || state->density_count < source->density.size() ||
         state->coordinate_count < source->coordinates.size()))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    state->present = 1;
    state->density_count = source->density.size();
    state->coordinate_count = source->coordinates.size();
    state->energy = source->energy;
    state->energy_change = source->energy_change;
    state->density_rms = source->density_rms;
    state->iterations = source->iterations;
    if (!query) {
      std::copy(source->density.begin(), source->density.end(), state->density);
      std::copy(source->coordinates.begin(), source->coordinates.end(), state->coordinates);
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_batch_restore_hf_warm_states(
    generativeqc_batch* batch, const generativeqc_hf_warm_state* states, uint32_t count) {
  if (!batch || !states || count != batch->plan->size())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    auto* capability = dynamic_cast<generativeqc::methods::BatchWarmStarts*>(batch->plan.get());
    if (!capability) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    // Validate dimensions against the trusted prepared topology before any
    // caller-controlled allocation or pointer arithmetic.
    for (uint32_t i = 0; i < count; ++i) {
      const auto& state = states[i];
      if (!generativeqc::api::valid_descriptor(&state)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
      if (state.present != 0 && state.present != 1) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      if (!state.present) continue;
      if (!state.density || !state.coordinates ||
          state.density_count != capability->warm_density_size(i) ||
          state.coordinate_count != std::size_t(batch->atom_counts[i]) * 3)
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    std::vector<std::optional<generativeqc::scf::HfWarmState>> candidates(count);
    for (uint32_t i = 0; i < count; ++i) {
      const auto& state = states[i];
      if (!state.present) continue;
      candidates[i] = generativeqc::scf::HfWarmState{
          {state.density, state.density + state.density_count},
          {state.coordinates, state.coordinates + state.coordinate_count},
          state.energy,
          state.energy_change,
          state.density_rms,
          state.iterations};
    }
    capability->restore_warm_states(std::move(candidates));
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

enum class BatchExecution { Standard, SelectedForces, DenseHessianReference };

static generativeqc_status execute_batch(generativeqc_batch* batch,
                                         const generativeqc_batch_input_descriptor* inputs,
                                         uint32_t input_count,
                                         generativeqc_batch_item_result_descriptor* results,
                                         uint32_t result_count, BatchExecution execution,
                                         generativeqc_periodic_stress_v1* stresses = nullptr,
                                         uint32_t stress_count = 0) {
  generativeqc::runtime::host_trace::Region trace("batch_execute");
  if (batch == nullptr) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  // Invalidation mutates shared diagnostics even when validation rejects the
  // replay, so it belongs to the same serialized operation as execution.
  std::lock_guard<std::recursive_mutex> context_lock(batch->context->mutex);
  batch->context->last_detail.clear();
  for (auto& detail : batch->item_failure_details) detail.clear();
  std::optional<generativeqc::runtime::DeviceResourceScope> resource_scope;
  generativeqc::api::PreparedPublication publication(*batch->plan);
  std::fill(batch->precision_work.begin(), batch->precision_work.end(), std::nullopt);
  std::fill(batch->initial_guesses.begin(), batch->initial_guesses.end(), std::nullopt);
  std::fill(batch->last_fock_builds.begin(), batch->last_fock_builds.end(), 0);
  // Revoke host records before method invalidation or argument rejection can
  // return. A failed replay must not expose diagnostics from the previous run.
  std::fill(batch->precision.begin(), batch->precision.end(), std::nullopt);
  std::fill(batch->incremental_direct_jk.begin(), batch->incremental_direct_jk.end(), std::nullopt);
  std::fill(batch->scf_diagnostics.begin(), batch->scf_diagnostics.end(), std::nullopt);
  std::fill(batch->spin_squared.begin(), batch->spin_squared.end(), std::nullopt);
  std::fill(batch->gfn2_periodic_energy_diagnostics.begin(),
            batch->gfn2_periodic_energy_diagnostics.end(), std::nullopt);
  std::fill(batch->ks_diagnostics.begin(), batch->ks_diagnostics.end(), std::nullopt);
  std::fill(batch->dispersion.begin(), batch->dispersion.end(), std::nullopt);
  std::fill(batch->gfn2_scc_states.begin(), batch->gfn2_scc_states.end(), std::nullopt);
  for (auto& pf : batch->external_point_forces) pf.clear();
  for (auto& mc : batch->mulliken_charges) mc.clear();
  std::fill(batch->qmmm_result_available.begin(), batch->qmmm_result_available.end(), 0u);
  // Method-owned tokens must follow the same invalidation boundary as the
  // cached diagnostics, including malformed descriptors and output counts.
  try {
    resource_scope.emplace(batch->resource_ledger);
    batch->plan->invalidate_result();
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
  if (results == nullptr) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const std::uint32_t system_count = generativeqc_batch_get_system_count(batch);
  if (result_count != system_count || ((inputs == nullptr) != (input_count == 0)) ||
      (inputs != nullptr && input_count != system_count) ||
      ((stresses == nullptr) != (stress_count == 0)) ||
      (stresses != nullptr && stress_count != system_count)) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  for (std::uint32_t i = 0; i < result_count; ++i) {
    if (!generativeqc::api::valid_descriptor(&results[i])) {
      return GENERATIVEQC_STATUS_ABI_MISMATCH;
    }
  }
  if (stresses != nullptr) {
    for (std::uint32_t i = 0; i < stress_count; ++i) {
      if (!generativeqc::api::valid_descriptor(&stresses[i])) {
        return GENERATIVEQC_STATUS_ABI_MISMATCH;
      }
      const auto props = batch->plan->supported_properties(i);
      if (!props.has_value() || (*props & GENERATIVEQC_PROPERTY_STRESS) == 0u) {
        batch->context->last_detail =
            "prepared batch does not support periodic Cauchy stress for all items";
        return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
      }
    }
  }
  if (inputs != nullptr) {
    for (std::uint32_t i = 0; i < input_count; ++i) {
      if (!generativeqc::api::valid_descriptor(&inputs[i])) {
        return GENERATIVEQC_STATUS_ABI_MISMATCH;
      }
    }
  }

  try {
    auto host_workspace =
        batch->host_lease ? batch->host_lease->use_workspace() : std::unique_lock<std::mutex>{};
    generativeqc::methods::Coordinates coordinates;
    if (inputs != nullptr) {
      coordinates.resize(system_count);
      for (std::uint32_t i = 0; i < system_count; ++i) {
        if (inputs[i].coordinates == nullptr && inputs[i].coordinate_count == 0) {
          continue;
        }
        if (inputs[i].coordinates == nullptr) {
          // Preserve item-level failure isolation for a malformed coordinate
          // payload without rejecting structurally valid neighboring systems.
          coordinates[i] = std::vector<double>{std::numeric_limits<double>::quiet_NaN()};
          continue;
        }
        coordinates[i] = std::vector<double>(inputs[i].coordinates,
                                             inputs[i].coordinates + inputs[i].coordinate_count);
      }
    }

    // All omitted force buffers request a true energy-only replay. The legacy
    // entry retains its whole-fleet schedule for mixed outputs; the selective
    // bridge requests only the indicated slots. Both validate buffers below.
    const bool compute_forces = std::any_of(results, results + result_count, [](const auto& item) {
      return item.forces != nullptr || item.force_count != 0;
    });
    if (batch->cuda_ks_host_budgeted && ((compute_forces && !batch->cuda_ks_host_force_admitted) ||
                                         execution == BatchExecution::DenseHessianReference)) {
      batch->context->last_detail = "derivative replay is outside the admitted CUDA KS host budget";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    if (compute_forces && batch->cpu_direct_host_properties &&
        !(batch->cpu_direct_host_properties & GENERATIVEQC_PROPERTY_FORCES)) {
      batch->context->last_detail =
          "force replay is outside the admitted Direct CPU KS host budget";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    std::optional<generativeqc::dft::CudaKsHessianReferenceScope> hessian_reference;
    if (execution == BatchExecution::DenseHessianReference) {
      const auto& lifecycle = batch->plan->execution_lifecycle();
      if (!batch->resource_ledger || system_count != 1 || inputs || compute_forces ||
          lifecycle.state() != generativeqc::runtime::CompiledExecutionState::Bound ||
          lifecycle.warmed()) {
        batch->context->last_detail =
            "CUDA dense Hessian reference requires a fresh, budgeted single-system energy solve";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      hessian_reference.emplace();
    }
    if (compute_forces && batch->cpu_hessian_host_properties &&
        !(batch->cpu_hessian_host_properties & GENERATIVEQC_PROPERTY_FORCES)) {
      batch->context->last_detail = "force replay is outside the admitted CPU Hessian host budget";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    if (!generativeqc::api::cpu_df_host_replay_allowed(batch->cpu_df_host_properties,
                                                       compute_forces)) {
      batch->context->last_detail = "replay is outside the admitted CPU DF KS host budget";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    std::vector<generativeqc::methods::BatchItemResult> native;
    if (execution == BatchExecution::SelectedForces) {
      // The additive bridge uses the existing output descriptors as per-item
      // work requests. Keep the legacy whole-fleet ABI schedule unchanged.
      std::vector<std::uint8_t> requests(system_count);
      for (std::uint32_t i = 0; i < system_count; ++i)
        requests[i] = results[i].forces != nullptr || results[i].force_count != 0;
      native = batch->plan->execute_selected_forces(coordinates, requests);
    } else if (stresses != nullptr) {
      native = batch->plan->execute_periodic(coordinates, compute_forces, true);
    } else {
      native = batch->plan->execute(coordinates, compute_forces);
    }
    if (native.size() != system_count) {
      return GENERATIVEQC_STATUS_INTERNAL_ERROR;
    }
    for (std::uint32_t i = 0; i < system_count; ++i) {
      generativeqc_batch_item_result_descriptor& output = results[i];
      generativeqc::methods::BatchItemResult& item = native[i];
      if (!item.detail.empty() && batch->context->last_detail.empty())
        batch->context->last_detail = "batch item " + std::to_string(i) + ": " + item.detail;
      if (item.status == GENERATIVEQC_STATUS_SUCCESS ||
          item.status == GENERATIVEQC_STATUS_NOT_CONVERGED ||
          (item.status == GENERATIVEQC_STATUS_NUMERICAL_FAILURE &&
           item.calculation.ks_diagnostic)) {
        batch->ks_diagnostics[i] = std::move(item.calculation.ks_diagnostic);
        if (item.calculation.preliminary_guess.requested_kind)
          batch->initial_guesses[i] = item.calculation.preliminary_guess;
        batch->precision[i] = item.calculation.precision;
        batch->incremental_direct_jk[i] = item.calculation.incremental_direct_jk;
        if (item.calculation.physical_residual_rms)
          batch->scf_diagnostics[i] = generativeqc_scf_diagnostic{
              sizeof(generativeqc_scf_diagnostic), GENERATIVEQC_ABI_VERSION,
              item.calculation.convergence.residual_rms, *item.calculation.physical_residual_rms};
      }
      // A retry-aware owner publishes only its complete execution-local total.
      // Missing work must not fall through to a successful attempt's count.
      // Legacy owners still require the final census and no discarded attempt.
      const auto& work = item.calculation.precision_work;
      const bool counted_cuda_ks = item.calculation.executed_backend == GENERATIVEQC_BACKEND_CUDA &&
                                   batch->ks_diagnostics[i].has_value() && work.complete &&
                                   work.operator_inventory_complete;
      if (item.target_fock_work) {
        batch->last_fock_builds[i] = item.target_fock_work->total().value_or(0);
      } else if (!item.warm_start_fallback &&
                 (item.calculation.executed_backend == GENERATIVEQC_BACKEND_CPU_REFERENCE ||
                  counted_cuda_ks)) {
        batch->last_fock_builds[i] = item.calculation.fock_builds;
      }
      const std::uint32_t required_forces = batch->atom_counts[i] * 3;
      const bool omit_forces = output.forces == nullptr && output.force_count == 0;
      const bool valid_force_buffer =
          omit_forces || (output.forces != nullptr && output.force_count >= required_forces);
      output.status = valid_force_buffer ? item.status : GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      if (valid_force_buffer && item.status != GENERATIVEQC_STATUS_SUCCESS && !item.detail.empty())
        batch->item_failure_details[i] = std::move(item.detail);
      if (output.status == GENERATIVEQC_STATUS_SUCCESS) {
        batch->dispersion[i] = std::move(item.calculation.dispersion);
        if (item.calculation.convergence.converged && item.calculation.spin_squared.has_value())
          batch->spin_squared[i] = *item.calculation.spin_squared;
        if (item.calculation.convergence.converged &&
            item.calculation.gfn2_periodic_energy_diagnostic.has_value())
          batch->gfn2_periodic_energy_diagnostics[i] =
              *item.calculation.gfn2_periodic_energy_diagnostic;
        if (!item.calculation.mulliken_charges.empty() ||
            !item.calculation.external_point_forces.empty()) {
          batch->mulliken_charges[i] = std::move(item.calculation.mulliken_charges);
          batch->external_point_forces[i] = std::move(item.calculation.external_point_forces);
          batch->qmmm_result_available[i] = 1u;
        }
      }
      if (output.status == GENERATIVEQC_STATUS_SUCCESS ||
          output.status == GENERATIVEQC_STATUS_NOT_CONVERGED) {
        batch->precision_work[i] = std::move(item.calculation.precision_work);
      }
      if (item.gfn2_scc_state) {
        batch->gfn2_scc_states[i] = *item.gfn2_scc_state;
      }
      if ((batch->flags & GENERATIVEQC_BATCH_ENABLE_WARM_STARTS) != 0) {
        output.warm_start_used = item.warm_start_used ? 1 : 0;
        output.warm_start_fallback = item.warm_start_fallback ? 1 : 0;
      }
      if (output.status != GENERATIVEQC_STATUS_SUCCESS &&
          output.status != GENERATIVEQC_STATUS_NOT_CONVERGED)
        continue;
      output.energy = item.calculation.energy;
      output.iterations = item.calculation.convergence.iterations;
      output.energy_change = item.calculation.convergence.energy_change;
      output.density_rms = item.calculation.convergence.residual_rms;
      output.converged = item.calculation.convergence.converged ? 1 : 0;
      output.executed_backend = item.calculation.executed_backend;
      output.bucket_id = static_cast<std::uint32_t>(item.bucket_id);
      output.warm_start_used = item.warm_start_used ? 1 : 0;
      output.warm_start_fallback = item.warm_start_fallback ? 1 : 0;
      if (!omit_forces && item.status == GENERATIVEQC_STATUS_SUCCESS) {
        std::copy(item.calculation.forces.begin(), item.calculation.forces.end(), output.forces);
      }
      if (stresses != nullptr && item.status == GENERATIVEQC_STATUS_SUCCESS) {
        if (!item.calculation.stress.has_value()) {
          output.status = GENERATIVEQC_STATUS_INTERNAL_ERROR;
          continue;
        }
        std::copy(item.calculation.stress->begin(), item.calculation.stress->end(),
                  stresses[i].stress);
      }
    }
    publication.commit();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_batch_execute(generativeqc_batch* batch,
                                               const generativeqc_batch_input_descriptor* inputs,
                                               uint32_t input_count,
                                               generativeqc_batch_item_result_descriptor* results,
                                               uint32_t result_count) {
  return execute_batch(batch, inputs, input_count, results, result_count, BatchExecution::Standard);
}

generativeqc_status generativeqc_batch_execute_periodic_v1(
    generativeqc_batch* batch, const generativeqc_batch_input_descriptor* inputs,
    uint32_t input_count, generativeqc_batch_item_result_descriptor* results, uint32_t result_count,
    generativeqc_periodic_stress_v1* stresses, uint32_t stress_count) {
  return execute_batch(batch, inputs, input_count, results, result_count, BatchExecution::Standard,
                       stresses, stress_count);
}

/** Private additive bridge for Python/native KS mixed force consumers. NULL/0
 * force storage requests only energy for that slot; requested forces remain
 * subject to the prepared native capability. Uses the same invalidation,
 * diagnostics and publication transaction as the legacy batch entry point. */
generativeqc_status generativeqc_ks_batch_execute_selected_forces_v1(
    generativeqc_batch* batch, const generativeqc_batch_input_descriptor* inputs,
    uint32_t input_count, generativeqc_batch_item_result_descriptor* results,
    uint32_t result_count) {
  return execute_batch(batch, inputs, input_count, results, result_count,
                       BatchExecution::SelectedForces);
}

/** Private resource-planned SCF entry point for the dense CUDA Hessian.
 * Reuse ordinary batch validation and publication; only optional source
 * admission changes. No process-global setting or retained replay flag. */
generativeqc_status generativeqc_ks_batch_execute_hessian_reference_v1(
    generativeqc_batch* batch, const generativeqc_batch_input_descriptor* inputs,
    uint32_t input_count, generativeqc_batch_item_result_descriptor* results,
    uint32_t result_count) {
  return execute_batch(batch, inputs, input_count, results, result_count,
                       BatchExecution::DenseHessianReference);
}

generativeqc_status generativeqc_batch_get_precision_provenance(
    const generativeqc_batch* batch, uint32_t index, generativeqc_precision_provenance* out) {
  if (batch == nullptr || index >= batch->precision.size()) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> context_lock(batch->context->mutex);
  if (!batch->precision[index].has_value()) return GENERATIVEQC_STATUS_PRECISION_UNAVAILABLE;
  return generativeqc::api::copy_precision_provenance(*batch->precision[index], out);
}

generativeqc_status generativeqc_batch_get_incremental_direct_jk_diagnostic(
    const generativeqc_batch* batch, uint32_t index,
    generativeqc_incremental_direct_jk_diagnostic* out) {
  if (batch == nullptr || index >= batch->incremental_direct_jk.size()) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> context_lock(batch->context->mutex);
  if (!batch->incremental_direct_jk[index].has_value()) {
    return GENERATIVEQC_STATUS_PRECISION_UNAVAILABLE;
  }
  return generativeqc::api::copy_incremental_direct_jk_diagnostic(
      *batch->incremental_direct_jk[index], out);
}

generativeqc_status generativeqc_batch_get_precision_work(
    const generativeqc_batch* batch, uint32_t index, uint32_t detail_version,
    generativeqc_precision_work_detail* out, generativeqc_precision_work_event* events,
    uint32_t event_capacity, generativeqc_precision_operator_record* operators,
    uint32_t operator_capacity) {
  if (batch == nullptr || index >= batch->precision_work.size()) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> context_lock(batch->context->mutex);
  if (!batch->precision_work[index].has_value()) return GENERATIVEQC_STATUS_PRECISION_UNAVAILABLE;
  return generativeqc::api::copy_precision_work(*batch->precision_work[index], detail_version, out,
                                                events, event_capacity, operators,
                                                operator_capacity);
}

generativeqc_status generativeqc_batch_get_last_fock_builds(const generativeqc_batch* batch,
                                                            uint32_t index, uint64_t* builds) {
  if (!batch || !builds || index >= batch->last_fock_builds.size())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  std::lock_guard<std::recursive_mutex> context_lock(batch->context->mutex);
  *builds = batch->last_fock_builds[index];
  return *builds ? GENERATIVEQC_STATUS_SUCCESS : GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
}

generativeqc_status generativeqc_batch_set_external_electrostatics_v1(
    generativeqc_batch* batch, uint32_t item_index,
    const generativeqc_external_electrostatics_descriptor_v1* descriptor) {
  if (!batch || item_index >= batch->atom_counts.size()) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> context_lock(batch->context->mutex);
  batch->context->last_detail.clear();
  auto* capability =
      dynamic_cast<generativeqc::methods::BatchExternalElectrostaticsControls*>(batch->plan.get());
  if (!capability) {
    batch->context->last_detail =
        "prepared batch does not support updating external electrostatics";
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }
  if (!descriptor) {
    try {
      capability->set_item_external_electrostatics(item_index, {});
      return GENERATIVEQC_STATUS_SUCCESS;
    } catch (...) {
      return generativeqc::api::map_exception(&batch->context->last_detail);
    }
  }
  if (!generativeqc::api::valid_descriptor(descriptor)) {
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (descriptor->point_count == 0) {
    if (descriptor->point_xyz_bohr != nullptr || descriptor->point_charges != nullptr) {
      batch->context->last_detail =
          "zero point_count requires NULL point coordinate and charge pointers";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
  } else if (descriptor->point_xyz_bohr == nullptr || descriptor->point_charges == nullptr) {
    batch->context->last_detail =
        "positive point_count requires non-NULL point coordinates and charges";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  try {
    generativeqc::core::ExternalElectrostatics ext;
    ext.point_charges.reserve(descriptor->point_count);
    for (std::size_t i = 0; i < descriptor->point_count; ++i) {
      const double x = descriptor->point_xyz_bohr[3 * i + 0];
      const double y = descriptor->point_xyz_bohr[3 * i + 1];
      const double z = descriptor->point_xyz_bohr[3 * i + 2];
      const double q = descriptor->point_charges[i];
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(q)) {
        batch->context->last_detail = "external point charge has nonfinite coordinate or charge";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      ext.point_charges.push_back({{x, y, z}, q});
    }
    const std::size_t natoms = batch->atom_counts[item_index];
    if (descriptor->periodic_mm_shift_hartree != nullptr) {
      ext.periodic_mm_shift.assign(descriptor->periodic_mm_shift_hartree,
                                   descriptor->periodic_mm_shift_hartree + natoms);
      for (double v : ext.periodic_mm_shift) {
        if (!std::isfinite(v)) {
          batch->context->last_detail = "periodic MM shift contains nonfinite value";
          return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        }
      }
    }
    if (descriptor->periodic_image_response_hartree != nullptr) {
      ext.periodic_image_response.assign(descriptor->periodic_image_response_hartree,
                                         descriptor->periodic_image_response_hartree +
                                             natoms * natoms);
      for (double v : ext.periodic_image_response) {
        if (!std::isfinite(v)) {
          batch->context->last_detail = "periodic image-response matrix contains nonfinite value";
          return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        }
      }
      constexpr double kImageResponseSymmetryTol = 1.0e-8;
      for (std::size_t i = 0; i < natoms; ++i) {
        for (std::size_t j = i + 1; j < natoms; ++j) {
          const double aij = ext.periodic_image_response[i * natoms + j];
          const double aji = ext.periodic_image_response[j * natoms + i];
          const double q_aij = 0.25 * aij;
          const double q_aji = 0.25 * aji;
          const double q_scale = 0.25 + std::max(std::abs(q_aij), std::abs(q_aji));
          if (std::abs(q_aij - q_aji) > kImageResponseSymmetryTol * q_scale) {
            batch->context->last_detail = "periodic image-response matrix must be symmetric";
            return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
          }
          const double avg = 0.5 * aij + 0.5 * aji;
          if (!std::isfinite(avg)) {
            batch->context->last_detail =
                "periodic image-response matrix symmetric average overflowed";
            return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
          }
          ext.periodic_image_response[i * natoms + j] = avg;
          ext.periodic_image_response[j * natoms + i] = avg;
        }
      }
    }
    capability->set_item_external_electrostatics(item_index, std::move(ext));
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_batch_get_qmmm_result_v1(
    const generativeqc_batch* batch, uint32_t item_index,
    generativeqc_qmmm_result_descriptor_v1* out) {
  if (!batch || !out || item_index >= batch->qmmm_result_available.size()) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (!generativeqc::api::valid_descriptor(out)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if ((!out->point_forces_hartree_bohr && out->point_force_capacity != 0) ||
      (!out->mulliken_charges && out->mulliken_charge_capacity != 0)) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  std::lock_guard<std::recursive_mutex> context_lock(batch->context->mutex);
  if (!batch->qmmm_result_available[item_index]) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  const auto& pforces = batch->external_point_forces[item_index];
  const auto& mcharges = batch->mulliken_charges[item_index];
  const std::size_t pf_count = pforces.size();
  const std::size_t q_count = mcharges.size();
  if ((out->point_forces_hartree_bohr && out->point_force_capacity < pf_count) ||
      (out->mulliken_charges && out->mulliken_charge_capacity < q_count)) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  out->point_force_count = pf_count;
  out->mulliken_charge_count = q_count;
  if (out->point_forces_hartree_bohr && pf_count > 0) {
    std::copy(pforces.begin(), pforces.end(), out->point_forces_hartree_bohr);
  }
  if (out->mulliken_charges && q_count > 0) {
    std::copy(mcharges.begin(), mcharges.end(), out->mulliken_charges);
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}

}  // extern "C"
