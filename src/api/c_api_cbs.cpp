#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <vector>

#include "api/device_resources.hpp"
#include "api/error.hpp"
#include "api/handles.hpp"
#include "generativeqc/cbs_execution.h"
#include "runtime/bounded_workspace.hpp"
#include "runtime/resource_ledger.hpp"

extern "C" generativeqc_status generativeqc_calculation_get_cc_precision_v1(
    const generativeqc_calculation*, std::uint64_t*, std::uint32_t);
extern "C" generativeqc_status generativeqc_calculation_get_df_response_v1(
    const generativeqc_calculation*, std::uint64_t*, std::uint32_t, double*, std::uint32_t);
extern "C" generativeqc_status generativeqc_calculation_gradient_precision_v3(
    const generativeqc_calculation*, std::uint64_t*, std::uint32_t);

namespace {

constexpr std::size_t kCompositeBlocks = 4;
constexpr std::size_t kRoleBlocks = 6;
constexpr std::size_t kPublishedBlocks = kCompositeBlocks + kRoleBlocks;

struct PrecisionWorkRows {
  std::vector<generativeqc_precision_work_event> events;
  std::vector<generativeqc_precision_operator_record> operators;
};

bool is_hf(generativeqc_method method) {
  return method == GENERATIVEQC_METHOD_RHF || method == GENERATIVEQC_METHOD_UHF;
}

bool same_hamiltonian(const generativeqc::core::System& left,
                      const generativeqc::core::System& right) {
  return left.charge == right.charge && left.multiplicity == right.multiplicity &&
         left.electron_count == right.electron_count &&
         left.basis_representation == right.basis_representation &&
         std::ranges::equal(left.atoms, right.atoms,
                            [](const auto& first, const auto& second) {
                              return first.atomic_number == second.atomic_number &&
                                     first.position == second.position &&
                                     first.ecp_core == second.ecp_core;
                            }) &&
         std::ranges::is_permutation(left.ecp_terms, right.ecp_terms);
}

template <class Diagnostic, class Getter>
generativeqc_status copy_optional_diagnostic(const generativeqc_calculation* owner, Getter getter,
                                             Diagnostic& diagnostic) {
  diagnostic.struct_size = sizeof(diagnostic);
  diagnostic.abi_version = GENERATIVEQC_ABI_VERSION;
  const auto status = getter(owner, &diagnostic);
  if (status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED ||
      status == GENERATIVEQC_STATUS_PRECISION_UNAVAILABLE) {
    diagnostic = {};
    return GENERATIVEQC_STATUS_SUCCESS;
  }
  return status;
}

generativeqc_status copy_group_diagnostics(const generativeqc_calculation* owner,
                                           generativeqc_cbs_group_diagnostic_v1& diagnostic,
                                           PrecisionWorkRows& precision_work) {
  for (const auto status : {
           copy_optional_diagnostic(owner, generativeqc_calculation_get_correlation_diagnostic,
                                    diagnostic.primary_correlation),
           copy_optional_diagnostic(owner, generativeqc_calculation_get_mp2_component_diagnostic_v1,
                                    diagnostic.mp2_companion),
           copy_optional_diagnostic(owner, generativeqc_calculation_get_cc_performance_diagnostic,
                                    diagnostic.cc_performance),
           copy_optional_diagnostic(owner, generativeqc_calculation_get_scf_diagnostic,
                                    diagnostic.scf),
           copy_optional_diagnostic(owner, generativeqc_calculation_get_initial_guess_diagnostic,
                                    diagnostic.initial_guess),
           copy_optional_diagnostic(owner, generativeqc_calculation_get_precision_provenance,
                                    diagnostic.precision),
           copy_optional_diagnostic(owner,
                                    generativeqc_calculation_get_incremental_direct_jk_diagnostic,
                                    diagnostic.incremental_direct_jk),
       }) {
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
  }

  diagnostic.precision_work.struct_size = sizeof(diagnostic.precision_work);
  diagnostic.precision_work.abi_version = GENERATIVEQC_ABI_VERSION;
  diagnostic.precision_work_status = generativeqc_calculation_get_precision_work(
      owner, GENERATIVEQC_PRECISION_WORK_DETAIL_VERSION, &diagnostic.precision_work, nullptr, 0,
      nullptr, 0);
  if (diagnostic.precision_work_status == GENERATIVEQC_STATUS_SUCCESS) {
    precision_work.events.resize(diagnostic.precision_work.event_count);
    precision_work.operators.resize(diagnostic.precision_work.operator_count);
    for (auto& event : precision_work.events) {
      event.struct_size = sizeof(event);
      event.abi_version = GENERATIVEQC_ABI_VERSION;
    }
    for (auto& record : precision_work.operators) {
      record.struct_size = sizeof(record);
      record.abi_version = GENERATIVEQC_ABI_VERSION;
    }
    if (!precision_work.events.empty() || !precision_work.operators.empty()) {
      diagnostic.precision_work_status = generativeqc_calculation_get_precision_work(
          owner, GENERATIVEQC_PRECISION_WORK_DETAIL_VERSION, &diagnostic.precision_work,
          precision_work.events.empty() ? nullptr : precision_work.events.data(),
          static_cast<std::uint32_t>(precision_work.events.size()),
          precision_work.operators.empty() ? nullptr : precision_work.operators.data(),
          static_cast<std::uint32_t>(precision_work.operators.size()));
    }
  }
  if (diagnostic.precision_work_status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED ||
      diagnostic.precision_work_status == GENERATIVEQC_STATUS_PRECISION_UNAVAILABLE) {
    diagnostic.precision_work = {};
    precision_work.events.clear();
    precision_work.operators.clear();
  } else if (diagnostic.precision_work_status != GENERATIVEQC_STATUS_SUCCESS) {
    return static_cast<generativeqc_status>(diagnostic.precision_work_status);
  }

  diagnostic.cc_precision_status = generativeqc_calculation_get_cc_precision_v1(
      owner, diagnostic.cc_precision,
      static_cast<std::uint32_t>(std::size(diagnostic.cc_precision)));
  if (diagnostic.cc_precision_status != GENERATIVEQC_STATUS_SUCCESS &&
      diagnostic.cc_precision_status != GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
      diagnostic.cc_precision_status != GENERATIVEQC_STATUS_PRECISION_UNAVAILABLE)
    return static_cast<generativeqc_status>(diagnostic.cc_precision_status);
  if (diagnostic.cc_precision_status != GENERATIVEQC_STATUS_SUCCESS)
    std::ranges::fill(diagnostic.cc_precision, 0);

  diagnostic.df_response_status = generativeqc_calculation_get_df_response_v1(
      owner, diagnostic.df_response_counters,
      static_cast<std::uint32_t>(std::size(diagnostic.df_response_counters)),
      diagnostic.df_response_seconds,
      static_cast<std::uint32_t>(std::size(diagnostic.df_response_seconds)));
  if (diagnostic.df_response_status != GENERATIVEQC_STATUS_SUCCESS &&
      diagnostic.df_response_status != GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
      diagnostic.df_response_status != GENERATIVEQC_STATUS_PRECISION_UNAVAILABLE)
    return static_cast<generativeqc_status>(diagnostic.df_response_status);
  if (diagnostic.df_response_status != GENERATIVEQC_STATUS_SUCCESS) {
    std::ranges::fill(diagnostic.df_response_counters, 0);
    std::ranges::fill(diagnostic.df_response_seconds, 0.0);
  }

  diagnostic.gradient_precision_status = generativeqc_calculation_gradient_precision_v3(
      owner, diagnostic.gradient_precision,
      static_cast<std::uint32_t>(std::size(diagnostic.gradient_precision)));
  if (diagnostic.gradient_precision_status != GENERATIVEQC_STATUS_SUCCESS &&
      diagnostic.gradient_precision_status != GENERATIVEQC_STATUS_NOT_IMPLEMENTED &&
      diagnostic.gradient_precision_status != GENERATIVEQC_STATUS_PRECISION_UNAVAILABLE)
    return static_cast<generativeqc_status>(diagnostic.gradient_precision_status);
  if (diagnostic.gradient_precision_status != GENERATIVEQC_STATUS_SUCCESS)
    std::ranges::fill(diagnostic.gradient_precision, 0);

  return GENERATIVEQC_STATUS_SUCCESS;
}

void copy_context_detail(generativeqc_context* destination, generativeqc_context& source) {
  destination->last_detail = std::move(source.last_detail);
}

}  // namespace

extern "C" generativeqc_status generativeqc_cbs_execute_v1(
    generativeqc_context* context, const generativeqc_cbs_execution_descriptor_v1* descriptor,
    generativeqc_cbs_execution_result_v1* output) {
  using namespace generativeqc;
  constexpr auto energy_only = GENERATIVEQC_PROPERTY_ENERGY;
  constexpr auto energy_and_forces = GENERATIVEQC_PROPERTY_ENERGY | GENERATIVEQC_PROPERTY_FORCES;
  if (!context || !descriptor || !output) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!api::valid_descriptor(descriptor) || !api::valid_descriptor(output))
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if (!descriptor->schedule || !descriptor->extrapolation || !descriptor->groups ||
      (descriptor->properties != energy_only && descriptor->properties != energy_and_forces) ||
      descriptor->group_count == 0 || descriptor->group_count > 3)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  for (const auto& group : output->groups) {
    if (group.precision_work_events || group.precision_work_operators)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  std::lock_guard<std::recursive_mutex> lock(context->mutex);
  try {
    generativeqc_cbs_schedule_v1 schedule{};
    schedule.struct_size = sizeof(schedule);
    schedule.abi_version = GENERATIVEQC_ABI_VERSION;
    auto status = generativeqc_cbs_schedule_query_v1(descriptor->schedule,
                                                     descriptor->extrapolation, &schedule);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    if (schedule.group_count != descriptor->group_count || schedule.group_count > 3 ||
        !descriptor->groups[0].system)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

    const auto& reference = descriptor->groups[0].system->data;
    if ((reference.multiplicity == 1) != (descriptor->schedule->spin_channels == 1))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    const bool cpu_unrestricted_correlation_fit =
        descriptor->schedule->fitted && !descriptor->schedule->fitted_reference &&
        descriptor->schedule->spin_channels == 2 &&
        context->state.executed_backend == core::kCpuReferenceBackend;
    if (descriptor->schedule->fitted && context->state.executed_backend != core::kCudaBackend &&
        !cpu_unrestricted_correlation_fit)
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    if (context->state.executed_backend != core::kCpuReferenceBackend &&
        context->state.executed_backend != core::kCudaBackend)
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;

    for (std::uint32_t slot = 0; slot < schedule.group_count; ++slot) {
      const auto& input = descriptor->groups[slot];
      const auto& group = schedule.groups[slot];
      if (!input.system || !input.method || group.basis_slot != slot || group.component_count < 2 ||
          group.component_count > 3)
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      if (!api::valid_descriptor(input.method) ||
          !methods::detail::valid_method_descriptor_layout(*input.method))
        return GENERATIVEQC_STATUS_ABI_MISMATCH;
      if (input.method->method != group.components[0].method ||
          input.method->density_fitting_mode != group.density_fitting ||
          input.method->ccsd_frozen_core != descriptor->groups[0].method->ccsd_frozen_core ||
          (descriptor->schedule->fitted && !input.method->density_fitting_auxiliary_basis) ||
          !api::valid_system_roles(*input.system, *input.method, context->state.executed_backend) ||
          !same_hamiltonian(reference, input.system->data))
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }

    const bool forces = descriptor->properties == energy_and_forces;
    const auto coordinates = forces ? runtime::size_mul(reference.atoms.size(), 3) : 0;
    if (coordinates > std::numeric_limits<std::uint32_t>::max())
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    const auto output_count = runtime::size_mul(kPublishedBlocks, coordinates);
    const auto output_bytes = runtime::size_mul(output_count, sizeof(double));
    const auto staging_count = runtime::size_mul(kPublishedBlocks + kCompositeBlocks, coordinates);
    const auto staging_bytes = runtime::size_mul(staging_count, sizeof(double));
    if (forces
            ? (!output->force_blocks || output->force_capacity < output_count ||
               runtime::ranges_overlap(output, sizeof(*output), output->force_blocks, output_bytes))
            : (output->force_blocks || output->force_capacity))
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    if (staging_bytes > descriptor->maximum_staging_bytes) return GENERATIVEQC_STATUS_OUT_OF_MEMORY;

    std::vector<double> staged_forces(output_count);
    generativeqc_cbs_execution_result_v1 completed{};
    completed.struct_size = sizeof(completed);
    completed.abi_version = GENERATIVEQC_ABI_VERSION;
    completed.force_blocks = output->force_blocks;
    completed.force_capacity = output->force_capacity;
    completed.staging_bytes = staging_bytes;
    completed.group_count = schedule.group_count;
    std::array<PrecisionWorkRows, 3> precision_work_rows;

    generativeqc_cbs_observables_v1 observables{};
    observables.struct_size = sizeof(observables);
    observables.abi_version = GENERATIVEQC_ABI_VERSION;
    observables.force_count = coordinates;
    const auto role_pointer = [&](std::size_t role) -> double* {
      return forces ? staged_forces.data() + (kCompositeBlocks + role) * coordinates : nullptr;
    };
    std::uint32_t covered_roles = 0;

    // Bind a shared CUDA device-resource ledger across all sequential basis
    // groups so nested per-group prepare/execute scopes preserve the true
    // transaction-wide peak and allocation counters while each group still
    // releases its live device bytes to zero before the next group prepares.
    std::optional<runtime::DeviceResourceScope> resource_scope;
    if (descriptor->device_resources) {
      const auto& resource_owner = api::device_resource_owner(descriptor->device_resources);
      if (!resource_owner) {
        context->last_detail = "CBS device-resource ledger has no live owner";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      if (context->state.executed_backend != core::kCudaBackend) {
        context->last_detail = "CBS device-resource ledger requires CUDA backend";
        return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
      }
      if (context->state.device_id != resource_owner->device) {
        context->last_detail = "CBS device-resource ledger device does not match execution context";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      resource_scope.emplace(resource_owner);
    }

    for (std::uint32_t slot = 0; slot < schedule.group_count; ++slot) {
      const auto started = std::chrono::steady_clock::now();
      const auto& input = descriptor->groups[slot];
      const auto& group = schedule.groups[slot];
      generativeqc_context group_context{};
      group_context.state = context->state;
      group_context.state.workspace.reset();

      generativeqc_calculation* raw_owner{};
      status = descriptor->device_resources
                   ? generativeqc_calculation_prepare_with_device_resources(
                         &group_context, input.system, input.method, descriptor->device_resources,
                         &raw_owner)
                   : generativeqc_calculation_prepare(&group_context, input.system, input.method,
                                                      &raw_owner);
      std::unique_ptr<generativeqc_calculation, decltype(&generativeqc_calculation_destroy)> owner(
          raw_owner, generativeqc_calculation_destroy);
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        copy_context_detail(context, group_context);
        return status;
      }

      std::array<generativeqc_result_descriptor, 3> results{};
      generativeqc_result_descriptor* hf{};
      generativeqc_result_descriptor* mp2{};
      for (std::uint32_t index = 0; index < group.component_count; ++index) {
        const auto& component = group.components[index];
        if (!component.role_mask || (component.role_mask & ~0x3fU) ||
            (covered_roles & component.role_mask))
          return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        const auto first_role = static_cast<std::size_t>(std::countr_zero(component.role_mask));
        auto& result = results[index];
        result.struct_size = sizeof(result);
        result.abi_version = GENERATIVEQC_ABI_VERSION;
        result.force_count = static_cast<std::uint32_t>(coordinates);
        result.forces = role_pointer(first_role);
        if (index != 0) {
          if (is_hf(component.method)) {
            if (hf) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
            hf = &result;
          } else {
            if (mp2) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
            mp2 = &result;
          }
        }
      }

      status = generativeqc_calculation_execute_components_v1(owner.get(), &results[0], hf, mp2);
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        copy_context_detail(context, group_context);
        if (status == GENERATIVEQC_STATUS_NOT_CONVERGED && context->last_detail.empty()) {
          context->last_detail =
              std::string("CBS component ") +
              (is_hf(group.components[0].method)                       ? "SCF"
               : group.components[0].method == GENERATIVEQC_METHOD_MP2 ? "MP2"
                                                                       : "CCSD(T)") +
              " did not converge";
        }
        return status;
      }

      for (std::uint32_t index = 0; index < group.component_count; ++index) {
        const auto& result = results[index];
        const auto& component = group.components[index];
        if (!result.converged) {
          context->last_detail = std::string("CBS component ") +
                                 (is_hf(component.method)                       ? "SCF"
                                  : component.method == GENERATIVEQC_METHOD_MP2 ? "MP2"
                                                                                : "CCSD(T)") +
                                 " did not converge";
          return GENERATIVEQC_STATUS_NOT_CONVERGED;
        }
        if (result.executed_backend != context->state.executed_backend)
          return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
        for (std::size_t role = 0; role < kRoleBlocks; ++role) {
          if (!(component.role_mask & (1U << role))) continue;
          observables.energy[role] = result.energy;
          observables.forces[role] = role_pointer(role);
          if (forces && role != static_cast<std::size_t>(std::countr_zero(component.role_mask)))
            std::copy_n(result.forces, coordinates, role_pointer(role));
          completed.components[role] = {component.method,  slot,
                                        result.iterations, result.executed_backend,
                                        result.energy,     result.energy_change,
                                        result.density_rms};
        }
        covered_roles |= component.role_mask;
      }

      auto& group_diagnostic = completed.groups[slot];
      status = copy_group_diagnostics(owner.get(), group_diagnostic, precision_work_rows[slot]);
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        copy_context_detail(context, group_context);
        return status;
      }
      owner.reset();
      group_context.state.workspace.reset();
      group_diagnostic.elapsed_seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    }
    if (covered_roles != 0x3fU) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

    generativeqc_cbs_composition_v1 composition{};
    composition.struct_size = sizeof(composition);
    composition.abi_version = GENERATIVEQC_ABI_VERSION;
    composition.force_blocks = forces ? staged_forces.data() : nullptr;
    composition.force_capacity = forces ? kCompositeBlocks * coordinates : 0;
    status = generativeqc_cbs_compose_v1(descriptor->extrapolation, &observables, &composition);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::ranges::copy(composition.energy, completed.energy);

    std::array<std::unique_ptr<generativeqc_precision_work_event[]>, 3> event_storage;
    std::array<std::unique_ptr<generativeqc_precision_operator_record[]>, 3> operator_storage;
    for (std::uint32_t slot = 0; slot < schedule.group_count; ++slot) {
      auto& rows = precision_work_rows[slot];
      auto& diagnostic = completed.groups[slot];
      if (!rows.events.empty()) {
        event_storage[slot] =
            std::make_unique<generativeqc_precision_work_event[]>(rows.events.size());
        std::ranges::copy(rows.events, event_storage[slot].get());
        diagnostic.precision_work_events = event_storage[slot].get();
      }
      if (!rows.operators.empty()) {
        operator_storage[slot] =
            std::make_unique<generativeqc_precision_operator_record[]>(rows.operators.size());
        std::ranges::copy(rows.operators, operator_storage[slot].get());
        diagnostic.precision_work_operators = operator_storage[slot].get();
      }
    }
    if (forces) std::copy_n(staged_forces.data(), output_count, output->force_blocks);
    *output = completed;
    for (std::uint32_t slot = 0; slot < schedule.group_count; ++slot) {
      event_storage[slot].release();
      operator_storage[slot].release();
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return api::map_exception(&context->last_detail);
  }
}

extern "C" generativeqc_status generativeqc_cbs_execution_result_release_v1(
    generativeqc_cbs_execution_result_v1* result) {
  if (!result) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(result)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  for (auto& group : result->groups) {
    delete[] group.precision_work_events;
    delete[] group.precision_work_operators;
    group.precision_work_events = nullptr;
    group.precision_work_operators = nullptr;
  }
  return GENERATIVEQC_STATUS_SUCCESS;
}
