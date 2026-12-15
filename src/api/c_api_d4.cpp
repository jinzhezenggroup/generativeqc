#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

#include "api/error.hpp"
#include "api/handles.hpp"
#include "api/ks_dispersion.hpp"
#include "dft/dispersion/d4_runtime.hpp"
#include "dft/dispersion/d4_second_order.hpp"
#include "dft/dispersion/gcp_r2scan3c.hpp"
#include "generated_d4_derivative.hpp"
#include "generativeqc/generativeqc.h"

struct generativeqc_d4_batch {
  generativeqc_context* context{};
  std::unique_ptr<generativeqc::dft::dispersion::D4Plan> plan;
};

namespace {

generativeqc_status public_status(generativeqc::dft::dispersion::D4Status status) {
  using generativeqc::dft::dispersion::D4Status;
  switch (status) {
    case D4Status::success:
      return GENERATIVEQC_STATUS_SUCCESS;
    case D4Status::invalid_argument:
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    case D4Status::unsupported:
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    case D4Status::numerical_failure:
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
  }
  return GENERATIVEQC_STATUS_INTERNAL_ERROR;
}

generativeqc_status public_gcp_status(generativeqc::dft::dispersion::GCPStatus status) {
  using generativeqc::dft::dispersion::GCPStatus;
  switch (status) {
    case GCPStatus::success:
      return GENERATIVEQC_STATUS_SUCCESS;
    case GCPStatus::invalid_argument:
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    case GCPStatus::unsupported_element:
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    case GCPStatus::coincident_atoms:
    case GCPStatus::numerical_failure:
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
  }
  return GENERATIVEQC_STATUS_INTERNAL_ERROR;
}

bool profile_from_public(generativeqc_d4_profile value,
                         generativeqc::dft::dispersion::D4EEQProfile& profile) {
  using generativeqc::dft::dispersion::D4EEQProfile;
  if (value == GENERATIVEQC_D4_PROFILE_STANDARD_EEQ) {
    profile = D4EEQProfile::standard;
    return true;
  }
  if (value == GENERATIVEQC_D4_PROFILE_R2SCAN3C_EEQ) {
    profile = D4EEQProfile::r2scan3c;
    return true;
  }
  return false;
}

generativeqc_d4_profile public_profile(generativeqc::dft::dispersion::D4EEQProfile profile) {
  return profile == generativeqc::dft::dispersion::D4EEQProfile::r2scan3c
             ? GENERATIVEQC_D4_PROFILE_R2SCAN3C_EEQ
             : GENERATIVEQC_D4_PROFILE_STANDARD_EEQ;
}

}  // namespace

extern "C" {

const char* generativeqc_d4_table_sha256(void) {
  return generativeqc::dft::dispersion::kD4EEQTableSha256;
}

const char* generativeqc_d4_charge_parameter_sha256(void) {
  return generativeqc::dft::dispersion::kD4EEQChargeParameterSha256;
}

const char* generativeqc_d4_derivative_identity(void) {
  return ::generativeqc::generated::d4::kDerivativeLoweringIdentity;
}

const char* generativeqc_d4_provider_identity(void) {
  return generativeqc::dft::dispersion::kD4ProductionProviderIdentity;
}

const char* generativeqc_d4_scheduler_identity(void) {
  return generativeqc::dft::dispersion::kD4ProductionSchedulerIdentity;
}

generativeqc_status generativeqc_d4_batch_prepare(generativeqc_context* context,
                                                  const generativeqc_d4_system_descriptor* systems,
                                                  uint32_t system_count,
                                                  const generativeqc_d4_bj_eeq_descriptor* model,
                                                  generativeqc_d4_batch** batch) {
  if (!context || !systems || !system_count || !model || !batch)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  *batch = nullptr;
  if (!generativeqc::api::valid_descriptor(model)) return GENERATIVEQC_STATUS_ABI_MISMATCH;

  std::lock_guard<std::recursive_mutex> lock(context->mutex);
  try {
    generativeqc::dft::dispersion::D4EEQProfile profile{};
    if (!profile_from_public(model->profile, profile)) {
      context->last_detail = "production D4 requires an explicit supported EEQ profile";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    if (model->maximum_bytes == 0) {
      context->last_detail = "D4 maximum_bytes must be positive";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    const auto minimum_metadata = (std::uint64_t{system_count} + 1) * sizeof(std::uint32_t) +
                                  std::uint64_t{system_count} * sizeof(double);
    if (minimum_metadata > model->maximum_bytes) {
      context->last_detail = "D4 descriptor metadata exceeds maximum_bytes";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    }

    std::uint64_t total_atoms = 0;
    std::uint64_t maximum_atoms = 0;
    for (std::uint32_t system = 0; system < system_count; ++system) {
      const auto& input = systems[system];
      if (!generativeqc::api::valid_descriptor(&input)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
      if (!input.atom_count || !input.atomic_numbers || !input.coordinates ||
          !std::isfinite(input.total_charge)) {
        context->last_detail =
            "D4 systems require nonempty atomic numbers/coordinates and finite charge";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      if (!generativeqc::dft::dispersion::d4_runtime_atom_count_indexable(
              context->state.executed_backend, input.atom_count)) {
        context->last_detail = "D4 system exceeds the provider's atom indexing or workspace range";
        return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
      }
      total_atoms += input.atom_count;
      maximum_atoms = std::max(maximum_atoms, static_cast<std::uint64_t>(input.atom_count));
      if (total_atoms > std::numeric_limits<std::uint32_t>::max() ||
          total_atoms > std::numeric_limits<std::size_t>::max() / 3u) {
        context->last_detail = "D4 ragged fleet exceeds the public offset domain";
        return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
      }
    }
    // Admit the complete layout before copying potentially large caller-owned inputs.
    try {
      (void)generativeqc::dft::dispersion::d4_resource_usage(context->state.executed_backend,
                                                             system_count, total_atoms,
                                                             maximum_atoms, model->maximum_bytes);
    } catch (const std::bad_alloc&) {
      context->last_detail = "D4 owner exceeds maximum_bytes";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    }
    std::vector<std::uint32_t> offsets;
    std::vector<std::int32_t> atomic_numbers;
    std::vector<double> total_charges;
    std::vector<double> coordinates;
    offsets.reserve(static_cast<std::size_t>(system_count) + 1);
    atomic_numbers.reserve(static_cast<std::size_t>(total_atoms));
    total_charges.reserve(system_count);
    coordinates.reserve(3u * static_cast<std::size_t>(total_atoms));
    offsets.push_back(0);
    std::uint64_t copied_atoms = 0;
    for (std::uint32_t system = 0; system < system_count; ++system) {
      const auto& input = systems[system];
      copied_atoms += input.atom_count;
      const auto atom_count = static_cast<std::size_t>(input.atom_count);
      const auto coordinate_count = 3u * atom_count;
      atomic_numbers.insert(atomic_numbers.end(), input.atomic_numbers,
                            input.atomic_numbers + atom_count);
      coordinates.insert(coordinates.end(), input.coordinates,
                         input.coordinates + coordinate_count);
      total_charges.push_back(input.total_charge);
      offsets.push_back(static_cast<std::uint32_t>(copied_atoms));
    }
    generativeqc::dft::dispersion::D4Parameters parameters{
        generativeqc::dft::dispersion::D4ReferenceModel::eeq,
        model->s6,
        model->s8,
        model->s9,
        model->a1,
        model->a2,
        model->cn_cutoff,
        model->pair_cutoff,
        model->atm_cutoff,
        model->ga,
        model->gc,
    };
    generativeqc_status status = GENERATIVEQC_STATUS_INTERNAL_ERROR;
    auto plan = generativeqc::dft::dispersion::D4Plan::prepare(
        context->state.executed_backend, context->state.device_id, std::move(offsets),
        std::move(atomic_numbers), std::move(total_charges), std::move(coordinates), parameters,
        profile, model->maximum_bytes, context->last_detail, status);
    if (!plan) return status;
    auto candidate = std::make_unique<generativeqc_d4_batch>();
    candidate->context = context;
    candidate->plan = std::move(plan);
    *batch = candidate.release();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

void generativeqc_d4_batch_destroy(generativeqc_d4_batch* batch) { delete batch; }

generativeqc_status generativeqc_d4_batch_get_diagnostic(
    const generativeqc_d4_batch* batch, generativeqc_d4_runtime_diagnostic* diagnostic) {
  if (!batch || !diagnostic) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(diagnostic)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  const auto& resources = batch->plan->resources();
  const auto& counters = batch->plan->counters();
  diagnostic->backend = batch->plan->backend();
  diagnostic->profile = public_profile(batch->plan->profile());
  diagnostic->plan_host_bytes = resources.plan_host_bytes;
  diagnostic->execution_host_bytes = resources.execution_host_bytes;
  diagnostic->device_bytes = resources.device_bytes;
  diagnostic->table_bytes = resources.table_bytes;
  diagnostic->workspace_bytes = resources.workspace_bytes;
  diagnostic->maximum_bytes = resources.maximum_bytes;
  diagnostic->total_atoms = resources.total_atoms;
  diagnostic->system_count = resources.system_count;
  diagnostic->maximum_atoms = resources.maximum_atoms;
  diagnostic->worker_blocks = resources.worker_blocks;
  diagnostic->workspace_slots = resources.workspace_slots;
  diagnostic->execution_count = counters.execution_count;
  diagnostic->unchanged_geometry_replays = counters.unchanged_geometry_replays;
  diagnostic->changed_geometry_replays = counters.changed_geometry_replays;
  diagnostic->coordinate_h2d_bytes = counters.coordinate_h2d_bytes;
  diagnostic->kernel_launches = counters.kernel_launches;
  diagnostic->atm_enabled = batch->plan->parameters().s9 != 0.0 ? 1 : 0;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_d4_batch_execute(
    generativeqc_d4_batch* batch, const generativeqc_d4_batch_input_descriptor* inputs,
    uint32_t input_count, generativeqc_d4_batch_item_result_descriptor* results,
    uint32_t result_count) {
  if (!batch || !results) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto systems = batch->plan->system_count();
  if (result_count != systems) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if ((!inputs && input_count != 0) || (inputs && input_count != systems))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    std::vector<double> coordinates;
    coordinates.reserve(3u * batch->plan->resources().total_atoms);
    std::vector<std::uint8_t> active(systems, 1);
    std::vector<std::uint8_t> want_gradient(systems, 0);
    std::vector<generativeqc_status> input_status(systems, GENERATIVEQC_STATUS_SUCCESS);
    for (std::uint32_t system = 0; system < systems; ++system) {
      auto& output = results[system];
      if (!generativeqc::api::valid_descriptor(&output)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
      const auto atoms = batch->plan->atom_count(system);
      if ((!output.gradient && output.gradient_count != 0) ||
          (output.gradient && output.gradient_count != 3u * atoms) ||
          (!output.charges && output.charge_count != 0) ||
          (output.charges && output.charge_count != atoms)) {
        batch->context->last_detail =
            "D4 result gradient/charge shape does not match prepared system";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      want_gradient[system] = output.gradient ? 1 : 0;
      const auto prepared = batch->plan->default_coordinates(system);
      if (!inputs) {
        coordinates.insert(coordinates.end(), prepared.begin(), prepared.end());
        continue;
      }
      const auto& input = inputs[system];
      if (!generativeqc::api::valid_descriptor(&input)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
      if (!input.coordinates && input.coordinate_count == 0) {
        coordinates.insert(coordinates.end(), prepared.begin(), prepared.end());
        continue;
      }
      if (!input.coordinates || input.coordinate_count != 3u * atoms) {
        input_status[system] = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        active[system] = 0;
        coordinates.insert(coordinates.end(), prepared.begin(), prepared.end());
        continue;
      }
      coordinates.insert(coordinates.end(), input.coordinates,
                         input.coordinates + input.coordinate_count);
    }

    std::vector<generativeqc::dft::dispersion::D4Status> statuses;
    std::vector<double> energy_components;
    std::vector<double> gradients;
    std::vector<double> charges;
    const auto status =
        batch->plan->execute(coordinates, active, want_gradient, statuses, energy_components,
                             gradients, charges, batch->context->last_detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;

    std::size_t atom_cursor = 0;
    for (std::uint32_t system = 0; system < systems; ++system) {
      auto& output = results[system];
      const auto atoms = batch->plan->atom_count(system);
      output.executed_backend = batch->plan->backend();
      output.status = input_status[system] == GENERATIVEQC_STATUS_SUCCESS
                          ? public_status(statuses[system])
                          : input_status[system];
      if (output.status == GENERATIVEQC_STATUS_SUCCESS) {
        output.two_body_energy = energy_components[2 * system];
        output.atm_energy = energy_components[2 * system + 1];
        output.energy = output.two_body_energy + output.atm_energy;
        if (output.gradient)
          std::copy_n(gradients.data() + 3 * atom_cursor, 3u * atoms, output.gradient);
        if (output.charges) std::copy_n(charges.data() + atom_cursor, atoms, output.charges);
      } else {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        output.energy = nan;
        output.two_body_energy = nan;
        output.atm_energy = nan;
      }
      atom_cursor += atoms;
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

generativeqc_status generativeqc_r2scan3c_correction_batch_execute_v1(
    generativeqc_d4_batch* batch, const generativeqc_d4_batch_input_descriptor* inputs,
    uint32_t input_count, generativeqc_r2scan3c_batch_item_result_v1* results,
    uint32_t result_count) {
  if (!batch || !results) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto systems = batch->plan->system_count();
  if (result_count != systems) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if ((!inputs && input_count != 0) || (inputs && input_count != systems))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  try {
    if (batch->plan->profile() != generativeqc::dft::dispersion::D4EEQProfile::r2scan3c) {
      batch->context->last_detail =
          "r2SCAN-3c composite correction batch requires an r2SCAN-3c prepared D4 batch";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    std::vector<double> coordinates;
    coordinates.reserve(3u * batch->plan->resources().total_atoms);
    std::vector<std::uint8_t> active(systems, 1);
    std::vector<std::uint8_t> want_d4_gradient(systems, 0);
    std::vector<std::uint8_t> want_gcp_gradient(systems, 0);
    std::vector<generativeqc_status> input_status(systems, GENERATIVEQC_STATUS_SUCCESS);
    for (std::uint32_t system = 0; system < systems; ++system) {
      auto& output = results[system];
      if (!generativeqc::api::valid_descriptor(&output)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
      const auto atoms = batch->plan->atom_count(system);
      const auto coord_count = 3u * static_cast<std::uint64_t>(atoms);
      if ((!output.gradient && output.gradient_count != 0) ||
          (output.gradient && output.gradient_count != coord_count) ||
          (!output.d4_gradient && output.d4_gradient_count != 0) ||
          (output.d4_gradient && output.d4_gradient_count != coord_count) ||
          (!output.gcp_gradient && output.gcp_gradient_count != 0) ||
          (output.gcp_gradient && output.gcp_gradient_count != coord_count) ||
          (!output.charges && output.charge_count != 0) ||
          (output.charges && output.charge_count != atoms)) {
        batch->context->last_detail =
            "r2SCAN-3c composite result gradient/charge shape does not match prepared system";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      want_d4_gradient[system] = (output.gradient || output.d4_gradient) ? 1 : 0;
      want_gcp_gradient[system] = (output.gradient || output.gcp_gradient) ? 1 : 0;
      const auto prepared = batch->plan->default_coordinates(system);
      if (!inputs) {
        coordinates.insert(coordinates.end(), prepared.begin(), prepared.end());
        continue;
      }
      const auto& input = inputs[system];
      if (!generativeqc::api::valid_descriptor(&input)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
      if (!input.coordinates && input.coordinate_count == 0) {
        coordinates.insert(coordinates.end(), prepared.begin(), prepared.end());
        continue;
      }
      if (!input.coordinates || input.coordinate_count != 3u * atoms) {
        input_status[system] = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        active[system] = 0;
        coordinates.insert(coordinates.end(), prepared.begin(), prepared.end());
        continue;
      }
      coordinates.insert(coordinates.end(), input.coordinates,
                         input.coordinates + input.coordinate_count);
    }

    std::vector<generativeqc::dft::dispersion::D4Status> statuses;
    std::vector<double> energy_components;
    std::vector<double> gradients;
    std::vector<double> charges;
    const auto status =
        batch->plan->execute(coordinates, active, want_d4_gradient, statuses, energy_components,
                             gradients, charges, batch->context->last_detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;

    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::size_t atom_cursor = 0;
    std::vector<double> gcp_gradient_scratch;
    std::vector<double> combined_gradient_scratch;
    for (std::uint32_t system = 0; system < systems; ++system) {
      auto& output = results[system];
      const auto atoms = batch->plan->atom_count(system);
      const auto coord_count = 3u * static_cast<std::size_t>(atoms);
      output.d4_backend = batch->plan->backend();
      output.gcp_backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
      output.d4_status = input_status[system] == GENERATIVEQC_STATUS_SUCCESS
                             ? public_status(statuses[system])
                             : input_status[system];
      const bool d4_ok = output.d4_status == GENERATIVEQC_STATUS_SUCCESS;
      if (d4_ok) {
        output.d4_two_body_energy = energy_components[2 * system];
        output.d4_atm_energy = energy_components[2 * system + 1];
        output.d4_energy = output.d4_two_body_energy + output.d4_atm_energy;
        if (output.d4_gradient)
          std::copy_n(gradients.data() + 3 * atom_cursor, coord_count, output.d4_gradient);
        if (output.charges) std::copy_n(charges.data() + atom_cursor, atoms, output.charges);
      } else {
        output.d4_energy = nan;
        output.d4_two_body_energy = nan;
        output.d4_atm_energy = nan;
      }

      if (input_status[system] != GENERATIVEQC_STATUS_SUCCESS) {
        output.gcp_status = input_status[system];
        output.gcp_energy = nan;
      } else if (atoms > static_cast<std::uint32_t>(INT_MAX / 3)) {
        output.gcp_status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        output.gcp_energy = nan;
      } else {
        const auto numbers = batch->plan->atomic_numbers(system);
        const double* xyz = coordinates.data() + 3 * atom_cursor;
        if (want_gcp_gradient[system]) gcp_gradient_scratch.assign(coord_count, 0.0);
        double gcp_energy = nan;
        const auto gcp_raw = generativeqc::dft::dispersion::evaluate_r2scan3c_gcp(
            static_cast<int>(atoms), numbers.data(), xyz,
            generativeqc::dft::dispersion::r2scan3c_gcp_parameters(), &gcp_energy,
            want_gcp_gradient[system] ? gcp_gradient_scratch.data() : nullptr);
        output.gcp_status = public_gcp_status(gcp_raw);
        if (output.gcp_status == GENERATIVEQC_STATUS_SUCCESS) {
          const bool finite_gcp =
              std::isfinite(gcp_energy) &&
              (!want_gcp_gradient[system] ||
               std::all_of(gcp_gradient_scratch.begin(), gcp_gradient_scratch.end(),
                           [](double value) { return std::isfinite(value); }));
          if (finite_gcp) {
            output.gcp_energy = gcp_energy;
            if (output.gcp_gradient)
              std::copy_n(gcp_gradient_scratch.data(), coord_count, output.gcp_gradient);
          } else {
            output.gcp_status = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
            output.gcp_energy = nan;
          }
        } else {
          output.gcp_energy = nan;
        }
      }

      const bool gcp_ok = output.gcp_status == GENERATIVEQC_STATUS_SUCCESS;
      output.status = !d4_ok ? output.d4_status : output.gcp_status;
      if (d4_ok && gcp_ok) {
        const double total_energy = output.d4_energy + output.gcp_energy;
        bool combined_finite = std::isfinite(total_energy);
        if (combined_finite && output.gradient) {
          combined_gradient_scratch.resize(coord_count);
          const double* d4_grad = gradients.data() + 3 * atom_cursor;
          for (std::size_t index = 0; index < coord_count; ++index) {
            const double sum = d4_grad[index] + gcp_gradient_scratch[index];
            if (!std::isfinite(sum)) {
              combined_finite = false;
              break;
            }
            combined_gradient_scratch[index] = sum;
          }
        }
        if (combined_finite) {
          output.energy = total_energy;
          if (output.gradient)
            std::copy_n(combined_gradient_scratch.data(), coord_count, output.gradient);
        } else {
          output.status = GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
          output.energy = nan;
        }
      } else {
        output.energy = nan;
      }
      atom_cursor += atoms;
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

/** Required host workspace bytes for linked AOT D4(BJ)-EEQ second-order HVP,
 * accounting for EEQ/D4 response scratch plus transactional gradient/action. */
GENERATIVEQC_API uint64_t generativeqc_d4_bj_eeq_hvp_workspace_bytes_v1(uint32_t atom_count) {
  if (!atom_count || atom_count > static_cast<uint32_t>(INT_MAX / 7)) return 0;
  const auto scratch = generativeqc::dft::dispersion::d4_eeq_direction_workspace_elements(
      static_cast<int>(atom_count));
  if (!scratch) return 0;
  const auto io = 6u * static_cast<std::size_t>(atom_count);
  constexpr auto kMaxElements = std::numeric_limits<std::uint64_t>::max() / sizeof(double);
  if (scratch > kMaxElements || io > kMaxElements - scratch) return 0;
  return (static_cast<std::uint64_t>(scratch) + io) * sizeof(double);
}

/** Private linked AOT CPU D4(BJ)-EEQ-ATM Hessian-vector product.
 * Reuses the shared host+device d4_eeq_direction pullback over pinned tables.
 * Transactional: output is left untouched on any error. */
GENERATIVEQC_API generativeqc_status generativeqc_d4_bj_eeq_hvp_v1(
    const int32_t* atomic_numbers, uint32_t atom_count, const double* coordinates,
    uint32_t coordinate_count, const double* direction, uint32_t direction_count,
    double total_charge, generativeqc_d4_profile profile_value, double s6, double s8, double s9,
    double a1, double a2, double ga, double gc, double cn_cutoff, double pair_cutoff,
    double atm_cutoff, uint64_t max_workspace_bytes, double* output, uint32_t output_count,
    uint64_t* workspace_bytes_out) {
  if (!atomic_numbers || !coordinates || !direction || !output || !atom_count ||
      atom_count > static_cast<uint32_t>(INT_MAX / 7) || !std::isfinite(total_charge))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const std::uint32_t expected = 3u * atom_count;
  if (coordinate_count != expected || direction_count != expected || output_count != expected)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  generativeqc::dft::dispersion::D4EEQProfile profile{};
  if (!profile_from_public(profile_value, profile)) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  if (!std::isfinite(s6) || !std::isfinite(s8) || !std::isfinite(s9) || !std::isfinite(a1) ||
      !std::isfinite(a2) || !std::isfinite(ga) || !std::isfinite(gc) || !std::isfinite(cn_cutoff) ||
      !std::isfinite(pair_cutoff) || !std::isfinite(atm_cutoff) || s6 < 0.0 || s9 < 0.0 ||
      a1 < 0.0 || a2 <= 0.0 || ga <= 0.0 || gc <= 0.0 || cn_cutoff <= 0.0 || pair_cutoff <= 0.0 ||
      atm_cutoff <= 0.0)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto required_bytes = generativeqc_d4_bj_eeq_hvp_workspace_bytes_v1(atom_count);
  if (!required_bytes) return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  if (workspace_bytes_out) *workspace_bytes_out = required_bytes;
  if (max_workspace_bytes && required_bytes > max_workspace_bytes)
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  try {
    using namespace generativeqc::dft::dispersion;
    const auto scratch_count = d4_eeq_direction_workspace_elements(static_cast<int>(atom_count));
    std::vector<double> scratch(scratch_count, 0.0);
    std::vector<double> gradient(expected, 0.0);
    std::vector<double> candidate(expected, 0.0);
    const D4Parameters params{D4ReferenceModel::eeq, s6,         s8, s9, a1, a2, cn_cutoff,
                              pair_cutoff,           atm_cutoff, ga, gc};
    const auto status =
        d4_eeq_direction(static_cast<int>(atom_count), atomic_numbers, coordinates, direction,
                         total_charge, params, eeq_d4_host_tables(profile), eeq2019_host_tables(),
                         scratch.data(), scratch.size(), gradient.data(), candidate.data());
    if (status != D4Status::success) return public_status(status);
    if (!std::all_of(candidate.begin(), candidate.end(),
                     [](double value) { return std::isfinite(value); }))
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
    std::copy_n(candidate.data(), expected, output);
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception();
  }
}

}  // extern "C"
