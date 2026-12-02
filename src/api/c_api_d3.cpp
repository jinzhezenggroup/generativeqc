#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

#include "api/error.hpp"
#include "api/handles.hpp"
#include "d3_data.hpp"
#include "dft/dispersion/d3_response.hpp"
#include "dft/dispersion/d3_runtime.hpp"
#include "generativeqc/generativeqc.h"

struct generativeqc_d3_batch {
  generativeqc_context* context{};
  std::unique_ptr<generativeqc::dft::dispersion::D3Plan> plan;
};

namespace {

generativeqc_status public_status(generativeqc::dft::dispersion::D3Status status) {
  using generativeqc::dft::dispersion::D3Status;
  switch (status) {
    case D3Status::success:
      return GENERATIVEQC_STATUS_SUCCESS;
    case D3Status::invalid_argument:
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    case D3Status::unsupported:
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    case D3Status::numerical_failure:
      return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
  }
  return GENERATIVEQC_STATUS_INTERNAL_ERROR;
}

}  // namespace

extern "C" {

const char* generativeqc_d3_table_sha256(void) {
  return generativeqc::dft::dispersion::d3_data::kTableSha256;
}

const char* generativeqc_d3_radii_sha256(void) {
  return generativeqc::dft::dispersion::d3_data::kRadiiSha256;
}

const char* generativeqc_d3_provider_identity(void) {
  return generativeqc::dft::dispersion::kD3ProductionProviderIdentity;
}

const char* generativeqc_d3_scheduler_identity(void) {
  return generativeqc::dft::dispersion::kD3ProductionSchedulerIdentity;
}

const char* generativeqc_d3_batch_variant_identity(const generativeqc_d3_batch* batch) {
  return batch ? generativeqc::dft::dispersion::d3_variant_identity(batch->plan->parameters())
               : nullptr;
}

generativeqc_status generativeqc_d3_batch_prepare(generativeqc_context* context,
                                                  const generativeqc_d3_system_descriptor* systems,
                                                  uint32_t system_count,
                                                  const generativeqc_d3_bj_descriptor* model,
                                                  generativeqc_d3_batch** batch) {
  if (!context || !systems || !system_count || !model || !batch)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  *batch = nullptr;
  if (!generativeqc::api::valid_descriptor(model)) return GENERATIVEQC_STATUS_ABI_MISMATCH;

  std::lock_guard<std::recursive_mutex> lock(context->mutex);
  try {
    std::uint64_t total_atoms = 0;
    std::uint32_t maximum_atoms = 0;

    for (std::uint32_t system = 0; system < system_count; ++system) {
      const auto& input = systems[system];
      if (!generativeqc::api::valid_descriptor(&input)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
      if (!input.atom_count || !input.atomic_numbers || !input.coordinates) {
        context->last_detail = "D3 systems require nonempty atomic numbers and coordinates";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      if (input.atom_count > generativeqc::dft::dispersion::kD3ReplayAtomLimit) {
        context->last_detail = "D3 system exceeds the uint32 Cartesian replay extent";
        return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
      }
      total_atoms += input.atom_count;
      if (total_atoms > std::numeric_limits<std::uint32_t>::max() ||
          total_atoms > std::numeric_limits<std::size_t>::max() / sizeof(double) / 3u) {
        context->last_detail = "D3 ragged fleet exceeds the public offset domain";
        return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
      }
      maximum_atoms = std::max(maximum_atoms, input.atom_count);
    }

    using generativeqc::dft::dispersion::D3Damping;
    using generativeqc::dft::dispersion::D3ModelParameters;
    D3ModelParameters parameters{};
    if (model->damping == GENERATIVEQC_D3_DAMPING_BJ) {
      parameters.damping = D3Damping::bj;
      parameters.bj = {model->s6, model->s8,        model->a1,          model->a2,
                       0.0,       model->cn_cutoff, model->pair_cutoff, model->pair_switch_width};
      if (model->s9 != 0.0) {
        parameters.atm_enabled = true;
        parameters.atm = {model->s9, model->cn_cutoff, model->atm_cutoff, model->atm_switch_width};
      } else {
        parameters.atm = {0.0, model->cn_cutoff, 0.0, 0.0};
      }
    } else if (model->damping == GENERATIVEQC_D3_DAMPING_ZERO) {
      if (model->s9 != 0.0) {
        context->last_detail = "zero-damping D3 plus ATM is not a separately qualified capability";
        return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
      }
      parameters.damping = D3Damping::zero;
      parameters.zero = {
          model->s6,  model->s8,        model->rs6,         model->rs8,
          model->alp, model->cn_cutoff, model->pair_cutoff, model->pair_switch_width};
      parameters.atm = {0.0, model->cn_cutoff, 0.0, 0.0};
    } else {
      context->last_detail = "unsupported D3 damping variant";
      return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    }
    if (!model->maximum_bytes || !generativeqc::dft::dispersion::valid_d3_model(parameters)) {
      context->last_detail = "invalid or unsupported D3 production model descriptor";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }

    // Admit the descriptor shape before copying any molecular arrays. Exact
    // reserves also prevent ragged vector growth from escaping that lease.
    const auto resources = generativeqc::dft::dispersion::d3_resource_usage(
        context->state.executed_backend, system_count, total_atoms, maximum_atoms);
    if (resources.plan_host_bytes + resources.execution_host_bytes + resources.device_bytes >
        model->maximum_bytes) {
      context->last_detail = "D3 production plan exceeds maximum_bytes";
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    }
    std::vector<std::uint32_t> offsets;
    std::vector<std::int32_t> atomic_numbers;
    std::vector<double> coordinates;
    offsets.reserve(static_cast<std::size_t>(system_count) + 1);
    atomic_numbers.reserve(static_cast<std::size_t>(total_atoms));
    coordinates.reserve(3 * static_cast<std::size_t>(total_atoms));
    offsets.push_back(0);
    for (std::uint32_t system = 0; system < system_count; ++system) {
      const auto& input = systems[system];
      atomic_numbers.insert(atomic_numbers.end(), input.atomic_numbers,
                            input.atomic_numbers + input.atom_count);
      coordinates.insert(coordinates.end(), input.coordinates,
                         input.coordinates + 3u * input.atom_count);
      offsets.push_back(static_cast<std::uint32_t>(atomic_numbers.size()));
    }

    generativeqc_status status = GENERATIVEQC_STATUS_INTERNAL_ERROR;
    auto plan = generativeqc::dft::dispersion::D3Plan::prepare(
        context->state.executed_backend, context->state.device_id, std::move(offsets),
        std::move(atomic_numbers), std::move(coordinates), parameters, model->maximum_bytes,
        context->last_detail, status);
    if (!plan) return status;

    auto candidate = std::make_unique<generativeqc_d3_batch>();
    candidate->context = context;
    candidate->plan = std::move(plan);
    *batch = candidate.release();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&context->last_detail);
  }
}

void generativeqc_d3_batch_destroy(generativeqc_d3_batch* batch) { delete batch; }

generativeqc_status generativeqc_d3_batch_get_diagnostic(
    const generativeqc_d3_batch* batch, generativeqc_d3_runtime_diagnostic* diagnostic) {
  if (!batch || !diagnostic) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(diagnostic)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  std::lock_guard<std::recursive_mutex> lock(batch->context->mutex);
  const auto& resources = batch->plan->resources();
  diagnostic->backend = batch->plan->backend();
  diagnostic->plan_host_bytes = resources.plan_host_bytes;
  diagnostic->execution_host_bytes = resources.execution_host_bytes;
  diagnostic->device_bytes = resources.device_bytes;
  diagnostic->table_bytes = resources.table_bytes;
  diagnostic->workspace_bytes = resources.workspace_bytes;
  diagnostic->maximum_bytes = resources.maximum_bytes;
  diagnostic->total_atoms = resources.total_atoms;
  diagnostic->system_count = resources.system_count;
  diagnostic->maximum_atoms = resources.maximum_atoms;
  return GENERATIVEQC_STATUS_SUCCESS;
}

generativeqc_status generativeqc_d3_batch_execute(
    generativeqc_d3_batch* batch, const generativeqc_d3_batch_input_descriptor* inputs,
    uint32_t input_count, generativeqc_d3_batch_item_result_descriptor* results,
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
          (output.gradient && output.gradient_count != 3u * atoms)) {
        batch->context->last_detail = "D3 result gradient shape does not match prepared system";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      want_gradient[system] = output.gradient ? 1 : 0;

      auto prepared = batch->plan->default_coordinates(system);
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

    std::vector<generativeqc::dft::dispersion::D3Status> statuses;
    std::vector<double> energies;
    std::vector<double> gradients;
    const auto status = batch->plan->execute(coordinates, active, want_gradient, statuses, energies,
                                             gradients, batch->context->last_detail);
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;

    std::size_t atom_cursor = 0;
    for (std::uint32_t system = 0; system < systems; ++system) {
      auto& output = results[system];
      const auto atoms = batch->plan->atom_count(system);
      output.executed_backend = batch->plan->backend();
      output.status = input_status[system] == GENERATIVEQC_STATUS_SUCCESS
                          ? public_status(statuses[system])
                          : input_status[system];
      output.energy = output.status == GENERATIVEQC_STATUS_SUCCESS
                          ? energies[system]
                          : std::numeric_limits<double>::quiet_NaN();
      if (output.status == GENERATIVEQC_STATUS_SUCCESS && output.gradient) {
        std::copy_n(gradients.data() + 3 * atom_cursor, 3u * atoms, output.gradient);
      }
      atom_cursor += atoms;
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (...) {
    return generativeqc::api::map_exception(&batch->context->last_detail);
  }
}

/** Required linear host workspace bytes for linked AOT D3(BJ) second-order HVP,
 * accounting for both the response scratch and the transactional output buffer. */
GENERATIVEQC_API uint64_t generativeqc_d3_bj_hvp_workspace_bytes_v1(uint32_t atom_count) {
  if (!atom_count || atom_count > generativeqc::dft::dispersion::kD3ReplayAtomLimit) return 0;
  const auto scratch_elements =
      generativeqc::dft::dispersion::d3_hessian_workspace_elements(atom_count);
  const auto candidate_elements = 3u * static_cast<std::size_t>(atom_count);
  constexpr auto kMaxElements = std::numeric_limits<std::uint64_t>::max() / sizeof(double);
  if (scratch_elements > kMaxElements || candidate_elements > kMaxElements - scratch_elements)
    return 0;
  return (static_cast<std::uint64_t>(scratch_elements) + candidate_elements) * sizeof(double);
}

/** Private linked AOT CPU uncut two-body D3(BJ) Hessian-vector product.
 * Uses the compiled scalar AD d3_response kernels in O(atom_count) linear
 * workspace without runtime code generation or compilation. Transactional:
 * output is left untouched on any error. */
GENERATIVEQC_API generativeqc_status generativeqc_d3_bj_hvp_v1(
    const int32_t* atomic_numbers, uint32_t atom_count, const double* coordinates,
    uint32_t coordinate_count, const double* direction, uint32_t direction_count, double s6,
    double s8, double a1, double a2, uint64_t max_workspace_bytes, double* output,
    uint32_t output_count, uint64_t* workspace_bytes_out) {
  if (!atomic_numbers || !coordinates || !direction || !output || !atom_count ||
      atom_count > generativeqc::dft::dispersion::kD3ReplayAtomLimit)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const std::uint32_t expected = 3u * atom_count;
  if (coordinate_count != expected || direction_count != expected || output_count != expected)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

  using namespace generativeqc::dft::dispersion;
  namespace response = generativeqc::dft::dispersion::d3_response;

  D3ModelParameters model{};
  model.damping = D3Damping::bj;
  model.bj = {s6, s8, a1, a2, 0.0, 0.0, 0.0, 0.0};
  model.atm_enabled = false;
  model.atm = {0.0, 0.0, 0.0, 0.0};
  if (!d3_hessian_supported(model)) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

  const auto required_bytes = generativeqc_d3_bj_hvp_workspace_bytes_v1(atom_count);
  if (!required_bytes) return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  if (workspace_bytes_out) *workspace_bytes_out = required_bytes;
  if (max_workspace_bytes && required_bytes > max_workspace_bytes)
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;

  try {
    const std::size_t atoms = atom_count;
    std::vector<double> scratch(d3_hessian_workspace_elements(atoms), 0.0);
    std::vector<double> candidate(expected, 0.0);
    const auto tables = d3_host_tables();
    const auto work = response::workspace(scratch.data(), atoms);
    for (std::size_t atom = 0; atom < atoms; ++atom) {
      const auto status = response::weights_for_atom(atoms, atom, atomic_numbers, coordinates,
                                                     direction, 0.0, tables, work);
      if (status != D3Status::success) return public_status(status);
    }
    for (std::size_t atom = 0; atom < atoms; ++atom) {
      const auto status =
          response::local_response(atoms, atom, atomic_numbers, coordinates, direction, model,
                                   tables, work, candidate.data() + 3 * atom);
      if (status != D3Status::success) return public_status(status);
    }
    for (std::size_t atom = 0; atom < atoms; ++atom) {
      const auto status = response::cn_pullback(atoms, atom, atomic_numbers, coordinates, direction,
                                                0.0, tables, work, candidate.data() + 3 * atom);
      if (status != D3Status::success) return public_status(status);
    }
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
