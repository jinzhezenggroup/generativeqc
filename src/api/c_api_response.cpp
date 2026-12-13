#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "api/error.hpp"
#include "api/response_recycle_internal.hpp"
#include "generativeqc/generativeqc.h"
#include "response/block_gmres.hpp"
#include "response/native_gmres.hpp"
#include "response/recycled_sequence.hpp"
#include "response/sequence.hpp"
#include "solver/orbital_stability.hpp"

struct generativeqc_response_result {
  std::size_t dimension;
  generativeqc::response::GmresResult data;
};

namespace {

struct CallbackFailure {
  generativeqc_status status;
};

std::size_t native_count(std::uint64_t value) {
  if (value > std::numeric_limits<std::size_t>::max())
    throw std::invalid_argument("response count exceeds native size_t");
  return static_cast<std::size_t>(value);
}

generativeqc::response::GmresPlan plan_for(
    const generativeqc_response_gmres_descriptor_v1& descriptor) {
  constexpr auto flags = GENERATIVEQC_RESPONSE_COLLECT_HISTORY |
                         GENERATIVEQC_RESPONSE_COLLECT_BASIS | GENERATIVEQC_RESPONSE_COLLECT_TIMING;
  if (descriptor.flags & ~flags) throw std::invalid_argument("unknown response diagnostic flag");
  generativeqc::response::GmresOptions options;
  options.relative_tolerance = descriptor.rtol;
  options.absolute_tolerance = descriptor.atol;
  options.restart = native_count(descriptor.restart);
  options.max_iterations = native_count(descriptor.max_iterations);
  options.max_workspace_bytes = native_count(descriptor.max_workspace_bytes);
  options.reorthogonalize = descriptor.reorthogonalize;
  options.breakdown_tolerance = descriptor.breakdown_tolerance;
  options.true_residual_every = native_count(descriptor.true_residual_every);
  options.stagnation_window = native_count(descriptor.stagnation_window);
  options.stagnation_tolerance = descriptor.stagnation_tolerance;
  options.collect_history = descriptor.flags & GENERATIVEQC_RESPONSE_COLLECT_HISTORY;
  options.collect_basis = descriptor.flags & GENERATIVEQC_RESPONSE_COLLECT_BASIS;
  options.collect_timing = descriptor.flags & GENERATIVEQC_RESPONSE_COLLECT_TIMING;
  return generativeqc::response::prepare_gmres(native_count(descriptor.dimension), options);
}

bool abi_valid(const generativeqc_response_gmres_descriptor_v1& descriptor) {
  return descriptor.struct_size >= sizeof(descriptor) &&
         descriptor.abi_version == GENERATIVEQC_ABI_VERSION;
}

generativeqc::response::LinearOperator action_for(generativeqc_response_action_v1 action,
                                                  void* user_data) {
  if (!action) return {};
  return [action, user_data](std::span<const double> input, std::span<double> output) {
    const auto status = action(user_data, input.data(), output.data(), input.size());
    if (status != GENERATIVEQC_STATUS_SUCCESS) throw CallbackFailure{status};
  };
}

std::int32_t reason_for(generativeqc::response::GmresStatus status) {
  using generativeqc::response::GmresStatus;
  switch (status) {
    case GmresStatus::initial_residual:
      return GENERATIVEQC_RESPONSE_INITIAL_RESIDUAL;
    case GmresStatus::converged:
      return GENERATIVEQC_RESPONSE_CONVERGED;
    case GmresStatus::workspace_limit:
      return GENERATIVEQC_RESPONSE_WORKSPACE_LIMIT;
    case GmresStatus::max_iterations:
      return GENERATIVEQC_RESPONSE_MAX_ITERATIONS;
    case GmresStatus::breakdown:
      return GENERATIVEQC_RESPONSE_BREAKDOWN;
    case GmresStatus::stagnation:
      return GENERATIVEQC_RESPONSE_STAGNATION;
    case GmresStatus::nonfinite_input:
      return GENERATIVEQC_RESPONSE_NONFINITE_INPUT;
    case GmresStatus::nonfinite_operator:
      return GENERATIVEQC_RESPONSE_NONFINITE_OPERATOR;
    case GmresStatus::nonfinite_preconditioner:
      return GENERATIVEQC_RESPONSE_NONFINITE_PRECONDITIONER;
    case GmresStatus::zero_rhs:
      return GENERATIVEQC_RESPONSE_ZERO_RHS;
    case GmresStatus::rank_deficient_rhs:
      return GENERATIVEQC_RESPONSE_RANK_DEFICIENT_RHS;
  }
  throw std::logic_error("unrecognized response solve status");
}

generativeqc_response_result_view_v1 view_for(const generativeqc::response::GmresResult& data,
                                              std::size_t dimension) {
  return {sizeof(generativeqc_response_result_view_v1),
          GENERATIVEQC_ABI_VERSION,
          reason_for(data.status),
          data.converged(),
          dimension,
          data.solution.empty() ? nullptr : data.solution.data(),
          data.solution.size(),
          data.history.empty() ? nullptr : data.history.data(),
          data.history.size(),
          data.basis.empty() ? nullptr : data.basis.data(),
          data.basis_columns,
          data.residual_norm,
          data.relative_residual,
          data.iterations,
          data.restarts,
          data.operator_actions,
          data.preconditioner_actions,
          data.workspace_bytes,
          data.measured_workspace_peak_bytes,
          data.workspace_allocation_count,
          data.orthogonalization_seconds,
          data.operator_seconds};
}

bool abi_valid(const generativeqc_response_sequence_descriptor_v1& descriptor) {
  return descriptor.struct_size >= sizeof(descriptor) &&
         descriptor.abi_version == GENERATIVEQC_ABI_VERSION && abi_valid(descriptor.gmres);
}

generativeqc::response::ResponseSequencePlan sequence_plan_for(
    const generativeqc_response_sequence_descriptor_v1& descriptor) {
  const auto gmres = plan_for(descriptor.gmres);
  return generativeqc::response::prepare_response_sequence(
      gmres.dimension, gmres.options, native_count(descriptor.rhs_count),
      native_count(descriptor.row_stride), native_count(descriptor.column_stride),
      native_count(descriptor.rhs_element_count), native_count(descriptor.max_numeric_bytes));
}

void validate_sequence(const generativeqc_response_sequence_descriptor_v1& descriptor) {
  if (descriptor.validate) {
    const auto status = descriptor.validate(descriptor.validate_data);
    if (status != GENERATIVEQC_STATUS_SUCCESS) throw CallbackFailure{status};
  }
}

bool abi_valid(const generativeqc_response_columns_v1& descriptor) {
  return descriptor.struct_size >= sizeof(descriptor) &&
         descriptor.abi_version == GENERATIVEQC_ABI_VERSION;
}

bool abi_valid(const generativeqc_response_recycled_sequence_descriptor_v1& descriptor) {
  return descriptor.struct_size >= sizeof(descriptor) &&
         descriptor.abi_version == GENERATIVEQC_ABI_VERSION && abi_valid(descriptor.gmres) &&
         abi_valid(descriptor.rhs);
}

bool abi_valid(const generativeqc_response_recycled_sequence_descriptor_v2& descriptor) {
  return descriptor.struct_size >= sizeof(descriptor) &&
         descriptor.abi_version == GENERATIVEQC_ABI_VERSION && abi_valid(descriptor.gmres) &&
         abi_valid(descriptor.rhs);
}

bool abi_valid(const generativeqc_response_block_descriptor_v1& descriptor) {
  return descriptor.struct_size >= sizeof(descriptor) &&
         descriptor.abi_version == GENERATIVEQC_ABI_VERSION && abi_valid(descriptor.gmres) &&
         abi_valid(descriptor.rhs);
}

generativeqc::response::ResponseColumns recycled_columns_for(
    const generativeqc_response_columns_v1& descriptor) {
  const auto count = native_count(descriptor.element_count);
  if (count && !descriptor.storage)
    throw std::invalid_argument("recycled response RHS storage is NULL");
  return {std::span(descriptor.storage, count),
          native_count(descriptor.rows),
          native_count(descriptor.columns),
          native_count(descriptor.origin),
          descriptor.row_stride,
          descriptor.column_stride};
}

void validate_recycled_sequence(
    const generativeqc_response_recycled_sequence_descriptor_v1& descriptor) {
  if (descriptor.validate) {
    const auto status = descriptor.validate(descriptor.validate_data);
    if (status != GENERATIVEQC_STATUS_SUCCESS) throw CallbackFailure{status};
  }
}

}  // namespace

extern "C" {

generativeqc_status generativeqc_response_gmres_workspace_v1(
    const generativeqc_response_gmres_descriptor_v1* descriptor, std::uint64_t* output) {
  if (!descriptor || !output) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!abi_valid(*descriptor)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  try {
    const auto plan = plan_for(*descriptor);
    *output = plan.workspace_bytes;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const std::overflow_error&) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  } catch (...) {
    return generativeqc::api::map_exception();
  }
}

generativeqc_status generativeqc_response_solve_v1(
    const generativeqc_response_gmres_descriptor_v1* descriptor,
    generativeqc_response_result** result) {
  if (!descriptor || !result) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  *result = nullptr;
  if (!abi_valid(*descriptor)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if (!descriptor->rhs || !descriptor->apply) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  try {
    const auto plan = plan_for(*descriptor);
    const auto guess = descriptor->initial_guess
                           ? std::span(descriptor->initial_guess, plan.dimension)
                           : std::span<const double>{};
    auto data = generativeqc::response::solve_gmres(
        plan, action_for(descriptor->apply, descriptor->apply_data),
        std::span(descriptor->rhs, plan.dimension), guess, {},
        action_for(descriptor->precondition, descriptor->precondition_data));
    auto owned = std::make_unique<generativeqc_response_result>(
        generativeqc_response_result{plan.dimension, std::move(data)});
    *result = owned.release();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const CallbackFailure& failure) {
    return failure.status;
  } catch (const std::overflow_error&) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  } catch (...) {
    return generativeqc::api::map_exception();
  }
}

generativeqc_status generativeqc_response_result_view_v1_get(
    const generativeqc_response_result* result, generativeqc_response_result_view_v1* output) {
  if (!result || !output) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (output->struct_size < sizeof(*output) || output->abi_version != GENERATIVEQC_ABI_VERSION)
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  *output = view_for(result->data, result->dimension);
  return GENERATIVEQC_STATUS_SUCCESS;
}

void generativeqc_response_result_destroy(generativeqc_response_result* result) { delete result; }

generativeqc_status generativeqc_response_sequence_workspace_v1(
    const generativeqc_response_sequence_descriptor_v1* descriptor, std::uint64_t* first,
    std::uint64_t* complete) {
  if (!descriptor || !first || !complete) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!abi_valid(*descriptor)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  try {
    const auto plan = sequence_plan_for(*descriptor);
    *first = plan.first_workspace_bytes;
    *complete = plan.complete_workspace_bytes;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const std::overflow_error&) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  } catch (...) {
    return generativeqc::api::map_exception();
  }
}

generativeqc_status generativeqc_response_sequence_solve_v1(
    const generativeqc_response_sequence_descriptor_v1* descriptor,
    generativeqc_response_sequence_summary_v1* output) {
  if (!descriptor || !output) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!abi_valid(*descriptor) || output->struct_size < sizeof(*output) ||
      output->abi_version != GENERATIVEQC_ABI_VERSION)
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if (descriptor->gmres.initial_guess ||
      (descriptor->rhs_count &&
       (!descriptor->gmres.rhs || !descriptor->gmres.apply || !descriptor->publish)))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  try {
    const auto plan = sequence_plan_for(*descriptor);
    generativeqc::response::ResponseSequenceResult result;
    if (!plan.request_count) {
      validate_sequence(*descriptor);
    } else {
      const generativeqc::response::LinearResponseProblem problem(
          plan.solve_plan.dimension,
          action_for(descriptor->gmres.apply, descriptor->gmres.apply_data));
      result = generativeqc::response::solve_response_sequence(
          plan, problem, std::span(descriptor->gmres.rhs, plan.storage_count),
          [&](std::size_t index, const generativeqc::response::GmresResult& data) {
            const auto view = view_for(data, problem.dimension());
            const auto status = descriptor->publish(descriptor->publish_data, index, &view);
            if (status != GENERATIVEQC_STATUS_SUCCESS) throw CallbackFailure{status};
          },
          action_for(descriptor->gmres.precondition, descriptor->gmres.precondition_data),
          [&] { validate_sequence(*descriptor); });
    }
    *output = {sizeof(*output),
               GENERATIVEQC_ABI_VERSION,
               result.workspace_limited,
               result.published_count,
               result.converged_count,
               result.operator_actions,
               result.preconditioner_actions,
               result.peak_workspace_bytes,
               result.retained_solution_basis_bytes,
               result.staging_peak_bytes};
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const CallbackFailure& failure) {
    return failure.status;
  } catch (const std::overflow_error&) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  } catch (...) {
    return generativeqc::api::map_exception();
  }
}

generativeqc_status generativeqc_response_recycled_sequence_solve_v1(
    const generativeqc_response_recycled_sequence_descriptor_v1* descriptor,
    generativeqc_response_recycled_sequence_summary_v1* output) {
  if (!descriptor || !output) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!abi_valid(*descriptor) || output->struct_size < sizeof(*output) ||
      output->abi_version != GENERATIVEQC_ABI_VERSION)
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if (descriptor->gmres.initial_guess ||
      (descriptor->rhs.columns &&
       (!descriptor->gmres.apply || !descriptor->publish || !descriptor->recycled_vector_counts ||
        !descriptor->workspace_bytes || !descriptor->recycling_seconds)))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  try {
    const auto solve = plan_for(descriptor->gmres);
    const auto rhs = recycled_columns_for(descriptor->rhs);
    const auto plan = generativeqc::response::prepare_recycled_response_sequence(
        solve.dimension, solve.options, rhs.columns, native_count(descriptor->max_numeric_bytes));
    generativeqc::response::RecycledResponseSequenceResult result;
    if (!plan.request_count) {
      validate_recycled_sequence(*descriptor);
    } else {
      const generativeqc::response::LinearResponseProblem problem(
          plan.solve_plan.dimension,
          action_for(descriptor->gmres.apply, descriptor->gmres.apply_data));
      result = generativeqc::response::solve_recycled_response_sequence(
          plan, problem, rhs,
          [&](std::size_t index, const generativeqc::response::GmresResult& data,
              std::size_t recycled_vectors, std::size_t required_workspace, double recycling_time) {
            descriptor->recycled_vector_counts[index] = recycled_vectors;
            descriptor->workspace_bytes[index] = required_workspace;
            descriptor->recycling_seconds[index] = recycling_time;
            const auto view = view_for(data, problem.dimension());
            const auto status = descriptor->publish(descriptor->publish_data, index, &view);
            if (status != GENERATIVEQC_STATUS_SUCCESS) throw CallbackFailure{status};
          },
          action_for(descriptor->gmres.precondition, descriptor->gmres.precondition_data),
          [&] { validate_recycled_sequence(*descriptor); },
          std::span(descriptor->recycled_vector_counts, rhs.columns),
          std::span(descriptor->workspace_bytes, rhs.columns),
          std::span(descriptor->recycling_seconds, rhs.columns),
          descriptor->gmres.flags & GENERATIVEQC_RESPONSE_COLLECT_BASIS);
    }
    *output = {sizeof(*output),
               GENERATIVEQC_ABI_VERSION,
               result.workspace_limited,
               result.rank_deficient_rhs,
               result.published_count,
               result.converged_count,
               result.operator_actions,
               result.preconditioner_actions,
               result.rhs_rank,
               result.peak_workspace_bytes,
               result.retained_solution_basis_bytes,
               result.rank_workspace_bytes,
               result.staging_peak_bytes};
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const CallbackFailure& failure) {
    return failure.status;
  } catch (const std::overflow_error&) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  } catch (...) {
    return generativeqc::api::map_exception();
  }
}

generativeqc_status generativeqc_response_recycled_sequence_solve_v2(
    const generativeqc_response_recycled_sequence_descriptor_v2* descriptor,
    generativeqc_response_recycled_sequence_summary_v2* output) {
  if (!descriptor || !output) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!abi_valid(*descriptor) || output->struct_size < sizeof(*output) ||
      output->abi_version != GENERATIVEQC_ABI_VERSION)
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if (descriptor->gmres.initial_guess ||
      (descriptor->rhs.columns &&
       (!descriptor->gmres.apply || !descriptor->publish || !descriptor->recycled_vector_counts ||
        !descriptor->workspace_bytes || !descriptor->recycling_seconds)))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  try {
    const auto solve = plan_for(descriptor->gmres);
    const auto rhs = recycled_columns_for(descriptor->rhs);
    const auto max_vectors =
        descriptor->max_vectors ? native_count(descriptor->max_vectors) : std::size_t{8};
    const auto max_retained_bytes = descriptor->max_retained_bytes
                                        ? native_count(descriptor->max_retained_bytes)
                                        : std::size_t{8U << 20};
    auto* external_recycle = descriptor->recycle ? &descriptor->recycle->data : nullptr;
    const auto existing_bytes = external_recycle ? external_recycle->storage_bytes() : 0;
    const auto plan = generativeqc::response::prepare_recycled_response_sequence(
        solve.dimension, solve.options, rhs.columns, native_count(descriptor->max_numeric_bytes),
        max_vectors, max_retained_bytes, existing_bytes);
    generativeqc::response::RecycledResponseSequenceResult result;
    if (external_recycle) {
      if (external_recycle->capacity().dimension != solve.dimension)
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      external_recycle->check_generation(descriptor->expected_generation);
      result.final_recycle_generation = external_recycle->generation();
    }
    if (!plan.request_count) {
      if (descriptor->validate) {
        const auto status = descriptor->validate(descriptor->validate_data);
        if (status != GENERATIVEQC_STATUS_SUCCESS) throw CallbackFailure{status};
      }
    } else {
      const generativeqc::response::LinearResponseProblem problem(
          plan.solve_plan.dimension,
          action_for(descriptor->gmres.apply, descriptor->gmres.apply_data));
      result = generativeqc::response::solve_recycled_response_sequence(
          plan, problem, rhs,
          [&](std::size_t index, const generativeqc::response::GmresResult& data,
              std::size_t recycled_vectors, std::size_t required_workspace, double recycling_time) {
            descriptor->recycled_vector_counts[index] = recycled_vectors;
            descriptor->workspace_bytes[index] = required_workspace;
            descriptor->recycling_seconds[index] = recycling_time;
            const auto view = view_for(data, problem.dimension());
            const auto status = descriptor->publish(descriptor->publish_data, index, &view);
            if (status != GENERATIVEQC_STATUS_SUCCESS) throw CallbackFailure{status};
          },
          action_for(descriptor->gmres.precondition, descriptor->gmres.precondition_data),
          [&] {
            if (descriptor->validate) {
              const auto status = descriptor->validate(descriptor->validate_data);
              if (status != GENERATIVEQC_STATUS_SUCCESS) throw CallbackFailure{status};
            }
          },
          std::span(descriptor->recycled_vector_counts, rhs.columns),
          std::span(descriptor->workspace_bytes, rhs.columns),
          std::span(descriptor->recycling_seconds, rhs.columns),
          descriptor->gmres.flags & GENERATIVEQC_RESPONSE_COLLECT_BASIS, external_recycle,
          descriptor->expected_generation);
    }
    *output = {sizeof(*output),
               GENERATIVEQC_ABI_VERSION,
               result.workspace_limited,
               result.rank_deficient_rhs,
               result.published_count,
               result.converged_count,
               result.operator_actions,
               result.preconditioner_actions,
               result.rhs_rank,
               result.peak_workspace_bytes,
               result.retained_solution_basis_bytes,
               result.rank_workspace_bytes,
               result.staging_peak_bytes,
               result.final_recycle_generation};
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const CallbackFailure& failure) {
    return failure.status;
  } catch (const std::overflow_error&) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  } catch (...) {
    return generativeqc::api::map_exception();
  }
}

generativeqc_status generativeqc_response_block_workspace_v1(
    const generativeqc_response_block_descriptor_v1* descriptor, std::uint64_t* workspace_bytes) {
  if (!descriptor || !workspace_bytes) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!abi_valid(*descriptor)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if (descriptor->gmres.initial_guess || descriptor->gmres.precondition)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  try {
    const auto gmres = plan_for(descriptor->gmres);
    const auto rhs_count = native_count(descriptor->rhs.columns);
    if (rhs_count == 0) {
      *workspace_bytes = 0;
      return GENERATIVEQC_STATUS_SUCCESS;
    }
    const auto plan = generativeqc::response::prepare_block_gmres(
        gmres.dimension, gmres.options, rhs_count, native_count(descriptor->max_numeric_bytes));
    *workspace_bytes = plan.workspace_bytes;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const std::overflow_error&) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  } catch (...) {
    return generativeqc::api::map_exception();
  }
}

generativeqc_status generativeqc_response_block_solve_v1(
    const generativeqc_response_block_descriptor_v1* descriptor,
    generativeqc_response_block_summary_v1* output) {
  if (!descriptor || !output) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!abi_valid(*descriptor) || output->struct_size < sizeof(*output) ||
      output->abi_version != GENERATIVEQC_ABI_VERSION)
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if (descriptor->gmres.initial_guess || descriptor->gmres.precondition ||
      (descriptor->rhs.columns && (!descriptor->gmres.apply || !descriptor->publish)))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  try {
    const auto gmres = plan_for(descriptor->gmres);
    const auto rhs = recycled_columns_for(descriptor->rhs);
    const auto plan = generativeqc::response::prepare_block_gmres(
        gmres.dimension, gmres.options, rhs.columns, native_count(descriptor->max_numeric_bytes));
    generativeqc::response::BlockGmresSummary summary;
    if (!plan.request_count) {
      if (descriptor->validate) {
        const auto status = descriptor->validate(descriptor->validate_data);
        if (status != GENERATIVEQC_STATUS_SUCCESS) throw CallbackFailure{status};
      }
    } else {
      const generativeqc::response::LinearResponseProblem problem(
          plan.dimension, action_for(descriptor->gmres.apply, descriptor->gmres.apply_data));
      summary = generativeqc::response::solve_block_gmres(
          plan, problem, rhs,
          [&](std::size_t index, const generativeqc::response::GmresResult& data,
              std::span<const double> basis, std::size_t basis_columns) {
            auto view = view_for(data, problem.dimension());
            view.basis = basis.empty() ? nullptr : basis.data();
            view.basis_columns = basis_columns;
            const auto status = descriptor->publish(descriptor->publish_data, index, &view);
            if (status != GENERATIVEQC_STATUS_SUCCESS) throw CallbackFailure{status};
          },
          [&] {
            if (descriptor->validate) {
              const auto status = descriptor->validate(descriptor->validate_data);
              if (status != GENERATIVEQC_STATUS_SUCCESS) throw CallbackFailure{status};
            }
          });
    }
    *output = {sizeof(*output),
               GENERATIVEQC_ABI_VERSION,
               summary.workspace_limited,
               summary.rank_deficient_rhs,
               summary.published_count,
               summary.converged_count,
               summary.operator_actions,
               summary.rhs_rank,
               summary.peak_workspace_bytes};
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const CallbackFailure& failure) {
    return failure.status;
  } catch (const std::overflow_error&) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  } catch (...) {
    return generativeqc::api::map_exception();
  }
}

generativeqc_status generativeqc_orbital_stability_davidson_v1(
    uint64_t dimension, const double* diagonal, generativeqc_response_action_v1 action,
    void* user_data, const generativeqc_orbital_stability_options_v1* options,
    generativeqc_orbital_stability_result_v1* output, double* lowest_eigenvector) {
  if (!output) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (output->struct_size < sizeof(*output) || output->abi_version != GENERATIVEQC_ABI_VERSION)
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  if (options) {
    if (options->struct_size < sizeof(*options) || options->abi_version != GENERATIVEQC_ABI_VERSION)
      return GENERATIVEQC_STATUS_ABI_MISMATCH;
    if (options->flags & ~GENERATIVEQC_ORBITAL_STABILITY_EXPLICIT_ZERO_COUNTS)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  try {
    const std::size_t n = native_count(dimension);
    if (n > 0 && (!diagonal || !action)) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    for (std::size_t i = 0; i < n; ++i) {
      if (!std::isfinite(diagonal[i])) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }

    generativeqc::scf::UhfStabilityOptions cpp_options{};
    if (options) {
      const bool explicit_zero =
          (options->flags & GENERATIVEQC_ORBITAL_STABILITY_EXPLICIT_ZERO_COUNTS) != 0;
      if (options->max_subspace_directions > 0)
        cpp_options.max_subspace_directions = native_count(options->max_subspace_directions);
      if (explicit_zero || options->complete_space_limit > 0)
        cpp_options.complete_space_limit = native_count(options->complete_space_limit);
      if (options->unit_seed_count > 0)
        cpp_options.unit_seed_count = native_count(options->unit_seed_count);
      if (explicit_zero || options->dense_seed_count > 0)
        cpp_options.dense_seed_count = native_count(options->dense_seed_count);
      if (explicit_zero || options->complement_probe_iterations > 0)
        cpp_options.complement_probe_iterations =
            native_count(options->complement_probe_iterations);
      if (options->tracked_roots > 0)
        cpp_options.tracked_roots = native_count(options->tracked_roots);
      if (explicit_zero || options->max_davidson_iterations > 0)
        cpp_options.max_davidson_iterations = native_count(options->max_davidson_iterations);
      if (!std::isfinite(options->instability_threshold) || options->instability_threshold < 0.0)
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      if (options->instability_threshold > 0.0)
        cpp_options.instability_threshold = options->instability_threshold;
      if (!std::isfinite(options->davidson_residual_tolerance) ||
          options->davidson_residual_tolerance < 0.0)
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      if (options->davidson_residual_tolerance > 0.0)
        cpp_options.davidson_residual_tolerance = options->davidson_residual_tolerance;
    }

    const std::span<const double> diag_span(diagonal, n);
    const generativeqc::scf::StabilityMatrixAction cpp_action =
        [action, user_data, n](std::span<const double> input) -> std::vector<double> {
      std::vector<double> result_vec(n, 0.0);
      if (n == 0) return result_vec;
      const auto status = action(user_data, input.data(), result_vec.data(), n);
      if (status != GENERATIVEQC_STATUS_SUCCESS) throw CallbackFailure{status};
      for (double v : result_vec) {
        if (!std::isfinite(v))
          throw std::runtime_error("orbital stability Hessian action returned nonfinite value");
      }
      return result_vec;
    };

    const auto solved =
        generativeqc::scf::check_internal_stability_operator(diag_span, cpp_action, cpp_options);

    int32_t c_status = GENERATIVEQC_ORBITAL_STABILITY_INCONCLUSIVE_SUBSPACE_LIMIT;
    switch (solved.status) {
      case generativeqc::scf::OrbitalStabilityStatus::CertifiedStable:
        c_status = GENERATIVEQC_ORBITAL_STABILITY_CERTIFIED_STABLE;
        break;
      case generativeqc::scf::OrbitalStabilityStatus::Unstable:
        c_status = GENERATIVEQC_ORBITAL_STABILITY_UNSTABLE;
        break;
      case generativeqc::scf::OrbitalStabilityStatus::InconclusiveSubspaceLimit:
        c_status = GENERATIVEQC_ORBITAL_STABILITY_INCONCLUSIVE_SUBSPACE_LIMIT;
        break;
    }

    if (lowest_eigenvector && n > 0) {
      if (solved.lowest_eigenvector.size() == n) {
        std::copy(solved.lowest_eigenvector.begin(), solved.lowest_eigenvector.end(),
                  lowest_eigenvector);
      } else {
        std::fill_n(lowest_eigenvector, n, 0.0);
      }
    }

    *output = {sizeof(*output),
               GENERATIVEQC_ABI_VERSION,
               c_status,
               solved.full_space_certified ? 1 : 0,
               solved.lowest_eigenvalue,
               solved.residual_norm,
               static_cast<uint64_t>(solved.total_rotation_dim),
               static_cast<uint64_t>(solved.searched_subspace_dim),
               static_cast<uint64_t>(solved.hessian_actions)};
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const CallbackFailure& failure) {
    return failure.status;
  } catch (const std::overflow_error&) {
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  } catch (...) {
    return generativeqc::api::map_exception();
  }
}

}  // extern "C"
