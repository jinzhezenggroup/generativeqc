#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "api/error.hpp"
#include "api/handles.hpp"
#include "generativeqc/generativeqc.h"
#include "methods/batch_capabilities.hpp"
#include "molecule/basis.hpp"
#include "runtime/bounded_workspace.hpp"
#include "scf/fleet.hpp"
#include "scf/hf_physical_audit.hpp"
#include "scf/progressive_hf.hpp"
#include "scf/system_projection.hpp"

namespace {
using Clock = std::chrono::steady_clock;
using Event = generativeqc::scf::ProgressiveHFEvent;
using Facet = generativeqc::methods::BatchHfProjection;
namespace transfer = generativeqc::scf::fleet_projection;
namespace audit = generativeqc::scf::physical_audit;

struct ContextDeleter {
  void operator()(generativeqc_context* handle) const noexcept {
    if (handle) generativeqc_context_destroy(handle);
  }
};

struct BatchDeleter {
  void operator()(generativeqc_batch* handle) const noexcept {
    if (handle) generativeqc_batch_destroy(handle);
  }
};

using ContextOwner = std::unique_ptr<generativeqc_context, ContextDeleter>;
using BatchOwner = std::unique_ptr<generativeqc_batch, BatchDeleter>;

double elapsed_seconds(Clock::time_point start) noexcept {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

void copy_text(const std::string& text, char (&destination)[512]) noexcept {
  std::memset(destination, 0, sizeof(destination));
  const auto length = std::min(text.size(), sizeof(destination) - 1);
  if (length) std::memcpy(destination, text.data(), length);
}

void copy_cstr(const char* text, char (&destination)[512]) noexcept {
  std::memset(destination, 0, sizeof(destination));
  if (!text) return;
  const auto length = std::min(std::strlen(text), sizeof(destination) - 1);
  if (length) std::memcpy(destination, text, length);
}

std::string context_error(const generativeqc_context* context,
                          generativeqc_status status) noexcept {
  if (context) {
    const char* detail = generativeqc_context_get_last_detail(context);
    if (detail && *detail) return detail;
  }
  const char* message = generativeqc_status_message(status);
  return message ? message : "native progressive HF failure";
}

constexpr std::uint64_t event_bit(Event event) noexcept {
  return std::uint64_t{1} << static_cast<std::uint32_t>(event);
}

bool valid_hf_method(generativeqc_method method) noexcept {
  return method == GENERATIVEQC_METHOD_RHF || method == GENERATIVEQC_METHOD_UHF;
}

void check_disjoint(const void* first, std::size_t first_bytes, const void* second,
                    std::size_t second_bytes) {
  if (!first || !second || !first_bytes || !second_bytes) return;
  if (generativeqc::runtime::ranges_overlap(first, first_bytes, second, second_bytes))
    throw std::invalid_argument("progressive HF request and output buffers overlap");
}

transfer::Controls decode_projection_controls(
    const generativeqc_hf_fleet_projection_controls_v1& input) {
  if (input.strict > 1 || input.reserved ||
      input.maximum_ao > std::numeric_limits<std::size_t>::max() ||
      input.maximum_host_bytes > std::numeric_limits<std::size_t>::max())
    throw std::invalid_argument("invalid native progressive projection controls");
  return {{input.relative_threshold, input.validation_tolerance, input.maximum_residual,
           static_cast<std::size_t>(input.maximum_ao), 0},
          static_cast<std::size_t>(input.maximum_host_bytes),
          input.strict != 0};
}

audit::Controls decode_audit_controls(const generativeqc_hf_physical_audit_controls_v1& input) {
  if (input.unrestricted > 1 || input.density_fitted > 1 || input.reserved ||
      input.maximum_host_bytes > std::numeric_limits<std::size_t>::max())
    throw std::invalid_argument("invalid physical HF audit metadata");
  return {bool(input.unrestricted), bool(input.density_fitted), input.diis_history,
          input.maximum_host_bytes, input.screening_tolerance,  input.metric_relative_threshold};
}

void publish_projection_item(const transfer::Item& item,
                             generativeqc_hf_fleet_projection_item_v1& output) noexcept {
  output = {};
  output.struct_size = sizeof(output);
  output.abi_version = GENERATIVEQC_ABI_VERSION;
  output.accepted = item.accepted ? 1u : 0u;
  output.spin_count = static_cast<std::uint32_t>(item.spins);
  output.numeric_workspace_bytes = item.numeric_workspace_bytes;
  output.source_energy = item.source_energy;
  output.source_iterations = item.source_iterations;
  copy_text(item.reason, output.reason);
  for (std::size_t spin = 0; spin < item.spins && spin < 2; ++spin) {
    const auto& value = item.diagnostics[spin];
    output.spins[spin] = {value.source_metric_rank,
                          value.target_metric_rank,
                          value.occupied_rank,
                          value.minimum_projected_norm_squared,
                          value.projection_residual,
                          value.normal_equation_residual,
                          value.metric_orthogonality_error,
                          value.electron_trace,
                          value.metric_idempotency_error};
  }
}

void collect_stage_diagnostics(const generativeqc_batch* batch,
                               const generativeqc_batch_item_result_descriptor& item,
                               generativeqc_progressive_hf_stage_result_v1& stage) noexcept {
  stage = {};
  stage.struct_size = sizeof(stage);
  stage.abi_version = GENERATIVEQC_ABI_VERSION;
  stage.status = item.status;
  stage.executed_backend = item.executed_backend;
  stage.bucket_id = item.bucket_id;
  stage.converged = item.converged;
  stage.iterations = item.iterations;
  stage.warm_start_used = item.warm_start_used;
  stage.warm_start_fallback = item.warm_start_fallback;
  stage.energy = item.energy;
  stage.energy_change = item.energy_change;
  stage.density_rms = item.density_rms;

  std::size_t required_detail = 0;
  const generativeqc_status detail_status = generativeqc_batch_get_item_failure_detail_v1(
      batch, 0, stage.status_detail, sizeof(stage.status_detail), &required_detail);
  if (detail_status != GENERATIVEQC_STATUS_SUCCESS &&
      required_detail > sizeof(stage.status_detail)) {
    std::string full_detail(required_detail, '\0');
    if (generativeqc_batch_get_item_failure_detail_v1(batch, 0, full_detail.data(),
                                                      full_detail.size(), &required_detail) ==
        GENERATIVEQC_STATUS_SUCCESS) {
      copy_cstr(full_detail.c_str(), stage.status_detail);
    }
  }

  std::uint64_t builds = 0;
  if (generativeqc_batch_get_last_fock_builds(batch, 0, &builds) == GENERATIVEQC_STATUS_SUCCESS) {
    stage.fock_builds_available = 1u;
    stage.fock_builds = builds;
  }

  generativeqc_precision_provenance precision{};
  precision.struct_size = sizeof(precision);
  precision.abi_version = GENERATIVEQC_ABI_VERSION;
  if (generativeqc_batch_get_precision_provenance(batch, 0, &precision) ==
      GENERATIVEQC_STATUS_SUCCESS) {
    stage.precision_available = 1u;
    stage.precision = precision;
  }

  generativeqc_initial_guess_diagnostic guess{};
  guess.struct_size = sizeof(guess);
  guess.abi_version = GENERATIVEQC_ABI_VERSION;
  if (generativeqc_batch_get_initial_guess_diagnostic(batch, 0, &guess) ==
      GENERATIVEQC_STATUS_SUCCESS) {
    stage.initial_guess_available = 1u;
    stage.initial_guess = guess;
  }

  generativeqc_incremental_direct_jk_diagnostic incremental{};
  incremental.struct_size = sizeof(incremental);
  incremental.abi_version = GENERATIVEQC_ABI_VERSION;
  if (generativeqc_batch_get_incremental_direct_jk_diagnostic(batch, 0, &incremental) ==
      GENERATIVEQC_STATUS_SUCCESS) {
    stage.incremental_direct_jk_available = 1u;
    stage.incremental_direct_jk = incremental;
  }

  generativeqc_scf_diagnostic scf_diag{};
  scf_diag.struct_size = sizeof(scf_diag);
  scf_diag.abi_version = GENERATIVEQC_ABI_VERSION;
  if (generativeqc_batch_get_scf_diagnostic(batch, 0, &scf_diag) == GENERATIVEQC_STATUS_SUCCESS) {
    stage.physical_residual_available = 1u;
    stage.physical_residual_rms = scf_diag.physical_residual_rms;
  }
}

}  // namespace

extern "C" GENERATIVEQC_API generativeqc_status
generativeqc_progressive_hf_execute_v1(const generativeqc_progressive_hf_request_v1* request,
                                       generativeqc_progressive_hf_result_v1* output) {
  // Validate ABI and pointer arguments transactionally before touching *output
  // or any caller-supplied array buffer.
  if (!request || !output) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(request) || !generativeqc::api::valid_descriptor(output))
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  constexpr std::uint32_t kAllowedFlags = GENERATIVEQC_PROGRESSIVE_HF_COMPUTE_TARGET_FORCES |
                                          GENERATIVEQC_PROGRESSIVE_HF_RUN_PHYSICAL_AUDIT;
  if ((request->flags & ~kAllowedFlags) != 0 || request->reserved != 0)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!request->source_context || !request->source_system || !request->source_method ||
      !request->target_context || !request->target_system || !request->target_method ||
      !request->projection_controls)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(request->source_context) ||
      !generativeqc::api::valid_descriptor(request->source_method) ||
      !generativeqc::api::valid_descriptor(request->target_context) ||
      !generativeqc::api::valid_descriptor(request->target_method) ||
      !generativeqc::api::valid_descriptor(request->projection_controls))
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  const bool compute_forces =
      (request->flags & GENERATIVEQC_PROGRESSIVE_HF_COMPUTE_TARGET_FORCES) != 0;
  const bool run_audit = (request->flags & GENERATIVEQC_PROGRESSIVE_HF_RUN_PHYSICAL_AUDIT) != 0;
  if (run_audit) {
    if (!request->audit_controls) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    if (!generativeqc::api::valid_descriptor(request->audit_controls))
      return GENERATIVEQC_STATUS_ABI_MISMATCH;
  }
  if (!valid_hf_method(request->source_method->method) ||
      request->source_method->method != request->target_method->method)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

  const auto atom_count = request->target_system->data.atoms.size();
  const auto coord_count = atom_count * 3u;
  const auto ao_count = generativeqc::molecule::ao_count(request->target_system->data);
  const std::uint32_t spin_count =
      request->target_method->method == GENERATIVEQC_METHOD_UHF ? 2u : 1u;
  const auto maximum_doubles = std::numeric_limits<std::size_t>::max() / sizeof(double);
  if (!atom_count || !ao_count || ao_count > maximum_doubles / ao_count)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto overlap_count = ao_count * ao_count;
  if (overlap_count > maximum_doubles / spin_count) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto density_count = overlap_count * spin_count;

  if (request->target_coordinates || request->target_coordinate_count) {
    if (!request->target_coordinates || request->target_coordinate_count != coord_count)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (compute_forces) {
    if (!request->target_forces || request->target_force_capacity < coord_count ||
        request->target_force_capacity > maximum_doubles)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (request->target_density || request->target_density_capacity) {
    if (!request->target_density || request->target_density_capacity < density_count ||
        request->target_density_capacity > maximum_doubles)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (run_audit) {
    if (!request->audit_overlap || request->audit_overlap_capacity < overlap_count ||
        request->audit_overlap_capacity > maximum_doubles)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  if (request->audit_device_budget_bytes > std::numeric_limits<std::size_t>::max())
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

  try {
    // Reject aliased output/request ranges before any scientific work.
    check_disjoint(request, sizeof(*request), output, sizeof(*output));
    const std::size_t forces_bytes = compute_forces ? coord_count * sizeof(double) : 0;
    const std::size_t density_bytes = request->target_density ? density_count * sizeof(double) : 0;
    const std::size_t overlap_bytes = run_audit ? overlap_count * sizeof(double) : 0;
    check_disjoint(request->target_forces, forces_bytes, output, sizeof(*output));
    check_disjoint(request->target_density, density_bytes, output, sizeof(*output));
    check_disjoint(request->audit_overlap, overlap_bytes, output, sizeof(*output));
    check_disjoint(request->target_forces, forces_bytes, request->target_density, density_bytes);
    check_disjoint(request->target_forces, forces_bytes, request->audit_overlap, overlap_bytes);
    check_disjoint(request->target_density, density_bytes, request->audit_overlap, overlap_bytes);
    if (request->target_coordinates) {
      const std::size_t coord_bytes = coord_count * sizeof(double);
      check_disjoint(request->target_coordinates, coord_bytes, request->target_forces,
                     forces_bytes);
      check_disjoint(request->target_coordinates, coord_bytes, request->target_density,
                     density_bytes);
      check_disjoint(request->target_coordinates, coord_bytes, request->audit_overlap,
                     overlap_bytes);
    }

    const auto projection_controls = decode_projection_controls(*request->projection_controls);
    const auto audit_controls =
        run_audit ? decode_audit_controls(*request->audit_controls) : audit::Controls{};

    generativeqc_progressive_hf_result_v1 published{};
    published.struct_size = sizeof(published);
    published.abi_version = GENERATIVEQC_ABI_VERSION;
    published.projection_status = GENERATIVEQC_PROGRESSIVE_PROJECTION_NOT_ATTEMPTED;
    published.audit_status = GENERATIVEQC_PROGRESSIVE_AUDIT_UNAVAILABLE;
    published.projection_item.struct_size = sizeof(published.projection_item);
    published.projection_item.abi_version = GENERATIVEQC_ABI_VERSION;
    published.target_spin_count = spin_count;
    published.target_ao_count = ao_count;

    std::uint64_t completed = 0;
    std::uint64_t flags = 0;
    std::vector<double> retained_density;
    std::vector<double> staged_forces(compute_forces ? coord_count : 0u, 0.0);
    std::vector<double> staged_overlap;
    generativeqc_backend target_executed_backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
    int target_device_id = -1;

    // Own source and target contexts/batches strictly inside this inner scope so
    // both prepared owners are guaranteed destroyed in reverse order BEFORE the
    // independent fixed-density target physical audit runs (and on any error).
    {
      ContextOwner source_context;
      BatchOwner source_batch;
      ContextOwner target_context;
      BatchOwner target_batch;

      // 1. PREPARE_SOURCE
      {
        const auto start = Clock::now();
        generativeqc_context* raw_context = nullptr;
        generativeqc_status status =
            generativeqc_context_create(request->source_context, &raw_context);
        if (status != GENERATIVEQC_STATUS_SUCCESS) {
          copy_text(context_error(nullptr, status), output->error_detail);
          return status;
        }
        source_context.reset(raw_context);

        auto source_method = *request->source_method;
        if (request->source_auxiliary)
          source_method.density_fitting_auxiliary_basis = request->source_auxiliary;
        const generativeqc_system* systems[1] = {request->source_system};
        generativeqc_batch* raw_batch = nullptr;
        status = generativeqc_batch_prepare(source_context.get(), systems, 1, &source_method,
                                            GENERATIVEQC_BATCH_ENABLE_WARM_STARTS, &raw_batch);
        if (status != GENERATIVEQC_STATUS_SUCCESS) {
          copy_text(context_error(source_context.get(), status), output->error_detail);
          return status;
        }
        source_batch.reset(raw_batch);
        published.source_setup_seconds = elapsed_seconds(start);
        completed |= event_bit(Event::prepare_source);
      }

      // 2. EXECUTE_SOURCE (energy only, non-strict: failed source falls back to cold target)
      bool source_succeeded = false;
      {
        const auto start = Clock::now();
        generativeqc_batch_item_result_descriptor item{};
        item.struct_size = sizeof(item);
        item.abi_version = GENERATIVEQC_ABI_VERSION;
        const generativeqc_status call_status =
            generativeqc_batch_execute(source_batch.get(), nullptr, 0, &item, 1);
        if (call_status != GENERATIVEQC_STATUS_SUCCESS) {
          copy_text(context_error(source_context.get(), call_status), output->error_detail);
          return call_status;
        }
        collect_stage_diagnostics(source_batch.get(), item, published.source);
        published.source_execution_seconds = elapsed_seconds(start);
        completed |= event_bit(Event::execute_source);
        source_succeeded = (item.status == GENERATIVEQC_STATUS_SUCCESS);
        if (source_succeeded) {
          flags |= 1u;
        } else {
          published.projection_status = GENERATIVEQC_PROGRESSIVE_PROJECTION_SKIPPED_FAILED_SOURCE;
          const char* reason = generativeqc_status_message(item.status);
          copy_cstr(reason, published.projection_item.reason);
        }
      }

      // 3. PREPARE_TARGET
      {
        const auto start = Clock::now();
        generativeqc_context* raw_context = nullptr;
        generativeqc_status status =
            generativeqc_context_create(request->target_context, &raw_context);
        if (status != GENERATIVEQC_STATUS_SUCCESS) {
          copy_text(context_error(nullptr, status), output->error_detail);
          return status;
        }
        target_context.reset(raw_context);
        target_device_id = target_context->state.device_id;

        auto target_method = *request->target_method;
        if (request->target_auxiliary)
          target_method.density_fitting_auxiliary_basis = request->target_auxiliary;
        const generativeqc_system* systems[1] = {request->target_system};
        generativeqc_batch* raw_batch = nullptr;
        status = generativeqc_batch_prepare(target_context.get(), systems, 1, &target_method,
                                            GENERATIVEQC_BATCH_ENABLE_WARM_STARTS, &raw_batch);
        if (status != GENERATIVEQC_STATUS_SUCCESS) {
          copy_text(context_error(target_context.get(), status), output->error_detail);
          return status;
        }
        target_batch.reset(raw_batch);
        published.target_setup_seconds = elapsed_seconds(start);
        completed |= event_bit(Event::prepare_target);
      }

      // 4. PROJECT (only if source succeeded; rejection/budget refusal falls back cold)
      if (source_succeeded) {
        const auto start = Clock::now();
        try {
          auto* target_facet = dynamic_cast<Facet*>(target_batch->plan.get());
          const auto* source_facet = dynamic_cast<const Facet*>(source_batch->plan.get());
          if (!target_facet || !source_facet) {
            throw generativeqc::scf::system_projection::Unsupported(
                "prepared owner has no HF projection facet");
          }
          transfer::Coordinates coords;
          if (request->target_coordinates) {
            coords.resize(1);
            coords[0] = std::span<const double>{request->target_coordinates, coord_count};
          }
          // Allow CPU/CUDA cross-backend host projection inside the native
          // progressive controller; non-strict policy records per-item rejection.
          auto effective_controls = projection_controls;
          effective_controls.strict = false;
          const auto result = target_facet->projection_fleet().initialize_from(
              source_facet->projection_fleet(), coords, effective_controls, true);
          publish_projection_item(result.items[0], published.projection_item);
          published.projection_status = result.items[0].accepted
                                            ? GENERATIVEQC_PROGRESSIVE_PROJECTION_ACCEPTED
                                            : GENERATIVEQC_PROGRESSIVE_PROJECTION_REJECTED;
        } catch (const std::bad_alloc& error) {
          published.projection_status = GENERATIVEQC_PROGRESSIVE_PROJECTION_REJECTED;
          published.projection_item.accepted = 0u;
          copy_cstr(error.what(), published.projection_item.reason);
        } catch (const generativeqc::scf::projection::Rejected& error) {
          published.projection_status = GENERATIVEQC_PROGRESSIVE_PROJECTION_REJECTED;
          published.projection_item.accepted = 0u;
          copy_cstr(error.what(), published.projection_item.reason);
        } catch (const generativeqc::scf::system_projection::Unsupported& error) {
          published.projection_status = GENERATIVEQC_PROGRESSIVE_PROJECTION_REJECTED;
          published.projection_item.accepted = 0u;
          copy_cstr(error.what(), published.projection_item.reason);
        }
        published.projection_seconds = elapsed_seconds(start);
        completed |= event_bit(Event::project);
      }

      // 5. EXECUTE_TARGET (non-strict; always executes exact target model)
      bool target_succeeded = false;
      bool target_converged = false;
      {
        const auto start = Clock::now();
        generativeqc_batch_item_result_descriptor item{};
        item.struct_size = sizeof(item);
        item.abi_version = GENERATIVEQC_ABI_VERSION;
        if (compute_forces) {
          item.forces = staged_forces.data();
          item.force_count = static_cast<std::uint32_t>(coord_count);
        }
        const generativeqc_status call_status =
            generativeqc_batch_execute(target_batch.get(), nullptr, 0, &item, 1);
        if (call_status != GENERATIVEQC_STATUS_SUCCESS) {
          copy_text(context_error(target_context.get(), call_status), output->error_detail);
          return call_status;
        }
        collect_stage_diagnostics(target_batch.get(), item, published.target);
        published.target_execution_seconds = elapsed_seconds(start);
        completed |= event_bit(Event::execute_target);
        target_succeeded = (item.status == GENERATIVEQC_STATUS_SUCCESS);
        target_converged = target_succeeded && (item.converged != 0u);
        target_executed_backend = item.executed_backend;
        const std::uint32_t target_flags =
            (target_succeeded ? 1u : 0u) | (target_converged ? 2u : 0u);
        flags |= static_cast<std::uint64_t>(target_flags) << 1u;
      }

      // 6. RETAIN_TARGET (only if target succeeded and converged)
      if (target_succeeded && target_converged) {
        generativeqc_hf_warm_state warm{};
        warm.struct_size = sizeof(warm);
        warm.abi_version = GENERATIVEQC_ABI_VERSION;
        generativeqc_status status =
            generativeqc_batch_get_hf_warm_state(target_batch.get(), 0, &warm);
        if (status != GENERATIVEQC_STATUS_SUCCESS) {
          copy_text(context_error(target_context.get(), status), output->error_detail);
          return status;
        }
        if (warm.present && warm.density_count == density_count) {
          retained_density.resize(density_count);
          std::vector<double> coord_scratch(warm.coordinate_count);
          warm.density = retained_density.data();
          warm.coordinates = coord_scratch.data();
          status = generativeqc_batch_get_hf_warm_state(target_batch.get(), 0, &warm);
          if (status != GENERATIVEQC_STATUS_SUCCESS) {
            copy_text(context_error(target_context.get(), status), output->error_detail);
            return status;
          }
          published.target_density_retained = 1u;
          flags |= std::uint64_t{1} << 3u;
        }
        completed |= event_bit(Event::retain_target);
      }

      // 7. CLOSE_TARGET (batch before context, strictly before AUDIT_TARGET)
      {
        const auto start = Clock::now();
        target_batch.reset();
        target_context.reset();
        published.target_cleanup_seconds = elapsed_seconds(start);
        completed |= event_bit(Event::close_target);
      }

      // 8. CLOSE_SOURCE (batch before context, strictly before AUDIT_TARGET)
      {
        const auto start = Clock::now();
        source_batch.reset();
        source_context.reset();
        published.source_cleanup_seconds = elapsed_seconds(start);
        completed |= event_bit(Event::close_source);
      }
    }

    // 9. AUDIT_TARGET (runs only after both prepared batches & contexts closed)
    if (run_audit && published.target_density_retained) {
      const auto start = Clock::now();
      try {
        const auto audit_backend = target_executed_backend == GENERATIVEQC_BACKEND_CUDA
                                       ? generativeqc::scf::FockBackend::Cuda
                                       : generativeqc::scf::FockBackend::Cpu;
        const auto evaluated = audit::evaluate(
            request->target_system->data,
            request->target_auxiliary ? &request->target_auxiliary->data : nullptr, audit_controls,
            retained_density, published.target.energy, audit_backend,
            audit_backend == generativeqc::scf::FockBackend::Cuda ? target_device_id : -1,
            static_cast<std::size_t>(request->audit_device_budget_bytes),
            request->audit_min_provider_host_bytes);
        if (evaluated.overlap.size() != overlap_count)
          throw std::runtime_error("inconsistent physical HF audit overlap extent");
        staged_overlap = evaluated.overlap;
        published.audit_status = GENERATIVEQC_PROGRESSIVE_AUDIT_SUCCEEDED;
        published.audit_energy = evaluated.energy;
        published.audit_energy_difference = evaluated.energy_difference;
        published.audit_maximum_commutator = evaluated.maximum_commutator;
        published.audit_rms_commutator = evaluated.rms_commutator;
        published.audit_fock_builds = evaluated.fock_builds;
        published.audit_auxiliary_rank = evaluated.auxiliary_rank;
      } catch (const std::bad_alloc&) {
        published.audit_status = GENERATIVEQC_PROGRESSIVE_AUDIT_BUDGET_EXHAUSTED;
        copy_cstr(
            "physical verification host budget exhausted: native physical verification exceeds "
            "host budget",
            published.audit_error);
      } catch (const std::exception& error) {
        published.audit_status = GENERATIVEQC_PROGRESSIVE_AUDIT_FAILED;
        copy_cstr(error.what(), published.audit_error);
      }
      published.verification_seconds = elapsed_seconds(start);
      completed |= event_bit(Event::audit_target);
    }

    // Atomic no-throw publication into caller buffers.
    published.receipt[0] = completed;
    published.receipt[1] = flags;
    if (compute_forces && published.target.status == GENERATIVEQC_STATUS_SUCCESS) {
      std::copy(staged_forces.begin(), staged_forces.end(), request->target_forces);
    }
    if (published.target_density_retained && request->target_density) {
      std::copy(retained_density.begin(), retained_density.end(), request->target_density);
    }
    if (published.audit_status == GENERATIVEQC_PROGRESSIVE_AUDIT_SUCCEEDED) {
      std::copy(staged_overlap.begin(), staged_overlap.end(), request->audit_overlap);
    }
    *output = published;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const std::exception& error) {
    // Only invalid-argument/overflow exceptions before publication can land here.
    return generativeqc::api::map_exception(nullptr);
  } catch (...) {
    return GENERATIVEQC_STATUS_INTERNAL_ERROR;
  }
}
