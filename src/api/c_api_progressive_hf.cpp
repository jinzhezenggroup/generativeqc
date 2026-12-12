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
#include "scf/progressive_adaptive.hpp"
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

template <std::size_t N>
void copy_text_n(const std::string& text, char (&destination)[N]) noexcept {
  std::memset(destination, 0, sizeof(destination));
  const auto length = std::min(text.size(), N - 1);
  if (length) std::memcpy(destination, text.data(), length);
}

template <std::size_t N>
void copy_cstr_n(const char* text, char (&destination)[N]) noexcept {
  std::memset(destination, 0, sizeof(destination));
  if (!text) return;
  const auto length = std::min(std::strlen(text), N - 1);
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

namespace {

namespace adaptive = generativeqc::scf::adaptive;

adaptive::Controls decode_adaptive_controls(
    const generativeqc_progressive_hf_adaptive_controls_v1& input) {
  constexpr std::uint32_t kAllowed = GENERATIVEQC_PROGRESSIVE_ADAPTIVE_FOCK_BUDGET_PRESENT |
                                     GENERATIVEQC_PROGRESSIVE_ADAPTIVE_COST_BUDGET_PRESENT |
                                     GENERATIVEQC_PROGRESSIVE_ADAPTIVE_TARGET_COST_PRESENT |
                                     GENERATIVEQC_PROGRESSIVE_ADAPTIVE_START_ACTIVE;
  if ((input.flags & ~kAllowed) != 0)
    throw std::invalid_argument("invalid adaptive progressive HF control flags");
  adaptive::Controls controls;
  controls.fock_budget_present =
      (input.flags & GENERATIVEQC_PROGRESSIVE_ADAPTIVE_FOCK_BUDGET_PRESENT) != 0;
  controls.cost_budget_present =
      (input.flags & GENERATIVEQC_PROGRESSIVE_ADAPTIVE_COST_BUDGET_PRESENT) != 0;
  controls.target_cost_present =
      (input.flags & GENERATIVEQC_PROGRESSIVE_ADAPTIVE_TARGET_COST_PRESENT) != 0;
  controls.start_active = (input.flags & GENERATIVEQC_PROGRESSIVE_ADAPTIVE_START_ACTIVE) != 0;
  controls.minimum_target_ao = input.minimum_target_ao;
  controls.maximum_total_iterations = input.maximum_total_iterations;
  controls.maximum_total_fock_builds = input.maximum_total_fock_builds;
  controls.reserved_target_iterations = input.reserved_target_iterations;
  controls.maximum_estimated_cost_units = input.maximum_estimated_cost_units;
  controls.target_estimated_cost_units = input.target_estimated_cost_units;
  controls.maximum_source_cost_fraction = input.maximum_source_cost_fraction;
  controls.maximum_overlap_condition = input.maximum_overlap_condition;
  controls.maximum_condition_estimate = input.maximum_condition_estimate;
  controls.enter_ratio = input.enter_ratio;
  controls.release_ratio = input.release_ratio;
  controls.promotion_residual_target = input.promotion_residual_target;
  if (!adaptive::valid_controls(controls))
    throw std::invalid_argument("invalid adaptive progressive HF control thresholds");
  return controls;
}

adaptive::SourceEvidence decode_source_evidence(
    const generativeqc_progressive_hf_source_spec_v1& input) {
  constexpr std::uint32_t kAllowed = GENERATIVEQC_PROGRESSIVE_SOURCE_COST_PRESENT |
                                     GENERATIVEQC_PROGRESSIVE_SOURCE_ERROR_PRESENT |
                                     GENERATIVEQC_PROGRESSIVE_SOURCE_EVIDENCE_OBSERVED |
                                     GENERATIVEQC_PROGRESSIVE_SOURCE_CONDITION_PRESENT;
  if ((input.flags & ~kAllowed) != 0 || input.reserved != 0)
    throw std::invalid_argument("invalid adaptive progressive HF source flags");
  adaptive::SourceEvidence evidence;
  evidence.cost_present = (input.flags & GENERATIVEQC_PROGRESSIVE_SOURCE_COST_PRESENT) != 0;
  evidence.error_present = (input.flags & GENERATIVEQC_PROGRESSIVE_SOURCE_ERROR_PRESENT) != 0;
  evidence.evidence_observed =
      (input.flags & GENERATIVEQC_PROGRESSIVE_SOURCE_EVIDENCE_OBSERVED) != 0;
  evidence.condition_present =
      (input.flags & GENERATIVEQC_PROGRESSIVE_SOURCE_CONDITION_PRESENT) != 0;
  evidence.estimated_cost_units = input.estimated_cost_units;
  evidence.error_estimate = input.error_estimate;
  evidence.error_allowance = input.error_allowance;
  evidence.estimator_condition = input.estimator_condition;
  if (!adaptive::valid_source_evidence(evidence))
    throw std::invalid_argument("invalid adaptive progressive HF source evidence");
  return evidence;
}

generativeqc::core::System system_with_coordinates(const generativeqc::core::System& base,
                                                   const double* coordinates,
                                                   std::size_t coord_count) {
  generativeqc::core::System copy = base;
  if (!coordinates) return copy;
  if (coord_count != copy.atoms.size() * 3u ||
      !std::all_of(coordinates, coordinates + coord_count,
                   [](double value) { return std::isfinite(value); })) {
    throw std::invalid_argument("invalid target coordinates for adaptive progressive HF");
  }
  for (std::size_t atom = 0; atom < copy.atoms.size(); ++atom) {
    std::copy_n(coordinates + 3u * atom, 3u, copy.atoms[atom].position.begin());
  }
  return copy;
}

double max_projection_residual(const generativeqc_hf_fleet_projection_item_v1& item) noexcept {
  double maximum = 0.0;
  for (std::uint32_t spin = 0; spin < item.spin_count && spin < 2u; ++spin) {
    maximum = std::max(maximum, item.spins[spin].projection_residual);
  }
  return maximum;
}

}  // namespace

extern "C" GENERATIVEQC_API generativeqc_status generativeqc_progressive_hf_execute_adaptive_v1(
    const generativeqc_progressive_hf_adaptive_request_v1* request,
    generativeqc_progressive_hf_adaptive_result_v1* output) {
  // Validate ABI, bounds, and non-overlapping buffers transactionally before touching *output.
  if (!request || !output) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(request) || !generativeqc::api::valid_descriptor(output))
    return GENERATIVEQC_STATUS_ABI_MISMATCH;
  constexpr std::uint32_t kAllowedFlags = GENERATIVEQC_PROGRESSIVE_HF_COMPUTE_TARGET_FORCES |
                                          GENERATIVEQC_PROGRESSIVE_HF_RUN_PHYSICAL_AUDIT;
  if ((request->flags & ~kAllowedFlags) != 0) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (request->source_count > GENERATIVEQC_PROGRESSIVE_ADAPTIVE_MAX_SOURCES)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if ((request->source_count == 0) != (request->sources == nullptr))
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!request->adaptive_controls || !request->target_context || !request->target_system ||
      !request->target_method || !request->projection_controls)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  if (!generativeqc::api::valid_descriptor(request->adaptive_controls) ||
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
  if (!valid_hf_method(request->target_method->method)) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;

  for (std::uint32_t i = 0; i < request->source_count; ++i) {
    const auto& spec = request->sources[i];
    if (!generativeqc::api::valid_descriptor(&spec)) return GENERATIVEQC_STATUS_ABI_MISMATCH;
    if (!spec.context || !spec.system || !spec.method) return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    if (!generativeqc::api::valid_descriptor(spec.context) ||
        !generativeqc::api::valid_descriptor(spec.method))
      return GENERATIVEQC_STATUS_ABI_MISMATCH;
    if (spec.method->method != request->target_method->method)
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }

  const auto atom_count = request->target_system->data.atoms.size();
  const auto coord_count = atom_count * 3u;
  const auto target_ao = generativeqc::molecule::ao_count(request->target_system->data);
  const std::uint32_t spin_count =
      request->target_method->method == GENERATIVEQC_METHOD_UHF ? 2u : 1u;
  const auto maximum_doubles = std::numeric_limits<std::size_t>::max() / sizeof(double);
  if (!atom_count || !target_ao || target_ao > maximum_doubles / target_ao)
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  const auto overlap_count = target_ao * target_ao;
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

    const auto adaptive_controls = decode_adaptive_controls(*request->adaptive_controls);
    const auto projection_controls = decode_projection_controls(*request->projection_controls);
    const auto audit_controls =
        run_audit ? decode_audit_controls(*request->audit_controls) : audit::Controls{};
    std::vector<adaptive::SourceEvidence> source_evidence(request->source_count);
    for (std::uint32_t i = 0; i < request->source_count; ++i) {
      source_evidence[i] = decode_source_evidence(request->sources[i]);
    }
    const auto target_sys_at_coords = system_with_coordinates(
        request->target_system->data, request->target_coordinates, coord_count);
    const bool unrestricted = request->target_method->method == GENERATIVEQC_METHOD_UHF;
    const bool target_fitted =
        request->target_method->density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE;
    const std::size_t target_aux_ao =
        request->target_auxiliary
            ? generativeqc::molecule::ao_count(request->target_auxiliary->data)
            : 0u;

    generativeqc_progressive_hf_adaptive_result_v1 published{};
    published.struct_size = sizeof(published);
    published.abi_version = GENERATIVEQC_ABI_VERSION;
    published.decision = GENERATIVEQC_PROGRESSIVE_ADAPTIVE_TARGET_ONLY;
    published.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_NONE;
    published.source_count = request->source_count;
    published.selected_source_index = -1;
    published.projection_status = GENERATIVEQC_PROGRESSIVE_PROJECTION_NOT_ATTEMPTED;
    published.audit_status = GENERATIVEQC_PROGRESSIVE_AUDIT_UNAVAILABLE;
    published.target_spin_count = spin_count;
    published.target_ao_count = target_ao;
    published.total_fock_builds_available = 1u;
    published.final_projection_item.struct_size = sizeof(published.final_projection_item);
    published.final_projection_item.abi_version = GENERATIVEQC_ABI_VERSION;
    published.target.struct_size = sizeof(published.target);
    published.target.abi_version = GENERATIVEQC_ABI_VERSION;
    for (std::uint32_t i = 0; i < GENERATIVEQC_PROGRESSIVE_ADAPTIVE_MAX_SOURCES; ++i) {
      auto& entry = published.sources[i];
      entry.struct_size = sizeof(entry);
      entry.abi_version = GENERATIVEQC_ABI_VERSION;
      entry.disposition = GENERATIVEQC_PROGRESSIVE_SOURCE_NOT_EVALUATED;
      entry.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_NONE;
      entry.stage.struct_size = sizeof(entry.stage);
      entry.stage.abi_version = GENERATIVEQC_ABI_VERSION;
      entry.projection_item.struct_size = sizeof(entry.projection_item);
      entry.projection_item.abi_version = GENERATIVEQC_ABI_VERSION;
    }

    // 1. Adaptive preflight: evaluate target/source overlap conditioning, cost ratios,
    // estimator conditioning, projection compatibility, and initial budgets with zero SCF work.
    std::vector<std::uint32_t> admissible;
    bool estimator_conditioning_refused = false;
    bool overlap_conditioning_refused = false;
    bool budget_refused = false;
    bool projection_unsupported = false;
    std::string preflight_detail;
    {
      const auto start = Clock::now();
      if (request->source_count == 0) {
        published.decision = GENERATIVEQC_PROGRESSIVE_ADAPTIVE_TARGET_ONLY;
        published.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_NO_SOURCES;
        preflight_detail = "no candidate source stages configured; executing target-only";
      } else if (adaptive_controls.minimum_target_ao > 0 &&
                 target_ao < adaptive_controls.minimum_target_ao) {
        published.decision = GENERATIVEQC_PROGRESSIVE_ADAPTIVE_TARGET_ONLY;
        published.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_TINY_TARGET;
        preflight_detail =
            "target AO count is below minimum_target_ao; skipping staging to avoid overhead";
        for (std::uint32_t i = 0; i < request->source_count; ++i) {
          published.sources[i].ao_count =
              generativeqc::molecule::ao_count(request->sources[i].system->data);
          published.sources[i].disposition = GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_COST;
          published.sources[i].reason_code = GENERATIVEQC_PROGRESSIVE_REASON_TINY_TARGET;
          copy_text_n(preflight_detail, published.sources[i].reason_detail);
        }
      } else {
        // Check target all-electron / through-g projection compatibility before overlap solve.
        bool target_supported = target_sys_at_coords.ecp_terms.empty();
        for (const auto& atom : target_sys_at_coords.atoms) {
          if (atom.ecp_core) target_supported = false;
        }
        for (const auto& shell : target_sys_at_coords.shells) {
          if (shell.angular_momentum > 4) target_supported = false;
        }
        if (!target_supported) {
          projection_unsupported = true;
          published.decision = GENERATIVEQC_PROGRESSIVE_ADAPTIVE_TARGET_ONLY;
          published.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_PROJECTION_UNSUPPORTED;
          preflight_detail =
              "target system is outside native all-electron through-g projection domain; "
              "executing target-only";
          for (std::uint32_t i = 0; i < request->source_count; ++i) {
            published.sources[i].ao_count =
                generativeqc::molecule::ao_count(request->sources[i].system->data);
            published.sources[i].disposition = GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_UNSUPPORTED;
            published.sources[i].reason_code =
                GENERATIVEQC_PROGRESSIVE_REASON_PROJECTION_UNSUPPORTED;
            copy_text_n(preflight_detail, published.sources[i].reason_detail);
          }
        } else {
          const auto target_cond = adaptive::measure_overlap_condition(
              target_sys_at_coords, projection_controls.policy.maximum_ao,
              projection_controls.maximum_host_bytes);
          published.target_overlap_condition_number = target_cond.condition_number;
          if (!target_cond.ok ||
              target_cond.condition_number > adaptive_controls.maximum_overlap_condition) {
            overlap_conditioning_refused = true;
            published.decision = GENERATIVEQC_PROGRESSIVE_ADAPTIVE_FALLBACK_TARGET_ONLY;
            published.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_OVERLAP_CONDITIONING;
            preflight_detail =
                target_cond.ok
                    ? "target overlap condition number exceeds maximum_overlap_condition; "
                      "falling back to strict target-only"
                    : ("target overlap conditioning check failed: " + target_cond.reason);
            for (std::uint32_t i = 0; i < request->source_count; ++i) {
              published.sources[i].ao_count =
                  generativeqc::molecule::ao_count(request->sources[i].system->data);
              published.sources[i].disposition =
                  GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_CONDITIONING;
              published.sources[i].reason_code =
                  GENERATIVEQC_PROGRESSIVE_REASON_OVERLAP_CONDITIONING;
              copy_text_n(preflight_detail, published.sources[i].reason_detail);
            }
          } else {
            const adaptive::BudgetUsage initial_usage{};
            for (std::uint32_t i = 0; i < request->source_count; ++i) {
              const auto& spec = request->sources[i];
              const auto& ev = source_evidence[i];
              auto& out_src = published.sources[i];
              const std::size_t source_ao = generativeqc::molecule::ao_count(spec.system->data);
              const std::size_t source_aux_ao =
                  spec.auxiliary ? generativeqc::molecule::ao_count(spec.auxiliary->data) : 0u;
              const bool source_fitted =
                  spec.method->density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE;
              out_src.ao_count = source_ao;
              out_src.relative_cost_ratio = adaptive::compute_relative_cost(
                  ev, source_ao, source_aux_ao, source_fitted, adaptive_controls, target_ao,
                  target_aux_ao, target_fitted);

              // Check estimator conditioning first (fail-closed policy matching progressive_guard).
              const auto est_cond = adaptive::check_estimator_conditioning(ev, adaptive_controls);
              if (!est_cond.usable) {
                estimator_conditioning_refused = true;
                out_src.disposition = GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_CONDITIONING;
                out_src.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_ESTIMATOR_CONDITIONING;
                copy_text_n(est_cond.reason, out_src.reason_detail);
                preflight_detail = est_cond.reason;
                // Fail closed immediately on untrusted estimator conditioning.
                admissible.clear();
                for (std::uint32_t j = 0; j < request->source_count; ++j) {
                  if (j == i) continue;
                  if (published.sources[j].disposition ==
                      GENERATIVEQC_PROGRESSIVE_SOURCE_NOT_EVALUATED) {
                    published.sources[j].ao_count =
                        generativeqc::molecule::ao_count(request->sources[j].system->data);
                  }
                  published.sources[j].disposition =
                      GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_CONDITIONING;
                  published.sources[j].reason_code =
                      GENERATIVEQC_PROGRESSIVE_REASON_ESTIMATOR_CONDITIONING;
                  copy_text_n(est_cond.reason, published.sources[j].reason_detail);
                }
                break;
              }

              // Check projection domain compatibility and host memory budget.
              try {
                const generativeqc::scf::system_projection::Controls sys_ctrl{
                    projection_controls.policy, unrestricted,
                    projection_controls.maximum_host_bytes};
                const auto cap = generativeqc::scf::system_projection::capacity(
                    target_sys_at_coords, spec.system->data, sys_ctrl);
                if (cap.numeric_workspace_bytes > projection_controls.maximum_host_bytes) {
                  budget_refused = true;
                  out_src.disposition = GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_BUDGET;
                  out_src.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_BUDGET_EXCEEDED;
                  copy_cstr_n("source projection workspace exceeds maximum_host_bytes",
                              out_src.reason_detail);
                  continue;
                }
              } catch (const generativeqc::scf::system_projection::Unsupported& error) {
                projection_unsupported = true;
                out_src.disposition = GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_UNSUPPORTED;
                out_src.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_PROJECTION_UNSUPPORTED;
                copy_cstr_n(error.what(), out_src.reason_detail);
                continue;
              } catch (const generativeqc::scf::projection::Rejected& error) {
                overlap_conditioning_refused = true;
                out_src.disposition = GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_CONDITIONING;
                out_src.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_PROJECTION_REJECTED;
                copy_cstr_n(error.what(), out_src.reason_detail);
                continue;
              }

              // Cost-benefit gate: skip candidate sources that are not meaningfully cheaper.
              if (out_src.relative_cost_ratio > adaptive_controls.maximum_source_cost_fraction) {
                out_src.disposition = GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_COST;
                out_src.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_COST_RATIO;
                copy_cstr_n("source relative cost ratio exceeds maximum_source_cost_fraction",
                            out_src.reason_detail);
                continue;
              }

              // Source overlap metric conditioning gate.
              const auto src_cond = adaptive::measure_overlap_condition(
                  spec.system->data, projection_controls.policy.maximum_ao,
                  projection_controls.maximum_host_bytes);
              out_src.overlap_condition_number = src_cond.condition_number;
              if (!src_cond.ok ||
                  src_cond.condition_number > adaptive_controls.maximum_overlap_condition) {
                overlap_conditioning_refused = true;
                out_src.disposition = GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_CONDITIONING;
                out_src.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_OVERLAP_CONDITIONING;
                copy_text_n(
                    src_cond.ok
                        ? "source overlap condition number exceeds maximum_overlap_condition"
                        : ("source overlap conditioning check failed: " + src_cond.reason),
                    out_src.reason_detail);
                continue;
              }

              // Initial work/cost budget admission gate (preserving reserved target headroom).
              const auto bcheck = adaptive::check_source_budget(
                  initial_usage, static_cast<std::uint64_t>(spec.method->max_iterations), ev,
                  adaptive_controls, run_audit);
              if (!bcheck.admitted) {
                budget_refused = true;
                out_src.disposition = GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_BUDGET;
                out_src.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_BUDGET_EXCEEDED;
                copy_text_n(bcheck.reason, out_src.reason_detail);
                continue;
              }

              admissible.push_back(i);
            }

            if (admissible.empty()) {
              if (estimator_conditioning_refused) {
                published.decision = GENERATIVEQC_PROGRESSIVE_ADAPTIVE_FALLBACK_TARGET_ONLY;
                published.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_ESTIMATOR_CONDITIONING;
              } else if (overlap_conditioning_refused) {
                published.decision = GENERATIVEQC_PROGRESSIVE_ADAPTIVE_FALLBACK_TARGET_ONLY;
                published.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_OVERLAP_CONDITIONING;
                preflight_detail =
                    "all candidate sources failed conditioning or projection preflight; "
                    "falling back to strict target-only";
              } else if (budget_refused) {
                published.decision = GENERATIVEQC_PROGRESSIVE_ADAPTIVE_FALLBACK_TARGET_ONLY;
                published.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_BUDGET_EXCEEDED;
                preflight_detail =
                    "no candidate source fits within the progressive budget while preserving "
                    "target headroom; executing strict target-only";
              } else if (projection_unsupported) {
                published.decision = GENERATIVEQC_PROGRESSIVE_ADAPTIVE_TARGET_ONLY;
                published.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_PROJECTION_UNSUPPORTED;
                preflight_detail =
                    "no candidate source supports native projection; executing target-only";
              } else {
                published.decision = GENERATIVEQC_PROGRESSIVE_ADAPTIVE_TARGET_ONLY;
                published.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_COST_RATIO;
                preflight_detail =
                    "no candidate source met maximum_source_cost_fraction; executing target-only";
              }
            }
          }
        }
      }
      published.preflight_seconds = elapsed_seconds(start);
    }

    std::vector<double> retained_density;
    std::vector<double> staged_forces(compute_forces ? coord_count : 0u, 0.0);
    std::vector<double> staged_overlap;
    generativeqc_backend target_executed_backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
    int target_device_id = -1;
    adaptive::BudgetUsage usage{};
    bool hysteresis_active = adaptive_controls.start_active;
    std::uint32_t stop_reason_code = GENERATIVEQC_PROGRESSIVE_REASON_NONE;
    std::string decision_detail = preflight_detail;

    // 2. Bounded adaptive source progression and mandatory exact target solve.
    // All prepared contexts and batches stay inside this inner scope so every owner
    // is destroyed before the independent fixed-density target physical audit runs.
    {
      ContextOwner active_source_context;
      BatchOwner active_source_batch;
      int active_source_index = -1;

      for (std::size_t pos = 0; pos < admissible.size(); ++pos) {
        const std::uint32_t idx = admissible[pos];
        const auto& spec = request->sources[idx];
        const auto& ev = source_evidence[idx];
        auto& out_src = published.sources[idx];

        if (pos > 0) {
          const auto bcheck = adaptive::check_source_budget(
              usage, static_cast<std::uint64_t>(spec.method->max_iterations), ev, adaptive_controls,
              run_audit);
          if (!bcheck.admitted) {
            out_src.disposition = GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_BUDGET;
            out_src.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_PROMOTION_STOPPED_BY_BUDGET;
            copy_text_n(bcheck.reason, out_src.reason_detail);
            for (std::size_t rem = pos + 1; rem < admissible.size(); ++rem) {
              auto& rem_src = published.sources[admissible[rem]];
              rem_src.disposition = GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_BUDGET;
              rem_src.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_PROMOTION_STOPPED_BY_BUDGET;
              copy_text_n(bcheck.reason, rem_src.reason_detail);
            }
            stop_reason_code = GENERATIVEQC_PROGRESSIVE_REASON_PROMOTION_STOPPED_BY_BUDGET;
            decision_detail = bcheck.reason;
            break;
          }
        }

        // Prepare candidate source stage.
        ContextOwner next_context;
        BatchOwner next_batch;
        {
          const auto start = Clock::now();
          generativeqc_context* raw_context = nullptr;
          generativeqc_status status = generativeqc_context_create(spec.context, &raw_context);
          if (status != GENERATIVEQC_STATUS_SUCCESS) {
            copy_text(context_error(nullptr, status), output->error_detail);
            return status;
          }
          next_context.reset(raw_context);

          auto source_method = *spec.method;
          if (spec.auxiliary) source_method.density_fitting_auxiliary_basis = spec.auxiliary;
          const generativeqc_system* systems[1] = {spec.system};
          generativeqc_batch* raw_batch = nullptr;
          status = generativeqc_batch_prepare(next_context.get(), systems, 1, &source_method,
                                              GENERATIVEQC_BATCH_ENABLE_WARM_STARTS, &raw_batch);
          if (status != GENERATIVEQC_STATUS_SUCCESS) {
            copy_text(context_error(next_context.get(), status), output->error_detail);
            return status;
          }
          next_batch.reset(raw_batch);
          out_src.setup_seconds = elapsed_seconds(start);
        }

        // If promoted from an earlier source stage, project previous density into next_batch
        // and immediately release the previous owner to keep peak memory bounded to <=2 fleets.
        if (active_source_batch && active_source_index >= 0) {
          const auto proj_start = Clock::now();
          try {
            auto* next_facet = dynamic_cast<Facet*>(next_batch->plan.get());
            const auto* prev_facet = dynamic_cast<const Facet*>(active_source_batch->plan.get());
            if (next_facet && prev_facet) {
              transfer::Coordinates empty_coords;
              auto effective_controls = projection_controls;
              effective_controls.strict = false;
              const auto proj = next_facet->projection_fleet().initialize_from(
                  prev_facet->projection_fleet(), empty_coords, effective_controls, true);
              publish_projection_item(proj.items[0], out_src.projection_item);
            }
          } catch (const std::exception& error) {
            out_src.projection_item.accepted = 0u;
            copy_cstr(error.what(), out_src.projection_item.reason);
          }
          out_src.projection_seconds = elapsed_seconds(proj_start);

          const auto cleanup_start = Clock::now();
          active_source_batch.reset();
          active_source_context.reset();
          published.sources[active_source_index].cleanup_seconds += elapsed_seconds(cleanup_start);
        }

        // Execute candidate source stage (energy only, non-strict).
        bool source_succeeded = false;
        {
          const auto start = Clock::now();
          generativeqc_batch_item_result_descriptor item{};
          item.struct_size = sizeof(item);
          item.abi_version = GENERATIVEQC_ABI_VERSION;
          const generativeqc_status call_status =
              generativeqc_batch_execute(next_batch.get(), nullptr, 0, &item, 1);
          if (call_status != GENERATIVEQC_STATUS_SUCCESS) {
            copy_text(context_error(next_context.get(), call_status), output->error_detail);
            return call_status;
          }
          collect_stage_diagnostics(next_batch.get(), item, out_src.stage);
          out_src.execution_seconds = elapsed_seconds(start);
          out_src.executed = 1u;
          ++published.executed_source_count;
          usage.iterations += item.iterations;
          if (out_src.stage.fock_builds_available) {
            usage.fock_builds += out_src.stage.fock_builds;
          } else {
            usage.fock_builds_valid = false;
          }
          if (ev.cost_present) usage.cost_units += ev.estimated_cost_units;
          source_succeeded = (item.status == GENERATIVEQC_STATUS_SUCCESS && item.converged != 0u);
        }

        active_source_context = std::move(next_context);
        active_source_batch = std::move(next_batch);
        active_source_index = static_cast<int>(idx);

        if (!source_succeeded) {
          out_src.disposition = GENERATIVEQC_PROGRESSIVE_SOURCE_EXECUTED_FAILED;
          out_src.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_SOURCE_FAILED;
          const char* reason = generativeqc_status_message(out_src.stage.status);
          copy_cstr_n(reason ? reason : "candidate source stage did not converge",
                      out_src.reason_detail);
          // Fail closed: discard failed source and run exact target cold.
          const auto cleanup_start = Clock::now();
          active_source_batch.reset();
          active_source_context.reset();
          out_src.cleanup_seconds += elapsed_seconds(cleanup_start);
          active_source_index = -1;
          published.decision = GENERATIVEQC_PROGRESSIVE_ADAPTIVE_FALLBACK_TARGET_ONLY;
          published.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_SOURCE_FAILED;
          published.projection_status = GENERATIVEQC_PROGRESSIVE_PROJECTION_SKIPPED_FAILED_SOURCE;
          copy_cstr(reason, published.final_projection_item.reason);
          decision_detail =
              "candidate source stage failed or did not converge; falling back to strict cold "
              "target";
          for (std::size_t rem = pos + 1; rem < admissible.size(); ++rem) {
            auto& rem_src = published.sources[admissible[rem]];
            rem_src.disposition = GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_STOPPED_EARLIER;
            rem_src.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_SOURCE_FAILED;
            copy_text_n(decision_detail, rem_src.reason_detail);
          }
          break;
        }

        // Decide whether to stop at this source stage (jump to exact target) or promote
        // to the next admissible source stage using hysteresis and measured diagnostics.
        if (pos + 1 < admissible.size()) {
          double ratio = 0.0;
          if (ev.error_present) {
            ratio = adaptive::compute_normalized_ratio(ev.error_estimate, ev.error_allowance);
          } else {
            // Measure real physical occupied-subspace projection residual directly onto target
            // without constructing a target HF fleet or computing ERIs.
            generativeqc_hf_warm_state warm{};
            warm.struct_size = sizeof(warm);
            warm.abi_version = GENERATIVEQC_ABI_VERSION;
            const generativeqc_status query_status =
                generativeqc_batch_get_hf_warm_state(active_source_batch.get(), 0, &warm);
            if (query_status == GENERATIVEQC_STATUS_SUCCESS && warm.present &&
                warm.density_count > 0) {
              std::vector<double> src_density(warm.density_count);
              std::vector<double> src_coords(warm.coordinate_count);
              warm.density = src_density.data();
              warm.coordinates = src_coords.data();
              if (generativeqc_batch_get_hf_warm_state(active_source_batch.get(), 0, &warm) ==
                  GENERATIVEQC_STATUS_SUCCESS) {
                try {
                  const generativeqc::scf::system_projection::Controls sys_ctrl{
                      projection_controls.policy, unrestricted,
                      projection_controls.maximum_host_bytes};
                  const auto trial = generativeqc::scf::system_projection::evaluate(
                      target_sys_at_coords, spec.system->data, sys_ctrl, src_density);
                  double max_res = 0.0;
                  for (std::size_t s = 0; s < spin_count; ++s) {
                    max_res = std::max(max_res, trial[s].diagnostics.projection_residual);
                  }
                  out_src.trial_projection_available = 1u;
                  out_src.trial_projection_residual = max_res;
                  ratio = adaptive::compute_normalized_ratio(
                      max_res, adaptive_controls.promotion_residual_target);
                } catch (const generativeqc::scf::projection::Rejected&) {
                  out_src.trial_projection_available = 1u;
                  out_src.trial_projection_residual = 1.0;
                  ratio = std::numeric_limits<double>::infinity();
                } catch (const std::bad_alloc&) {
                  ratio = 0.0;
                }
              }
            }
          }

          const auto hyst =
              adaptive::evaluate_hysteresis(ratio, hysteresis_active, adaptive_controls);
          out_src.decision_ratio = hyst.ratio;
          out_src.hysteresis_active_after = hyst.next_active ? 1u : 0u;
          hysteresis_active = hyst.next_active;

          if (hyst.promote) {
            const std::uint32_t next_idx = admissible[pos + 1];
            const auto bcheck = adaptive::check_source_budget(
                usage,
                static_cast<std::uint64_t>(request->sources[next_idx].method->max_iterations),
                source_evidence[next_idx], adaptive_controls, run_audit);
            if (!bcheck.admitted) {
              for (std::size_t rem = pos + 1; rem < admissible.size(); ++rem) {
                auto& rem_src = published.sources[admissible[rem]];
                rem_src.disposition = GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_BUDGET;
                rem_src.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_PROMOTION_STOPPED_BY_BUDGET;
                copy_text_n(bcheck.reason, rem_src.reason_detail);
              }
              stop_reason_code = GENERATIVEQC_PROGRESSIVE_REASON_PROMOTION_STOPPED_BY_BUDGET;
              decision_detail = bcheck.reason;
              break;
            }
            out_src.disposition = GENERATIVEQC_PROGRESSIVE_SOURCE_EXECUTED_PROMOTED;
            out_src.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_PROMOTED_BEYOND_HYSTERESIS;
            copy_cstr_n("promotion ratio exceeded hysteresis boundary; advancing to finer source",
                        out_src.reason_detail);
          } else {
            for (std::size_t rem = pos + 1; rem < admissible.size(); ++rem) {
              auto& rem_src = published.sources[admissible[rem]];
              rem_src.disposition = GENERATIVEQC_PROGRESSIVE_SOURCE_SKIPPED_STOPPED_EARLIER;
              rem_src.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_STOPPED_WITHIN_HYSTERESIS;
              copy_cstr_n("earlier source satisfied hysteresis gate; skipping finer source",
                          rem_src.reason_detail);
            }
            stop_reason_code = GENERATIVEQC_PROGRESSIVE_REASON_STOPPED_WITHIN_HYSTERESIS;
            decision_detail =
                "source stage satisfied hysteresis boundary; stopping promotion and seeding target";
            break;
          }
        } else if (ev.error_present) {
          const double ratio =
              adaptive::compute_normalized_ratio(ev.error_estimate, ev.error_allowance);
          const auto hyst =
              adaptive::evaluate_hysteresis(ratio, hysteresis_active, adaptive_controls);
          out_src.decision_ratio = hyst.ratio;
          out_src.hysteresis_active_after = hyst.next_active ? 1u : 0u;
          hysteresis_active = hyst.next_active;
        }
      }

      // 3. Prepare mandatory exact target stage.
      ContextOwner target_context;
      BatchOwner target_batch;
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
      }

      // 4. Final source->target projection (when an active converged source was selected).
      if (active_source_batch && active_source_index >= 0) {
        const auto start = Clock::now();
        bool projection_accepted = false;
        try {
          auto* target_facet = dynamic_cast<Facet*>(target_batch->plan.get());
          const auto* source_facet = dynamic_cast<const Facet*>(active_source_batch->plan.get());
          if (!target_facet || !source_facet) {
            throw generativeqc::scf::system_projection::Unsupported(
                "prepared owner has no HF projection facet");
          }
          transfer::Coordinates coords;
          if (request->target_coordinates) {
            coords.resize(1);
            coords[0] = std::span<const double>{request->target_coordinates, coord_count};
          }
          auto effective_controls = projection_controls;
          effective_controls.strict = false;
          const auto result = target_facet->projection_fleet().initialize_from(
              source_facet->projection_fleet(), coords, effective_controls, true);
          publish_projection_item(result.items[0], published.final_projection_item);
          projection_accepted = result.items[0].accepted;
          published.projection_status = projection_accepted
                                            ? GENERATIVEQC_PROGRESSIVE_PROJECTION_ACCEPTED
                                            : GENERATIVEQC_PROGRESSIVE_PROJECTION_REJECTED;
        } catch (const std::bad_alloc& error) {
          published.projection_status = GENERATIVEQC_PROGRESSIVE_PROJECTION_REJECTED;
          published.final_projection_item.accepted = 0u;
          copy_cstr(error.what(), published.final_projection_item.reason);
        } catch (const generativeqc::scf::projection::Rejected& error) {
          published.projection_status = GENERATIVEQC_PROGRESSIVE_PROJECTION_REJECTED;
          published.final_projection_item.accepted = 0u;
          copy_cstr(error.what(), published.final_projection_item.reason);
        } catch (const generativeqc::scf::system_projection::Unsupported& error) {
          published.projection_status = GENERATIVEQC_PROGRESSIVE_PROJECTION_REJECTED;
          published.final_projection_item.accepted = 0u;
          copy_cstr(error.what(), published.final_projection_item.reason);
        }
        published.final_projection_seconds = elapsed_seconds(start);

        auto& selected_src = published.sources[active_source_index];
        if (projection_accepted) {
          if (!selected_src.trial_projection_available) {
            selected_src.trial_projection_available = 1u;
            selected_src.trial_projection_residual =
                max_projection_residual(published.final_projection_item);
          }
          selected_src.disposition = GENERATIVEQC_PROGRESSIVE_SOURCE_EXECUTED_SEEDED_TARGET;
          published.selected_source_index = active_source_index;
          if (published.executed_source_count > 1u) {
            published.decision = GENERATIVEQC_PROGRESSIVE_ADAPTIVE_PROMOTED_SOURCE;
            published.reason_code =
                stop_reason_code != GENERATIVEQC_PROGRESSIVE_REASON_NONE
                    ? stop_reason_code
                    : static_cast<std::uint32_t>(
                          GENERATIVEQC_PROGRESSIVE_REASON_PROMOTED_BEYOND_HYSTERESIS);
            if (decision_detail.empty()) {
              decision_detail = "promoted through intermediate source stages and seeded target";
            }
          } else {
            published.decision = GENERATIVEQC_PROGRESSIVE_ADAPTIVE_SINGLE_SOURCE;
            published.reason_code = stop_reason_code;
            if (decision_detail.empty()) {
              decision_detail = "single source stage seeded target within conditioning and budget";
            }
          }
        } else {
          selected_src.disposition = GENERATIVEQC_PROGRESSIVE_SOURCE_EXECUTED_PROJECTION_REJECTED;
          selected_src.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_PROJECTION_REJECTED;
          copy_cstr_n(published.final_projection_item.reason, selected_src.reason_detail);
          published.selected_source_index = -1;
          published.decision = GENERATIVEQC_PROGRESSIVE_ADAPTIVE_FALLBACK_TARGET_ONLY;
          published.reason_code = GENERATIVEQC_PROGRESSIVE_REASON_PROJECTION_REJECTED;
          decision_detail =
              "source-to-target density projection was rejected; falling back to strict cold "
              "target";
        }

        // Release the active source owner immediately before running target SCF.
        const auto cleanup_start = Clock::now();
        active_source_batch.reset();
        active_source_context.reset();
        selected_src.cleanup_seconds += elapsed_seconds(cleanup_start);
      }

      // 5. Execute mandatory exact target HF stage.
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
        usage.iterations += item.iterations;
        if (published.target.fock_builds_available) {
          usage.fock_builds += published.target.fock_builds;
        } else {
          usage.fock_builds_valid = false;
        }
        target_succeeded = (item.status == GENERATIVEQC_STATUS_SUCCESS);
        target_converged = target_succeeded && (item.converged != 0u);
        target_executed_backend = item.executed_backend;
      }

      // 6. Retain converged target density for independent audit and caller publication.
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
        }
      }

      // 7. Destroy target owner strictly BEFORE the independent fixed-density physical audit.
      {
        const auto start = Clock::now();
        target_batch.reset();
        target_context.reset();
        published.target_cleanup_seconds = elapsed_seconds(start);
      }
    }

    // 8. Independent fixed-density target physical residual audit (after all owners closed).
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
        if (usage.fock_builds_valid) usage.fock_builds += evaluated.fock_builds;
      } catch (const std::bad_alloc&) {
        published.audit_status = GENERATIVEQC_PROGRESSIVE_AUDIT_BUDGET_EXHAUSTED;
        usage.fock_builds_valid = false;
        copy_cstr(
            "physical verification host budget exhausted: native physical verification exceeds "
            "host budget",
            published.audit_error);
      } catch (const std::exception& error) {
        published.audit_status = GENERATIVEQC_PROGRESSIVE_AUDIT_FAILED;
        usage.fock_builds_valid = false;
        copy_cstr(error.what(), published.audit_error);
      }
      published.verification_seconds = elapsed_seconds(start);
    }

    // Atomic no-throw publication into caller buffers.
    published.hysteresis_active_final = hysteresis_active ? 1u : 0u;
    published.total_iterations = usage.iterations;
    published.total_fock_builds_available = usage.fock_builds_valid ? 1u : 0u;
    published.total_fock_builds = usage.fock_builds_valid ? usage.fock_builds : 0u;
    copy_text(decision_detail, published.decision_detail);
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
  } catch (const std::exception&) {
    return generativeqc::api::map_exception(nullptr);
  } catch (...) {
    return GENERATIVEQC_STATUS_INTERNAL_ERROR;
  }
}
