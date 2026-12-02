#include "scf/fleet.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>

#include "molecule/basis.hpp"
#include "runtime/host_component_trace.hpp"
#include "runtime/resource_ledger.hpp"
#include "runtime/resource_usage.hpp"
#include "scf/fock_prepared.hpp"
#include "scf/mean_field.hpp"
#include "scf/preliminary_guess.hpp"

#if GENERATIVEQC_HAS_CUDA
#include "scf/cuda/rhf_bucket_internal.hpp"
#include "scf/cuda/warm_density.hpp"
#endif

namespace generativeqc::scf {
namespace {

using WorkloadKey = std::tuple<std::size_t, int, int, std::size_t>;

WorkloadKey workload_key(const core::System& system, generativeqc_method method) {
  std::size_t primitive_count = 0;
  for (const auto& shell : system.shells) {
    primitive_count += shell.primitives.size();
  }
  const int spin_excess = static_cast<int>(system.multiplicity) - 1;
  const int alpha = method == GENERATIVEQC_METHOD_UHF ? (system.electron_count + spin_excess) / 2
                                                      : system.electron_count / 2;
  const int beta = method == GENERATIVEQC_METHOD_UHF ? system.electron_count - alpha : alpha;
  return {molecule::ao_count(system), alpha, beta, primitive_count};
}

bool valid_coordinates(const std::vector<double>& coordinates, std::size_t atom_count) {
  return coordinates.size() == atom_count * 3 &&
         std::all_of(coordinates.begin(), coordinates.end(),
                     [](double value) { return std::isfinite(value); });
}

void apply_coordinates(core::System& system, const std::vector<double>& coordinates) {
  for (std::size_t atom = 0; atom < system.atoms.size(); ++atom) {
    for (std::size_t axis = 0; axis < 3; ++axis) {
      system.atoms[atom].position[axis] = coordinates[atom * 3 + axis];
    }
  }
}

// Capture the actual geometry used to build a DF bucket.  Keeping this
// snapshot alongside the opaque CUDA plan lets FleetPlan distinguish a warm
// replay (same coordinates and topology) from a geometry update that requires
// rebuilding geometry-derived metric/three-center tensors.
void append_geometry_positions(const core::System& system, std::vector<double>& positions) {
  positions.reserve(positions.size() + system.atoms.size() * 3);
  for (const auto& atom : system.atoms) {
    positions.push_back(atom.position[0]);
    positions.push_back(atom.position[1]);
    positions.push_back(atom.position[2]);
  }
}

/**
 * Reuse an auxiliary shell topology at the coordinates of one fleet item.
 * The auxiliary basis is fixed for a prepared batch, while its Gaussian
 * centers follow the item geometry on every replay.
 */
core::System auxiliary_for_geometry(const std::optional<core::System>& auxiliary_template,
                                    const core::System& system) {
  if (!auxiliary_template.has_value()) return system;
  core::System auxiliary = *auxiliary_template;
  auxiliary.atoms = system.atoms;
  auxiliary.charge = system.charge;
  auxiliary.multiplicity = system.multiplicity;
  auxiliary.electron_count = system.electron_count;
  return auxiliary;
}

/** Merge additive PPPS counters without rounding derived efficiencies. */
void merge_ppps_queue_profile(CudaPppsQueueProfile& aggregate, const CudaPppsQueueProfile& source) {
  aggregate.descriptor_slots += source.descriptor_slots;
  aggregate.non_empty_descriptors += source.non_empty_descriptors;
  aggregate.tasks += source.tasks;
  aggregate.primitive_work += source.primitive_work;
  if (aggregate.ket_count_histogram.size() < source.ket_count_histogram.size()) {
    aggregate.ket_count_histogram.resize(source.ket_count_histogram.size(), 0U);
  }
  for (std::size_t index = 0; index < source.ket_count_histogram.size(); ++index) {
    aggregate.ket_count_histogram[index] += source.ket_count_histogram[index];
  }
  aggregate.primitive_warp_slots += source.primitive_warp_slots;
  for (std::size_t index = 0; index < kPppsProfileBlockThreads.size(); ++index) {
    aggregate.lane_slots[index] += source.lane_slots[index];
    aggregate.task_schedule_ideal[index] += source.task_schedule_ideal[index];
    aggregate.task_schedule_makespan[index] += source.task_schedule_makespan[index];
    aggregate.primitive_schedule_ideal[index] += source.primitive_schedule_ideal[index];
    aggregate.primitive_schedule_makespan[index] += source.primitive_schedule_makespan[index];
  }
  for (std::size_t orientation = 0; orientation < CudaPppsQueueProfile::kOrientationCount;
       ++orientation) {
    aggregate.orientation_tasks[orientation] += source.orientation_tasks[orientation];
    aggregate.orientation_primitive_work[orientation] +=
        source.orientation_primitive_work[orientation];
  }
  for (std::size_t bucket = 0; bucket < CudaPppsQueueProfile::kPrimitivePairBucketCount; ++bucket) {
    aggregate.bra_primitive_tasks[bucket] += source.bra_primitive_tasks[bucket];
    aggregate.bra_primitive_work[bucket] += source.bra_primitive_work[bucket];
    aggregate.ket_primitive_tasks[bucket] += source.ket_primitive_tasks[bucket];
    aggregate.ket_primitive_work[bucket] += source.ket_primitive_work[bucket];
  }
}

}  // namespace

FleetPlan::FleetPlan(std::vector<core::System> systems, generativeqc_method method,
                     ScfOptions options, bool warm_starts_enabled, bool cuda_fock_enabled,
                     bool shell_class_profiling_enabled,
                     bool inactive_eigensolver_profiling_enabled, int device_id,
                     std::optional<core::System> auxiliary_template,
                     bool cuda_density_fitting_enabled)
    : systems_(std::move(systems)),
      method_(method),
      options_(options),
      warm_starts_enabled_(warm_starts_enabled),
      cuda_fock_enabled_(cuda_fock_enabled),
      cuda_density_fitting_enabled_(cuda_density_fitting_enabled),
      shell_class_profiling_enabled_(shell_class_profiling_enabled),
      inactive_eigensolver_profiling_enabled_(inactive_eigensolver_profiling_enabled),
      device_id_(device_id),
      auxiliary_template_(std::move(auxiliary_template)),
      execution_order_(systems_.size()),
      bucket_ids_(systems_.size()),
      warm_densities_(systems_.size()),
      independent_fock_plans_(systems_.size()) {
  const bool fitted = options_.density_fitting_mode != GENERATIVEQC_DENSITY_FITTING_NONE;
  const FockBackend backend =
      cuda_fock_enabled_ || cuda_density_fitting_enabled_ ? FockBackend::Cuda : FockBackend::Cpu;
  const ResolvedFockBuild expected = resolve_fock_build(
      make_hf_fock_spec(
          method_ == GENERATIVEQC_METHOD_UHF ? FockSpin::Unrestricted : FockSpin::Restricted,
          fitted ? FockApproximation::DensityFitted : FockApproximation::Exact),
      backend, options_.screening_tolerance, options_.density_fitting_relative_threshold);
  if (!options_.resolved_fock_build) options_.resolved_fock_build = expected;
  const auto& strategy = *options_.resolved_fock_build;
  validate_resolved_fock_build(strategy);
  // Track per-item current-SCF projection eligibility across both CPU and CUDA
  // fleets so native progressive projection does not require CPU-only owners.
  projection_sources_.resize(systems_.size());
  if (strategy.spec.spin != expected.spec.spin || strategy.backend != backend ||
      strategy.screening_tolerance != options_.screening_tolerance ||
      (options_.compute_forces && strategy.spec.derivative_order != 1) ||
      (strategy.metric_relative_threshold != 0.0 &&
       strategy.metric_relative_threshold != options_.density_fitting_relative_threshold) ||
      (backend == FockBackend::Cuda && strategy.schedule != FockSchedule::CudaIndependent &&
       (strategy.schedule == FockSchedule::CudaDfResident) != cuda_density_fitting_enabled_))
    throw std::invalid_argument("fleet options disagree with the resolved Fock strategy");
  if (strategy.schedule == FockSchedule::CudaIndependent &&
      (shell_class_profiling_enabled_ || inactive_eigensolver_profiling_enabled_))
    throw std::invalid_argument("independent CUDA SCF does not expose fused-solver profiles");
  const auto fitted_term = [](const FockTermSpec& term) {
    return term.present && term.approximation == FockApproximation::DensityFitted;
  };
  if (backend == FockBackend::Cuda &&
      (fitted_term(strategy.spec.coulomb) || fitted_term(strategy.spec.exchange)))
    cuda_df_orthogonalizers_.resize(systems_.size());
  std::iota(execution_order_.begin(), execution_order_.end(), 0);
  std::stable_sort(execution_order_.begin(), execution_order_.end(),
                   [&](std::size_t a, std::size_t b) {
                     return workload_key(systems_[a], method_) < workload_key(systems_[b], method_);
                   });

  std::map<WorkloadKey, std::size_t> buckets;
  for (const std::size_t system_index : execution_order_) {
    const WorkloadKey key = workload_key(systems_[system_index], method_);
    auto [iterator, inserted] = buckets.emplace(key, buckets.size());
    (void)inserted;
    bucket_ids_[system_index] = iterator->second;
  }
  cuda_bucket_plans_.resize(buckets.size(), nullptr);
  cuda_density_fitting_plans_.resize(buckets.size(), nullptr);
  cuda_density_fitting_positions_.resize(buckets.size());
  cuda_density_fitting_batch_sizes_.resize(buckets.size(), 0);
  cuda_density_fitting_data_.resize(buckets.size());
  cuda_density_fitting_diagnostics_.resize(buckets.size());
}

FleetPlan::~FleetPlan() {
  for (CudaRhfBucketPlan* plan : cuda_bucket_plans_) {
    destroy_rhf_cuda_bucket_plan(plan);
  }
  for (CudaDensityFittingJkPlan* plan : cuda_density_fitting_plans_) {
    destroy_cuda_density_fitting_jk_plan(plan);
  }
}

std::size_t FleetPlan::execution_bucket_end(std::size_t begin) const noexcept {
  const auto bucket = bucket_ids_[execution_order_[begin]];
  auto end = begin + 1;
  while (end < execution_order_.size() && bucket_ids_[execution_order_[end]] == bucket) ++end;
  return end;
}

generativeqc_status FleetPlan::quote_cuda_direct_resources(
    bool compute_forces, std::optional<std::uint64_t> retained_provider_allowance,
    std::optional<std::uint64_t> probe_provider_allowance, CudaDirectHfCapacity& output) const {
#if GENERATIVEQC_HAS_CUDA
  const auto& strategy = *options_.resolved_fock_build;
  if (!cuda_fock_enabled_ || cuda_density_fitting_enabled_ ||
      strategy.schedule != FockSchedule::CudaFused || !strategy.spec.derivative_order ||
      shell_class_profiling_enabled_ || inactive_eigensolver_profiling_enabled_)
    return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  try {
    ScfOptions execution_options = options_;
    execution_options.compute_forces = options_.compute_forces && compute_forces;
    CudaDirectHfFleetResources fleet;
    using Lifetime = CudaDirectHfFleetResources::Lifetime;
    const auto append = [&](const std::vector<core::System>& systems, Lifetime lifetime) {
      return append_hf_cuda_bucket_resources(
          systems, execution_options, device_id_, method_ == GENERATIVEQC_METHOD_UHF,
          retained_provider_allowance, probe_provider_allowance, fleet, lifetime);
    };
    for (std::size_t begin = 0; begin < execution_order_.size();) {
      const auto end = execution_bucket_end(begin);
      std::vector<core::System> systems;
      systems.reserve(end - begin);
      for (auto index = begin; index < end; ++index)
        systems.push_back(systems_[execution_order_[index]]);
      const auto status = append(systems, Lifetime::RetainedBucket);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      // Retry executes a singleton, not a second full bucket. Its provider
      // may choose a different algorithm even with the same AO dimension.
      if (warm_starts_enabled_ && systems.size() > 1) {
        for (const auto& system : systems) {
          const auto retry = append({system}, Lifetime::SerializedRetry);
          if (retry != GENERATIVEQC_STATUS_SUCCESS) return retry;
        }
      }
      begin = end;
    }
    output = fleet.inventory();
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const std::bad_alloc&) {
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  }
#else
  (void)compute_forces;
  (void)retained_provider_allowance;
  (void)probe_provider_allowance;
  (void)output;
  return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
#endif
}

std::vector<FleetItemResult> FleetPlan::execute(
    const std::vector<std::optional<std::vector<double>>>& coordinates, bool compute_forces) {
  invalidate_projection_source();
  // A replay can omit forces without mutating the prepared plan's controls.
  // Existing energy-only strategies remain energy-only even with default output.
  ScfOptions execution_options = options_;
  execution_options.compute_forces = options_.compute_forces && compute_forces;
  if (!coordinates.empty() && coordinates.size() != systems_.size()) {
    throw std::invalid_argument("fleet coordinate list does not match system count");
  }
  last_shell_class_profile_.reset();
  last_ppps_queue_profile_.reset();
  last_eigensolver_diagnostics_.clear();
  last_density_fitting_metric_diagnostics_.clear();
  last_inactive_eigensolver_profile_.clear();
  std::vector<FleetItemResult> results(systems_.size());
  const auto prepare_item = [&](std::size_t system_index, core::System& execution_system) {
    FleetItemResult& item = results[system_index];
    item.bucket_id = bucket_ids_[system_index];
    item.executed_backend = execution_options.resolved_fock_build->backend == FockBackend::Cuda
                                ? GENERATIVEQC_BACKEND_CUDA
                                : GENERATIVEQC_BACKEND_CPU_REFERENCE;
    execution_system = systems_[system_index];
    if (!coordinates.empty() && coordinates[system_index].has_value()) {
      if (!valid_coordinates(*coordinates[system_index], execution_system.atoms.size())) {
        item.status = GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        return false;
      }
      apply_coordinates(execution_system, *coordinates[system_index]);
    }
    item.warm_start_used = warm_starts_enabled_ && warm_densities_[system_index].has_value();
    return true;
  };
  const auto initial_density = [&](std::size_t system_index) -> const std::vector<double>* {
    return results[system_index].warm_start_used ? &warm_densities_[system_index]->density
                                                 : nullptr;
  };
  const auto finish_item = [&](std::size_t system_index, const core::System& execution_system) {
    const FleetItemResult& item = results[system_index];
    if (item.status == GENERATIVEQC_STATUS_SUCCESS && warm_starts_enabled_ &&
        warm_start_updates_enabled_) {
      retain_warm_state(system_index, execution_system, item.scf);
      // Eligibility belongs to the newly retained successful density. A frozen
      // or imported proposal must not acquire convergence from a later solve
      // whose result was deliberately not retained.
      if (!projection_sources_.empty()) projection_sources_[system_index] = 1;
    }
  };
  const auto execute_one = [&](std::size_t system_index) noexcept {
    // Isolate the full per-item lifecycle (prepare_item, preliminary guess
    // resolution, SCF attempts, and finish_item/retain_warm_state) so no
    // exception can escape across a worker thread boundary and call
    // std::terminate().
    FleetItemResult& item = results[system_index];
    execute_fleet_item_attempt(item, [&] {
      // CPU workers do not inherit the caller's thread-local observer. Open a
      // worker root so actual solves remain visible, indexed in source order.
      runtime::host_trace::Item traced_item(system_index);
      runtime::host_trace::Region item_trace("fleet_item");
      core::System execution_system;
      if (!prepare_item(system_index, execution_system)) return;

      auto item_options = execution_options;
      initial_guess::resolve_automatic_preliminary_guess(
          execution_system, *item_options.resolved_fock_build, item_options);
      const bool has_warm_density = item.warm_start_used;
      unsigned ordinary_attempts = 0, discarded_iterations = 0;
      std::size_t discarded_fock_builds = 0;
      bool discarded_work_complete = true;
      const auto evaluate = [&](const std::vector<double>* density) {
        const core::System auxiliary =
            auxiliary_for_geometry(auxiliary_template_, execution_system);
        auto attempt_options = item_options;
        const bool warm_retry = has_warm_density && density == nullptr;
        if (warm_retry) attempt_options.preliminary_guess.reset();
        ++ordinary_attempts;
        try {
          auto native = run_fock_strategy_cached(
              independent_fock_plans_[system_index], execution_system, &auxiliary, attempt_options,
              device_id_, density,
              cuda_df_orthogonalizers_.empty() ? nullptr : &cuda_df_orthogonalizers_[system_index]);
          if (warm_retry && item_options.preliminary_guess) {
            auto& diagnostic = native.preliminary_guess;
            diagnostic.requested_kind =
                static_cast<std::uint32_t>(item_options.preliminary_guess->kind);
            diagnostic.outcome = initial_guess::PreliminaryOutcome::ExplicitDensity;
            diagnostic.target_attempts = ordinary_attempts;
            diagnostic.discarded_target_iterations = discarded_iterations;
            diagnostic.discarded_target_fock_builds = discarded_fock_builds;
            diagnostic.work_counters_complete = discarded_work_complete;
          }
          discarded_iterations += native.iterations;
          discarded_fock_builds += native.fock_builds;
          return native;
        } catch (...) {
          discarded_work_complete = false;
          // A thrown attempt has no final result. Keep known discarded work,
          // but do not present the warm result again as the cold result.
          item.scf = {};
          if (has_warm_density && item_options.preliminary_guess) {
            auto& diagnostic = item.scf.preliminary_guess;
            diagnostic.requested_kind =
                static_cast<std::uint32_t>(item_options.preliminary_guess->kind);
            diagnostic.outcome = initial_guess::PreliminaryOutcome::ExplicitDensity;
            diagnostic.target_attempts = ordinary_attempts;
            diagnostic.discarded_target_iterations = discarded_iterations;
            diagnostic.discarded_target_fock_builds = discarded_fock_builds;
            diagnostic.work_counters_complete = false;
          }
          throw;
        }
      };
      const auto attempt = [&](const std::vector<double>* density) {
        item.scf = evaluate(density);
        item.status = item.scf.converged ? GENERATIVEQC_STATUS_SUCCESS
                                         : GENERATIVEQC_STATUS_SCF_NOT_CONVERGED;
      };
      execute_fleet_item_attempt(item, [&] { attempt(initial_density(system_index)); });
      retry_fleet_item_cold(item, false, [&] { attempt(nullptr); });
      finish_item(system_index, execution_system);
    });
  };

  // Systems within a bucket have compatible matrix and primitive dimensions.
  // The reference backend dispatches them to a bounded native worker group;
  // production CUDA backends can lower the same bucket to batched kernels and
  // batched small-matrix library calls without changing result semantics.
  std::size_t bucket_begin = 0;
  while (bucket_begin < execution_order_.size()) {
    const auto bucket_end = execution_bucket_end(bucket_begin);
    const std::size_t bucket = bucket_ids_[execution_order_[bucket_begin]];
    const std::size_t bucket_size = bucket_end - bucket_begin;
    const std::size_t hardware_threads = std::max<unsigned>(1, std::thread::hardware_concurrency());
    // An accepted global CPU resource plan may require serialized items.
    // This explicit cap is independent of the hardware thread count; without
    // it a largest-item workspace estimate would undercount concurrent solves.
    const auto requested_workers = runtime::resource_cpu_worker_limit();
    const std::size_t worker_count = std::min(
        bucket_size, requested_workers ? std::min<std::size_t>(hardware_threads, requested_workers)
                                       : hardware_threads);
    if (execution_options.resolved_fock_build->backend == FockBackend::Cuda &&
        (execution_options.resolved_fock_build->schedule == FockSchedule::CudaIndependent ||
         execution_options.resolved_fock_build->spec.derivative_order == 0)) {
      // General strategies share the host iteration control and execute one
      // CUDA item at a time. This preserves the outer resource ledger and
      // prevents an incompatible request from reaching either fused HF loop.
      for (std::size_t position = bucket_begin; position < bucket_end; ++position)
        execute_one(execution_order_[position]);
    } else if (cuda_fock_enabled_) {
      std::vector<core::System> cuda_systems;
      std::vector<std::size_t> original_indices;
      std::vector<const std::vector<double>*> initial_densities;
      cuda_systems.reserve(bucket_size);
      original_indices.reserve(bucket_size);
      initial_densities.reserve(bucket_size);
      for (std::size_t position = bucket_begin; position < bucket_end; ++position) {
        const std::size_t system_index = execution_order_[position];
        core::System execution_system;
        if (!prepare_item(system_index, execution_system)) continue;
        cuda_systems.push_back(std::move(execution_system));
        original_indices.push_back(system_index);
        initial_densities.push_back(initial_density(system_index));
      }

      if (!cuda_systems.empty()) {
        std::vector<RhfBucketItem> cuda_results =
            method_ == GENERATIVEQC_METHOD_UHF
                ? run_uhf_cuda_bucket_cached(&cuda_bucket_plans_[bucket], cuda_systems,
                                             execution_options, initial_densities, device_id_,
                                             shell_class_profiling_enabled_,
                                             inactive_eigensolver_profiling_enabled_)
                : run_rhf_cuda_bucket_cached(&cuda_bucket_plans_[bucket], cuda_systems,
                                             execution_options, initial_densities, device_id_,
                                             shell_class_profiling_enabled_,
                                             inactive_eigensolver_profiling_enabled_);
        CudaEigensolverDiagnostic eigensolver_diagnostic;
        if (get_rhf_cuda_eigensolver_diagnostic(cuda_bucket_plans_[bucket],
                                                eigensolver_diagnostic)) {
          eigensolver_diagnostic.bucket_id = bucket;
          last_eigensolver_diagnostics_.push_back(eigensolver_diagnostic);
        }
        if (inactive_eigensolver_profiling_enabled_) {
          CudaInactiveEigensolverProfile bucket_profile;
          if (get_rhf_cuda_inactive_eigensolver_profile(cuda_bucket_plans_[bucket],
                                                        bucket_profile)) {
            for (auto& entry : bucket_profile) entry.bucket_id = bucket;
            last_inactive_eigensolver_profile_.insert(last_inactive_eigensolver_profile_.end(),
                                                      bucket_profile.begin(), bucket_profile.end());
          }
        }
        if (shell_class_profiling_enabled_) {
          CudaRhfShellClassProfile bucket_profile{};
          if (get_rhf_cuda_shell_class_profile(cuda_bucket_plans_[bucket], bucket_profile)) {
            if (!last_shell_class_profile_.has_value()) {
              last_shell_class_profile_.emplace();
            }
            for (std::size_t shell_class = 0; shell_class < bucket_profile.size(); ++shell_class) {
              auto& aggregate = (*last_shell_class_profile_)[shell_class];
              const auto& entry = bucket_profile[shell_class];
              aggregate.shell_quartets += entry.shell_quartets;
              aggregate.tiles += entry.tiles;
              aggregate.ao_quartets += entry.ao_quartets;
              aggregate.primitive_quartets += entry.primitive_quartets;
            }
          }
          CudaPppsQueueProfile bucket_ppps_profile;
          if (get_rhf_cuda_ppps_queue_profile(cuda_bucket_plans_[bucket], bucket_ppps_profile)) {
            if (!last_ppps_queue_profile_.has_value()) {
              last_ppps_queue_profile_.emplace();
            }
            merge_ppps_queue_profile(*last_ppps_queue_profile_, bucket_ppps_profile);
          }
        }
        for (std::size_t slot = 0; slot < cuda_results.size(); ++slot) {
          const std::size_t system_index = original_indices[slot];
          FleetItemResult& item = results[system_index];
          item.status = cuda_results[slot].status;
          item.scf = std::move(cuda_results[slot].scf);
          retry_fleet_item_cold(item, cuda_results[slot].fock_only_diagnostic, [&] {
            auto warm_diagnostic = item.scf.preliminary_guess;
            warm_diagnostic.target_attempts = 2;
            warm_diagnostic.discarded_target_iterations = item.scf.iterations;
            warm_diagnostic.discarded_target_fock_builds = item.scf.fock_builds;
            warm_diagnostic.work_counters_complete =
                warm_diagnostic.work_counters_complete &&
                item.status == GENERATIVEQC_STATUS_SCF_NOT_CONVERGED;
            const bool completed = execute_fleet_item_attempt(item, [&] {
              const std::vector<core::System> cold_system{cuda_systems[slot]};
              const std::vector<const std::vector<double>*> cold_density{nullptr};
              auto cold_options = execution_options;
              // A failed warm call gets its ordinary core retry, not a new
              // preliminary solve followed by another possible target retry.
              cold_options.preliminary_guess.reset();
              if (execution_options.preliminary_guess) {
                // The budget admits one target arena. Drop the failed bucket
                // before constructing the ordinary single-item core retry.
                destroy_rhf_cuda_bucket_plan(cuda_bucket_plans_[bucket]);
                cuda_bucket_plans_[bucket] = nullptr;
              }
              std::vector<RhfBucketItem> cold =
                  method_ == GENERATIVEQC_METHOD_UHF
                      ? run_uhf_cuda_bucket(cold_system, cold_options, cold_density, device_id_,
                                            false)
                      : run_rhf_cuda_bucket(cold_system, cold_options, cold_density, device_id_,
                                            false);
              item.status = cold.front().status;
              item.scf = std::move(cold.front().scf);
            });
            if (!completed) item.scf = {};
            if (execution_options.preliminary_guess) {
              const auto& work = item.scf.precision;
              if (work.operator_work_counters_valid)
                item.scf.fock_builds = work.mixed_stage_fock_builds +
                                       work.strict_stage_fock_builds + work.post_scf_fock_builds;
              warm_diagnostic.work_counters_complete = warm_diagnostic.work_counters_complete &&
                                                       completed &&
                                                       work.operator_work_counters_valid;
              item.scf.preliminary_guess = warm_diagnostic;
            }
          });
          finish_item(system_index, cuda_systems[slot]);
        }
      }
    } else if (cuda_density_fitting_enabled_) {
      std::vector<core::System> df_systems;
      std::vector<std::size_t> original_indices;
      std::vector<const std::vector<double>*> initial_densities;
      std::vector<initial_guess::OverlapOrthogonalizer*> overlap_caches;
      std::vector<double> bucket_positions;
      bool malformed_coordinate = false;
      df_systems.reserve(bucket_size);
      original_indices.reserve(bucket_size);
      initial_densities.reserve(bucket_size);
      for (std::size_t position = bucket_begin; position < bucket_end; ++position) {
        const std::size_t system_index = execution_order_[position];
        core::System execution_system;
        if (!prepare_item(system_index, execution_system)) {
          malformed_coordinate = true;
          continue;
        }
        df_systems.push_back(std::move(execution_system));
        original_indices.push_back(system_index);
        initial_densities.push_back(initial_density(system_index));
        overlap_caches.push_back(&cuda_df_orthogonalizers_[system_index]);
        append_geometry_positions(df_systems.back(), bucket_positions);
      }

      if (!df_systems.empty()) {
        // A malformed item changes the batch shape.  Invalidate any previous
        // plan before executing the surviving items so a later corrected
        // replay cannot accidentally reuse a plan for a different subset.
        if (malformed_coordinate || bucket_positions != cuda_density_fitting_positions_[bucket] ||
            cuda_density_fitting_batch_sizes_[bucket] != df_systems.size()) {
          destroy_cuda_density_fitting_jk_plan(cuda_density_fitting_plans_[bucket]);
          cuda_density_fitting_plans_[bucket] = nullptr;
          cuda_density_fitting_positions_[bucket].clear();
          cuda_density_fitting_batch_sizes_[bucket] = 0;
          cuda_density_fitting_data_[bucket].clear();
          cuda_density_fitting_diagnostics_[bucket].clear();
        }
        std::vector<CudaDensityFittingMetricDiagnostic> bucket_metric_diagnostics;
        // A positive memory budget opts into bounded transient preparation;
        // retaining derivative tensors between calls would turn that budget
        // into an unbounded Fleet-level host reservation. The default path
        // keeps prepared records for warm replay, while budgeted calls rebuild
        // only their bounded chunks.
        auto* prepared_cache = execution_options.density_fitting_memory_budget_bytes == 0
                                   ? &cuda_density_fitting_data_[bucket]
                                   : nullptr;
        if (prepared_cache == nullptr) {
          cuda_density_fitting_data_[bucket].clear();
        }
        std::vector<RhfBucketItem> df_results =
            method_ == GENERATIVEQC_METHOD_UHF
                ? run_uhf_density_fitting_cuda_bucket_cached(
                      &cuda_density_fitting_plans_[bucket], df_systems, auxiliary_template_,
                      execution_options, initial_densities, device_id_, &bucket_metric_diagnostics,
                      prepared_cache, &overlap_caches)
                : run_rhf_density_fitting_cuda_bucket_cached(
                      &cuda_density_fitting_plans_[bucket], df_systems, auxiliary_template_,
                      execution_options, initial_densities, device_id_, &bucket_metric_diagnostics,
                      prepared_cache, &overlap_caches);
        if (!malformed_coordinate &&
            std::all_of(df_results.begin(), df_results.end(), [](const RhfBucketItem& result) {
              return result.status == GENERATIVEQC_STATUS_SUCCESS;
            })) {
          cuda_density_fitting_positions_[bucket] = std::move(bucket_positions);
          cuda_density_fitting_batch_sizes_[bucket] = df_systems.size();
        } else {
          // Keep a failed batch from being mistaken for a complete cached
          // topology on the next replay.  The item results themselves remain
          // isolated and are still returned in caller order.
          destroy_cuda_density_fitting_jk_plan(cuda_density_fitting_plans_[bucket]);
          cuda_density_fitting_plans_[bucket] = nullptr;
          cuda_density_fitting_positions_[bucket].clear();
          cuda_density_fitting_batch_sizes_[bucket] = 0;
          cuda_density_fitting_data_[bucket].clear();
          cuda_density_fitting_diagnostics_[bucket].clear();
        }
        if (bucket_metric_diagnostics.empty()) {
          // Cached plans skip metric setup, so surface the original records
          // consistently on every replay.
          last_density_fitting_metric_diagnostics_.insert(
              last_density_fitting_metric_diagnostics_.end(),
              cuda_density_fitting_diagnostics_[bucket].begin(),
              cuda_density_fitting_diagnostics_[bucket].end());
        }
        for (auto& diagnostic : bucket_metric_diagnostics) {
          diagnostic.bucket_id = bucket;
          // The CUDA bucket may omit malformed coordinate items before plan
          // construction. Translate the plan-local slot back to the caller's
          // original input index so diagnostics remain actionable alongside
          // `FleetItemResult` records.
          if (diagnostic.system_index < original_indices.size()) {
            diagnostic.system_index = original_indices[diagnostic.system_index];
          }
          last_density_fitting_metric_diagnostics_.push_back(diagnostic);
        }
        if (!bucket_metric_diagnostics.empty()) {
          cuda_density_fitting_diagnostics_[bucket] = bucket_metric_diagnostics;
        }
        for (std::size_t slot = 0; slot < df_results.size(); ++slot) {
          const std::size_t system_index = original_indices[slot];
          FleetItemResult& item = results[system_index];
          item.status = df_results[slot].status;
          item.scf = std::move(df_results[slot].scf);
          retry_fleet_item_cold(item, false, [&] {
            auto cold_options = execution_options;
            cold_options.preliminary_guess.reset();
            auto diagnostic = item.scf.preliminary_guess;
            diagnostic.outcome = initial_guess::PreliminaryOutcome::TargetRetried;
            diagnostic.target_attempts = 2;
            diagnostic.discarded_target_iterations = item.scf.iterations;
            diagnostic.discarded_target_fock_builds = item.scf.fock_builds;
            if (item.status != GENERATIVEQC_STATUS_SCF_NOT_CONVERGED)
              diagnostic.work_counters_complete = false;
            const bool completed = execute_fleet_item_attempt(item, [&] {
              const core::System auxiliary =
                  auxiliary_for_geometry(auxiliary_template_, df_systems[slot]);
              item.scf = method_ == GENERATIVEQC_METHOD_UHF
                             ? run_uhf_density_fitting_cuda(df_systems[slot], auxiliary,
                                                            cold_options, device_id_, nullptr,
                                                            &cuda_df_orthogonalizers_[system_index])
                             : run_rhf_density_fitting_cuda(
                                   df_systems[slot], auxiliary, cold_options, device_id_, nullptr,
                                   &cuda_df_orthogonalizers_[system_index]);
              item.status = item.scf.converged ? GENERATIVEQC_STATUS_SUCCESS
                                               : GENERATIVEQC_STATUS_SCF_NOT_CONVERGED;
            });
            if (!completed) {
              item.scf = {};
              diagnostic.work_counters_complete = false;
            }
            if (execution_options.preliminary_guess) item.scf.preliminary_guess = diagnostic;
          });
          finish_item(system_index, df_systems[slot]);
        }
      }
    } else if (worker_count == 1) {
      // One worker can own a multi-item bucket under the resource policy.
      for (std::size_t position = bucket_begin; position < bucket_end; ++position) {
        execute_one(execution_order_[position]);
      }
    } else {
      std::atomic<std::size_t> next{bucket_begin};
      // RAII join guard declared after `next` so that if spawning worker
      // k >= 1 throws std::system_error, already-launched workers 0..k-1 are
      // stopped and joined before `next` or any outer stack local expires
      // (preventing std::terminate() on unwind).
      struct WorkerPool {
        std::atomic<std::size_t>& next_index;
        std::size_t stop_index;
        std::vector<std::thread> workers;
        ~WorkerPool() {
          next_index.store(stop_index, std::memory_order_relaxed);
          for (auto& worker : workers) {
            if (worker.joinable()) worker.join();
          }
        }
      } pool{next, bucket_end, {}};
      pool.workers.reserve(worker_count);
      for (std::size_t worker = 0; worker < worker_count; ++worker) {
        pool.workers.emplace_back([&] {
          while (true) {
            const std::size_t position = next.fetch_add(1);
            if (position >= bucket_end) break;
            execute_one(execution_order_[position]);
          }
        });
      }
      for (auto& worker : pool.workers) worker.join();
    }
    if (runtime::cpu_resource_observation.active && cuda_fock_enabled_) {
      // Every bucket cache remains live. Sampling only the most recent
      // bucket would miss retained arenas from earlier ragged shapes.
      std::size_t resident_bytes = 0;
      for (const auto* plan : cuda_bucket_plans_)
        resident_bytes = runtime::add_capacity(resident_bytes, hf_cuda_owned_device_bytes(plan));
      for (const auto& plan : independent_fock_plans_)
        if (plan)
          resident_bytes = runtime::add_capacity(resident_bytes, plan->diagnostic().device_bytes);
      runtime::sample_cuda_arena_capacity(resident_bytes);
    }
    bucket_begin = bucket_end;
  }
  return results;
}

std::size_t FleetPlan::warm_density_size(std::size_t index) const {
  const auto n = molecule::ao_count(systems_.at(index));
  const std::size_t spins = method_ == GENERATIVEQC_METHOD_UHF ? 2 : 1;
  if (n == 0 || n > std::numeric_limits<std::size_t>::max() / n / spins / sizeof(double))
    throw std::invalid_argument("warm density dimensions overflow");
  return spins * n * n;
}

const std::optional<HfWarmState>& FleetPlan::warm_state(std::size_t index) const {
  return warm_densities_.at(index);
}

void FleetPlan::retain_warm_state(std::size_t index, const core::System& system,
                                  const ScfResult& result) {
  auto& retained = warm_densities_[index];
  if (retained && retained->density.size() == result.density.size() &&
      retained->coordinates.size() == 3 * system.atoms.size()) {
    // Fixed topology keeps the existing buffer capacity and pointer stable on
    // warm replays. Nothing in this update can allocate or leave a density
    // paired with the previous geometry after an allocation failure.
    std::copy(result.density.begin(), result.density.end(), retained->density.begin());
    for (std::size_t atom = 0; atom < system.atoms.size(); ++atom)
      std::copy(system.atoms[atom].position.begin(), system.atoms[atom].position.end(),
                retained->coordinates.begin() + 3 * atom);
    retained->energy = result.energy;
    retained->energy_change = result.energy_change;
    retained->density_rms = result.density_rms;
    retained->iterations = result.iterations;
    return;
  }
  HfWarmState state;
  state.density = result.density;
  state.coordinates.reserve(3 * system.atoms.size());
  for (const auto& atom : system.atoms)
    state.coordinates.insert(state.coordinates.end(), atom.position.begin(), atom.position.end());
  state.energy = result.energy;
  state.energy_change = result.energy_change;
  state.density_rms = result.density_rms;
  state.iterations = result.iterations;
  warm_densities_[index] = std::move(state);
}

void FleetPlan::restore_warm_states(std::vector<std::optional<HfWarmState>> states) {
  if (!warm_starts_enabled_ || states.size() != size())
    throw std::invalid_argument("checkpoint restore requires a matching warm-enabled fleet");
  for (std::size_t i = 0; i < size(); ++i) {
    if (!states[i]) continue;
    const auto& state = *states[i];
    if (state.density.size() != warm_density_size(i) ||
        !valid_coordinates(state.coordinates, systems_[i].atoms.size()) || state.iterations < 0 ||
        !std::isfinite(state.energy) || !std::isfinite(state.energy_change) ||
        !std::isfinite(state.density_rms) || state.density_rms < 0)
      throw std::invalid_argument("invalid checkpoint state dimensions or diagnostics");
    auto source = systems_[i];
    apply_coordinates(source, state.coordinates);
#if GENERATIVEQC_HAS_CUDA
    if (cuda_fock_enabled_ || cuda_density_fitting_enabled_)
      validate_hf_warm_density_cuda(source, method_, state.density, device_id_);
    else
#endif
      validate_hf_warm_density(source, method_, state.density);
  }
  // Every allocation/validation above completes before this no-throw commit.
  // A pre-existing device seed/energy must never supersede an imported seed.
  for (auto* plan : cuda_bucket_plans_) clear_rhf_cuda_bucket_warm_starts(plan);
  for (std::size_t i = 0; i < size(); ++i)
    if (states[i]) {
      warm_densities_[i].swap(states[i]);
      if (!projection_sources_.empty()) projection_sources_[i] = 0;
    }
}

void FleetPlan::invalidate_projection_source() noexcept {
  std::fill(projection_sources_.begin(), projection_sources_.end(), 0);
}

void FleetPlan::clear_warm_starts() {
  invalidate_projection_source();
  for (auto& density : warm_densities_) density.reset();
  for (CudaRhfBucketPlan* plan : cuda_bucket_plans_) {
    clear_rhf_cuda_bucket_warm_starts(plan);
  }
}

void FleetPlan::set_warm_start_updates(bool enabled) noexcept {
  if (warm_start_updates_enabled_ == enabled) return;
  // The CUDA plan owns the energy associated with its current returned
  // density. Freeze that pair at the same transition where Fleet stops
  // replacing the corresponding host dm0 snapshots.
  for (CudaRhfBucketPlan* plan : cuda_bucket_plans_) {
    set_rhf_cuda_bucket_warm_start_updates(plan, enabled);
  }
  warm_start_updates_enabled_ = enabled;
}

}  // namespace generativeqc::scf
