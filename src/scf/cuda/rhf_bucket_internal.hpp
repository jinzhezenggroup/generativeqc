#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "runtime/cuda_device_facts.hpp"
#include "scf/cuda/arena.hpp"
#include "scf/cuda/resources.hpp"
#include "scf/cuda/rhf_graph.hpp"
#include "scf/cuda/rhf_policy.hpp"
#include "scf/cuda/topology.hpp"
#include "scf/cuda_batch.hpp"
#include "scf/diis_work.hpp"
#include "scf/hf_cuda_resources.hpp"

namespace generativeqc::scf {

namespace cuda_execution {
std::size_t host_batch_numeric_bytes(const HostBatch& host) noexcept;
}

struct CudaRhfBucketPlan {
  // Resource teardown drains the stream before the lease restores its floor.
  runtime::CudaStackLease stack_lease;
  cuda_execution::CudaResources resources;
  cuda_execution::RhfIterationGraphs graphs;
  bool captured_reference_startup{};
  cuda_execution::ArenaLayout layout;
  cuda_execution::HostBatch topology;
  // Generation counters are meaningful only together with this plan's
  // value-checked immutable topology/options identity.
  std::uint64_t execution_generation{};
  std::uint64_t geometry_generation{};
  // Geometry-derived arena state is reusable until coordinates change.
  std::vector<double> cached_positions;
  // The current device density and its associated convergence seed are one
  // cache, while a fixed benchmark dm0 and seed are a separate cache. The
  // distinction matters because finalization advances the returned density
  // after evaluating the final energy, so repeated fixed-dm0 replays cease to
  // be resident hits even though they must retain the original energy seed.
  std::vector<double> resident_warm_positions;
  std::vector<double> resident_warm_density;
  std::vector<double> resident_previous_energy;
  std::vector<double> frozen_warm_positions;
  std::vector<double> frozen_warm_density;
  std::vector<double> frozen_previous_energy;
  std::optional<CudaRhfShellClassProfile> last_shell_class_profile;
  std::optional<CudaPppsQueueProfile> last_ppps_queue_profile;
  std::optional<CudaInactiveEigensolverProfile> last_inactive_eigensolver_profile;
  CudaDirectFinalStateAudit last_direct_final_state;
  CudaEigensolverDiagnostic eigensolver_diagnostic;
  ScfOptions options;
  // Snapshots covered by the last complete reference admission. Reuse charges
  // only later capacity growth, preserving the existing cold-reference bound.
  std::size_t reference_admitted_plan_host_bytes{};
  std::size_t reference_admitted_candidate_host_bytes{};
  std::size_t batch_size{};
  std::size_t nbf{};
  std::size_t direct_nbf{};
  std::size_t total_atoms{};
  std::size_t total_shells{};
  std::size_t total_shell_pairs{};
  std::size_t total_shell_quartets{};
  std::size_t total_shell_pair_blocks{};
  std::size_t total_shell_pair_block_quartets{};
  std::size_t total_shell_quartet_tiles{};
  std::vector<std::uint32_t> bounded_direct_shell_pair_order;
  std::vector<std::uint32_t> bounded_stream_shell_pair_order;
  std::vector<std::uint32_t> bounded_stream_pair_class_offsets;
  std::size_t bounded_generated_task_capacity{};
  std::array<std::uint32_t, detail::kDirectQuartetShellClassCount + 1>
      bounded_generated_task_offsets{};
  std::array<std::uint64_t, detail::kDirectQuartetShellClassCount>
      bounded_generated_task_upper_bounds{};
  std::size_t generated_shell_task_capacity{};
  std::size_t resident_ppps_ket_task_capacity{};
  std::array<std::size_t, detail::kDirectQuartetAngularOrderCount> shell_quartet_tile_capacities{};
  std::array<std::uint32_t, detail::kDirectQuartetAngularOrderCount + 1>
      shell_quartet_tile_offsets{};
  std::size_t fp32_shell_quartet_tile_capacity{};
  std::array<std::uint32_t, detail::kDirectQuartetAngularOrderCount + 1>
      fp32_shell_quartet_tile_offsets{};
  unsigned persistent_quartet_worker_blocks{};
  unsigned persistent_quartet_warps_per_multiprocessor{};
  std::size_t resident_psss_bra_primitive_pairs{};
  std::size_t resident_psss_task_count{};
  unsigned one_electron_value_mapping{};
  std::size_t primitive_count{};
  std::size_t diis_history{};
  bool incremental_diis_gram{};
  bool ordered_diis_gram{};
  bool diis_work_enabled{};
  /** Own terminal copy destinations until the stream is drained. */
  std::vector<DiisWorkReadback> diis_work_readback;
  int lwork{};
  bool persistent_eri{};
  bool quartet_direct{};
  bool transformed_direct{};
  bool bounded_direct_streaming{};
  cuda_policy::SharedRysXyPolicy shared_rys_xy{};
  /** Frozen with the optional arena regions and captured block predicates. */
  bool fp32_block_screening{};
  bool unrestricted{};
  bool shell_class_profiling{};
  bool inactive_eigensolver_profiling{};
  bool bounded_fock_class_timing{};
  // These switches change captured work even when topology and arithmetic match.
  bool bounded_streaming_override{};
  /** Frozen optional strict-FP64 J/K decomposition and independent lowerings. */
  bool separate_fock_jk{};
  std::uint64_t j_rys_fock_mask{}, k_rys_fock_mask{};
  bool fock_only_diagnostic{};
  // Changing this diagnostic changes both captured pages and streaming flags.
  std::uint64_t primary_streaming_fock_mask{};
  bool graph_native_eigensolver_override{};
  bool reuse_converged_fock{};
  /** Frozen launch geometry, including for retained warm graph replay. */
  bool block_convergence{};
  bool orbital_gradient_convergence{};
  bool mixed_precision_fock{};
  /** True only when #990's retained-anchor iteration route is allocated/captured. */
  bool incremental_direct_jk{};
  double mixed_precision_fock_threshold{};
  /** Largest item census the batch admission ceiling was bound to. */
  std::size_t mixed_precision_eligible_tile_count{};
  /** Exact per-system mixed-capable tile census the per-item budget divides. */
  std::vector<std::uint32_t> mixed_precision_system_census;
  bool warm_start_updates_enabled{true};
  bool matrix_context_enabled{true};
  bool retry_without_matrix_context{};
  /** A refused optional tensor retries the bounded direct owner once. The
   * resolved fallback remains frozen for compatible replays, not retried on
   * every SCF call. A changed admitted profile can request a fresh selection.
   */
  bool persistent_eri_enabled{true};
  bool retry_without_persistent_eri{};
  bool initialized{};
};

/** Synchronous force-ready Direct-HF state consumed before the owning plan or
 * stream can be reused.
 *
 * The owner pointer is not an identity proof by itself. Its immutable
 * topology/options have already passed value equality in the bucket admission
 * path; the generation counters then bind geometry/overlap/operator changes
 * within that owner. Basis, spin and occupations are immutable for an admitted
 * plan.
 */
struct CudaDirectFinalSCFState {
  const CudaRhfBucketPlan* owner{};
  std::uint64_t execution_generation{};
  std::uint64_t state_generation{};
  std::uint64_t geometry_generation{};
  std::uint64_t basis_generation{1};
  std::uint64_t overlap_generation{};
  std::uint64_t density_generation{};
  std::uint64_t operator_generation{};
  std::uint64_t orbital_generation{};
  std::uint64_t energy_generation{};
  std::uint64_t screening_generation{1};
  std::uint64_t precision_generation{1};
  std::uint64_t spin_generation{1};
  std::uint64_t occupation_generation{1};
  double screening_tolerance{};
  int precision_mode{};
  bool unrestricted{};
  const double* density{};
  const double* physical_fock{};
  const double* coefficients{};
  const double* orbital_energies{};
  const std::int32_t* occupations{};
  const double* physical_residual{};
  double* energy{};
  const std::uint8_t* active{};
  cudaStream_t stream{};
  CudaDirectFinalStateAudit proof{};

  bool force_consumable() const noexcept {
    const bool publication_bound =
        state_generation != 0 && state_generation == density_generation &&
        state_generation == operator_generation && state_generation == orbital_generation &&
        state_generation == energy_generation;
    const bool owner_bound = owner != nullptr && stream != nullptr &&
                             owner->resources.stream_ == stream &&
                             execution_generation == owner->execution_generation &&
                             geometry_generation == owner->geometry_generation;
    const bool buffers_bound = density != nullptr && physical_fock != nullptr &&
                               coefficients != nullptr && orbital_energies != nullptr &&
                               occupations != nullptr && physical_residual != nullptr &&
                               energy != nullptr && active != nullptr;
    const bool proof_complete = proof.route != CudaDirectFinalStateRoute::none &&
                                proof.physical_residual_validated && proof.target_precision &&
                                proof.orbital_frame_bound && proof.physical_orbital_energies &&
                                proof.restart_same_density_generation;
    const bool fast_route_valid =
        proof.route != CudaDirectFinalStateRoute::scf_force_ready ||
        (proof.seed_provenance &&
         proof.fallback_reason == CudaDirectFinalStateFallbackReason::none &&
         proof.additional_physical_fock_builds == 0 && proof.additional_final_eigen_solves == 0);
    const bool fallback_route_valid =
        proof.route != CudaDirectFinalStateRoute::canonical_fallback ||
        proof.fallback_reason != CudaDirectFinalStateFallbackReason::none;
    return publication_bound && owner_bound && buffers_bound && proof_complete &&
           fast_route_valid && fallback_route_valid;
  }
};

/** Captured scientific identity; a reference budget has a separate fit proof. */
inline bool same_hf_bucket_execution_options(const ScfOptions& first, const ScfOptions& second) {
  return first.max_iterations == second.max_iterations &&
         first.diis_history == second.diis_history &&
         first.energy_tolerance == second.energy_tolerance &&
         first.density_tolerance == second.density_tolerance &&
         first.screening_tolerance == second.screening_tolerance &&
         first.reference_iteration_screening_tolerance ==
             second.reference_iteration_screening_tolerance &&
         first.compute_forces == second.compute_forces &&
         first.export_physical_reference == second.export_physical_reference &&
         first.reference_provider_initialization_intent ==
             second.reference_provider_initialization_intent &&
         first.reference_provider_initialization_owner ==
             second.reference_provider_initialization_owner &&
         same_provider_initialization_request(first.reference_provider_initialization,
                                              second.reference_provider_initialization) &&
         first.precision_mode == second.precision_mode &&
         first.application_precision_budget == second.application_precision_budget &&
         first.incremental_direct_jk == second.incremental_direct_jk &&
         first.incremental_direct_jk_rebuild_interval ==
             second.incremental_direct_jk_rebuild_interval &&
         first.incremental_direct_jk_density_rms_threshold ==
             second.incremental_direct_jk_density_rms_threshold &&
         first.resolved_fock_build == second.resolved_fock_build;
}

/** Exact identity remains the driver invariant after admission updates the budget. */
inline bool same_hf_bucket_options(const ScfOptions& first, const ScfOptions& second) {
  return same_hf_bucket_execution_options(first, second) &&
         first.reference_memory_budget_bytes == second.reference_memory_budget_bytes;
}

std::size_t hf_cuda_retained_host_numeric_bytes(const CudaRhfBucketPlan& plan) noexcept;
std::size_t hf_cuda_reference_reuse_capacity(const CudaRhfBucketPlan& plan,
                                             const cuda_execution::HostBatch& candidate) noexcept;

/** A changed budget can preserve an already admitted complete reference, but
 * must never retain an optional ERI cache that no longer fits. Rebuilding gives
 * the existing bounded, nonresident reference path another admission attempt. */
inline bool compatible_hf_bucket_options(const CudaRhfBucketPlan& plan,
                                         const cuda_execution::HostBatch& candidate,
                                         const ScfOptions& options) {
  if (!same_hf_bucket_execution_options(plan.options, options)) return false;
  if (!options.export_physical_reference) return same_hf_bucket_options(plan.options, options);
  const auto peak = hf_cuda_reference_reuse_capacity(plan, candidate);
  return peak != std::numeric_limits<std::size_t>::max() &&
         peak <= options.reference_memory_budget_bytes;
}

/** Probe through the numerical owner without adding provider dependencies to lifecycle code.
 * One result feeds topology/resource admission and the corresponding execution. */
generativeqc_status query_hf_cuda_target(
    int device_id, runtime::CudaTargetInfo& target,
    cuda_policy::HfMatrixProfileAdmission* matrix_profile = nullptr);

/** Exact-stack evidence for an already queried target; creates no BLAS handle.
 * Unknown/unsupported identity remains incomplete and cannot admit a profile. */
cuda_policy::HfMatrixProfileContext query_hf_cuda_matrix_profile_context(
    const runtime::CudaTargetInfo& target);

/** First-page sizing from the bounded Direct owner. Device bytes include the
 * arena and tile validator only; host bytes include the packed batch and
 * retained queue only. This is not a total budget or a resource lease. */
struct DirectHfArenaQuote {
  std::size_t explicit_device_bytes{};
  std::size_t packed_host_bytes{};
  std::size_t descriptor_capacity{};
  bool matrix_provider{};
};

/** Run the ordinary cold packing and layout policies without allocating the
 * numerical owner, probing an eigensolver, capturing a graph, or executing SCF. */
generativeqc_status quote_hf_cuda_bucket_arena(const std::vector<core::System>& systems,
                                               const ScfOptions& options, int device_id,
                                               bool unrestricted, DirectHfArenaQuote& result);

/** Explicit numeric provider bytes, excluding opaque handles/graphs. The
 * startup probe runs before the bucket arena is acquired; its peak is not
 * concurrent with the retained workspace of this same cold owner. */
struct DirectHfEigenWorkspaceQuote {
  std::size_t retained_device_bytes{};
  std::size_t retained_host_bytes{};
  std::size_t probe_device_bytes{};
  std::size_t probe_host_bytes{};
  bool solver_provider_possible{};
};

/** Query the explicit solver workspace envelope without running a solve or
 * allocating the probe matrices. Refusal means no shape-only quote is known. */
generativeqc_status quote_hf_cuda_eigen_workspace(std::size_t nbf, std::size_t systems,
                                                  bool unrestricted, int device_id,
                                                  DirectHfEigenWorkspaceQuote& result);

/** Append one cold Direct bucket, including serialized ECP and guess scratch.
 * The declared allowances only apply to selected provider domains. Neither
 * this estimate nor a NumericCap bounds CUDA context or process RSS.
 */
generativeqc_status append_hf_cuda_bucket_resources(
    const std::vector<core::System>& systems, const ScfOptions& options, int device_id,
    bool unrestricted, std::optional<std::uint64_t> retained_provider_allowance,
    std::optional<std::uint64_t> probe_provider_allowance, CudaDirectHfFleetResources& fleet,
    CudaDirectHfFleetResources::Lifetime lifetime =
        CudaDirectHfFleetResources::Lifetime::RetainedBucket);

/** Internal direct-HF numerical driver consumed by the bucket lifecycle owner. */
std::vector<RhfBucketItem> execute_hf_cuda_bucket_driver(
    CudaRhfBucketPlan& plan, const cuda_execution::HostBatch& host,
    const std::vector<core::System>& systems, const ScfOptions& options, int device_id,
    bool unrestricted, bool shell_class_profiling, bool inactive_eigensolver_profiling,
    const runtime::CudaTargetInfo& direct_target,
    std::vector<initial_guess::PreliminaryDiagnostic>* seed_diagnostics = nullptr,
    DirectHfArenaQuote* arena_quote = nullptr);

}  // namespace generativeqc::scf
