#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <cusolverDn.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "build_identity.hpp"
#include "generated_direct_resident_psss_schedule.cuh"
#include "integrals/ecp_cuda.hpp"
#include "molecule/basis.hpp"
#include "posthf/capacity.hpp"
#include "runtime/allocation_measurement.hpp"
#include "runtime/bounded_workspace.hpp"
#include "runtime/cuda_component_trace.hpp"
#include "runtime/cuda_device_facts.hpp"
#include "runtime/cuda_device_scope.hpp"
#include "runtime/cuda_stack_lease.hpp"
#include "runtime/df_progress_trace.hpp"
#include "runtime/loaded_provider_identity.hpp"
#include "runtime/residency_cuda.cuh"
#include "runtime/resource_cuda.cuh"
#include "runtime/resource_usage.hpp"
#include "scf/aot_shell_registry.hpp"
#include "scf/application_precision.hpp"
#include "scf/convergence_limits.hpp"
#include "scf/cuda/arena.hpp"
#include "scf/cuda/basis_transform_kernels.hpp"
#include "scf/cuda/direct_angular_fock.hpp"
#include "scf/cuda/direct_angular_force.hpp"
#include "scf/cuda/direct_bounded_dddd.hpp"
#include "scf/cuda/direct_bounded_exact_force.hpp"
#include "scf/cuda/direct_bounded_fallback.hpp"
#include "scf/cuda/direct_bounded_pages.hpp"
#include "scf/cuda/direct_bounded_tasks.hpp"
#include "scf/cuda/direct_cached_tensor_kernels.hpp"
#include "scf/cuda/direct_constants.hpp"
#include "scf/cuda/direct_coulomb.hpp"
#include "scf/cuda/direct_density_bounds.hpp"
#include "scf/cuda/direct_fock_lowering.hpp"
#include "scf/cuda/direct_generated_tasks.hpp"
#include "scf/cuda/direct_jk_kernels.hpp"
#include "scf/cuda/direct_metadata.hpp"
#include "scf/cuda/direct_packed_fock_kernels.hpp"
#include "scf/cuda/direct_pair_cache.hpp"
#include "scf/cuda/direct_queue_diagnostics.hpp"
#include "scf/cuda/direct_queue_scan.hpp"
#include "scf/cuda/direct_reference_force.hpp"
#include "scf/cuda/direct_resident_tasks.hpp"
#include "scf/cuda/direct_schwarz_kernels.hpp"
#include "scf/cuda/direct_tile_compaction.hpp"
#include "scf/cuda/direct_tile_validation.hpp"
#include "scf/cuda/eigensolver.hpp"
#include "scf/cuda/force_queue_policy.hpp"
#include "scf/cuda/hf_bounded_page_policy.hpp"
#include "scf/cuda/hf_initial_guess.hpp"
#include "scf/cuda/matrix_library.hpp"
#include "scf/cuda/metadata_upload.hpp"
#include "scf/cuda/nuclear_kernels.hpp"
#include "scf/cuda/one_electron_derivatives.cuh"
#include "scf/cuda/one_electron_export_kernels.hpp"
#include "scf/cuda/one_electron_values.cuh"
#include "scf/cuda/one_electron_view.hpp"
#include "scf/cuda/packed_basis.hpp"
#include "scf/cuda/provider_initialization.cuh"
#include "scf/cuda/queue_plan.hpp"
#include "scf/cuda/reference_eri_policy.hpp"
#include "scf/cuda/reference_export.cuh"
#include "scf/cuda/resources.hpp"
#include "scf/cuda/rhf_bucket_internal.hpp"
#include "scf/cuda/rhf_policy.hpp"
#include "scf/cuda/rhf_resident_values.hpp"
#include "scf/cuda/runtime_support.hpp"
#include "scf/cuda/scf_convergence_kernels.hpp"
#include "scf/cuda/scf_density_kernels.hpp"
#include "scf/cuda/scf_diis_kernels.hpp"
#include "scf/cuda/scf_matrix_kernels.hpp"
#include "scf/cuda/scf_state_kernels.hpp"
#include "scf/cuda/structured_matrix.hpp"
#include "scf/cuda/topology.hpp"
#include "scf/cuda/weighted_eri_kernels.hpp"
#include "scf/cuda_density_fitting.hpp"
#include "scf/cuda_density_fitting_integrals.hpp"
#include "scf/cuda_direct_jk.hpp"
#include "scf/cuda_eigensolver_policy.hpp"
#include "scf/cuda_weighted_eri.hpp"
#include "scf/direct_task_layout.hpp"
#include "scf/generated_shell_task.hpp"
#include "scf/mean_field.hpp"
#include "scf/rhf_block_convergence_policy.hpp"
#include "scf/shared_rys_weighted_z.hpp"
#include "solver/cuda/symmetric_eigen_provider.hpp"
#include "solver/cuda/symmetric_eigen_workspace.hpp"
#include "solver/iteration_control.hpp"
#include "tensor/metrics.hpp"

namespace generativeqc::scf {
namespace eigen_provider = ::generativeqc::solver::cuda;

namespace {

using namespace cuda_execution;

// Runtime policy parsing lives in a host-only C++ TU. Keep the numerical CUDA
// source's call sites unchanged while making policy-only edits incremental.
// The legacy spellings below remain documented here for source-level tooling;
// their actual ``std::getenv`` calls and thresholds are implemented by
// ``scf/cuda/rhf_policy.cpp`` so editing policy does not rebuild this TU:
//   std::getenv("GENERATIVEQC_FINAL_FOCK_REBUILD")
//   std::getenv("GENERATIVEQC_PPPS_SIGNATURE_BUCKETING")
//   std::getenv("GENERATIVEQC_PPPS_BLOCK_THREADS")
//   std::getenv("GENERATIVEQC_FORCE_DENSITY_PRODUCT_SCREENING")
//   std::getenv("GENERATIVEQC_PSSS_RESIDENT_BRA")
//   kTightConvergedFockReuseDensityRms = 1.0e-12
//   kExpandedConvergedFockReuseDensityTolerance = 1.0e-9
//   kExpandedConvergedFockReuseDensityRms = 2.0e-9
//   kAutoMixedPrecisionErrorBudgetFraction = 6.25e-02
//   kFloat32UnitRoundoff = 5.9604644775390625e-08
using cuda_policy::aot_shell_class_selection_override_requested;
using cuda_policy::bounded_direct_aot_only_diagnostic_requested;
using cuda_policy::bounded_direct_count_diagnostic_requested;
using cuda_policy::bounded_direct_fock_only_diagnostic_requested;
using cuda_policy::bounded_direct_primary_streaming_fock_mask_requested;
using cuda_policy::bounded_direct_streaming_override_requested;
using cuda_policy::bounded_fock_class_timing_requested;
using cuda_policy::configured_mixed_precision_fock_threshold;
using cuda_policy::converged_fock_reuse_density_rms;
using cuda_policy::direct_tile_validation_requested;
using cuda_policy::force_density_product_screening_requested;
using cuda_policy::graph_native_eigensolver_override_requested;
using cuda_policy::MixedPrecisionFockPolicy;
using cuda_policy::MixedPrecisionItemPolicy;
using cuda_policy::ppps_resident_block_threads_requested;
using cuda_policy::ppps_signature_bucketing_requested;
using cuda_policy::ppss_signature_bucketing_requested;
using cuda_policy::psps_signature_bucketing_requested;
using cuda_policy::resident_ppps_bra_requested;
using cuda_policy::resident_psss_bra_requested;
using cuda_policy::resolve_mixed_precision_fock_policy;
using cuda_policy::resolve_mixed_precision_item;
using cuda_policy::reuse_converged_fock_requested;
using cuda_policy::xsyev_probe_skip_diagnostic_requested;

/** Prepare the resident ppps histogram, prefix, descriptors, and ket records. */
cudaError_t prepare_ppps_resident_tasks(
    cudaStream_t stream, std::size_t active_tile_capacity, std::size_t total_shell_pairs,
    DeviceBatch batch, const std::uint32_t* active_tile_count,
    const ActiveShellQuartetTile* active_tiles, GeneratedPppsResidentTask* resident_tasks,
    GeneratedShellTask* resident_ket_tasks, std::uint32_t* resident_bra_counts,
    std::uint32_t* resident_bra_offsets, std::uint32_t* resident_bra_write_counts,
    std::uint32_t* resident_signature_counts, std::uint32_t* resident_signature_offsets,
    std::uint32_t* resident_ket_signatures, std::uint64_t enabled_mask) {
  if (active_tile_capacity == 0 || total_shell_pairs == 0 || resident_tasks == nullptr ||
      resident_ket_tasks == nullptr || resident_bra_counts == nullptr ||
      resident_bra_offsets == nullptr || resident_bra_write_counts == nullptr ||
      (enabled_mask & (std::uint64_t{1} << kPppsShellClass)) == 0U) {
    return cudaSuccess;
  }
  cudaError_t error =
      cudaMemsetAsync(resident_bra_counts, 0, total_shell_pairs * sizeof(std::uint32_t), stream);
  if (error != cudaSuccess) return error;
  if (resident_signature_counts != nullptr) {
    error = cudaMemsetAsync(resident_signature_counts, 0,
                            total_shell_pairs * kPppsSignatureBucketCount * sizeof(std::uint32_t),
                            stream);
    if (error != cudaSuccess) return error;
  }
  constexpr unsigned preparation_threads = kCaptureSafeKernelThreads;
  const unsigned preparation_blocks =
      static_cast<unsigned>((active_tile_capacity + preparation_threads - 1) / preparation_threads);
  launch_count_ppps_resident_bra_tasks_kernel(preparation_blocks, preparation_threads, 0, stream,
                                              batch, active_tile_capacity, active_tile_count,
                                              active_tiles, enabled_mask, resident_bra_counts,
                                              resident_signature_counts);
  error = cudaPeekAtLastError();
  if (error != cudaSuccess) return error;
  launch_prefix_ppps_resident_bra_tasks_kernel(1, 1, 0, stream, total_shell_pairs,
                                               resident_bra_counts, resident_bra_offsets,
                                               resident_bra_write_counts, resident_tasks);
  error = cudaPeekAtLastError();
  if (error != cudaSuccess) return error;
  if (resident_signature_counts != nullptr && resident_signature_offsets != nullptr) {
    launch_prefix_ppps_resident_signature_buckets_kernel(
        static_cast<unsigned>(total_shell_pairs), 1, 0, stream, total_shell_pairs,
        resident_bra_offsets, resident_signature_counts, resident_signature_offsets);
    error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
  }
  launch_materialize_ppps_resident_bra_tasks_kernel(
      preparation_blocks, preparation_threads, 0, stream, batch, active_tile_capacity,
      active_tile_count, active_tiles, resident_bra_offsets, resident_bra_write_counts,
      resident_signature_offsets, resident_signature_counts, resident_ket_tasks,
      resident_ket_signatures);
  return cudaPeekAtLastError();
}

/** Prepare compact exact-class slices shared by generated Fock and force code. */
cudaError_t prepare_generated_shell_tasks(
    cudaStream_t stream, std::size_t total_tile_capacity, std::size_t generated_task_capacity,
    const std::uint32_t* active_tile_offsets, DeviceBatch batch,
    const std::uint32_t* active_tile_counts, const ActiveShellQuartetTile* active_tiles,
    GeneratedShellTask* generated_tasks, std::uint8_t* generated_shell_classes,
    std::uint32_t* generated_task_offsets, std::uint32_t* generated_task_counts,
    std::uint32_t* generated_task_write_counts, std::uint32_t* generated_task_heads,
    std::uint64_t low_order_signature_mask, std::uint32_t* low_order_signature_counts,
    std::uint32_t* low_order_signature_offsets, std::uint64_t enabled_mask,
    const std::uint64_t* enabled_mask_pointer, bool exclude_resident_ppps) {
  if ((enabled_mask == 0U && enabled_mask_pointer == nullptr) || generated_task_capacity == 0 ||
      total_tile_capacity == 0) {
    return cudaSuccess;
  }
  cudaError_t error =
      cudaMemsetAsync(generated_task_counts, 0,
                      detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t), stream);
  if (error != cudaSuccess) return error;
  if (low_order_signature_counts != nullptr) {
    error = cudaMemsetAsync(low_order_signature_counts, 0,
                            kLowOrderSignatureElementCount * sizeof(std::uint32_t), stream);
    if (error != cudaSuccess) return error;
  }
  constexpr unsigned preparation_threads = kCaptureSafeKernelThreads;
  const unsigned preparation_blocks =
      static_cast<unsigned>((total_tile_capacity + preparation_threads - 1) / preparation_threads);
  launch_classify_generated_shell_tasks_kernel(
      preparation_blocks, preparation_threads, 0, stream, batch, total_tile_capacity,
      active_tile_offsets, active_tile_counts, active_tiles, enabled_mask, enabled_mask_pointer,
      exclude_resident_ppps, generated_task_counts, generated_shell_classes,
      low_order_signature_mask, low_order_signature_counts);
  error = cudaPeekAtLastError();
  if (error != cudaSuccess) return error;
  launch_prefix_generated_shell_task_counts_kernel(
      1, 1, 0, stream, generated_task_counts, generated_task_offsets, generated_task_write_counts,
      generated_task_heads);
  error = cudaPeekAtLastError();
  if (error != cudaSuccess) return error;
  if (low_order_signature_counts != nullptr && low_order_signature_offsets != nullptr) {
    launch_prefix_low_order_signature_counts_kernel(
        1, 1, 0, stream, generated_task_offsets, low_order_signature_mask,
        low_order_signature_counts, low_order_signature_offsets);
    error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
  }
  launch_materialize_generated_shell_tasks_kernel(
      preparation_blocks, preparation_threads, 0, stream, batch, total_tile_capacity, active_tiles,
      generated_shell_classes, generated_task_offsets, generated_task_write_counts, generated_tasks,
      low_order_signature_mask, low_order_signature_offsets, low_order_signature_counts);
  return cudaPeekAtLastError();
}

/**
 * Bucket all enabled generated classes once, then launch their force slices.
 *
 * Counts, offsets, and worker heads remain device-resident, so adding an AOT
 * class does not add a host synchronization or another scan of every active
 * quartet. The generated persistent kernels apply their class offset when
 * loading tasks from the shared compact allocation.
 */
cudaError_t launch_generated_shell_class_forces(
    cudaStream_t stream, std::size_t total_tile_capacity, std::size_t generated_task_capacity,
    const std::array<std::size_t, detail::kDirectQuartetAngularOrderCount>& capacities,
    const std::uint32_t* active_tile_offsets, DeviceBatch batch,
    const std::uint32_t* active_tile_counts, const ActiveShellQuartetTile* active_tiles,
    GeneratedShellTask* generated_tasks, std::uint8_t* generated_shell_classes,
    std::uint32_t* generated_task_offsets, std::uint32_t* generated_task_counts,
    std::uint32_t* generated_task_write_counts, std::uint32_t* generated_task_heads,
    std::uint32_t* low_order_signature_counts, std::uint32_t* low_order_signature_offsets,
    GeneratedPppsResidentTask* resident_ppps_tasks, GeneratedShellTask* resident_ppps_ket_tasks,
    std::uint32_t* resident_ppps_bra_counts, std::uint32_t* resident_ppps_bra_offsets,
    std::uint32_t* resident_ppps_bra_write_counts, std::uint32_t* resident_ppps_signature_counts,
    std::uint32_t* resident_ppps_signature_offsets, std::uint32_t* resident_ppps_signatures,
    std::size_t total_shell_pairs, bool resident_ppps_enabled,
    bool resident_ppps_signature_bucketing, bool psps_signature_bucketing,
    bool ppss_signature_bucketing, unsigned resident_ppps_block_threads,
    unsigned persistent_worker_blocks, bool unrestricted, std::uint64_t enabled_mask,
    double screening_tolerance, const double* schwarz_bounds, const double* density,
    double* forces) {
  bool use_resident_ppps =
      resident_ppps_enabled && (enabled_mask & (std::uint64_t{1} << kPppsShellClass)) != 0U;
  if (total_tile_capacity == 0 || (enabled_mask == 0U && !use_resident_ppps) ||
      (generated_task_capacity == 0 && !use_resident_ppps)) {
    return cudaSuccess;
  }
  cudaError_t error = cudaSuccess;
  if (use_resident_ppps) {
    std::size_t ppps_tile_offset = 0;
    for (unsigned order = 0; order < kPppsAngularOrder; ++order) {
      ppps_tile_offset += capacities[order];
    }
    // ppps has total angular order three.  Restrict both grouping scans to
    // that fixed partition instead of rereading every active shell quartet.
    error = prepare_ppps_resident_tasks(
        stream, capacities[kPppsAngularOrder], total_shell_pairs, batch,
        active_tile_counts + kPppsAngularOrder, active_tiles + ppps_tile_offset,
        resident_ppps_tasks, resident_ppps_ket_tasks, resident_ppps_bra_counts,
        resident_ppps_bra_offsets, resident_ppps_bra_write_counts,
        resident_ppps_signature_bucketing ? resident_ppps_signature_counts : nullptr,
        resident_ppps_signature_bucketing ? resident_ppps_signature_offsets : nullptr,
        resident_ppps_signatures, enabled_mask);
    if (error != cudaSuccess) return error;
  }
  if (use_resident_ppps) {
    // Probe the selected AOT profile before excluding eligible ppps records
    // from the ordinary queue.  A portable profile may contain the ordinary
    // ppps class without its optional resident route; in that case fall back
    // losslessly instead of dropping the resident-eligible quartets.
    error = generated::launch_ppps_resident(
        stream, unrestricted, resident_ppps_tasks, resident_ppps_ket_tasks,
        batch.shell_pair_primitive_offsets, batch.shell_primitive_pairs,
        batch.direct_ao_coefficients, batch.positions, screening_tolerance, schwarz_bounds, density,
        forces, resident_ppps_block_threads, total_shell_pairs);
    if (error == cudaErrorNotSupported) {
      use_resident_ppps = false;
    } else if (error != cudaSuccess) {
      return error;
    }
  }
  const std::uint64_t low_order_signature_mask =
      (psps_signature_bucketing ? (std::uint64_t{1} << kPspsShellClass) : 0U) |
      (ppss_signature_bucketing ? (std::uint64_t{1} << kPpssShellClass) : 0U);
  error = prepare_generated_shell_tasks(
      stream, total_tile_capacity, generated_task_capacity, active_tile_offsets, batch,
      active_tile_counts, active_tiles, generated_tasks, generated_shell_classes,
      generated_task_offsets, generated_task_counts, generated_task_write_counts,
      generated_task_heads, low_order_signature_mask,
      low_order_signature_mask != 0U ? low_order_signature_counts : nullptr,
      low_order_signature_mask != 0U ? low_order_signature_offsets : nullptr, enabled_mask, nullptr,
      use_resident_ppps);
  if (error != cudaSuccess) return error;

  std::size_t kernel_count = 0;
  const generated::ShellKernelMetadata* kernels = generated::selected_shell_kernels(kernel_count);
  for (std::size_t kernel_index = 0; kernel_index < kernel_count; ++kernel_index) {
    const generated::ShellKernelMetadata& kernel = kernels[kernel_index];
    if ((enabled_mask & (std::uint64_t{1} << kernel.shell_class)) == 0U) {
      continue;
    }
    const unsigned worker_blocks =
        std::min(static_cast<unsigned>(capacities[kernel.angular_order]), persistent_worker_blocks);
    error = generated::launch_shell_class(
        kernel.shell_class, stream, unrestricted, worker_blocks, generated_tasks,
        generated_task_offsets + kernel.shell_class, batch.shell_pair_primitive_offsets,
        batch.shell_primitive_pairs, batch.direct_ao_coefficients, batch.positions,
        screening_tolerance, schwarz_bounds, density, forces,
        generated_task_counts + kernel.shell_class, generated_task_heads + kernel.shell_class);
    if (error != cudaSuccess) return error;
  }
  // The resident launch precedes ordinary preparation so an unsupported
  // optional route can select the complete fallback queue without dropping
  // any eligible ppps records.
  return cudaSuccess;
}

/**
 * Bucket all enabled generated classes once, then launch their Fock slices.
 *
 * The mask stays device-resident so graph replay can change the environment
 * selection without changing its fixed preparation and worker launch nodes.
 */
cudaError_t launch_generated_shell_class_focks(
    cudaStream_t stream, std::size_t total_tile_capacity, std::size_t generated_task_capacity,
    const std::array<std::size_t, detail::kDirectQuartetAngularOrderCount>& capacities,
    const std::uint32_t* active_tile_offsets, DeviceBatch batch,
    const std::uint32_t* active_tile_counts, const ActiveShellQuartetTile* active_tiles,
    GeneratedShellTask* generated_tasks, std::uint8_t* generated_shell_classes,
    std::uint32_t* generated_task_offsets, std::uint32_t* generated_task_counts,
    std::uint32_t* generated_task_write_counts, std::uint32_t* generated_task_heads,
    const std::uint64_t* enabled_mask, unsigned persistent_worker_blocks, bool unrestricted,
    double screening_tolerance, const double* schwarz_bounds, const double* density, double* fock,
    const cuda_policy::SharedRysXyPolicy& shared_rys_xy) {
  cudaError_t error = prepare_generated_shell_tasks(
      stream, total_tile_capacity, generated_task_capacity, active_tile_offsets, batch,
      active_tile_counts, active_tiles, generated_tasks, generated_shell_classes,
      generated_task_offsets, generated_task_counts, generated_task_write_counts,
      generated_task_heads, 0U, nullptr, nullptr, 0U, enabled_mask, false);
  if (error != cudaSuccess) return error;

  std::size_t kernel_count = 0;
  const generated::ShellKernelMetadata* kernels =
      generated::selected_fock_shell_kernels(kernel_count);
  for (std::size_t kernel_index = 0; kernel_index < kernel_count; ++kernel_index) {
    const generated::ShellKernelMetadata& kernel = kernels[kernel_index];
    // The capacity is a task bound, whereas packed Fock workers claim a warp
    // of tasks at once. Keep the compiler's claim width in the grid bound so
    // small topologies do not enqueue thousands of empty persistent CTAs.
    const std::size_t task_capacity = capacities[kernel.angular_order];
    const std::size_t claim_width = kernel.fock_tasks_per_claim;
    const std::size_t capacity_workers =
        task_capacity / claim_width + (task_capacity % claim_width != 0U);
    const unsigned worker_blocks =
        std::min(static_cast<unsigned>(capacity_workers), persistent_worker_blocks);
    error = (shared_rys_xy.selects(kernel.shell_class)
                 ? (shared_rys_xy.weighted_z()
                        ? generated::launch_shell_class_shared_rys_weighted_z_fock
                        : generated::launch_shell_class_shared_rys_xy_fock)
                 : generated::launch_shell_class_fock)(
        kernel.shell_class, stream, unrestricted, worker_blocks, generated_tasks,
        generated_task_offsets + kernel.shell_class, batch.shell_pair_primitive_offsets,
        batch.shell_primitive_pairs, batch.direct_ao_coefficients, batch.positions,
        screening_tolerance, schwarz_bounds, density, fock,
        generated_task_counts + kernel.shell_class, generated_task_heads + kernel.shell_class);
    if (error != cudaSuccess) return error;
  }
  return cudaSuccess;
}

/** Bucket the FP32 queue and launch only generated mixed-Fock capabilities. */
cudaError_t launch_generated_shell_class_mixed_focks(
    cudaStream_t stream, std::size_t total_tile_capacity, std::size_t generated_task_capacity,
    const std::array<std::size_t, detail::kDirectQuartetAngularOrderCount>& capacities,
    const std::uint32_t* active_tile_offsets, DeviceBatch batch,
    const std::uint32_t* active_tile_counts, const ActiveShellQuartetTile* active_tiles,
    GeneratedShellTask* generated_tasks, std::uint8_t* generated_shell_classes,
    std::uint32_t* generated_task_offsets, std::uint32_t* generated_task_counts,
    std::uint32_t* generated_task_write_counts, std::uint32_t* generated_task_heads,
    const std::uint64_t* enabled_mask, unsigned persistent_worker_blocks, bool unrestricted,
    double screening_tolerance, const double* schwarz_bounds, const double* density, double* fock) {
  const std::uint64_t capability_mask = generated::enabled_mixed_fock_shell_class_mask();
  if (capability_mask == 0U) return cudaSuccess;
  cudaError_t error = prepare_generated_shell_tasks(
      stream, total_tile_capacity, generated_task_capacity, active_tile_offsets, batch,
      active_tile_counts, active_tiles, generated_tasks, generated_shell_classes,
      generated_task_offsets, generated_task_counts, generated_task_write_counts,
      generated_task_heads, 0U, nullptr, nullptr, 0U, enabled_mask, false);
  if (error != cudaSuccess) return error;

  std::size_t kernel_count = 0;
  const generated::ShellKernelMetadata* kernels =
      generated::selected_fock_shell_kernels(kernel_count);
  for (std::size_t kernel_index = 0; kernel_index < kernel_count; ++kernel_index) {
    const generated::ShellKernelMetadata& kernel = kernels[kernel_index];
    if ((capability_mask & (std::uint64_t{1} << kernel.shell_class)) == 0U) {
      continue;
    }
    const unsigned worker_blocks =
        std::min(static_cast<unsigned>(capacities[kernel.angular_order]), persistent_worker_blocks);
    error = generated::launch_shell_class_mixed_fock(
        kernel.shell_class, stream, unrestricted, worker_blocks, generated_tasks,
        generated_task_offsets + kernel.shell_class, batch.shell_pair_primitive_offsets,
        batch.shell_primitive_pairs, batch.direct_ao_coefficients, batch.positions,
        screening_tolerance, schwarz_bounds, density, fock,
        generated_task_counts + kernel.shell_class, generated_task_heads + kernel.shell_class);
    if (error != cudaSuccess) return error;
  }
  return cudaSuccess;
}

void fill_global_failure(std::vector<RhfBucketItem>& outputs, generativeqc_status status) {
  for (RhfBucketItem& output : outputs) output.status = status;
}

}  // namespace

namespace {

eigen_provider::EigenWorkspaceResult prepare_hf_eigen_workspace(
    const eigen_provider::SymmetricEigenResources& resources,
    eigen_provider::SymmetricEigenFamily family, std::size_t nbf, std::size_t batch_size,
    std::size_t spin_batch_size, const double* matrix, const double* eigenvalues,
    eigen_provider::PreparedSymmetricEigenWorkspace& prepared) noexcept {
  const bool jacobi = family == eigen_provider::SymmetricEigenFamily::jacobi_batched;
  const bool serial = family == eigen_provider::SymmetricEigenFamily::xsyevd;
  // UHF submits both capacities; RHF deliberately queries its duplicate
  // capacity twice. Serial workspace is independent of the number of solves.
  const std::int64_t first_capacity = jacobi ? spin_batch_size : serial ? 1 : batch_size;
  const auto spin_capacity = static_cast<std::int64_t>(spin_batch_size);
  const eigen_provider::SymmetricEigenQueryRange ranges[]{
      {first_capacity, first_capacity, eigen_provider::Eigenvectors::values_and_vectors},
      {spin_capacity, spin_capacity, eigen_provider::Eigenvectors::values_and_vectors}};
  return eigen_provider::prepare_symmetric_eigen_workspace(
      resources, {family, static_cast<std::int64_t>(nbf), ranges, jacobi || serial ? 1u : 2u},
      matrix, eigenvalues, prepared);
}

/** Validated tensor element counts and pair extents for one CUDA HF bucket. */
struct HfBucketExtents {
  std::size_t spin_batch_size{0};
  std::size_t matrix_size{0};
  std::size_t eri_size{0};
  std::size_t matrix_elements{0};
  std::size_t spin_matrix_elements{0};
  std::size_t eri_elements{0};
  std::size_t pair_count{0};
  std::size_t pair_elements{0};
  std::size_t direct_matrix_size{0};
  std::size_t direct_matrix_elements{0};
  std::size_t direct_spin_matrix_elements{0};
  std::size_t direct_pair_count{0};
  std::size_t direct_pair_elements{0};
  std::size_t public_ao_elements{0};
  std::size_t rectangular_matrix_elements{0};
  std::size_t spin_rectangular_matrix_elements{0};
};

/** Compute checked matrix/pair/ERI extents and enforce CUDA launch index bounds. */
bool compute_hf_bucket_extents(std::size_t batch_size, std::size_t nbf, std::size_t direct_nbf,
                               std::size_t spin_count, HfBucketExtents& out) {
  std::size_t nbf_plus_one = 0;
  std::size_t pair_product = 0;
  std::size_t direct_nbf_plus_one = 0;
  std::size_t direct_pair_product = 0;
  if (!generativeqc::runtime::checked_multiply(nbf, nbf, out.matrix_size) ||
      !generativeqc::runtime::checked_multiply(out.matrix_size, out.matrix_size, out.eri_size) ||
      !generativeqc::runtime::checked_multiply(batch_size, out.matrix_size, out.matrix_elements) ||
      !generativeqc::runtime::checked_multiply(batch_size, spin_count, out.spin_batch_size) ||
      !generativeqc::runtime::checked_multiply(out.matrix_elements, spin_count,
                                               out.spin_matrix_elements) ||
      !generativeqc::runtime::checked_multiply(batch_size, out.eri_size, out.eri_elements) ||
      !generativeqc::runtime::checked_add(nbf, 1, nbf_plus_one) ||
      !generativeqc::runtime::checked_multiply(nbf, nbf_plus_one, pair_product) ||
      !generativeqc::runtime::checked_multiply(direct_nbf, direct_nbf, out.direct_matrix_size) ||
      !generativeqc::runtime::checked_multiply(batch_size, out.direct_matrix_size,
                                               out.direct_matrix_elements) ||
      !generativeqc::runtime::checked_multiply(out.direct_matrix_elements, spin_count,
                                               out.direct_spin_matrix_elements) ||
      !generativeqc::runtime::checked_add(direct_nbf, 1, direct_nbf_plus_one) ||
      !generativeqc::runtime::checked_multiply(direct_nbf, direct_nbf_plus_one,
                                               direct_pair_product) ||
      !generativeqc::runtime::checked_multiply(batch_size, nbf, out.public_ao_elements) ||
      !generativeqc::runtime::checked_multiply(out.public_ao_elements, direct_nbf,
                                               out.rectangular_matrix_elements) ||
      !generativeqc::runtime::checked_multiply(out.rectangular_matrix_elements, spin_count,
                                               out.spin_rectangular_matrix_elements)) {
    return false;
  }
  out.pair_count = pair_product / 2;
  out.direct_pair_count = direct_pair_product / 2;
  if (!generativeqc::runtime::checked_multiply(batch_size, out.pair_count, out.pair_elements) ||
      !generativeqc::runtime::checked_multiply(batch_size, out.direct_pair_count,
                                               out.direct_pair_elements)) {
    return false;
  }
  return out.matrix_elements <= std::numeric_limits<unsigned>::max() &&
         out.spin_matrix_elements <= std::numeric_limits<unsigned>::max() &&
         out.direct_matrix_elements <= std::numeric_limits<unsigned>::max() &&
         out.direct_spin_matrix_elements <= std::numeric_limits<unsigned>::max() &&
         out.rectangular_matrix_elements <= std::numeric_limits<unsigned>::max() &&
         out.spin_rectangular_matrix_elements <= std::numeric_limits<unsigned>::max() &&
         out.direct_pair_elements <= std::numeric_limits<unsigned>::max() &&
         out.spin_batch_size <= static_cast<std::size_t>(std::numeric_limits<int>::max());
}

/** Validate pending reference provider owner preconditions before entering SCF execution. */
ReferenceResidentValuesSelection validate_pending_reference_owner(const ScfOptions& options,
                                                                  bool unrestricted,
                                                                  std::size_t system_count) {
  const auto pending_resident_selection =
      options.reference_provider_initialization_owner
          ? reference_resident_values_selection(std::getenv("GENERATIVEQC_RHF_RESIDENT_VALUES"))
          : ReferenceResidentValuesSelection::disabled;
  if (options.reference_provider_initialization_owner) {
    options.reference_provider_initialization_owner->require_current();
    if (!options.export_physical_reference || unrestricted || system_count != 1 ||
        !options.reference_provider_initialization_intent ||
        options.reference_provider_initialization)
      throw std::invalid_argument(
          "pending provider intent requires one restricted physical reference");
    if (pending_resident_selection == ReferenceResidentValuesSelection::forced)
      throw ProviderInitializationUnavailable(
          "forced transient resident source is outside pending-owner lifetime scope");
    if (pending_resident_selection == ReferenceResidentValuesSelection::invalid)
      throw std::invalid_argument("invalid reference resident-values selection");
  }
  return pending_resident_selection;
}

std::vector<RhfBucketItem> execute_hf_cuda_bucket(
    CudaRhfBucketPlan& plan, const HostBatch& host, const std::vector<core::System>& systems,
    const ScfOptions& options, int device_id, bool unrestricted, bool shell_class_profiling,
    bool inactive_eigensolver_profiling, const runtime::CudaTargetInfo& direct_target,
    std::vector<initial_guess::PreliminaryDiagnostic>* seed_diagnostics,
    DirectHfArenaQuote* arena_quote) {
  const auto pending_resident_selection =
      validate_pending_reference_owner(options, unrestricted, systems.size());
  const runtime::ResidencyExecution residency_execution(runtime::ResidencyOwner::hf_bucket);
  using SourceRole = runtime::ResidencyRole;
  using SourceSite = runtime::ResidencySite;
  using SourcePayload = runtime::ResidencyPayload;
  const std::size_t batch_size = host.warm_mask.size();
  std::vector<RhfBucketItem> outputs(batch_size);
  if (!std::isfinite(options.reference_iteration_screening_tolerance) ||
      options.reference_iteration_screening_tolerance < 0.0) {
    fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    return outputs;
  }
  if (options.export_physical_reference &&
      (unrestricted || options.screening_tolerance != 0 || batch_size != 1)) {
    fill_global_failure(outputs, GENERATIVEQC_STATUS_NOT_IMPLEMENTED);
    return outputs;
  }
  const auto shared_rys_xy_request = cuda_policy::shared_rys_xy_requested();
  if (shared_rys_xy_request == cuda_policy::SharedRysXyRequest::Invalid) {
    fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    return outputs;
  }
  const auto block_convergence_request = cuda_policy::rhf_block_convergence_requested();
  if (block_convergence_request == cuda_policy::RhfBlockConvergenceRequest::Invalid) {
    fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    return outputs;
  }
  const auto convergence_request = cuda_policy::hf_convergence_requested();
  if (convergence_request == cuda_policy::HfConvergenceRequest::Invalid) {
    fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    return outputs;
  }
  // Generated capability registries read CUDA's current device. Re-select
  // before admission on every execution, including interleaved cached owners.
  cudaError_t cuda_error = options.reference_provider_initialization_owner &&
                                   options.reference_provider_initialization_owner->identity_bound()
                               ? cudaSuccess
                               : cudaSetDevice(device_id);
  if (cuda_error != cudaSuccess) {
    fill_global_failure(outputs, cuda_status(cuda_error));
    return outputs;
  }
  plan.last_shell_class_profile.reset();
  plan.last_ppps_queue_profile.reset();
  plan.last_inactive_eigensolver_profile.reset();

  // Admission, topology packing and execution share one visibility-safe probe.
  const auto direct_profile =
      cuda_policy::resolve_hf_direct_tuning_profile(options.export_physical_reference);
  const cuda_policy::DirectJkSchedulePolicy direct_schedule =
      cuda_policy::resolve_direct_jk_schedule_policy(direct_target, direct_profile);

  const std::size_t nbf = host.nbf;
  const std::size_t direct_nbf = host.direct_nbf;
  const std::size_t spin_count = host.spin_count;
  HfBucketExtents extents{};
  if (!compute_hf_bucket_extents(batch_size, nbf, direct_nbf, spin_count, extents)) {
    fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    return outputs;
  }
  const std::size_t spin_batch_size = extents.spin_batch_size;
  const std::size_t matrix_size = extents.matrix_size;
  const std::size_t matrix_elements = extents.matrix_elements;
  const std::size_t spin_matrix_elements = extents.spin_matrix_elements;
  const std::size_t eri_elements = extents.eri_elements;
  const std::size_t pair_count = extents.pair_count;
  const std::size_t direct_spin_matrix_elements = extents.direct_spin_matrix_elements;
  const std::size_t direct_pair_count = extents.direct_pair_count;
  const std::size_t direct_pair_elements = extents.direct_pair_elements;
  const auto matrix_admission = host.matrix_admission.available_if(plan.matrix_context_enabled);
  const std::size_t total_atoms = host.atomic_numbers.size();
  const std::size_t total_shells = host.shell_atoms.size();
  const std::size_t total_shell_pairs = host.shell_pair_first.size();
  if (host.shell_pair_primitive_offsets.size() != total_shell_pairs + 1 ||
      host.shell_pair_primitive_offsets.back() < 0) {
    fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    return outputs;
  }
  const std::size_t total_shell_pair_primitives =
      static_cast<std::size_t>(host.shell_pair_primitive_offsets.back());
  if (host.system_shell_quartet_offsets.size() != batch_size + 1 ||
      host.system_shell_quartet_offsets.back() < 0) {
    fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    return outputs;
  }
  const std::size_t total_shell_quartets =
      static_cast<std::size_t>(host.system_shell_quartet_offsets.back());
  if (host.system_shell_pair_block_offsets.size() != batch_size + 1 ||
      host.system_shell_pair_block_quartet_offsets.size() != batch_size + 1 ||
      host.system_shell_pair_block_offsets.back() < 0 ||
      host.system_shell_pair_block_quartet_offsets.back() < 0) {
    fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    return outputs;
  }
  const std::size_t total_shell_pair_blocks =
      static_cast<std::size_t>(host.system_shell_pair_block_offsets.back());
  const std::size_t total_shell_pair_block_quartets =
      static_cast<std::size_t>(host.system_shell_pair_block_quartet_offsets.back());
  // Force requests use the compiler-owned quartet derivative consumers even for
  // small HF systems. Persistent ERIs remain an energy-only profitability path;
  // keeping their handwritten force consumer would duplicate generated science.
  const bool requested_persistent_eri =
      !options.compute_forces && !options.export_physical_reference && host.persistent_eri;
  const bool reference_quartets =
      options.export_physical_reference &&
      reference_quartet_direct(
          nbf, *std::max_element(host.shell_angular.begin(), host.shell_angular.end()));
  const bool requested_quartet_direct =
      (!options.export_physical_reference || reference_quartets) && !requested_persistent_eri &&
      std::all_of(host.shell_angular.begin(), host.shell_angular.end(),
                  [](std::uint8_t angular) { return angular <= 3; });
  const bool requested_transformed_direct = requested_quartet_direct && direct_nbf != nbf;
  // Large/d/f references share the bounded quartet owner; cache-eligible s/p
  // references retain optional residency and its matrix-direct fallback. The
  // actual solver workspace and every selected numeric arena remain budgeted.
  bool requested_bounded_direct_streaming =
      requested_quartet_direct &&
      (reference_quartets ||
       detail::direct_topology_requires_bounded_streaming(total_shell_quartets) ||
       bounded_direct_streaming_override_requested());
  const bool requested_graph_native_eigensolver_override =
      !options.export_physical_reference && graph_native_eigensolver_override_requested();
  const bool xsyev_probe_skip_diagnostic = xsyev_probe_skip_diagnostic_requested();
  // Read this on every cached execution so one prepared batch can provide a
  // fixed-dm0 old/new A/B without rebuilding its immutable topology plan.
  const bool force_density_product_screening = force_density_product_screening_requested();
  const bool bounded_direct_count_diagnostic = bounded_direct_count_diagnostic_requested();
  const bool bounded_direct_aot_only_diagnostic = bounded_direct_aot_only_diagnostic_requested();
  const bool bounded_direct_fock_only_diagnostic = bounded_direct_fock_only_diagnostic_requested();
  const auto primary_streaming_fock_override =
      bounded_direct_primary_streaming_fock_mask_requested();
  const std::uint64_t requested_primary_streaming_fock_mask =
      primary_streaming_fock_override.value_or(
          generated::preferred_streaming_fock_shell_class_mask());
  const bool bounded_fock_class_timing = bounded_fock_class_timing_requested();
  const bool bounded_materialized_fock = cuda_policy::direct_pair_materialized_values_requested();
  const auto direct_tile_validation_policy = cuda_policy::resolve_direct_tile_validation_policy();
  const bool direct_tile_validation = direct_tile_validation_policy.requested;
  // Read this per execution so one prepared topology can compare the new
  // route with the complete ordinary ppps queue in the same binary.
  const bool resident_ppps_bra = resident_ppps_bra_requested();
  const bool resident_ppps_signature_bucketing = ppps_signature_bucketing_requested();
  const bool psps_signature_bucketing = psps_signature_bucketing_requested();
  const bool ppss_signature_bucketing = ppss_signature_bucketing_requested();
  const unsigned resident_ppps_block_threads = ppps_resident_block_threads_requested();
  const bool first_setup = !plan.initialized;
  // A reused/captured owner consumes its original choice even if environment
  // controls change later. Each rebuilt geometry receives a fresh selection.
  const auto j_rys_fock_mask =
      first_setup ? cuda_execution::prepare_direct_fock_rys_mask(false) : plan.j_rys_fock_mask;
  const auto k_rys_fock_mask =
      first_setup ? cuda_execution::prepare_direct_fock_rys_mask(true) : plan.k_rys_fock_mask;
  const char* separate_control = std::getenv("GENERATIVEQC_DIRECT_HF_SEPARATE_JK");
  const bool separate_fock_jk =
      first_setup ? j_rys_fock_mask != 0 || k_rys_fock_mask != 0 ||
                        (separate_control != nullptr && std::strcmp(separate_control, "1") == 0)
                  : plan.separate_fock_jk;
  detail::DirectQuartetTaskLayout direct_task_layout{};
  std::size_t total_shell_quartet_tiles = 0;
  if (requested_quartet_direct && first_setup && !requested_bounded_direct_streaming) {
    // Exact topology capacities are immutable for a prepared bucket. Their
    // pair-of-pairs enumeration is O(n_shell_pairs^2), so recomputing it on
    // every warm replay adds substantial host latency at large AO counts.
    if (!detail::make_direct_quartet_task_layout(
            host.shell_direct_ao_offsets, host.shell_angular, host.system_shell_pair_offsets,
            host.shell_pair_first, host.shell_pair_second, kMixedFockMinimumAngularOrder,
            direct_task_layout) ||
        direct_task_layout.shell_quartet_count != total_shell_quartets) {
      fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
      return outputs;
    }
    total_shell_quartet_tiles = direct_task_layout.exact_tile_count;
    if (total_shell_quartet_tiles > detail::kDirectFixedTopologyTileLimit) {
      // A high-angular topology can exceed the fixed grid before its quartet
      // count alone proves that fact. Discard the setup-only exact counts and
      // use the same bounded device enumerator as obviously large systems.
      requested_bounded_direct_streaming = true;
      direct_task_layout = {};
      total_shell_quartet_tiles = 0;
    } else if (direct_task_layout.exact_tile_count >
               direct_schedule.fixed_topology.arena_maximum_bytes / sizeof(GeneratedShellTask)) {
      // The uint32 grid limit is much larger than a practical descriptor
      // arena on a 32 GiB device.  Route large-but-grid-addressable buckets
      // through bounded streaming before make_layout() reserves the complete
      // generated task array.
      requested_bounded_direct_streaming = true;
      direct_task_layout = {};
      total_shell_quartet_tiles = 0;
    }
  } else if (requested_quartet_direct) {
    requested_bounded_direct_streaming =
        first_setup ? requested_bounded_direct_streaming : plan.bounded_direct_streaming;
    total_shell_quartet_tiles =
        requested_bounded_direct_streaming ? 0 : plan.total_shell_quartet_tiles;
  }
  // Query the authoritative batched grid limit before any device geometry or
  // retained plan state is changed. A provider error must leave a warm plan
  // reusable at its previous geometry. Single-system and bounded-streaming
  // plans never consume this property.
  std::size_t maximum_compaction_grid_y = 0;
  if (requested_quartet_direct && !requested_bounded_direct_streaming && batch_size > 1) {
    cudaDeviceProp compaction_properties{};
    const auto compaction_target_error = cudaGetDeviceProperties(&compaction_properties, device_id);
    if (compaction_target_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(compaction_target_error));
      return outputs;
    }
    maximum_compaction_grid_y = static_cast<std::size_t>(compaction_properties.maxGridSize[1]);
  }
  // Per-item mixed-capable tile census: the FP32-error budget is evaluated for
  // every system on its own count. Bounded streaming keeps zeros, which the
  // policy refuses rather than guesses, and the largest census is the batch
  // ceiling that decides whether the plan allocates the route at all.
  std::vector<std::size_t> mixed_precision_system_census(batch_size, 0U);
  if (requested_quartet_direct && !requested_bounded_direct_streaming) {
    if (first_setup) {
      mixed_precision_system_census = direct_task_layout.system_mixed_capable_tile_counts;
      if (mixed_precision_system_census.size() != batch_size) {
        fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
        return outputs;
      }
    } else if (plan.mixed_precision_system_census.size() == batch_size) {
      for (std::size_t system = 0; system < batch_size; ++system) {
        mixed_precision_system_census[system] = plan.mixed_precision_system_census[system];
      }
    }
  }
  const std::size_t mixed_precision_eligible_tile_count =
      mixed_precision_system_census.empty()
          ? 0U
          : *std::max_element(mixed_precision_system_census.begin(),
                              mixed_precision_system_census.end());
  const MixedPrecisionFockPolicy requested_precision_policy =
      requested_quartet_direct
          ? resolve_mixed_precision_fock_policy(
                options.precision_mode, options.energy_tolerance, options.screening_tolerance,
                static_cast<double>(mixed_precision_eligible_tile_count))
          : MixedPrecisionFockPolicy{};
  const std::optional<double> requested_mixed_precision_fock_threshold =
      requested_precision_policy.threshold;
  const bool requested_mixed_precision_fock = requested_mixed_precision_fock_threshold.has_value();
  const bool orbital_gradient_owner =
      !unrestricted && !requested_mixed_precision_fock && !options.export_physical_reference &&
      options.application_precision_budget == std::array<double, 3>{} &&
      std::none_of(systems.begin(), systems.end(), [](const auto& system) {
        return !system.ecp_terms.empty() ||
               std::any_of(system.atoms.begin(), system.atoms.end(),
                           [](const auto& atom) { return atom.ecp_core != 0; });
      });
  const auto effective_convergence = cuda_policy::resolve_hf_convergence_request(
      convergence_request, orbital_gradient_owner, options.energy_tolerance,
      options.density_tolerance);
  if (effective_convergence == cuda_policy::HfConvergenceRequest::Invalid) {
    fill_global_failure(outputs, GENERATIVEQC_STATUS_NOT_IMPLEMENTED);
    return outputs;
  }
  const bool orbital_gradient_convergence =
      effective_convergence == cuda_policy::HfConvergenceRequest::OrbitalGradient;
  // #990 currently owns an exact FP64 retained anchor. Resolve its accepted-iterate
  // policy before lowering so CPU/CUDA share activation and refresh semantics.
  // The CUDA Direct lower advertises density-weighted screening; mixed iterative
  // Fock remains mutually exclusive until the two numerical budgets are composed.
  const auto incremental_direct_jk_policy = resolve_incremental_direct_jk_policy(
      options, {requested_quartet_direct, true, requested_mixed_precision_fock});
  const bool requested_incremental_direct_jk = incremental_direct_jk_policy.active;
  const auto shared_rys_xy_capabilities =
      shared_rys_xy_request == cuda_policy::SharedRysXyRequest::WeightedZOn
          ? generated::enabled_shared_rys_weighted_z_fock_shell_class_mask()
          : generated::enabled_shared_rys_xy_fock_shell_class_mask();
  // Availability comes from the selected generated inventory. Profitability
  // uses runtime FP64 throughput and launch resources, never an SM whitelist.
  const auto requested_shared_rys_xy = cuda_policy::resolve_shared_rys_xy_policy(
      shared_rys_xy_request,
      {unrestricted, requested_mixed_precision_fock, requested_quartet_direct,
       requested_incremental_direct_jk, separate_fock_jk,
       (requested_primary_streaming_fock_mask & shared_rys_xy_capabilities) != 0U,
       requested_persistent_eri, options.export_physical_reference, shared_rys_xy_capabilities},
      direct_target);
  // A mixed item is promoted to exact FP64 by the target refinement before any
  // consumer runs, so the matrix it retains is target precision. The convergence
  // kernel keeps P_n paired with the F(P_n) that was just evaluated when an item
  // stops; no Fock matrix is ever reused across executions or geometries.
  //
  // Physical-reference export has an additional proof obligation: the final
  // physical-Fock eigenframe must reconstruct this same retained density and be
  // canonical. That independent check runs after final diagonalization below;
  // a rejected retained candidate advances to P_{n+1} and rebuilds normally.
  const bool requested_reuse_converged_fock = reuse_converged_fock_requested();
  // Direct consumers expand each compact logical tile into one-warp blocks;
  // validate the resulting fixed Graph grid before narrowing it to unsigned.
  if (total_shell_pairs > std::numeric_limits<unsigned>::max() ||
      (!requested_bounded_direct_streaming &&
       total_shell_quartets > std::numeric_limits<unsigned>::max()) ||
      host.psss_resident_tasks.size() > std::numeric_limits<unsigned>::max() ||
      (!requested_bounded_direct_streaming &&
       total_shell_quartet_tiles > detail::kDirectFixedTopologyTileLimit)) {
    fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    return outputs;
  }
  std::size_t force_coordinate_count = 0;
  std::size_t force_matrix_elements = 0;
  std::size_t direct_force_elements = 0;
  if (!generativeqc::runtime::checked_multiply(total_atoms, 3, force_coordinate_count) ||
      !generativeqc::runtime::checked_multiply(force_coordinate_count, matrix_size,
                                               force_matrix_elements) ||
      !generativeqc::runtime::checked_multiply(force_matrix_elements, pair_count,
                                               direct_force_elements)) {
    fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    return outputs;
  }
  const std::size_t diis_history = std::max<std::size_t>(1, options.diis_history);
  const bool requested_incremental_diis_gram =
      hf_incremental_diis_gram_requested(host.nbf, diis_history, unrestricted ? 2 : 1);
  const bool requested_ordered_diis_gram =
      requested_incremental_diis_gram && hf_ordered_diis_gram_requested();
  const bool requested_fp32_block_screening = direct_fp32_block_screening_requested();
  const bool requested_block_convergence = cuda_policy::resolve_rhf_block_convergence(
      block_convergence_request, unrestricted, requested_mixed_precision_fock,
      requested_incremental_direct_jk, requested_quartet_direct, options.export_physical_reference);
  if (diis_history > 64) {
    fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    return outputs;
  }
  if (!first_setup &&
      (plan.resources.device_id_ != device_id || !same_topology(plan.topology, host) ||
       !same_hf_bucket_options(plan.options, options) ||
       !compatible_hf_bucket_options(plan, host, options) || plan.unrestricted != unrestricted ||
       plan.bounded_direct_streaming != requested_bounded_direct_streaming ||
       plan.shared_rys_xy != requested_shared_rys_xy ||
       plan.fp32_block_screening != requested_fp32_block_screening ||
       plan.shell_class_profiling != shell_class_profiling ||
       plan.inactive_eigensolver_profiling != inactive_eigensolver_profiling ||
       plan.bounded_fock_class_timing != bounded_fock_class_timing ||
       plan.bounded_streaming_override != bounded_direct_streaming_override_requested() ||
       plan.fock_only_diagnostic != bounded_direct_fock_only_diagnostic ||
       plan.primary_streaming_fock_mask != requested_primary_streaming_fock_mask ||
       plan.graph_native_eigensolver_override != requested_graph_native_eigensolver_override ||
       plan.reuse_converged_fock != requested_reuse_converged_fock ||
       plan.block_convergence != requested_block_convergence ||
       plan.orbital_gradient_convergence != orbital_gradient_convergence ||
       plan.incremental_direct_jk != requested_incremental_direct_jk ||
       plan.incremental_diis_gram != requested_incremental_diis_gram ||
       plan.ordered_diis_gram != requested_ordered_diis_gram ||
       plan.diis_work_enabled != diis_work_requested() ||
       plan.one_electron_value_mapping != cuda_policy::one_electron_value_mapping_requested() ||
       plan.mixed_precision_fock != requested_mixed_precision_fock ||
       plan.mixed_precision_fock_threshold !=
           requested_mixed_precision_fock_threshold.value_or(0.0))) {
    fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    return outputs;
  }
  std::size_t generated_shell_task_capacity = first_setup ? 0 : plan.generated_shell_task_capacity;
  std::size_t resident_ppps_ket_task_capacity =
      first_setup ? 0 : plan.resident_ppps_ket_task_capacity;
  std::size_t fp32_shell_quartet_tile_capacity =
      first_setup ? 0 : plan.fp32_shell_quartet_tile_capacity;
  if (first_setup && requested_mixed_precision_fock) {
    for (std::size_t order = kMixedFockMinimumAngularOrder;
         order < detail::kDirectQuartetAngularOrderCount; ++order) {
      if (!generativeqc::runtime::checked_add(fp32_shell_quartet_tile_capacity,
                                              direct_task_layout.angular_order_tile_counts[order],
                                              fp32_shell_quartet_tile_capacity)) {
        fill_global_failure(outputs, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
        return outputs;
      }
    }
    if (fp32_shell_quartet_tile_capacity >
        static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
      fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
      return outputs;
    }
  }
  const std::size_t generic_order5_tile_capacity =
      requested_quartet_direct && !requested_bounded_direct_streaming
          ? (first_setup
                 ? direct_task_layout.angular_order_tile_counts[kGenericOrderFiveAngularOrder]
                 : plan.shell_quartet_tile_capacities[kGenericOrderFiveAngularOrder])
          : 0;
  std::size_t bounded_generated_task_capacity =
      first_setup ? 0 : plan.bounded_generated_task_capacity;
  if (first_setup && requested_bounded_direct_streaming) {
    if (!generativeqc::runtime::checked_multiply(total_shell_pairs,
                                                 kBoundedGeneratedTasksPerShellPair,
                                                 bounded_generated_task_capacity)) {
      fill_global_failure(outputs, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
      return outputs;
    }
    bounded_generated_task_capacity =
        std::min(bounded_generated_task_capacity,
                 cuda_policy::direct_jk_bounded_streaming_task_capacity_limit(
                     cuda_policy::resolve_hf_bounded_page_policy(
                         direct_target,
                         {nbf, batch_size,
                          static_cast<unsigned>(*std::max_element(host.shell_angular.begin(),
                                                                  host.shell_angular.end())),
                          options.max_iterations, unrestricted, options.export_physical_reference,
                          requested_mixed_precision_fock, requested_incremental_direct_jk}),
                     sizeof(GeneratedShellTask)));
  }
  if (requested_quartet_direct && first_setup && !requested_bounded_direct_streaming) {
    // The shared generated-task arena serves both exact Fock and force
    // consumers.  Their registries are intentionally not identical: for
    // example, `ssss` has a generated Fock consumer but remains on the
    // handwritten force path.  Build the capacity from their union so a
    // Fock-only class cannot leave its persistent kernel with a zero-sized
    // task arena.
    std::array<bool, detail::kDirectQuartetShellClassCount> generated_task_classes{};
    const auto include_generated_task_classes = [&](const generated::ShellKernelMetadata* kernels,
                                                    std::size_t kernel_count) {
      for (std::size_t kernel_index = 0; kernel_index < kernel_count; ++kernel_index) {
        const unsigned shell_class = kernels[kernel_index].shell_class;
        if (shell_class < generated_task_classes.size()) {
          generated_task_classes[shell_class] = true;
        }
      }
    };
    std::size_t force_kernel_count = 0;
    const generated::ShellKernelMetadata* force_kernels =
        generated::selected_shell_kernels(force_kernel_count);
    include_generated_task_classes(force_kernels, force_kernel_count);
    std::size_t fock_kernel_count = 0;
    const generated::ShellKernelMetadata* fock_kernels =
        generated::selected_fock_shell_kernels(fock_kernel_count);
    include_generated_task_classes(fock_kernels, fock_kernel_count);
    for (std::size_t shell_class = 0; shell_class < generated_task_classes.size(); ++shell_class) {
      if (!generated_task_classes[shell_class]) continue;
      if (!generativeqc::runtime::checked_add(
              generated_shell_task_capacity,
              direct_task_layout.shell_class_tile_counts[shell_class],
              generated_shell_task_capacity)) {
        fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
        return outputs;
      }
    }
    // Every active canonical ppps shell quartet occupies one tile at angular
    // order three, so this exact class count is the maximum resident ket
    // record count.  Reserve a reusable tail of the existing generated-task
    // arena only when the selected AOT bundle contains a ppps force consumer;
    // portable/stub builds then retain their original arena footprint.
    bool ppps_force_available = false;
    for (std::size_t kernel_index = 0; kernel_index < force_kernel_count; ++kernel_index) {
      if (force_kernels[kernel_index].shell_class == kPppsShellClass) {
        ppps_force_available = true;
        break;
      }
    }
    resident_ppps_ket_task_capacity =
        ppps_force_available ? direct_task_layout.shell_class_tile_counts[kPppsShellClass] : 0;
  }
  if (resident_ppps_ket_task_capacity > generated_shell_task_capacity ||
      resident_ppps_ket_task_capacity >
          static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
    fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    return outputs;
  }
  // Both allocations use the same complete arena formula. A capacity retry
  // occurs before uploads or graph capture, so no device pointer can outlive
  // the layout whose offsets it uses.
  const auto make_page_layout = [&](std::size_t page_capacity) {
    return make_layout(
        batch_size, nbf, direct_nbf, total_atoms, total_shells, total_shell_pairs,
        total_shell_pair_blocks, page_capacity, total_shell_pair_primitives,
        requested_quartet_direct ? host.psss_resident_tasks.size() : 0,
        requested_quartet_direct ? host.psss_resident_ket_pairs.size() : 0,
        total_shell_quartet_tiles, fp32_shell_quartet_tile_capacity, generated_shell_task_capacity,
        resident_ppps_ket_task_capacity, generic_order5_tile_capacity,
        host.primitive_exponents.size(), diis_history, options.max_iterations, host.spin_count,
        requested_persistent_eri, requested_transformed_direct, shell_class_profiling,
        inactive_eigensolver_profiling, bounded_fock_class_timing,
        requested_bounded_direct_streaming, requested_mixed_precision_fock,
        requested_incremental_direct_jk, plan.layout, requested_incremental_diis_gram,
        matrix_admission.requires_provider_context(),
        tensor::CudaStructuredProductBinding::basis_workspace_required(),
        requested_fp32_block_screening);
  };
  if (arena_quote &&
      (!first_setup || !requested_quartet_direct || options.export_physical_reference)) {
    fill_global_failure(outputs, GENERATIVEQC_STATUS_NOT_IMPLEMENTED);
    return outputs;
  }
  if (first_setup) {
    if (!make_page_layout(bounded_generated_task_capacity)) {
      plan.retry_without_persistent_eri = requested_persistent_eri;
      fill_global_failure(outputs, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
      return outputs;
    }
    plan.batch_size = batch_size;
    plan.nbf = nbf;
    plan.direct_nbf = direct_nbf;
    plan.total_atoms = total_atoms;
    plan.total_shells = total_shells;
    plan.total_shell_pairs = total_shell_pairs;
    plan.total_shell_quartets = total_shell_quartets;
    plan.total_shell_pair_blocks = total_shell_pair_blocks;
    plan.total_shell_pair_block_quartets = total_shell_pair_block_quartets;
    plan.total_shell_quartet_tiles = total_shell_quartet_tiles;
    plan.bounded_generated_task_capacity = bounded_generated_task_capacity;
    plan.bounded_generated_task_offsets =
        requested_bounded_direct_streaming
            ? make_bounded_generated_task_offsets(host, bounded_generated_task_capacity,
                                                  &plan.bounded_generated_task_upper_bounds)
            : std::array<std::uint32_t, detail::kDirectQuartetShellClassCount + 1>{};
    if (!requested_bounded_direct_streaming) {
      plan.bounded_generated_task_upper_bounds.fill(0U);
    }
    if (requested_bounded_direct_streaming) {
      plan.bounded_direct_shell_pair_order.resize(total_shell_pairs);
      std::iota(plan.bounded_direct_shell_pair_order.begin(),
                plan.bounded_direct_shell_pair_order.end(), 0U);
      if (!make_bounded_stream_shell_pair_order(host, plan.bounded_stream_shell_pair_order,
                                                plan.bounded_stream_pair_class_offsets)) {
        fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
        return outputs;
      }
    }
    if (arena_quote) {
      // Both fixed queues and bounded pages use this production arena layout.
      // The layout contains the chosen queue's descriptors, never an estimate
      // based on a different schedule or a dense AO quartet count.
      const auto device_bytes =
          runtime::add_capacity(plan.layout.bytes, sizeof(DirectTileValidationRecord));
      const auto host_bytes = runtime::add_capacity(host_batch_numeric_bytes(host),
                                                    hf_cuda_retained_host_numeric_bytes(plan));
      if (device_bytes == std::numeric_limits<std::size_t>::max() ||
          host_bytes == std::numeric_limits<std::size_t>::max()) {
        fill_global_failure(outputs, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
        return outputs;
      }
      *arena_quote = {device_bytes, host_bytes, bounded_generated_task_capacity,
                      matrix_admission.requires_provider_context()};
      fill_global_failure(outputs, GENERATIVEQC_STATUS_SUCCESS);
      return outputs;
    }
    plan.resident_psss_bra_primitive_pairs = 0;
    plan.one_electron_value_mapping = cuda_policy::one_electron_value_mapping_requested();
    const bool resident_psss_enabled = resident_psss_bra_requested();
    // The bounded direct force path has its own exact page consumer for psss.
    // Keep the resident-bra optimization on the fixed-queue path only until
    // its bounded scheduling and force accumulation are independently gated.
    plan.resident_psss_task_count =
        requested_quartet_direct && !requested_bounded_direct_streaming && resident_psss_enabled
            ? host.psss_resident_tasks.size()
            : 0;
    for (std::size_t pair = 0; pair < total_shell_pairs; ++pair) {
      const std::int32_t first_shell = host.shell_pair_first[pair];
      const std::int32_t second_shell = host.shell_pair_second[pair];
      if (host.shell_angular[first_shell] + host.shell_angular[second_shell] != 1U) {
        continue;
      }
      const std::size_t primitive_pairs = static_cast<std::size_t>(
          host.shell_pair_primitive_offsets[pair + 1] - host.shell_pair_primitive_offsets[pair]);
      plan.resident_psss_bra_primitive_pairs =
          std::max(plan.resident_psss_bra_primitive_pairs, primitive_pairs);
    }
    plan.generated_shell_task_capacity = generated_shell_task_capacity;
    plan.resident_ppps_ket_task_capacity = resident_ppps_ket_task_capacity;
    plan.shell_quartet_tile_capacities = direct_task_layout.angular_order_tile_counts;
    for (std::size_t order = 0; order < direct_task_layout.angular_order_tile_offsets.size();
         ++order) {
      plan.shell_quartet_tile_offsets[order] =
          static_cast<std::uint32_t>(direct_task_layout.angular_order_tile_offsets[order]);
    }
    plan.fp32_shell_quartet_tile_capacity = fp32_shell_quartet_tile_capacity;
    std::size_t fp32_tile_offset = 0;
    for (std::size_t order = 0; order < detail::kDirectQuartetAngularOrderCount; ++order) {
      plan.fp32_shell_quartet_tile_offsets[order] = static_cast<std::uint32_t>(fp32_tile_offset);
      if (requested_mixed_precision_fock && order >= kMixedFockMinimumAngularOrder) {
        fp32_tile_offset += direct_task_layout.angular_order_tile_counts[order];
      }
    }
    plan.fp32_shell_quartet_tile_offsets[detail::kDirectQuartetAngularOrderCount] =
        static_cast<std::uint32_t>(fp32_tile_offset);
    plan.primitive_count = host.primitive_exponents.size();
    plan.diis_history = diis_history;
    plan.incremental_diis_gram = requested_incremental_diis_gram;
    plan.ordered_diis_gram = requested_ordered_diis_gram;
    plan.diis_work_enabled = diis_work_requested();
    if (plan.diis_work_enabled) plan.diis_work_readback.resize(batch_size);
    plan.persistent_eri = requested_persistent_eri;
    plan.quartet_direct = requested_quartet_direct;
    plan.transformed_direct = requested_transformed_direct;
    plan.bounded_direct_streaming = requested_bounded_direct_streaming;
    plan.shared_rys_xy = requested_shared_rys_xy;
    plan.fp32_block_screening = requested_fp32_block_screening;
    plan.unrestricted = unrestricted;
    plan.shell_class_profiling = shell_class_profiling;
    plan.inactive_eigensolver_profiling = inactive_eigensolver_profiling;
    plan.bounded_fock_class_timing = bounded_fock_class_timing;
    plan.bounded_streaming_override = bounded_direct_streaming_override_requested();
    plan.separate_fock_jk = separate_fock_jk;
    plan.j_rys_fock_mask = j_rys_fock_mask;
    plan.k_rys_fock_mask = k_rys_fock_mask;
    plan.fock_only_diagnostic = bounded_direct_fock_only_diagnostic;
    plan.primary_streaming_fock_mask = requested_primary_streaming_fock_mask;
    plan.graph_native_eigensolver_override = requested_graph_native_eigensolver_override;
    plan.reuse_converged_fock = requested_reuse_converged_fock;
    plan.block_convergence = requested_block_convergence;
    plan.orbital_gradient_convergence = orbital_gradient_convergence;
    plan.mixed_precision_fock = requested_mixed_precision_fock;
    plan.incremental_direct_jk = requested_incremental_direct_jk;
    plan.mixed_precision_fock_threshold = requested_mixed_precision_fock_threshold.value_or(0.0);
    plan.mixed_precision_eligible_tile_count = mixed_precision_eligible_tile_count;
    plan.mixed_precision_system_census.assign(mixed_precision_system_census.size(), 0U);
    for (std::size_t system = 0; system < mixed_precision_system_census.size(); ++system) {
      if (mixed_precision_system_census[system] >
          static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
        return outputs;
      }
      plan.mixed_precision_system_census[system] =
          static_cast<std::uint32_t>(mixed_precision_system_census[system]);
    }
    plan.options = options;
    plan.topology = host;
    // Positions and warm guesses are dynamic execution inputs, not part of
    // the immutable fixed-topology cache identity.
    plan.topology.positions.clear();
    plan.topology.warm_mask.clear();
    plan.topology.warm_density.clear();
    plan.resources.device_id_ = device_id;
  }
  ArenaLayout& layout = plan.layout;
  CudaResources& resources = plan.resources;
  bool persistent_eri = plan.persistent_eri;
  const bool quartet_direct = plan.quartet_direct;
  const bool transformed_direct = plan.transformed_direct;
  if (transformed_direct != !host.ao_to_direct_transform.empty()) {
    fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
    return outputs;
  }
  const bool bounded_direct_streaming = plan.bounded_direct_streaming;
  const bool incremental_direct_jk = plan.incremental_direct_jk;
  // Incremental convergence requires fresh full-density energy closure below.
  // Retain that certified P_n/F(P_n) pair just as for ordinary direct HF; a
  // reconstructed delta Fock alone can never license publication.
  const bool reuse_converged_fock = plan.reuse_converged_fock;
  const bool mixed_precision_fock = plan.mixed_precision_fock;
  const double mixed_precision_fock_threshold = plan.mixed_precision_fock_threshold;
  if (first_setup) {
    plan.eigensolver_diagnostic = {};
    plan.eigensolver_diagnostic.matrix_dimension = nbf;
    plan.eigensolver_diagnostic.physical_system_count = batch_size;
    plan.eigensolver_diagnostic.solver_batch_count = spin_batch_size;
    // A forced graph-native selection is an explicit escape hatch for large
    // matrices where cuSOLVER XsyevBatched capture is known to be unusable.
    // Do not probe that provider first: the probe allocates and executes a
    // full-size eigensystem and can itself spend minutes in host-side setup.
    if (requested_graph_native_eigensolver_override) {
      plan.eigensolver_diagnostic.family = CudaEigensolverFamily::graph_native;
      plan.eigensolver_diagnostic.ordinary_family = CudaEigensolverFamily::graph_native;
      plan.eigensolver_diagnostic.selection_source =
          CudaEigensolverSelectionSource::benchmark_override;
    } else if (nbf <= static_cast<std::size_t>(kSmallEigensolverLimit)) {
      plan.eigensolver_diagnostic.ordinary_family = CudaEigensolverFamily::small_native;
      plan.eigensolver_diagnostic.family = CudaEigensolverFamily::small_native;
    } else if (nbf <= static_cast<std::size_t>(kBatchedEigensolverLimit)) {
      plan.eigensolver_diagnostic.ordinary_family = CudaEigensolverFamily::jacobi_batched;
      plan.eigensolver_diagnostic.family = CudaEigensolverFamily::jacobi_batched;
    } else if (options.export_physical_reference) {
      // The existing ordinary-stream Xsyevd path avoids an unbudgeted full
      // provider/capture probe. Query and bound its real workspaces below.
      plan.eigensolver_diagnostic.family = CudaEigensolverFamily::graph_native;
      plan.eigensolver_diagnostic.ordinary_family = CudaEigensolverFamily::xsyevd;
      plan.eigensolver_diagnostic.selection_source =
          CudaEigensolverSelectionSource::dimension_policy;
    } else {
      plan.eigensolver_diagnostic.xsyev_probe =
          probe_xsyev_batched_device_launch_graph(device_id, nbf, spin_batch_size);
      // A rejected capture intentionally leaves CUDA's per-thread last-error
      // slot set to cudaErrorStreamCaptureUnsupported (901) on CUDA 12.9.
      // The probe has already recorded that evidence; clear the sticky slot
      // before the real plan allocates, captures, and launches its fallback.
      // Otherwise the unrelated final cudaGetLastError() would report the
      // old probe rejection as a calculation failure.
      (void)cudaGetLastError();
      const XsyevBatchedDispatch dispatch =
          select_xsyev_batched_dispatch(plan.eigensolver_diagnostic.xsyev_probe);
      plan.eigensolver_diagnostic.family = dispatch.device_launch_graph_provider
                                               ? CudaEigensolverFamily::xsyev_batched
                                               : CudaEigensolverFamily::graph_native;
      if (dispatch.device_launch_graph_provider) {
        plan.eigensolver_diagnostic.ordinary_family = CudaEigensolverFamily::xsyev_batched;
      } else if (dispatch.ordinary_stream_provider) {
        // Match GPU4PySCF's robust large-matrix strategy when the generic
        // batched provider works on a stream but rejects Graph capture.
        plan.eigensolver_diagnostic.ordinary_family = CudaEigensolverFamily::xsyevd;
      } else {
        plan.eigensolver_diagnostic.ordinary_family = CudaEigensolverFamily::graph_native;
      }
      plan.eigensolver_diagnostic.selection_source =
          xsyev_probe_skip_diagnostic ? CudaEigensolverSelectionSource::benchmark_override
          : plan.eigensolver_diagnostic.xsyev_probe.graph_eligible
              ? CudaEigensolverSelectionSource::exact_probe
              : CudaEigensolverSelectionSource::exact_probe_fallback;
    }
  }
  const CudaEigensolverFamily graph_eigensolver_family = plan.eigensolver_diagnostic.family;
  const CudaEigensolverFamily ordinary_eigensolver_family =
      plan.eigensolver_diagnostic.ordinary_family;
  const bool use_jacobi = graph_eigensolver_family == CudaEigensolverFamily::jacobi_batched ||
                          ordinary_eigensolver_family == CudaEigensolverFamily::jacobi_batched;
  const bool provider_eigen_context =
      use_jacobi || ordinary_eigensolver_family == CudaEigensolverFamily::xsyev_batched ||
      ordinary_eigensolver_family == CudaEigensolverFamily::xsyevd;
  const auto retained_reference_peak = options.export_physical_reference && !first_setup
                                           ? hf_cuda_reference_reuse_capacity(plan, host)
                                           : 0;
  const bool geometry_changed = first_setup || plan.cached_positions != host.positions;
  ++plan.execution_generation;
  if (geometry_changed) ++plan.geometry_generation;
  const bool all_systems_warm = std::all_of(host.warm_mask.begin(), host.warm_mask.end(),
                                            [](std::uint8_t value) { return value != 0; });
  const bool any_system_warm = std::any_of(host.warm_mask.begin(), host.warm_mask.end(),
                                           [](std::uint8_t value) { return value != 0; });
  // Density residency and the previous-energy baseline are deliberately
  // independent. A fixed warm start can reuse its frozen energy seed after a
  // prior replay advanced the device density. Geometry remains part of a
  // resident-density hit because applying an external dm0 also renormalizes
  // its electron trace against the geometry-dependent overlap matrix.
  const bool device_resident_density_hit = all_systems_warm &&
                                           plan.resident_warm_positions == host.positions &&
                                           plan.resident_warm_density == host.warm_density;
  const bool resident_energy_baseline_hit = device_resident_density_hit &&
                                            plan.resident_warm_positions == host.positions &&
                                            plan.resident_previous_energy.size() == batch_size;
  const bool frozen_energy_baseline_hit = all_systems_warm && !plan.warm_start_updates_enabled &&
                                          plan.frozen_warm_density == host.warm_density &&
                                          plan.frozen_warm_positions == host.positions &&
                                          plan.frozen_previous_energy.size() == batch_size;
  const bool cached_energy_baseline_hit =
      frozen_energy_baseline_hit || resident_energy_baseline_hit;
  // A force-ready retained determinant needs provenance, not just a small
  // density step. Cold/core guesses are projected internally. A warm seed is
  // trusted only when its complete values, geometry and plan identity match a
  // previously published resident/frozen state. Arbitrary external dm0,
  // changed geometry and partial warm batches take the bounded fallback.
  const bool force_ready_seed_provenance = !any_system_warm || device_resident_density_hit;
  // Final determinant orbitals are tracked inside the already allocated
  // weighted-density scratch. The Graph shape depends only on this plan-stable
  // force/reuse capability, not on whether a particular warm seed has valid
  // provenance; unproven seeds still execute the copy but cannot publish it.
  const bool track_force_final_orbitals =
      options.compute_forces && !options.export_physical_reference && plan.reuse_converged_fock;
  // Copy the tiny seed vector locally before invalidating residency. Any
  // early CUDA or validation failure below may have partially changed the
  // device density; only a fully successful execution republishes it.
  std::vector<double> host_previous_energy_seed;
  if (frozen_energy_baseline_hit) {
    host_previous_energy_seed = plan.frozen_previous_energy;
  } else if (resident_energy_baseline_hit) {
    host_previous_energy_seed = plan.resident_previous_energy;
  }
  plan.resident_warm_positions.clear();
  plan.resident_warm_density.clear();
  plan.resident_previous_energy.clear();
  std::size_t reference_base_bytes = 0;
  const ReferenceProviders reference_providers{matrix_admission.requires_provider_context(),
                                               provider_eigen_context};
  const auto reference_provider_allowance = declared_reference_provider_allowance(
      options.reference_provider_initialization, options.reference_provider_initialization_intent,
      reference_providers);
  if (options.export_physical_reference) {
    reference_base_bytes = reference_detail::base_capacity(layout.bytes, host, matrix_elements,
                                                           reference_provider_allowance,
                                                           options.reference_memory_budget_bytes);
    reference_base_bytes = reference_detail::check_capacity(
        reference_base_bytes,
        tensor::CudaMatrixProductBinding::kPreparationHostBytes +
            tensor::CudaStructuredProductBinding::kPreparationHostBytes,
        options.reference_memory_budget_bytes);
    // The source frame must not inherit unordered Fock roundoff before the
    // correlated response starts. Charge the Cartesian (not public) plane.
    resources.reference_fock_correction_bytes_ =
        !unrestricted && quartet_direct && bounded_direct_streaming
            ? posthf::checked_mul(direct_spin_matrix_elements, sizeof(double))
            : 0;
    reference_base_bytes = reference_detail::check_capacity(
        reference_base_bytes, resources.reference_fock_correction_bytes_,
        options.reference_memory_budget_bytes);
    reference_base_bytes = reference_detail::check_capacity(
        reference_base_bytes, runtime::vector_bytes(plan.diis_work_readback),
        options.reference_memory_budget_bytes);
    resources.reference_peak_bytes_ = reference_base_bytes;
  }
  if (quartet_direct || options.export_physical_reference) {
    // The default 1 KiB stack is insufficient for high-order recurrences.
    // Through-d value/force paths are qualified at 16 KiB; preserve the larger
    // policy ceiling for f and unknown metadata. The limit reserves driver
    // memory, so charging the f ceiling to every basis can prevent DF forces
    // from allocating their explicitly budgeted workspace.
    const auto maximum_shell_angular =
        host.shell_angular.empty()
            ? 255U
            : *std::max_element(host.shell_angular.begin(), host.shell_angular.end());
    const auto required_stack =
        maximum_shell_angular <= 2
            ? std::min(direct_schedule.cuda_stack_limit_bytes, std::size_t{16} << 10)
            : direct_schedule.cuda_stack_limit_bytes;
    cuda_error = plan.stack_lease.acquire(required_stack);
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
  }
  if (first_setup && quartet_direct) {
    if (direct_target.multiprocessor_count == 0U ||
        direct_target.multiprocessor_count > std::numeric_limits<unsigned>::max() /
                                                 direct_schedule.persistent_quartet_warps_per_sm) {
      fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
      return outputs;
    }
    plan.persistent_quartet_warps_per_multiprocessor =
        direct_schedule.persistent_quartet_warps_per_sm;
    plan.persistent_quartet_worker_blocks =
        direct_target.multiprocessor_count * direct_schedule.persistent_quartet_warps_per_sm;
  }
  if (options.reference_provider_initialization_owner) {
    const auto family = !reference_providers.solver
                            ? std::optional<ProviderInitializationEigenFamily>{}
                        : use_jacobi ? ProviderInitializationEigenFamily::jacobi_batched
                        : ordinary_eigensolver_family == CudaEigensolverFamily::xsyevd
                            ? ProviderInitializationEigenFamily::xsyevd
                            : ProviderInitializationEigenFamily::xsyev_batched;
    auto& owner = *options.reference_provider_initialization_owner;
    owner.bind_current(reference_providers, family);
    resources.provider_initialization_ = owner.resolved();
    resources.provider_identity_pins_ = owner.pins();
  } else if (explicit_provider_initialization(options.reference_provider_initialization)) {
    const auto identity = runtime::observe_cuda_provider_identity(
        reference_providers.mask(), {reinterpret_cast<const void*>(&cudaRuntimeGetVersion),
                                     reinterpret_cast<const void*>(&cublasCreate),
                                     reinterpret_cast<const void*>(&cusolverDnCreate)});
    const auto family = !reference_providers.solver
                            ? std::optional<ProviderInitializationEigenFamily>{}
                        : use_jacobi ? ProviderInitializationEigenFamily::jacobi_batched
                        : ordinary_eigensolver_family == CudaEigensolverFamily::xsyevd
                            ? ProviderInitializationEigenFamily::xsyevd
                            : ProviderInitializationEigenFamily::xsyev_batched;
    const auto resolved =
        bind_reference_provider_initialization(options.reference_provider_initialization,
                                               reference_providers, family, device_id, identity);
    if (!first_setup && resources.provider_identity_pins_ != identity.library_pins)
      throw ProviderInitializationUnavailable("CUDA RHF provider loaded-object owner changed");
    resources.provider_initialization_ = resolved;
    resources.provider_identity_pins_ = identity.library_pins;
  }
  generativeqc_status matrix_status = GENERATIVEQC_STATUS_SUCCESS;
  cusolverStatus_t solver_error = CUSOLVER_STATUS_SUCCESS;
  if (first_setup) {
    std::unique_lock<std::mutex> allocation_lock(runtime::allocation_measurement_mutex);
    const bool can_shrink_page =
        requested_bounded_direct_streaming && !options.export_physical_reference;
    const auto page_fits_ledger = [&] {
      const auto available = runtime::device_resource_available(device_id);
      return available >= sizeof(DirectTileValidationRecord) &&
             layout.bytes <= available - sizeof(DirectTileValidationRecord);
    };
    cuda_error = cudaStreamCreateWithFlags(&resources.stream_, cudaStreamNonBlocking);
    if (cuda_error == cudaSuccess)
      cuda_error = can_shrink_page && !page_fits_ledger()
                       ? cudaErrorMemoryAllocation
                       : runtime::resource_cuda_malloc_async(&resources.arena_, layout.bytes,
                                                             resources.stream_);
    // Leave at least one slot per generated class, including legacy force
    // queues, unless the original small topology already used fewer slots.
    const auto minimum_page = std::min(bounded_generated_task_capacity,
                                       std::size_t{detail::kDirectQuartetShellClassCount});
    while (cuda_error == cudaErrorMemoryAllocation && resources.stream_ && !resources.arena_ &&
           can_shrink_page && bounded_generated_task_capacity > minimum_page) {
      // The task page is scratch; shrinking it neither drops candidates nor
      // changes the exported-reference layout contract. Halve on allocator
      // refusal so an unavailable physical page never causes a linear retry.
      // A failed allocation owns no storage. Only clear the expected OOM slot;
      // an unrelated asynchronous error must not be relabelled as capacity.
      const auto pending = cudaGetLastError();
      if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation) {
        fill_global_failure(outputs, cuda_status(pending));
        return outputs;
      }
      bounded_generated_task_capacity = std::max(minimum_page, bounded_generated_task_capacity / 2);
      if (!make_page_layout(bounded_generated_task_capacity) || !page_fits_ledger()) continue;
      cuda_error =
          runtime::resource_cuda_malloc_async(&resources.arena_, layout.bytes, resources.stream_);
      if (cuda_error == cudaSuccess) {
        plan.bounded_generated_task_capacity = bounded_generated_task_capacity;
        plan.bounded_generated_task_offsets = make_bounded_generated_task_offsets(
            host, bounded_generated_task_capacity, &plan.bounded_generated_task_upper_bounds);
      }
    }
    if (cuda_error != cudaSuccess) {
      if (requested_persistent_eri && cuda_error == cudaErrorMemoryAllocation) {
        const auto pending = cudaGetLastError();
        if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation) {
          fill_global_failure(outputs, cuda_status(pending));
          return outputs;
        }
        plan.retry_without_persistent_eri = true;
      }
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
    if (quartet_direct &&
        (cuda_error = runtime::resource_cuda_malloc_async(&resources.direct_tile_validation_,
                                                          sizeof(DirectTileValidationRecord),
                                                          resources.stream_)) != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
    runtime::sample_cuda_arena_capacity(layout.bytes);
    if (resources.reference_fock_correction_bytes_ &&
        (cuda_error = runtime::resource_cuda_malloc_async(
             &resources.reference_fock_correction_, resources.reference_fock_correction_bytes_,
             resources.stream_)) != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
    const auto provider_before =
        options.export_physical_reference ? reference_detail::free_bytes(resources.stream_) : 0;
    if (matrix_admission.requires_provider_context()) {
      matrix_status = blas_status(resources.prepare_matrix_context());
      if (matrix_status != GENERATIVEQC_STATUS_SUCCESS) {
        plan.retry_without_matrix_context = true;
        fill_global_failure(outputs, matrix_status);
        return outputs;
      }
    }
    if (provider_eigen_context) {
      solver_error = static_cast<cusolverStatus_t>(resources.eigen_handles_.create());
      if (solver_error != CUSOLVER_STATUS_SUCCESS ||
          (solver_error = static_cast<cusolverStatus_t>(resources.eigen_handles_.bind_stream(
               resources.stream_))) != CUSOLVER_STATUS_SUCCESS) {
        fill_global_failure(outputs, solver_status(solver_error));
        return outputs;
      }
      if (use_jacobi) {
        if ((solver_error = static_cast<cusolverStatus_t>(resources.eigen_handles_.configure_jacobi(
                 1.0e-13, 100, 1))) != CUSOLVER_STATUS_SUCCESS) {
          fill_global_failure(outputs, solver_status(solver_error));
          return outputs;
        }
      } else if ((solver_error = static_cast<cusolverStatus_t>(
                      resources.eigen_handles_.create_parameters())) != CUSOLVER_STATUS_SUCCESS) {
        fill_global_failure(outputs, solver_status(solver_error));
        return outputs;
      }
    }
    if (options.export_physical_reference) {
      resources.provider_retained_bytes_ = reference_detail::retained_bytes(
          resources.stream_, provider_before, reference_provider_allowance);
    }
  }

  auto atom_offsets = arena_pointer<std::int64_t>(resources.arena_, layout.atom_offsets);
  auto atom_systems = arena_pointer<std::int32_t>(resources.arena_, layout.atom_systems);
  auto atomic_numbers = arena_pointer<std::int32_t>(resources.arena_, layout.atomic_numbers);
  auto positions = arena_pointer<double>(resources.arena_, layout.positions);
  auto system_shell_offsets =
      arena_pointer<std::int64_t>(resources.arena_, layout.system_shell_offsets);
  auto shell_atoms = arena_pointer<std::int32_t>(resources.arena_, layout.shell_atoms);
  auto shell_angular = arena_pointer<std::uint8_t>(resources.arena_, layout.shell_angular);
  auto shell_ao_offsets = arena_pointer<std::int64_t>(resources.arena_, layout.shell_ao_offsets);
  auto shell_direct_ao_offsets =
      arena_pointer<std::int64_t>(resources.arena_, layout.shell_direct_ao_offsets);
  auto shell_primitive_offsets =
      arena_pointer<std::int64_t>(resources.arena_, layout.shell_primitive_offsets);
  auto system_shell_pair_offsets =
      arena_pointer<std::int64_t>(resources.arena_, layout.system_shell_pair_offsets);
  auto system_shell_quartet_offsets =
      arena_pointer<std::int64_t>(resources.arena_, layout.system_shell_quartet_offsets);
  auto system_shell_pair_block_offsets =
      arena_pointer<std::int64_t>(resources.arena_, layout.system_shell_pair_block_offsets);
  auto system_shell_pair_block_quartet_offsets =
      arena_pointer<std::int64_t>(resources.arena_, layout.system_shell_pair_block_quartet_offsets);
  auto shell_pair_systems =
      arena_pointer<std::int32_t>(resources.arena_, layout.shell_pair_systems);
  auto shell_pair_first = arena_pointer<std::int32_t>(resources.arena_, layout.shell_pair_first);
  auto shell_pair_second = arena_pointer<std::int32_t>(resources.arena_, layout.shell_pair_second);
  auto shell_pair_primitive_offsets =
      arena_pointer<std::int64_t>(resources.arena_, layout.shell_pair_primitive_offsets);
  auto shell_primitive_pairs =
      arena_pointer<PrimitivePairData>(resources.arena_, layout.shell_primitive_pairs);
  auto psss_resident_tasks =
      arena_pointer<PsssResidentTask>(resources.arena_, layout.psss_resident_tasks);
  auto psss_resident_ket_pairs =
      arena_pointer<std::uint32_t>(resources.arena_, layout.psss_resident_ket_pairs);
  auto ao_shells = arena_pointer<std::int32_t>(resources.arena_, layout.ao_shells);
  auto ao_term_counts = arena_pointer<std::uint8_t>(resources.arena_, layout.ao_term_counts);
  auto ao_term_angular = arena_pointer<std::uint8_t>(resources.arena_, layout.ao_term_angular);
  auto ao_term_coefficients = arena_pointer<double>(resources.arena_, layout.ao_term_coefficients);
  auto direct_ao_shells = arena_pointer<std::int32_t>(resources.arena_, layout.direct_ao_shells);
  auto direct_ao_angular = arena_pointer<std::uint8_t>(resources.arena_, layout.direct_ao_angular);
  auto direct_ao_coefficients =
      arena_pointer<double>(resources.arena_, layout.direct_ao_coefficients);
  auto ao_to_direct_transform =
      arena_pointer<double>(resources.arena_, layout.ao_to_direct_transform);
  auto primitive_exponents = arena_pointer<double>(resources.arena_, layout.primitive_exponents);
  auto primitive_coefficients =
      arena_pointer<double>(resources.arena_, layout.primitive_coefficients);
  auto occupied = arena_pointer<std::int32_t>(resources.arena_, layout.occupied);
  auto warm_mask = arena_pointer<std::uint8_t>(resources.arena_, layout.warm_mask);
  // Per-item admission gate consumed by the tile compaction and the target
  // refinement. It is only allocated when the plan may run the mixed route.
  std::uint32_t* mixed_precision_item_census =
      mixed_precision_fock
          ? arena_pointer<std::uint32_t>(resources.arena_, layout.mixed_item_census)
          : nullptr;
  auto warm_density = arena_pointer<double>(resources.arena_, layout.warm_density);
  auto warm_invalid = arena_pointer<std::uint8_t>(resources.arena_, layout.warm_invalid);
  auto overlap = arena_pointer<double>(resources.arena_, layout.overlap);
  auto hcore = arena_pointer<double>(resources.arena_, layout.hcore);
  auto eri = arena_pointer<double>(resources.arena_, layout.eri);
  auto schwarz_bounds = arena_pointer<double>(resources.arena_, layout.schwarz_bounds);
  auto direct_density = arena_pointer<double>(resources.arena_, layout.direct_density);
  auto direct_fock = arena_pointer<double>(resources.arena_, layout.direct_fock);
  auto direct_transform_temporary =
      arena_pointer<double>(resources.arena_, layout.direct_transform_temporary);
  auto shell_pair_bounds = arena_pointer<double>(resources.arena_, layout.shell_pair_bounds);
  auto shell_pair_density_bounds =
      arena_pointer<ShellPairDensityBounds>(resources.arena_, layout.shell_pair_density_bounds);
  auto bounded_direct_shell_pair_order =
      arena_pointer<std::uint32_t>(resources.arena_, layout.bounded_direct_shell_pair_order);
  auto bounded_stream_shell_pair_order =
      arena_pointer<std::uint32_t>(resources.arena_, layout.bounded_stream_shell_pair_order);
  auto bounded_stream_pair_class_offsets =
      arena_pointer<std::uint32_t>(resources.arena_, layout.bounded_stream_pair_class_offsets);
  auto bounded_stream_topology =
      arena_pointer<GeneratedShellPairStream>(resources.arena_, layout.bounded_stream_topology);
  auto bounded_direct_shell_pair_block_bounds =
      arena_pointer<double>(resources.arena_, layout.bounded_direct_shell_pair_block_bounds);
  auto bounded_direct_system_density_bounds =
      arena_pointer<double>(resources.arena_, layout.bounded_direct_system_density_bounds);
  auto bounded_direct_system_pair_density_bounds =
      arena_pointer<double>(resources.arena_, layout.bounded_direct_system_pair_density_bounds);
  auto bounded_direct_generated_overflow =
      arena_pointer<std::uint32_t>(resources.arena_, layout.bounded_direct_generated_overflow);
  auto bounded_direct_generated_tasks =
      arena_pointer<GeneratedShellTask>(resources.arena_, layout.bounded_direct_generated_tasks);
  auto bounded_direct_generated_task_counts =
      arena_pointer<std::uint32_t>(resources.arena_, layout.bounded_direct_generated_task_counts);
  auto bounded_direct_generated_task_offsets =
      arena_pointer<std::uint32_t>(resources.arena_, layout.bounded_direct_generated_task_offsets);
  auto bounded_direct_generated_retry_task_offsets = arena_pointer<std::uint32_t>(
      resources.arena_, layout.bounded_direct_generated_retry_task_offsets);
  auto bounded_direct_generated_task_heads =
      arena_pointer<std::uint32_t>(resources.arena_, layout.bounded_direct_generated_task_heads);
  auto bounded_direct_generated_retry_mask =
      arena_pointer<std::uint32_t>(resources.arena_, layout.bounded_direct_generated_retry_mask);
  auto bounded_direct_generated_retry_any =
      arena_pointer<std::uint32_t>(resources.arena_, layout.bounded_direct_generated_retry_any);
  auto bounded_force_signature_counts =
      arena_pointer<std::uint32_t>(resources.arena_, layout.bounded_force_signature_counts);
  auto bounded_force_signature_offsets =
      arena_pointer<std::uint32_t>(resources.arena_, layout.bounded_force_signature_offsets);
  auto bounded_force_signature_block_offsets =
      arena_pointer<std::uint32_t>(resources.arena_, layout.bounded_force_signature_block_offsets);
  std::uint64_t* bounded_fock_class_timer_starts =
      bounded_fock_class_timing
          ? arena_pointer<std::uint64_t>(resources.arena_, layout.bounded_fock_class_timer_starts)
          : nullptr;
  std::uint64_t* bounded_fock_class_timer_elapsed =
      bounded_fock_class_timing
          ? arena_pointer<std::uint64_t>(resources.arena_, layout.bounded_fock_class_timer_elapsed)
          : nullptr;
  std::uint32_t* bounded_fock_class_timer_launches =
      bounded_fock_class_timing
          ? arena_pointer<std::uint32_t>(resources.arena_, layout.bounded_fock_class_timer_launches)
          : nullptr;
  unsigned long long* bounded_fock_fp64_work_counts =
      bounded_fock_class_timing ? arena_pointer<unsigned long long>(
                                      resources.arena_, layout.bounded_fock_fp64_work_counts)
                                : nullptr;
  unsigned long long* bounded_fock_fp32_work_counts =
      bounded_fock_class_timing ? arena_pointer<unsigned long long>(
                                      resources.arena_, layout.bounded_fock_fp32_work_counts)
                                : nullptr;
  auto active_shell_quartet_tile_offsets =
      arena_pointer<std::uint32_t>(resources.arena_, layout.active_shell_quartet_tile_offsets);
  auto active_shell_quartet_tile_counts =
      arena_pointer<std::uint32_t>(resources.arena_, layout.active_shell_quartet_tile_counts);
  auto active_shell_quartet_tiles =
      arena_pointer<ActiveShellQuartetTile>(resources.arena_, layout.active_shell_quartet_tiles);
  std::uint32_t* fp32_shell_quartet_tile_offsets =
      mixed_precision_fock
          ? arena_pointer<std::uint32_t>(resources.arena_, layout.fp32_shell_quartet_tile_offsets)
          : nullptr;
  std::uint32_t* fp32_shell_quartet_tile_counts =
      mixed_precision_fock
          ? arena_pointer<std::uint32_t>(resources.arena_, layout.fp32_shell_quartet_tile_counts)
          : nullptr;
  ActiveShellQuartetTile* fp32_shell_quartet_tiles =
      mixed_precision_fock
          ? arena_pointer<ActiveShellQuartetTile>(resources.arena_, layout.fp32_shell_quartet_tiles)
          : nullptr;
  auto shell_class_profile =
      arena_pointer<DeviceShellClassProfileEntry>(resources.arena_, layout.shell_class_profile);
  auto persistent_fock_task_heads =
      arena_pointer<std::uint32_t>(resources.arena_, layout.persistent_fock_task_heads);
  std::uint32_t* fp32_persistent_fock_task_heads =
      mixed_precision_fock
          ? arena_pointer<std::uint32_t>(resources.arena_, layout.fp32_persistent_fock_task_heads)
          : nullptr;
  auto persistent_force_task_heads =
      arena_pointer<std::uint32_t>(resources.arena_, layout.persistent_force_task_heads);
  auto generated_shell_tasks =
      arena_pointer<GeneratedShellTask>(resources.arena_, layout.generated_shell_tasks);
  auto generated_shell_classes =
      arena_pointer<std::uint8_t>(resources.arena_, layout.generated_shell_classes);
  auto generated_shell_task_offsets =
      arena_pointer<std::uint32_t>(resources.arena_, layout.generated_shell_task_offsets);
  auto generated_shell_task_counts =
      arena_pointer<std::uint32_t>(resources.arena_, layout.generated_shell_task_counts);
  auto generated_shell_task_write_counts =
      arena_pointer<std::uint32_t>(resources.arena_, layout.generated_shell_task_write_counts);
  auto generated_shell_task_heads =
      arena_pointer<std::uint32_t>(resources.arena_, layout.generated_shell_task_heads);
  auto generated_low_order_signature_counts =
      arena_pointer<std::uint32_t>(resources.arena_, layout.generated_low_order_signature_counts);
  auto generated_low_order_signature_offsets =
      arena_pointer<std::uint32_t>(resources.arena_, layout.generated_low_order_signature_offsets);
  auto generated_ppps_resident_tasks = arena_pointer<GeneratedPppsResidentTask>(
      resources.arena_, layout.generated_ppps_resident_tasks);
  // Final force preparation is ordered after the last Fock consumer on the
  // same stream.  Reuse the ppps-sized tail of the ordinary generated-task
  // arena for resident ket records, then let ordinary force preparation
  // overwrite it only after the resident launch completes.  This avoids a
  // multi-gigabyte duplicate queue at the 384-AO endpoint.
  GeneratedShellTask* generated_ppps_resident_ket_tasks = nullptr;
  if (resident_ppps_ket_task_capacity != 0) {
    generated_ppps_resident_ket_tasks =
        generated_shell_tasks + (generated_shell_task_capacity - resident_ppps_ket_task_capacity);
  }
  auto generated_ppps_resident_bra_counts =
      arena_pointer<std::uint32_t>(resources.arena_, layout.generated_ppps_resident_bra_counts);
  auto generated_ppps_resident_bra_offsets =
      arena_pointer<std::uint32_t>(resources.arena_, layout.generated_ppps_resident_bra_offsets);
  auto generated_ppps_resident_bra_write_counts = arena_pointer<std::uint32_t>(
      resources.arena_, layout.generated_ppps_resident_bra_write_counts);
  auto generated_ppps_resident_signature_counts = arena_pointer<std::uint32_t>(
      resources.arena_, layout.generated_ppps_resident_signature_counts);
  auto generated_ppps_resident_signature_offsets = arena_pointer<std::uint32_t>(
      resources.arena_, layout.generated_ppps_resident_signature_offsets);
  // A zero-sized arena slice still has an offset, so do not turn it into a
  // writable pointer when profiling did not allocate per-task signatures.
  std::uint32_t* generated_ppps_resident_signatures =
      shell_class_profiling ? arena_pointer<std::uint32_t>(
                                  resources.arena_, layout.generated_ppps_resident_signatures)
                            : nullptr;
  auto generated_fock_shell_class_mask =
      arena_pointer<std::uint64_t>(resources.arena_, layout.generated_fock_shell_class_mask);
  std::uint64_t* generated_mixed_fock_shell_class_mask =
      mixed_precision_fock ? arena_pointer<std::uint64_t>(
                                 resources.arena_, layout.generated_mixed_fock_shell_class_mask)
                           : nullptr;
  auto generic_order5_tiles =
      arena_pointer<ActiveShellQuartetTile>(resources.arena_, layout.generic_order5_tiles);
  auto generic_order5_tile_count =
      arena_pointer<std::uint32_t>(resources.arena_, layout.generic_order5_tile_count);
  auto ao_pair_first = arena_pointer<std::int32_t>(resources.arena_, layout.ao_pair_first);
  auto ao_pair_second = arena_pointer<std::int32_t>(resources.arena_, layout.ao_pair_second);
  auto nuclear_repulsion = arena_pointer<double>(resources.arena_, layout.nuclear_repulsion);
  auto orthogonalizer = arena_pointer<double>(resources.arena_, layout.orthogonalizer);
  auto temporary = arena_pointer<double>(resources.arena_, layout.temporary);
  auto masked_matrix_output =
      matrix_admission.requires_provider_context()
          ? arena_pointer<double>(resources.arena_, layout.masked_matrix_output)
          : nullptr;
  auto eigensystem = arena_pointer<double>(resources.arena_, layout.eigensystem);
  auto coefficients = arena_pointer<double>(resources.arena_, layout.coefficients);
  auto eigenvalues = arena_pointer<double>(resources.arena_, layout.eigenvalues);
  auto density = arena_pointer<double>(resources.arena_, layout.density);
  auto next_density = arena_pointer<double>(resources.arena_, layout.next_density);
  auto fock = arena_pointer<double>(resources.arena_, layout.fock);
  double* incremental_anchor_density =
      incremental_direct_jk
          ? arena_pointer<double>(resources.arena_, layout.incremental_anchor_density)
          : nullptr;
  double* incremental_anchor_fock =
      incremental_direct_jk
          ? arena_pointer<double>(resources.arena_, layout.incremental_anchor_fock)
          : nullptr;
  std::uint32_t* incremental_delta_updates =
      incremental_direct_jk
          ? arena_pointer<std::uint32_t>(resources.arena_, layout.incremental_delta_updates)
          : nullptr;
  std::uint8_t* incremental_full_build =
      incremental_direct_jk
          ? arena_pointer<std::uint8_t>(resources.arena_, layout.incremental_full_build)
          : nullptr;
  unsigned long long* incremental_full_build_count =
      incremental_direct_jk
          ? arena_pointer<unsigned long long>(resources.arena_, layout.incremental_full_build_count)
          : nullptr;
  unsigned long long* incremental_delta_build_count =
      incremental_direct_jk ? arena_pointer<unsigned long long>(
                                  resources.arena_, layout.incremental_delta_build_count)
                            : nullptr;
  double* incremental_max_abs_delta_density =
      incremental_direct_jk
          ? arena_pointer<double>(resources.arena_, layout.incremental_max_abs_delta_density)
          : nullptr;
  unsigned long long* incremental_full_admitted_shell_quartets =
      incremental_direct_jk ? arena_pointer<unsigned long long>(
                                  resources.arena_, layout.incremental_full_admitted_shell_quartets)
                            : nullptr;
  unsigned long long* incremental_delta_admitted_shell_quartets =
      incremental_direct_jk
          ? arena_pointer<unsigned long long>(resources.arena_,
                                              layout.incremental_delta_admitted_shell_quartets)
          : nullptr;
  unsigned long long* incremental_full_admitted_quartet_tiles =
      incremental_direct_jk ? arena_pointer<unsigned long long>(
                                  resources.arena_, layout.incremental_full_admitted_quartet_tiles)
                            : nullptr;
  unsigned long long* incremental_delta_admitted_quartet_tiles =
      incremental_direct_jk ? arena_pointer<unsigned long long>(
                                  resources.arena_, layout.incremental_delta_admitted_quartet_tiles)
                            : nullptr;
  auto residual = arena_pointer<double>(resources.arena_, layout.residual);
  auto weighted_density = arena_pointer<double>(resources.arena_, layout.weighted_density);
  auto total_density = arena_pointer<double>(resources.arena_, layout.total_density);
  auto total_weighted_density =
      arena_pointer<double>(resources.arena_, layout.total_weighted_density);
  auto fock_history = arena_pointer<double>(resources.arena_, layout.fock_history);
  auto residual_history = arena_pointer<double>(resources.arena_, layout.residual_history);
  auto diis_linear_system = arena_pointer<double>(resources.arena_, layout.diis_linear_system);
  auto diis_raw_gram = plan.incremental_diis_gram
                           ? arena_pointer<double>(resources.arena_, layout.diis_raw_gram)
                           : nullptr;
  auto diis_work = plan.diis_work_enabled
                       ? arena_pointer<tensor::RingGramWork>(resources.arena_, layout.diis_work)
                       : nullptr;
  auto diis_coefficients = arena_pointer<double>(resources.arena_, layout.diis_coefficients);
  auto diis_count = arena_pointer<std::uint32_t>(resources.arena_, layout.diis_count);
  auto diis_head = arena_pointer<std::uint32_t>(resources.arena_, layout.diis_head);
  auto energy = arena_pointer<double>(resources.arena_, layout.energy);
  auto previous_energy = arena_pointer<double>(resources.arena_, layout.previous_energy);
  auto energy_change = arena_pointer<double>(resources.arena_, layout.energy_change);
  auto density_rms = arena_pointer<double>(resources.arena_, layout.density_rms);
  auto forces = arena_pointer<double>(resources.arena_, layout.forces);
  auto gradient_precision_work =
      arena_pointer<unsigned long long>(resources.arena_, layout.gradient_precision_work);
  auto active = arena_pointer<std::uint8_t>(resources.arena_, layout.active);
  auto converged = arena_pointer<std::uint8_t>(resources.arena_, layout.converged);
  auto failed = arena_pointer<std::uint8_t>(resources.arena_, layout.failed);
  auto final_fock_reuse_mask =
      arena_pointer<std::uint8_t>(resources.arena_, layout.final_fock_reuse_mask);
  auto executed_fock_builds =
      arena_pointer<std::uint64_t>(resources.arena_, layout.executed_fock_builds);
  auto final_fock_rebuild_count =
      arena_pointer<std::uint32_t>(resources.arena_, layout.final_fock_rebuild_count);
  auto spin_active = arena_pointer<std::uint8_t>(resources.arena_, layout.spin_active);
  auto iterations = arena_pointer<std::uint32_t>(resources.arena_, layout.iterations);
  auto solver_info = arena_pointer<int>(resources.arena_, layout.solver_info);
  std::uint32_t* inactive_eigensolver_profile_count =
      inactive_eigensolver_profiling
          ? arena_pointer<std::uint32_t>(resources.arena_,
                                         layout.inactive_eigensolver_profile_count)
          : nullptr;
  DeviceInactiveEigensolverProfileEntry* inactive_eigensolver_profile =
      inactive_eigensolver_profiling ? arena_pointer<DeviceInactiveEigensolverProfileEntry>(
                                           resources.arena_, layout.inactive_eigensolver_profile)
                                     : nullptr;
  auto bounded_direct_cursor =
      arena_pointer<unsigned long long>(resources.arena_, layout.bounded_direct_cursor);

  std::vector<std::int32_t> host_pair_first;
  std::vector<std::int32_t> host_pair_second;
  if (first_setup) {
    host_pair_first.reserve(pair_count);
    host_pair_second.reserve(pair_count);
    // Canonical lower-triangle order is stable for the lifetime of a topology
    // plan. Upload it once so one-electron and direct-J/K consumers reuse the
    // same device metadata without rebuilding or decoding pair indices.
    for (std::size_t first = 0; first < nbf; ++first) {
      for (std::size_t second = 0; second <= first; ++second) {
        host_pair_first.push_back(static_cast<std::int32_t>(first));
        host_pair_second.push_back(static_cast<std::int32_t>(second));
      }
    }
  }

  const std::size_t shell_quartet_offset_bytes =
      quartet_direct && !bounded_direct_streaming
          ? plan.shell_quartet_tile_offsets.size() * sizeof(std::uint32_t)
          : 0;
  const std::size_t fp32_shell_quartet_offset_bytes =
      mixed_precision_fock ? plan.fp32_shell_quartet_tile_offsets.size() * sizeof(std::uint32_t)
                           : 0;
  const GeneratedShellPairStream host_bounded_stream_topology{
      static_cast<std::int32_t>(batch_size),
      static_cast<std::uint32_t>(direct_nbf),
      system_shell_offsets,
      system_shell_pair_offsets,
      shell_atoms,
      shell_angular,
      shell_direct_ao_offsets,
      shell_primitive_offsets,
      shell_pair_systems,
      shell_pair_first,
      shell_pair_second,
      bounded_stream_shell_pair_order,
      bounded_stream_pair_class_offsets,
      shell_pair_bounds,
      reinterpret_cast<const detail::GeneratedShellPairDensityBounds*>(shell_pair_density_bounds),
      bounded_direct_system_density_bounds,
      bounded_direct_system_pair_density_bounds,
      bounded_direct_generated_overflow,
      active};
  // All three views are immutable during replay. K already includes HF's
  // restricted/unrestricted factor at scatter, so both passes accumulate into
  // the existing direct Fock scratch without another matrix or scale kernel.
  auto host_bounded_j_stream = host_bounded_stream_topology;
  host_bounded_j_stream.fock_consumer = detail::GeneratedFockConsumer::Coulomb;
  auto host_bounded_k_stream = host_bounded_stream_topology;
  host_bounded_k_stream.fock_consumer = detail::GeneratedFockConsumer::HartreeFockExchange;
  const std::array<GeneratedShellPairStream, 3> host_bounded_streams{
      host_bounded_stream_topology, host_bounded_j_stream, host_bounded_k_stream};
  // Declare the borrowed field at its producer-owned upload site. Input seeds
  // are not identified with similarly named downloaded results or by addresses.
  struct InputUpload {
    SourcePayload payload;
    const void* host;
    void* device;
    std::size_t bytes;
  };
  const InputUpload static_uploads[] = {
      {SourcePayload::input_atom_offsets, host.atom_offsets.data(), atom_offsets,
       host.atom_offsets.size() * sizeof(std::int64_t)},
      {SourcePayload::input_atom_systems, host.atom_systems.data(), atom_systems,
       host.atom_systems.size() * sizeof(std::int32_t)},
      {SourcePayload::input_atomic_numbers, host.atomic_numbers.data(), atomic_numbers,
       host.atomic_numbers.size() * sizeof(std::int32_t)},
      {SourcePayload::input_system_shell_offsets, host.system_shell_offsets.data(),
       system_shell_offsets, host.system_shell_offsets.size() * sizeof(std::int64_t)},
      {SourcePayload::input_shell_atoms, host.shell_atoms.data(), shell_atoms,
       host.shell_atoms.size() * sizeof(std::int32_t)},
      {SourcePayload::input_shell_angular, host.shell_angular.data(), shell_angular,
       host.shell_angular.size() * sizeof(std::uint8_t)},
      {SourcePayload::input_shell_ao_offsets, host.shell_ao_offsets.data(), shell_ao_offsets,
       host.shell_ao_offsets.size() * sizeof(std::int64_t)},
      {SourcePayload::input_shell_direct_ao_offsets, host.shell_direct_ao_offsets.data(),
       shell_direct_ao_offsets, host.shell_direct_ao_offsets.size() * sizeof(std::int64_t)},
      {SourcePayload::input_shell_primitive_offsets, host.shell_primitive_offsets.data(),
       shell_primitive_offsets, host.shell_primitive_offsets.size() * sizeof(std::int64_t)},
      {SourcePayload::input_system_shell_pair_offsets, host.system_shell_pair_offsets.data(),
       system_shell_pair_offsets, host.system_shell_pair_offsets.size() * sizeof(std::int64_t)},
      {SourcePayload::input_system_shell_quartet_offsets, host.system_shell_quartet_offsets.data(),
       system_shell_quartet_offsets,
       host.system_shell_quartet_offsets.size() * sizeof(std::int64_t)},
      {SourcePayload::input_system_shell_pair_block_offsets,
       host.system_shell_pair_block_offsets.data(), system_shell_pair_block_offsets,
       host.system_shell_pair_block_offsets.size() * sizeof(std::int64_t)},
      {SourcePayload::input_system_shell_pair_block_quartet_offsets,
       host.system_shell_pair_block_quartet_offsets.data(), system_shell_pair_block_quartet_offsets,
       host.system_shell_pair_block_quartet_offsets.size() * sizeof(std::int64_t)},
      {SourcePayload::input_shell_pair_systems, host.shell_pair_systems.data(), shell_pair_systems,
       host.shell_pair_systems.size() * sizeof(std::int32_t)},
      {SourcePayload::input_shell_pair_first, host.shell_pair_first.data(), shell_pair_first,
       host.shell_pair_first.size() * sizeof(std::int32_t)},
      {SourcePayload::input_shell_pair_second, host.shell_pair_second.data(), shell_pair_second,
       host.shell_pair_second.size() * sizeof(std::int32_t)},
      {SourcePayload::input_shell_pair_primitive_offsets, host.shell_pair_primitive_offsets.data(),
       shell_pair_primitive_offsets,
       quartet_direct ? host.shell_pair_primitive_offsets.size() * sizeof(std::int64_t) : 0},
      {SourcePayload::input_psss_resident_tasks, host.psss_resident_tasks.data(),
       psss_resident_tasks,
       quartet_direct && !bounded_direct_streaming
           ? host.psss_resident_tasks.size() * sizeof(PsssResidentTask)
           : 0},
      {SourcePayload::input_psss_resident_ket_pairs, host.psss_resident_ket_pairs.data(),
       psss_resident_ket_pairs,
       quartet_direct && !bounded_direct_streaming
           ? host.psss_resident_ket_pairs.size() * sizeof(std::uint32_t)
           : 0},
      {SourcePayload::input_ao_shells, host.ao_shells.data(), ao_shells,
       host.ao_shells.size() * sizeof(std::int32_t)},
      {SourcePayload::input_ao_term_counts, host.ao_term_counts.data(), ao_term_counts,
       host.ao_term_counts.size() * sizeof(std::uint8_t)},
      {SourcePayload::input_ao_term_angular, host.ao_term_angular.data(), ao_term_angular,
       host.ao_term_angular.size() * sizeof(std::uint8_t)},
      {SourcePayload::input_ao_term_coefficients, host.ao_term_coefficients.data(),
       ao_term_coefficients, host.ao_term_coefficients.size() * sizeof(double)},
      {SourcePayload::input_direct_ao_shells, host.direct_ao_shells.data(), direct_ao_shells,
       host.direct_ao_shells.size() * sizeof(std::int32_t)},
      {SourcePayload::input_direct_ao_angular, host.direct_ao_angular.data(), direct_ao_angular,
       host.direct_ao_angular.size() * sizeof(std::uint8_t)},
      {SourcePayload::input_direct_ao_coefficients, host.direct_ao_coefficients.data(),
       direct_ao_coefficients, host.direct_ao_coefficients.size() * sizeof(double)},
      {SourcePayload::input_ao_to_direct_transform, host.ao_to_direct_transform.data(),
       ao_to_direct_transform, host.ao_to_direct_transform.size() * sizeof(double)},
      {SourcePayload::input_primitive_exponents, host.primitive_exponents.data(),
       primitive_exponents, host.primitive_exponents.size() * sizeof(double)},
      {SourcePayload::input_primitive_coefficients, host.primitive_coefficients.data(),
       primitive_coefficients, host.primitive_coefficients.size() * sizeof(double)},
      {SourcePayload::input_occupied, host.occupied.data(), occupied,
       host.occupied.size() * sizeof(std::int32_t)},
      {SourcePayload::input_shell_quartet_tile_offsets, plan.shell_quartet_tile_offsets.data(),
       active_shell_quartet_tile_offsets, shell_quartet_offset_bytes},
      {SourcePayload::input_fp32_shell_quartet_tile_offsets,
       plan.fp32_shell_quartet_tile_offsets.data(), fp32_shell_quartet_tile_offsets,
       fp32_shell_quartet_offset_bytes},
      {SourcePayload::input_bounded_generated_task_offsets,
       plan.bounded_generated_task_offsets.data(), bounded_direct_generated_task_offsets,
       bounded_direct_streaming ? plan.bounded_generated_task_offsets.size() * sizeof(std::uint32_t)
                                : 0},
      {SourcePayload::input_bounded_direct_shell_pair_order,
       plan.bounded_direct_shell_pair_order.data(), bounded_direct_shell_pair_order,
       bounded_direct_streaming
           ? plan.bounded_direct_shell_pair_order.size() * sizeof(std::uint32_t)
           : 0},
      {SourcePayload::input_bounded_stream_shell_pair_order,
       plan.bounded_stream_shell_pair_order.data(), bounded_stream_shell_pair_order,
       bounded_direct_streaming
           ? plan.bounded_stream_shell_pair_order.size() * sizeof(std::uint32_t)
           : 0},
      {SourcePayload::input_bounded_stream_pair_class_offsets,
       plan.bounded_stream_pair_class_offsets.data(), bounded_stream_pair_class_offsets,
       bounded_direct_streaming
           ? plan.bounded_stream_pair_class_offsets.size() * sizeof(std::uint32_t)
           : 0},
      {SourcePayload::input_bounded_stream_topology, host_bounded_streams.data(),
       bounded_stream_topology, bounded_direct_streaming ? sizeof(host_bounded_streams) : 0},
      {SourcePayload::input_ao_pair_first, host_pair_first.data(), ao_pair_first,
       host_pair_first.size() * sizeof(std::int32_t)},
      {SourcePayload::input_ao_pair_second, host_pair_second.data(), ao_pair_second,
       host_pair_second.size() * sizeof(std::int32_t)},
  };
  // Registry selections may include f-shell kernels for a batch containing
  // only s/p/d shells.  Intersect with the topology before deciding whether
  // the streaming set is complete; otherwise an impossible class forces an
  // O(N_shell^4) generic bounded scan.
  const std::uint64_t host_present_shell_class_mask =
      quartet_direct ? present_direct_shell_class_mask(host) : 0U;
  const std::uint64_t host_generated_fock_shell_class_mask =
      (generated::enabled_fock_shell_class_mask() & host_present_shell_class_mask) &
      (bounded_direct_streaming ? std::numeric_limits<std::uint64_t>::max()
                                : ~kFixedTopologyGeneratedFockExclusionMask);
  const std::uint64_t host_generated_mixed_fock_shell_class_mask =
      mixed_precision_fock
          ? generated::enabled_mixed_fock_shell_class_mask() &
                host_generated_fock_shell_class_mask & host_present_shell_class_mask
          : 0U;
  const std::uint64_t host_generated_streaming_fock_shell_class_mask =
      host_generated_fock_shell_class_mask & kGeneratedStreamingFockShellClassMask;
  const std::uint64_t host_native_streaming_fock_shell_class_mask =
      host_generated_fock_shell_class_mask & kNativeStreamingFockShellClassMask;
  const bool independent_streaming_fock =
      bounded_direct_streaming && plan.separate_fock_jk && !mixed_precision_fock &&
      (host_generated_streaming_fock_shell_class_mask |
       host_native_streaming_fock_shell_class_mask) == host_present_shell_class_mask;
  // Keep the scheduling A/B orthogonal to mixed-precision arithmetic.  A
  // primary-streaming diagnostic is active only for strict FP64 execution;
  // mixed execution retains its separately qualified routing.
  // A complete independent J/K owner must own primary work: otherwise fused
  // incumbent pages consume every class and the selected Rys kernels only see
  // an empty overflow tail. Explicit diagnostic masks still override routing.
  const std::uint64_t host_primary_streaming_fock_shell_class_mask =
      !mixed_precision_fock
          ? (independent_streaming_fock && !primary_streaming_fock_override.has_value()
                 ? host_generated_streaming_fock_shell_class_mask
                 : requested_primary_streaming_fock_mask &
                       host_generated_streaming_fock_shell_class_mask)
          : 0U;
  const std::uint64_t host_uncovered_fock_shell_class_mask =
      host_present_shell_class_mask & ~host_generated_fock_shell_class_mask;
  // Per-item admission: each item divides the certified batch budget with its
  // own mixed-capable census and only enters the mixed route from a validated
  // warm state, because the reserved error bounds the perturbation of a known
  // state rather than of a cold guess. A refused item keeps a zero census, so
  // its tiles stay in the FP64 lists while its neighbors may still use mixed.
  // An explicit diagnostic cutoff stays item agnostic.
  std::vector<std::uint32_t> host_mixed_item_census(batch_size, 0U);
  std::vector<double> host_mixed_item_threshold(batch_size, 0.0);
  if (mixed_precision_fock) {
    for (std::size_t system = 0; system < batch_size; ++system) {
      const MixedPrecisionItemPolicy item = resolve_mixed_precision_item(
          requested_precision_policy, host.warm_mask[system] != 0,
          mixed_precision_system_census[system], options.screening_tolerance);
      if (!item.admitted) continue;
      host_mixed_item_census[system] = item.census;
      host_mixed_item_threshold[system] = item.threshold;
    }
  }
  const InputUpload dynamic_uploads[] = {
      {SourcePayload::input_mixed_precision_item_census, host_mixed_item_census.data(),
       mixed_precision_item_census,
       mixed_precision_fock ? host_mixed_item_census.size() * sizeof(std::uint32_t) : 0},
      {SourcePayload::input_warm_mask, host.warm_mask.data(), warm_mask,
       device_resident_density_hit ? 0 : host.warm_mask.size() * sizeof(std::uint8_t)},
      {SourcePayload::input_warm_density, host.warm_density.data(), warm_density,
       device_resident_density_hit ? 0 : host.warm_density.size() * sizeof(double)},
      {SourcePayload::input_generated_fock_shell_class_mask, &host_generated_fock_shell_class_mask,
       generated_fock_shell_class_mask, quartet_direct ? sizeof(std::uint64_t) : 0},
      {SourcePayload::input_generated_mixed_fock_shell_class_mask,
       &host_generated_mixed_fock_shell_class_mask, generated_mixed_fock_shell_class_mask,
       mixed_precision_fock ? sizeof(std::uint64_t) : 0},
  };
  if (first_setup) {
    for (const auto& upload : static_uploads) {
      const generativeqc_status status = cuda_status(runtime::residency_upload(
          residency_execution, SourceRole::prepare, SourceSite::hf_static_inputs, upload.payload,
          upload.device, upload.host, upload.bytes, resources.stream_));
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        fill_global_failure(outputs, status);
        return outputs;
      }
    }
  }
  if (geometry_changed) {
    const generativeqc_status position_status = cuda_status(runtime::residency_upload(
        residency_execution, SourceRole::prepare, SourceSite::hf_positions_input,
        SourcePayload::input_positions, positions, host.positions.data(),
        host.positions.size() * sizeof(double), resources.stream_));
    if (position_status != GENERATIVEQC_STATUS_SUCCESS) {
      fill_global_failure(outputs, position_status);
      return outputs;
    }
  }
  for (const auto& upload : dynamic_uploads) {
    const generativeqc_status status = cuda_status(runtime::residency_upload(
        residency_execution, SourceRole::prepare, SourceSite::hf_dynamic_inputs, upload.payload,
        upload.device, upload.host, upload.bytes, resources.stream_));
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      fill_global_failure(outputs, status);
      return outputs;
    }
  }
  if (cached_energy_baseline_hit) {
    // The SCF graph initializes previous_energy from this device buffer. A
    // frozen replay therefore restores its original seed explicitly instead
    // of relying on whatever energy the most recent resident density left.
    const generativeqc_status status = cuda_status(runtime::residency_upload(
        residency_execution, SourceRole::prepare, SourceSite::hf_energy_seed_input,
        SourcePayload::input_previous_energy_seed, energy, host_previous_energy_seed.data(),
        host_previous_energy_seed.size() * sizeof(double), resources.stream_));
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      fill_global_failure(outputs, status);
      return outputs;
    }
  }

  DeviceBatch device_batch{static_cast<std::int32_t>(batch_size),
                           static_cast<std::int32_t>(nbf),
                           static_cast<std::int32_t>(direct_nbf),
                           static_cast<std::int64_t>(total_atoms),
                           static_cast<std::int64_t>(total_shells),
                           static_cast<std::int64_t>(total_shell_pairs),
                           static_cast<std::int64_t>(total_shell_quartets),
                           static_cast<std::int64_t>(total_shell_pair_blocks),
                           static_cast<std::int64_t>(total_shell_pair_block_quartets),
                           atom_offsets,
                           atom_systems,
                           atomic_numbers,
                           positions,
                           system_shell_offsets,
                           shell_atoms,
                           shell_angular,
                           shell_ao_offsets,
                           shell_direct_ao_offsets,
                           shell_primitive_offsets,
                           system_shell_pair_offsets,
                           system_shell_quartet_offsets,
                           system_shell_pair_block_offsets,
                           system_shell_pair_block_quartet_offsets,
                           shell_pair_systems,
                           shell_pair_first,
                           shell_pair_second,
                           shell_pair_primitive_offsets,
                           shell_primitive_pairs,
                           ao_shells,
                           ao_term_counts,
                           ao_term_angular,
                           ao_term_coefficients,
                           direct_ao_shells,
                           direct_ao_angular,
                           direct_ao_coefficients,
                           ao_to_direct_transform,
                           primitive_exponents,
                           primitive_coefficients,
                           occupied};
  configure_direct_weighted_force_response(device_batch);
  device_batch.persistent_force_angular_order_count = host.persistent_force_angular_order_count;
  device_batch.persistent_fock_angular_order_count = host.persistent_fock_angular_order_count;
  device_batch.direct_fp32_block_screening = plan.fp32_block_screening;
  if (bounded_direct_streaming && plan.fp32_block_screening) {
    device_batch.direct_fp32_block_bounds =
        arena_pointer<float>(resources.arena_, layout.bounded_direct_fp32_block_bounds);
    device_batch.direct_fp32_density_bounds =
        arena_pointer<float>(resources.arena_, layout.bounded_direct_fp32_density_bounds);
  }
  if (!host.shell_angular.empty())
    device_batch.direct_maximum_shell_angular =
        *std::max_element(host.shell_angular.begin(), host.shell_angular.end());
  if (quartet_direct && geometry_changed) {
    launch_build_shell_primitive_pair_cache_kernel(
        static_cast<unsigned>(total_shell_pairs), detail::kDirectQuartetThreads, 0,
        resources.stream_, device_batch, shell_primitive_pairs);
    cuda_error = cudaPeekAtLastError();
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
  }

  device_batch.reference_fock_correction = resources.reference_fock_correction_;
  if (first_setup && provider_eigen_context) {
    const auto family = use_jacobi ? eigen_provider::SymmetricEigenFamily::jacobi_batched
                        : ordinary_eigensolver_family == CudaEigensolverFamily::xsyevd
                            ? eigen_provider::SymmetricEigenFamily::xsyevd
                            : eigen_provider::SymmetricEigenFamily::xsyev_batched;
    eigen_provider::PreparedSymmetricEigenWorkspace prepared;
    const auto queried =
        prepare_hf_eigen_workspace(resources.eigen_handles_.view(), family, nbf, batch_size,
                                   spin_batch_size, eigensystem, eigenvalues, prepared);
    if (!queried.success()) {
      fill_global_failure(
          outputs, queried.error == eigen_provider::EigenWorkspaceError::provider_failure
                       ? solver_status(static_cast<cusolverStatus_t>(queried.provider_status))
                       : GENERATIVEQC_STATUS_CUDA_ERROR);
      return outputs;
    }
    resources.solver_workspace_bytes_ = prepared.required().device_bytes;
    resources.solver_host_workspace_bytes_ = prepared.required().host_bytes;
    plan.lwork = prepared.required().jacobi_elements;
    eigen_provider::EigenWorkspaceLimits limits;
    limits.require_device = true;
    if (prepared.admit(limits) != eigen_provider::EigenWorkspaceAdmission::accepted) {
      fill_global_failure(outputs, GENERATIVEQC_STATUS_CUDA_ERROR);
      return outputs;
    }
    if (options.export_physical_reference) {
      resources.reference_peak_bytes_ = reference_detail::check_capacity(
          reference_base_bytes,
          posthf::checked_add(resources.solver_workspace_bytes_,
                              resources.solver_host_workspace_bytes_),
          options.reference_memory_budget_bytes);
    }
    if ((cuda_error = runtime::resource_cuda_malloc_async(
             &resources.solver_workspace_, resources.solver_workspace_bytes_, resources.stream_)) !=
        cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
    if (resources.solver_host_workspace_bytes_ != 0) {
      resources.solver_host_workspace_ = std::malloc(resources.solver_host_workspace_bytes_);
      if (resources.solver_host_workspace_ == nullptr) {
        fill_global_failure(outputs, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
        return outputs;
      }
    }
    if (matrix_admission.requires_provider_context()) {
      matrix_status = blas_status(resources.bind_matrix_workspace());
      if (matrix_status != GENERATIVEQC_STATUS_SUCCESS) {
        plan.retry_without_matrix_context = true;
        fill_global_failure(outputs, matrix_status);
        return outputs;
      }
    }
  } else if (first_setup) {
    plan.lwork = 0;
  }
  if (first_setup) {
    try {
      resources.matrix_binding_.emplace(resources.stream_, resources.blas_, static_cast<int>(nbf),
                                        static_cast<int>(batch_size), static_cast<int>(spin_count));
      resources.structured_binding_.emplace(
          resources.stream_, resources.blas_, static_cast<int>(nbf), static_cast<int>(direct_nbf),
          static_cast<int>(batch_size), static_cast<int>(spin_count));
    } catch (const std::bad_alloc&) {
      fill_global_failure(outputs, GENERATIVEQC_STATUS_OUT_OF_MEMORY);
      return outputs;
    } catch (const tensor::CudaMatrixProductBinding::PreparationFailure& failure) {
      fill_global_failure(outputs, failure.status);
      return outputs;
    } catch (const std::exception&) {
      fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
      return outputs;
    }
  }
  // First setup creates the immutable binding after arena allocation. Resolve
  // its charged publication span only now, not from an empty optional binding.
  auto basis_matrix_scratch =
      resources.structured_binding_ && transformed_direct &&
              resources.structured_binding_->basis_workspace_enabled()
          ? arena_pointer<double>(resources.arena_, layout.basis_matrix_scratch)
          : nullptr;
  if (options.export_physical_reference) {
    // Account for the actual eigensolver workspace before considering optional
    // residency. Cache-eligible references keep their matrix-direct arena so
    // budget/allocation pressure preserves that bounded numerical fallback.
    // Larger/d/f references already admitted their bounded quartet arena.
    const auto required = reference_detail::check_capacity(
        reference_base_bytes,
        posthf::checked_add(resources.solver_workspace_bytes_,
                            resources.solver_host_workspace_bytes_),
        options.reference_memory_budget_bytes);
    const auto max_angular =
        *std::max_element(host.shell_angular.begin(), host.shell_angular.end());
    const auto resident_bytes =
        reference_eri_cache_bytes(eri_elements, max_angular, options.compute_forces, required,
                                  options.reference_memory_budget_bytes);
    if (first_setup && resident_bytes != 0) {
      cuda_error = runtime::resource_cuda_malloc_async(&resources.reference_eri_, resident_bytes,
                                                       resources.stream_);
      if (cuda_error == cudaErrorMemoryAllocation) {
        // This cache is optional. Clear only its allocation error; propagate
        // other CUDA failures instead of disguising them as storage pressure.
        (void)cudaGetLastError();
        resources.reference_eri_ = nullptr;
        cuda_error = cudaSuccess;
      } else if (cuda_error != cudaSuccess) {
        fill_global_failure(outputs, cuda_status(cuda_error));
        return outputs;
      } else {
        resources.reference_eri_bytes_ = resident_bytes;
      }
    }
    resources.reference_peak_bytes_ = reference_detail::check_capacity(
        std::max(retained_reference_peak,
                 reference_detail::check_capacity(required, resources.reference_eri_bytes_,
                                                  options.reference_memory_budget_bytes)),
        0, options.reference_memory_budget_bytes);
    if (resources.reference_eri_ != nullptr) {
      eri = resources.reference_eri_;
      persistent_eri = true;
    }
  }
  // Geometry-bound optional values are an execution lease, never bucket state.
  // Their local graphs are recaptured even on a reused bucket; the lease drains
  // and retires those graphs before freeing source values on every exit.
  std::unique_ptr<RhfResidentValues> resident_values;
  const auto resident_value_selection =
      options.reference_provider_initialization_owner
          ? pending_resident_selection
          : reference_resident_values_selection(std::getenv("GENERATIVEQC_RHF_RESIDENT_VALUES"));
  // The opt-in owner retains the incumbent bounded producer, without a separate
  // transient values/graph owner. Legacy resident-value selection is unchanged.
  const bool resident_value_requested =
      !options.reference_provider_initialization_owner &&
      resident_value_selection != ReferenceResidentValuesSelection::disabled;
  // Finite public ledgers have no optional quartic reservation. Ordinary cold
  // solves use a small source domain qualified against their fused Fock path;
  // references retain their independent unscreened f-shell policy.
  const auto source_policy = options.export_physical_reference
                                 ? DirectJkSourceAutoPolicy::generic_f
                                 : DirectJkSourceAutoPolicy::small_screened_cold;
  const bool ordinary_resident_candidate = !options.export_physical_reference && !unrestricted &&
                                           batch_size == 1 && first_setup && !any_system_warm &&
                                           !runtime::active_device_resource_ledger;
  bool ordinary_resident_requested = ordinary_resident_candidate && resident_value_requested;
  if (ordinary_resident_requested &&
      resident_value_selection == ReferenceResidentValuesSelection::automatic) {
    ordinary_resident_requested = !direct_jk_source_auto_refusal(
        nbf, direct_nbf, options.max_iterations,
        *std::max_element(host.shell_angular.begin(), host.shell_angular.end()), true, false,
        source_policy, options.screening_tolerance);
  }
  if (resident_value_requested &&
      (options.export_physical_reference || ordinary_resident_requested) && quartet_direct &&
      !mixed_precision_fock && !separate_fock_jk && !shell_class_profiling &&
      !bounded_fock_class_timing && !direct_tile_validation &&
      !bounded_direct_fock_only_diagnostic && !bounded_direct_count_diagnostic &&
      !bounded_direct_aot_only_diagnostic) {
    auto required = resources.reference_peak_bytes_;
    auto budget = options.reference_memory_budget_bytes;
    if (!options.export_physical_reference) {
      // Only unlimited ordinary consumers enter here. Still account for the
      // mandatory arena, provider/solver workspace, simultaneous host staging,
      // publication and initial-guess storage alongside the optional source.
      budget = std::numeric_limits<std::size_t>::max();
      required = reference_detail::base_capacity(layout.bytes, host, matrix_elements,
                                                 reference_provider_allowance, budget);
      required = posthf::checked_add(required,
                                     posthf::checked_add(resources.solver_workspace_bytes_,
                                                         resources.solver_host_workspace_bytes_));
      required = posthf::checked_add(
          required, tensor::CudaMatrixProductBinding::kPreparationHostBytes +
                        tensor::CudaStructuredProductBinding::kPreparationHostBytes);
      if (options.preliminary_guess)
        required = posthf::checked_add(
            required, hf_cuda_cold_seed_host_bytes(systems.front(), *options.preliminary_guess));
    }
    resident_values = std::make_unique<RhfResidentValues>(resources.stream_);
    const auto resident_status = resident_values->prepare(
        device_id, systems, options.max_iterations, direct_nbf, required, budget, first_setup,
        host_uncovered_fock_shell_class_mask != 0,
        options.export_physical_reference ? 0.0 : options.screening_tolerance, source_policy);
    if (resident_status != GENERATIVEQC_STATUS_SUCCESS) {
      fill_global_failure(outputs, resident_status);
      return outputs;
    }
  }
  // Automatic refusal must retain reusable ordinary graphs, not recapture a
  // phase graph on every warm call. Active leases alone borrow local graphs.
  const bool phase_resident_active = resident_values && resident_values->active();
  // Keep geometry, primitive pairs, Schwarz bounds and the admitted arena live
  // across both stages. Only the iterative operator is screened; publication
  // still requires the original unscreened FP64 Hamiltonian and residual gates.
  const auto cold_policy = cuda_policy::resolve_cold_hf_screening(
      {nbf, batch_size,
       host.shell_angular.empty() ? 255U
                                  : static_cast<unsigned>(*std::max_element(
                                        host.shell_angular.begin(), host.shell_angular.end())),
       options.max_iterations, first_setup, any_system_warm, unrestricted,
       options.export_physical_reference, quartet_direct && bounded_direct_streaming,
       persistent_eri, phase_resident_active, mixed_precision_fock, incremental_direct_jk},
      options.screening_tolerance);
  const bool cold_screened_iterations = cold_policy.maximum_iterations != 0;
  const double iteration_screening = cold_screened_iterations
                                         ? cold_policy.tolerance
                                         : options.reference_iteration_screening_tolerance;
  const bool screening_eligible = quartet_direct && !persistent_eri && !phase_resident_active &&
                                  !mixed_precision_fock && !incremental_direct_jk &&
                                  iteration_screening > 0.0;
  const bool screened_reference_iterations =
      (options.export_physical_reference || cold_screened_iterations) && screening_eligible;
  const unsigned provisional_limit =
      cold_screened_iterations ? cold_policy.maximum_iterations : options.max_iterations;
  double fock_screening_tolerance = options.screening_tolerance;
  // A provisional operator may never become the retained ordinary warm graph.
  // This local borrower drains with this execution; warm replay captures the
  // original target operator into the untouched persistent graph owner.
  cuda_execution::RhfIterationGraphs screened_cold_graphs;
  auto& iteration_graphs = cold_screened_iterations ? screened_cold_graphs
                           : phase_resident_active  ? resident_values->graphs
                                                    : plan.graphs;
  const auto reference_phase_peak = posthf::checked_add(
      resources.reference_peak_bytes_, resident_values ? resident_values->capacity_bytes() : 0);
  const int lwork = plan.lwork;

  constexpr unsigned threads = kCaptureSafeKernelThreads;
  constexpr unsigned matrix_reduction_threads = kMatrixReductionThreads;
  const auto blocks_for = [](std::size_t elements) {
    return static_cast<unsigned>((elements + threads - 1) / threads);
  };
  dim3 direct_shell_quartet_compaction_grid(1U, 1U, 1U);
  if (requested_quartet_direct && !requested_bounded_direct_streaming) {
    direct_shell_quartet_compaction_grid = dim3(blocks_for(total_shell_quartets), 1U, 1U);
    if (batch_size > 1 && batch_size <= maximum_compaction_grid_y) {
      const std::int64_t first_count =
          host.system_shell_quartet_offsets[1] - host.system_shell_quartet_offsets[0];
      bool uniform_quartet_count = first_count > 0;
      for (std::size_t system = 1; uniform_quartet_count && system < batch_size; ++system) {
        uniform_quartet_count = host.system_shell_quartet_offsets[system + 1] -
                                    host.system_shell_quartet_offsets[system] ==
                                first_count;
      }
      if (uniform_quartet_count) {
        // Compatible items share one launch but use grid.y as an implicit compact
        // batch identifier. This keeps the existing 12-byte tile descriptor and
        // removes one binary owner search per candidate quartet.
        direct_shell_quartet_compaction_grid =
            dim3(blocks_for(static_cast<std::size_t>(first_count)),
                 static_cast<unsigned>(batch_size), 1U);
      }
    }
  }
  const auto multiply_matrices = [&](const double* left, bool transpose_left, const double* right,
                                     double* output, double scale = 1.0) {
    const generativeqc_status product_status =
        launch_matrix_product(resources.matrix_view(masked_matrix_output, spin_matrix_elements),
                              static_cast<int>(batch_size), static_cast<int>(nbf), left,
                              transpose_left, right, active, output, scale);
    if (matrix_admission.requires_provider_context() &&
        product_status != GENERATIVEQC_STATUS_SUCCESS) {
      plan.retry_without_matrix_context = true;
    }
    return product_status;
  };
  const auto multiply_spin_matrices = [&](const double* left, bool left_is_spin,
                                          bool transpose_left, const double* right,
                                          bool right_is_spin, double* output) {
    const generativeqc_status product_status = launch_spin_matrix_product(
        resources.matrix_view(masked_matrix_output, spin_matrix_elements),
        static_cast<int>(batch_size), 2, static_cast<int>(nbf), left, left_is_spin, transpose_left,
        right, right_is_spin, active, output);
    if (matrix_admission.requires_provider_context() &&
        product_status != GENERATIVEQC_STATUS_SUCCESS) {
      plan.retry_without_matrix_context = true;
    }
    return product_status;
  };
  const auto build_density = [&](const double* orbital_frame, double* destination) {
    // The eigensolve/back-transform has finished using this arena plane.
    return launch_structured_density(
        resources.matrix_view(masked_matrix_output, spin_matrix_elements),
        static_cast<int>(batch_size), static_cast<int>(spin_count), static_cast<int>(nbf), occupied,
        orbital_frame, nullptr, active, destination, temporary, spin_matrix_elements);
  };
  const auto transform_basis = [&](tensor::StructuredOperation operation, const double* input,
                                   const double* core, double* destination) {
    const auto result = launch_structured_basis(
        resources.matrix_view(masked_matrix_output, spin_matrix_elements), operation,
        static_cast<int>(batch_size), static_cast<int>(spin_count), static_cast<int>(nbf),
        static_cast<int>(direct_nbf), ao_to_direct_transform, input, core, active, destination,
        basis_matrix_scratch, std::max(spin_matrix_elements, direct_spin_matrix_elements));
    return result == GENERATIVEQC_STATUS_SUCCESS         ? cudaSuccess
           : result == GENERATIVEQC_STATUS_OUT_OF_MEMORY ? cudaErrorMemoryAllocation
                                                         : cudaErrorUnknown;
  };
  const auto build_commutator_residual = [&]() -> generativeqc_status {
    // [F, P]S is evaluated as four O(N^3) products.  `temporary` and
    // `eigensystem` are iteration scratch at this point: the former holds the
    // first product until it is folded into `residual`, while the latter is
    // overwritten before DIIS uses it as its effective-Fock output.  Keeping
    // the products in separate launches also lets the existing cuBLAS
    // strided-batched wrapper handle RHF and interleaved UHF layouts alike.
    generativeqc_status product_status = GENERATIVEQC_STATUS_SUCCESS;
    if (unrestricted) {
      product_status = multiply_spin_matrices(fock, true, false, density, true, temporary);
      if (product_status == GENERATIVEQC_STATUS_SUCCESS) {
        product_status = multiply_spin_matrices(temporary, true, false, overlap, false, residual);
      }
      if (product_status == GENERATIVEQC_STATUS_SUCCESS) {
        product_status = multiply_spin_matrices(overlap, false, false, density, true, eigensystem);
      }
      if (product_status == GENERATIVEQC_STATUS_SUCCESS) {
        product_status = multiply_spin_matrices(eigensystem, true, false, fock, true, temporary);
      }
    } else {
      product_status = multiply_matrices(fock, false, density, temporary);
      if (product_status == GENERATIVEQC_STATUS_SUCCESS) {
        product_status = multiply_matrices(temporary, false, overlap, residual);
      }
      if (product_status == GENERATIVEQC_STATUS_SUCCESS) {
        product_status = multiply_matrices(overlap, false, density, eigensystem);
      }
      if (product_status == GENERATIVEQC_STATUS_SUCCESS) {
        product_status = multiply_matrices(eigensystem, false, fock, temporary);
      }
    }
    if (product_status != GENERATIVEQC_STATUS_SUCCESS) return product_status;
    launch_subtract_matrix_batches_kernel(
        blocks_for(spin_matrix_elements), threads, 0, resources.stream_,
        static_cast<std::int32_t>(batch_size), static_cast<std::int32_t>(spin_count),
        static_cast<std::int32_t>(nbf), temporary, active, residual);
    return cuda_status(cudaPeekAtLastError());
  };
  // DIIS history and the orbital/density proposal have finished with this
  // scratch. Transform only the stopping residual, never the retained history.
  const auto transform_convergence_residual = [&]() -> generativeqc_status {
    if (!orbital_gradient_convergence) return GENERATIVEQC_STATUS_SUCCESS;
    auto transform_status = multiply_matrices(residual, false, orthogonalizer, temporary);
    if (transform_status == GENERATIVEQC_STATUS_SUCCESS)
      transform_status = multiply_matrices(orthogonalizer, true, temporary, residual);
    return transform_status;
  };
  const auto launch_direct_quartet_metadata = [&](const double* density_input,
                                                  bool allow_mixed_precision,
                                                  bool track_incremental_work) -> cudaError_t {
    if (!quartet_direct) return cudaSuccess;
    if (direct_tile_validation && resources.direct_tile_validation_ != nullptr) {
      cudaError_t validation_error =
          cudaMemsetAsync(resources.direct_tile_validation_, 0xff,
                          sizeof(DirectTileValidationRecord), resources.stream_);
      if (validation_error != cudaSuccess) return validation_error;
    }
    const double* quartet_density = density_input;
    if (transformed_direct) {
      auto transform_error = transform_basis(tensor::StructuredOperation::DensityRight,
                                             density_input, nullptr, direct_transform_temporary);
      if (transform_error != cudaSuccess) return transform_error;
      transform_error = transform_basis(tensor::StructuredOperation::DensityLeft,
                                        direct_transform_temporary, nullptr, direct_density);
      if (transform_error != cudaSuccess) return transform_error;
      quartet_density = direct_density;
    }
    if (!bounded_direct_streaming) {
      launch_clear_active_shell_quartet_tile_counts_kernel(
          blocks_for(detail::kDirectQuartetAngularOrderCount), threads, 0, resources.stream_,
          active_shell_quartet_tile_counts, persistent_fock_task_heads,
          fp32_shell_quartet_tile_counts, fp32_persistent_fock_task_heads);
    }
    if (unrestricted) {
      launch_reduce_shell_pair_density_bounds_kernel(
          true, static_cast<unsigned>(total_shell_pairs), threads, 3 * threads * sizeof(double),
          resources.stream_, device_batch, quartet_density, active, shell_pair_density_bounds);
      if (bounded_direct_streaming) {
        launch_reduce_bounded_system_density_bounds_kernel(
            static_cast<unsigned>(batch_size), threads,
            detail::kDirectShellPairClassCount * threads * sizeof(double), resources.stream_,
            device_batch, shell_pair_density_bounds, bounded_direct_system_density_bounds,
            bounded_direct_system_pair_density_bounds);
        return cudaPeekAtLastError();
      }
      launch_compact_active_shell_quartet_tiles_kernel(
          true, DirectScreeningPurpose::Fock, direct_shell_quartet_compaction_grid, threads, 0,
          resources.stream_, device_batch, fock_screening_tolerance, shell_pair_bounds,
          shell_pair_density_bounds, active, active_shell_quartet_tile_offsets,
          active_shell_quartet_tile_counts, active_shell_quartet_tiles,
          allow_mixed_precision && mixed_precision_fock,
          requested_precision_policy.item_cutoff_ceiling,
          requested_precision_policy.item_budget_error, mixed_precision_item_census,
          fp32_shell_quartet_tile_offsets, fp32_shell_quartet_tile_counts, fp32_shell_quartet_tiles,
          track_incremental_work ? incremental_full_build : nullptr,
          track_incremental_work ? incremental_full_admitted_shell_quartets : nullptr,
          track_incremental_work ? incremental_delta_admitted_shell_quartets : nullptr,
          track_incremental_work ? incremental_full_admitted_quartet_tiles : nullptr,
          track_incremental_work ? incremental_delta_admitted_quartet_tiles : nullptr);
    } else {
      launch_reduce_shell_pair_density_bounds_kernel(
          false, static_cast<unsigned>(total_shell_pairs), threads, 3 * threads * sizeof(double),
          resources.stream_, device_batch, quartet_density, active, shell_pair_density_bounds);
      if (bounded_direct_streaming) {
        launch_reduce_bounded_system_density_bounds_kernel(
            static_cast<unsigned>(batch_size), threads,
            detail::kDirectShellPairClassCount * threads * sizeof(double), resources.stream_,
            device_batch, shell_pair_density_bounds, bounded_direct_system_density_bounds,
            bounded_direct_system_pair_density_bounds);
        return cudaPeekAtLastError();
      }
      launch_compact_active_shell_quartet_tiles_kernel(
          false, DirectScreeningPurpose::Fock, direct_shell_quartet_compaction_grid, threads, 0,
          resources.stream_, device_batch, fock_screening_tolerance, shell_pair_bounds,
          shell_pair_density_bounds, active, active_shell_quartet_tile_offsets,
          active_shell_quartet_tile_counts, active_shell_quartet_tiles,
          allow_mixed_precision && mixed_precision_fock,
          requested_precision_policy.item_cutoff_ceiling,
          requested_precision_policy.item_budget_error, mixed_precision_item_census,
          fp32_shell_quartet_tile_offsets, fp32_shell_quartet_tile_counts, fp32_shell_quartet_tiles,
          track_incremental_work ? incremental_full_build : nullptr,
          track_incremental_work ? incremental_full_admitted_shell_quartets : nullptr,
          track_incremental_work ? incremental_delta_admitted_shell_quartets : nullptr,
          track_incremental_work ? incremental_full_admitted_quartet_tiles : nullptr,
          track_incremental_work ? incremental_delta_admitted_quartet_tiles : nullptr);
    }
    if (direct_tile_validation && resources.direct_tile_validation_ != nullptr) {
      launch_validate_direct_tile_descriptors_kernel(
          blocks_for(plan.total_shell_quartet_tiles), threads, 0, resources.stream_, device_batch,
          active_shell_quartet_tile_offsets, active_shell_quartet_tile_counts,
          active_shell_quartet_tiles, plan.total_shell_quartet_tiles,
          resources.direct_tile_validation_);
    }
    return cudaPeekAtLastError();
  };
  const auto launch_direct_force_compaction = [&]() -> cudaError_t {
    if (!quartet_direct || !force_density_product_screening) {
      return cudaSuccess;
    }
    if (bounded_direct_streaming) {
      // The force kernel reapplies the stronger density-product predicate as
      // it enumerates pair-of-pairs, so no intermediate force queue exists.
      return cudaSuccess;
    }
    // The final Fock/metadata path above has already reduced the selected
    // density in the direct Cartesian AO domain. Reuse those bounds and
    // overwrite the no-longer-needed Fock queue with its force-only subset.
    launch_clear_active_shell_quartet_tile_counts_kernel(
        blocks_for(detail::kDirectQuartetAngularOrderCount), threads, 0, resources.stream_,
        active_shell_quartet_tile_counts, persistent_fock_task_heads,
        fp32_shell_quartet_tile_counts, fp32_persistent_fock_task_heads);
    if (unrestricted) {
      launch_compact_active_shell_quartet_tiles_kernel(
          true, DirectScreeningPurpose::Force, direct_shell_quartet_compaction_grid, threads, 0,
          resources.stream_, device_batch, fock_screening_tolerance, shell_pair_bounds,
          shell_pair_density_bounds, active, active_shell_quartet_tile_offsets,
          active_shell_quartet_tile_counts, active_shell_quartet_tiles, false, 0.0, 0.0, nullptr,
          nullptr, nullptr, nullptr);
    } else {
      launch_compact_active_shell_quartet_tiles_kernel(
          false, DirectScreeningPurpose::Force, direct_shell_quartet_compaction_grid, threads, 0,
          resources.stream_, device_batch, fock_screening_tolerance, shell_pair_bounds,
          shell_pair_density_bounds, active, active_shell_quartet_tile_offsets,
          active_shell_quartet_tile_counts, active_shell_quartet_tiles, false, 0.0, 0.0, nullptr,
          nullptr, nullptr, nullptr);
    }
    if (direct_tile_validation && resources.direct_tile_validation_ != nullptr) {
      cudaError_t validation_error =
          cudaMemsetAsync(resources.direct_tile_validation_, 0xff,
                          sizeof(DirectTileValidationRecord), resources.stream_);
      if (validation_error != cudaSuccess) return validation_error;
      launch_validate_direct_tile_descriptors_kernel(
          blocks_for(plan.total_shell_quartet_tiles), threads, 0, resources.stream_, device_batch,
          active_shell_quartet_tile_offsets, active_shell_quartet_tile_counts,
          active_shell_quartet_tiles, plan.total_shell_quartet_tiles,
          resources.direct_tile_validation_);
    }
    return cudaPeekAtLastError();
  };
  std::size_t bounded_fock_kernel_count = 0;
  const generated::ShellKernelMetadata* bounded_fock_kernels =
      generated::selected_fock_shell_kernels(bounded_fock_kernel_count);
  const auto launch_bounded_streaming_fock_consumer =
      [&](bool is_unrestricted, const double* quartet_density, double* quartet_fock,
          bool allow_mixed_precision, const GeneratedShellPairStream* consumer_topology,
          std::uint64_t rys_mask) -> cudaError_t {
    // This shared optional ledger includes queue reset and all generated/native
    // classes. Graph construction is labelled as capture, not device execution;
    // clean endpoint timing always leaves the ledger disabled.
    const char* operation = consumer_topology == bounded_stream_topology + 1   ? "direct_hf_j"
                            : consumer_topology == bounded_stream_topology + 2 ? "direct_hf_k"
                                                                               : "direct_hf_jk";
    runtime::cuda_trace::TraceOperation trace(operation, resources.stream_,
                                              {batch_size, nbf, 0, true, true});
    runtime::cuda_trace::trace_counter("prepared_rys_class_mask", rys_mask);
    // Every selected class owns one independent queue head.  Reset the
    // complete fixed-size head array in one asynchronous memset before the
    // class-major launches instead of issuing one host API call per class.
    // The heads are disjoint, so this preserves launch ordering and atomic
    // accumulation semantics while removing serial dispatch overhead from
    // the bounded warm path.
    cudaError_t error = cudaMemsetAsync(
        bounded_direct_generated_task_heads, 0,
        detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t), resources.stream_);
    if (error != cudaSuccess) return error;
    for (std::size_t kernel_index = 0; kernel_index < bounded_fock_kernel_count; ++kernel_index) {
      const unsigned shell_class = bounded_fock_kernels[kernel_index].shell_class;
      if ((host_generated_streaming_fock_shell_class_mask & (std::uint64_t{1} << shell_class)) ==
          0U) {
        continue;
      }
      if (bounded_fock_class_timing) {
        launch_start_bounded_fock_class_timer_kernel(1, 1, 0, resources.stream_, shell_class,
                                                     bounded_fock_class_timer_starts);
        error = cudaPeekAtLastError();
        if (error != cudaSuccess) return error;
      }
      error = cuda_execution::direct_fock_streaming_launcher(rys_mask, shell_class)(
          shell_class, resources.stream_, is_unrestricted, plan.persistent_quartet_worker_blocks,
          consumer_topology, device_batch.shell_pair_primitive_offsets,
          device_batch.shell_primitive_pairs, device_batch.direct_ao_coefficients,
          device_batch.positions, fock_screening_tolerance,
          allow_mixed_precision && mixed_precision_fock &&
              (host_generated_mixed_fock_shell_class_mask & (std::uint64_t{1} << shell_class)) !=
                  0U,
          mixed_precision_fock_threshold, schwarz_bounds, quartet_density,
          {quartet_fock, resources.reference_fock_correction_},
          bounded_direct_generated_task_heads + shell_class,
          bounded_fock_class_timing ? bounded_fock_fp64_work_counts + shell_class : nullptr,
          bounded_fock_class_timing ? bounded_fock_fp32_work_counts + shell_class : nullptr);
      if (error != cudaSuccess) return error;
      if (bounded_fock_class_timing) {
        launch_finish_bounded_fock_class_timer_kernel(
            1, 1, 0, resources.stream_, shell_class, bounded_fock_class_timer_starts,
            bounded_fock_class_timer_elapsed, bounded_fock_class_timer_launches);
        error = cudaPeekAtLastError();
        if (error != cudaSuccess) return error;
      }
    }
    if ((host_native_streaming_fock_shell_class_mask & kDdddShellClassMask) == 0U) {
      return cudaSuccess;
    }
    // The complete head-array reset above also covers native DDDD.  Do not
    // issue a second class-specific memset here: the native fallback uses the
    // same disjoint head slot as generated classes.
    if (bounded_fock_class_timing) {
      launch_start_bounded_fock_class_timer_kernel(1, 1, 0, resources.stream_, kDdddShellClass,
                                                   bounded_fock_class_timer_starts);
      error = cudaPeekAtLastError();
      if (error != cudaSuccess) return error;
    }
    if (is_unrestricted) {
      launch_bounded_direct_dddd_streaming_kernel(
          true, DirectScreeningPurpose::Fock, false, plan.persistent_quartet_worker_blocks,
          detail::kDirectQuartetThreads, 0, resources.stream_, device_batch, consumer_topology,
          fock_screening_tolerance, schwarz_bounds, quartet_density, active, quartet_fock,
          bounded_direct_generated_task_heads + kDdddShellClass, nullptr,
          bounded_fock_class_timing ? bounded_fock_fp64_work_counts + kDdddShellClass : nullptr);
    } else {
      launch_bounded_direct_dddd_streaming_kernel(
          false, DirectScreeningPurpose::Fock, false, plan.persistent_quartet_worker_blocks,
          detail::kDirectQuartetThreads, 0, resources.stream_, device_batch, consumer_topology,
          fock_screening_tolerance, schwarz_bounds, quartet_density, active, quartet_fock,
          bounded_direct_generated_task_heads + kDdddShellClass, nullptr,
          bounded_fock_class_timing ? bounded_fock_fp64_work_counts + kDdddShellClass : nullptr);
    }
    error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
    if (bounded_fock_class_timing) {
      launch_finish_bounded_fock_class_timer_kernel(
          1, 1, 0, resources.stream_, kDdddShellClass, bounded_fock_class_timer_starts,
          bounded_fock_class_timer_elapsed, bounded_fock_class_timer_launches);
      error = cudaPeekAtLastError();
    }
    return error;
  };
  const auto launch_bounded_streaming_fock =
      [&](bool is_unrestricted, const double* quartet_density, double* quartet_fock,
          bool allow_mixed_precision) -> cudaError_t {
    // Split only a complete strict-FP64 streaming owner. Partial/higher-l and
    // mixed routes retain their already qualified fused fallback semantics.
    if (!independent_streaming_fock)
      return launch_bounded_streaming_fock_consumer(is_unrestricted, quartet_density, quartet_fock,
                                                    allow_mixed_precision, bounded_stream_topology,
                                                    0);
    auto error = launch_bounded_streaming_fock_consumer(
        is_unrestricted, quartet_density, quartet_fock, false, bounded_stream_topology + 1,
        plan.j_rys_fock_mask);
    if (error != cudaSuccess) return error;
    return launch_bounded_streaming_fock_consumer(is_unrestricted, quartet_density, quartet_fock,
                                                  false, bounded_stream_topology + 2,
                                                  plan.k_rys_fock_mask);
  };
  const auto launch_bounded_paged_generated_fock = [&](bool is_unrestricted,
                                                       const double* quartet_density,
                                                       double* quartet_fock) -> cudaError_t {
    // Generated classes use a fixed descriptor arena.  Enumerate their full
    // candidate ordinal domain in disjoint pages and consume each page before
    // reusing the arena.  This is both bounded in memory and exact: unlike the
    // old overflow tail, no first-wave task is revisited by a second scanner.
    const std::uint32_t page_capacity =
        static_cast<std::uint32_t>(plan.bounded_generated_task_capacity);
    if (page_capacity == 0U) return cudaErrorInvalidValue;
    for (std::size_t kernel_index = 0; kernel_index < bounded_fock_kernel_count; ++kernel_index) {
      const generated::ShellKernelMetadata& kernel = bounded_fock_kernels[kernel_index];
      const unsigned shell_class = kernel.shell_class;
      if ((host_generated_fock_shell_class_mask & (std::uint64_t{1} << shell_class)) == 0U ||
          (host_native_streaming_fock_shell_class_mask & (std::uint64_t{1} << shell_class)) != 0U ||
          (host_primary_streaming_fock_shell_class_mask & (std::uint64_t{1} << shell_class)) !=
              0U) {
        continue;
      }
      unsigned high_pair_class = 0U;
      while ((high_pair_class + 1U) * (high_pair_class + 2U) / 2U <= shell_class) {
        ++high_pair_class;
      }
      const unsigned low_pair_class = shell_class - high_pair_class * (high_pair_class + 1U) / 2U;
      const std::uint64_t page_domain =
          bounded_generated_page_range(plan.bounded_stream_pair_class_offsets, plan.batch_size,
                                       high_pair_class, low_pair_class, 0U, page_capacity)
              .candidate_count;
      if (bounded_fock_class_timing)
        launch_start_bounded_fock_class_timer_kernel(1, 1, 0, resources.stream_, shell_class,
                                                     bounded_fock_class_timer_starts);
      for (std::uint64_t page_begin = 0U; page_begin < page_domain; page_begin += page_capacity) {
        const BoundedGeneratedPageRange page_range = bounded_generated_page_range(
            plan.bounded_stream_pair_class_offsets, plan.batch_size, high_pair_class,
            low_pair_class, page_begin, page_capacity);
        if (page_range.bra_begin >= page_range.bra_end) continue;
        cudaError_t error = cudaMemsetAsync(bounded_direct_generated_task_counts + shell_class, 0,
                                            sizeof(std::uint32_t), resources.stream_);
        if (error == cudaSuccess) {
          error = cudaMemsetAsync(bounded_direct_generated_task_heads + shell_class, 0,
                                  sizeof(std::uint32_t), resources.stream_);
        }
        if (error == cudaSuccess) {
          error = cudaMemsetAsync(bounded_direct_generated_retry_task_offsets + shell_class, 0,
                                  sizeof(std::uint32_t), resources.stream_);
        }
        if (error != cudaSuccess) return error;

#define GENERATIVEQC_COMPACT_BOUNDED_FOCK_PAGE(unrestricted_value)                                \
  launch_compact_bounded_exact_class_force_wave_kernel(                                           \
      unrestricted_value, DirectScreeningPurpose::Fock, plan.persistent_quartet_worker_blocks,    \
      kBoundedDirectThreads, 0, resources.stream_, device_batch, bounded_stream_topology,         \
      shell_class, high_pair_class, low_pair_class, fock_screening_tolerance, page_begin,         \
      page_capacity, page_range.bra_begin, page_range.bra_end, high_pair_class == low_pair_class, \
      bounded_direct_generated_tasks, bounded_direct_generated_task_counts + shell_class,         \
      bounded_direct_generated_task_heads + shell_class, nullptr, true, nullptr, nullptr)
        if (is_unrestricted) {
          GENERATIVEQC_COMPACT_BOUNDED_FOCK_PAGE(true);
        } else {
          GENERATIVEQC_COMPACT_BOUNDED_FOCK_PAGE(false);
        }
#undef GENERATIVEQC_COMPACT_BOUNDED_FOCK_PAGE
        error = cudaPeekAtLastError();
        if (error != cudaSuccess) return error;
        if (bounded_fock_class_timing) {
          launch_accumulate_fock_precision_work_kernel(
              1, 1, 0, resources.stream_, bounded_direct_generated_task_counts + shell_class,
              bounded_fock_fp64_work_counts + shell_class);
          error = cudaPeekAtLastError();
          if (error != cudaSuccess) return error;
        }
        // The compactor uses the head as a persistent bra scheduler; generated
        // consumers use the same slot as their task scheduler, so reset it
        // after compaction and before launching the page.
        error = cudaMemsetAsync(bounded_direct_generated_task_heads + shell_class, 0,
                                sizeof(std::uint32_t), resources.stream_);
        if (error != cudaSuccess) return error;
        error = (plan.shared_rys_xy.selects(shell_class)
                     ? (plan.shared_rys_xy.weighted_z()
                            ? generated::launch_shell_class_shared_rys_weighted_z_fock
                            : generated::launch_shell_class_shared_rys_xy_fock)
                     : generated::launch_shell_class_fock)(
            shell_class, resources.stream_, is_unrestricted, plan.persistent_quartet_worker_blocks,
            bounded_direct_generated_tasks,
            bounded_direct_generated_retry_task_offsets + shell_class,
            device_batch.shell_pair_primitive_offsets, device_batch.shell_primitive_pairs,
            device_batch.direct_ao_coefficients, device_batch.positions, fock_screening_tolerance,
            schwarz_bounds, quartet_density, {quartet_fock, resources.reference_fock_correction_},
            bounded_direct_generated_task_counts + shell_class,
            bounded_direct_generated_task_heads + shell_class);
        if (error != cudaSuccess) return error;
      }
      // Include the primary pages, not just the usually empty overflow stream.
      if (bounded_fock_class_timing) {
        launch_finish_bounded_fock_class_timer_kernel(
            1, 1, 0, resources.stream_, shell_class, bounded_fock_class_timer_starts,
            bounded_fock_class_timer_elapsed, bounded_fock_class_timer_launches);
        const auto error = cudaPeekAtLastError();
        if (error != cudaSuccess) return error;
      }
    }
    return cudaSuccess;
  };
  const auto launch_bounded_generic_fock = [&](bool is_unrestricted, const double* quartet_density,
                                               double* quartet_fock) -> cudaError_t {
    if (host_uncovered_fock_shell_class_mask == 0U || bounded_direct_aot_only_diagnostic) {
      return cudaSuccess;
    }
    // The fixed-topology and independent J/K owners already share primitive
    // recurrence across a whole shell. Large references must retain that reuse
    // after optional quartic residency is refused, rather than recomputing it
    // for every Cartesian AO component in the generic warp fallback.
    auto covered_mask = host_generated_fock_shell_class_mask;
    if (bounded_materialized_fock && device_batch.shell_primitive_pairs &&
        device_batch.shell_pair_primitive_offsets && !mixed_precision_fock &&
        !(device_batch.direct_coulomb_reachable & 1U) &&
        !(device_batch.direct_hermite_convolution & 1U)) {
      for (unsigned shell_class = 0; shell_class < detail::kDirectQuartetShellClassCount;
           ++shell_class) {
        const auto bit = std::uint64_t{1} << shell_class;
        if (!(host_uncovered_fock_shell_class_mask & bit) ||
            detail::direct_quartet_shell_class_angular_order(shell_class) < 3)
          continue;
        if (bounded_fock_class_timing)
          launch_start_bounded_fock_class_timer_kernel(1, 1, 0, resources.stream_, shell_class,
                                                       bounded_fock_class_timer_starts);
        auto error = launch_bounded_materialized_fock(
            is_unrestricted, shell_class, resources.stream_, plan.persistent_quartet_worker_blocks,
            device_batch, bounded_stream_topology, fock_screening_tolerance, schwarz_bounds,
            quartet_density, active, quartet_fock,
            bounded_fock_class_timing ? bounded_fock_fp64_work_counts + shell_class : nullptr);
        if (error != cudaSuccess) return error;
        if (bounded_fock_class_timing) {
          launch_finish_bounded_fock_class_timer_kernel(
              1, 1, 0, resources.stream_, shell_class, bounded_fock_class_timer_starts,
              bounded_fock_class_timer_elapsed, bounded_fock_class_timer_launches);
          error = cudaPeekAtLastError();
          if (error != cudaSuccess) return error;
        }
        covered_mask |= bit;
      }
    }
    if ((host_present_shell_class_mask & ~covered_mask) == 0U) return cudaSuccess;
    // Generated/native pages and the whole-shell stream own covered_mask.
    // Visit only the remaining high-l registry gaps through the hierarchical
    // pair-block dispatcher. This preserves bounded memory without resurrecting
    // a topology-sized descriptor arena or double-counting qualified classes.
    cudaError_t error = cudaMemsetAsync(
        bounded_direct_generated_overflow, 0,
        detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t), resources.stream_);
    if (error == cudaSuccess) {
      error =
          cudaMemsetAsync(bounded_direct_cursor, 0, sizeof(unsigned long long), resources.stream_);
    }
    if (error != cudaSuccess) return error;
    launch_bounded_direct_fock_shell_quartet_kernel(
        is_unrestricted, plan.persistent_quartet_worker_blocks, kBoundedDirectThreads, 0,
        resources.stream_, device_batch, fock_screening_tolerance, shell_pair_bounds,
        shell_pair_density_bounds, bounded_direct_shell_pair_order,
        bounded_direct_shell_pair_block_bounds, bounded_direct_system_density_bounds, nullptr,
        covered_mask, bounded_direct_generated_overflow, schwarz_bounds, quartet_density, active,
        quartet_fock, bounded_direct_cursor);
    return cudaPeekAtLastError();
  };
  const auto launch_bounded_generated_fock =
      [&](bool is_unrestricted, const double* quartet_density, double* quartet_fock,
          bool allow_mixed_precision) -> cudaError_t {
    // Generated pages/streams and uncovered generic classes share the same
    // optional correction plane. The owner clears and folds it once per Fock
    // build, including the final physical-reference rebuild.
    if (bounded_direct_fock_only_diagnostic) {
      // The fixed-density measurement uses one uniform streaming schedule.
      // Mark every generated class for that consumer so an all-FP64 page does
      // not hide the arithmetic selected by the diagnostic threshold.
      cudaError_t diagnostic_error = cudaMemsetAsync(
          bounded_direct_generated_overflow, 1,
          detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t), resources.stream_);
      if (diagnostic_error != cudaSuccess) return diagnostic_error;
      diagnostic_error = launch_bounded_streaming_fock(is_unrestricted, quartet_density,
                                                       quartet_fock, allow_mixed_precision);
      return diagnostic_error == cudaSuccess
                 ? launch_bounded_generic_fock(is_unrestricted, quartet_density, quartet_fock)
                 : diagnostic_error;
    }
    if (!bounded_direct_count_diagnostic) {
      // Normal bounded execution uses disjoint exact pages for every
      // generated class.  Keep the legacy count/first-retry machinery below
      // exclusively for diagnostics, where its device readback is useful but
      // no Fock contribution is consumed.
      cudaError_t reset_error;
      if (host_primary_streaming_fock_shell_class_mask != 0U) {
        // Capture the scalar mask as a kernel argument. A host upload here
        // would both invalidate device-launch graphs and outlive its source
        // on warm replay. Reset all classes, including unselected flags.
        launch_reset_bounded_generated_streaming_flags_kernel(
            blocks_for(detail::kDirectQuartetShellClassCount), threads, 0, resources.stream_,
            host_primary_streaming_fock_shell_class_mask, bounded_direct_generated_overflow);
        reset_error = cudaPeekAtLastError();
      } else {
        reset_error = cudaMemsetAsync(bounded_direct_generated_overflow, 0,
                                      detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t),
                                      resources.stream_);
      }
      if (reset_error != cudaSuccess) return reset_error;
      cudaError_t paged_error =
          launch_bounded_paged_generated_fock(is_unrestricted, quartet_density, quartet_fock);
      if (paged_error != cudaSuccess) return paged_error;
      cudaError_t streaming_error = launch_bounded_streaming_fock(
          is_unrestricted, quartet_density, quartet_fock, allow_mixed_precision);
      return streaming_error == cudaSuccess
                 ? launch_bounded_generic_fock(is_unrestricted, quartet_density, quartet_fock)
                 : streaming_error;
    }
    cudaError_t error = cudaMemsetAsync(
        bounded_direct_generated_task_counts, 0,
        detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t), resources.stream_);
    if (error != cudaSuccess) return error;
    error = cudaMemsetAsync(
        bounded_direct_generated_overflow, bounded_fock_kernel_count == 0 ? 1 : 0,
        detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t), resources.stream_);
    if (error != cudaSuccess || bounded_fock_kernel_count == 0) return error;
    // Even when every selected generated class has a streaming consumer,
    // compact through the shell-pair block gate first.  Directly scanning all
    // shell-pair products is quadratic in the 73,920-pair 768-AO case; the
    // compact route reduces the candidate domain by the fixed 256-pair block
    // factor and leaves streaming only as an overflow fallback.
    error =
        cudaMemsetAsync(bounded_direct_cursor, 0, sizeof(unsigned long long), resources.stream_);
    if (error != cudaSuccess) return error;
#define GENERATIVEQC_LAUNCH_BOUNDED_GENERATED_FOCK(unrestricted_value, task_offsets,           \
                                                   selected_classes, selected_any)             \
  launch_compact_bounded_generated_tasks_kernel(                                               \
      unrestricted_value, DirectScreeningPurpose::Fock, plan.persistent_quartet_worker_blocks, \
      kBoundedDirectThreads, 0, resources.stream_, device_batch, fock_screening_tolerance,     \
      shell_pair_bounds, shell_pair_density_bounds, bounded_direct_shell_pair_order,           \
      bounded_direct_shell_pair_block_bounds, bounded_direct_system_density_bounds, active,    \
      generated_fock_shell_class_mask, 0U, host_native_streaming_fock_shell_class_mask,        \
      selected_classes, selected_any, bounded_direct_cursor, bounded_direct_generated_tasks,   \
      bounded_direct_generated_task_counts, task_offsets, bounded_direct_generated_overflow)
    if (is_unrestricted) {
      GENERATIVEQC_LAUNCH_BOUNDED_GENERATED_FOCK(true, bounded_direct_generated_task_offsets,
                                                 nullptr, nullptr);
    } else {
      GENERATIVEQC_LAUNCH_BOUNDED_GENERATED_FOCK(false, bounded_direct_generated_task_offsets,
                                                 nullptr, nullptr);
    }
    error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
    launch_prepare_bounded_generated_retry_kernel(
        1, 1, 0, resources.stream_,
        static_cast<std::uint32_t>(plan.bounded_generated_task_capacity),
        bounded_direct_generated_task_offsets, bounded_direct_generated_task_counts,
        bounded_direct_generated_task_heads, bounded_direct_generated_overflow,
        bounded_direct_generated_retry_mask, bounded_direct_generated_retry_task_offsets,
        bounded_direct_generated_retry_any, bounded_direct_count_diagnostic);
    error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
    if (bounded_direct_count_diagnostic) return cudaSuccess;
    const auto consume_generated_wave = [&](const std::uint32_t* task_offsets) -> cudaError_t {
      for (std::size_t kernel_index = 0; kernel_index < bounded_fock_kernel_count; ++kernel_index) {
        const unsigned shell_class = bounded_fock_kernels[kernel_index].shell_class;
        if ((host_generated_fock_shell_class_mask & (std::uint64_t{1} << shell_class)) == 0U) {
          continue;
        }
        cudaError_t launch_error =
            (plan.shared_rys_xy.selects(shell_class)
                 ? (plan.shared_rys_xy.weighted_z()
                        ? generated::launch_shell_class_shared_rys_weighted_z_fock
                        : generated::launch_shell_class_shared_rys_xy_fock)
                 : generated::launch_shell_class_fock)(
                shell_class, resources.stream_, is_unrestricted,
                plan.persistent_quartet_worker_blocks, bounded_direct_generated_tasks,
                task_offsets + shell_class, device_batch.shell_pair_primitive_offsets,
                device_batch.shell_primitive_pairs, device_batch.direct_ao_coefficients,
                device_batch.positions, fock_screening_tolerance, schwarz_bounds, quartet_density,
                {quartet_fock, resources.reference_fock_correction_},
                bounded_direct_generated_task_counts + shell_class,
                bounded_direct_generated_task_heads + shell_class);
        if (launch_error != cudaSuccess) return launch_error;
      }
      return cudaSuccess;
    };
    error = consume_generated_wave(bounded_direct_generated_task_offsets);
    if (error != cudaSuccess) return error;
    error = cudaMemsetAsync(bounded_direct_generated_task_counts, 0,
                            detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t),
                            resources.stream_);
    if (error == cudaSuccess) {
      error = cudaMemsetAsync(bounded_direct_generated_overflow, 0,
                              detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t),
                              resources.stream_);
    }
    if (error == cudaSuccess) {
      error =
          cudaMemsetAsync(bounded_direct_cursor, 0, sizeof(unsigned long long), resources.stream_);
    }
    if (error != cudaSuccess) return error;
    if (is_unrestricted) {
      GENERATIVEQC_LAUNCH_BOUNDED_GENERATED_FOCK(true, bounded_direct_generated_retry_task_offsets,
                                                 bounded_direct_generated_retry_mask,
                                                 bounded_direct_generated_retry_any);
    } else {
      GENERATIVEQC_LAUNCH_BOUNDED_GENERATED_FOCK(false, bounded_direct_generated_retry_task_offsets,
                                                 bounded_direct_generated_retry_mask,
                                                 bounded_direct_generated_retry_any);
    }
#undef GENERATIVEQC_LAUNCH_BOUNDED_GENERATED_FOCK
    error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
    launch_normalize_bounded_generated_task_counts_kernel(
        blocks_for(detail::kDirectQuartetShellClassCount), threads, 0, resources.stream_,
        bounded_direct_generated_retry_task_offsets, bounded_direct_generated_task_counts,
        bounded_direct_generated_task_heads, bounded_direct_generated_overflow, false);
    error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
    error = consume_generated_wave(bounded_direct_generated_retry_task_offsets);
    if (error != cudaSuccess) return error;

    error = launch_bounded_streaming_fock(is_unrestricted, quartet_density, quartet_fock,
                                          allow_mixed_precision);
    return error == cudaSuccess
               ? launch_bounded_generic_fock(is_unrestricted, quartet_density, quartet_fock)
               : error;
  };
  // The exact provider is resolved/validated by run_hf_cuda_bucket_cached.
  // Dense, packed, generated and streamed paths below are execution schedules
  // of that same operator; retain their fused standard-HF kernel ownership.
  // Count at the physical operator boundary on the same stream. Device graph
  // capture records this operation without incrementing it; replays count the
  // active items before convergence/finalization changes their masks.
  const auto count_fock_application = [&]() -> cudaError_t {
    launch_count_fock_application_kernel(blocks_for(batch_size), threads, 0, resources.stream_,
                                         static_cast<std::int32_t>(batch_size), active,
                                         executed_fock_builds);
    return cudaPeekAtLastError();
  };
  const auto launch_fock_builder = [&](const double* density_input, bool allow_mixed_precision,
                                       bool track_incremental_work) -> cudaError_t {
    fock_screening_tolerance = screened_reference_iterations && allow_mixed_precision
                                   ? iteration_screening
                                   : options.screening_tolerance;
    if (resident_values && resident_values->active()) {
      const auto resident_status = resident_values->enqueue(density_input, hcore, fock);
      if (resident_status == GENERATIVEQC_STATUS_SUCCESS) return count_fock_application();
      return resident_status == GENERATIVEQC_STATUS_OUT_OF_MEMORY ? cudaErrorMemoryAllocation
                                                                  : cudaErrorUnknown;
    }
    const double* quartet_density = transformed_direct ? direct_density : density_input;
    double* quartet_fock = transformed_direct ? direct_fock : fock;
    if (resources.reference_fock_correction_) {
      const auto cleared =
          cudaMemsetAsync(resources.reference_fock_correction_, 0,
                          resources.reference_fock_correction_bytes_, resources.stream_);
      if (cleared != cudaSuccess) return cleared;
    }
    if (quartet_direct) {
      cudaError_t metadata_error = launch_direct_quartet_metadata(
          density_input, allow_mixed_precision, track_incremental_work);
      if (metadata_error != cudaSuccess) return metadata_error;
      // Validation mode intentionally stops after compaction.  Continuing
      // into a consumer would turn a descriptor report into a secondary
      // illegal access and would obscure whether the queue itself is valid.
      if (direct_tile_validation && resources.direct_tile_validation_ != nullptr) {
        return cudaSuccess;
      }
    }
    if (quartet_direct && transformed_direct) {
      launch_clear_active_matrices_kernel(
          blocks_for(direct_spin_matrix_elements), threads, 0, resources.stream_,
          static_cast<std::int32_t>(batch_size), static_cast<std::int32_t>(spin_count),
          static_cast<std::int32_t>(direct_nbf), active, direct_fock);
    }
    if (quartet_direct) {
      if (plan.shell_quartet_tile_capacities[kGenericOrderFiveAngularOrder] != 0) {
        cudaError_t compact_error =
            cudaMemsetAsync(generic_order5_tile_count, 0, sizeof(std::uint32_t), resources.stream_);
        if (compact_error != cudaSuccess) return compact_error;
        launch_compact_generic_order5_tiles_kernel(
            blocks_for(plan.shell_quartet_tile_capacities[kGenericOrderFiveAngularOrder]), threads,
            0, resources.stream_, device_batch,
            active_shell_quartet_tile_counts + kGenericOrderFiveAngularOrder,
            active_shell_quartet_tiles +
                plan.shell_quartet_tile_offsets[kGenericOrderFiveAngularOrder],
            0U, generated_fock_shell_class_mask, generic_order5_tile_count, generic_order5_tiles);
        compact_error = cudaPeekAtLastError();
        if (compact_error != cudaSuccess) return compact_error;
      }
    }
    if (unrestricted && persistent_eri) {
      launch_build_uhf_fock_kernel(blocks_for(spin_matrix_elements), threads, 0, resources.stream_,
                                   static_cast<std::int32_t>(batch_size),
                                   static_cast<std::int32_t>(nbf), hcore, eri, density_input,
                                   active, fock);
    } else if (unrestricted && quartet_direct) {
      if (!transformed_direct) {
        launch_initialize_direct_fock_kernel(blocks_for(spin_matrix_elements), threads, 0,
                                             resources.stream_,
                                             static_cast<std::int32_t>(batch_size), 2,
                                             static_cast<std::int32_t>(nbf), hcore, active, fock);
      }
      if (bounded_direct_streaming) {
        cudaError_t streaming_error = launch_bounded_generated_fock(
            true, quartet_density, quartet_fock, allow_mixed_precision);
        if (streaming_error != cudaSuccess || bounded_direct_count_diagnostic) {
          return streaming_error;
        }
        if (bounded_direct_aot_only_diagnostic) return cudaSuccess;
      } else {
        cudaError_t generated_error = launch_generated_shell_class_focks(
            resources.stream_, plan.total_shell_quartet_tiles, plan.generated_shell_task_capacity,
            plan.shell_quartet_tile_capacities, active_shell_quartet_tile_offsets, device_batch,
            active_shell_quartet_tile_counts, active_shell_quartet_tiles, generated_shell_tasks,
            generated_shell_classes, generated_shell_task_offsets, generated_shell_task_counts,
            generated_shell_task_write_counts, generated_shell_task_heads,
            generated_fock_shell_class_mask, plan.persistent_quartet_worker_blocks, true,
            fock_screening_tolerance, schwarz_bounds, quartet_density, quartet_fock, {});
        if (generated_error != cudaSuccess) return generated_error;
        dispatch_angular_fock_quartets(
            true, false, resources.stream_, plan.shell_quartet_tile_capacities,
            plan.shell_quartet_tile_offsets, device_batch, active_shell_quartet_tile_counts,
            active_shell_quartet_tiles, generic_order5_tile_count, generic_order5_tiles,
            persistent_fock_task_heads, plan.persistent_quartet_worker_blocks,
            fock_screening_tolerance, schwarz_bounds, quartet_density, active, quartet_fock,
            generated_fock_shell_class_mask);
        if (allow_mixed_precision && mixed_precision_fock) {
          generated_error = launch_generated_shell_class_mixed_focks(
              resources.stream_, plan.fp32_shell_quartet_tile_capacity,
              plan.generated_shell_task_capacity, plan.shell_quartet_tile_capacities,
              fp32_shell_quartet_tile_offsets, device_batch, fp32_shell_quartet_tile_counts,
              fp32_shell_quartet_tiles, generated_shell_tasks, generated_shell_classes,
              generated_shell_task_offsets, generated_shell_task_counts,
              generated_shell_task_write_counts, generated_shell_task_heads,
              generated_mixed_fock_shell_class_mask, plan.persistent_quartet_worker_blocks, true,
              fock_screening_tolerance, schwarz_bounds, quartet_density, quartet_fock);
          if (generated_error != cudaSuccess) return generated_error;
          dispatch_angular_fock_quartets(
              true, true, resources.stream_, plan.shell_quartet_tile_capacities,
              plan.fp32_shell_quartet_tile_offsets, device_batch, fp32_shell_quartet_tile_counts,
              fp32_shell_quartet_tiles, nullptr, nullptr, fp32_persistent_fock_task_heads,
              plan.persistent_quartet_worker_blocks, fock_screening_tolerance, schwarz_bounds,
              quartet_density, active, quartet_fock, generated_mixed_fock_shell_class_mask);
        }
      }
    } else if (unrestricted) {
      launch_build_uhf_fock_direct_packed_kernel(
          static_cast<unsigned>(spin_matrix_elements), threads, threads * sizeof(double),
          resources.stream_, device_batch, fock_screening_tolerance, hcore, ao_pair_first,
          ao_pair_second, pair_count, schwarz_bounds, density_input, active, fock);
    } else if (persistent_eri) {
      launch_build_fock_kernel(blocks_for(matrix_elements), threads, 0, resources.stream_,
                               static_cast<std::int32_t>(batch_size),
                               static_cast<std::int32_t>(nbf), hcore, eri, density_input, active,
                               fock);
    } else if (quartet_direct) {
      if (!transformed_direct) {
        launch_initialize_direct_fock_kernel(blocks_for(matrix_elements), threads, 0,
                                             resources.stream_,
                                             static_cast<std::int32_t>(batch_size), 1,
                                             static_cast<std::int32_t>(nbf), hcore, active, fock);
      }
      if (bounded_direct_streaming) {
        cudaError_t streaming_error = launch_bounded_generated_fock(
            false, quartet_density, quartet_fock, allow_mixed_precision);
        if (streaming_error != cudaSuccess || bounded_direct_count_diagnostic) {
          return streaming_error;
        }
        if (bounded_direct_aot_only_diagnostic) return cudaSuccess;
      } else {
        cudaError_t generated_error = launch_generated_shell_class_focks(
            resources.stream_, plan.total_shell_quartet_tiles, plan.generated_shell_task_capacity,
            plan.shell_quartet_tile_capacities, active_shell_quartet_tile_offsets, device_batch,
            active_shell_quartet_tile_counts, active_shell_quartet_tiles, generated_shell_tasks,
            generated_shell_classes, generated_shell_task_offsets, generated_shell_task_counts,
            generated_shell_task_write_counts, generated_shell_task_heads,
            generated_fock_shell_class_mask, plan.persistent_quartet_worker_blocks, false,
            fock_screening_tolerance, schwarz_bounds, quartet_density, quartet_fock,
            plan.shared_rys_xy);
        if (generated_error != cudaSuccess) return generated_error;
        dispatch_angular_fock_quartets(
            false, false, resources.stream_, plan.shell_quartet_tile_capacities,
            plan.shell_quartet_tile_offsets, device_batch, active_shell_quartet_tile_counts,
            active_shell_quartet_tiles, generic_order5_tile_count, generic_order5_tiles,
            persistent_fock_task_heads, plan.persistent_quartet_worker_blocks,
            fock_screening_tolerance, schwarz_bounds, quartet_density, active, quartet_fock,
            generated_fock_shell_class_mask);
        if (allow_mixed_precision && mixed_precision_fock) {
          generated_error = launch_generated_shell_class_mixed_focks(
              resources.stream_, plan.fp32_shell_quartet_tile_capacity,
              plan.generated_shell_task_capacity, plan.shell_quartet_tile_capacities,
              fp32_shell_quartet_tile_offsets, device_batch, fp32_shell_quartet_tile_counts,
              fp32_shell_quartet_tiles, generated_shell_tasks, generated_shell_classes,
              generated_shell_task_offsets, generated_shell_task_counts,
              generated_shell_task_write_counts, generated_shell_task_heads,
              generated_mixed_fock_shell_class_mask, plan.persistent_quartet_worker_blocks, false,
              fock_screening_tolerance, schwarz_bounds, quartet_density, quartet_fock);
          if (generated_error != cudaSuccess) return generated_error;
          dispatch_angular_fock_quartets(
              false, true, resources.stream_, plan.shell_quartet_tile_capacities,
              plan.fp32_shell_quartet_tile_offsets, device_batch, fp32_shell_quartet_tile_counts,
              fp32_shell_quartet_tiles, nullptr, nullptr, fp32_persistent_fock_task_heads,
              plan.persistent_quartet_worker_blocks, fock_screening_tolerance, schwarz_bounds,
              quartet_density, active, quartet_fock, generated_mixed_fock_shell_class_mask);
        }
      }
    } else {
      launch_build_fock_direct_packed_kernel(
          static_cast<unsigned>(matrix_elements), threads, threads * sizeof(double),
          resources.stream_, device_batch, fock_screening_tolerance, hcore, ao_pair_first,
          ao_pair_second, pair_count, schwarz_bounds, density_input, active, fock);
    }
    if (resources.reference_fock_correction_)
      launch_jk_compensation_fold(resources.stream_, quartet_fock,
                                  resources.reference_fock_correction_,
                                  direct_spin_matrix_elements);
    if (quartet_direct && transformed_direct) {
      auto transform_error = transform_basis(tensor::StructuredOperation::FockLeft, direct_fock,
                                             nullptr, direct_transform_temporary);
      if (transform_error != cudaSuccess) return transform_error;
      transform_error = transform_basis(tensor::StructuredOperation::FockRight,
                                        direct_transform_temporary, hcore, fock);
      if (transform_error != cudaSuccess) return transform_error;
    }
    const auto build_error = cudaPeekAtLastError();
    return build_error == cudaSuccess ? count_fock_application() : build_error;
  };
  cuda_error = cudaMemsetAsync(executed_fock_builds, 0, batch_size * sizeof(std::uint64_t),
                               resources.stream_);
  if (cuda_error != cudaSuccess) {
    fill_global_failure(outputs, cuda_status(cuda_error));
    return outputs;
  }
  if (diis_work) {
    // A replay/retry starts a fresh census; wraps and retirements within this
    // solve retain their actual work instead of hiding discarded reductions.
    std::fill(plan.diis_work_readback.begin(), plan.diis_work_readback.end(), DiisWorkReadback{});
    cuda_error = cudaMemsetAsync(diis_work, 0, batch_size * sizeof(*diis_work), resources.stream_);
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
  }
  launch_initialize_state_kernel(blocks_for(batch_size), threads, 0, resources.stream_,
                                 static_cast<std::int32_t>(batch_size), cached_energy_baseline_hit,
                                 energy, active, converged, failed, iterations, previous_energy,
                                 energy_change, density_rms, diis_count, diis_head);
  generativeqc_status status = GENERATIVEQC_STATUS_SUCCESS;
  if (geometry_changed) {
    cuda_error = launch_generated_one_electron_values(
        one_electron_view(device_batch,
                          *std::max_element(host.shell_angular.begin(), host.shell_angular.end())),
        ao_pair_first, ao_pair_second, pair_count, plan.one_electron_value_mapping, overlap, hcore,
        resources.stream_);
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
    for (std::size_t e = 0; e < host.ecp_systems.size(); ++e) {
      std::string ecp_detail;
      const auto ecp_status =
          integrals::add_ecp_cuda(device_id, host.ecp_systems[e], resources.stream_,
                                  hcore + e * matrix_size, nullptr, nullptr, ecp_detail);
      if (ecp_status != GENERATIVEQC_STATUS_SUCCESS) {
        fill_global_failure(outputs, ecp_status);
        return outputs;
      }
    }
    if (persistent_eri) {
      launch_build_eri_kernel(blocks_for(eri_elements), threads, 0, resources.stream_, device_batch,
                              eri);
    } else {
      if (quartet_direct) {
        // The bounded route needs both AO-pair and shell-pair bounds.  Keep
        // the dense AO-pair grid (rather than one block per shell pair) and
        // reduce shell maxima atomically while each diagonal ERI is live.
        cuda_error = cudaMemsetAsync(shell_pair_bounds, 0, total_shell_pairs * sizeof(double),
                                     resources.stream_);
        if (cuda_error == cudaSuccess) {
          launch_build_schwarz_and_shell_pair_bounds_packed_kernel(
              static_cast<unsigned>(direct_pair_elements), kSchwarzThreads, 0, resources.stream_,
              device_batch, direct_pair_count, schwarz_bounds, shell_pair_bounds);
          cuda_error = cudaPeekAtLastError();
        }
        if (cuda_error != cudaSuccess) {
          fill_global_failure(outputs, cuda_status(cuda_error));
          return outputs;
        }
        if (bounded_direct_streaming) {
          // Keep every system and class segment Schwarz-descending for the
          // current geometry.  Generic blocks then group similar work, while
          // generated resident-bra streams may safely stop at the first full
          // ket chunk below the geometry-only gate.
          std::vector<double> host_shell_pair_bounds(total_shell_pairs);
          cuda_error = runtime::residency_memcpy_async(
              residency_execution, SourceRole::prepare, SourceSite::hf_shell_bounds,
              SourcePayload::shell_bounds, host_shell_pair_bounds.data(), shell_pair_bounds,
              total_shell_pairs * sizeof(double), cudaMemcpyDeviceToHost, resources.stream_);
          if (cuda_error == cudaSuccess) {
            cuda_error = runtime::residency_stream_synchronize(
                residency_execution, SourceRole::prepare, SourceSite::hf_shell_bounds_fence,
                resources.stream_);
          }
          if (cuda_error != cudaSuccess) {
            fill_global_failure(outputs, cuda_status(cuda_error));
            return outputs;
          }
          for (std::size_t system = 0; system < batch_size; ++system) {
            const std::size_t pair_begin =
                static_cast<std::size_t>(host.system_shell_pair_offsets[system]);
            const std::size_t pair_end =
                static_cast<std::size_t>(host.system_shell_pair_offsets[system + 1]);
            std::stable_sort(plan.bounded_direct_shell_pair_order.begin() + pair_begin,
                             plan.bounded_direct_shell_pair_order.begin() + pair_end,
                             [&](std::uint32_t first, std::uint32_t second) {
                               return host_shell_pair_bounds[first] >
                                      host_shell_pair_bounds[second];
                             });
          }
          const std::size_t class_stride = batch_size + 1U;
          for (std::size_t pair_class = 0; pair_class < detail::kDirectShellPairClassCount;
               ++pair_class) {
            for (std::size_t system = 0; system < batch_size; ++system) {
              const std::size_t segment_begin =
                  plan.bounded_stream_pair_class_offsets[pair_class * class_stride + system];
              const std::size_t segment_end =
                  plan.bounded_stream_pair_class_offsets[pair_class * class_stride + system + 1U];
              std::stable_sort(plan.bounded_stream_shell_pair_order.begin() + segment_begin,
                               plan.bounded_stream_shell_pair_order.begin() + segment_end,
                               [&](std::uint32_t first, std::uint32_t second) {
                                 return host_shell_pair_bounds[first] >
                                        host_shell_pair_bounds[second];
                               });
            }
          }
          const generativeqc_status order_upload_status = cuda_status(runtime::residency_upload(
              residency_execution, SourceRole::prepare, SourceSite::hf_shell_order_inputs,
              SourcePayload::input_bounded_direct_shell_pair_order, bounded_direct_shell_pair_order,
              plan.bounded_direct_shell_pair_order.data(),
              total_shell_pairs * sizeof(std::uint32_t), resources.stream_));
          if (order_upload_status != GENERATIVEQC_STATUS_SUCCESS) {
            fill_global_failure(outputs, order_upload_status);
            return outputs;
          }
          const generativeqc_status stream_order_upload_status =
              cuda_status(runtime::residency_upload(
                  residency_execution, SourceRole::prepare, SourceSite::hf_shell_order_inputs,
                  SourcePayload::input_bounded_stream_shell_pair_order,
                  bounded_stream_shell_pair_order, plan.bounded_stream_shell_pair_order.data(),
                  total_shell_pairs * sizeof(std::uint32_t), resources.stream_));
          if (stream_order_upload_status != GENERATIVEQC_STATUS_SUCCESS) {
            fill_global_failure(outputs, stream_order_upload_status);
            return outputs;
          }
        }
        if (bounded_direct_streaming) {
          launch_reduce_bounded_shell_pair_block_bounds_kernel(
              static_cast<unsigned>(total_shell_pair_blocks), threads, threads * sizeof(double),
              resources.stream_, device_batch, bounded_direct_shell_pair_order, shell_pair_bounds,
              bounded_direct_shell_pair_block_bounds);
        }
      } else if (options.export_physical_reference) {
        // Every unscreened AO pair satisfies 0*0 >= 0. No Cartesian Schwarz
        // array is needed by this bounded public-AO matrix-direct path.
        cuda_error =
            cudaMemsetAsync(schwarz_bounds, 0, matrix_elements * sizeof(double), resources.stream_);
        if (cuda_error != cudaSuccess) {
          fill_global_failure(outputs, cuda_status(cuda_error));
          return outputs;
        }
      } else {
        launch_build_schwarz_bounds_packed_kernel(blocks_for(direct_pair_elements), threads, 0,
                                                  resources.stream_, device_batch,
                                                  direct_pair_count, schwarz_bounds);
      }
    }
    launch_build_nuclear_repulsion_kernel(blocks_for(batch_size), threads, 0, resources.stream_,
                                          device_batch, nuclear_repulsion);

    launch_copy_matrix_kernel(blocks_for(matrix_elements), threads, 0, resources.stream_,
                              matrix_elements, overlap, eigensystem);
    status = launch_solver(resources.eigensolver_view(), ordinary_eigensolver_family,
                           static_cast<int>(nbf), static_cast<int>(batch_size), eigensystem,
                           temporary, eigenvalues, lwork, solver_info, active);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      fill_global_failure(outputs, status);
      return outputs;
    }
    launch_inspect_solver_kernel(blocks_for(batch_size), threads, 0, resources.stream_,
                                 static_cast<std::int32_t>(batch_size), solver_info, active, failed,
                                 converged);
    status = launch_structured_orthogonalizer(
        resources.matrix_view(masked_matrix_output, spin_matrix_elements),
        static_cast<int>(batch_size), static_cast<int>(nbf), eigensystem, eigenvalues, active,
        orthogonalizer, failed, temporary, spin_matrix_elements);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      fill_global_failure(outputs, status);
      return outputs;
    }
  }

  // A valid warm density supersedes the core-Hamiltonian guess. Homogeneous
  // warm replay can therefore skip its transforms, eigensolve, and density
  // construction without changing mixed warm/cold bucket semantics.
  if (!all_systems_warm) {
    status = multiply_matrices(hcore, false, orthogonalizer, temporary);
    if (status == GENERATIVEQC_STATUS_SUCCESS) {
      status = multiply_matrices(orthogonalizer, true, temporary, eigensystem);
    }
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      fill_global_failure(outputs, status);
      return outputs;
    }
    status = launch_solver(resources.eigensolver_view(), ordinary_eigensolver_family,
                           static_cast<int>(nbf), static_cast<int>(batch_size), eigensystem,
                           temporary, eigenvalues, lwork, solver_info, active);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      fill_global_failure(outputs, status);
      return outputs;
    }
    launch_inspect_solver_kernel(blocks_for(batch_size), threads, 0, resources.stream_,
                                 static_cast<std::int32_t>(batch_size), solver_info, active, failed,
                                 converged);
    if (unrestricted) {
      status = multiply_matrices(orthogonalizer, false, eigensystem, temporary);
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        fill_global_failure(outputs, status);
        return outputs;
      }
      launch_broadcast_spin_matrix_kernel(blocks_for(spin_matrix_elements), threads, 0,
                                          resources.stream_, static_cast<std::int32_t>(batch_size),
                                          2, static_cast<std::int32_t>(nbf), temporary, active,
                                          coefficients);
      launch_mix_open_shell_guess_kernel(blocks_for(batch_size * nbf), threads, 0,
                                         resources.stream_, static_cast<std::int32_t>(batch_size),
                                         static_cast<std::int32_t>(nbf), occupied, active,
                                         coefficients);
      status = build_density(coefficients, density);
    } else {
      status = multiply_matrices(orthogonalizer, false, eigensystem, coefficients);
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        fill_global_failure(outputs, status);
        return outputs;
      }
      status = build_density(coefficients, density);
    }
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      fill_global_failure(outputs, status);
      return outputs;
    }
  }
  std::vector<std::uint8_t> host_warm_invalid;
  if (!device_resident_density_hit && any_system_warm) {
    // The normalization kernel also performs the CPU-equivalent metric trace
    // check.  Fence only this exceptional input-validation path; a resident
    // replay skips both the host upload and this O(N^2) setup scan.
    cuda_error =
        cudaMemsetAsync(warm_invalid, 0, batch_size * sizeof(std::uint8_t), resources.stream_);
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
    if (unrestricted) {
      launch_apply_uhf_warm_density_kernel(
          static_cast<unsigned>(batch_size), kWarmDensityThreads, 0, resources.stream_,
          static_cast<std::int32_t>(batch_size), static_cast<std::int32_t>(nbf), occupied,
          warm_mask, warm_density, overlap, density, warm_invalid);
    } else {
      launch_apply_warm_density_kernel(static_cast<unsigned>(batch_size), kWarmDensityThreads, 0,
                                       resources.stream_, static_cast<std::int32_t>(batch_size),
                                       static_cast<std::int32_t>(nbf), occupied, warm_mask,
                                       warm_density, overlap, density, warm_invalid);
    }
    host_warm_invalid.resize(batch_size, 0);
    cuda_error = runtime::residency_memcpy_async(
        residency_execution, SourceRole::prepare, SourceSite::hf_warm_invalid,
        SourcePayload::warm_invalid, host_warm_invalid.data(), warm_invalid,
        batch_size * sizeof(std::uint8_t), cudaMemcpyDeviceToHost, resources.stream_);
    if (cuda_error == cudaSuccess) {
      cuda_error = runtime::residency_stream_synchronize(residency_execution, SourceRole::prepare,
                                                         SourceSite::hf_warm_invalid_fence,
                                                         resources.stream_);
    }
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
    if (std::any_of(host_warm_invalid.begin(), host_warm_invalid.end(),
                    [](std::uint8_t value) { return value != 0; })) {
      // The validation kernel has already symmetrized the candidate in the
      // resident density buffer. Residency was invalidated before execution,
      // and a rejected trace must not publish a replacement cache entry. A
      // separately frozen valid dm0/energy pair remains safe to replay.
      fill_global_failure(outputs, GENERATIVEQC_STATUS_INVALID_ARGUMENT);
      return outputs;
    }
  }

  if (seed_diagnostics) {
    // The ordinary target solver is idle. History buffers are unused until
    // DIIS count advances; borrow them without allocating another GPU owner.
    prepare_hf_cuda_initial_densities(
        plan, host, systems, options,
        {overlap, density, fock_history, residual_history, eigenvalues, solver_info, active,
         diis_history >= 2 ? fock_history + matrix_size : nullptr},
        *seed_diagnostics);
    // A native cold guess has no previous-energy baseline, so it cannot pass
    // the first convergence check. That iteration accepts its new density and
    // copies the matching orbitals into weighted_density below. Consequently
    // every later force-ready exit has a complete SCF-owned determinant even
    // though Hückel itself publishes no orbitals. Keep unproven external/moved
    // and partial warm batches on their existing canonical fallback.
  }

  if (track_force_final_orbitals && force_ready_seed_provenance) {
    // Core and resident warm densities already match this coefficient frame.
    // For Hückel this is only provisional: the mandatory first accepted SCF
    // update replaces it before any force-ready exit. Seed the scratch before
    // the iteration eigensolver overwrites the candidate coefficient buffer.
    launch_copy_matrix_kernel(blocks_for(spin_matrix_elements), threads, 0, resources.stream_,
                              spin_matrix_elements, coefficients, weighted_density);
    cuda_error = cudaPeekAtLastError();
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
  }

  const bool incremental_iteration_enabled =
      incremental_direct_jk && !bounded_direct_count_diagnostic &&
      !bounded_direct_aot_only_diagnostic && !bounded_direct_fock_only_diagnostic;
  // Screened anchors remain fixed between full refreshes, so honoring the
  // requested cadence cannot accumulate a chain of delta screening omissions.
  const std::uint32_t incremental_rebuild_interval =
      static_cast<std::uint32_t>(incremental_direct_jk_policy.effective_rebuild_interval);
  if (incremental_direct_jk) {
    cuda_error = cudaMemsetAsync(incremental_delta_updates, 0xff,
                                 batch_size * sizeof(std::uint32_t), resources.stream_);
    if (cuda_error == cudaSuccess) {
      cuda_error = cudaMemsetAsync(incremental_full_build_count, 0,
                                   batch_size * sizeof(unsigned long long), resources.stream_);
    }
    if (cuda_error == cudaSuccess) {
      cuda_error = cudaMemsetAsync(incremental_delta_build_count, 0,
                                   batch_size * sizeof(unsigned long long), resources.stream_);
    }
    if (cuda_error == cudaSuccess) {
      cuda_error = cudaMemsetAsync(incremental_max_abs_delta_density, 0,
                                   batch_size * sizeof(double), resources.stream_);
    }
    if (cuda_error == cudaSuccess) {
      cuda_error = cudaMemsetAsync(incremental_full_admitted_shell_quartets, 0,
                                   batch_size * sizeof(unsigned long long), resources.stream_);
    }
    if (cuda_error == cudaSuccess) {
      cuda_error = cudaMemsetAsync(incremental_delta_admitted_shell_quartets, 0,
                                   batch_size * sizeof(unsigned long long), resources.stream_);
    }
    if (cuda_error == cudaSuccess) {
      cuda_error = cudaMemsetAsync(incremental_full_admitted_quartet_tiles, 0,
                                   batch_size * sizeof(unsigned long long), resources.stream_);
    }
    if (cuda_error == cudaSuccess) {
      cuda_error = cudaMemsetAsync(incremental_delta_admitted_quartet_tiles, 0,
                                   batch_size * sizeof(unsigned long long), resources.stream_);
    }
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
  }

  const auto launch_iteration_fock_builder = [&](const double* density_input,
                                                 bool allow_mixed_precision) -> cudaError_t {
    if (!incremental_iteration_enabled) {
      return launch_fock_builder(density_input, allow_mixed_precision, false);
    }
    // next_density is dead until the eigensolver produces P_(n+1), so reuse it
    // as graph-stable ΔD scratch instead of allocating another N^2 matrix set.
    launch_prepare_incremental_direct_jk_kernel(
        blocks_for(spin_matrix_elements), threads, 0, resources.stream_,
        static_cast<std::int32_t>(batch_size), static_cast<std::int32_t>(spin_count),
        static_cast<std::int32_t>(nbf), incremental_rebuild_interval,
        incremental_direct_jk_policy.density_rms_threshold, density_rms, density_input, hcore,
        active, incremental_anchor_density, incremental_anchor_fock, next_density,
        incremental_delta_updates, incremental_full_build, incremental_full_build_count,
        incremental_delta_build_count, incremental_max_abs_delta_density);
    cudaError_t error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
    // Existing Direct-J/K shell-pair density bounds and quartet compaction now
    // see ΔD, so late-SCF work contracts without a second screening subsystem.
    error = launch_fock_builder(next_density, false, true);
    if (error != cudaSuccess) return error;
    launch_finalize_incremental_direct_jk_kernel(
        blocks_for(spin_matrix_elements), threads, 0, resources.stream_,
        static_cast<std::int32_t>(batch_size), static_cast<std::int32_t>(spin_count),
        static_cast<std::int32_t>(nbf), incremental_direct_jk_policy.fixed_full_density_anchor,
        density_input, hcore, active, incremental_anchor_density, incremental_anchor_fock, fock,
        incremental_delta_updates, incremental_full_build);
    return cudaPeekAtLastError();
  };

  const EigensolverProfileLaunch graph_eigensolver_profile{
      static_cast<std::int32_t>(batch_size),
      active,
      matrix_admission.requires_provider_context(),
      static_cast<std::uint32_t>(options.max_iterations),
      inactive_eigensolver_profile_count,
      inactive_eigensolver_profile,
  };
  const EigensolverProfileLaunch* graph_eigensolver_profile_pointer =
      inactive_eigensolver_profiling ? &graph_eigensolver_profile : nullptr;

  const bool fock_only_iteration = bounded_direct_fock_only_diagnostic && bounded_direct_streaming;
  // CUDA 12.9 rejects XsyevBatched capture for matrices above 512 AOs.  Keep
  // the expensive Fock and matrix work in two reusable Graphs while the host
  // inserts a GPU4PySCF-style ordinary eigensolver call between them and
  // checks the tiny physical active mask once per SCF iteration.
  const bool split_provider_iteration =
      !fock_only_iteration &&
      (ordinary_eigensolver_family == CudaEigensolverFamily::xsyev_batched ||
       ordinary_eigensolver_family == CudaEigensolverFamily::xsyevd) &&
      graph_eigensolver_family != ordinary_eigensolver_family;

  const auto launch_iteration_pre_eigensolver =
      [&](bool allow_mixed_precision) -> generativeqc_status {
    const cudaError_t fock_error = launch_iteration_fock_builder(density, allow_mixed_precision);
    if (fock_error != cudaSuccess) return cuda_status(fock_error);
    if (fock_only_iteration) return GENERATIVEQC_STATUS_SUCCESS;

    generativeqc_status iteration_status = GENERATIVEQC_STATUS_SUCCESS;
    if (unrestricted) {
      launch_compute_uhf_energy_kernel(static_cast<unsigned>(batch_size), matrix_reduction_threads,
                                       0, resources.stream_, static_cast<std::int32_t>(batch_size),
                                       static_cast<std::int32_t>(nbf), density, hcore, fock,
                                       nuclear_repulsion, active, energy);
      iteration_status = build_commutator_residual();
    } else {
      launch_compute_energy_kernel(static_cast<unsigned>(batch_size), kEnergyReductionThreads, 0,
                                   resources.stream_, static_cast<std::int32_t>(batch_size),
                                   static_cast<std::int32_t>(nbf), density, hcore, fock,
                                   nuclear_repulsion, active, energy);
      iteration_status = build_commutator_residual();
    }
    if (iteration_status != GENERATIVEQC_STATUS_SUCCESS) return iteration_status;

    if (plan.ordered_diis_gram) {
      launch_update_diis_cached_gram(
          static_cast<unsigned>(batch_size), matrix_reduction_threads, 0, resources.stream_,
          static_cast<std::int32_t>(batch_size), static_cast<std::int32_t>(nbf),
          unrestricted ? 2 : 1, static_cast<std::uint32_t>(diis_history), fock, residual, active,
          fock_history, residual_history, diis_linear_system, diis_coefficients, diis_count,
          diis_head, eigensystem, diis_raw_gram, options.export_physical_reference, diis_work);
    } else {
      const bool incremental_gram = plan.incremental_diis_gram;
      if (incremental_gram) {
        const auto gram_status = launch_diis_pending_gram(
            resources.stream_, static_cast<std::int32_t>(batch_size),
            static_cast<std::int32_t>(nbf), unrestricted ? 2 : 1,
            static_cast<std::uint32_t>(diis_history), residual, residual_history, active,
            diis_count, diis_head, diis_raw_gram);
        if (gram_status != cudaSuccess) return cuda_status(gram_status);
      }
      launch_update_diis_kernel(
          static_cast<unsigned>(batch_size), matrix_reduction_threads, 0, resources.stream_,
          static_cast<std::int32_t>(batch_size), static_cast<std::int32_t>(nbf),
          unrestricted ? 2 : 1, static_cast<std::uint32_t>(diis_history), fock, residual, active,
          fock_history, residual_history, diis_linear_system, diis_coefficients, diis_count,
          diis_head, eigensystem, options.export_physical_reference, false, nullptr, 0,
          diis_raw_gram);
    }
    if (unrestricted) {
      iteration_status =
          multiply_spin_matrices(eigensystem, true, false, orthogonalizer, false, temporary);
      if (iteration_status == GENERATIVEQC_STATUS_SUCCESS) {
        iteration_status =
            multiply_spin_matrices(orthogonalizer, false, true, temporary, true, eigensystem);
      }
      if (iteration_status == GENERATIVEQC_STATUS_SUCCESS) {
        launch_expand_spin_active_kernel(blocks_for(spin_batch_size), threads, 0, resources.stream_,
                                         static_cast<std::int32_t>(batch_size), 2, active,
                                         spin_active);
      }
    } else {
      iteration_status = multiply_matrices(eigensystem, false, orthogonalizer, temporary);
      if (iteration_status == GENERATIVEQC_STATUS_SUCCESS) {
        iteration_status = multiply_matrices(orthogonalizer, true, temporary, eigensystem);
      }
    }
    if (iteration_status != GENERATIVEQC_STATUS_SUCCESS) return iteration_status;
    return cuda_status(cudaPeekAtLastError());
  };

  const auto launch_iteration_eigensolver =
      [&](CudaEigensolverFamily family) -> generativeqc_status {
    return launch_solver(resources.eigensolver_view(), family, static_cast<int>(nbf),
                         static_cast<int>(unrestricted ? spin_batch_size : batch_size), eigensystem,
                         temporary, eigenvalues, lwork, solver_info,
                         unrestricted ? spin_active : active, graph_eigensolver_profile_pointer);
  };

  // A direct force is licensed only by the physical F(P) residual evaluated
  // inside SCF. The common path retains the converged P/F(P) pair atomically:
  // energy, every force term, Pulay and the returned restart density consume
  // that same generation. The explicit final-Fock rebuild diagnostic keeps
  // the legacy canonical correction as a bounded fallback/A-B path.
  const bool stationary_force_required =
      options.compute_forces && !options.export_physical_reference;
  bool scf_force_ready_state =
      stationary_force_required && reuse_converged_fock && force_ready_seed_provenance;
  bool force_finalization_fallback = stationary_force_required && !scf_force_ready_state;
  plan.last_direct_final_state = {};
  if (stationary_force_required) {
    plan.last_direct_final_state.route = scf_force_ready_state
                                             ? CudaDirectFinalStateRoute::scf_force_ready
                                             : CudaDirectFinalStateRoute::canonical_fallback;
    if (force_finalization_fallback) {
      plan.last_direct_final_state.fallback_reason =
          !reuse_converged_fock
              ? CudaDirectFinalStateFallbackReason::explicit_final_fock_rebuild
              : (!force_ready_seed_provenance
                     ? CudaDirectFinalStateFallbackReason::unproven_density_generation
                     : CudaDirectFinalStateFallbackReason::legacy_finalization);
    }
    plan.last_direct_final_state.seed_provenance = force_ready_seed_provenance;
    // Coarse mixed items cannot leave SCF as a force-ready state: the exact
    // target refinement re-enters this same physical residual gate first.
    plan.last_direct_final_state.target_precision = true;
  }
  // FP64 direct and DF share the physical pre-DIIS residual gate for both
  // energy and force endpoints. Coarse mixed stages still defer to refinement.
  const double* force_convergence_residual = residual;
  const bool qualified_standard_owner = standard_hf_stationarity_owner({
      !unrestricted,
      !mixed_precision_fock,
      std::all_of(systems.begin(), systems.end(),
                  [](const auto& system) {
                    return system.ecp_terms.empty() &&
                           std::none_of(system.atoms.begin(), system.atoms.end(),
                                        [](const auto& atom) { return atom.ecp_core != 0; });
                  }),
      options.compute_forces,
      options.export_physical_reference,
  });
  // Deltas retire per item after physical stationarity. Full-only energy
  // closure stays within the iteration budget and retains a usable current
  // full-density baseline, including warm solves that never needed a delta.
  auto* incremental_energy_refinement_updates =
      incremental_iteration_enabled ? incremental_delta_updates : nullptr;
  const auto* incremental_energy_refinement_census =
      incremental_energy_refinement_updates != nullptr ? incremental_delta_build_count : nullptr;
  const ReferenceStartup reference_startup = options.export_physical_reference && !any_system_warm
                                                 ? ReferenceStartup{diis_count, diis_head}
                                                 : ReferenceStartup{};
  const auto launch_iteration_post_eigensolver =
      [&](bool append_device_tail, bool allow_mixed_precision) -> generativeqc_status {
    const bool screened_stage = screened_reference_iterations && allow_mixed_precision;
    const bool orbital_gradient_iteration = orbital_gradient_convergence && !screened_stage;
    const double iteration_energy_tolerance =
        screened_stage ? std::max(options.energy_tolerance, 100.0 * iteration_screening)
                       : options.energy_tolerance;
    const double iteration_density_tolerance =
        screened_stage ? std::max(options.density_tolerance, 1000.0 * iteration_screening)
                       : options.density_tolerance;
    // A proposal changes the trajectory: the standard owner's looser physical
    // ceiling did not preserve the stronger independent HF force diagnostic.
    // Its default target tail therefore uses the strict residual gate, without changing
    // public controls, ordinary solves, or the provisional stopping condition.
    const bool qualified_iteration_owner =
        qualified_standard_owner && (!cold_screened_iterations || screened_stage);
    // Only the item's coarse mixed stage may defer stationarity. Exact peers
    // and every FP64 refinement step must satisfy the physical force criterion.
    const auto* approximate_census = allow_mixed_precision ? mixed_precision_item_census : nullptr;
    generativeqc_status iteration_status = GENERATIVEQC_STATUS_SUCCESS;
    if (unrestricted) {
      launch_inspect_spin_solver_kernel(blocks_for(batch_size), threads, 0, resources.stream_,
                                        static_cast<std::int32_t>(batch_size), 2, solver_info,
                                        active, failed, converged);
      iteration_status =
          multiply_spin_matrices(orthogonalizer, false, false, eigensystem, true, coefficients);
      if (iteration_status == GENERATIVEQC_STATUS_SUCCESS) {
        iteration_status = build_density(coefficients, next_density);
        if (iteration_status != GENERATIVEQC_STATUS_SUCCESS) return iteration_status;
        if (reuse_converged_fock) {
          launch_update_uhf_convergence_kernel(
              true, static_cast<unsigned>(batch_size), matrix_reduction_threads, 0,
              resources.stream_, static_cast<std::int32_t>(batch_size),
              static_cast<std::int32_t>(nbf), iteration_energy_tolerance,
              iteration_density_tolerance, true, energy, previous_energy, next_density, density,
              active, converged, iterations, energy_change, density_rms, force_convergence_residual,
              approximate_census, qualified_iteration_owner, incremental_energy_refinement_updates,
              incremental_energy_refinement_census);
        } else {
          launch_update_uhf_convergence_kernel(
              false, static_cast<unsigned>(batch_size), matrix_reduction_threads, 0,
              resources.stream_, static_cast<std::int32_t>(batch_size),
              static_cast<std::int32_t>(nbf), iteration_energy_tolerance,
              iteration_density_tolerance, true, energy, previous_energy, next_density, density,
              active, converged, iterations, energy_change, density_rms, force_convergence_residual,
              approximate_census, qualified_iteration_owner, incremental_energy_refinement_updates,
              incremental_energy_refinement_census);
        }
      }
    } else {
      launch_inspect_solver_kernel(blocks_for(batch_size), threads, 0, resources.stream_,
                                   static_cast<std::int32_t>(batch_size), solver_info, active,
                                   failed, converged);
      iteration_status = multiply_matrices(orthogonalizer, false, eigensystem, coefficients);
      if (iteration_status == GENERATIVEQC_STATUS_SUCCESS) {
        iteration_status = build_density(coefficients, next_density);
        if (iteration_status != GENERATIVEQC_STATUS_SUCCESS) return iteration_status;
        if (orbital_gradient_iteration) {
          iteration_status = transform_convergence_residual();
          if (iteration_status != GENERATIVEQC_STATUS_SUCCESS) return iteration_status;
        }
        if (reuse_converged_fock) {
          launch_update_convergence_kernel(
              true, static_cast<unsigned>(batch_size),
              plan.block_convergence ? 256U : matrix_reduction_threads, 0, resources.stream_,
              static_cast<std::int32_t>(batch_size), static_cast<std::int32_t>(nbf),
              iteration_energy_tolerance, iteration_density_tolerance, true, energy,
              previous_energy, next_density, density, active, converged, iterations, energy_change,
              density_rms, force_convergence_residual, approximate_census,
              qualified_iteration_owner, incremental_energy_refinement_updates,
              incremental_energy_refinement_census, reference_startup, orbital_gradient_iteration);
        } else {
          launch_update_convergence_kernel(
              false, static_cast<unsigned>(batch_size),
              plan.block_convergence ? 256U : matrix_reduction_threads, 0, resources.stream_,
              static_cast<std::int32_t>(batch_size), static_cast<std::int32_t>(nbf),
              iteration_energy_tolerance, iteration_density_tolerance, true, energy,
              previous_energy, next_density, density, active, converged, iterations, energy_change,
              density_rms, force_convergence_residual, approximate_census,
              qualified_iteration_owner, incremental_energy_refinement_updates,
              incremental_energy_refinement_census, reference_startup, orbital_gradient_iteration);
        }
      }
    }
    if (iteration_status != GENERATIVEQC_STATUS_SUCCESS) return iteration_status;
    if (track_force_final_orbitals) {
      // After the convergence kernel, active selects only items that accepted
      // P_{n+1} and will continue. Advance their determinant orbital frame with
      // the same generation; converged items retain C_n alongside P_n/F(P_n).
      launch_copy_selected_matrices_kernel(
          blocks_for(spin_matrix_elements), threads, 0, resources.stream_,
          static_cast<std::int32_t>(batch_size), static_cast<std::int32_t>(spin_count),
          static_cast<std::int32_t>(nbf), active, coefficients, weighted_density);
    }
    if (append_device_tail) {
      launch_tail_rhf_loop_kernel(1, 1, 0, resources.stream_, static_cast<std::int32_t>(batch_size),
                                  provisional_limit, active, iterations);
    }
    return cuda_status(cudaPeekAtLastError());
  };

  const bool reference_startup_enabled = reference_startup.history_count != nullptr;
  if (first_setup || phase_resident_active || !iteration_graphs.has_iteration() ||
      plan.captured_reference_startup != reference_startup_enabled) {
    // The graph owner handles capture/instantiate/upload mechanics; this driver
    // supplies only the exact numerical launch order for each captured stage.
    const auto iteration_capture = iteration_graphs.capture_iteration(
        resources.device_id_, resources.stream_, !split_provider_iteration,
        [&]() -> generativeqc_status {
          status = launch_iteration_pre_eigensolver(true);
          if (status == GENERATIVEQC_STATUS_SUCCESS && !fock_only_iteration &&
              !split_provider_iteration) {
            status = launch_iteration_eigensolver(graph_eigensolver_family);
          }
          if (status == GENERATIVEQC_STATUS_SUCCESS && !fock_only_iteration &&
              !split_provider_iteration) {
            status = launch_iteration_post_eigensolver(true, true);
          }
          return status;
        });
    cuda_error = iteration_capture.cuda_error;
    if (!iteration_capture.ok()) {
      if (matrix_admission.requires_provider_context()) plan.retry_without_matrix_context = true;
      fill_global_failure(outputs, iteration_capture.body_status != GENERATIVEQC_STATUS_SUCCESS
                                       ? iteration_capture.body_status
                                       : cuda_status(iteration_capture.cuda_error));
      return outputs;
    }
    if (split_provider_iteration) {
      const auto post_capture = iteration_graphs.capture_post_eigensolver(
          resources.device_id_, resources.stream_, [&]() -> generativeqc_status {
            status = launch_iteration_post_eigensolver(false, true);
            return status;
          });
      cuda_error = post_capture.cuda_error;
      if (!post_capture.ok()) {
        if (matrix_admission.requires_provider_context()) plan.retry_without_matrix_context = true;
        fill_global_failure(outputs, post_capture.body_status != GENERATIVEQC_STATUS_SUCCESS
                                         ? post_capture.body_status
                                         : cuda_status(post_capture.cuda_error));
        return outputs;
      }
    }
    // Transient resident/screened graphs do not replace the persistent graph.
    if (&iteration_graphs == &plan.graphs)
      plan.captured_reference_startup = reference_startup_enabled;
    plan.initialized = true;
  }
  if (inactive_eigensolver_profiling) {
    cuda_error = cudaMemsetAsync(inactive_eigensolver_profile_count, 0, sizeof(std::uint32_t),
                                 resources.stream_);
  }
  if (cuda_error == cudaSuccess && bounded_fock_class_timing) {
    cuda_error = cudaMemsetAsync(bounded_fock_class_timer_elapsed, 0,
                                 detail::kDirectQuartetShellClassCount * sizeof(std::uint64_t),
                                 resources.stream_);
  }
  if (cuda_error == cudaSuccess && bounded_fock_class_timing) {
    cuda_error = cudaMemsetAsync(bounded_fock_class_timer_launches, 0,
                                 detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t),
                                 resources.stream_);
  }
  if (cuda_error == cudaSuccess && bounded_fock_class_timing) {
    cuda_error = cudaMemsetAsync(bounded_fock_fp64_work_counts, 0,
                                 detail::kDirectQuartetShellClassCount * sizeof(unsigned long long),
                                 resources.stream_);
  }
  if (cuda_error == cudaSuccess && bounded_fock_class_timing) {
    cuda_error = cudaMemsetAsync(bounded_fock_fp32_work_counts, 0,
                                 detail::kDirectQuartetShellClassCount * sizeof(unsigned long long),
                                 resources.stream_);
  }
  if (cuda_error == cudaSuccess && split_provider_iteration) {
    std::vector<std::uint8_t> host_active(batch_size, 1U);
    ::generativeqc::solver::run_bounded_iterations(provisional_limit, [&](unsigned iteration) {
      // The existing provider fence proves completion without a new GPU sync.
      // Retain per-iteration progress even if a later expensive Fock times out.
      runtime::df_progress::Scope iteration_trace("cuda_rhf_iteration", "cuda_completed");
      cuda_error = iteration_graphs.launch_iteration(resources.stream_);
      if (cuda_error != cudaSuccess) {
        iteration_trace.finish("failed");
        return false;
      }
      status = launch_iteration_eigensolver(ordinary_eigensolver_family);
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        iteration_trace.finish("failed");
        return false;
      }
      cuda_error = iteration_graphs.launch_post_eigensolver(resources.stream_);
      if (cuda_error == cudaSuccess) {
        cuda_error = runtime::residency_memcpy_async(
            residency_execution, SourceRole::iteration, SourceSite::hf_active,
            SourcePayload::active, host_active.data(), active, batch_size * sizeof(std::uint8_t),
            cudaMemcpyDeviceToHost, resources.stream_);
      }
      if (cuda_error == cudaSuccess) {
        cuda_error =
            runtime::residency_stream_synchronize(residency_execution, SourceRole::iteration,
                                                  SourceSite::hf_active_fence, resources.stream_);
      }
      const bool still_active = std::any_of(host_active.begin(), host_active.end(),
                                            [](std::uint8_t value) { return value != 0; });
      if (cuda_error == cudaSuccess && iteration_trace.enabled()) {
        runtime::df_progress::Scope::number("completed_iteration", iteration);
        runtime::df_progress::Scope::number(
            "active_systems", std::count_if(host_active.begin(), host_active.end(),
                                            [](std::uint8_t value) { return value != 0; }));
      }
      iteration_trace.finish(cuda_error == cudaSuccess ? "completed" : "failed");
      return cuda_error == cudaSuccess && still_active;
    });
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      fill_global_failure(outputs, status);
      return outputs;
    }
  } else if (cuda_error == cudaSuccess) {
    cuda_error = iteration_graphs.launch_iteration(resources.stream_);
  }
  if (cuda_error == cudaSuccess && direct_tile_validation &&
      resources.direct_tile_validation_ != nullptr) {
    cuda_error =
        runtime::residency_stream_synchronize(residency_execution, SourceRole::oracle,
                                              SourceSite::hf_validation_fence, resources.stream_);
    DirectTileValidationRecord host_validation{};
    if (cuda_error == cudaSuccess) {
      cuda_error = runtime::residency_memcpy(residency_execution, SourceRole::oracle,
                                             SourceSite::hf_validation, SourcePayload::validation,
                                             &host_validation, resources.direct_tile_validation_,
                                             sizeof(host_validation), cudaMemcpyDeviceToHost);
    }
    if (cuda_error == cudaSuccess) {
      if (host_validation.error == kDirectTileValidationNoError) {
        std::fprintf(stderr, "direct-tile-validation error=none\n");
        std::fflush(stderr);
      } else {
        const char* error_name = "none";
        switch (static_cast<DirectTileValidationError>(host_validation.error)) {
          case DirectTileValidationError::count_exceeds_capacity:
            error_name = "count-exceeds-capacity";
            break;
          case DirectTileValidationError::pair_out_of_bounds:
            error_name = "pair-out-of-bounds";
            break;
          case DirectTileValidationError::shell_out_of_bounds:
            error_name = "shell-out-of-bounds";
            break;
          case DirectTileValidationError::tile_out_of_bounds:
            error_name = "tile-out-of-bounds";
            break;
          case DirectTileValidationError::ao_range_invalid:
            error_name = "ao-range-invalid";
            break;
          default:
            break;
        }
        std::fprintf(stderr,
                     "direct-tile-validation error=%s order=%u slot=%u tile=%u "
                     "pairs=(%u,%u) shells=(%d,%d,%d,%d) direct_nbf=%u "
                     "pair_counts=(%u,%u) ao=(%u,%u,%u,%u) count=%u capacity=%u "
                     "partition_begin=%u\n",
                     error_name, host_validation.angular_order, host_validation.slot,
                     host_validation.tile, host_validation.first_pair, host_validation.second_pair,
                     host_validation.shell[0], host_validation.shell[1], host_validation.shell[2],
                     host_validation.shell[3], host_validation.direct_nbf,
                     host_validation.first_pair_count, host_validation.second_pair_count,
                     host_validation.i, host_validation.j, host_validation.k, host_validation.l,
                     host_validation.active_tile_count, host_validation.partition_capacity,
                     host_validation.partition_begin);
        std::fflush(stderr);
      }
    }
  }
  if (cuda_error == cudaSuccess && direct_tile_validation) {
    // This mode validates descriptor structure only.  The Fock consumer was
    // intentionally skipped above, so returning a numerical SCF endpoint here
    // would turn a structural diagnostic into misleading scientific evidence.
    std::fprintf(stderr,
                 "direct-tile-validation mode=structural-only numerical-endpoint=disabled\n");
    std::fflush(stderr);
    fill_global_failure(outputs, direct_tile_validation_policy.endpoint_status);
    return outputs;
  }
  if (cuda_error == cudaSuccess && bounded_direct_count_diagnostic && bounded_direct_streaming) {
    cuda_error = runtime::residency_stream_synchronize(
        residency_execution, SourceRole::oracle, SourceSite::hf_profile_fence, resources.stream_);
    std::array<std::uint32_t, detail::kDirectQuartetShellClassCount> host_counts{};
    std::array<std::uint32_t, detail::kDirectQuartetShellClassCount> host_overflow{};
    if (cuda_error == cudaSuccess) {
      cuda_error = runtime::residency_memcpy(
          residency_execution, SourceRole::oracle, SourceSite::hf_profile,
          SourcePayload::task_counts, host_counts.data(), bounded_direct_generated_task_counts,
          host_counts.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost);
    }
    if (cuda_error == cudaSuccess) {
      cuda_error = runtime::residency_memcpy(
          residency_execution, SourceRole::oracle, SourceSite::hf_profile,
          SourcePayload::task_overflow, host_overflow.data(), bounded_direct_generated_overflow,
          host_overflow.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost);
    }
    if (cuda_error == cudaSuccess) {
      std::fprintf(stderr, "bounded-direct-count purpose=scf-fock capacity=%zu\n",
                   plan.bounded_generated_task_capacity);
      for (std::size_t kernel_index = 0; kernel_index < bounded_fock_kernel_count; ++kernel_index) {
        const generated::ShellKernelMetadata& kernel = bounded_fock_kernels[kernel_index];
        const std::uint32_t class_capacity =
            plan.bounded_generated_task_offsets[kernel.shell_class + 1U] -
            plan.bounded_generated_task_offsets[kernel.shell_class];
        std::fprintf(stderr, "  %-4s count=%u capacity=%u overflow=%u\n", kernel.name,
                     host_counts[kernel.shell_class], class_capacity,
                     host_overflow[kernel.shell_class]);
      }
      std::fflush(stderr);
    }
  }
  if (cuda_error == cudaSuccess && bounded_fock_class_timing && bounded_direct_streaming) {
    std::array<std::uint64_t, detail::kDirectQuartetShellClassCount> host_elapsed{};
    std::array<std::uint32_t, detail::kDirectQuartetShellClassCount> host_launches{};
    std::array<unsigned long long, detail::kDirectQuartetShellClassCount> host_fp64_work{};
    std::array<unsigned long long, detail::kDirectQuartetShellClassCount> host_fp32_work{};
    cuda_error = runtime::residency_memcpy_async(
        residency_execution, SourceRole::oracle, SourceSite::hf_profile,
        SourcePayload::elapsed_ticks, host_elapsed.data(), bounded_fock_class_timer_elapsed,
        host_elapsed.size() * sizeof(std::uint64_t), cudaMemcpyDeviceToHost, resources.stream_);
    if (cuda_error == cudaSuccess) {
      cuda_error = runtime::residency_memcpy_async(
          residency_execution, SourceRole::oracle, SourceSite::hf_profile,
          SourcePayload::launch_counts, host_launches.data(), bounded_fock_class_timer_launches,
          host_launches.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost, resources.stream_);
    }
    if (cuda_error == cudaSuccess) {
      cuda_error = runtime::residency_memcpy_async(
          residency_execution, SourceRole::oracle, SourceSite::hf_profile, SourcePayload::fp64_work,
          host_fp64_work.data(), bounded_fock_fp64_work_counts,
          host_fp64_work.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
          resources.stream_);
    }
    if (cuda_error == cudaSuccess) {
      cuda_error = runtime::residency_memcpy_async(
          residency_execution, SourceRole::oracle, SourceSite::hf_profile, SourcePayload::fp32_work,
          host_fp32_work.data(), bounded_fock_fp32_work_counts,
          host_fp32_work.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
          resources.stream_);
    }
    if (cuda_error == cudaSuccess) {
      cuda_error = runtime::residency_stream_synchronize(
          residency_execution, SourceRole::oracle, SourceSite::hf_profile_fence, resources.stream_);
    }
    if (cuda_error == cudaSuccess) {
      struct HostFockClassTiming {
        std::string name;
        unsigned shell_class;
        std::uint64_t elapsed_nanoseconds;
        std::uint32_t launches;
      };
      std::vector<HostFockClassTiming> timings;
      std::uint64_t total_elapsed_nanoseconds = 0U;
      // Uncovered whole-shell owners have no generated registry entry. Use
      // the common class identity so their time and work remain observable.
      const auto class_name = [](unsigned shell_class) {
        const auto pairs = detail::decode_direct_triangular_class(shell_class);
        const auto bra = detail::decode_direct_triangular_class(pairs[0]);
        const auto ket = detail::decode_direct_triangular_class(pairs[1]);
        constexpr std::string_view angular_names = "spdf";
        return std::string{angular_names[bra[0]], angular_names[bra[1]], angular_names[ket[0]],
                           angular_names[ket[1]]};
      };
      timings.reserve(host_launches.size());
      for (unsigned shell_class = 0; shell_class < host_launches.size(); ++shell_class) {
        if (host_launches[shell_class] == 0U) {
          continue;
        }
        timings.push_back({class_name(shell_class), shell_class, host_elapsed[shell_class],
                           host_launches[shell_class]});
        total_elapsed_nanoseconds += host_elapsed[shell_class];
      }
      std::sort(timings.begin(), timings.end(),
                [](const HostFockClassTiming& first, const HostFockClassTiming& second) {
                  return first.elapsed_nanoseconds > second.elapsed_nanoseconds;
                });
      std::fprintf(stderr, "bounded-direct-fock-class-profile total_gpu_ms=%.6f classes=%zu\n",
                   static_cast<double>(total_elapsed_nanoseconds) * 1.0e-6, timings.size());
      for (const HostFockClassTiming& timing : timings) {
        const double share = total_elapsed_nanoseconds == 0U
                                 ? 0.0
                                 : 100.0 * static_cast<double>(timing.elapsed_nanoseconds) /
                                       static_cast<double>(total_elapsed_nanoseconds);
        std::fprintf(stderr, "  %-4s class=%u launches=%u gpu_ms=%.6f share=%.2f%%\n",
                     timing.name.c_str(), timing.shell_class, timing.launches,
                     static_cast<double>(timing.elapsed_nanoseconds) * 1.0e-6, share);
      }
      std::fprintf(stderr, "bounded-direct-fock-precision-profile enabled=%u threshold=%.17g\n",
                   mixed_precision_fock ? 1U : 0U, mixed_precision_fock_threshold);
      for (unsigned shell_class = 0; shell_class < host_fp64_work.size(); ++shell_class) {
        if (host_fp64_work[shell_class] == 0ULL && host_fp32_work[shell_class] == 0ULL) {
          continue;
        }
        const unsigned mixed_capable =
            (host_generated_mixed_fock_shell_class_mask & (std::uint64_t{1} << shell_class)) != 0U
                ? 1U
                : 0U;
        std::fprintf(stderr,
                     "  %-4s class=%u fp64_quartets=%llu fp32_quartets=%llu mixed_capable=%u\n",
                     class_name(shell_class).c_str(), shell_class, host_fp64_work[shell_class],
                     host_fp32_work[shell_class], mixed_capable);
      }
      std::fflush(stderr);
    }
  }
  if (cuda_error != cudaSuccess) {
    fill_global_failure(outputs, cuda_status(cuda_error));
    return outputs;
  }
  if (bounded_direct_fock_only_diagnostic && bounded_direct_streaming) {
    // The isolated profile intentionally captures one Fock construction and
    // omits the eigensolve/convergence tail. Return after device timings are
    // copied so no final-Fock rebuild or analytic-force work contaminates it.
    fill_global_failure(outputs, GENERATIVEQC_STATUS_NOT_CONVERGED);
    for (auto& output : outputs) output.fock_only_diagnostic = true;
    return outputs;
  }

  // ---------------------------------------------------------------------------
  // Target-precision refinement.
  //
  // A mixed or screened Fock is only the preliminary iterative operator. Its
  // converged density is not yet a solution of the target equations. Restore
  // the original screening and precision, then reconverge from that density.
  // An item that exhausts the refinement bound
  // stays unconverged, so a noisy state is never reported as a success, and the
  // refinement cost is counted in the reported iterations.
  // ---------------------------------------------------------------------------
  std::vector<std::uint32_t> host_pre_refinement_iterations(batch_size, 0U);
  if (mixed_precision_fock || screened_reference_iterations) {
    cuda_error = runtime::residency_memcpy_async(
        residency_execution, SourceRole::iteration, SourceSite::hf_refinement,
        SourcePayload::iterations, host_pre_refinement_iterations.data(), iterations,
        batch_size * sizeof(std::uint32_t), cudaMemcpyDeviceToHost, resources.stream_);
    if (cuda_error == cudaSuccess) {
      cuda_error =
          runtime::residency_stream_synchronize(residency_execution, SourceRole::iteration,
                                                SourceSite::hf_refinement_fence, resources.stream_);
    }
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
    // Reset operator-dependent DIIS and energy state before using the target.
    // Screened reference iterations were FP64 already, but not unscreened.
    launch_enter_target_refinement_kernel(blocks_for(batch_size), threads, 0, resources.stream_,
                                          static_cast<std::int32_t>(batch_size),
                                          mixed_precision_item_census, active, converged, failed,
                                          iterations, previous_energy, energy_change, density_rms,
                                          diis_count, diis_head, screened_reference_iterations);
    std::vector<std::uint8_t> host_refinement_active(batch_size, 0U);
    cuda_error = runtime::residency_memcpy_async(
        residency_execution, SourceRole::iteration, SourceSite::hf_refinement,
        SourcePayload::active, host_refinement_active.data(), active,
        batch_size * sizeof(std::uint8_t), cudaMemcpyDeviceToHost, resources.stream_);
    if (cuda_error == cudaSuccess) {
      cuda_error =
          runtime::residency_stream_synchronize(residency_execution, SourceRole::iteration,
                                                SourceSite::hf_refinement_fence, resources.stream_);
    }
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
    // A mixed density within the reserved budget needs only a few exact
    // iterations; the full iteration bound applies so a pathological state
    // reports an honest non-convergence instead of a clamped success. Each item
    // leaves the loop on its own convergence, so a stagnating item is promoted
    // without holding back or dictating the precision of its neighbors.
    // A provisional stage consumes the same user's iteration allowance. A
    // difficult proposal can transfer to the target without doubling that cap.
    const auto refinement_limit =
        cold_screened_iterations
            ? options.max_iterations - *std::max_element(host_pre_refinement_iterations.begin(),
                                                         host_pre_refinement_iterations.end())
            : options.max_iterations;
    ::generativeqc::solver::run_bounded_iterations(refinement_limit, [&](unsigned) {
      if (std::none_of(host_refinement_active.begin(), host_refinement_active.end(),
                       [](std::uint8_t value) { return value != 0; })) {
        return false;
      }
      status = launch_iteration_pre_eigensolver(false);
      if (status == GENERATIVEQC_STATUS_SUCCESS) {
        status = launch_iteration_eigensolver(ordinary_eigensolver_family);
      }
      if (status == GENERATIVEQC_STATUS_SUCCESS) {
        status = launch_iteration_post_eigensolver(false, false);
      }
      if (status != GENERATIVEQC_STATUS_SUCCESS) return false;
      cuda_error = runtime::residency_memcpy_async(
          residency_execution, SourceRole::iteration, SourceSite::hf_refinement,
          SourcePayload::active, host_refinement_active.data(), active,
          batch_size * sizeof(std::uint8_t), cudaMemcpyDeviceToHost, resources.stream_);
      if (cuda_error == cudaSuccess) {
        cuda_error = runtime::residency_stream_synchronize(
            residency_execution, SourceRole::iteration, SourceSite::hf_refinement_fence,
            resources.stream_);
      }
      return cuda_error == cudaSuccess &&
             std::any_of(host_refinement_active.begin(), host_refinement_active.end(),
                         [](std::uint8_t value) { return value != 0; });
    });
    if (status != GENERATIVEQC_STATUS_SUCCESS || cuda_error != cudaSuccess) {
      fill_global_failure(outputs,
                          status != GENERATIVEQC_STATUS_SUCCESS ? status : cuda_status(cuda_error));
      return outputs;
    }
  }
  std::vector<unsigned long long> host_incremental_delta_build_count(batch_size, 0ULL);
  std::uint32_t post_scf_physical_fock_builds = 0;
  std::uint32_t post_scf_final_eigen_solves = 0;
  // Keep the final selection count through reference publication so diagnostics
  // can distinguish retained-Fock finalization from an explicit final rebuild.
  std::uint32_t host_final_fock_rebuild_count = static_cast<std::uint32_t>(batch_size);
  if (scf_force_ready_state) {
    // Convergence already certified the un-extrapolated physical F(P_n)
    // commutator before DIIS and RetainConvergedDensity kept P_n paired with
    // that exact operator. Publish that pair directly instead of projecting
    // another determinant and rebuilding the full operator a second time.
    launch_select_converged_kernel(blocks_for(batch_size), threads, 0, resources.stream_,
                                   static_cast<std::int32_t>(batch_size), converged, failed,
                                   active);
    // weighted_density carried the orbital frame that generated this exact
    // retained density. Publish it into the ordinary coefficient buffer before
    // that scratch is reused for the Pulay PFP product.
    launch_copy_selected_matrices_kernel(
        blocks_for(spin_matrix_elements), threads, 0, resources.stream_,
        static_cast<std::int32_t>(batch_size), static_cast<std::int32_t>(spin_count),
        static_cast<std::int32_t>(nbf), active, weighted_density, coefficients);
    cuda_error = cudaPeekAtLastError();
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
    plan.last_direct_final_state.orbital_frame_bound = true;
    if (quartet_direct) {
      // Device-tail iterations can overwrite shared compaction metadata for
      // peers that converged earlier. Refresh metadata/transforms for all
      // published final densities; this performs no J/K/Fock evaluation.
      cuda_error = launch_direct_quartet_metadata(density, false, false);
      if (cuda_error != cudaSuccess) {
        fill_global_failure(outputs, cuda_status(cuda_error));
        return outputs;
      }
    }
    runtime::df_progress::Scope trace("direct_scf_force_ready_final_state", "cuda_submission");
    plan.last_direct_final_state.physical_residual_validated = true;
    plan.last_direct_final_state.restart_same_density_generation = true;
    plan.last_direct_final_state.additional_physical_fock_builds = 0;
    plan.last_direct_final_state.additional_final_eigen_solves = 0;
    runtime::df_progress::Scope::number("additional_density_updates", 0);
    runtime::df_progress::Scope::number("additional_physical_fock_builds", 0);
    runtime::df_progress::Scope::number("additional_final_eigen_solves", 0);
    runtime::df_progress::Scope::number("additional_physical_residual_checks", 0);
    runtime::df_progress::Scope::number(
        "retained_orbital_frame_bytes",
        static_cast<std::uint64_t>(spin_matrix_elements * sizeof(double)));
    trace.finish("submitted");
  } else {
    if (reuse_converged_fock) {
      // Partition on the device because density RMS is already per-system. This
      // permits a mixed bucket: tight systems retain P_n/F(P_n), while only
      // looser systems restore P_{n+1} and execute the exact legacy rebuild.
      cuda_error =
          cudaMemsetAsync(final_fock_rebuild_count, 0, sizeof(std::uint32_t), resources.stream_);
      if (cuda_error == cudaSuccess) {
        launch_select_final_fock_rebuild_kernel(
            blocks_for(batch_size), threads, 0, resources.stream_,
            static_cast<std::int32_t>(batch_size),
            converged_fock_reuse_density_rms(options.density_tolerance), density_rms, converged,
            failed, final_fock_reuse_mask, active, final_fock_rebuild_count);
        launch_copy_selected_matrices_kernel(
            blocks_for(spin_matrix_elements), threads, 0, resources.stream_,
            static_cast<std::int32_t>(batch_size), static_cast<std::int32_t>(spin_count),
            static_cast<std::int32_t>(nbf), active, next_density, density);
        cuda_error = runtime::residency_memcpy_async(
            residency_execution, SourceRole::iteration, SourceSite::hf_final_fock_count,
            SourcePayload::final_fock_count, &host_final_fock_rebuild_count,
            final_fock_rebuild_count, sizeof(std::uint32_t), cudaMemcpyDeviceToHost,
            resources.stream_);
      }
      if (cuda_error == cudaSuccess) {
        // One post-Graph scalar fence avoids launching the expensive Fock
        // worker family when every system can reuse its retained matrix.
        cuda_error = runtime::residency_stream_synchronize(
            residency_execution, SourceRole::iteration, SourceSite::hf_final_fock_fence,
            resources.stream_);
      }
      if (cuda_error != cudaSuccess) {
        fill_global_failure(outputs, cuda_status(cuda_error));
        return outputs;
      }
      if (host_final_fock_rebuild_count != 0) {
        cuda_error = launch_fock_builder(density, false, false);
        if (cuda_error == cudaSuccess) ++post_scf_physical_fock_builds;
        if (cuda_error != cudaSuccess) {
          fill_global_failure(outputs, cuda_status(cuda_error));
          return outputs;
        }
      }
      launch_select_converged_kernel(blocks_for(batch_size), threads, 0, resources.stream_,
                                     static_cast<std::int32_t>(batch_size), converged, failed,
                                     active);
      if (quartet_direct && batch_size > 1 && host_final_fock_rebuild_count != batch_size) {
        // Later device-tail launches overwrite the shared compact quartet list
        // after an early peer converges. Recreate only density transforms,
        // shell-pair bounds, and task metadata for all final snapshots; do not
        // evaluate any two-electron integrals or modify retained Fock matrices.
        cuda_error = launch_direct_quartet_metadata(density, false, false);
        if (cuda_error != cudaSuccess) {
          fill_global_failure(outputs, cuda_status(cuda_error));
          return outputs;
        }
      }
    } else {
      launch_select_converged_kernel(blocks_for(batch_size), threads, 0, resources.stream_,
                                     static_cast<std::int32_t>(batch_size), converged, failed,
                                     active);
      cuda_error = launch_fock_builder(density, false, false);
      if (cuda_error == cudaSuccess) ++post_scf_physical_fock_builds;
      if (cuda_error != cudaSuccess) {
        fill_global_failure(outputs, cuda_status(cuda_error));
        return outputs;
      }
    }

    // Diagonalize each un-extrapolated final Fock. Tight systems consume their
    // retained P_n/F(P_n); rebuilt systems consume P_{n+1}/F(P_{n+1}). The
    // active mask now contains every converged system for common finalization.
    if (unrestricted) {
      status = multiply_spin_matrices(fock, true, false, orthogonalizer, false, temporary);
      if (status == GENERATIVEQC_STATUS_SUCCESS) {
        status = multiply_spin_matrices(orthogonalizer, false, true, temporary, true, eigensystem);
      }
      if (status == GENERATIVEQC_STATUS_SUCCESS) {
        launch_expand_spin_active_kernel(blocks_for(spin_batch_size), threads, 0, resources.stream_,
                                         static_cast<std::int32_t>(batch_size), 2, active,
                                         spin_active);
        status =
            launch_solver(resources.eigensolver_view(), ordinary_eigensolver_family,
                          static_cast<int>(nbf), static_cast<int>(spin_batch_size), eigensystem,
                          temporary, eigenvalues, lwork, solver_info, spin_active);
      }
    } else {
      status = multiply_matrices(fock, false, orthogonalizer, temporary);
      if (status == GENERATIVEQC_STATUS_SUCCESS) {
        status = multiply_matrices(orthogonalizer, true, temporary, eigensystem);
      }
      if (status == GENERATIVEQC_STATUS_SUCCESS) {
        status = launch_solver(resources.eigensolver_view(), ordinary_eigensolver_family,
                               static_cast<int>(nbf), static_cast<int>(batch_size), eigensystem,
                               temporary, eigenvalues, lwork, solver_info, active);
      }
    }
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      fill_global_failure(outputs, status);
      return outputs;
    }
    ++post_scf_final_eigen_solves;
    if (unrestricted) {
      launch_inspect_spin_solver_kernel(blocks_for(batch_size), threads, 0, resources.stream_,
                                        static_cast<std::int32_t>(batch_size), 2, solver_info,
                                        active, failed, converged);
      status =
          multiply_spin_matrices(orthogonalizer, false, false, eigensystem, true, coefficients);
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        fill_global_failure(outputs, status);
        return outputs;
      }
    } else {
      launch_inspect_solver_kernel(blocks_for(batch_size), threads, 0, resources.stream_,
                                   static_cast<std::int32_t>(batch_size), solver_info, active,
                                   failed, converged);
      status = multiply_matrices(orthogonalizer, false, eigensystem, coefficients);
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        fill_global_failure(outputs, status);
        return outputs;
      }
    }
  }

  // Build the force determinant from the already available canonical orbitals,
  // then explicitly rebuild F at that updated determinant. The
  // additional operator is real work, not elimination of the preceding final
  // build. Energy-only and detached reference exports retain their old path.
  std::uint32_t host_force_validation_count = 0;
  if (force_finalization_fallback) {
    runtime::df_progress::Scope trace("direct_force_canonicalization", "cuda_submission");
    status = build_density(coefficients, density);
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      fill_global_failure(outputs, status);
      return outputs;
    }
    cuda_error = cudaGetLastError();
    if (cuda_error == cudaSuccess) {
      cuda_error = launch_fock_builder(density, false, false);
      if (cuda_error == cudaSuccess) ++post_scf_physical_fock_builds;
    }
    if (cuda_error != cudaSuccess) {
      trace.finish("cuda_failed");
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
    status = build_commutator_residual();
    if (status == GENERATIVEQC_STATUS_SUCCESS) status = transform_convergence_residual();
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      trace.finish("residual_failed");
      fill_global_failure(outputs, status);
      return outputs;
    }
    // The rebuild-selection scalar is dead after final Fock selection. Reuse
    // it to count every tested determinant, including final-state rejections.
    cuda_error =
        cudaMemsetAsync(final_fock_rebuild_count, 0, sizeof(std::uint32_t), resources.stream_);
    // Device warm_mask is dead after initial-state admission. Reuse those
    // per-item bytes as exact audit participation flags without growing the
    // arena solely for diagnostics.
    if (cuda_error == cudaSuccess) {
      cuda_error =
          cudaMemsetAsync(warm_mask, 0, batch_size * sizeof(std::uint8_t), resources.stream_);
    }
    if (cuda_error == cudaSuccess) {
      launch_validate_force_residual_kernel(
          resources.stream_, static_cast<std::int32_t>(batch_size),
          static_cast<std::int32_t>(spin_count), static_cast<std::int32_t>(nbf),
          options.density_tolerance, residual, active, converged, final_fock_rebuild_count,
          warm_mask, options.energy_tolerance, qualified_standard_owner,
          orbital_gradient_convergence);
      cuda_error = cudaGetLastError();
    }
    if (cuda_error != cudaSuccess) {
      trace.finish("validation_failed");
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
    plan.last_direct_final_state.physical_residual_validated = true;
    plan.last_direct_final_state.restart_same_density_generation = true;
    plan.last_direct_final_state.additional_physical_fock_builds = post_scf_physical_fock_builds;
    plan.last_direct_final_state.additional_final_eigen_solves = post_scf_final_eigen_solves;
    runtime::df_progress::Scope::number("physical_fock_bucket_submissions", 1);
    runtime::df_progress::Scope::number("physical_residual_product_bucket_submissions", 4);
    trace.finish("submitted");
  }
  if (stationary_force_required) {
    // Bind eps_final to the same physical operator and determinant orbital
    // frame without projecting a new density. The off-block orbital residual
    // is already bounded by the physical commutator gate; diag(C^T F(P) C)
    // therefore supplies physical orbital energies while preserving P exactly.
    if (unrestricted) {
      status = multiply_spin_matrices(fock, true, false, coefficients, true, temporary);
      if (status == GENERATIVEQC_STATUS_SUCCESS) {
        status = multiply_spin_matrices(coefficients, true, true, temporary, true, eigensystem);
      }
    } else {
      status = multiply_matrices(fock, false, coefficients, temporary);
      if (status == GENERATIVEQC_STATUS_SUCCESS) {
        status = multiply_matrices(coefficients, true, temporary, eigensystem);
      }
    }
    if (status != GENERATIVEQC_STATUS_SUCCESS) {
      fill_global_failure(outputs, status);
      return outputs;
    }
    launch_extract_matrix_diagonals_kernel(
        blocks_for(spin_batch_size * nbf), threads, 0, resources.stream_,
        static_cast<std::int32_t>(batch_size), static_cast<std::int32_t>(spin_count),
        static_cast<std::int32_t>(nbf), active, eigensystem, eigenvalues);
    cuda_error = cudaPeekAtLastError();
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
    plan.last_direct_final_state.orbital_frame_bound = true;
    plan.last_direct_final_state.physical_orbital_energies = true;
  }

  std::optional<CudaDirectFinalSCFState> force_final_state;
  if (stationary_force_required) {
    force_final_state.emplace(CudaDirectFinalSCFState{
        &plan,
        plan.execution_generation,
        plan.execution_generation,
        plan.geometry_generation,
        1,
        plan.geometry_generation,
        plan.execution_generation,
        plan.execution_generation,
        plan.execution_generation,
        plan.execution_generation,
        1,
        1,
        1,
        1,
        options.screening_tolerance,
        static_cast<int>(options.precision_mode.value_or(GENERATIVEQC_PRECISION_FP64)),
        unrestricted,
        density,
        fock,
        coefficients,
        eigenvalues,
        occupied,
        residual,
        energy,
        active,
        resources.stream_,
        plan.last_direct_final_state,
    });
  }
  if (force_final_state.has_value() && !force_final_state->force_consumable()) {
    fill_global_failure(outputs, GENERATIVEQC_STATUS_INTERNAL_ERROR);
    return outputs;
  }
  const double* final_density =
      force_final_state.has_value() ? force_final_state->density : density;
  const double* final_fock =
      force_final_state.has_value() ? force_final_state->physical_fock : fock;

  // Select only arithmetic on the incumbent force schedule. All systems in
  // this fused bucket must be qualified; a valid final token is mandatory.
  const auto maximum_angular =
      host.shell_angular.empty()
          ? 255U
          : *std::max_element(host.shell_angular.begin(), host.shell_angular.end());
  const bool mixed_gradient =
      quartet_direct && force_final_state.has_value() &&
      std::all_of(systems.begin(), systems.end(), [&](const core::System& system) {
        return admit_application_hf_gradient(options.application_precision_budget, nbf,
                                             system.atoms.size(), maximum_angular, !unrestricted,
                                             system.ecp_terms.empty());
      });
  if (mixed_gradient) {
    device_batch.direct_force_fp32 = true;
    device_batch.direct_force_precision_work = gradient_precision_work;
    cuda_error = cudaMemsetAsync(gradient_precision_work, 0,
                                 3 * batch_size * sizeof(unsigned long long), resources.stream_);
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
  }

  // Energy and every force term consume this same P/F(P). In particular, the
  // Pulay weight below cannot switch to another canonical determinant.
  if (options.compute_forces) {
    // Resident values bypass the ordinary Fock metadata producer. Derivative
    // consumers still need the selected final density in Cartesian AO space,
    // its pair bounds, and the corresponding force-compaction inventory.
    if (phase_resident_active) {
      cuda_error = launch_direct_quartet_metadata(final_density, false, false);
      if (cuda_error != cudaSuccess) {
        fill_global_failure(outputs, cuda_status(cuda_error));
        return outputs;
      }
    }
    cuda_error = launch_direct_force_compaction();
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
    if (shell_class_profiling && quartet_direct) {
      cuda_error = cudaMemsetAsync(
          shell_class_profile, 0,
          detail::kDirectQuartetShellClassCount * sizeof(DeviceShellClassProfileEntry),
          resources.stream_);
      if (cuda_error != cudaSuccess) {
        fill_global_failure(outputs, cuda_status(cuda_error));
        return outputs;
      }
    }
    if (shell_class_profiling && quartet_direct && total_shell_quartet_tiles != 0) {
      launch_profile_active_shell_quartet_tiles_kernel(
          blocks_for(total_shell_quartet_tiles), threads, 0, resources.stream_, device_batch,
          total_shell_quartet_tiles, active_shell_quartet_tile_offsets,
          active_shell_quartet_tile_counts, active_shell_quartet_tiles, shell_class_profile);
    }
  }
  if (unrestricted) {
    launch_compute_uhf_energy_kernel(static_cast<unsigned>(batch_size), matrix_reduction_threads, 0,
                                     resources.stream_, static_cast<std::int32_t>(batch_size),
                                     static_cast<std::int32_t>(nbf), final_density, hcore,
                                     final_fock, nuclear_repulsion, active, energy);
    if (options.compute_forces) {
      // With unit spin occupations, W_sigma = P_sigma F_sigma P_sigma.
      // Iteration scratch is free here; keep the selected final P/F untouched.
      status = multiply_spin_matrices(final_density, true, false, final_fock, true, temporary);
      if (status == GENERATIVEQC_STATUS_SUCCESS) {
        status =
            multiply_spin_matrices(temporary, true, false, final_density, true, weighted_density);
      }
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        fill_global_failure(outputs, status);
        return outputs;
      }
      launch_sum_uhf_spin_matrices_kernel(blocks_for(matrix_elements), threads, 0,
                                          resources.stream_, static_cast<std::int32_t>(batch_size),
                                          static_cast<std::int32_t>(nbf), final_density, active,
                                          total_density);
      launch_sum_uhf_spin_matrices_kernel(blocks_for(matrix_elements), threads, 0,
                                          resources.stream_, static_cast<std::int32_t>(batch_size),
                                          static_cast<std::int32_t>(nbf), weighted_density, active,
                                          total_weighted_density);
    }
  } else {
    launch_compute_energy_kernel(static_cast<unsigned>(batch_size), kEnergyReductionThreads, 0,
                                 resources.stream_, static_cast<std::int32_t>(batch_size),
                                 static_cast<std::int32_t>(nbf), final_density, hcore, final_fock,
                                 nuclear_repulsion, active, energy);
    if (options.compute_forces) {
      // P = 2 C_occ C_occ^T, hence the determinant-consistent Pulay weight is
      // W = P F(P) P / 2. At stationarity this equals the canonical expression;
      // at finite residual it preserves the same P as the other force terms.
      status = multiply_matrices(final_density, false, final_fock, temporary);
      if (status == GENERATIVEQC_STATUS_SUCCESS) {
        status = multiply_matrices(temporary, false, final_density, weighted_density, 0.5);
      }
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        fill_global_failure(outputs, status);
        return outputs;
      }
    }
  }
  if (options.export_physical_reference) {
    const auto download_reference = [&]() {
      if (resident_values) {
        const auto resident_status = resident_values->audit();
        if (resident_status != GENERATIVEQC_STATUS_SUCCESS) return resident_status;
      }
      // DIIS has finished; reuse one coefficient slot for bounded diagnostics.
      launch_physical_residual_rms(resources.stream_, matrix_size, residual, diis_coefficients);
      const auto diagnostic_error = cudaPeekAtLastError();
      if (diagnostic_error != cudaSuccess) return cuda_status(diagnostic_error);
      return reference_detail::download(resources.stream_, nbf, host.occupied[0],
                                        reference_phase_peak,
                                        {overlap, hcore, fock, coefficients, density}, eigenvalues,
                                        {energy, energy_change, density_rms, diis_coefficients},
                                        converged, failed, iterations, outputs[0].scf);
    };
    bool retained_reference_rejected = false;
    try {
      outputs[0].status = download_reference();
    } catch (const reference_detail::PhysicalReferenceValidationError&) {
      if (!reuse_converged_fock || host_final_fock_rebuild_count != 0U) throw;
      // The retained P_n/F(P_n) pair had valid operator provenance, but its
      // physical-Fock eigenframe failed the stronger reference reconstruction /
      // canonicality contract. Promote the already available P_{n+1}, rebuild
      // F(P_{n+1}) once, and execute exactly the legacy finalization sequence.
      retained_reference_rejected = true;
      launch_copy_selected_matrices_kernel(
          blocks_for(spin_matrix_elements), threads, 0, resources.stream_,
          static_cast<std::int32_t>(batch_size), static_cast<std::int32_t>(spin_count),
          static_cast<std::int32_t>(nbf), active, next_density, density);
      cuda_error = launch_fock_builder(density, false, false);
      if (cuda_error == cudaSuccess) {
        ++post_scf_physical_fock_builds;
        host_final_fock_rebuild_count = 1U;
      }
      if (cuda_error != cudaSuccess) {
        fill_global_failure(outputs, cuda_status(cuda_error));
        return outputs;
      }

      status = multiply_matrices(fock, false, orthogonalizer, temporary);
      if (status == GENERATIVEQC_STATUS_SUCCESS) {
        status = multiply_matrices(orthogonalizer, true, temporary, eigensystem);
      }
      if (status == GENERATIVEQC_STATUS_SUCCESS) {
        status = launch_solver(resources.eigensolver_view(), ordinary_eigensolver_family,
                               static_cast<int>(nbf), static_cast<int>(batch_size), eigensystem,
                               temporary, eigenvalues, lwork, solver_info, active);
      }
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        fill_global_failure(outputs, status);
        return outputs;
      }
      ++post_scf_final_eigen_solves;
      launch_inspect_solver_kernel(blocks_for(batch_size), threads, 0, resources.stream_,
                                   static_cast<std::int32_t>(batch_size), solver_info, active,
                                   failed, converged);
      status = multiply_matrices(orthogonalizer, false, eigensystem, coefficients);
      if (status != GENERATIVEQC_STATUS_SUCCESS) {
        fill_global_failure(outputs, status);
        return outputs;
      }
      launch_compute_energy_kernel(static_cast<unsigned>(batch_size), kEnergyReductionThreads, 0,
                                   resources.stream_, static_cast<std::int32_t>(batch_size),
                                   static_cast<std::int32_t>(nbf), density, hcore, fock,
                                   nuclear_repulsion, active, energy);
      cuda_error = cudaPeekAtLastError();
      if (cuda_error != cudaSuccess) {
        fill_global_failure(outputs, cuda_status(cuda_error));
        return outputs;
      }
      outputs[0].status = download_reference();
    }
    if (screened_reference_iterations) {
      outputs[0].scf.precision.strict_refinement_applied = true;
      outputs[0].scf.precision.refinement_iterations = outputs[0].scf.iterations;
      outputs[0].scf.iterations += host_pre_refinement_iterations[0];
    }
    if (outputs[0].status == GENERATIVEQC_STATUS_SUCCESS) {
      const bool reused_final_physical_fock =
          reuse_converged_fock && host_final_fock_rebuild_count == 0U;
      // Reference download has independently checked F/P/C/epsilon,
      // reconstructed density, the physical commutator, F C = S C epsilon and
      // C^T F C canonicality before anything is published. Expose the final
      // operator work as ordinary SCF provenance too, not only as trace text.
      outputs[0].scf.precision.requested_mode =
          options.precision_mode.value_or(GENERATIVEQC_PRECISION_FP64);
      // Strict-FP64 reference work is fully reconstructible from the SCF
      // iteration count plus this finalization counter. A mixed candidate keeps
      // its existing conservative provenance until per-item mixed accounting is
      // exported here too.
      if (!mixed_precision_fock) {
        outputs[0].scf.precision.operator_work_counters_valid = 1U;
        outputs[0].scf.precision.effective_bits = 64U;
        outputs[0].scf.precision.strict_stage_fock_builds = outputs[0].scf.iterations;
      }
      outputs[0].scf.precision.post_scf_fock_builds = post_scf_physical_fock_builds;
      outputs[0].scf.precision.skipped_final_fock_builds = reused_final_physical_fock ? 1U : 0U;
      // Bind the complete admission to actual capacities after publication.
      // Future freeze/growth is additional storage; clears retain capacity.
      plan.reference_admitted_plan_host_bytes = hf_cuda_retained_host_numeric_bytes(plan);
      plan.reference_admitted_candidate_host_bytes = cuda_execution::host_batch_numeric_bytes(host);
      // Download has synchronized the stream. Report semantic completed work,
      // not the one-time host graph-capture calls or allocator pool rounding.
      runtime::df_progress::Scope trace("cuda_rhf_reference_completed", "cuda_completed");
      runtime::df_progress::Scope::label("final_physical_fock",
                                         reused_final_physical_fock ? "reused" : "rebuilt");
      runtime::df_progress::Scope::number("final_physical_fock_rebuilds",
                                          post_scf_physical_fock_builds);
      runtime::df_progress::Scope::number("retained_reference_rejections",
                                          retained_reference_rejected ? 1U : 0U);
      runtime::df_progress::Scope::number("ao_functions", nbf);
      runtime::df_progress::Scope::number("scf_iterations", outputs[0].scf.iterations);
      runtime::df_progress::Scope::number(
          "screened_fock_builds",
          screened_reference_iterations ? host_pre_refinement_iterations[0] : 0U);
      runtime::df_progress::Scope::number(
          "unscreened_refinement_fock_builds",
          screened_reference_iterations ? outputs[0].scf.precision.refinement_iterations : 0U);
      if (trace.enabled()) {
        char cutoff_label[32]{};
        std::snprintf(cutoff_label, sizeof(cutoff_label), "%.17g",
                      screened_reference_iterations ? iteration_screening : 0.0);
        runtime::df_progress::Scope::label("iteration_screening_tolerance", cutoff_label);
      }
      runtime::df_progress::Scope::number(
          "physical_fock_builds", outputs[0].scf.iterations + post_scf_physical_fock_builds);
      runtime::df_progress::Scope::number("resident_eri_bytes", resources.reference_eri_bytes_);
      runtime::df_progress::Scope::number("resident_eri_values_built",
                                          persistent_eri && geometry_changed ? eri_elements : 0);
      // Exact AO-orbit census, independently checked with a counting
      // contractor. Dense output still has n^4 values; contractions are folded.
      runtime::df_progress::Scope::number(
          "resident_eri_contractions",
          persistent_eri && geometry_changed ? pair_count * (pair_count + 1) / 2 : 0);
      runtime::df_progress::Scope::number("reference_peak_bytes", resources.reference_peak_bytes_);
      runtime::df_progress::Scope::number("reference_phase_peak_bytes", reference_phase_peak);
      if (resident_values)
        resident_values->observe_completed(outputs[0].scf.iterations +
                                           post_scf_physical_fock_builds);
      else {
        runtime::df_progress::Scope::label("resident_value_admission", "disabled or ineligible");
        runtime::df_progress::Scope::number("phase_resident_value_bytes", 0);
        runtime::df_progress::Scope::number("phase_resident_values_built", 0);
        runtime::df_progress::Scope::number("phase_resident_fock_actions", 0);
        runtime::df_progress::Scope::number("phase_additional_numeric_capacity_bytes", 0);
      }
      runtime::df_progress::Scope::number("quartet_direct", quartet_direct);
      runtime::df_progress::Scope::number("bounded_quartet_streaming", bounded_direct_streaming);
      runtime::df_progress::Scope::number("shell_pair_count", total_shell_pairs);
      runtime::df_progress::Scope::number(
          "shell_quartet_candidates_per_fock",
          quartet_direct && !(resident_values && resident_values->active()) ? total_shell_quartets
                                                                            : 0);
    }
    return outputs;
  }
  if (options.compute_forces) {
    cuda_error = cudaMemsetAsync(forces, 0, total_atoms * 3 * sizeof(double), resources.stream_);
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
    if (quartet_direct && !bounded_direct_streaming) {
      cuda_error = cudaMemsetAsync(persistent_force_task_heads, 0,
                                   kPersistentForceAngularOrderCount * sizeof(std::uint32_t),
                                   resources.stream_);
      if (cuda_error != cudaSuccess) {
        fill_global_failure(outputs, cuda_status(cuda_error));
        return outputs;
      }
    }
    launch_nuclear_force_kernel(blocks_for(force_coordinate_count), threads, 0, resources.stream_,
                                device_batch, active, forces);
    for (std::size_t e = 0; e < host.ecp_systems.size(); ++e) {
      std::string ecp_detail;
      const auto ecp_status =
          integrals::add_ecp_cuda(device_id, host.ecp_systems[e], resources.stream_, nullptr,
                                  (unrestricted ? total_density : final_density) + e * matrix_size,
                                  forces + 3 * host.atom_offsets[e], ecp_detail);
      if (ecp_status != GENERATIVEQC_STATUS_SUCCESS) {
        fill_global_failure(outputs, ecp_status);
        return outputs;
      }
    }
    const OneElectronWeightView weights{unrestricted ? total_weighted_density : weighted_density,
                                        unrestricted ? total_density : final_density,
                                        unrestricted ? total_density : final_density,
                                        -1.0,
                                        1.0,
                                        1.0};
    cuda_error = launch_generated_one_electron_gradient(
        one_electron_view(device_batch,
                          *std::max_element(host.shell_angular.begin(), host.shell_angular.end())),
        ao_pair_first, ao_pair_second, pair_count, weights, active,
        cuda_policy::one_electron_derivative_mapping_requested(), -1.0, forces, resources.stream_);
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
  }
  // ssss force mathematics is compiler-owned, but executes on the already-qualified
  // native scheduler. Keep the standalone generated task consumer out of the
  // production queue because materializing a second task stream regresses endpoints.
  const std::uint64_t ssss_shell_class_mask = std::uint64_t{1} << kSsssShellClass;
  const std::uint64_t available_generated_force_mask = generated::enabled_shell_class_mask() &
                                                       host_present_shell_class_mask &
                                                       ~ssss_shell_class_mask;
  // Do not build a second class queue for an opted-in topology too small to
  // fill one persistent worker round per force class. The threshold follows
  // actual work and the resource-derived worker grid, never a GPU/molecule name.
  // Larger materialized and all bounded plans retain generated force consumers.
  const generated::ForceExecutionPolicy& force_policy = generated::selected_force_policy();
  const bool small_work_angular_force =
      force_policy.small_work_angular_queue && !bounded_direct_streaming &&
      cuda_policy::force_prefers_angular_queue(total_shell_quartets, available_generated_force_mask,
                                               plan.persistent_quartet_worker_blocks);
  const std::uint64_t explicit_generated_force_shell_class_mask =
      small_work_angular_force ? 0U : available_generated_force_mask;
  // Fock-only AOT entries (currently psss) are deliberately not added to the
  // force queue. The force dispatcher is a separate registry and returns
  // ``cudaErrorNotSupported`` for classes without a validated force consumer.
  const bool bounded_resident_psss_force_enabled =
      bounded_direct_streaming && plan.resident_psss_task_count != 0U &&
      plan.resident_psss_bra_primitive_pairs != 0U &&
      plan.resident_psss_bra_primitive_pairs <= kResidentPsssMaximumBraPrimitivePairs;
  const std::uint64_t bounded_native_paged_force_shell_class_mask =
      (bounded_direct_streaming
           ? host_present_shell_class_mask & kBoundedNativePagedForceShellClassMask &
                 ~explicit_generated_force_shell_class_mask
           : 0U) &
      ~(bounded_resident_psss_force_enabled ? (std::uint64_t{1} << kPsssShellClass) : 0U);
  // Only the force registry can authorize a generated force consumer. Portable
  // profiles also contain Fock-only classes, which must remain visible to the
  // bounded correctness fallback. dddd is the sole Fock-advertised exception:
  // launch_bounded_native_force below owns its independent native derivative.
  const std::uint64_t selected_force_shell_class_mask =
      (explicit_generated_force_shell_class_mask |
       (bounded_direct_streaming ? generated::enabled_fock_shell_class_mask() & kDdddShellClassMask
                                 : 0U)) &
      host_present_shell_class_mask;
  const std::uint64_t native_streaming_force_shell_class_mask =
      bounded_direct_streaming ? selected_force_shell_class_mask & kDdddShellClassMask &
                                     ~explicit_generated_force_shell_class_mask
                               : 0U;
  const std::uint64_t generated_shell_class_mask =
      selected_force_shell_class_mask & ~native_streaming_force_shell_class_mask;
  const std::uint64_t generated_queued_force_shell_class_mask = generated_shell_class_mask;
  // Whole-task and subgroup-task workers use page-local primitive signatures
  // before advancing independent quartets in warp lockstep. Keep those exact
  // classes out of the unsorted first/retry arenas and route them through the
  // same bounded page stream used by their generated consumers.
  const std::uint64_t bounded_paged_force_shell_class_mask =
      bounded_direct_streaming
          ? generated_queued_force_shell_class_mask & kBoundedForceSignatureShellClassMask
          : 0U;
  const std::uint64_t bounded_first_wave_force_shell_class_mask =
      generated_queued_force_shell_class_mask & ~bounded_paged_force_shell_class_mask;
  // Count diagnostics intentionally materialize every class through the
  // pre-paging queue. Production keeps only classes outside the page
  // mask there; the remaining classes use disjoint exact pages.
  const std::uint64_t bounded_force_legacy_queue_shell_class_mask =
      bounded_direct_count_diagnostic ? generated_queued_force_shell_class_mask
                                      : bounded_first_wave_force_shell_class_mask;
  const std::uint64_t covered_force_shell_class_mask =
      generated_shell_class_mask | native_streaming_force_shell_class_mask |
      bounded_native_paged_force_shell_class_mask |
      (bounded_resident_psss_force_enabled ? (std::uint64_t{1} << kPsssShellClass) : 0U);
  const std::uint64_t uncovered_force_shell_class_mask =
      host_present_shell_class_mask & ~covered_force_shell_class_mask;
  // Only an explicit bounded-force ownership contract can forbid the existing
  // correctness fallback. Profile labels do not establish that contract, and
  // explicit AOT class filters remain diagnostic/oracle controls.
  const std::uint64_t unexpected_spd_fallback_mask =
      uncovered_force_shell_class_mask & kCanonicalSpdShellClassMask;
  if (cuda_policy::bounded_force_coverage_rejected(
          options.compute_forces, force_policy.require_bounded_spd_coverage,
          bounded_direct_streaming, aot_shell_class_selection_override_requested(),
          unexpected_spd_fallback_mask)) {
    fill_global_failure(outputs, cuda_status(cudaErrorNotSupported));
    return outputs;
  }
  std::size_t bounded_force_kernel_count = 0;
  const generated::ShellKernelMetadata* bounded_force_kernels =
      generated::selected_shell_kernels(bounded_force_kernel_count);
  const auto launch_bounded_generated_force = [&](bool is_unrestricted,
                                                  DirectScreeningPurpose purpose,
                                                  const double* quartet_density) -> cudaError_t {
    // The count diagnostic is also used to compare the pre-paging generated
    // queue against the exact page consumer.  In that mode every selected
    // generated class must enter the legacy queue, including classes that
    // production would route through the signature-paged stream; otherwise
    // the diagnostic silently omits the very class under investigation.
    cudaError_t error = cudaMemsetAsync(
        bounded_direct_generated_task_counts, 0,
        detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t), resources.stream_);
    if (error != cudaSuccess) return error;
    error = cudaMemsetAsync(
        bounded_direct_generated_overflow, bounded_force_kernel_count == 0 ? 1 : 0,
        detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t), resources.stream_);
    if (error != cudaSuccess || bounded_force_kernel_count == 0) return error;
    if (bounded_force_legacy_queue_shell_class_mask == 0U) return cudaSuccess;
    error =
        cudaMemsetAsync(bounded_direct_cursor, 0, sizeof(unsigned long long), resources.stream_);
    if (error != cudaSuccess) return error;
#define GENERATIVEQC_LAUNCH_BOUNDED_GENERATED_FORCE(unrestricted_value, purpose_value,             \
                                                    task_offsets, selected_classes, selected_any)  \
  launch_compact_bounded_generated_tasks_kernel(                                                   \
      unrestricted_value, purpose_value, plan.persistent_quartet_worker_blocks,                    \
      kBoundedDirectThreads, 0, resources.stream_, device_batch, options.screening_tolerance,      \
      shell_pair_bounds, shell_pair_density_bounds, bounded_direct_shell_pair_order,               \
      bounded_direct_shell_pair_block_bounds, bounded_direct_system_density_bounds, active,        \
      nullptr, bounded_force_legacy_queue_shell_class_mask, 0U, selected_classes, selected_any,    \
      bounded_direct_cursor, bounded_direct_generated_tasks, bounded_direct_generated_task_counts, \
      task_offsets, bounded_direct_generated_overflow)
    if (is_unrestricted) {
      if (purpose == DirectScreeningPurpose::Force) {
        GENERATIVEQC_LAUNCH_BOUNDED_GENERATED_FORCE(true, DirectScreeningPurpose::Force,
                                                    bounded_direct_generated_task_offsets, nullptr,
                                                    nullptr);
      } else {
        GENERATIVEQC_LAUNCH_BOUNDED_GENERATED_FORCE(true, DirectScreeningPurpose::Fock,
                                                    bounded_direct_generated_task_offsets, nullptr,
                                                    nullptr);
      }
    } else if (purpose == DirectScreeningPurpose::Force) {
      GENERATIVEQC_LAUNCH_BOUNDED_GENERATED_FORCE(false, DirectScreeningPurpose::Force,
                                                  bounded_direct_generated_task_offsets, nullptr,
                                                  nullptr);
    } else {
      GENERATIVEQC_LAUNCH_BOUNDED_GENERATED_FORCE(false, DirectScreeningPurpose::Fock,
                                                  bounded_direct_generated_task_offsets, nullptr,
                                                  nullptr);
    }
    error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
    launch_prepare_bounded_generated_retry_kernel(
        1, 1, 0, resources.stream_,
        static_cast<std::uint32_t>(plan.bounded_generated_task_capacity),
        bounded_direct_generated_task_offsets, bounded_direct_generated_task_counts,
        bounded_direct_generated_task_heads, bounded_direct_generated_overflow,
        bounded_direct_generated_retry_mask, bounded_direct_generated_retry_task_offsets,
        bounded_direct_generated_retry_any, bounded_direct_count_diagnostic);
    error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
    if (bounded_direct_count_diagnostic) {
      std::array<std::uint32_t, detail::kDirectQuartetShellClassCount> host_counts{};
      std::array<std::uint32_t, detail::kDirectQuartetShellClassCount> host_overflow{};
      error = runtime::residency_memcpy_async(
          residency_execution, SourceRole::oracle, SourceSite::hf_profile,
          SourcePayload::task_counts, host_counts.data(), bounded_direct_generated_task_counts,
          host_counts.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost, resources.stream_);
      if (error == cudaSuccess) {
        error = runtime::residency_memcpy_async(
            residency_execution, SourceRole::oracle, SourceSite::hf_profile,
            SourcePayload::task_overflow, host_overflow.data(), bounded_direct_generated_overflow,
            host_overflow.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost,
            resources.stream_);
      }
      if (error == cudaSuccess) {
        error =
            runtime::residency_stream_synchronize(residency_execution, SourceRole::oracle,
                                                  SourceSite::hf_profile_fence, resources.stream_);
      }
      if (error != cudaSuccess) return error;
      std::fprintf(stderr, "bounded-direct-count purpose=%s capacity=%zu\n",
                   purpose == DirectScreeningPurpose::Force ? "force" : "fock",
                   plan.bounded_generated_task_capacity);
      for (std::size_t kernel_index = 0; kernel_index < bounded_force_kernel_count;
           ++kernel_index) {
        const generated::ShellKernelMetadata& kernel = bounded_force_kernels[kernel_index];
        if ((bounded_force_legacy_queue_shell_class_mask &
             (std::uint64_t{1} << kernel.shell_class)) == 0U) {
          continue;
        }
        const std::uint32_t class_capacity =
            plan.bounded_generated_task_offsets[kernel.shell_class + 1U] -
            plan.bounded_generated_task_offsets[kernel.shell_class];
        std::fprintf(stderr, "  %-4s count=%u capacity=%u overflow=%u\n", kernel.name,
                     host_counts[kernel.shell_class], class_capacity,
                     host_overflow[kernel.shell_class]);
      }
      std::fflush(stderr);
      return cudaSuccess;
    }
    const auto consume_generated_wave = [&](const std::uint32_t* task_offsets) -> cudaError_t {
      for (std::size_t kernel_index = 0; kernel_index < bounded_force_kernel_count;
           ++kernel_index) {
        const unsigned shell_class = bounded_force_kernels[kernel_index].shell_class;
        if ((bounded_force_legacy_queue_shell_class_mask & (std::uint64_t{1} << shell_class)) ==
            0U) {
          continue;
        }
        if (shell_class_profiling) {
          launch_profile_bounded_generated_tasks_kernel(
              plan.persistent_quartet_worker_blocks, threads, 0, resources.stream_, device_batch,
              bounded_direct_generated_tasks, task_offsets + shell_class,
              bounded_direct_generated_task_counts + shell_class, shell_class_profile);
          cudaError_t profile_error = cudaPeekAtLastError();
          if (profile_error != cudaSuccess) return profile_error;
        }
        cudaError_t launch_error = generated::launch_shell_class(
            shell_class, resources.stream_, is_unrestricted, plan.persistent_quartet_worker_blocks,
            bounded_direct_generated_tasks, task_offsets + shell_class,
            device_batch.shell_pair_primitive_offsets, device_batch.shell_primitive_pairs,
            device_batch.direct_ao_coefficients, device_batch.positions,
            options.screening_tolerance, schwarz_bounds, quartet_density, forces,
            bounded_direct_generated_task_counts + shell_class,
            bounded_direct_generated_task_heads + shell_class);
        if (launch_error != cudaSuccess) return launch_error;
      }
      return cudaSuccess;
    };
    error = consume_generated_wave(bounded_direct_generated_task_offsets);
    if (error != cudaSuccess) return error;
    error = cudaMemsetAsync(bounded_direct_generated_task_counts, 0,
                            detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t),
                            resources.stream_);
    if (error == cudaSuccess) {
      error = cudaMemsetAsync(bounded_direct_generated_overflow, 0,
                              detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t),
                              resources.stream_);
    }
    if (error == cudaSuccess) {
      error =
          cudaMemsetAsync(bounded_direct_cursor, 0, sizeof(unsigned long long), resources.stream_);
    }
    if (error != cudaSuccess) return error;
    if (is_unrestricted) {
      if (purpose == DirectScreeningPurpose::Force) {
        GENERATIVEQC_LAUNCH_BOUNDED_GENERATED_FORCE(
            true, DirectScreeningPurpose::Force, bounded_direct_generated_retry_task_offsets,
            bounded_direct_generated_retry_mask, bounded_direct_generated_retry_any);
      } else {
        GENERATIVEQC_LAUNCH_BOUNDED_GENERATED_FORCE(
            true, DirectScreeningPurpose::Fock, bounded_direct_generated_retry_task_offsets,
            bounded_direct_generated_retry_mask, bounded_direct_generated_retry_any);
      }
    } else if (purpose == DirectScreeningPurpose::Force) {
      GENERATIVEQC_LAUNCH_BOUNDED_GENERATED_FORCE(
          false, DirectScreeningPurpose::Force, bounded_direct_generated_retry_task_offsets,
          bounded_direct_generated_retry_mask, bounded_direct_generated_retry_any);
    } else {
      GENERATIVEQC_LAUNCH_BOUNDED_GENERATED_FORCE(
          false, DirectScreeningPurpose::Fock, bounded_direct_generated_retry_task_offsets,
          bounded_direct_generated_retry_mask, bounded_direct_generated_retry_any);
    }
#undef GENERATIVEQC_LAUNCH_BOUNDED_GENERATED_FORCE
    error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
    launch_normalize_bounded_generated_task_counts_kernel(
        blocks_for(detail::kDirectQuartetShellClassCount), threads, 0, resources.stream_,
        bounded_direct_generated_retry_task_offsets, bounded_direct_generated_task_counts,
        bounded_direct_generated_task_heads, bounded_direct_generated_overflow, false);
    error = cudaPeekAtLastError();
    return error == cudaSuccess
               ? consume_generated_wave(bounded_direct_generated_retry_task_offsets)
               : error;
  };
  const auto launch_bounded_overflow_force = [&](bool is_unrestricted,
                                                 DirectScreeningPurpose purpose,
                                                 const double* quartet_density) -> cudaError_t {
    // This routine is the normal force queue, despite the historical
    // ``overflow`` name.  Every generated force class is enumerated exactly
    // once in disjoint candidate pages; the optional signature pass only
    // changes task order within a page for lockstep consumers.
    for (std::size_t kernel_index = 0; kernel_index < bounded_force_kernel_count; ++kernel_index) {
      const unsigned shell_class = bounded_force_kernels[kernel_index].shell_class;
      if ((generated_queued_force_shell_class_mask & (std::uint64_t{1} << shell_class)) == 0U) {
        continue;
      }
      if ((bounded_force_legacy_queue_shell_class_mask & (std::uint64_t{1} << shell_class)) != 0U) {
        // The pre-paging queue already consumed this class; keep the paged
        // stream disjoint so a force quartet is never evaluated twice.
        continue;
      }
      unsigned high_pair_class = 0U;
      while ((high_pair_class + 1U) * (high_pair_class + 2U) / 2U <= shell_class) {
        ++high_pair_class;
      }
      const unsigned low_pair_class = shell_class - high_pair_class * (high_pair_class + 1U) / 2U;
      const std::uint32_t page_capacity =
          static_cast<std::uint32_t>(plan.bounded_generated_task_capacity);
      if (page_capacity == 0U) return cudaErrorInvalidValue;
      const bool signature_paged =
          (bounded_paged_force_shell_class_mask & (std::uint64_t{1} << shell_class)) != 0U;
      const std::uint64_t page_domain =
          bounded_generated_page_range(plan.bounded_stream_pair_class_offsets, plan.batch_size,
                                       high_pair_class, low_pair_class, 0U, page_capacity)
              .candidate_count;
      for (std::uint64_t page_begin = 0U; page_begin < page_domain; page_begin += page_capacity) {
        const BoundedGeneratedPageRange page_range = bounded_generated_page_range(
            plan.bounded_stream_pair_class_offsets, plan.batch_size, high_pair_class,
            low_pair_class, page_begin, page_capacity);
        if (page_range.bra_begin >= page_range.bra_end) continue;
        cudaError_t error = cudaMemsetAsync(bounded_direct_generated_task_counts + shell_class, 0,
                                            sizeof(std::uint32_t), resources.stream_);
        if (error == cudaSuccess) {
          error = cudaMemsetAsync(bounded_direct_generated_task_heads + shell_class, 0,
                                  sizeof(std::uint32_t), resources.stream_);
        }
        if (error == cudaSuccess) {
          error = cudaMemsetAsync(bounded_direct_generated_retry_task_offsets + shell_class, 0,
                                  sizeof(std::uint32_t), resources.stream_);
        }
        if (error == cudaSuccess && signature_paged) {
          error = cudaMemsetAsync(bounded_force_signature_counts, 0,
                                  kBoundedForceSignatureBucketCount * sizeof(std::uint32_t),
                                  resources.stream_);
        }
        if (error != cudaSuccess) return error;
        const auto compact_page = [&](std::uint32_t* signature_counts,
                                      const std::uint32_t* signature_offsets,
                                      bool force_execution) -> cudaError_t {
#define GENERATIVEQC_COMPACT_EXACT_OVERFLOW_FORCE(unrestricted_value, purpose_value)              \
  launch_compact_bounded_exact_class_force_wave_kernel(                                           \
      unrestricted_value, purpose_value, plan.persistent_quartet_worker_blocks,                   \
      kBoundedDirectThreads, 0, resources.stream_, device_batch, bounded_stream_topology,         \
      shell_class, high_pair_class, low_pair_class, options.screening_tolerance, page_begin,      \
      page_capacity, page_range.bra_begin, page_range.bra_end, high_pair_class == low_pair_class, \
      bounded_direct_generated_tasks, bounded_direct_generated_task_counts + shell_class,         \
      bounded_direct_generated_task_heads + shell_class, bounded_direct_generated_overflow,       \
      force_execution, signature_counts, signature_offsets)
          if (is_unrestricted) {
            if (purpose == DirectScreeningPurpose::Force) {
              GENERATIVEQC_COMPACT_EXACT_OVERFLOW_FORCE(true, DirectScreeningPurpose::Force);
            } else {
              GENERATIVEQC_COMPACT_EXACT_OVERFLOW_FORCE(true, DirectScreeningPurpose::Fock);
            }
          } else if (purpose == DirectScreeningPurpose::Force) {
            GENERATIVEQC_COMPACT_EXACT_OVERFLOW_FORCE(false, DirectScreeningPurpose::Force);
          } else {
            GENERATIVEQC_COMPACT_EXACT_OVERFLOW_FORCE(false, DirectScreeningPurpose::Fock);
          }
#undef GENERATIVEQC_COMPACT_EXACT_OVERFLOW_FORCE
          return cudaPeekAtLastError();
        };
        if (signature_paged) {
          // Count and scatter the same exact candidate page without host
          // readback. The second scan trades a small compaction cost for
          // primitive-uniform batches across all lockstep force workers.
          error = compact_page(bounded_force_signature_counts, nullptr, true);
          if (error == cudaSuccess) {
            launch_scan_bounded_force_signature_counts_kernel(
                kBoundedForceSignatureScanBlockCount, kBoundedForceSignatureScanThreads, 0,
                resources.stream_, bounded_force_signature_counts, bounded_force_signature_offsets,
                bounded_force_signature_block_offsets);
            error = cudaPeekAtLastError();
          }
          if (error == cudaSuccess) {
            launch_prefix_bounded_force_signature_blocks_kernel(
                1, kBoundedForceSignatureScanThreads, 0, resources.stream_,
                bounded_force_signature_offsets, bounded_force_signature_block_offsets,
                bounded_direct_generated_task_counts + shell_class);
            error = cudaPeekAtLastError();
          }
          if (error == cudaSuccess) {
            error = cudaMemsetAsync(bounded_direct_generated_task_heads + shell_class, 0,
                                    sizeof(std::uint32_t), resources.stream_);
          }
          if (error == cudaSuccess) {
            error =
                compact_page(bounded_force_signature_counts, bounded_force_signature_offsets, true);
          }
        } else {
          error = compact_page(nullptr, nullptr, false);
        }
        if (error == cudaSuccess) {
          error = cudaMemsetAsync(bounded_direct_generated_task_heads + shell_class, 0,
                                  sizeof(std::uint32_t), resources.stream_);
        }
        if (error != cudaSuccess) return error;
        if (shell_class_profiling) {
          launch_profile_bounded_generated_tasks_kernel(
              plan.persistent_quartet_worker_blocks, threads, 0, resources.stream_, device_batch,
              bounded_direct_generated_tasks,
              bounded_direct_generated_retry_task_offsets + shell_class,
              bounded_direct_generated_task_counts + shell_class, shell_class_profile);
          error = cudaPeekAtLastError();
          if (error != cudaSuccess) return error;
        }
        error = generated::launch_shell_class(
            shell_class, resources.stream_, is_unrestricted, plan.persistent_quartet_worker_blocks,
            bounded_direct_generated_tasks,
            bounded_direct_generated_retry_task_offsets + shell_class,
            device_batch.shell_pair_primitive_offsets, device_batch.shell_primitive_pairs,
            device_batch.direct_ao_coefficients, device_batch.positions,
            options.screening_tolerance, schwarz_bounds, quartet_density, forces,
            bounded_direct_generated_task_counts + shell_class,
            bounded_direct_generated_task_heads + shell_class);
        if (error != cudaSuccess) return error;
      }
    }
    return cudaSuccess;
  };
  const auto launch_bounded_native_force = [&](bool is_unrestricted, DirectScreeningPurpose purpose,
                                               const double* quartet_density) -> cudaError_t {
    if ((native_streaming_force_shell_class_mask & kDdddShellClassMask) == 0U) {
      return cudaSuccess;
    }
    cudaError_t error = cudaMemsetAsync(bounded_direct_generated_task_heads + kDdddShellClass, 0,
                                        sizeof(std::uint32_t), resources.stream_);
    if (error != cudaSuccess) return error;
#define GENERATIVEQC_LAUNCH_NATIVE_DDDD_FORCE(unrestricted_value, purpose_value)                  \
  launch_bounded_direct_dddd_streaming_kernel(                                                    \
      unrestricted_value, purpose_value, true, plan.persistent_quartet_worker_blocks,             \
      detail::kDirectQuartetThreads, 0, resources.stream_, device_batch, bounded_stream_topology, \
      options.screening_tolerance, schwarz_bounds, quartet_density, active, forces,               \
      bounded_direct_generated_task_heads + kDdddShellClass,                                      \
      shell_class_profiling ? shell_class_profile : nullptr, nullptr)
    if (is_unrestricted) {
      if (purpose == DirectScreeningPurpose::Force) {
        GENERATIVEQC_LAUNCH_NATIVE_DDDD_FORCE(true, DirectScreeningPurpose::Force);
      } else {
        GENERATIVEQC_LAUNCH_NATIVE_DDDD_FORCE(true, DirectScreeningPurpose::Fock);
      }
    } else if (purpose == DirectScreeningPurpose::Force) {
      GENERATIVEQC_LAUNCH_NATIVE_DDDD_FORCE(false, DirectScreeningPurpose::Force);
    } else {
      GENERATIVEQC_LAUNCH_NATIVE_DDDD_FORCE(false, DirectScreeningPurpose::Fock);
    }
#undef GENERATIVEQC_LAUNCH_NATIVE_DDDD_FORCE
    return cudaPeekAtLastError();
  };
  const auto launch_bounded_generic_force = [&](bool is_unrestricted,
                                                DirectScreeningPurpose purpose,
                                                const double* quartet_density) -> cudaError_t {
    if (uncovered_force_shell_class_mask == 0U) return cudaSuccess;
    // The generated/native routes above cover the common classes.  Keep the
    // remaining exact classes correct with the bounded runtime dispatcher,
    // rather than rejecting an otherwise valid large-AO force calculation.
    // Zero the generated-overflow state so an earlier diagnostic page cannot
    // make a covered class look like an uncovered fallback candidate.
    cudaError_t error = cudaMemsetAsync(
        bounded_direct_generated_overflow, 0,
        detail::kDirectQuartetShellClassCount * sizeof(std::uint32_t), resources.stream_);
    if (error == cudaSuccess) {
      error =
          cudaMemsetAsync(bounded_direct_cursor, 0, sizeof(unsigned long long), resources.stream_);
    }
    if (error != cudaSuccess) return error;
    if (is_unrestricted && purpose == DirectScreeningPurpose::Force) {
      launch_bounded_direct_shell_quartet_kernel(
          true, DirectScreeningPurpose::Force, plan.persistent_quartet_worker_blocks,
          kBoundedDirectThreads, 0, resources.stream_, device_batch, options.screening_tolerance,
          shell_pair_bounds, shell_pair_density_bounds, bounded_direct_shell_pair_order,
          bounded_direct_shell_pair_block_bounds, bounded_direct_system_density_bounds, nullptr,
          covered_force_shell_class_mask, bounded_direct_generated_overflow, schwarz_bounds,
          quartet_density, active, forces, bounded_direct_cursor,
          shell_class_profiling ? shell_class_profile : nullptr);
    } else if (!is_unrestricted && purpose == DirectScreeningPurpose::Force) {
      launch_bounded_direct_shell_quartet_kernel(
          false, DirectScreeningPurpose::Force, plan.persistent_quartet_worker_blocks,
          kBoundedDirectThreads, 0, resources.stream_, device_batch, options.screening_tolerance,
          shell_pair_bounds, shell_pair_density_bounds, bounded_direct_shell_pair_order,
          bounded_direct_shell_pair_block_bounds, bounded_direct_system_density_bounds, nullptr,
          covered_force_shell_class_mask, bounded_direct_generated_overflow, schwarz_bounds,
          quartet_density, active, forces, bounded_direct_cursor,
          shell_class_profiling ? shell_class_profile : nullptr);
    } else if (is_unrestricted) {
      launch_bounded_direct_shell_quartet_kernel(
          true, DirectScreeningPurpose::Fock, plan.persistent_quartet_worker_blocks,
          kBoundedDirectThreads, 0, resources.stream_, device_batch, options.screening_tolerance,
          shell_pair_bounds, shell_pair_density_bounds, bounded_direct_shell_pair_order,
          bounded_direct_shell_pair_block_bounds, bounded_direct_system_density_bounds, nullptr,
          covered_force_shell_class_mask, bounded_direct_generated_overflow, schwarz_bounds,
          quartet_density, active, forces, bounded_direct_cursor,
          shell_class_profiling ? shell_class_profile : nullptr);
    } else {
      launch_bounded_direct_shell_quartet_kernel(
          false, DirectScreeningPurpose::Fock, plan.persistent_quartet_worker_blocks,
          kBoundedDirectThreads, 0, resources.stream_, device_batch, options.screening_tolerance,
          shell_pair_bounds, shell_pair_density_bounds, bounded_direct_shell_pair_order,
          bounded_direct_shell_pair_block_bounds, bounded_direct_system_density_bounds, nullptr,
          covered_force_shell_class_mask, bounded_direct_generated_overflow, schwarz_bounds,
          quartet_density, active, forces, bounded_direct_cursor,
          shell_class_profiling ? shell_class_profile : nullptr);
    }
    return cudaPeekAtLastError();
  };
  const auto launch_bounded_paged_native_force = [&](bool is_unrestricted,
                                                     DirectScreeningPurpose purpose,
                                                     const double* quartet_density) -> cudaError_t {
    const std::uint64_t native_mask = bounded_native_paged_force_shell_class_mask;
    if (native_mask == 0U) return cudaSuccess;
    const std::uint32_t page_capacity =
        static_cast<std::uint32_t>(plan.bounded_generated_task_capacity);
    if (page_capacity == 0U) return cudaErrorInvalidValue;
    for (unsigned shell_class = kSsssShellClass; shell_class <= kPsssShellClass; ++shell_class) {
      if ((native_mask & (std::uint64_t{1} << shell_class)) == 0U) {
        continue;
      }
      const unsigned high_pair_class = shell_class == kSsssShellClass ? 0U : 1U;
      const unsigned low_pair_class = shell_class == kSsssShellClass ? 0U : 0U;
      const std::uint64_t page_domain =
          bounded_generated_page_range(plan.bounded_stream_pair_class_offsets, plan.batch_size,
                                       high_pair_class, low_pair_class, 0U, page_capacity)
              .candidate_count;
      for (std::uint64_t page_begin = 0U; page_begin < page_domain; page_begin += page_capacity) {
        const BoundedGeneratedPageRange page_range = bounded_generated_page_range(
            plan.bounded_stream_pair_class_offsets, plan.batch_size, high_pair_class,
            low_pair_class, page_begin, page_capacity);
        if (page_range.bra_begin >= page_range.bra_end) continue;
        cudaError_t error = cudaMemsetAsync(bounded_direct_generated_task_heads + shell_class, 0,
                                            sizeof(std::uint32_t), resources.stream_);
        if (error != cudaSuccess) return error;
#define GENERATIVEQC_LAUNCH_BOUNDED_NATIVE_PAGE(unrestricted_value, purpose_value)                \
  launch_contract_bounded_exact_low_order_force_page_kernel(                                      \
      unrestricted_value, purpose_value, plan.persistent_quartet_worker_blocks,                   \
      kBoundedDirectThreads, 0, resources.stream_, device_batch, bounded_stream_topology,         \
      shell_class, high_pair_class, low_pair_class, options.screening_tolerance, page_begin,      \
      page_capacity, page_range.bra_begin, page_range.bra_end, high_pair_class == low_pair_class, \
      schwarz_bounds, quartet_density, forces, bounded_direct_generated_task_heads + shell_class, \
      shell_class_profiling ? shell_class_profile : nullptr)
        if (purpose == DirectScreeningPurpose::Force) {
          if (is_unrestricted) {
            GENERATIVEQC_LAUNCH_BOUNDED_NATIVE_PAGE(true, DirectScreeningPurpose::Force);
          } else {
            GENERATIVEQC_LAUNCH_BOUNDED_NATIVE_PAGE(false, DirectScreeningPurpose::Force);
          }
        } else {
          if (is_unrestricted) {
            GENERATIVEQC_LAUNCH_BOUNDED_NATIVE_PAGE(true, DirectScreeningPurpose::Fock);
          } else {
            GENERATIVEQC_LAUNCH_BOUNDED_NATIVE_PAGE(false, DirectScreeningPurpose::Fock);
          }
        }
#undef GENERATIVEQC_LAUNCH_BOUNDED_NATIVE_PAGE
        error = cudaPeekAtLastError();
        if (error != cudaSuccess) return error;
      }
    }
    return cudaSuccess;
  };
  const auto launch_bounded_resident_psss_force =
      [&](bool is_unrestricted, DirectScreeningPurpose purpose,
          const double* quartet_density) -> cudaError_t {
    if (!bounded_resident_psss_force_enabled) return cudaSuccess;
    const bool use_force_screening = purpose == DirectScreeningPurpose::Force;
    if (is_unrestricted) {
      launch_two_electron_force_psss_resident_bra_kernel(
          true, static_cast<unsigned>(plan.resident_psss_task_count), kResidentPsssThreads,
          plan.resident_psss_bra_primitive_pairs * sizeof(PrimitivePairData), resources.stream_,
          device_batch, psss_resident_tasks, psss_resident_ket_pairs, plan.resident_psss_task_count,
          options.screening_tolerance, shell_pair_bounds, shell_pair_density_bounds,
          use_force_screening, schwarz_bounds, quartet_density, active, forces,
          generated_shell_class_mask);
    } else {
      launch_two_electron_force_psss_resident_bra_kernel(
          false, static_cast<unsigned>(plan.resident_psss_task_count), kResidentPsssThreads,
          plan.resident_psss_bra_primitive_pairs * sizeof(PrimitivePairData), resources.stream_,
          device_batch, psss_resident_tasks, psss_resident_ket_pairs, plan.resident_psss_task_count,
          options.screening_tolerance, shell_pair_bounds, shell_pair_density_bounds,
          use_force_screening, schwarz_bounds, quartet_density, active, forces,
          generated_shell_class_mask);
    }
    return cudaPeekAtLastError();
  };
  const auto launch_bounded_force = [&](bool is_unrestricted, DirectScreeningPurpose purpose,
                                        const double* quartet_density) -> cudaError_t {
    // Bounded production execution is class-specific by construction. The
    // generated/native routes handle the common classes; any registry gap is
    // sent to the exact bounded runtime dispatcher below instead of rejecting
    // a valid topology or silently scanning an unbounded AO-space fallback.
    // Generated classes selected by the page mask use exact, disjoint
    // pages. The pre-paging queue is retained only for diagnostics and
    // classes that do not use the paged route.
    cudaError_t error = cudaSuccess;
    if (bounded_direct_count_diagnostic) {
      return launch_bounded_generated_force(is_unrestricted, purpose, quartet_density);
    }
    if ((bounded_force_legacy_queue_shell_class_mask & generated_queued_force_shell_class_mask) !=
        0U) {
      // Consume non-paged generated classes first, then keep their exact
      // class mask out of the page stream to avoid duplicate quartets.
      error = launch_bounded_generated_force(is_unrestricted, purpose, quartet_density);
      if (error != cudaSuccess) return error;
      error = launch_bounded_overflow_force(is_unrestricted, purpose, quartet_density);
      if (error != cudaSuccess) return error;
      error = launch_bounded_resident_psss_force(is_unrestricted, purpose, quartet_density);
      if (error != cudaSuccess) return error;
      error = launch_bounded_paged_native_force(is_unrestricted, purpose, quartet_density);
      if (error != cudaSuccess) return error;
      error = launch_bounded_native_force(is_unrestricted, purpose, quartet_density);
      if (error != cudaSuccess) return error;
      return launch_bounded_generic_force(is_unrestricted, purpose, quartet_density);
    }
    error = launch_bounded_overflow_force(is_unrestricted, purpose, quartet_density);
    if (error != cudaSuccess) return error;
    error = launch_bounded_resident_psss_force(is_unrestricted, purpose, quartet_density);
    if (error != cudaSuccess) return error;
    error = launch_bounded_paged_native_force(is_unrestricted, purpose, quartet_density);
    if (error != cudaSuccess) return error;
    error = launch_bounded_native_force(is_unrestricted, purpose, quartet_density);
    if (error != cudaSuccess) return error;
    error = launch_bounded_generic_force(is_unrestricted, purpose, quartet_density);
    return error;
  };
  if (options.compute_forces && quartet_direct &&
      plan.shell_quartet_tile_capacities[kGenericOrderFiveAngularOrder] != 0) {
    cuda_error =
        cudaMemsetAsync(generic_order5_tile_count, 0, sizeof(std::uint32_t), resources.stream_);
    if (cuda_error == cudaSuccess) {
      launch_compact_generic_order5_tiles_kernel(
          blocks_for(plan.shell_quartet_tile_capacities[kGenericOrderFiveAngularOrder]), threads, 0,
          resources.stream_, device_batch,
          active_shell_quartet_tile_counts + kGenericOrderFiveAngularOrder,
          active_shell_quartet_tiles +
              plan.shell_quartet_tile_offsets[kGenericOrderFiveAngularOrder],
          generated_shell_class_mask, nullptr, generic_order5_tile_count, generic_order5_tiles);
      cuda_error = cudaPeekAtLastError();
    }
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
  }
  if (!options.compute_forces) {
    // Energy-only execution intentionally omits every analytic-force kernel.
  } else if (bounded_direct_fock_only_diagnostic && bounded_direct_streaming) {
    // Nuclear and one-electron forces above remain in the timing so this
    // diagnostic isolates only the bounded two-electron force tail.
  } else if (unrestricted && quartet_direct) {
    if (bounded_direct_streaming) {
      const DirectScreeningPurpose bounded_force_purpose = force_density_product_screening
                                                               ? DirectScreeningPurpose::Force
                                                               : DirectScreeningPurpose::Fock;
      cuda_error = launch_bounded_force(true, bounded_force_purpose,
                                        transformed_direct ? direct_density : final_density);
    } else {
      cuda_error = launch_generated_shell_class_forces(
          resources.stream_, plan.total_shell_quartet_tiles, plan.generated_shell_task_capacity,
          plan.shell_quartet_tile_capacities, active_shell_quartet_tile_offsets, device_batch,
          active_shell_quartet_tile_counts, active_shell_quartet_tiles, generated_shell_tasks,
          generated_shell_classes, generated_shell_task_offsets, generated_shell_task_counts,
          generated_shell_task_write_counts, generated_shell_task_heads,
          generated_low_order_signature_counts, generated_low_order_signature_offsets,
          generated_ppps_resident_tasks, generated_ppps_resident_ket_tasks,
          generated_ppps_resident_bra_counts, generated_ppps_resident_bra_offsets,
          generated_ppps_resident_bra_write_counts, generated_ppps_resident_signature_counts,
          generated_ppps_resident_signature_offsets, generated_ppps_resident_signatures,
          total_shell_pairs, resident_ppps_bra && resident_ppps_ket_task_capacity != 0,
          resident_ppps_signature_bucketing, psps_signature_bucketing, ppss_signature_bucketing,
          resident_ppps_block_threads, plan.persistent_quartet_worker_blocks, true,
          generated_shell_class_mask, options.screening_tolerance, schwarz_bounds,
          transformed_direct ? direct_density : final_density, forces);
      if (cuda_error == cudaSuccess) {
        dispatch_angular_force_quartets(
            true, resources.stream_, plan.shell_quartet_tile_capacities,
            plan.shell_quartet_tile_offsets, device_batch, active_shell_quartet_tile_counts,
            active_shell_quartet_tiles, generic_order5_tile_count, generic_order5_tiles,
            persistent_force_task_heads, plan.persistent_quartet_worker_blocks, psss_resident_tasks,
            psss_resident_ket_pairs, plan.resident_psss_task_count,
            plan.resident_psss_bra_primitive_pairs, options.screening_tolerance, shell_pair_bounds,
            shell_pair_density_bounds, force_density_product_screening, schwarz_bounds,
            transformed_direct ? direct_density : final_density, active, forces,
            generated_shell_class_mask);
        cuda_error = cudaPeekAtLastError();
      }
    }
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
  } else if (unrestricted) {
    launch_two_electron_uhf_force_direct_kernel(
        blocks_for(direct_force_elements), threads, 0, resources.stream_, device_batch,
        options.screening_tolerance, ao_pair_first, ao_pair_second, pair_count, schwarz_bounds,
        final_density, active, forces);
  } else if (quartet_direct) {
    if (bounded_direct_streaming) {
      const DirectScreeningPurpose bounded_force_purpose = force_density_product_screening
                                                               ? DirectScreeningPurpose::Force
                                                               : DirectScreeningPurpose::Fock;
      cuda_error = launch_bounded_force(false, bounded_force_purpose,
                                        transformed_direct ? direct_density : final_density);
    } else {
      cuda_error = launch_generated_shell_class_forces(
          resources.stream_, plan.total_shell_quartet_tiles, plan.generated_shell_task_capacity,
          plan.shell_quartet_tile_capacities, active_shell_quartet_tile_offsets, device_batch,
          active_shell_quartet_tile_counts, active_shell_quartet_tiles, generated_shell_tasks,
          generated_shell_classes, generated_shell_task_offsets, generated_shell_task_counts,
          generated_shell_task_write_counts, generated_shell_task_heads,
          generated_low_order_signature_counts, generated_low_order_signature_offsets,
          generated_ppps_resident_tasks, generated_ppps_resident_ket_tasks,
          generated_ppps_resident_bra_counts, generated_ppps_resident_bra_offsets,
          generated_ppps_resident_bra_write_counts, generated_ppps_resident_signature_counts,
          generated_ppps_resident_signature_offsets, generated_ppps_resident_signatures,
          total_shell_pairs, resident_ppps_bra && resident_ppps_ket_task_capacity != 0,
          resident_ppps_signature_bucketing, psps_signature_bucketing, ppss_signature_bucketing,
          resident_ppps_block_threads, plan.persistent_quartet_worker_blocks, false,
          generated_shell_class_mask, options.screening_tolerance, schwarz_bounds,
          transformed_direct ? direct_density : final_density, forces);
      if (cuda_error == cudaSuccess) {
        dispatch_angular_force_quartets(
            false, resources.stream_, plan.shell_quartet_tile_capacities,
            plan.shell_quartet_tile_offsets, device_batch, active_shell_quartet_tile_counts,
            active_shell_quartet_tiles, generic_order5_tile_count, generic_order5_tiles,
            persistent_force_task_heads, plan.persistent_quartet_worker_blocks, psss_resident_tasks,
            psss_resident_ket_pairs, plan.resident_psss_task_count,
            plan.resident_psss_bra_primitive_pairs, options.screening_tolerance, shell_pair_bounds,
            shell_pair_density_bounds, force_density_product_screening, schwarz_bounds,
            transformed_direct ? direct_density : final_density, active, forces,
            generated_shell_class_mask);
        cuda_error = cudaPeekAtLastError();
      }
    }
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
  } else {
    launch_two_electron_force_direct_kernel(
        blocks_for(direct_force_elements), threads, 0, resources.stream_, device_batch,
        options.screening_tolerance, ao_pair_first, ao_pair_second, pair_count, schwarz_bounds,
        final_density, active, forces);
  }

  if (reuse_converged_fock && !stationary_force_required && !options.export_physical_reference) {
    // Ordinary energy-only execution may keep its historical warm-start
    // advancement. A physical-reference export must instead publish the retained
    // P_n/F(P_n) pair that licensed reuse; swapping only P to P_{n+1} would
    // destroy the reference's density/Fock provenance. Force-ready publication
    // likewise never swaps in P_{n+1}.
    launch_copy_selected_matrices_kernel(
        blocks_for(spin_matrix_elements), threads, 0, resources.stream_,
        static_cast<std::int32_t>(batch_size), static_cast<std::int32_t>(spin_count),
        static_cast<std::int32_t>(nbf), final_fock_reuse_mask, next_density, density);
  }

  // Compute Tr(D_a S D_b S) per UHF item on-device using dead scratch buffers
  // (eigensystem and temporary) before the existing terminal readback fence.
  // Pass active=nullptr so converged items are always evaluated even when
  // compute_forces is false and the SCF active mask has already cleared.
  if (unrestricted) {
    const generativeqc_status spin_status = launch_spin_matrix_product(
        resources.matrix_view(masked_matrix_output, spin_matrix_elements),
        static_cast<int>(batch_size), 2, static_cast<int>(nbf), overlap, false, false, density,
        true, nullptr, eigensystem);
    if (spin_status != GENERATIVEQC_STATUS_SUCCESS) {
      fill_global_failure(outputs, spin_status);
      return outputs;
    }
    launch_uhf_spin_overlap_trace_kernel(resources.stream_, static_cast<std::int32_t>(batch_size),
                                         static_cast<std::int32_t>(nbf), eigensystem, temporary);
  }

  cuda_error = cudaGetLastError();
  if (cuda_error != cudaSuccess) {
    fill_global_failure(outputs, cuda_status(cuda_error));
    return outputs;
  }

  std::vector<double> host_energy(batch_size);
  std::vector<double> host_energy_change(batch_size);
  std::vector<double> host_density_rms(batch_size);
  std::vector<double> host_density(spin_matrix_elements);
  std::vector<double> host_spin_overlap_trace(unrestricted ? batch_size : 0U);
  std::vector<double> host_forces(options.compute_forces ? total_atoms * 3 : 0U);
  std::vector<unsigned long long> host_gradient_precision_work(mixed_gradient ? 3 * batch_size
                                                                              : 0U);
  std::vector<std::uint8_t> host_converged(batch_size);
  std::vector<std::uint8_t> host_failed(batch_size);
  std::vector<std::uint32_t> host_iterations(batch_size);
  std::vector<std::uint64_t> host_executed_fock_builds(batch_size);
  std::vector<double> host_incremental_max_abs_delta_density(batch_size, 0.0);
  std::vector<unsigned long long> host_incremental_full_build_count(batch_size, 0ULL);
  std::vector<unsigned long long> host_incremental_full_admitted_shell_quartets(batch_size, 0ULL);
  std::vector<unsigned long long> host_incremental_delta_admitted_shell_quartets(batch_size, 0ULL);
  std::vector<unsigned long long> host_incremental_full_admitted_quartet_tiles(batch_size, 0ULL);
  std::vector<unsigned long long> host_incremental_delta_admitted_quartet_tiles(batch_size, 0ULL);
  std::vector<std::uint8_t> host_final_fock_reuse_mask(batch_size, 0U);
  std::vector<std::uint8_t> host_final_audit_mask(batch_size, 0U);
  std::uint32_t host_inactive_eigensolver_profile_count = 0U;
  std::vector<DeviceInactiveEigensolverProfileEntry> host_inactive_eigensolver_profile(
      inactive_eigensolver_profiling ? options.max_iterations : 0U);
  CudaRhfShellClassProfile host_shell_class_profile{};
  const bool collect_ppps_queue_profile =
      shell_class_profiling && quartet_direct && resident_ppps_bra &&
      resident_ppps_ket_task_capacity != 0U &&
      (generated_shell_class_mask & (std::uint64_t{1} << kPppsShellClass)) != 0U;
  std::vector<std::uint32_t> host_ppps_descriptor_counts(
      collect_ppps_queue_profile ? total_shell_pairs : 0U);
  std::vector<std::uint32_t> host_ppps_signatures(
      collect_ppps_queue_profile ? resident_ppps_ket_task_capacity : 0U);
  const struct Download {
    void* host;
    const void* device;
    std::size_t bytes;
    SourcePayload payload;
  } downloads[] = {
      {host_energy.data(), energy, batch_size * sizeof(double), SourcePayload::energy},
      {host_energy_change.data(), energy_change, batch_size * sizeof(double),
       SourcePayload::energy_change},
      {host_density_rms.data(), density_rms, batch_size * sizeof(double),
       SourcePayload::density_rms},
      {host_density.data(), density, spin_matrix_elements * sizeof(double), SourcePayload::density},
      {host_converged.data(), converged, batch_size * sizeof(std::uint8_t),
       SourcePayload::converged},
      {host_failed.data(), failed, batch_size * sizeof(std::uint8_t), SourcePayload::failed},
      {host_executed_fock_builds.data(), executed_fock_builds, batch_size * sizeof(std::uint64_t),
       SourcePayload::final_fock_count},
      {host_iterations.data(), iterations, batch_size * sizeof(std::uint32_t),
       SourcePayload::iterations},
      {host_incremental_max_abs_delta_density.data(),
       incremental_direct_jk ? incremental_max_abs_delta_density : density,
       incremental_direct_jk ? batch_size * sizeof(double) : 0U,
       SourcePayload::incremental_max_delta},
      {host_incremental_full_build_count.data(),
       incremental_direct_jk ? static_cast<const void*>(incremental_full_build_count)
                             : static_cast<const void*>(iterations),
       incremental_direct_jk ? batch_size * sizeof(unsigned long long) : 0U,
       SourcePayload::incremental_full_count},
      {host_incremental_delta_build_count.data(),
       incremental_direct_jk ? static_cast<const void*>(incremental_delta_build_count)
                             : static_cast<const void*>(iterations),
       incremental_direct_jk ? batch_size * sizeof(unsigned long long) : 0U,
       SourcePayload::incremental_delta_count},
      {host_incremental_full_admitted_shell_quartets.data(),
       incremental_direct_jk ? static_cast<const void*>(incremental_full_admitted_shell_quartets)
                             : static_cast<const void*>(iterations),
       incremental_direct_jk ? batch_size * sizeof(unsigned long long) : 0U,
       SourcePayload::incremental_full_quartets},
      {host_incremental_delta_admitted_shell_quartets.data(),
       incremental_direct_jk ? static_cast<const void*>(incremental_delta_admitted_shell_quartets)
                             : static_cast<const void*>(iterations),
       incremental_direct_jk ? batch_size * sizeof(unsigned long long) : 0U,
       SourcePayload::incremental_delta_quartets},
      {host_incremental_full_admitted_quartet_tiles.data(),
       incremental_direct_jk ? static_cast<const void*>(incremental_full_admitted_quartet_tiles)
                             : static_cast<const void*>(iterations),
       incremental_direct_jk ? batch_size * sizeof(unsigned long long) : 0U,
       SourcePayload::incremental_full_tiles},
      {host_incremental_delta_admitted_quartet_tiles.data(),
       incremental_direct_jk ? static_cast<const void*>(incremental_delta_admitted_quartet_tiles)
                             : static_cast<const void*>(iterations),
       incremental_direct_jk ? batch_size * sizeof(unsigned long long) : 0U,
       SourcePayload::incremental_delta_tiles},
      {host_final_fock_reuse_mask.data(), final_fock_reuse_mask,
       reuse_converged_fock && !scf_force_ready_state ? batch_size * sizeof(std::uint8_t) : 0U,
       SourcePayload::final_fock_reuse_mask},
      {host_final_audit_mask.data(), warm_mask,
       force_finalization_fallback ? batch_size * sizeof(std::uint8_t) : 0U,
       SourcePayload::final_audit_mask},
  };
  for (const Download& download : downloads) {
    cuda_error = runtime::residency_memcpy_async(
        residency_execution, SourceRole::publication, SourceSite::hf_results, download.payload,
        download.host, download.device, download.bytes, cudaMemcpyDeviceToHost, resources.stream_);
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
  }
  if (unrestricted) {
    cuda_error = runtime::residency_memcpy_async(
        residency_execution, SourceRole::publication, SourceSite::hf_results, SourcePayload::none,
        host_spin_overlap_trace.data(), temporary, batch_size * sizeof(double),
        cudaMemcpyDeviceToHost, resources.stream_);
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
  }
  if (options.compute_forces) {
    cuda_error = runtime::residency_memcpy_async(
        residency_execution, SourceRole::publication, SourceSite::hf_forces, SourcePayload::forces,
        host_forces.data(), forces, total_atoms * 3 * sizeof(double), cudaMemcpyDeviceToHost,
        resources.stream_);
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
  }
  if (mixed_gradient) {
    cuda_error = runtime::residency_memcpy_async(
        residency_execution, SourceRole::publication, SourceSite::hf_results,
        SourcePayload::fp32_work, host_gradient_precision_work.data(), gradient_precision_work,
        host_gradient_precision_work.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
        resources.stream_);
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
  }
  if (inactive_eigensolver_profiling) {
    cuda_error = runtime::residency_memcpy_async(
        residency_execution, SourceRole::oracle, SourceSite::hf_profile,
        SourcePayload::inactive_profile_count, &host_inactive_eigensolver_profile_count,
        inactive_eigensolver_profile_count, sizeof(std::uint32_t), cudaMemcpyDeviceToHost,
        resources.stream_);
    if (cuda_error == cudaSuccess && !host_inactive_eigensolver_profile.empty()) {
      cuda_error = runtime::residency_memcpy_async(
          residency_execution, SourceRole::oracle, SourceSite::hf_profile,
          SourcePayload::inactive_profile, host_inactive_eigensolver_profile.data(),
          inactive_eigensolver_profile,
          host_inactive_eigensolver_profile.size() * sizeof(DeviceInactiveEigensolverProfileEntry),
          cudaMemcpyDeviceToHost, resources.stream_);
    }
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
  }
  if (shell_class_profiling && quartet_direct) {
    cuda_error = runtime::residency_memcpy_async(
        residency_execution, SourceRole::oracle, SourceSite::hf_profile,
        SourcePayload::shell_profile, host_shell_class_profile.data(), shell_class_profile,
        host_shell_class_profile.size() * sizeof(CudaRhfShellClassProfileEntry),
        cudaMemcpyDeviceToHost, resources.stream_);
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
  }
  if (collect_ppps_queue_profile) {
    cuda_error = runtime::residency_memcpy_async(
        residency_execution, SourceRole::oracle, SourceSite::hf_profile, SourcePayload::ppps_counts,
        host_ppps_descriptor_counts.data(), generated_ppps_resident_bra_counts,
        host_ppps_descriptor_counts.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost,
        resources.stream_);
    if (cuda_error == cudaSuccess) {
      cuda_error = runtime::residency_memcpy_async(
          residency_execution, SourceRole::oracle, SourceSite::hf_profile,
          SourcePayload::ppps_signatures, host_ppps_signatures.data(),
          generated_ppps_resident_signatures, host_ppps_signatures.size() * sizeof(std::uint32_t),
          cudaMemcpyDeviceToHost, resources.stream_);
    }
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
  }
  if (force_finalization_fallback) {
    // Queue stack staging only immediately before its completion fence; no
    // intervening early return may release a pending copy's destination.
    cuda_error = runtime::residency_memcpy_async(
        residency_execution, SourceRole::publication, SourceSite::hf_results,
        SourcePayload::final_fock_count, &host_force_validation_count, final_fock_rebuild_count,
        sizeof(std::uint32_t), cudaMemcpyDeviceToHost, resources.stream_);
    if (cuda_error != cudaSuccess) {
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
  }
  if (diis_work) {
    // Queue bounded owner-retained destinations immediately before the existing
    // terminal fence. No iteration or Graph-capture path reads counters on host.
    for (std::size_t item = 0; item < batch_size && cuda_error == cudaSuccess; ++item) {
      auto& receipt = plan.diis_work_readback[item];
      cuda_error = runtime::residency_memcpy_async(
          residency_execution, SourceRole::oracle, SourceSite::hf_profile, SourcePayload::none,
          &receipt.work, diis_work + item, sizeof(receipt.work), cudaMemcpyDeviceToHost,
          resources.stream_);
      if (cuda_error == cudaSuccess)
        cuda_error = runtime::residency_memcpy_async(
            residency_execution, SourceRole::oracle, SourceSite::hf_profile, SourcePayload::none,
            &receipt.count, diis_count + item, sizeof(receipt.count), cudaMemcpyDeviceToHost,
            resources.stream_);
      if (cuda_error == cudaSuccess)
        cuda_error = runtime::residency_memcpy_async(
            residency_execution, SourceRole::oracle, SourceSite::hf_profile, SourcePayload::none,
            &receipt.head, diis_head + item, sizeof(receipt.head), cudaMemcpyDeviceToHost,
            resources.stream_);
    }
    if (cuda_error != cudaSuccess) {
      // A partial asynchronous read must drain before a failed owner can retire.
      (void)cudaStreamSynchronize(resources.stream_);
      fill_global_failure(outputs, cuda_status(cuda_error));
      return outputs;
    }
  }
  cuda_error =
      runtime::residency_stream_synchronize(residency_execution, SourceRole::publication,
                                            SourceSite::hf_results_fence, resources.stream_);
  if (cuda_error != cudaSuccess) {
    fill_global_failure(outputs, cuda_status(cuda_error));
    return outputs;
  }
  if (shell_class_profiling && quartet_direct) {
    plan.last_shell_class_profile = host_shell_class_profile;
  }
  if (inactive_eigensolver_profiling) {
    if (host_inactive_eigensolver_profile_count > host_inactive_eigensolver_profile.size()) {
      fill_global_failure(outputs, GENERATIVEQC_STATUS_INTERNAL_ERROR);
      return outputs;
    }
    CudaInactiveEigensolverProfile profile;
    profile.reserve(host_inactive_eigensolver_profile_count);
    for (std::uint32_t index = 0; index < host_inactive_eigensolver_profile_count; ++index) {
      const DeviceInactiveEigensolverProfileEntry& input = host_inactive_eigensolver_profile[index];
      CudaInactiveEigensolverProfileEntry output;
      output.iteration = input.iteration;
      output.family = static_cast<CudaEigensolverFamily>(input.family);
      output.physical_system_count = input.physical_system_count;
      output.solver_batch_count = input.solver_batch_count;
      output.active_physical_count = input.active_physical_count;
      output.active_solver_count = input.active_solver_count;
      output.solver_elapsed_nanoseconds = input.solver_elapsed_nanoseconds;
      output.inactive_input_nonfinite_count = input.inactive_input_nonfinite_count;
      output.inactive_submission_nonfinite_count = input.inactive_submission_nonfinite_count;
      output.inactive_info_nonzero_count = input.inactive_info_nonzero_count;
      output.inactive_touch_flags = input.inactive_touch_flags;
      output.provider_invoked = input.provider_invoked != 0U;
      profile.push_back(output);
    }
    plan.last_inactive_eigensolver_profile = std::move(profile);
  }
  if (collect_ppps_queue_profile) {
    const unsigned multiprocessor_count =
        std::max(1U, plan.persistent_quartet_worker_blocks /
                         std::max(1U, plan.persistent_quartet_warps_per_multiprocessor));
    CudaPppsQueueProfile ppps_profile = build_ppps_queue_profile(
        host, host_ppps_descriptor_counts, host_ppps_signatures, multiprocessor_count);
    if (ppps_profile.descriptor_slots != 0U) {
      plan.last_ppps_queue_profile = std::move(ppps_profile);
    }
  }
  if (phase_resident_active) {
    const auto resident_status = resident_values->audit();
    if (resident_status != GENERATIVEQC_STATUS_SUCCESS) {
      fill_global_failure(outputs, resident_status);
      return outputs;
    }
    runtime::df_progress::Scope trace("cuda_rhf_ordinary_resident_completed", "cuda_completed");
    resident_values->observe_completed(host_executed_fock_builds[0]);
  }
  const bool no_system_failed = std::none_of(host_failed.begin(), host_failed.end(),
                                             [](std::uint8_t value) { return value != 0; });
  if (scf_force_ready_state) {
    runtime::df_progress::Scope trace("direct_scf_force_ready_final_state_completed",
                                      "cuda_completed");
    std::uint64_t completed_items = 0;
    for (std::size_t system = 0; system < batch_size; ++system)
      if (host_converged[system] && !host_failed[system]) ++completed_items;
    runtime::df_progress::Scope::number("force_ready_items", completed_items);
    runtime::df_progress::Scope::number("fallback_items", 0);
    runtime::df_progress::Scope::label(
        "seed_provenance", !any_system_warm ? "internal_projection"
                                            : (device_resident_density_hit ? "resident_final_state"
                                                                           : "frozen_final_state"));
    runtime::df_progress::Scope::number(
        "reported_scf_updates",
        std::accumulate(host_iterations.begin(), host_iterations.end(), std::uint64_t{0}));
  } else if (force_finalization_fallback) {
    runtime::df_progress::Scope trace("direct_force_canonicalization_completed", "cuda_completed");
    const char* rebuild_reason =
        plan.last_direct_final_state.fallback_reason ==
                CudaDirectFinalStateFallbackReason::explicit_final_fock_rebuild
            ? "explicit_final_fock_rebuild"
        : plan.last_direct_final_state.fallback_reason ==
                CudaDirectFinalStateFallbackReason::unproven_density_generation
            ? "unproven_density_generation"
            : "legacy_finalization";
    runtime::df_progress::Scope::label("rebuild_reason", rebuild_reason);
    std::uint64_t completed_items = 0;
    for (std::size_t system = 0; system < batch_size; ++system)
      if (host_converged[system] && !host_failed[system]) ++completed_items;
    runtime::df_progress::Scope::number("additional_density_updates", host_force_validation_count);
    runtime::df_progress::Scope::number("additional_physical_fock_builds",
                                        host_force_validation_count);
    runtime::df_progress::Scope::number("final_physical_residual_checks",
                                        host_force_validation_count);
    runtime::df_progress::Scope::number("final_physical_residual_rejections",
                                        host_force_validation_count - completed_items);
    runtime::df_progress::Scope::number(
        "reported_scf_updates",
        std::accumulate(host_iterations.begin(), host_iterations.end(), std::uint64_t{0}));
  }
  if (no_system_failed) {
    plan.cached_positions = host.positions;
  } else if (geometry_changed) {
    // Never reuse an orthogonalizer from a calculation that reported a
    // numerical failure; retry the full geometry path on the next execution.
    plan.cached_positions.clear();
  }
  const bool all_systems_converged =
      no_system_failed && std::all_of(host_converged.begin(), host_converged.end(),
                                      [](std::uint8_t value) { return value != 0; });
  if (all_systems_converged) {
    plan.resident_warm_positions = host.positions;
    plan.resident_warm_density = host_density;
    plan.resident_previous_energy = host_energy;
  } else {
    // A failed or incomplete execution cannot provide an energy baseline for
    // the next warm density, even if the fleet retains another system's state.
    plan.resident_warm_positions.clear();
    plan.resident_warm_density.clear();
    plan.resident_previous_energy.clear();
  }

  // The mixed-precision Fock decision (already gated on quartet-direct) and its
  // forced final FP64 rebuild are fixed for the plan; report what actually ran.
  const int32_t requested_precision_mode =
      options.precision_mode.value_or(GENERATIVEQC_PRECISION_FP64);
  const bool precision_route_enabled = plan.mixed_precision_fock;
  for (std::size_t system = 0; system < batch_size; ++system) {
    RhfBucketItem& output = outputs[system];
    ScfResult& result = output.scf;
    // The mixed operator belongs to this item alone: an item that stayed on the
    // exact operator reports it, with its own cutoff, budget and refinement
    // cost, regardless of what its batch neighbors resolved.
    const bool precision_item_mixed =
        precision_route_enabled && host_mixed_item_census[system] != 0U;
    result.energy = host_energy[system];
    // The refinement iterations are reported as part of the complete solve.
    result.iterations = (precision_item_mixed || screened_reference_iterations)
                            ? host_pre_refinement_iterations[system] + host_iterations[system]
                            : host_iterations[system];
    result.energy_change = host_energy_change[system];
    result.density_rms = host_density_rms[system];
    result.converged = host_converged[system] != 0 && host_failed[system] == 0;
    if (result.converged) {
      if (!unrestricted) {
        result.spin_squared = 0.0;
      } else {
        const auto alpha_occ = static_cast<std::size_t>(host.occupied[system * 2]);
        const auto beta_occ = static_cast<std::size_t>(host.occupied[system * 2 + 1]);
        result.spin_squared = unrestricted_spin_squared_from_overlap_trace(
            alpha_occ, beta_occ, host_spin_overlap_trace[system]);
      }
    }
    result.initial_density_used = host.warm_mask[system] != 0;
    if (result.converged) result.executed_fock_builds = host_executed_fock_builds[system];
    result.precision.requested_mode = requested_precision_mode;
    // A numerical failure can occur after an operator application but before
    // the iteration/final-audit counters advance. Do not certify that partial
    // history as complete. Ordinary exhaustion/audit rejection remains counted.
    result.precision.operator_work_counters_valid = host_failed[system] == 0 ? 1U : 0U;
    result.precision.effective_bits = precision_item_mixed ? 32U : 64U;
    result.precision.mixed_precision_fock_threshold =
        precision_item_mixed ? host_mixed_item_threshold[system] : 0.0;
    result.precision.strict_refinement_applied =
        precision_item_mixed || screened_reference_iterations;
    result.precision.mixed_precision_reserved_error =
        precision_item_mixed ? requested_precision_policy.item_budget_error : 0.0;
    result.precision.refinement_iterations =
        (precision_item_mixed || screened_reference_iterations) ? host_iterations[system] : 0U;
    result.precision.mixed_stage_fock_builds =
        precision_item_mixed ? host_pre_refinement_iterations[system] : 0U;
    // Screening changes the preliminary operator, not its arithmetic. Count
    // every FP64 build here; refinement_iterations separately identifies the
    // target-operator tail. Never label screened FP64 work as mixed precision.
    result.precision.strict_stage_fock_builds =
        host_iterations[system] +
        (screened_reference_iterations ? host_pre_refinement_iterations[system] : 0U);
    const bool audited_item = host_final_audit_mask[system] != 0U;
    const bool completed_item = host_converged[system] != 0 && host_failed[system] == 0;
    const bool entered_finalization = completed_item || audited_item;
    if (!scf_force_ready_state && entered_finalization) {
      result.precision.post_scf_fock_builds =
          reuse_converged_fock ? (host_final_fock_reuse_mask[system] == 0U ? 1U : 0U) : 1U;
    }
    if (audited_item) ++result.precision.post_scf_fock_builds;
    result.precision.mixed_admission_census =
        precision_item_mixed ? host_mixed_item_census[system] : 0U;
    result.precision.final_residual_audits = audited_item ? 1U : 0U;

    result.incremental_direct_jk.requested = incremental_direct_jk_policy.requested;
    result.incremental_direct_jk.active = incremental_iteration_enabled;
    if (incremental_iteration_enabled) {
      const std::uint64_t builds = host_iterations[system];
      const std::uint64_t full_builds = host_incremental_full_build_count[system];
      const std::uint64_t delta_builds = host_incremental_delta_build_count[system];
      result.incremental_direct_jk.anchor_full_builds = full_builds;
      result.incremental_direct_jk.delta_builds = delta_builds;
      // The public ABI keeps the historical field name. It now counts every
      // accepted full refresh after the first anchor, including density-RMS
      // refreshes and full-only energy refinement as well as cadence refreshes.
      result.incremental_direct_jk.periodic_rebuilds = full_builds == 0U ? 0U : full_builds - 1U;
      result.incremental_direct_jk.anchor_updates =
          incremental_direct_jk_policy.fixed_full_density_anchor ? 0U : delta_builds;
      result.incremental_direct_jk.max_abs_delta_density =
          host_incremental_max_abs_delta_density[system];
      result.incremental_direct_jk.bypass_full_builds = 0U;
      result.incremental_direct_jk.post_scf_full_builds = result.precision.post_scf_fock_builds;
      const bool build_counts_valid = full_builds + delta_builds == builds;
      result.incremental_direct_jk.quartet_work_counters_valid =
          build_counts_valid && !bounded_direct_streaming && !phase_resident_active &&
          host_failed[system] == 0U;
      if (result.incremental_direct_jk.quartet_work_counters_valid) {
        const std::uint64_t candidate_shell_quartets =
            static_cast<std::uint64_t>(host.system_shell_quartet_offsets[system + 1] -
                                       host.system_shell_quartet_offsets[system]);
        result.incremental_direct_jk.full_candidate_shell_quartets =
            full_builds * candidate_shell_quartets;
        result.incremental_direct_jk.full_admitted_shell_quartets =
            host_incremental_full_admitted_shell_quartets[system];
        result.incremental_direct_jk.full_rejected_shell_quartets =
            result.incremental_direct_jk.full_candidate_shell_quartets -
            result.incremental_direct_jk.full_admitted_shell_quartets;
        result.incremental_direct_jk.full_admitted_quartet_tiles =
            host_incremental_full_admitted_quartet_tiles[system];
        result.incremental_direct_jk.delta_candidate_shell_quartets =
            delta_builds * candidate_shell_quartets;
        result.incremental_direct_jk.delta_admitted_shell_quartets =
            host_incremental_delta_admitted_shell_quartets[system];
        result.incremental_direct_jk.delta_rejected_shell_quartets =
            result.incremental_direct_jk.delta_candidate_shell_quartets -
            result.incremental_direct_jk.delta_admitted_shell_quartets;
        result.incremental_direct_jk.delta_admitted_quartet_tiles =
            host_incremental_delta_admitted_quartet_tiles[system];
      }
    }
    if (entered_finalization &&
        (scf_force_ready_state ||
         (reuse_converged_fock && host_final_fock_reuse_mask[system] != 0U))) {
      result.precision.skipped_final_fock_builds = 1U;
    }
    const std::size_t density_stride = spin_count * matrix_size;
    result.density.assign(host_density.begin() + system * density_stride,
                          host_density.begin() + (system + 1) * density_stride);
    if (options.compute_forces) {
      const std::size_t atom_begin = static_cast<std::size_t>(host.atom_offsets[system]);
      const std::size_t atom_end = static_cast<std::size_t>(host.atom_offsets[system + 1]);
      result.forces.assign(host_forces.begin() + atom_begin * 3,
                           host_forces.begin() + atom_end * 3);
    }
    if (diis_work)
      publish_diis_work(plan.diis_work_readback[system], unrestricted ? "UHF" : "RHF",
                        reinterpret_cast<std::uintptr_t>(&plan), plan.execution_generation, system,
                        nbf, static_cast<unsigned>(spin_count), diis_history,
                        plan.ordered_diis_gram, plan.incremental_diis_gram, result.converged,
                        host_failed[system] != 0, iteration_graphs.iteration_launches());
    output.status = host_failed[system] != 0
                        ? GENERATIVEQC_STATUS_NUMERICAL_FAILURE
                        : (result.converged ? GENERATIVEQC_STATUS_SUCCESS
                                            : GENERATIVEQC_STATUS_SCF_NOT_CONVERGED);
    if (mixed_gradient && output.status == GENERATIVEQC_STATUS_SUCCESS &&
        host_gradient_precision_work[3 * system] > 0 &&
        host_gradient_precision_work[3 * system + 1] > 0 && std::isfinite(result.energy) &&
        std::all_of(result.forces.begin(), result.forces.end(),
                    [](double value) { return std::isfinite(value); })) {
      // The ordinary SCF census stays incomplete. Only the synchronized,
      // physical-state-bound gradient and this item's actual work are certified.
      result.precision_work.gradient = {1, 1, 0, 0, 0};
      result.precision_work.gradient_qualification = 5;
      result.precision_work.gradient_weighted_work_collected = true;
      std::copy_n(host_gradient_precision_work.begin() + 3 * system, 3,
                  result.precision_work.gradient_weighted_work.begin());
    }
  }
  return outputs;
}

}  // namespace

generativeqc_status quote_hf_cuda_eigen_workspace(std::size_t nbf, std::size_t systems,
                                                  bool unrestricted, int device_id,
                                                  DirectHfEigenWorkspaceQuote& result) {
  using eigen_provider::SymmetricEigenFamily;
  std::size_t spin_batch{};
  if (!nbf || !systems || nbf > std::size_t{std::numeric_limits<int>::max()} ||
      !runtime::checked_multiply(systems, unrestricted ? 2u : 1u, spin_batch) ||
      spin_batch > std::size_t{std::numeric_limits<int>::max()})
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  DirectHfEigenWorkspaceQuote staged{};
  if (nbf <= kSmallEigensolverLimit || cuda_policy::graph_native_eigensolver_override_requested()) {
    result = staged;
    return GENERATIVEQC_STATUS_SUCCESS;
  }
  const bool jacobi = nbf <= kBatchedEigensolverLimit;
  const auto eligible = xsyev_batched_api_eligibility(nbf, nbf, spin_batch);
  if (!jacobi && !eligible.eligible) {
    result = staged;
    return GENERATIVEQC_STATUS_SUCCESS;
  }
  staged.solver_provider_possible = true;

  runtime::CudaDeviceScope device(device_id, std::nothrow);
  if (device.status() != cudaSuccess) return cuda_execution::cuda_status(device.status());
  const auto status = [&]() -> generativeqc_status {
    eigen_provider::PreparedSymmetricEigenHandles handles;
    auto error = static_cast<cusolverStatus_t>(handles.create());
    if (error != CUSOLVER_STATUS_SUCCESS) return solver_status(error);
    error = static_cast<cusolverStatus_t>(jacobi ? handles.configure_jacobi(1.0e-13, 100, 1)
                                                 : handles.create_parameters());
    if (error != CUSOLVER_STATUS_SUCCESS) return solver_status(error);
    const auto query = [&](SymmetricEigenFamily family) {
      eigen_provider::PreparedSymmetricEigenWorkspace prepared;
      const auto quoted = prepare_hf_eigen_workspace(handles.view(), family, nbf, systems,
                                                     spin_batch, nullptr, nullptr, prepared);
      if (!quoted.success()) return false;
      staged.retained_device_bytes =
          std::max(staged.retained_device_bytes, prepared.required().device_bytes);
      staged.retained_host_bytes =
          std::max(staged.retained_host_bytes, prepared.required().host_bytes);
      return true;
    };
    if (jacobi)
      return query(SymmetricEigenFamily::jacobi_batched) ? GENERATIVEQC_STATUS_SUCCESS
                                                         : GENERATIVEQC_STATUS_NOT_IMPLEMENTED;

    // Quote both outcomes of the real graph probe, without running it. The
    // batched workspace envelope also bounds the probe's full-spin capacity.
    if (!query(SymmetricEigenFamily::xsyev_batched)) return GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
    const auto saturating_product = [](std::size_t count, std::size_t width) {
      std::size_t bytes{};
      return runtime::checked_multiply(count, width, bytes) ? bytes : SIZE_MAX;
    };
    const auto probe_matrices = saturating_product(eligible.matrix_batch_product, sizeof(double));
    const auto probe_values = saturating_product(nbf * spin_batch, sizeof(double));
    const auto probe_info = saturating_product(spin_batch, sizeof(int));
    const auto explicit_arrays =
        runtime::add_capacity(runtime::add_capacity(probe_matrices, probe_values), probe_info);
    staged.probe_host_bytes = runtime::add_capacity(explicit_arrays, staged.retained_host_bytes);
    staged.probe_device_bytes = runtime::add_capacity(
        runtime::add_capacity(explicit_arrays, sizeof(unsigned)), staged.retained_device_bytes);
    if (staged.probe_host_bytes == SIZE_MAX || staged.probe_device_bytes == SIZE_MAX)
      return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
    return query(SymmetricEigenFamily::xsyevd) ? GENERATIVEQC_STATUS_SUCCESS
                                               : GENERATIVEQC_STATUS_NOT_IMPLEMENTED;
  }();
  const auto restore = device.restore();
  if (restore != cudaSuccess) return cuda_execution::cuda_status(restore);
  if (status == GENERATIVEQC_STATUS_SUCCESS) result = staged;
  return status;
}

generativeqc_status query_hf_cuda_target(int device_id, runtime::CudaTargetInfo& target,
                                         cuda_policy::HfMatrixProfileAdmission* matrix_profile) {
  char device_name[256]{};
  const auto status =
      cuda_execution::cuda_status(runtime::cuda_device_facts(device_id, target, device_name));
  if (matrix_profile) *matrix_profile = {};
  if (status != GENERATIVEQC_STATUS_SUCCESS || !matrix_profile ||
      !cuda_policy::hf_matrix_profile_requested())
    return status;
  *matrix_profile = cuda_policy::load_hf_matrix_profile(
      std::getenv("GENERATIVEQC_HF_MATRIX_PROFILE"), query_hf_cuda_matrix_profile_context(target));
  return status;
}

cuda_policy::HfMatrixProfileContext query_hf_cuda_matrix_profile_context(
    const runtime::CudaTargetInfo& target) {
  // This query never creates a cuBLAS handle. Unsupported/missing stack
  // identity fails closed to the same bounded no-calibration preparation.
  cuda_policy::HfMatrixProfileContext context;
  context.target = target;
  context.provider = runtime::active_cuda_provider().kind;
  context.release_build = GENERATIVEQC_TUNING_RELEASE_BUILD;
  context.fast_compile = GENERATIVEQC_CUDA_FAST_COMPILE;
  const std::string_view source = kGenerativeQCSourceIdentity;
  if (source.size() == context.source_identity.size() - 1)
    std::copy(source.begin(), source.end(), context.source_identity.begin());
#if defined(CUDART_VERSION)
  context.toolkit_version = CUDART_VERSION;
#endif
#if !GENERATIVEQC_CUDA_PROVIDER_CUMETAL
  if (context.provider == runtime::CudaProviderKind::Nvidia &&
      cudaRuntimeGetVersion(&context.runtime_version) == cudaSuccess &&
      cudaDriverGetVersion(&context.driver_version) == cudaSuccess &&
      cublasGetProperty(MAJOR_VERSION, &context.cublas_version[0]) == CUBLAS_STATUS_SUCCESS &&
      cublasGetProperty(MINOR_VERSION, &context.cublas_version[1]) == CUBLAS_STATUS_SUCCESS &&
      cublasGetProperty(PATCH_LEVEL, &context.cublas_version[2]) == CUBLAS_STATUS_SUCCESS) {
    const auto runtime_identity =
        runtime::loaded_provider_identity("libcudart.so.12", "cudaRuntimeGetVersion",
                                          reinterpret_cast<const void*>(&cudaRuntimeGetVersion));
    const auto driver_identity =
        runtime::loaded_provider_identity("libcuda.so.1", "cuDriverGetVersion");
    const auto native_identity = runtime::loaded_provider_identity(
        "libgenerativeqc.so.0", "generativeqc_get_source_identity",
        reinterpret_cast<const void*>(&generativeqc_get_source_identity));
    const auto retain_id = [](const runtime::LoadedBuildIdentity& identity, auto& destination) {
      if (identity.status == runtime::LoadedIdentityStatus::available &&
          identity.build_id.size() < destination.size())
        std::copy(identity.build_id.begin(), identity.build_id.end(), destination.begin());
    };
    retain_id(runtime_identity, context.runtime_build_id);
    retain_id(driver_identity, context.driver_build_id);
    retain_id(native_identity, context.native_build_id);
    const auto identity = runtime::loaded_provider_identity(
        "libcublas.so.12", "cublasDgemm_v2", reinterpret_cast<const void*>(&cublasDgemm));
    retain_id(identity, context.cublas_build_id);
  }
#endif
  return context;
}

std::vector<RhfBucketItem> execute_hf_cuda_bucket_driver(
    CudaRhfBucketPlan& plan, const cuda_execution::HostBatch& host,
    const std::vector<core::System>& systems, const ScfOptions& options, int device_id,
    bool unrestricted, bool shell_class_profiling, bool inactive_eigensolver_profiling,
    const runtime::CudaTargetInfo& direct_target,
    std::vector<initial_guess::PreliminaryDiagnostic>* seed_diagnostics,
    DirectHfArenaQuote* arena_quote) {
  return execute_hf_cuda_bucket(plan, host, systems, options, device_id, unrestricted,
                                shell_class_profiling, inactive_eigensolver_profiling,
                                direct_target, seed_diagnostics, arena_quote);
}

generativeqc_status contract_cuda_weighted_eri_primitives(
    int device_id, const CudaWeightedEriPrimitive* records, std::size_t record_count,
    std::size_t tile_count, std::size_t memory_budget_bytes, bool generated,
    std::vector<CudaWeightedEriResult>& output, CudaWeightedEriDiagnostic& diagnostic,
    std::string& detail) {
  // Discard previous output capacity so a small-budget call cannot retain an
  // old larger allocation while reporting only its new logical result size.
  std::vector<CudaWeightedEriResult>{}.swap(output);
  diagnostic = {};
  detail.clear();
  std::size_t output_bytes = 0, result_peak = 0, input_bytes = 0;
  if ((record_count != 0U && records == nullptr) ||
      tile_count > std::numeric_limits<std::uint32_t>::max() ||
      !generativeqc::runtime::checked_multiply(record_count, sizeof(CudaWeightedEriPrimitive),
                                               input_bytes) ||
      !generativeqc::runtime::checked_multiply(tile_count, sizeof(CudaWeightedEriResult),
                                               output_bytes) ||
      !generativeqc::runtime::checked_multiply(output_bytes, 2U, result_peak) ||
      result_peak > memory_budget_bytes) {
    detail = "weighted ERI dimensions or numeric memory budget are invalid";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  for (std::size_t index = 0; index < record_count; ++index) {
    const auto& record = records[index];
    if (record.kind > 1U || record.output_tile >= tile_count) {
      detail = "weighted ERI record kind or output tile is invalid";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    for (unsigned slot = 0; slot < 4; ++slot) {
      if (!(record.exponents[slot] > 0.0) || !std::isfinite(record.exponents[slot])) {
        detail = "weighted ERI primitive exponents must be finite and positive";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
      unsigned total = 0;
      for (unsigned axis = 0; axis < 3; ++axis) {
        const auto angular = record.angular[slot][axis];
        if (angular > 3U || !std::isfinite(record.centers[slot][axis]) ||
            (record.kind == 1U && angular != static_cast<unsigned>(slot == 0U && axis == 0U))) {
          detail = "weighted ERI angular components or positions are invalid";
          return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
        }
        total += angular;
      }
      if (total > 3U) {
        detail = "weighted ERI primitive shells beyond f are unsupported";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
    }
    for (double weight : record.weights) {
      if (!std::isfinite(weight)) {
        detail = "external ERI weights must be finite";
        return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
      }
    }
    if (generated && record.kind == 1U)
      ++diagnostic.generated_records;
    else
      ++diagnostic.reference_records;
  }
  try {
    if (record_count == 0U) {
      output.resize(tile_count);
      diagnostic.host_peak_bytes = output_bytes;
      return GENERATIVEQC_STATUS_SUCCESS;
    }
    std::size_t capacity = std::min(
        record_count, (memory_budget_bytes - result_peak) / sizeof(CudaWeightedEriPrimitive));
    if (capacity == 0U) {
      detail = "weighted ERI budget cannot hold one primitive and its outputs";
      return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
    }
    auto error = cudaSetDevice(device_id);
    if (error != cudaSuccess) {
      detail = "weighted ERI CUDA device selection failed";
      return cuda_status(error);
    }
    int grid_x = 0;
    error = cudaDeviceGetAttribute(&grid_x, cudaDevAttrMaxGridDimX, device_id);
    if (error != cudaSuccess || grid_x <= 0) {
      detail = "weighted ERI CUDA launch capacity is unavailable";
      return cuda_status(error != cudaSuccess ? error : cudaErrorInvalidConfiguration);
    }
    // The highest angular order launches one thread per block. Its grid bound
    // also covers every wider launch without changing the ordered page walk.
    capacity = std::min(capacity, static_cast<std::size_t>(grid_x));
    struct Buffers {
      CudaWeightedEriPrimitive* records{};
      CudaWeightedEriResult* results{};
      cudaStream_t stream{};
      ~Buffers() {
        if (stream) (void)cudaStreamSynchronize(stream);
        if (records) (void)runtime::resource_cuda_free(records);
        if (results) (void)runtime::resource_cuda_free(results);
        if (stream) (void)cudaStreamDestroy(stream);
      }
    } buffers;
    error = cudaStreamCreateWithFlags(&buffers.stream, cudaStreamNonBlocking);
    if (error == cudaSuccess) error = runtime::resource_cuda_malloc(&buffers.results, output_bytes);
    if (error == cudaSuccess) {
      // The caller's lease does not guarantee that the optional input page
      // fits live. Keep the fixed result arena and shrink only failed pages.
      for (;;) {
        bool host_oom = false;
        error = runtime::resource_cuda_malloc(reinterpret_cast<void**>(&buffers.records),
                                              capacity * sizeof(*buffers.records), &host_oom);
        if (error != cudaErrorMemoryAllocation || host_oom || capacity == 1U) break;
        (void)cudaGetLastError();
        capacity /= 2U;
      }
    }
    if (error == cudaSuccess) {
      diagnostic.primitive_capacity = capacity;
      diagnostic.host_peak_bytes = output_bytes;
      diagnostic.device_peak_bytes = output_bytes + capacity * sizeof(CudaWeightedEriPrimitive);
    }
    if (error == cudaSuccess)
      error = cudaMemsetAsync(buffers.results, 0, output_bytes, buffers.stream);
    constexpr unsigned threads = 64U;
    for (std::size_t begin = 0; begin < record_count && error == cudaSuccess;) {
      const std::size_t count = std::min(capacity, record_count - begin);
      bool has_generated = false, has_reference = false;
      std::array<bool, 13> reference_orders{};
      for (std::size_t i = begin; i < begin + count; ++i) {
        if (generated && records[i].kind == 1U) {
          has_generated = true;
        } else {
          has_reference = true;
          unsigned order = 0;
          for (unsigned slot = 0; slot < 4; ++slot)
            for (unsigned axis = 0; axis < 3; ++axis) order += records[i].angular[slot][axis];
          reference_orders[order] = true;
        }
      }
      error = cudaMemcpyAsync(buffers.records, records + begin, count * sizeof(*records),
                              cudaMemcpyHostToDevice, buffers.stream);
      const unsigned blocks = static_cast<unsigned>((count + threads - 1U) / threads);
      if (error == cudaSuccess && has_reference) {
        for (unsigned order = 0; order < reference_orders.size() && error == cudaSuccess; ++order) {
          if (!reference_orders[order]) continue;
          // Higher-order Dual3 Hermite recurrences carry substantially larger
          // thread-local state. Do not make a sparse ffff request reserve that
          // state for 64 mostly-inactive lanes. Low orders retain the original
          // 64-thread launch; through-f correctness uses progressively smaller
          // blocks, preserving arithmetic and record/output semantics.
          const unsigned order_threads = order <= 4U    ? 64U
                                         : order <= 6U  ? 32U
                                         : order <= 8U  ? 16U
                                         : order <= 10U ? 4U
                                                        : 1U;
          const unsigned order_blocks =
              static_cast<unsigned>((count + order_threads - 1U) / order_threads);
          launch_weighted_eri_reference_kernel(order, order_blocks, order_threads, 0,
                                               buffers.stream, buffers.records, count, generated,
                                               buffers.results);
          error = cudaGetLastError();
        }
      }
      if (error == cudaSuccess && has_generated) {
        launch_weighted_eri_generated_psss_kernel(blocks, threads, 0, buffers.stream,
                                                  buffers.records, count, buffers.results);
        error = cudaGetLastError();
      }
      begin += count;
    }
    if (error == cudaSuccess) {
      output.resize(tile_count);
      error = cudaMemcpyAsync(output.data(), buffers.results, output_bytes, cudaMemcpyDeviceToHost,
                              buffers.stream);
    }
    if (error == cudaSuccess) error = cudaStreamSynchronize(buffers.stream);
    if (error != cudaSuccess) {
      output.clear();
      detail =
          std::string("CUDA external-weight ERI contraction failed: ") + cudaGetErrorString(error);
      return cuda_status(error);
    }
    for (const auto& result : output) {
      bool finite = std::isfinite(result.value);
      for (const auto& center : result.center) {
        for (double value : center) finite = finite && std::isfinite(value);
      }
      if (!finite) {
        output.clear();
        detail = "weighted ERI contraction overflowed or produced nonfinite values";
        return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
      }
    }
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const std::bad_alloc&) {
    output.clear();
    detail = "weighted ERI host allocation failed";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (const std::exception& error) {
    output.clear();
    detail = error.what();
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
}

}  // namespace generativeqc::scf
