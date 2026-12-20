#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace generativeqc::scf::cuda_execution {

/** Cold restricted-reference safeguard. Both pointers borrow existing DIIS
 * counters; null leaves ordinary, fitted and warm solves unchanged. Large
 * initial proposals are mixed convexly and their DIIS history is retired.
 * Acceptance and reported density RMS always use the undamped proposal. */
struct ReferenceStartup {
  std::uint32_t* history_count{};
  std::uint32_t* history_head{};
};

/** Reduce the last evaluated FDS-SDF without allocating a host matrix on failure. */
void launch_physical_residual_rms(cudaStream_t stream, std::size_t size, const double* residual,
                                  double* result);

/** Preserve launch geometry, stream and per-item state routing. */
void launch_compute_energy_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                  cudaStream_t stream, std::int32_t batch_size, std::int32_t nbf,
                                  const double* density, const double* hcore, const double* fock,
                                  const double* nuclear_repulsion, const std::uint8_t* active,
                                  double* energy);

/** Preserve launch geometry, stream and per-item state routing. */
void launch_compute_uhf_energy_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                      cudaStream_t stream, std::int32_t batch_size,
                                      std::int32_t nbf, const double* density, const double* hcore,
                                      const double* fock, const double* nuclear_repulsion,
                                      const std::uint8_t* active, double* energy);

/** A supplied physical residual adds the owner-qualified HF stationarity limit
 * to the iterative stop. Null is for compatibility callers/coarse refinement only. Each
 * block must contain exactly one warp, or the explicit RHF-only 256-thread
 * specialization; residuals precede DIIS extrapolation. The latter changes
 * FP64 RMS reduction order but preserves the scalar physical policy.
 * A nonzero per-item approximate census defers this test to target refinement;
 * exact neighbors retain the gate. Refinement must pass a null census.
 * Incremental HF may supply its controller/census to enter sticky full-only
 * energy refinement while approaching stationarity, without relaxing acceptance
 * or retaining a reconstructed energy baseline. A current full evaluation can
 * establish the first usable baseline. Other callers pass nulls.
 * Orbital mode requires X^T(FDS-SDF)X, not the raw AO residual, and uses its
 * Frobenius norm / sqrt(2). The density RMS remains an additional native gate. */
void launch_update_convergence_kernel(
    bool retain_converged_density, dim3 grid, dim3 block, std::size_t shared_bytes,
    cudaStream_t stream, std::int32_t batch_size, std::int32_t nbf, double energy_tolerance,
    double density_tolerance, bool guard_energy_roundoff, const double* energy,
    double* previous_energy, const double* next_density, double* density, std::uint8_t* active,
    std::uint8_t* converged, std::uint32_t* iterations, double* energy_change, double* density_rms,
    const double* physical_residual = nullptr,
    const std::uint32_t* approximate_item_census = nullptr, bool qualified_owner = false,
    std::uint32_t* incremental_delta_updates = nullptr,
    const unsigned long long* incremental_delta_build_count = nullptr,
    ReferenceStartup reference_startup = {}, bool orbital_gradient = false);

/** UHF counterpart; the physical maximum covers both spin channels. */
void launch_update_uhf_convergence_kernel(
    bool retain_converged_density, dim3 grid, dim3 block, std::size_t shared_bytes,
    cudaStream_t stream, std::int32_t batch_size, std::int32_t nbf, double energy_tolerance,
    double density_tolerance, bool guard_energy_roundoff, const double* energy,
    double* previous_energy, const double* next_density, double* density, std::uint8_t* active,
    std::uint8_t* converged, std::uint32_t* iterations, double* energy_change, double* density_rms,
    const double* physical_residual = nullptr,
    const std::uint32_t* approximate_item_census = nullptr, bool qualified_owner = false,
    std::uint32_t* incremental_delta_updates = nullptr,
    const unsigned long long* incremental_delta_build_count = nullptr);

/** Validate the rebuilt force determinant, clearing convergence on a failed
 * physical residual. One warp per item; tested_count counts all active items,
 * including rejected ones, and must be zeroed by the caller. No host products. */
void launch_validate_force_residual_kernel(
    cudaStream_t stream, std::int32_t batch_size, std::int32_t spin_count, std::int32_t nbf,
    double density_tolerance, const double* physical_residual, std::uint8_t* active,
    std::uint8_t* converged, std::uint32_t* tested_count, std::uint8_t* tested_items,
    double energy_tolerance = 1e-10, bool qualified_owner = false, bool orbital_gradient = false);

/** Preserve launch geometry, stream and per-item state routing. */
void launch_tail_rhf_loop_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                 cudaStream_t stream, std::int32_t batch_size,
                                 std::uint32_t maximum_iterations, const std::uint8_t* active,
                                 const std::uint32_t* iterations);

/** Preserve launch geometry, stream and per-item state routing. */
void launch_select_converged_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                    cudaStream_t stream, std::int32_t batch_size,
                                    const std::uint8_t* converged, const std::uint8_t* failed,
                                    std::uint8_t* active);

/** Preserve launch geometry, stream and per-item state routing. */
void launch_enter_target_refinement_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                           cudaStream_t stream, std::int32_t batch_size,
                                           const std::uint32_t* item_census, std::uint8_t* active,
                                           std::uint8_t* converged, const std::uint8_t* failed,
                                           std::uint32_t* iterations, double* previous_energy,
                                           double* energy_change, double* density_rms,
                                           std::uint32_t* diis_count, std::uint32_t* diis_head,
                                           bool refine_all = false);

/** Preserve launch geometry, stream and per-item state routing. */
void launch_select_final_fock_rebuild_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                             cudaStream_t stream, std::int32_t batch_size,
                                             double reuse_density_rms, const double* density_rms,
                                             const std::uint8_t* converged,
                                             const std::uint8_t* failed, std::uint8_t* reuse_mask,
                                             std::uint8_t* active, std::uint32_t* rebuild_count);

/** Reduce Tr((S D_alpha)(S D_beta)) per system from batched [S D_alpha, S D_beta]. */
void launch_uhf_spin_overlap_trace_kernel(cudaStream_t stream, std::int32_t batch_size,
                                          std::int32_t nbf, const double* overlap_density,
                                          double* trace);

}  // namespace generativeqc::scf::cuda_execution
