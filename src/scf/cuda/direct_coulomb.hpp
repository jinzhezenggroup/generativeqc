#pragma once

#include <cuda_runtime_api.h>

#include <functional>
#include <memory>
#include <vector>

#include "runtime/cuda_device_facts.hpp"
#include "scf/cuda/direct_fock_lowering.hpp"
#include "scf/cuda/direct_force_schedule.hpp"
#include "scf/cuda/direct_jk_kernels.hpp"
#include "scf/cuda/direct_spd_force_schedule.hpp"
#include "scf/cuda/packed_basis.hpp"
#include "scf/cuda/topology.hpp"
#include "scf/direct_block_schedule.hpp"

namespace generativeqc::scf {
struct CudaDerivativeSourceView;
struct DirectForcePrecisionRequest;
}  // namespace generativeqc::scf

namespace generativeqc::scf::cuda_execution {

struct MatrixLibraryResources;

struct ShellPairDensityBounds;

/** Freeze source recurrence controls behind the shared preparation boundary.
 * The canonical provider stays independent of the HF runtime policy header.
 */
void configure_direct_coulomb_recurrence(DeviceBatch& batch) noexcept;

/** Capture only exact weighted-force arithmetic, without changing Fock policy. */
void configure_direct_weighted_force_response(DeviceBatch& batch) noexcept;

/** Capture the experimental coarse gate without changing integral precision. */
void configure_direct_block_screening(DeviceBatch& batch) noexcept;

/** Read before arena sizing; retained owners freeze this storage choice. */
bool direct_fp32_block_screening_requested() noexcept;

/** Query the opt-in at preparation only; optional retained storage freezes it.
 * This adapter keeps canonical providers independent of HF policy headers.
 */
bool direct_shared_rsh_values_requested() noexcept;

/** Optional geometry owner for the generated pure-J consumer. It borrows the
 * direct provider's stream and public basis metadata, and owns bounded shell
 * topology, Cartesian transforms and scratch. No quartet list is materialized.
 */
struct GeneratedCoulombPlan {
  runtime::CudaStackLease stack_lease;
  DeviceBatch batch{};
  cudaStream_t stream{};
  std::vector<void*> allocations;
  std::size_t device_bytes{}, host_preparation_bytes{};
  std::uint64_t class_mask{}, value_class_mask{};
  /** Geometry-bound J lowering selection; K retains an independent mask. */
  std::uint64_t rys_fock_mask{};
  /** True only when generated/native streaming value consumers cover every
   * present shell class without the bounded higher-l fallback. */
  bool value_capability{true};
  unsigned worker_blocks{};
  int fp32_fp64_ratio{};
  double screening{};
  /** Coulomb owns two contiguous Cartesian planes: sum followed by rounding
   * correction. Every J writer shares them; projection folds once per build.
   * Compensation improves accuracy, not a bitwise-reproducibility guarantee. */
  double *density{}, *coulomb{}, *temporary{}, *total_density{}, *zero{}, *schwarz{},
      *shell_bounds{};
  ShellPairDensityBounds* shell_pair_density_bounds{};
  double *system_density_bounds{}, *system_pair_density_bounds{};
  std::uint8_t* active{};
  std::uint32_t* heads{};
  const std::uint32_t* pair_order{};
  const std::uint32_t* pair_class_offsets{};
  /** Exact shell-local support bounds for both orientations of C. Density is
   * the executed span envelope, not the number of nonzero coefficients. */
  const std::int32_t* projection_spans{};
  std::size_t projection_span_elements{}, projection_dense_elements{};
  GeneratedShellPairStream* topology{};
  /** Optional borrowed profiler array, one entry per direct shell class.
   * Counts admitted streaming J task dispatches, not primitive recurrences or
   * rejected candidates. Bounded fallback classes are unobserved. The caller
   * owns zeroing, charged storage and stream-ordered lifetime; null in normal
   * execution. These intrusive observations must not supply clean timing. */
  unsigned long long* admitted_shell_counts{};
  ~GeneratedCoulombPlan();
};

/** Unsupported angular classes or insufficient optional capacity return null.
 * CUDA execution failures propagate; only allocation failure selects fallback.
 */
std::unique_ptr<GeneratedCoulombPlan> prepare_generated_coulomb(
    const HostBatch& host, DeviceBatch borrowed, cudaStream_t stream, int device, double screening,
    std::size_t budget, bool allow_bounded_shell_fallback = false,
    detail::BoundedDirectHostSchedule* bounded_schedule = nullptr);

/** Enqueue compensated raw J from total spin density in public AO order.
 * The same stream owns every transform, scatter and projection; no host copies.
 */
cudaError_t enqueue_generated_coulomb(GeneratedCoulombPlan& plan, const double* density,
                                      const double* beta, double* coulomb,
                                      const MatrixLibraryResources* matrix_resources = nullptr);

/** Optional raw-K owner layered on the generated-J geometry/topology owner.
 * Direct CUDA plans prefer complete generated/native value coverage when the
 * optional device budget admits it. Bounded through-f values require an
 * explicit qualification opt-in on CudaDirectJkPlan. Density screening uses
 * the same shell-pair reductions as Direct HF. The bounded lease supports
 * strict-FP64 SR/LR value K; generated streaming classes remain full-range.
 */
struct GeneratedExchangePlan {
  std::unique_ptr<GeneratedCoulombPlan> shared;
  std::vector<void*> allocations;
  std::size_t device_bytes{}, host_preparation_bytes{};
  /** Prepared strict-K choices never inherit the J owner's preference. */
  DirectExchangeSelection selection{};
  double *public_spin{}, *direct_spin{}, *direct_exchange{};
  double *density_temporary{}, *fock_temporary{}, *public_exchange{};
  ShellPairDensityBounds* shell_pair_density_bounds{};
  double *system_density_bounds{}, *system_pair_density_bounds{};
  std::uint32_t* heads{};
  GeneratedShellPairStream* topology{};
  // Optional bounded Direct-HF lease. Value fallback and stationary forces
  // share immutable shell topology, screening metadata and one cursor.
  bool force_capability{}, bounded_value_capability{};
  /** Experimental schedule only; false retains the qualified single traversal. */
  bool angular_force_opt_in{};
  /** Immutable owner choice; unsupported leases keep the incumbent scheduler. */
  DirectSpdForceSchedule spd_force_schedule{DirectSpdForceSchedule::Incumbent};
  /** Optional complete psss lease consumed by the shared force scheduler.
   * Storage is charged to this owner; an empty lease retains bounded execution. */
  DirectForceResidentBraSchedule force_resident_bra{};
  const std::uint32_t* bounded_pair_order{};
  /** Optional geometry-live row index; owned by allocations, never by a call. */
  detail::BoundedDirectBlockDomain bounded_block_domain{};
  std::uint32_t* bounded_value_overflow{};
  double *shell_pair_block_bounds{}, *force{};
  unsigned long long* force_cursor{};
  /** Same borrowed streaming-task census as the J owner, but for raw K.
   * The separate array prevents a J traversal being mislabeled as K work. */
  unsigned long long* admitted_shell_counts{};
  ~GeneratedExchangePlan();
};

/** Prepare the generated J+full-range-K owner within one explicit budget.
 * Through-f callers may retain HF's bounded shell fallback for value and force
 * classes not owned by generated/native streaming consumers. */
std::unique_ptr<GeneratedExchangePlan> prepare_generated_exchange(
    const HostBatch& host, DeviceBatch borrowed, cudaStream_t stream, int device, double screening,
    std::size_t budget, bool force_capability = false, bool allow_bounded_shell_fallback = false);

/** Enqueue a complete raw J through generated/native classes plus the bounded
 * higher-l shell fallback owned by the exchange plan. */
cudaError_t enqueue_generated_coulomb(GeneratedExchangePlan& plan, bool unrestricted,
                                      const double* alpha, const double* beta, double* coulomb,
                                      const MatrixLibraryResources* matrix_resources = nullptr);

/** Enqueue positive raw K in public AO order. UHF returns independent alpha/beta
 * matrices. The caller owns output buffers on the same device/stream.
 * A nonnegative proposal_screening explicitly selects a coarser full-range
 * value action, without mutating the prepared source or its derivative cutoff.
 * The default -1 preserves the prepared physical screening contract.
 */
cudaError_t enqueue_generated_exchange(GeneratedExchangePlan& plan, bool unrestricted,
                                       const double* alpha, const double* beta,
                                       double* alpha_exchange, double* beta_exchange,
                                       DirectCoulombRange range = DirectCoulombRange::Full,
                                       double omega = 0.0, double proposal_screening = -1.0,
                                       const MatrixLibraryResources* matrix_resources = nullptr);

/** Enqueue primary full-range J/K plus one SR/LR correction after a
 * single public-to-Cartesian spin-density transform and shell-density-bound
 * reduction. Through-f bounded shell value capability is required. */
cudaError_t enqueue_generated_rsh_values(GeneratedExchangePlan& plan, bool unrestricted,
                                         const double* alpha, const double* beta, double* coulomb,
                                         double* full_alpha_exchange, double* full_beta_exchange,
                                         double* range_alpha_exchange, double* range_beta_exchange,
                                         DirectCoulombRange range, double omega);

/** Execute separate full-range J' and K' fixed-density energy derivatives
 * through the retained shell topology. Output is source-major [J,K], each
 * containing 3*atom_count energy-gradient values. The public AO density stays
 * resident; this routine transforms it to the owner's Cartesian basis once.
 * separate_sources=false publishes one J+K block after precontracting the
 * cotangents, using the same scientific weights and screened shell domain.
 * bilinear=true treats alpha/beta as D/P for one unscreened restricted item,
 * and differentiates the shared quadratic weights in the same shell consumer. */
cudaError_t execute_generated_full_range_energy_derivatives(
    GeneratedExchangePlan& plan, bool unrestricted, const double* alpha, const double* beta,
    double coulomb_coefficient, double exchange_coefficient, std::vector<double>& derivatives,
    bool separate_sources = true, bool allow_spatial_default = false, bool bilinear = false,
    DirectForcePrecisionRequest* precision = nullptr);

/** Consume the same generated J/K channels directly on their owning stream.
 * No host gradient is allocated or copied. The callback must enqueue its copy
 * before provider scratch is reused; an exceptional submission is drained.
 * separate_sources=false publishes a restricted total-only FullRangeJkSum
 * force channel, with the existing weights combined before differentiation. */
cudaError_t consume_generated_full_range_energy_derivatives(
    GeneratedExchangePlan& plan, bool unrestricted, const double* alpha, const double* beta,
    double coulomb_coefficient, double exchange_coefficient,
    const std::function<void(const CudaDerivativeSourceView&)>& consumer,
    bool separate_sources = true, bool allow_spatial_default = false,
    DirectForcePrecisionRequest* precision = nullptr);

/** Stationary RSH sources [J(full), K(short), K(long)] through one retained
 * shell owner, one public-to-Cartesian density transform and one bounded shell
 * traversal. */
cudaError_t consume_generated_rsh_energy_derivatives(
    GeneratedExchangePlan& plan, bool unrestricted, const double* alpha, const double* beta,
    double cj, double short_ck, double long_ck, double omega,
    const std::function<void(const CudaDerivativeSourceView&)>& consumer);

cudaError_t execute_generated_rsh_energy_derivatives(GeneratedExchangePlan& plan, bool unrestricted,
                                                     const double* alpha, const double* beta,
                                                     double coulomb_coefficient,
                                                     double short_exchange_coefficient,
                                                     double long_exchange_coefficient, double omega,
                                                     std::vector<double>& derivatives);

}  // namespace generativeqc::scf::cuda_execution
