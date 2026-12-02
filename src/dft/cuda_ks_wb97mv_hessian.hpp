#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "dft/cuda_grid_geometry.hpp"
#include "dft/cuda_ks_one_electron_response.hpp"
#include "dft/cuda_ks_wb97mv_df_nuclear.hpp"
#include "dft/cuda_ks_wb97mv_df_response.hpp"
#include "dft/cuda_ks_wb97mv_ecp_nuclear.hpp"
#include "dft/cuda_ks_wb97mv_nuclear_jk.hpp"
#include "dft/cuda_ks_wb97mv_response.hpp"

namespace generativeqc::dft {

struct CudaKsWb97mvHessianOptions {
  /** Independent response resources only; immutable borrowed SCF storage is
   * accounted by its producer. Every response owner and candidate is charged. */
  std::size_t max_device_bytes{2ULL << 30};
  std::size_t max_assembly_terms{1ULL << 30};
  std::uint64_t max_nuclear_pairs{16'777'216};
  /** Optional repeated-RHS CPKS representation, additionally constrained by
   * the response/aggregate budgets and the rotation-to-RHS amortization gate.
   * The extended ceiling accommodates up to 724 FP64 rotations in eligible
   * Direct RKS; other paths retain their smaller admission limit. Zero
   * retains physical GMRES. */
  std::size_t max_resident_cpks_bytes{4ULL << 20};
  /** Explicit cap on the dense cache of exact J/K derivatives and frozen HVP
   * columns. Unset uses the aggregate lease on wide grids and the ordinary
   * target otherwise. Zero keeps directional replay. */
  std::optional<std::size_t> max_frozen_exact_bytes{};
  std::size_t ordinary_frozen_exact_target_bytes{8ULL << 20};
  /** Explicit cap for the dense Cartesian H/S derivative cache. Unset uses
   * the remaining device lease on wide grids and the ordinary target otherwise.
   * Zero keeps per-column replay; standalone HVPs always use that path. */
  std::optional<std::size_t> max_frozen_core_bytes{};
  std::size_t ordinary_frozen_core_target_bytes{8ULL << 20};
  double symmetry_absolute_tolerance{2e-7};
  double symmetry_relative_tolerance{2e-7};
  response::CudaCpksOptions cpks{};
  CudaKsWb97mvResponseOptions induced{};
  CudaGridGeometryOptions geometry{.max_ao_replay_terms = 1ULL << 33};
  CudaWb97mvGridOptions grid{};
  // The mandatory planner bounds bytes and mathematical work before expanding
  // attraction centers. An additional fixed descriptor count is unnecessary.
  integrals::CudaOneElectronOptions one_electron{.max_jobs = SIZE_MAX};
  // SIZE_MAX selects the footprint bound of the stationary admission profile.
  CudaWb97mvJkOptions exact{.max_frozen_multi_right_bytes = SIZE_MAX};
  CudaWb97mvDfOptions fitted{};
  integrals::CudaDfNuclearOptions raw_df{.max_groups = SIZE_MAX};
  integrals::CudaEcpNuclearOptions ecp{};
};

inline constexpr std::size_t cuda_hessian_wide_resident_cpks_bytes = 64ULL << 20;

inline bool has_wide_dense_cuda_hessian_lease(const CudaKsWb97mvHessianOptions& options) noexcept {
  return options.max_resident_cpks_bytes >= cuda_hessian_wide_resident_cpks_bytes;
}

inline bool has_explicit_wide_cuda_hessian_capacity(
    const CudaKsWb97mvHessianOptions& options) noexcept {
  return options.max_device_bytes >= (8ULL << 30) &&
         options.grid.max_workspace_bytes >= (4ULL << 30) &&
         options.exact.max_workspace_bytes >= (3ULL << 30);
}

/** Resolve the finite wide dense work profile for callers that explicitly
 * reserve larger grid, integral and aggregate device arenas. The backend still
 * charges each actual allocation and retains its own numerical/work gates. */
inline void configure_wide_dense_cuda_hessian(CudaKsWb97mvHessianOptions& options) noexcept {
  if (!has_explicit_wide_cuda_hessian_capacity(options)) return;
  options.geometry.max_partition_pairs = 1ULL << 29;
  options.induced.max_device_bytes = 4ULL << 30;
  options.induced.max_direct_eri_evaluations = 1ULL << 27;
  options.induced.max_resident_integral_bytes = 1ULL << 30;
  options.one_electron.max_parallel_workspace_bytes = 768ULL << 20;
  options.max_resident_cpks_bytes = cuda_hessian_wide_resident_cpks_bytes;
  options.ordinary_frozen_exact_target_bytes = 32ULL << 20;
  options.ordinary_frozen_core_target_bytes = 64ULL << 20;
  options.exact.max_frozen_replay_candidates = 1ULL << 24;
  options.exact.max_primitive_component_evaluations = 1ULL << 31;
  options.exact.max_projection_terms = 1ULL << 31;
  options.exact.max_reduction_terms = 1ULL << 33;
}

/** Enable the 65–96 AO grid retry with factored adjoints within the existing arenas. */
inline void configure_factored_dense_cuda_hessian(CudaKsWb97mvHessianOptions& options) noexcept {
  // The factored plan cannot replay without both AO adjoint panels.
  // Quote their actual footprint with the unchanged grid and work limits.
  options.grid.max_nuclear_adjoint_bytes = options.grid.max_workspace_bytes;
  if (!has_wide_dense_cuda_hessian_lease(options)) return;

  options.grid.max_nuclear_affine_terms = 1ULL << 37;
  options.geometry.max_ao_jet_values = 1ULL << 29;
  options.geometry.max_ao_primitive_terms = 1ULL << 31;
}

template <class Prepare, class PrepareScreened>
generativeqc_status admit_cuda_hessian_exact_jk(const CudaWb97mvJkOptions& options,
                                                bool allow_screened, bool allow_wide_factored,
                                                Prepare&& prepare,
                                                PrepareScreened&& prepare_screened) {
  auto ordinary = options;
  ordinary.stream_frozen_windows = false;
  if (ordinary.max_frozen_multi_right_bytes == SIZE_MAX)
    ordinary.max_frozen_multi_right_bytes = 256ULL << 20;
  CudaWb97mvJkAdmissionFailure failure{};
  auto status = prepare(ordinary, &failure);
  if (status == GENERATIVEQC_STATUS_INVALID_ARGUMENT && allow_screened &&
      failure == CudaWb97mvJkAdmissionFailure::canonical_source_limit)
    status = prepare_screened(ordinary);

  // Exhaust the ordinary and certified routes before widening the unscreened census.
  if (status == GENERATIVEQC_STATUS_INVALID_ARGUMENT && allow_wide_factored) {
    auto wide = options;
    wide.max_source_groups = 1ULL << 22;
    wide.max_groups = 1ULL << 22;
    wide.max_primitive_component_evaluations = 1ULL << 36;
    wide.max_projection_terms = 1ULL << 36;
    wide.max_reduction_terms = 1ULL << 37;
    wide.source_tile = 4096;
    wide.max_batch_workspace_bytes = 384ULL << 20;
    wide.max_batch_projection_bytes = 96ULL << 20;
    // Bound the full mixed footprint by the wide batch lease. The planner
    // separately charges the incremental tail and the live owner staging.
    if (wide.max_frozen_multi_right_bytes == SIZE_MAX)
      wide.max_frozen_multi_right_bytes = wide.max_batch_workspace_bytes;
    status = prepare(wide, nullptr);
  }
  return status;
}

/** Select the storage contract before any workspace is admitted.
 * A dense-only owner may retain Cartesian-only providers; a combined owner
 * must also support arbitrary nuclear directions.
 */
enum class CudaKsWb97mvHessianMode {
  action_only,
  dense_and_action,
  dense_only,
  /** Correctness-only override; capability, capacity and physical audit still apply. */
  dense_only_force_projection_for_testing,
};

enum class CudaKsWb97mvHessianStatus { failed, response_not_converged, converged };

struct CudaKsWb97mvHessianResult {
  CudaKsWb97mvHessianStatus status{CudaKsWb97mvHessianStatus::failed};
  std::size_t completed_directions{};
  response::CudaCpksResult response{};
  const char* failure_check{};  // Static diagnostic; never part of the public ABI.
  bool converged() const noexcept { return status == CudaKsWb97mvHessianStatus::converged; }
};

struct CudaKsWb97mvHessianWork {
  std::size_t device_bytes{}, assembly_terms_per_direction{}, nuclear_pairs{};
  std::size_t cpks_operator_bytes{}, cpks_operator_columns{}, cpks_cached_actions{},
      cpks_physical_checks{};
  std::size_t cpks_proposal_iterations{}, cpks_proposal_seeds{}, cpks_strict_iterations{};
  std::size_t frozen_exact_bytes{}, frozen_exact_columns{}, frozen_exact_contractions{};
  std::size_t frozen_core_bytes{}, frozen_core_columns{}, frozen_core_contractions{};
  std::uint64_t attempted_directions{}, completed_directions{}, published_hvps{},
      published_hessians{}, correction_directions{};
  CudaKsWb97mvResponseWork induced{};
  CudaGridGeometryWork geometry{}, vv10_geometry{};
  CudaWb97mvGridWork grid{}, separate_vv10{};
  CudaKsOneElectronWork one_electron{};
  CudaWb97mvJkWork exact{};
  CudaWb97mvDfWork fitted{};
  integrals::CudaDfNuclearWork raw_df{};
  CudaWb97mvDfWork fitted_range{};
  integrals::CudaDfNuclearWork raw_df_range{};
  integrals::CudaEcpNuclearWork ecp{};
};

/** Stationary compiler-AD nuclear HVP/Hessian on a live accepted KS state.
 * Canonical LDA/PBE/PBE0/B3LYP and WB97M-V can use qualified Direct, full-rank
 * fitted and residual ECP sources. WB97M-V retains the accepted exact or fitted
 * LR operator. RKS/UKS and basis representation follow the producer bindings.
 * Linked closure is mandatory:
 * no Python, runtime compilation, finite differences or exact-for-DF fallback.
 * Preparation allocates explicitly charged independent arenas. Actions allocate
 * nothing and never overwrite ordinary SCF/DF/occupied-projection scratch.
 * Action-only owners omit dense staging and repeated-RHS caches; they reject
 * hessian() without attempting a response or modifying caller storage.
 *
 * Retain the batch and exclude concurrent access for this nonmovable owner's
 * entire lifetime. All calls use the producer device and ordinary stream. HVP
 * output is [atom,xyz]; Hessian is row-major [left_coordinate,right_coordinate].
 * Complete candidates are private until response convergence, finite/symmetry
 * gates and live-owner reauthentication pass. A successful CUDA return alone
 * does not imply response convergence: inspect result.converged(). No symmetry
 * repair is performed. Rejected calls preserve published output, except that a
 * CUDA fault during the final copy invalidates that output.
 */
class CudaKsWb97mvHessian {
 public:
  CudaKsWb97mvHessian();
  ~CudaKsWb97mvHessian();
  CudaKsWb97mvHessian(const CudaKsWb97mvHessian&) = delete;
  CudaKsWb97mvHessian& operator=(const CudaKsWb97mvHessian&) = delete;
  CudaKsWb97mvHessian(CudaKsWb97mvHessian&&) = delete;
  CudaKsWb97mvHessian& operator=(CudaKsWb97mvHessian&&) = delete;

  generativeqc_status prepare(methods::PreparedBatch& batch, std::size_t item,
                              const CudaKsFinalStateToken& expected, CudaKsWb97mvHessianMode mode,
                              const CudaKsWb97mvHessianOptions& options, std::string& detail);
  cudaError_t apply(const double* direction, double* output, cudaStream_t stream,
                    CudaKsWb97mvHessianResult& result) noexcept;
  cudaError_t hessian(double* output, cudaStream_t stream,
                      CudaKsWb97mvHessianResult& result) noexcept;
  CudaKsWb97mvHessianWork work() const noexcept;

 private:
  cudaError_t hessian_attempt(double* output, cudaStream_t stream,
                              CudaKsWb97mvHessianResult& result, bool allow_cartesian_column,
                              bool& repair_exhausted) noexcept;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace generativeqc::dft
