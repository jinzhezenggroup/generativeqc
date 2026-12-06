#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <array>
#include <limits>
#include <optional>

#include "runtime/cuda_target_info.hpp"
#include "scf/cuda/df_md_owner.hpp"
#include "scf/cuda_density_fitting.hpp"
#include "scf/cuda_density_fitting_final_state.hpp"
#include "solver/cuda/symmetric_eigen_handles.hpp"
#include "tensor/cuda_vector_contraction.hpp"

namespace generativeqc::scf {

namespace cuda_df {
std::uint64_t next_factor_basis_identity() noexcept;
}

/** Private storage owner shared by DF setup, J/K and response adapters.
 * Public callers retain the existing opaque handle. The integral source and
 * forward eigensystem have exactly one owner; execution functions borrow them.
 */
struct CudaDensityFittingJkPlan {
  // Process-unique lifetime token binds orbital factors to this immutable
  // geometry/basis/metric source; dimensions and recycled addresses cannot.
  std::uint64_t factor_basis_identity{cuda_df::next_factor_basis_identity()};
  // Survives persistent-state rebuilds, so topology/occupation changes cannot
  // restart the epoch and authorize a previous device solve's final frame.
  std::uint64_t final_state_solve_epoch{};
  // Frozen at creation: lazy SCF factors may only use a plan that reserved
  // their capacity. High-level caches rebuild when the policy changes.
  bool occupied_scf_reserved{};
  // Method-authorized hint frozen with the reservation; zero denotes unknown
  // reference, UHF, or a budget/layout fallback that cannot use auto factors.
  std::size_t automatic_rhf_rank{};
  // HF cache identity: property changes alter the value/response partition.
  // Direct fixed-tile consumers keep the default compatibility value zero.
  std::size_t scf_value_budget_bytes{};
  // High-level SCF planning includes this history before selecting K panels.
  // Compatibility fixed-point callers retain zero and allocate no DIIS state.
  unsigned scf_diis_history{};
  int device_id{-1};
  double metric_relative_threshold{};
  std::size_t batch_size{};
  std::size_t nbf{};
  std::size_t naux{};
  // Effective stored auxiliary rows in three_center. Equals naux for full-rank,
  // dense, streamed, or raw plans; equals metric_effective_rank[0] when a
  // single packed rank-deficient plan stores only retained eigenmodes.
  std::size_t stored_naux{};
  std::size_t matrix_elements{};
  std::size_t tensor_elements_per_system{};
  // Logical dense extent above preserves public contracts. Stored strides and
  // scratch capacities below are explicit; packed views never borrow dense strides.
  DfValueStorageOptions value_storage{};
  std::size_t stored_pair_count{}, stored_tensor_elements_per_system{};
  std::size_t projection_capacity{}, panel_capacity{};
  double* packed_raw{};
  std::size_t auxiliary_tile{};
  std::size_t ao_pair_tile{};
  std::size_t row_tile{};
  cudaStream_t stream{};
  cublasHandle_t blas{};
  // Canonical Coulomb contractions borrow this plan's exclusive
  // immutable handle/stream. Bindings are destroyed before either resource.
  std::unique_ptr<tensor::CudaVectorContraction> charge_contraction, coulomb_contraction;
  // Streamed metric views have at most two physical extents (full/tail),
  // independent of the number of panels. No plans are created during replay.
  std::array<std::unique_ptr<tensor::CudaVectorContraction>, 2> metric_charge, metric_potential;
  std::unique_ptr<tensor::CudaVectorContraction> metric_project, metric_rotate;
  std::size_t coulomb_binding_host_bytes() const noexcept {
    std::size_t count = bool(charge_contraction) + bool(coulomb_contraction) +
                        bool(metric_project) + bool(metric_rotate);
    for (std::size_t i = 0; i != metric_charge.size(); ++i)
      count += bool(metric_charge[i]) + bool(metric_potential[i]);
    return count * sizeof(tensor::CudaVectorContraction);
  }
  ::generativeqc::solver::cuda::PreparedSymmetricEigenHandles eigen_handles;
  double* three_center{};
  // Single packed full-rank owners may keep E=A Q lambda^-1/2 instead of
  // B=E Q^T. J/K contract the entire auxiliary axis in either gauge. Response
  // views must carry this choice, including leases on the final E*C projection.
  // Raw, dense, paired-raw and rank-truncated owners retain the symmetric gauge.
  bool resident_spectral_factors{};
  // Full-rank F=L^-1 A gauge. Setup borrows the scaled-eigenvector
  // slot for L, then retains L^-1 here for the physical force reverse map.
  // The spectral metric remains intact for rank diagnostics and raw fallbacks.
  bool resident_cholesky_factors{};
  double* cholesky_response_root{};
  // Full-rank pure J owns raw A in three_center instead of a fitted tensor.
  // No alias is installed in packed_raw: destruction retains one allocation.
  bool resident_raw_coulomb{};
  double* primary_density{};
  double* secondary_density{};
  double* total_density{};
  double* auxiliary_density{};
  double* coulomb{};
  double* alpha_exchange{};
  double* beta_exchange{};
  double* auxiliary_tile_values{};
  double* exchange_intermediate{};
  double* exchange_contributions{};
  // Dense resident exchange preserves raw A[Q,mu,nu] in the contribution
  // allocation and fits K into the other two buffers. Packed plans instead
  // own immutable packed_raw separately; all three buffers remain mutable.
  // Both raw representations retain every discarded metric direction.
  bool resident_raw_valid{};
  // An exclusive lease on U[mu,i,Q] in auxiliary_tile_values. Only the
  // validated final physical RHF K publishes it. Every scratch writer and
  // new solve revokes it before submission, including unsuccessful attempts.
  std::optional<CudaDfFinalStateToken> final_projection_token;
  // Method-neutral evidence that the most recently submitted occupied-K build
  // left a complete resident U=B*C factor in auxiliary_tile_values. Rank zero
  // means no such projection is live. This is execution provenance only; a
  // method owner must still bind it to its own exact final-state identity.
  std::size_t completed_occupied_projection_rank{};
  // Rank and allocation identity can repeat after a later scratch writer.
  // Bind method-level leases to the exact write generation as well. Saturation
  // permanently disables this optional reuse rather than wrapping to an old lease.
  std::uint64_t projection_scratch_generation{};
  void revoke_projection_leases() noexcept {
    final_projection_token.reset();
    completed_occupied_projection_rank = 0;
    if (projection_scratch_generation != std::numeric_limits<std::uint64_t>::max())
      ++projection_scratch_generation;
  }
  // Reconstructing raw projections from whitened U is valid only when every
  // metric direction survived the forward cutoff. Rank boundaries still use
  // the existing spectral-response validity check.
  std::vector<std::uint8_t> metric_full_rank;
  std::vector<std::size_t> metric_effective_rank;
  bool resident_exchange_enabled{};
  bool packed_projection_blas{};
  bool packed_projection_auto{};
  runtime::CudaTargetInfo lowering_target;
  // Independent of projection overrides; frozen before any captured Gram.
  bool occupied_gram_library_capable{};
  bool triangular_exchange{};
  bool flat_dense_exchange{};
  bool cooperative_diis{};
  // The prepared HF owner binds the exact immutable host allocations from
  // which setup copied A. Their vector storage survives moves into/out of the
  // prepared cache. Standalone tensor callers have no such source lease and
  // retain upload semantics. No host tensor is copied for this binding.
  const double* response_host_raw{};
  const core::Atom *response_orbital_atoms{}, *response_auxiliary_atoms{};
  const core::Shell *response_orbital_shells{}, *response_auxiliary_shells{};
  generativeqc_basis_representation response_orbital_representation{},
      response_auxiliary_representation{};
  double* exchange_tile_output{};
  double* exchange_density_column_major{};
  // Every value plan keeps its forward eigensystem for the spectral force
  // reverse map. Ownership moves out of setup; no extra setup allocation or
  // host copy of M/M+ is needed, including for rank-deficient metrics.
  double* metric_eigenvectors{};
  double* metric_eigenvalues{};
  std::vector<std::uint8_t> metric_response_valid;
  // True means B is regenerated, not merely that contraction Q is partial.
  // Retained generated B can share bounded full-AO-row contraction scratch.
  // The source and its metric policy are immutable for this plan's lifetime.
  // X is shared by materialization/J/K and the spectral force response.
  bool streamed{};
  CudaDensityFittingIntegralSource* integral_source{};
  // Optional pure-J contractions borrow this plan's stream and metric. Keep
  // the incumbent source for forces and explicit resource/domain fallbacks.
  cuda_execution::CudaDfMdOwner* md_coulomb{};
  cuda_execution::CudaDfMdResources md_coulomb_resources{};
  double* inverse_square_roots{};
  // Optional generated raw A[pair,P], bound to this geometry/source. It never
  // aliases density-dependent U or replaces device-resident fitted values.
  std::vector<double> host_raw_three_center;
  std::size_t host_panel_policy_limit{std::numeric_limits<std::size_t>::max()};
  bool host_panel_automatic{true};
  std::uint64_t host_panel_hits{}, host_panel_h2d_bytes{};
  std::vector<double> streamed_raw_three_center;
  std::vector<double> streamed_inverse_square_roots;
  // Opaque persistent SCF state.  The definition lives with the device
  // solver state owner so this private plan layout never exposes CUDA graph
  // or cuSOLVER implementation types to callers.
  void* persistent_scf_state{};
  // Ordinary AO setup/final eigen operations share the existing handles while
  // retaining one bounded scratch frame, separate from captured SCF state.
  void* ordinary_eigensystem{};
  // Serialized FP64 final validation/projection storage, separate from graphs.
  void* final_validation{};
};

}  // namespace generativeqc::scf
