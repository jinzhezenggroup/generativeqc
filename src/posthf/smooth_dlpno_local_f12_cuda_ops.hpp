#ifndef GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_CUDA_OPS_HPP
#define GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_CUDA_OPS_HPP

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

#include "posthf/f12_runtime.hpp"
#include "posthf/smooth_dlpno_sparse.hpp"
#include "tensor/cpu_linalg.hpp"

#if GENERATIVEQC_HAS_CUDA

namespace generativeqc::f12::cuda_ops {

/** Stream-bound, budget-aware CUDA execution context shared across `MolecularF12ForceSession`
 *  batched AO<->MO transforms, extended DF Fock/CABS AOT kernels, CPHF Fock response, and
 *  pair-local F12/CCSD-F12b contractions (#3621 §5). */
struct MolF12CudaContext;
struct MolF12CudaContextDeleter {
  void operator()(MolF12CudaContext* ptr) const noexcept;
};
using MolF12CudaContextPtr = std::unique_ptr<MolF12CudaContext, MolF12CudaContextDeleter>;

/** Create a CUDA context bound to `device_id` with explicit device memory budget (0 = unlimited).
 */
[[nodiscard]] MolF12CudaContextPtr create_mol_f12_cuda_context(
    int device_id, std::size_t device_memory_budget_bytes = 0);

/** Lazily create (within remaining device budget) and return the non-owning SparseCudaContext
 *  handle bound to the same CUDA device for sparse CC/Λ contractions. */
[[nodiscard]] local_cc::SparseCudaContext* get_sparse_cuda_context(MolF12CudaContext* ctx);

/** Synchronize and release the lazily created sparse CUDA context (if any) so downstream
 *  molecular OBS pullback work can use the full caller device budget. */
void release_sparse_cuda_context(MolF12CudaContext* ctx) noexcept;

/** Synchronize `ctx` and release temporary scratch/CPHF buffers so downstream child engines
 *  (sparse CC/Λ or dense CC) receive maximum device headroom within `device_memory_budget_bytes`.
 */
void release_scratch_cuda(MolF12CudaContext* ctx);

/** Return exact live allocated device bytes held by `ctx` (including cuBLAS workspace). */
[[nodiscard]] std::size_t allocated_bytes_cuda(const MolF12CudaContext* ctx) noexcept;

/** Fold an external child device peak (e.g. sparse CC or dense CC engine running concurrently with
 *  `ctx`'s retained buffers) into `ctx`'s forward/reverse telemetry peaks. */
void record_external_peak_cuda(MolF12CudaContext* ctx, std::size_t combined_peak_bytes,
                               bool is_reverse) noexcept;

/** Read cumulative forward/reverse telemetry recorded on `ctx`. */
[[nodiscard]] const local_cc::SparseCudaTelemetry& forward_telemetry(
    const MolF12CudaContext* ctx) noexcept;
[[nodiscard]] const local_cc::SparseCudaTelemetry& reverse_telemetry(
    const MolF12CudaContext* ctx) noexcept;
[[nodiscard]] local_cc::SparseCudaTelemetry* forward_telemetry_mut(MolF12CudaContext* ctx) noexcept;
[[nodiscard]] local_cc::SparseCudaTelemetry* reverse_telemetry_mut(MolF12CudaContext* ctx) noexcept;

/** Batched GPU AO->MO transform: `out_mo[(row_begin+lp)*n_ri*n_ri] = C_ri^T * A_ao[lp] * C_ri`
 *  where `ao_3c` is stored aux-fastest `[n_ao * n_ao, n_aux_tile]`. */
void transform_ri_all_3c_cuda(MolF12CudaContext* ctx, const std::vector<double>& ao_3c,
                              std::size_t n_ao, std::size_t n_aux_tile,
                              const std::vector<double>& c_ri, std::size_t n_ri,
                              std::vector<double>& out_mo, std::size_t row_begin = 0);

/** Batched GPU occupied-left AO->MO transform:
 *  `out_by_occ[i][(row_begin+lp)*n_ri + q] = (C_occ_ri^T * A_ao[lp] * C_ri)[i, q]`
 *  where `ao_3c` is stored aux-fastest `[n_ao * n_ao, n_aux_tile]`. */
void transform_occ_ri_3c_cuda(MolF12CudaContext* ctx, const std::vector<double>& ao_3c,
                              std::size_t n_ao, std::size_t n_aux_tile,
                              const std::vector<double>& c_occ_ri, const std::vector<double>& c_ri,
                              std::size_t n_occ, std::size_t n_ri,
                              std::vector<std::vector<double>>& out_by_occ,
                              std::size_t row_begin = 0);

/** Batched GPU OBS AO->MO transform: `out_mo[(row_begin+lp)*n_mo*n_mo] = C_obs^T * A_obs[lp] *
 * C_obs` extracting the leading `[n_obs_ao, n_obs_ao]` block from `ao_3c` of stride `n_ao_stride`.
 */
void transform_obs_3c_cuda(MolF12CudaContext* ctx, const std::vector<double>& ao_3c,
                           std::size_t n_ao_stride, std::size_t n_obs_ao, std::size_t n_aux_tile,
                           const std::vector<double>& c_obs, std::size_t n_mo,
                           std::vector<double>& out_mo, std::size_t row_begin = 0);

/** GPU dense GEMM `out[m, n] = op(a) * b` (row-major) for metric whitening / inverse application.
 */
void gemm_rm_cuda(MolF12CudaContext* ctx, bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                  std::size_t k, const double* a, const double* b, double* out, double alpha = 1.0,
                  double beta = 0.0, bool is_reverse = false);

/** Compiler-generated CUDA AOT `extended_df_fock` on `ctx`. */
void extended_df_fock_cuda(MolF12CudaContext* ctx, std::size_t n_occ, std::size_t n_ext,
                           std::size_t n_aux_jk, const std::vector<double>& fit_occ,
                           const std::vector<double>& hcore_ri,
                           const std::vector<double>& raw_coulomb_all,
                           std::vector<double>& fock_out, std::vector<double>& exch_out,
                           std::size_t& work_acc);

/** Compiler-generated CUDA AOT `extended_df_fock_vjp` on `ctx`. */
void extended_df_fock_vjp_cuda(MolF12CudaContext* ctx, std::size_t n_occ, std::size_t n_ext,
                               std::size_t n_aux_jk, const std::vector<double>& bar_fock,
                               const std::vector<double>& fit_occ,
                               const std::vector<double>& raw_coulomb_all,
                               std::vector<double>& bar_hcore_out, std::vector<double>& bar_fit_out,
                               std::vector<double>& bar_raw_out, std::size_t& work_acc);

/** Compiler-generated CUDA AOT `coulomb_fit_response` on `ctx`. */
void coulomb_fit_response_cuda(MolF12CudaContext* ctx, std::size_t n_aux, std::size_t n_pairs,
                               const std::vector<double>& fit_bar,
                               const std::vector<double>& metric_whitener,
                               const std::vector<double>& three_center,
                               std::vector<double>& metric_bar_out,
                               std::vector<double>& three_center_bar_out, std::size_t& work_acc);

/** Compiler-generated CUDA AOT `solve_cabs_singles_cuda` on `ctx`. */
[[nodiscard]] CabsSinglesResult solve_cabs_singles_ctx_cuda(MolF12CudaContext* ctx,
                                                            std::size_t n_occ, std::size_t n_ri,
                                                            std::span<const double> fock_ri,
                                                            bool compute_fock_vjp,
                                                            const tensor::CpuLinalgPlan& plan);

/** Batched GPU reverse pullback for full-RI JK 3-center tile (`accumulate_jk_tile`). */
void pullback_jk_3c_tile_cuda(MolF12CudaContext* ctx, const std::vector<double>& ao_3c,
                              const std::vector<double>& bar_raw_jk_all, std::size_t row_begin,
                              std::size_t row_count, std::size_t n_ri_ao, std::size_t n_ri,
                              const std::vector<double>& c_ri, std::vector<double>& bar_c_ri_inout,
                              std::vector<double>& bar_3c_ao_out);

/** Batched GPU reverse pullback for occupied-left RI 3-center tile (`build_occ_3c_pullback_tile`).
 */
void pullback_occ_3c_tile_cuda(MolF12CudaContext* ctx, const std::vector<double>& ao_3c,
                               const std::vector<double>& bar_t_occ, std::size_t row_begin,
                               std::size_t row_count, std::size_t n_ri_ao, std::size_t n_occ,
                               std::size_t n_ri, const std::vector<double>& c_occ_ri,
                               const std::vector<double>& c_ri, std::vector<double>& bar_c_ri_inout,
                               std::vector<double>& bar_3c_ao_out);

/** Batched GPU reverse pullback for OBS 3-center tile (`accumulate_obs_3c_pullback_tile`). */
void pullback_obs_3c_tile_cuda(MolF12CudaContext* ctx, const std::vector<double>& ao_3c,
                               const std::vector<double>& bar_raw_obs_total, std::size_t row_begin,
                               std::size_t row_count, std::size_t n_ri_ao, std::size_t n_obs_ao,
                               std::size_t n_mo_obs, const std::vector<double>& c_obs,
                               std::size_t n_ri, std::vector<double>& bar_c_ri_inout,
                               std::vector<double>& bar_3c_ao_inout);

/** Prepare device-resident whitened JK MO tensor `rhf.b_mo` [naux, n_mo, n_mo] for fast CPHF CG
 *  Fock responses. Returns true if cached on device within `device_memory_budget_bytes`. */
[[nodiscard]] bool prepare_rhf_fock_response_cuda(MolF12CudaContext* ctx,
                                                  const std::vector<double>& b_mo, std::size_t naux,
                                                  std::size_t n_mo);

/** Apply `G_RHF(P)[p, q] = sum_{rs} [2(pq|rs) - (pr|qs)] P[r, s]` on GPU using resident `b_mo`. */
[[nodiscard]] std::vector<double> apply_rhf_fock_response_mo_cuda(MolF12CudaContext* ctx,
                                                                  const std::vector<double>& p_mo,
                                                                  std::size_t naux,
                                                                  std::size_t n_mo);

}  // namespace generativeqc::f12::cuda_ops

namespace generativeqc::local_cc::cuda_ops {

/** One active pair payload for batched GPU `mp2_f12_diag` / `mp2_f12_offdiag` (forward). */
struct PairLocalMp2F12ForwardItem {
  bool diagonal{false};
  std::size_t ro{0};
  std::size_t rv{0};
  std::size_t rc{0};
  std::size_t m_fit{0};
  const double* fock{nullptr};
  const double* exchange{nullptr};
  const double* fit_i{nullptr};
  const double* fit_j{nullptr};  // unused if diagonal
  const double* raw_coul_i{nullptr};
  const double* raw_coul_j{nullptr};
  const double* raw_f12_i{nullptr};
  const double* raw_f12_j{nullptr};
  const double* raw_f12_sq_i{nullptr};
  const double* raw_f12_sq_j{nullptr};
  const double* raw_f12_over_i{nullptr};
  const double* raw_f12_over_j{nullptr};
  const double* raw_comm_i{nullptr};
  const double* raw_comm_j{nullptr};
  const double* metric_f12{nullptr};
  const double* metric_f12_sq{nullptr};
  const double* metric_f12_over{nullptr};
  const double* metric_comm{nullptr};
  const double* select_i{nullptr};
  const double* select_j{nullptr};
  // Outputs (host pointers owned by caller):
  double* pair_energy_out{nullptr};
  double* g_out{nullptr};            // [rv * rv]
  double* c_direct_out{nullptr};     // [rv * rv]
  double* inverse_gap_out{nullptr};  // [rv * rv]
};

/** Execute all pair-local MP2-F12/3C(FIX) forward pair kernels on GPU in budget-bounded chunks
 *  using compiler-generated `mp2_pair_cuda_generated` AOT kernels (single sync per chunk). */
void run_pair_local_mp2_f12_forward_batch_cuda(f12::cuda_ops::MolF12CudaContext* ctx,
                                               const std::vector<PairLocalMp2F12ForwardItem>& items,
                                               std::size_t& work_acc);

/** One active pair payload for batched GPU `mp2_f12_diag_vjp` / `mp2_f12_offdiag_vjp`. */
struct PairLocalMp2F12VjpItem {
  bool diagonal{false};
  std::size_t ro{0};
  std::size_t rv{0};
  std::size_t rc{0};
  std::size_t m_fit{0};
  double bar_pair_energy{0.0};
  const double* fock{nullptr};
  const double* exchange{nullptr};
  const double* fit_i{nullptr};
  const double* fit_j{nullptr};
  const double* raw_coul_i{nullptr};
  const double* raw_coul_j{nullptr};
  const double* raw_f12_i{nullptr};
  const double* raw_f12_j{nullptr};
  const double* raw_f12_sq_i{nullptr};
  const double* raw_f12_sq_j{nullptr};
  const double* raw_f12_over_i{nullptr};
  const double* raw_f12_over_j{nullptr};
  const double* raw_comm_i{nullptr};
  const double* raw_comm_j{nullptr};
  const double* metric_f12{nullptr};
  const double* metric_f12_sq{nullptr};
  const double* metric_f12_over{nullptr};
  const double* metric_comm{nullptr};
  const double* select_i{nullptr};
  const double* select_j{nullptr};
  // Outputs (host vectors resized & written by callee):
  std::vector<double>* bar_fock_out{nullptr};
  std::vector<double>* bar_exchange_out{nullptr};
  std::vector<double>* bar_fit_i_out{nullptr};
  std::vector<double>* bar_fit_j_out{nullptr};
  std::vector<double>* bar_raw_coul_i_out{nullptr};
  std::vector<double>* bar_raw_coul_j_out{nullptr};
  std::vector<double>* bar_raw_f12_i_out{nullptr};
  std::vector<double>* bar_raw_f12_j_out{nullptr};
  std::vector<double>* bar_raw_f12_sq_i_out{nullptr};
  std::vector<double>* bar_raw_f12_sq_j_out{nullptr};
  std::vector<double>* bar_raw_f12_over_i_out{nullptr};
  std::vector<double>* bar_raw_f12_over_j_out{nullptr};
  std::vector<double>* bar_raw_comm_i_out{nullptr};
  std::vector<double>* bar_raw_comm_j_out{nullptr};
  std::vector<double>* bar_metric_f12_out{nullptr};
  std::vector<double>* bar_metric_f12_sq_out{nullptr};
  std::vector<double>* bar_metric_f12_over_out{nullptr};
  std::vector<double>* bar_metric_comm_out{nullptr};
};

/** Execute all pair-local MP2-F12/3C(FIX) VJP pair kernels on GPU in budget-bounded chunks using
 *  compiler-generated `mp2_pair_cuda_generated` AOT kernels (single sync per chunk). */
void run_pair_local_mp2_f12_vjp_batch_cuda(f12::cuda_ops::MolF12CudaContext* ctx,
                                           const std::vector<PairLocalMp2F12VjpItem>& items,
                                           std::size_t& work_acc);

}  // namespace generativeqc::local_cc::cuda_ops

#endif  // GENERATIVEQC_HAS_CUDA
#endif  // GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_CUDA_OPS_HPP
