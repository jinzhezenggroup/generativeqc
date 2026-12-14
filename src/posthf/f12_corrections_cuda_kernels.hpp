#pragma once

#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <cstddef>

namespace generativeqc::f12::detail {

/** Device output pointers returned by the build-time DF-UMP2 same-spin AOT kernel. */
struct DfUmp2SameSpinAotDeviceOutputs {
  const double* energy{};
  const double* bar_fo_alpha{};
  const double* bar_fv_alpha{};
  const double* bar_b_alpha{};
};

/** Device output pointers returned by the build-time DF-UMP2 opposite-spin AOT kernel. */
struct DfUmp2OppSpinAotDeviceOutputs {
  const double* energy{};
  const double* bar_fo_alpha{};
  const double* bar_fo_beta{};
  const double* bar_fv_alpha{};
  const double* bar_fv_beta{};
  const double* bar_b_alpha{};
  const double* bar_b_beta{};
};

/** Query required device arena elements for the same-spin DF-UMP2 AOT weights kernel. */
std::size_t df_ump2_same_spin_weights_cuda_arena_elements(std::size_t naux_corr, std::size_t act_s,
                                                          std::size_t v_s);

/** Launch the compiler-emitted same-spin DF-UMP2 weights CUDA AOT kernel. */
DfUmp2SameSpinAotDeviceOutputs run_df_ump2_same_spin_weights_cuda_aot(
    std::size_t naux_corr, std::size_t act_s, std::size_t v_s, const double* d_b_s,
    const double* d_bar_force, const double* d_eo_s, const double* d_ev_s, double* d_arena,
    std::size_t arena_elements, cublasHandle_t cublas_handle, cudaStream_t stream,
    int* d_nonfinite);

/** Query required device arena elements for the opposite-spin DF-UMP2 AOT weights kernel. */
std::size_t df_ump2_opp_spin_weights_cuda_arena_elements(std::size_t naux_corr, std::size_t act_a,
                                                         std::size_t va, std::size_t act_b,
                                                         std::size_t vb);

/** Launch the compiler-emitted opposite-spin DF-UMP2 weights CUDA AOT kernel. */
DfUmp2OppSpinAotDeviceOutputs run_df_ump2_opp_spin_weights_cuda_aot(
    std::size_t naux_corr, std::size_t act_a, std::size_t va, std::size_t act_b, std::size_t vb,
    const double* d_ba_ov, const double* d_bb_ov, const double* d_bar_force, const double* d_eo_a,
    const double* d_eo_b, const double* d_ev_a, const double* d_ev_b, double* d_arena,
    std::size_t arena_elements, cublasHandle_t cublas_handle, cudaStream_t stream,
    int* d_nonfinite);

}  // namespace generativeqc::f12::detail
