#include "f12/generated_f12_df_ump2_opp_cuda.cuh"
#include "f12/generated_f12_df_ump2_same_cuda.cuh"
#include "posthf/f12_corrections_cuda_kernels.hpp"

namespace generativeqc::f12::detail {

std::size_t df_ump2_same_spin_weights_cuda_arena_elements(std::size_t naux_corr, std::size_t act_s,
                                                          std::size_t v_s) {
  return generativeqc::mp2::df_ump2_same_cuda_aot::df_ump2_same_spin_weights_arena_elements(
      naux_corr, act_s, v_s);
}

DfUmp2SameSpinAotDeviceOutputs run_df_ump2_same_spin_weights_cuda_aot(
    std::size_t naux_corr, std::size_t act_s, std::size_t v_s, const double* d_b_s,
    const double* d_bar_force, const double* d_eo_s, const double* d_ev_s, double* d_arena,
    std::size_t arena_elements, cublasHandle_t cublas_handle, cudaStream_t stream,
    int* d_nonfinite) {
  namespace same_aot = generativeqc::mp2::df_ump2_same_cuda_aot;
  same_aot::df_ump2_same_spin_weights_Inputs in{};
  in.B_alpha = d_b_s;
  in.bar_force = d_bar_force;
  in.eo_alpha = d_eo_s;
  in.ev_alpha = d_ev_s;
  const auto out = same_aot::run_df_ump2_same_spin_weights_cuda(
      naux_corr, act_s, v_s, in, d_arena, arena_elements, cublas_handle, stream, d_nonfinite);
  return {out.energy, out.bar_Fo_alpha, out.bar_Fv_alpha, out.bar_B_alpha};
}

std::size_t df_ump2_opp_spin_weights_cuda_arena_elements(std::size_t naux_corr, std::size_t act_a,
                                                         std::size_t va, std::size_t act_b,
                                                         std::size_t vb) {
  return generativeqc::mp2::df_ump2_opp_cuda_aot::df_ump2_opp_spin_weights_arena_elements(
      naux_corr, act_a, va, act_b, vb);
}

DfUmp2OppSpinAotDeviceOutputs run_df_ump2_opp_spin_weights_cuda_aot(
    std::size_t naux_corr, std::size_t act_a, std::size_t va, std::size_t act_b, std::size_t vb,
    const double* d_ba_ov, const double* d_bb_ov, const double* d_bar_force, const double* d_eo_a,
    const double* d_eo_b, const double* d_ev_a, const double* d_ev_b, double* d_arena,
    std::size_t arena_elements, cublasHandle_t cublas_handle, cudaStream_t stream,
    int* d_nonfinite) {
  namespace opp_aot = generativeqc::mp2::df_ump2_opp_cuda_aot;
  opp_aot::df_ump2_opp_spin_weights_Inputs in{};
  in.B_alpha = d_ba_ov;
  in.B_beta = d_bb_ov;
  in.bar_force = d_bar_force;
  in.eo_alpha = d_eo_a;
  in.eo_beta = d_eo_b;
  in.ev_alpha = d_ev_a;
  in.ev_beta = d_ev_b;
  const auto out = opp_aot::run_df_ump2_opp_spin_weights_cuda(naux_corr, act_a, va, act_b, vb, in,
                                                              d_arena, arena_elements,
                                                              cublas_handle, stream, d_nonfinite);
  return {out.energy,      out.bar_Fo_alpha, out.bar_Fo_beta, out.bar_Fv_alpha,
          out.bar_Fv_beta, out.bar_B_alpha,  out.bar_B_beta};
}

}  // namespace generativeqc::f12::detail
