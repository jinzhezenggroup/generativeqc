#ifndef GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_UHF_INTERNAL_HPP
#define GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_UHF_INTERNAL_HPP

#include <chrono>
#include <cstddef>
#include <vector>

#include "generativeqc/generativeqc.hpp"
#include "posthf/f12_ccsd_uhf_internal.hpp"
#include "posthf/smooth_dlpno.hpp"
#include "posthf/smooth_dlpno_internal.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::local_cc::local_f12_uhf_ops {

std::size_t uhf_v_tile_arena_elements(std::size_t n_mo, std::size_t n_aux, std::size_t left,
                                      std::size_t right, bool need_vjp);

using Clock = std::chrono::steady_clock;
inline double elapsed_sec(Clock::time_point t0, Clock::time_point t1) noexcept {
  return std::chrono::duration<double>(t1 - t0).count();
}
std::vector<int> ao_atom_map(const core::System& sys,
                             generativeqc_basis_representation repr_override);
std::vector<int> ao_atom_map(const core::System& sys);
std::vector<double> build_embedded_rotation(std::size_t n_dim,
                                            const std::vector<std::size_t>& active_idx,
                                            const std::vector<double>& u_act);
std::vector<double> rotate_matrix_lr(std::size_t n_l, std::size_t n_r,
                                     const std::vector<double>& r_l, const std::vector<double>& m,
                                     const std::vector<double>& r_r,
                                     const tensor::CpuLinalgPlan& plan);
void pullback_rotate_matrix_lr(std::size_t n_l, std::size_t n_r,
                               const std::vector<std::size_t>& act_l,
                               const std::vector<std::size_t>& act_r,
                               const std::vector<double>& r_l, const std::vector<double>& r_r,
                               const std::vector<double>& m, const std::vector<double>& bar_m_rot,
                               std::vector<double>& bar_m, std::vector<double>& bar_u_l,
                               std::vector<double>& bar_u_r, const tensor::CpuLinalgPlan& plan);
std::vector<std::vector<double>> rotate_occ_slices(const std::vector<std::vector<double>>& src,
                                                   std::size_t n_occ_full, std::size_t n_aux,
                                                   std::size_t n_ri,
                                                   const std::vector<std::size_t>& active_occ,
                                                   const std::vector<double>& u_act);
void pullback_rotate_occ_slices(const std::vector<std::vector<double>>& src,
                                const std::vector<double>& bar_rot, std::size_t n_occ_full,
                                std::size_t n_aux, std::size_t n_ri,
                                const std::vector<std::size_t>& active_occ,
                                const std::vector<double>& u_act, std::vector<double>& bar_can,
                                std::vector<double>& bar_u);
std::vector<double> rotate_obs_3c(const std::vector<double>& src, std::size_t n_aux,
                                  std::size_t n_mo, const std::vector<double>& r_obs,
                                  const tensor::CpuLinalgPlan& plan);
void pullback_rotate_obs_3c(const std::vector<double>& src, const std::vector<double>& bar_rot,
                            std::size_t n_aux, std::size_t n_mo,
                            const std::vector<std::size_t>& active_occ,
                            const std::vector<double>& r_obs, std::vector<double>& bar_can,
                            std::vector<double>& bar_u, const tensor::CpuLinalgPlan& plan);

// Globally retained correlation metric subspace matching `metric_relative_threshold`, so
// full-support local fitting (w_p == 1) recovers the exact global truncated metric operator and
// reverse-mode pullback differentiates all retained/discarded spectral cross-terms (#3621 §2c).
struct GlobalMetricSubspace {
  std::size_t n_aux{0};
  std::size_t r_kept{0};
  bool truncated{false};
  tensor::CpuSymmetricEigenResult j_eig;
  std::vector<std::size_t> kept_idx;
  std::vector<double> s_kept;  // [n_aux, r_kept]
  std::vector<double> j_kept;  // [n_aux, n_aux] = S_kept diag(lam_kept) S_kept^T
};
GlobalMetricSubspace build_global_metric_subspace(const std::vector<double>& j_corr,
                                                  std::size_t n_aux, double rel_thresh,
                                                  bool used_inverse_cholesky_whitening,
                                                  const tensor::CpuLinalgPlan& plan);
void pullback_global_metric_subspace(const GlobalMetricSubspace& sub,
                                     const std::vector<double>& bar_j_kept,
                                     const std::vector<double>& bar_s_kept,
                                     std::vector<double>& bar_j_corr,
                                     const tensor::CpuLinalgPlan& plan);

// Compute embedded smooth pair-local correlation fitting operator
//   K = W * S_kept * (S_kept^T (W J_kept W + gamma (I - W^2)) S_kept)^+ * S_kept^T * W
// (reducing to W (W J W + gamma (I - W^2))^+ W when J_corr is untruncated) and retain the
// spectral decomposition of M_red for exact cutoff-aware Daleckii-Krein reverse pullback.
struct EmbeddedLocalFitOp {
  bool active{false};
  std::size_t r_dim{0};
  double spectral_cut{1.0e-14};
  std::vector<double> w_aux;       // [n_aux]
  std::vector<double> dw_ds;       // [n_aux]
  std::vector<double> m_inv_red;   // [r_dim, r_dim]
  std::vector<double> m_inv_full;  // [n_aux, n_aux] = S_kept m_inv_red S_kept^T
  std::vector<double> k_fit;       // [n_aux, n_aux]
  tensor::CpuSymmetricEigenResult m_eig;
  double eff_rank{0.0};
};
EmbeddedLocalFitOp build_embedded_local_fit(const std::vector<double>& j_corr,
                                            const GlobalMetricSubspace& sub, std::size_t n_aux,
                                            const std::vector<int>& aux_atoms, const double* d_i,
                                            const double* d_j, double fit_lo, double fit_hi,
                                            double fit_gamma, const tensor::CpuLinalgPlan& plan);
void pullback_embedded_local_fit(const EmbeddedLocalFitOp& op, const std::vector<double>& j_corr,
                                 const GlobalMetricSubspace& sub, std::size_t n_aux,
                                 const std::vector<int>& aux_atoms, double fit_gamma,
                                 const std::vector<double>& bar_k, std::vector<double>& bar_j_corr,
                                 std::vector<double>& bar_j_kept, std::vector<double>& bar_s_kept,
                                 double* bar_d_i, double* bar_d_j,
                                 const tensor::CpuLinalgPlan& plan);

// Basis-invariant smooth pair-local CABS+ projector:
//   M_cabs = 0.5 * C_cabs^T (W_ri S_ri + S_ri W_ri) C_cabs  [n_cabs, n_cabs].
struct LocalCabsOp {
  bool active{false};
  std::vector<double> w_ri;    // [n_ri_ao]
  std::vector<double> dw_ds;   // [n_ri_ao]
  std::vector<double> m_cabs;  // [n_cabs, n_cabs]
  double eff_rank{0.0};
};
LocalCabsOp build_local_cabs_op(const std::vector<double>& c_cabs, const std::vector<double>& s_ri,
                                std::size_t n_ri_ao, std::size_t n_cabs,
                                const std::vector<int>& ri_atoms, const double* d_i,
                                const double* d_j, double cabs_lo, double cabs_hi,
                                const tensor::CpuLinalgPlan& plan);
void pullback_local_cabs_op(const LocalCabsOp& op, const std::vector<double>& c_cabs,
                            const std::vector<double>& s_ri, std::size_t n_ri_ao,
                            std::size_t n_cabs, const std::vector<int>& ri_atoms,
                            const std::vector<double>& bar_m, std::vector<double>& bar_c_cabs,
                            std::vector<double>& bar_s_ri, double* bar_d_i, double* bar_d_j,
                            const tensor::CpuLinalgPlan& plan);
std::vector<double> apply_local_cabs_slice(const std::vector<double>& slice_in, std::size_t n_aux,
                                           std::size_t n_mo, std::size_t n_cabs,
                                           const std::vector<double>& m_cabs,
                                           std::vector<double>& arena, std::size_t& work_acc);
void pullback_local_cabs_slice(const std::vector<double>& slice_in,
                               const std::vector<double>& bar_out, std::size_t n_aux,
                               std::size_t n_mo, std::size_t n_cabs,
                               const std::vector<double>& m_cabs, std::vector<double>& bar_in,
                               std::vector<double>& bar_m_cabs, std::vector<double>& arena,
                               std::size_t& work_acc);
std::vector<double> apply_local_fit_slice(const std::vector<double>& k_fit,
                                          const std::vector<double>& raw_coul, std::size_t n_aux,
                                          std::size_t n_ri, std::vector<double>& arena,
                                          std::size_t& work_acc);
void pullback_local_fit_slice(const std::vector<double>& k_fit, const std::vector<double>& raw_coul,
                              const std::vector<double>& bar_fit_loc, std::size_t n_aux,
                              std::size_t n_ri, std::vector<double>& bar_k_fit,
                              std::vector<double>& bar_raw_coul, std::vector<double>& arena,
                              std::size_t& work_acc);
void pullback_matrix_sqrt(const tensor::CpuSymmetricEigenResult& s_eig,
                          const std::vector<double>& bar_s_half, std::size_t n,
                          std::vector<double>& bar_s, const tensor::CpuLinalgPlan& plan);
void apply_ump2_linear_op(std::size_t o1, std::size_t o2, std::size_t v1, std::size_t v2,
                          const std::vector<double>& foo1, const std::vector<double>& foo2,
                          const std::vector<double>& eps_v1, const std::vector<double>& eps_v2,
                          const std::vector<double>& t, std::vector<double>& out);
std::vector<double> solve_ump2_linear_system(std::size_t o1, std::size_t o2, std::size_t v1,
                                             std::size_t v2, const std::vector<double>& foo1,
                                             const std::vector<double>& foo2,
                                             const std::vector<double>& eps_v1,
                                             const std::vector<double>& eps_v2,
                                             const std::vector<double>& rhs, bool negate_rhs,
                                             bool same_spin_antisym);
void pullback_ump2_linear_op_fock(std::size_t o1, std::size_t o2, std::size_t v1, std::size_t v2,
                                  const std::vector<double>& x, const std::vector<double>& bar_y,
                                  std::vector<double>& bar_foo1, std::vector<double>& bar_foo2,
                                  std::vector<double>& bar_eps_v1, std::vector<double>& bar_eps_v2);
void apply_pair_proj_vv(std::size_t v1, std::size_t v2, const double* p1, const double* p2,
                        const double* x, double* out, double scale, std::vector<double>& tmp,
                        const tensor::CpuLinalgPlan& plan);
void pullback_pair_proj_vv(std::size_t v1, std::size_t v2, const double* p1, const double* p2,
                           const double* x, const double* bar_out, double scale, double* bar_p1,
                           double* bar_p2, double* bar_x, double* bar_scale,
                           std::vector<double>& tmp, const tensor::CpuLinalgPlan& plan);
std::vector<double> eval_uhf_v_from_dressed(
    const std::vector<std::size_t>& left_idx, const std::vector<std::size_t>& right_idx,
    std::size_t n_mo, std::size_t n_aux, std::size_t tile_v, const std::vector<double>& gem_obs,
    const std::vector<double>& fg_block, const std::vector<double>& fit_l_obs,
    const std::vector<double>& raw_r_obs, std::vector<double>& vtile_arena, std::size_t& work_acc);
void pullback_uhf_v_from_dressed(
    const std::vector<std::size_t>& left_idx, const std::vector<std::size_t>& right_idx,
    std::size_t n_mo, std::size_t n_aux, std::size_t tile_v, const std::vector<double>& gem_obs,
    const std::vector<double>& fg_block, const std::vector<double>& fit_l_obs,
    const std::vector<double>& raw_r_obs, const std::vector<double>& bar_v,
    std::vector<double>& bar_gem_obs, std::vector<double>& bar_fg_block,
    std::vector<double>& bar_fit_l_obs, std::vector<double>& bar_raw_r_obs,
    std::vector<double>& vtile_arena, std::size_t& work_acc);

// Compute pair-local UHF F12 pair data (fit_loc_i/j, CABS-projected slices) for one pair.
struct UhfPairLocalSlices {
  EmbeddedLocalFitOp fit_op;
  LocalCabsOp cabs_op;
  // Raw fit_loc before CABS projection (needed for CABS pullback):
  std::vector<double> fit_i_pre_cabs, fit_j_pre_cabs;
  // Final pair-local slices passed into MP2-F12 / V / C kernels:
  std::vector<double> fit_i, fit_j;
  std::vector<double> rc_j;
  std::vector<double> rf_i, rf_j;
  std::vector<double> rfs_i, rfs_j;
  std::vector<double> rfg_i, rfg_j;
  std::vector<double> rcm_i, rcm_j;
};
UhfPairLocalSlices build_uhf_pair_local_slices(
    bool enable_local_fit, bool enable_local_cabs, std::size_t n_aux, std::size_t n_mo,
    std::size_t n_cabs, const std::vector<double>& j_corr, const GlobalMetricSubspace& metric_sub,
    const std::vector<int>& aux_atoms, const std::vector<double>& c_cabs,
    const std::vector<double>& s_ri, std::size_t n_ri_ao, const std::vector<int>& ri_atoms,
    const double* d_i, const double* d_j, double fit_lo, double fit_hi, double fit_gamma,
    double cabs_lo, double cabs_hi, const std::vector<double>& fit_i_glob,
    const std::vector<double>& fit_j_glob, const std::vector<double>& rc_i_glob,
    const std::vector<double>& rc_j_glob, const std::vector<double>& rf_i_glob,
    const std::vector<double>& rf_j_glob, const std::vector<double>& rfs_i_glob,
    const std::vector<double>& rfs_j_glob, const std::vector<double>& rfg_i_glob,
    const std::vector<double>& rfg_j_glob, const std::vector<double>& rcm_i_glob,
    const std::vector<double>& rcm_j_glob, std::vector<double>& lf12_arena,
    const tensor::CpuLinalgPlan& plan, std::size_t& work_acc);

struct UhfPairLocalCotangents {
  std::vector<double> bar_fit_i, bar_fit_j;
  std::vector<double> bar_rc_j;
  std::vector<double> bar_rf_i, bar_rf_j;
  std::vector<double> bar_rfs_i, bar_rfs_j;
  std::vector<double> bar_rfg_i, bar_rfg_j;
  std::vector<double> bar_rcm_i, bar_rcm_j;

  explicit UhfPairLocalCotangents(std::size_t n_aux_ri)
      : bar_fit_i(n_aux_ri, 0.0),
        bar_fit_j(n_aux_ri, 0.0),
        bar_rc_j(n_aux_ri, 0.0),
        bar_rf_i(n_aux_ri, 0.0),
        bar_rf_j(n_aux_ri, 0.0),
        bar_rfs_i(n_aux_ri, 0.0),
        bar_rfs_j(n_aux_ri, 0.0),
        bar_rfg_i(n_aux_ri, 0.0),
        bar_rfg_j(n_aux_ri, 0.0),
        bar_rcm_i(n_aux_ri, 0.0),
        bar_rcm_j(n_aux_ri, 0.0) {}
};
void pullback_uhf_pair_local_slices(
    const UhfPairLocalSlices& s, const UhfPairLocalCotangents& bc, std::size_t n_aux,
    std::size_t n_mo, std::size_t n_cabs, std::size_t n_occ_l, std::size_t n_occ_r,
    std::size_t ifull, std::size_t jfull, const std::vector<double>& j_corr,
    const GlobalMetricSubspace& metric_sub, const std::vector<int>& aux_atoms, double fit_gamma,
    const std::vector<double>& c_cabs, const std::vector<double>& s_ri, std::size_t n_ri_ao,
    const std::vector<int>& ri_atoms, const std::vector<double>& rc_i_glob,
    const std::vector<double>& rc_j_glob, const std::vector<double>& rf_i_glob,
    const std::vector<double>& rf_j_glob, const std::vector<double>& rfs_i_glob,
    const std::vector<double>& rfs_j_glob, const std::vector<double>& rfg_i_glob,
    const std::vector<double>& rfg_j_glob, const std::vector<double>& rcm_i_glob,
    const std::vector<double>& rcm_j_glob, std::vector<double>& bar_fit_l_all,
    std::vector<double>& bar_fit_r_all, std::vector<double>& bar_rc_l_all,
    std::vector<double>& bar_rc_r_all, std::vector<double>& bar_rf_l_all,
    std::vector<double>& bar_rf_r_all, std::vector<double>& bar_rfs_l_all,
    std::vector<double>& bar_rfs_r_all, std::vector<double>& bar_rfg_l_all,
    std::vector<double>& bar_rfg_r_all, std::vector<double>& bar_rcm_l_all,
    std::vector<double>& bar_rcm_r_all, std::vector<double>& bar_j_corr,
    std::vector<double>& bar_j_kept, std::vector<double>& bar_s_kept,
    std::vector<double>& bar_c_cabs, std::vector<double>& bar_s_ri, double* bar_d_i,
    double* bar_d_j, std::vector<double>& lf12_arena, const tensor::CpuLinalgPlan& plan,
    std::size_t& work_acc);
std::vector<double> eval_pair_g_loc_raw(std::size_t n_aux, std::size_t n_ri, std::size_t v1,
                                        std::size_t off1, std::size_t v2, std::size_t off2,
                                        const std::vector<double>& fit_i,
                                        const std::vector<double>& rc_j,
                                        const tensor::CpuLinalgPlan& plan);
void pullback_pair_g_loc_raw(std::size_t n_aux, std::size_t n_ri, std::size_t v1, std::size_t off1,
                             std::size_t v2, std::size_t off2, const std::vector<double>& fit_i,
                             const std::vector<double>& rc_j, const std::vector<double>& bar_g,
                             std::vector<double>& bar_fit_i, std::vector<double>& bar_rc_j,
                             const tensor::CpuLinalgPlan& plan);

// Build smooth C2 quintic spectral filter W = f(D; lo, hi) from a symmetric pair density D [v, v],
// returning W and caching eigendecomposition for exact Fréchet derivative pullback.
struct SpectralFilterPair {
  tensor::CpuSymmetricEigenResult eig;
  std::vector<double> w;  // [v, v]
  double eff_rank{0.0};
};
SpectralFilterPair build_spectral_filter(std::vector<double> d_sym, std::size_t v, double lo,
                                         double hi, const tensor::CpuLinalgPlan& plan);

}  // namespace generativeqc::local_cc::local_f12_uhf_ops

#endif  // GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_UHF_INTERNAL_HPP
