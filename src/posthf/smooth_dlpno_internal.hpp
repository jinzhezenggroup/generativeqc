#ifndef GENERATIVEQC_POSTHF_SMOOTH_DLPNO_INTERNAL_HPP
#define GENERATIVEQC_POSTHF_SMOOTH_DLPNO_INTERNAL_HPP

#include <cstddef>
#include <functional>
#include <vector>

#include "integrals/density_fitting_metric.hpp"
#include "integrals/s_integrals.hpp"
#include "posthf/smooth_dlpno.hpp"
#include "posthf/smooth_dlpno_spatial.hpp"
#include "posthf/smooth_dlpno_triples.hpp"

namespace generativeqc::local_cc::detail {

/** Shared RAII thread-local CPU BLAS plan binder for AOT GEMM callbacks. */
class ScopedSmoothPlan {
 public:
  explicit ScopedSmoothPlan(const tensor::CpuLinalgPlan& plan) noexcept;
  ~ScopedSmoothPlan() noexcept;
  ScopedSmoothPlan(const ScopedSmoothPlan&) = delete;
  ScopedSmoothPlan& operator=(const ScopedSmoothPlan&) = delete;

 private:
  const tensor::CpuLinalgPlan* previous_;
};

/** Build-time AOT GEMM callback using the active ScopedSmoothPlan. */
void dispatch_smooth_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                          double alpha, const double* a, std::size_t lda, const double* b,
                          std::size_t ldb, double beta, double* c, std::size_t ldc);

/** Symmetric-equilibrated Pulay DIIS extrapolation for coupled amplitude/Lambda vectors. */
bool extrapolate_pulay_diis(std::vector<std::vector<double>>& vecs,
                            std::vector<std::vector<double>>& errs, std::vector<double>& out_1,
                            std::vector<double>& out_2, std::size_t n1, std::size_t n2);

/** Closed-shell DF-RHF reference with cached symmetric J and S eigendecompositions. */
struct SmoothDfRhfRef {
  double total_energy{0.0};
  std::size_t nbf{0};
  std::size_t n_mo{0};
  std::size_t n_occ{0};
  std::size_t n_vir{0};
  std::size_t naux{0};
  std::size_t iterations{0};
  std::vector<double> c_mo;      // [nbf, n_mo]
  std::vector<double> eps;       // [n_mo]
  std::vector<double> b_can;     // [naux, n_mo, n_mo]
  std::vector<double> j_inv;     // [naux, naux]
  std::vector<double> w_metric;  // symmetric J^{-1/2} [naux, naux]
  tensor::CpuSymmetricEigenResult j_eig;
  std::vector<std::size_t> j_kept;
  tensor::CpuSymmetricEigenResult s_eig;
  integrals::IntegralData one_e;
  integrals::DensityFittingIntegralData df;
};

/** Converge closed-shell DF-RHF reference with cached J^{-1/2} and S eigensystems.
 *  When build_canonical_b_mo is false, skips the global O(naux * nbf * n_mo^2) MO 3-index
 *  transform so local-fitting-only post-HF paths avoid constructing ref.b_can. */
SmoothDfRhfRef run_df_rhf_ref(const core::System& obs_system, const core::System& aux_system,
                              bool include_derivatives, const SmoothPnoCcsdOptions& opts,
                              bool build_canonical_b_mo = true);

/** Exact Daleckii-Krein pullback for the truncated spectral metric inverse J^+ = sum_{k in kept}
 * (1 / lambda_k) u_k u_k^T: given cotangent bar_j_inv, returns symmetric bar_J including all
 * retained-discarded subspace couplings. */
std::vector<double> pullback_truncated_metric_inverse(const SmoothDfRhfRef& ref,
                                                      const std::vector<double>& bar_j_inv,
                                                      const tensor::CpuLinalgPlan& plan);

/** Analytic Cartesian nuclear forces (-dE_HF/dR) for closed-shell DF-RHF. */
std::vector<double> compute_df_rhf_forces(const SmoothDfRhfRef& ref,
                                          const tensor::CpuLinalgPlan& plan);

/** Cached intermediates of one T1-dressed DF-RCCSD residual evaluation. */
struct CcsdResidualCache {
  std::vector<double> h_eff;   // [n_mo, n_mo]
  std::vector<double> l_bra;   // [n_mo, n_mo]
  std::vector<double> l_ket;   // [n_mo, n_mo]
  std::vector<double> b_t;     // [naux, n_mo, n_mo]
  std::vector<double> f_t;     // [n_mo, n_mo]
  std::vector<double> bt_oo;   // [naux, oo]
  std::vector<double> bt_ov;   // [naux, ov]
  std::vector<double> bt_vo;   // [naux, ov]
  std::vector<double> bt_vv;   // [naux, vv]
  std::vector<double> g_ovov;  // [ov, ov]
  std::vector<double> g_vovo;  // [ov, ov]
  std::vector<double> g_voov;  // [ov, ov]
  std::vector<double> g_vvoo;  // [vv, oo]
  std::vector<double> g_oooo;  // [oo, oo]
  std::vector<double> g_ooov;  // [oo, ov]
  std::vector<double> g_vvov;  // [vv, ov]
  std::vector<double> u2;      // [oo, vv]
  std::vector<double> f_vv;    // [vv]
  std::vector<double> f_oo;    // [oo]
  std::vector<double> w_oooo;  // [oo, oo]
  std::vector<double> w1;      // [ov, ov]
  std::vector<double> w2;      // [ov, ov]
  std::vector<double> r1;      // [ov]
  std::vector<double> r2;      // [oo, vv]
};

struct CcsdResidualVjpResult {
  std::vector<double> bar_t1;     // [ov]
  std::vector<double> bar_t2;     // [oo, vv]
  std::vector<double> bar_b_loc;  // [naux, n_mo, n_mo] when need_integral_vjp
  std::vector<double> bar_f_loc;  // [n_mo, n_mo] when need_integral_vjp
};

/** Exact closed-shell T1-dressed DF-RCCSD residual (works in arbitrary localized occ basis). */
CcsdResidualCache eval_t1_dressed_ccsd_residual(
    std::size_t n_occ, std::size_t n_vir, std::size_t n_aux, std::size_t ladder_aux_tile,
    const std::vector<double>& t1, const std::vector<double>& t2, const std::vector<double>& b_loc,
    const std::vector<double>& f_loc, const tensor::CpuLinalgPlan& plan, std::size_t& work_acc);

/** Exact reverse-mode VJP of eval_t1_dressed_ccsd_residual. */
CcsdResidualVjpResult vjp_t1_dressed_ccsd_residual(
    std::size_t n_occ, std::size_t n_vir, std::size_t n_aux, std::size_t ladder_aux_tile,
    const std::vector<double>& t2, const std::vector<double>& b_loc, const CcsdResidualCache& c,
    const std::vector<double>& bar_r1, const std::vector<double>& bar_r2, bool need_integral_vjp,
    const tensor::CpuLinalgPlan& plan, std::size_t& work_acc);

/** Exact degeneracy-safe Frechet VJP of quintic spectral filter W = f(D; n_lo, n_hi). */
std::vector<double> frechet_filter_vjp(const tensor::CpuSymmetricEigenResult& d_eig,
                                       const std::vector<double>& bar_w, std::size_t n_vir,
                                       double n_lo, double n_hi, const tensor::CpuLinalgPlan& plan);

/** Exact Coupled-Perturbed Pipek-Mezey Localization pullback into bar_c_obs and bar_s_ao. */
double pullback_cpl_pipek_mezey(const PipekMezeyResult& pm, const std::vector<double>& overlap,
                                const std::vector<double>& bar_u, const tensor::CpuLinalgPlan& plan,
                                std::vector<double>& bar_c_obs, std::size_t n_mo,
                                std::vector<double>& bar_s_ao, std::size_t occ_col_offset = 0);

/** Assemble complete correlation gradient (dE_corr/dR) from canonical DF/MO/AO adjoints via
 * Daleckii-Krein J^{-1/2} pullback, direct local-DF J/3c adjoints, and RHF CPHF Z-vector. */
std::vector<double> assemble_rhf_cphf_and_df_gradient(
    const SmoothDfRhfRef& ref, const std::vector<double>& bar_b_can, std::vector<double> bar_c_obs,
    const std::vector<double>& bar_eps, std::vector<double> bar_s_ao,
    const std::vector<double>& bar_j_ao_extra, const std::vector<double>& bar_3c_ao_extra,
    const tensor::CpuLinalgPlan& plan);

/** Converged moving-domain spatial+CCSD state passed to local triples evaluators. */
struct SmoothTriplesHookInput {
  std::size_t nbf{0};
  std::size_t n_atoms{0};
  std::size_t n_occ{0};
  std::size_t n_vir{0};
  std::size_t naux{0};
  const std::vector<double>* d_atom{nullptr};                       // [n_occ, n_atoms]
  const std::vector<std::vector<double>>* pair_densities{nullptr};  // [oo][vv]
  const std::vector<std::vector<double>>* w_eff{nullptr};           // [oo][vv]
  const std::vector<double>* b_loc{nullptr};                        // [naux, n_mo, n_mo]
  const std::vector<double>* f_loc{nullptr};                        // [n_mo, n_mo]
  const std::vector<double>* t1{nullptr};                           // [ov]
  const std::vector<double>* t2{nullptr};                           // [oo, vv]
  const std::vector<int>* aux_atoms{nullptr};                       // [naux]
  const std::vector<double>* j_ao{nullptr};                         // [naux, naux]
  const std::vector<double>* three_center_ao{nullptr};              // [nbf*nbf, naux]
  const std::vector<double>* l_occ{nullptr};                        // [nbf, n_occ]
  const std::vector<double>* c_vir{nullptr};                        // [nbf, n_vir]
  const std::vector<double>* triples_orbital_weights{nullptr};      // optional [n_occ] for (T+)
  const tensor::CpuSymmetricEigenResult* j_eig{nullptr};
  const std::vector<std::size_t>* j_kept{nullptr};
  const tensor::CpuLinalgPlan* plan{nullptr};
  std::size_t* work_acc{nullptr};
  /** Optional host-RAM budget in bytes (0 = unbounded). */
  std::size_t host_memory_budget_bytes{0};
};

/** Triples energy and raw reverse-mode adjoints returned to the spatial+CCSD relaxation driver. */
struct SmoothTriplesHookOutput {
  double triples_energy{0.0};
  std::vector<double> orbital_triples_energies;  // [n_occ] (sums to triples_energy)
  std::size_t triples_iterations{0};
  std::size_t triples_lambda_iterations{0};
  std::size_t active_triple_count{0};
  std::size_t hard_triple_count{0};
  std::size_t hard_tno_rank_sum{0};
  std::size_t partial_tno_count{0};
  std::vector<double> bar_t1;           // [ov]
  std::vector<double> bar_t2;           // [oo, vv]
  std::vector<double> bar_b_loc;        // [naux, n_mo, n_mo]
  std::vector<double> bar_f_loc;        // [n_mo, n_mo]
  std::vector<double> bar_w_eff;        // [oo, vv]
  std::vector<double> bar_d_pair;       // [oo, vv]
  std::vector<double> bar_d_atom;       // [n_occ, n_atoms]
  std::vector<double> bar_j_ao_extra;   // optional [naux, naux] (triple-local fitting)
  std::vector<double> bar_3c_ao_extra;  // optional [nbf*nbf, naux] (triple-local fitting)
  std::vector<double> bar_l_occ_extra;  // optional [nbf, n_occ] (triple-local fitting)
  std::vector<double> bar_c_vir_extra;  // optional [nbf, n_vir] (triple-local fitting)
};

using SmoothTriplesHookFn =
    std::function<SmoothTriplesHookOutput(const SmoothTriplesHookInput&, bool need_adjoints)>;

/** Converged state passed to an optional focal F12 / per-orbital Kállay (T+) evaluator. */
struct SmoothFocalTPlusHookInput {
  double hf_energy{0.0};
  std::size_t nbf{0};
  std::size_t n_mo_full{0};
  std::size_t n_occ_tot{0};
  std::size_t n_frozen_core{0};
  std::size_t n_act{0};
  const std::vector<double>* canonical_mo_coeffs{nullptr};       // [nbf, n_mo_full]
  const std::vector<double>* obs_overlap{nullptr};               // [nbf, nbf]
  const std::vector<double>* scf_density{nullptr};               // [nbf, nbf]
  const std::vector<double>* u_loc{nullptr};                     // [n_act, n_act]
  const std::vector<double>* orbital_mp2_energies{nullptr};      // [n_act]
  const std::vector<double>* orbital_triples_energies{nullptr};  // [n_act] (empty when no triples)
};

/** Cotangent weights returned by a focal (T+) evaluator for exact relaxed force pullback. */
struct SmoothFocalTPlusHookOutput {
  bool active{false};
  std::vector<double> mp2_orbital_weights;      // [n_act] = dE_(T+)/dM_i
  std::vector<double> triples_orbital_weights;  // [n_act] = dE_(T+)/dT_i
  std::vector<double> bar_u_loc;                // [n_act, n_act] = d(sum_i c_i F_i)/dU_loc
};

using SmoothFocalTPlusHookFn = std::function<SmoothFocalTPlusHookOutput(
    const SmoothFocalTPlusHookInput&, bool compute_forces)>;

/** Run moving-domain spatial+CCSD with optional local triples and focal (T+) hooks, returning
 * both the base SmoothSpatialDlpnoResult and exact relaxed triples/(T+) energy + forces. */
SmoothSpatialDlpnoResult compute_smooth_spatial_dlpno_with_triples_hook(
    const core::System& obs_system, const core::System& df_aux_system,
    const SmoothSpatialDlpnoOptions& options, const SmoothTriplesHookFn* triples_hook,
    SmoothTriplesHookOutput* triples_summary_out, std::vector<double>* triples_forces_out,
    const SmoothFocalTPlusHookFn* tplus_hook = nullptr);

/** Evaluate local (T0) or (T1) triples and optional reverse-mode adjoints on precomputed
 * localized amplitudes, integrals, pair densities, and smooth virtual projectors. */
[[nodiscard]] SmoothTriplesHookOutput evaluate_smooth_local_triples_stage(
    const SmoothTriplesHookInput& in, const SmoothLocalTriplesOptions& opts, bool need_adjoints);

/** Run closed-shell Smooth DLPNO local triples with an optional focal (T+) hook so per-orbital
 * Kállay (T+) cotangents relax cleanly through CCSD Lambda, Pipek-Mezey CPL, and RHF CPHF. */
SmoothLocalTriplesResult compute_smooth_local_triples_with_tplus_hook(
    const core::System& obs_system, const core::System& df_aux_system,
    const SmoothLocalTriplesOptions& options, const SmoothFocalTPlusHookFn* tplus_hook);

}  // namespace generativeqc::local_cc::detail

#endif  // GENERATIVEQC_POSTHF_SMOOTH_DLPNO_INTERNAL_HPP
