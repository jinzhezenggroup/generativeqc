#ifndef GENERATIVEQC_POSTHF_SMOOTH_DLPNO_SPARSE_INTERNAL_HPP
#define GENERATIVEQC_POSTHF_SMOOTH_DLPNO_SPARSE_INTERNAL_HPP

#include <cstddef>
#include <limits>
#include <map>
#include <tuple>
#include <vector>

#include "posthf/smooth_dlpno_internal.hpp"
#include "posthf/smooth_dlpno_sparse.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::local_cc::sparse_detail {

inline constexpr std::size_t kInvalidPair = std::numeric_limits<std::size_t>::max();
/** Geometry-independent diagonal Fock shift (Eh) that smoothly decouples exiting PAO/TNO modes
 *  in attenuated semicanonical Fock matrices without breaking O(d) invariance in degenerate
 *  subspaces or introducing Schur-complement jumps as smooth spectral weights vanish. */
inline constexpr double kSmoothExitFockShift = 50.0;

/** Thread-local CpuLinalgPlan RAII binder for smooth_sparse_cc_aot HostGemmFn callbacks. */
class ScopedSparseCcLinalgPlan {
 public:
  explicit ScopedSparseCcLinalgPlan(const tensor::CpuLinalgPlan& plan) noexcept;
  ~ScopedSparseCcLinalgPlan() noexcept;
  ScopedSparseCcLinalgPlan(const ScopedSparseCcLinalgPlan&) = delete;
  ScopedSparseCcLinalgPlan& operator=(const ScopedSparseCcLinalgPlan&) = delete;

 private:
  const tensor::CpuLinalgPlan* previous_;
};

void dispatch_sparse_aot_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                              std::size_t k, double alpha, const double* a, std::size_t lda,
                              const double* b, std::size_t ldb, double beta, double* c,
                              std::size_t ldc);

/** Local fitting metric factor with optional reverse-mode caches (populated when compute_forces).
 */
struct LocalFitFactor {
  bool use_global_df{false};
  /** When true, all weights are 1 on the full auxiliary space and callers whiten raw local
   *  projections directly with ref.w_metric (symmetric J_kept^{-1/2}) without re-factoring J. */
  bool use_ref_w_metric{false};
  std::vector<std::size_t> active_aux;  // [m]
  std::vector<double> l_fit;            // [m, m] row-major, L_fit^T L_fit = W M^{-1} W

  // Reverse-mode caches (populated only when record_reverse_cache == true):
  bool has_reverse_cache{false};
  bool is_truncated{false};
  bool used_cholesky{false};
  double gamma{1.0};
  double spectral_cut{0.0};
  std::vector<double> w_act;   // [m]
  std::vector<double> j_act;   // [m, m] symmetric J_ao (or J_kept) block
  std::vector<double> chol_l;  // [m, m] lower Cholesky factor when used_cholesky
  std::vector<double> g_sub;   // [m, m] projected P_proj block when is_truncated
  std::vector<double> g_sqrt;  // [m, m] G^{1/2} when is_truncated
  tensor::CpuSymmetricEigenResult g_eig;
  tensor::CpuSymmetricEigenResult h_or_m_eig;
};

struct SparseRetainedMetricSubspace {
  bool truncated{false};
  std::size_t naux{0};
  std::size_t r_kept{0};
  std::vector<double> p_proj;  // S_kept S_kept^T [naux, naux]
  std::vector<double> j_kept;  // S_kept diag(lambda_kept) S_kept^T [naux, naux]
};

SparseRetainedMetricSubspace build_sparse_retained_subspace(
    const tensor::CpuSymmetricEigenResult& j_eig, const std::vector<std::size_t>& j_kept,
    std::size_t naux, const tensor::CpuLinalgPlan& plan);

LocalFitFactor build_local_fit_factor(const std::vector<double>& j_ao, std::size_t naux,
                                      const std::vector<double>& w_fit, double gamma,
                                      bool enable_local_fitting,
                                      const SparseRetainedMetricSubspace& sub,
                                      const tensor::CpuLinalgPlan& plan,
                                      bool allow_global_df_shortcut = true,
                                      bool record_reverse_cache = false);

/** Reverse-mode cache for build_compressed_pao_basis (populated only when compute_forces). */
struct SparsePaoReverseCache {
  bool all_unit{false};
  bool used_compact_gram{false};
  bool use_spectral_attenuation{false};
  double spec_lo{1.0e-10};
  double spec_hi{1.0e-4};
  std::size_t d_pao{0};
  std::vector<std::size_t> act_ao;  // [m_ao]
  std::vector<double> w_act;        // [m_ao]
  std::vector<double> x_mat;        // [m_ao, n_vir] = diag(sqrt(w_act)) U_v[act_ao, :]
  tensor::CpuSymmetricEigenResult gram_or_a_eig;
  std::vector<std::size_t> kept_pao;  // [d_pao]
  std::vector<double> s_pao;          // [d_pao] smooth spectral weights
  std::vector<double> p_raw;          // [n_vir, d_pao]
  std::vector<double> p_raw_att;      // [n_vir, d_pao] = P_raw * diag(s_pao)
  tensor::CpuSymmetricEigenResult f_eig;
};

/** Compact per-pair forward state for sparse DLPNO (plus optional reverse caches). */
struct SparsePair {
  std::size_t i{0};
  std::size_t j{0};
  double s_pair{0.0};
  double w_pair{1.0};
  double w_e_screen{1.0};
  double w_cc_pair{1.0};
  std::size_t d_pao{0};
  std::vector<std::size_t> active_pao_atoms;
  std::vector<double> p_pao;      // [n_vir, d_pao] strictly orthonormal PAO basis
  std::vector<double> p_pao_eff;  // [n_vir, d_pao] smoothly attenuated PAO basis (P_raw_att * V_f)
  std::vector<double> eps_pao;    // [d_pao]
  std::vector<double> k_pao;      // [d_pao, d_pao]
  std::vector<double> t0_pao;     // [d_pao, d_pao]
  LocalFitFactor fit;             // local DF factor (or global DF flag)
  std::size_t r_pno{0};
  std::vector<double> q_pno;      // [n_vir, r_pno]
  std::vector<double> eps_pno;    // [r_pno]
  std::vector<double> pno_occ;    // [r_pno]
  std::vector<double> w_pno;      // [r_pno]
  std::vector<double> mp2_w_pno;  // [d_pao] independent MP2-PNO weights when enable_mp2_pno
  std::vector<double> k_pno;      // [r_pno, r_pno]
  std::vector<double> t0_pno;     // [r_pno, r_pno]
  std::vector<double> t2_pno;     // [r_pno, r_pno]
  std::vector<double> b_vv_pno0;  // [m_aux, r_pno, r_pno]
  double mp2_pair_energy_pao{0.0};
  double mp2_pair_energy_pno{0.0};

  // Optional reverse-mode caches (empty when compute_forces == false):
  SparsePaoReverseCache pao_rev{};
  tensor::CpuSymmetricEigenResult pno_d_eig{};
  std::vector<std::size_t> pno_kept_cols;
  std::vector<double> pno_u_keep;  // [d_pao, r_pno]
};

/** Compact per-triple forward state for sparse DLPNO (plus optional reverse caches). */
struct SparseTriple {
  std::size_t i{0};
  std::size_t j{0};
  std::size_t k{0};
  double mult{1.0};
  double s_ijk{0.0};
  double w_ijk{1.0};
  double w_topo{1.0};
  double w_trip{1.0};
  std::size_t r_tno{0};
  bool use_smooth_w_tno{false};
  std::vector<double> q_tno;       // [n_vir, r_tno]
  std::vector<double> eps_tno;     // [r_tno]
  std::vector<double> w_tno_semi;  // [r_tno, r_tno]

  // Optional reverse-mode caches (empty when compute_forces == false):
  bool canonical_tno{false};
  std::size_t pids[3]{kInvalidPair, kInvalidPair, kInvalidPair};
  std::size_t r_sum{0};
  std::vector<double> x_t;  // [n_vir, r_sum]
  tensor::CpuSymmetricEigenResult gram_eig{};
  std::vector<std::size_t> kept_tno;
  std::vector<double> w_kept;
  std::vector<double> q_raw;  // [n_vir, r_tno]
  tensor::CpuSymmetricEigenResult f_eig{};
  std::vector<double> w_block;   // [r_tno^3]
  std::vector<double> v_block;   // [r_tno^3]
  std::vector<double> t3_block;  // [r_tno^3]
};

/** Complete forward state handed to the sparse reverse-mode force engine when compute_forces. */
struct SparseReverseState {
  const detail::SmoothDfRhfRef* ref{nullptr};
  const PipekMezeyResult* pm{nullptr};
  bool do_localize{false};
  std::size_t n_frz{0};
  std::size_t n_occ{0};
  std::size_t n_vir{0};
  std::size_t n_mo{0};
  std::size_t n_mo_full{0};
  std::size_t nbf{0};
  std::size_t naux{0};
  std::size_t n_atoms{0};

  const std::vector<double>* u_loc{nullptr};       // [n_occ, n_occ]
  const std::vector<double>* c_occ_can{nullptr};   // [nbf, n_occ]
  const std::vector<double>* l_occ{nullptr};       // [nbf, n_occ]
  const std::vector<double>* c_vir{nullptr};       // [nbf, n_vir]
  const std::vector<double>* eps_vir{nullptr};     // [n_vir]
  const std::vector<double>* f_loc{nullptr};       // [n_mo, n_mo]
  const std::vector<double>* s_half{nullptr};      // [nbf, nbf]
  const std::vector<double>* u_v{nullptr};         // [nbf, n_vir]
  const std::vector<double>* sl{nullptr};          // [nbf, n_occ]
  const std::vector<double>* d_atom{nullptr};      // [n_occ, n_atoms]
  const std::vector<int>* ao_atoms{nullptr};       // [nbf]
  const std::vector<int>* aux_atoms{nullptr};      // [naux]
  const std::vector<double>* w_pao_i{nullptr};     // [n_occ, nbf]
  const std::vector<double>* w_fit_atom{nullptr};  // [n_occ, n_atoms]
  const SparseRetainedMetricSubspace* retained_sub{nullptr};

  const std::vector<SparsePair>* pairs{nullptr};
  const std::vector<std::size_t>* pair_lookup{nullptr};
  const std::vector<std::vector<std::size_t>>* occ_neighbors{nullptr};
  const std::vector<std::size_t>* cc_pair_lookup{nullptr};
  const std::vector<std::vector<std::size_t>>* cc_neighbors{nullptr};
  const std::vector<std::vector<std::size_t>>* two_hop_neighbors{nullptr};
  const std::vector<std::vector<std::size_t>>* overlapping_pairs{nullptr};

  bool need_global_b_mo{false};
  bool use_ao_ring{false};
  bool use_trip_lfit{false};
  const std::vector<double>* b_oo{nullptr};
  const std::vector<double>* b_ov{nullptr};
  const std::vector<double>* b_vv{nullptr};
  const std::vector<std::vector<double>>* b_ov_by_occ{nullptr};
  const std::vector<double>* h_eff{nullptr};
  const std::vector<double>* t1{nullptr};
  const std::vector<std::vector<double>>* u_pno{nullptr};
  const std::vector<std::vector<std::size_t>>* ao_pno_u{nullptr};
  const std::vector<std::vector<double>>* b_ov_u{nullptr};
  const std::vector<std::vector<double>>* c_pno_ao_t{nullptr};
  const std::vector<std::vector<std::size_t>>* ao_pno_t{nullptr};

  const std::vector<SparseTriple>* triples{nullptr};
  const std::map<std::tuple<std::size_t, std::size_t, std::size_t>, std::size_t>* triple_lookup{
      nullptr};
  /** Live host working-set bytes already retained by the forward state when entering reverse. */
  std::size_t forward_live_bytes{0};
#if GENERATIVEQC_HAS_CUDA
  SparseCudaContext* cuda_ctx{nullptr};
#endif
};

/** Compute exact relaxed analytic Cartesian nuclear forces (-dE/dR) for the converged sparse
 *  DLPNO state using compiler-generated smooth_sparse_cc_aot, smooth_spatial_aot, and
 *  smooth_local_triples_aot reverse-mode VJPs + Pipek-Mezey CPL + RHF CPHF. */
void compute_sparse_dlpno_forces_from_state(const SparseReverseState& st,
                                            const SparseDlpnoOptions& options,
                                            SparseDlpnoResult& result);

}  // namespace generativeqc::local_cc::sparse_detail

#endif  // GENERATIVEQC_POSTHF_SMOOTH_DLPNO_SPARSE_INTERNAL_HPP
