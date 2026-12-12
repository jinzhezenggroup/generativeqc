#ifndef GENERATIVEQC_POSTHF_SMOOTH_DLPNO_SPARSE_INTERNAL_HPP
#define GENERATIVEQC_POSTHF_SMOOTH_DLPNO_SPARSE_INTERNAL_HPP

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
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
  std::vector<double> q_tno;          // [n_vir, r_tno]
  std::vector<double> eps_tno;        // [r_tno]
  std::vector<double> w_tno_semi;     // [r_tno, r_tno]
  std::vector<double> tno_pno_coeff;  // [r_sum, r_tno]: Q_tno = sum_m Q_{pids[m]} * coeff_m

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

struct SparseLocalCcContext;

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
  bool use_cc_lfit{false};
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
  const std::vector<std::vector<double>>* local_3c_orb_half_ao{nullptr};
  const std::vector<std::size_t>* local_3c_orb_aux_slot{nullptr};
  const SparseLocalCcContext* local_cc_ctx{nullptr};

  const std::vector<SparseTriple>* triples{nullptr};
  const std::map<std::tuple<std::size_t, std::size_t, std::size_t>, std::size_t>* triple_lookup{
      nullptr};
  /** Live host working-set bytes already retained by the forward state when entering reverse. */
  std::size_t forward_live_bytes{0};
#if GENERATIVEQC_HAS_CUDA
  SparseCudaContext* cuda_ctx{nullptr};
#endif
};

/** Accumulated MO/AO/domain cotangents ready for CPL + RHF CPHF nuclear gradient assembly. */
struct SparseOrbitalDomainCotangents {
  std::vector<double> bar_b_oo;          // [naux, oo] (only when need_global_b_mo && include_ccsd)
  std::vector<double> bar_b_ov;          // [naux, ov] (only when need_global_b_mo)
  std::vector<double> bar_b_vv;          // [naux, vv] (only when need_global_b_mo && include_ccsd)
  std::vector<double> bar_f_loc;         // [n_mo, n_mo]
  std::vector<double> bar_eps_vir;       // [n_vir]
  std::vector<double> bar_l_occ;         // [nbf, n_occ]
  std::vector<double> bar_c_vir;         // [nbf, n_vir]
  std::vector<double> bar_u_v;           // [nbf, n_vir]
  std::vector<double> bar_w_pao_i;       // [n_occ, nbf]
  std::vector<double> bar_w_fit_atom;    // [n_occ, n_atoms]
  std::vector<double> bar_w_pair;        // [n_pairs]
  std::vector<double> bar_d_atom_extra;  // [n_occ, n_atoms]
  std::vector<double> bar_j_ao_extra;    // [naux, naux]
  std::vector<double> bar_3c_ao_extra;   // [nbf*nbf, naux]
  std::vector<double> bar_w_metric_extra;  // optional [naux, naux]
  std::vector<double> bar_p_proj_extra;    // optional [naux, naux]
  std::vector<double> bar_j_kept_extra;    // optional [naux, naux]

  void init(const SparseReverseState& st, bool include_ccsd) {
    const std::size_t oo = st.n_occ * st.n_occ;
    const std::size_t ov = st.n_occ * st.n_vir;
    const std::size_t vv = st.n_vir * st.n_vir;
    if (st.need_global_b_mo) {
      bar_b_ov.assign(st.naux * ov, 0.0);
      if (include_ccsd) {
        bar_b_oo.assign(st.naux * oo, 0.0);
        bar_b_vv.assign(st.naux * vv, 0.0);
      }
    }
    bar_f_loc.assign(st.n_mo * st.n_mo, 0.0);
    bar_eps_vir.assign(st.n_vir, 0.0);
    bar_l_occ.assign(st.nbf * st.n_occ, 0.0);
    bar_c_vir.assign(st.nbf * st.n_vir, 0.0);
    bar_u_v.assign(st.nbf * st.n_vir, 0.0);
    bar_w_pao_i.assign(st.n_occ * st.nbf, 0.0);
    bar_w_fit_atom.assign(st.n_occ * st.n_atoms, 0.0);
    bar_w_pair.assign(st.pairs->size(), 0.0);
    bar_d_atom_extra.assign(st.n_occ * st.n_atoms, 0.0);
    bar_j_ao_extra.assign(st.naux * st.naux, 0.0);
    bar_3c_ao_extra.assign(st.nbf * st.nbf * st.naux, 0.0);
  }
};

/** Accumulator for reverse-mode cotangents produced by Stage R4 (and optionally Stage R5). */
struct SparseCcsdAdjointOut {
  std::vector<double> bar_t1;  // [ov]
  std::vector<std::vector<double>> bar_t2_pno;
  std::vector<std::vector<double>> bar_q_pno;
  std::vector<std::vector<double>> bar_w_pno;
  std::vector<std::vector<double>> bar_pno_occ;
  std::vector<std::vector<double>> bar_k_pno;
  std::vector<std::vector<double>> bar_t0_pno;
  std::vector<double> bar_w_cc_pair;
};

/** Reverse-mode pullback of build_local_fit_factor (defined in smooth_dlpno_sparse_forces.cpp). */
void pullback_local_fit_factor(
    const LocalFitFactor& fit, std::size_t naux, const std::vector<double>& bar_l_fit,
    std::vector<double>& bar_j_ao_extra, std::vector<double>& bar_w_metric_extra,
    std::vector<double>& bar_p_proj_extra, std::vector<double>& bar_j_kept_extra,
    std::vector<double>& bar_w_act_out, const tensor::CpuLinalgPlan& plan, std::size_t& flops_acc);

/** O(N) precomputed per-orbital / per-pair local-fitting context for Stage 4 & Stage R4 CCSD
 *  when options.enable_local_fitting is enabled (zero global b_oo, b_ov, b_vv, bt_oo, bt_vo!). */
struct SparseLocalCcContext {
  std::vector<LocalFitFactor> orb_fit;                  // [n_occ]
  std::vector<std::vector<std::size_t>> aux_union_k;    // [n_occ]
  std::vector<std::vector<std::size_t>> aux_pos_k;      // [n_occ][naux] -> slot in aux_union_k[k]
  std::vector<std::vector<std::size_t>> ao_ovlp_nbrs;   // [nbf]
  std::vector<std::vector<double>> c_pno_ao;            // [n_pairs][nbf * r_pno]
  std::vector<std::vector<std::size_t>> ao_pno;         // [n_pairs]
  std::vector<std::vector<std::size_t>> ao_k_cc;        // [n_occ]
  std::vector<std::vector<std::size_t>> ao_k_exch;      // [n_occ]
  std::vector<std::vector<std::size_t>> ao_rho_k_exch;  // [n_occ]
  std::vector<std::vector<std::size_t>> u_k_exch;       // [n_occ] (only when use_ao_ring)
  std::vector<double> l_occ_cols;                       // [n_occ * nbf]
  // Static O(N) caches populated once after local_3c (reused across all CC & Lambda iterations):
  std::vector<std::vector<double>> g_h_k;    // [n_occ][mk * nbf] = (L_k^T L_k) H_k
  std::vector<std::vector<double>> s_c_pno;  // [n_pairs][nbf * r] = S_ao * C_pno
  std::vector<std::vector<std::size_t>>
      pair_occ_list;                                   // [n_pairs] unique occs in overlapping_pairs
  std::vector<std::vector<std::size_t>> pair_occ_pos;  // [n_pairs][n_occ] -> slot in pair_occ_list
  std::vector<std::vector<double>> b_ov_pair;          // [n_pairs][n_loc_occ * mp * r]
  // Compact O(1) orbitals ko whose ao_h_orb[ko] intersects ao_pno[pid] (exact nonzero b_ov(ko,
  // pid)):
  std::vector<std::vector<std::size_t>> pair_bov_occ;  // [n_pairs] active ko for 4.4a & 4.4c
  std::vector<std::vector<std::size_t>> pair_bov_pos;  // [n_pairs][n_occ] -> slot in pair_bov_occ
  std::vector<std::vector<double>> b_ov_dress;         // [n_pairs][n_bov * mp * r]
  std::vector<std::vector<std::size_t>> exch_l_list;   // [n_occ] active l orbitals for 4.4e
  std::vector<std::vector<std::size_t>> exch_l_pos;    // [n_occ][n_occ] -> slot in exch_l_list
  // Compact O(1) AO support lists for strictly O(N) CC/Lambda iterations:
  std::vector<std::vector<std::size_t>> ao_occ;    // [n_occ] active AOs of L_occ[:, o]
  std::vector<std::vector<std::size_t>> ao_h_orb;  // [n_occ] exact O(1) AO support of H_o
  std::vector<std::vector<std::size_t>> ao_h_k;    // [n_occ] active AOs of H_k
  std::vector<std::vector<double>> g_h_k_sub;      // [n_occ][mk * d_h_orb] = g_h_k[:, ao_h_orb[k]]
  std::vector<std::vector<std::size_t>> ao_s_pno;  // [n_pairs] active AOs of S_ao * C_pno
  std::vector<std::vector<double>> f_vv0_pairs;    // [n_pairs][r * r] = Q_p^T F_loc[vv] Q_p
  std::vector<std::vector<std::size_t>> pair_ao_ol;  // [n_pairs] active AOs of pair_occ_list
  std::vector<std::vector<double>>
      b_oo0_pair_i;  // [n_pairs][mp * n_loc_occ] static L_p (H_i * L_sub)
  std::vector<std::vector<double>>
      b_oo0_pair_j;  // [n_pairs][mp * n_loc_occ] static L_p (H_j * L_sub)
  // Static precomputed g_ov_kp = g_h_k_sub[k] * C_pno[pid][ao_h_orb[k], :] + PNO overlap pack
  // S_all[r_sum_k, r_tot] for O(N) Step 4.3(3) (inner dim r_sum_k ~ 45 instead of m_ao_k ~ 150!).
  std::vector<std::vector<std::size_t>> fvv_k_pids;   // [n_occ] active overlapping pids per orb k
  std::vector<std::vector<std::size_t>> fvv_k_offs;   // [n_occ] packed column offsets in r_tot
  std::vector<std::size_t> fvv_k_rtot;                // [n_occ] total packed PNO cols per orb k
  std::vector<std::vector<std::size_t>> fvv_k_qids;   // [n_occ] active neighbor qids for orb k
  std::vector<std::vector<std::size_t>> fvv_k_qoffs;  // [n_occ] packed row offsets in r_sum_k
  std::vector<std::size_t> fvv_k_rsum;                // [n_occ] total packed neighbor PNO rows
  std::vector<std::vector<double>> fvv_s_all;         // [n_occ][r_sum_k * r_tot] packed S_{q, p}
  std::vector<std::vector<std::vector<double>>> fvv_g_ov_kp;  // [n_occ][idx][mk * rp]
  // Per-orbital union of pair_occ_list across pairs touching orb o for once-per-orb 4.4c e_oo_t1!
  std::vector<std::vector<std::size_t>> orb_occ_nbrs;     // [n_occ] unique ko needed by pairs of o
  std::vector<std::vector<std::size_t>> orb_occ_nbr_pos;  // [n_occ][n_occ] -> slot in orb_occ_nbrs
  std::vector<std::vector<std::size_t>> orb_ao_occ_nbrs;  // [n_occ] AO support of orb_occ_nbrs[o]
  // Static O(N) Step 4.4e exchange ring caches (eliminate d_hl = ao_h_orb[l] from CC & Lambda!):
  std::vector<std::vector<std::size_t>> exch_i_list;  // [n_occ] active i in cc_neighbors[k]
  std::vector<std::vector<std::size_t>> exch_i_offs;  // [n_occ] packed col offsets in r_k_tot
  std::vector<std::vector<std::size_t>> exch_i_pos;   // [n_occ][n_occ] -> idx in exch_i_list
  std::vector<std::size_t> exch_i_rtot;               // [n_occ] sum r_{ik} over i in cc_nbrs[k]
  std::vector<std::vector<std::vector<double>>>
      exch_e_kl;                                      // [n_occ][ls][mk * r_k_tot] = H_l * C_ik
  std::vector<std::vector<std::size_t>> exch_g_qids;  // [n_occ] unique qid=(j,l) for orb k
  std::vector<std::vector<std::size_t>> exch_g_qpos;  // [n_occ][n_pairs] -> idx in exch_g_qids
  std::vector<std::vector<std::vector<double>>> exch_g_kq;  // [n_occ][idx][mk * rl] = g_h_k * C_pno
  std::vector<std::vector<std::pair<std::size_t, std::size_t>>> exch_nz_pairs_static;  // [n_occ]
  std::vector<std::vector<std::size_t>> exch_ao_ik_static;                             // [n_occ]
  std::vector<std::vector<std::size_t>> exch_ao_rho_static;                            // [n_occ]
  /** Monotonic generation token for static undressed b_vv_pno0 on GPU across T1=0 iterations. */
  std::uint64_t cuda_static_bvv_generation{0};
  /** Monotonic generation token for static exch_e_kl[k][ls] resident on GPU across CC & Lambda. */
  std::uint64_t cuda_exch_e_generation{0};
  /** Flat key offset per orbital k into resident E_kl key table. */
  std::vector<std::size_t> exch_key_offsets;
  std::size_t exch_total_keys{0};
  /** Lazily populated static PNO overlap cache S_{p, q} = Q_p^T Q_q reused across CC iterations. */
  mutable std::vector<std::vector<double>> pno_ov_flat;
  mutable std::vector<double> pno_ov_smax;
  mutable std::size_t pno_ov_n_pairs{0};
  mutable std::size_t pno_ov_bytes{0};
  mutable bool pno_ov_budget_bounded{false};
  mutable std::size_t pno_ov_budget_bytes{0};
  std::size_t total_bytes{0};

  void set_pno_overlap_budget(bool bounded, std::size_t budget_bytes) const noexcept {
    pno_ov_budget_bounded = bounded;
    pno_ov_budget_bytes = budget_bytes;
    if (bounded && pno_ov_bytes > budget_bytes) clear_pno_overlap_cache();
  }

  void clear_pno_overlap_cache() const noexcept {
    pno_ov_flat.clear();
    pno_ov_flat.shrink_to_fit();
    pno_ov_smax.clear();
    pno_ov_smax.shrink_to_fit();
    pno_ov_n_pairs = 0;
    pno_ov_bytes = 0;
  }
};

/** Compact O(N) forward cache saved at converged CCSD for exact reverse-mode Lambda & pullback. */
struct SparseLocalCcForwardCache {
  bool t1_nonzero{false};
  /** Monotonic generation token for converged bt_vv_p on GPU across all Lambda iterations. */
  std::uint64_t cuda_btvv_generation{0};
  std::vector<double> t1_ao;                     // [n_occ * nbf]
  std::vector<double> lam_p_ao;                  // [n_occ * nbf]
  std::vector<std::vector<double>> h_t1_orb;     // [n_occ][m_union * nbf]
  std::vector<double> l_bra;                     // [n_mo * n_mo]
  std::vector<double> l_ket;                     // [n_mo * n_mo]
  std::vector<double> n_ao;                      // [nbf * n_mo]
  std::vector<double> m_ao;                      // [nbf * n_mo]
  std::vector<double> c_aux_ft;                  // [naux]
  std::vector<double> df_ao;                     // [nbf * nbf]
  std::vector<double> f_t;                       // [n_mo * n_mo]
  std::vector<double> df_oo;                     // [oo]
  std::vector<double> f_oo;                      // [oo]
  std::vector<double> r1;                        // [ov]
  std::vector<std::vector<double>> r2_pno;       // [n_pairs][r_p * r_p]
  std::vector<std::vector<double>> c_pno_eff;    // [n_pairs][nbf * r_p] = (C_vir - L_occ T1) Q_p
  std::vector<std::vector<double>> e_x_pair_ij;  // [n_pairs][m_ui * r_p]
  std::vector<std::vector<double>> e_x_pair_ji;  // [n_pairs][m_uj * r_p]
  std::vector<std::vector<double>> f_vv_pairs;   // [n_pairs][r_p * r_p]
  std::vector<std::vector<double>> xa_q;         // [n_pairs][m_p * r_p]
  std::vector<std::vector<double>> xb_q;         // [n_pairs][m_p * r_p]
  std::vector<std::vector<double>> bvo_q_i;      // [n_pairs][m_p * r_p]
  std::vector<std::vector<double>> bvo_q_j;      // [n_pairs][m_p * r_p]
  std::vector<std::vector<double>> bt_oo_i;      // [n_pairs][m_p * n_loc_occ]
  std::vector<std::vector<double>> bt_oo_j;      // [n_pairs][m_p * n_loc_occ]
  std::vector<std::vector<double>> bt_vv_p;      // [n_pairs][m_p * r_p * r_p]
  std::vector<std::vector<std::size_t>> dress_act_k;  // [n_pairs]
  std::vector<std::vector<double>> b_ov_loc_kq;       // [n_pairs][m_p * nk * r_p]
  // Factored O(N) exchange ring cache for fast Lambda iterations (!need_integral_vjp):
  std::vector<std::vector<std::pair<std::size_t, std::size_t>>>
      exch_nz_pairs;                                    // [n_occ][(rho, nu)]
  std::vector<std::vector<std::size_t>> exch_ao_rho_k;  // [n_occ] active rho AOs
  std::vector<std::vector<double>> exch_g_nz_all;       // [n_occ][nj * n_nz]
  std::vector<std::vector<std::vector<std::vector<double>>>>
      exch_g1_ksl;  // [n_occ][nj][nl_j][mk * rl]
  std::vector<std::vector<std::vector<std::vector<double>>>>
      exch_g2_ksl;  // [n_occ][nj][nl_j][mk * rl]
  // Converged exchange-ring W1/W2 tensors [n_occ][nj][act_i_idx][r_ik * r_ij] reused across all
  // Lambda iterations (!need_integral_vjp), eliminating redundant O(N) forward recomputation.
  std::vector<std::vector<std::vector<std::vector<double>>>> exch_w1_p;
  std::vector<std::vector<std::vector<std::vector<double>>>> exch_w2_p;
};

/** Populate static O(N) caches inside SparseLocalCcContext once local_3c is ready. */
void populate_sparse_local_cc_static_caches(
    const detail::SmoothDfRhfRef& ref, const std::vector<std::vector<double>>& orb_half_ao,
    const std::vector<std::size_t>& orb_aux_slot, const std::vector<double>& f_loc,
    const std::vector<SparsePair>& pairs,
    const std::vector<std::vector<std::size_t>>& overlapping_pairs,
    const std::vector<std::vector<std::size_t>>& cc_neighbors,
    const std::vector<std::vector<std::size_t>>& two_hop_neighbors,
    const SparseDlpnoOptions& options, SparseLocalCcContext& ctx, std::size_t& flops_acc);

/** Build O(N) local-fit CCSD context and return required (occ, aux) slots for local_3c. */
SparseLocalCcContext build_sparse_local_cc_context(
    const detail::SmoothDfRhfRef& ref, const std::vector<double>& l_occ,
    const std::vector<double>& c_vir, const std::vector<double>& w_fit_atom,
    const std::vector<int>& aux_atoms, const SparseRetainedMetricSubspace& retained_sub,
    const std::vector<SparsePair>& pairs, const std::vector<std::size_t>& cc_pair_lookup,
    const std::vector<std::vector<std::size_t>>& cc_neighbors,
    const std::vector<std::vector<std::size_t>>& two_hop_neighbors,
    const std::vector<std::vector<std::size_t>>& overlapping_pairs, bool use_ao_ring,
    const std::vector<std::vector<std::size_t>>& ao_pno_u,
    const std::vector<std::vector<std::size_t>>& precomputed_ao_ovlp_nbrs,
    const SparseDlpnoOptions& options, std::vector<std::vector<std::size_t>>& req_aux_for_occ_out,
    std::size_t& flops_acc);

/** Evaluate local-fit T1 x T1 energy contribution (and optional direct gradients for reverse). */
double eval_sparse_local_cc_t1t1_energy(
    const detail::SmoothDfRhfRef& ref, const SparseLocalCcContext& ctx,
    const std::vector<std::vector<double>>& orb_half_ao,
    const std::vector<std::size_t>& orb_aux_slot, const std::vector<double>& c_vir,
    const std::vector<SparsePair>& pairs, const std::vector<double>& t1,
    const SparseDlpnoOptions& options, std::vector<double>* de_dt1_out,
    SparseCcsdAdjointOut* pno_adj_out, SparseOrbitalDomainCotangents* cot_out,
    const std::vector<int>* aux_atoms, const std::vector<double>* w_fit_atom,
    std::size_t& flops_acc);

/** Evaluate local-fit sparse CCSD residual (R1, R2_pno, F_oo) with ZERO global b_oo/b_ov/b_vv. */
void eval_sparse_local_cc_residual(
    const detail::SmoothDfRhfRef& ref, const SparseLocalCcContext& ctx,
    const std::vector<std::vector<double>>& orb_half_ao,
    const std::vector<std::size_t>& orb_aux_slot, const std::vector<double>& l_occ,
    const std::vector<double>& c_vir, const std::vector<double>& f_loc,
    const std::vector<SparsePair>& pairs, const std::vector<std::size_t>& cc_pair_lookup,
    const std::vector<std::vector<std::size_t>>& cc_neighbors,
    const std::vector<std::vector<std::size_t>>& two_hop_neighbors,
    const std::vector<std::vector<std::size_t>>& overlapping_pairs, bool use_ao_ring,
    const std::vector<std::vector<double>>& u_pno, const std::vector<double>& t1,
    const SparseDlpnoOptions& options, std::vector<double>& r1_out,
    std::vector<std::vector<double>>& r2_pno_out, std::vector<double>& f_oo_out,
    SparseDlpnoWorkStats* stats_out, std::size_t& flops_acc,
    SparseLocalCcForwardCache* cache_out = nullptr
#if GENERATIVEQC_HAS_CUDA
    ,
    SparseCudaContext* cuda_ctx = nullptr, SparseCudaTelemetry* fwd_cuda_tel = nullptr
#endif
);

/** Exact reverse-mode VJP of eval_sparse_local_cc_residual (used by Stage R4 Lambda & pullback). */
void eval_sparse_local_cc_residual_vjp(
    const SparseReverseState& st, const SparseDlpnoOptions& options,
    const SparseLocalCcForwardCache& c, const std::vector<double>& bar_r1_in,
    const std::vector<std::vector<double>>& bar_r2_in, bool need_integral_vjp,
    std::vector<double>& bar_t1_out, std::vector<std::vector<double>>& bar_t2_out,
    SparseCcsdAdjointOut* pno_adj_out, SparseOrbitalDomainCotangents* cot_out,
    std::size_t& flops_acc
#if GENERATIVEQC_HAS_CUDA
    ,
    SparseCudaTelemetry* rev_cuda_tel = nullptr
#endif
);

/** Compute exact relaxed analytic Cartesian nuclear forces (-dE/dR) for the converged sparse
 *  DLPNO state using compiler-generated smooth_sparse_cc_aot, smooth_spatial_aot, and
 *  smooth_local_triples_aot reverse-mode VJPs + Pipek-Mezey CPL + RHF CPHF. */
void compute_sparse_dlpno_forces_from_state(const SparseReverseState& st,
                                            const SparseDlpnoOptions& options,
                                            SparseDlpnoResult& result);

using SparseClock = std::chrono::steady_clock;

inline double elapsed_sec(SparseClock::time_point t0, SparseClock::time_point t1) noexcept {
  return std::chrono::duration<double>(t1 - t0).count();
}

inline std::size_t checked_mul_size(std::size_t a, std::size_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::overflow_error(std::string("SparseDlpno size overflow in ") + what);
  }
  return a * b;
}

inline std::size_t checked_add_size(std::size_t a, std::size_t b, const char* what) {
  if (b > std::numeric_limits<std::size_t>::max() - a) {
    throw std::overflow_error(std::string("SparseDlpno size overflow in ") + what);
  }
  return a + b;
}

#if GENERATIVEQC_HAS_CUDA
inline std::size_t checked_ceil_align(std::size_t n, std::size_t align) {
  if (align <= 1 || n == 0) return n;
  const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
  if (align - 1 > max_sz - n) {
    throw std::overflow_error("SparseDlpno gpu_bucket_alignment overflow");
  }
  const std::size_t q = (n + align - 1) / align;
  return checked_mul_size(q, align, "gpu_bucket_alignment padding");
}
#endif

inline void check_host_budget(std::size_t required_bytes, std::size_t budget_bytes,
                              const char* stage_label) {
  if (budget_bytes > 0 && required_bytes > budget_bytes) {
    throw std::runtime_error(std::string("SparseDlpno host memory budget exceeded at ") +
                             stage_label + ": required=" + std::to_string(required_bytes) +
                             " bytes > budget=" + std::to_string(budget_bytes) + " bytes");
  }
}

/** On-demand O(N) cache of half-transformed local 3-center orbital slices H(s, i, :). */
struct LocalThreeCenterProvider {
  const std::vector<double>& three_center;  // [nbf, nbf, naux]
  const std::vector<double>& l_occ;         // [nbf, n_occ]
  const std::vector<std::vector<std::size_t>>& ao_ovlp_nbrs;
  std::size_t nbf{0};
  std::size_t n_occ{0};
  std::size_t naux{0};
  std::size_t host_budget_bytes{0};
  const tensor::CpuLinalgPlan& plan;

  static constexpr std::size_t kInvalidSlot = std::numeric_limits<std::size_t>::max();
  std::vector<std::vector<std::size_t>> ao_occ;
  std::vector<std::vector<double>> orb_half_ao;
  std::vector<std::size_t> orb_aux_slot;  // [n_occ * naux] flat O(1) slot lookup
  std::vector<std::size_t> orb_slot_count;
  std::size_t blocks_built{0};
  std::size_t storage_bytes{0};
  double build_sec{0.0};

  LocalThreeCenterProvider(const std::vector<double>& three_center_in,
                           const std::vector<double>& l_occ_in,
                           const std::vector<std::vector<std::size_t>>& ao_ovlp_nbrs_in,
                           std::size_t nbf_in, std::size_t n_occ_in, std::size_t naux_in,
                           std::size_t budget_in, const tensor::CpuLinalgPlan& plan_in);

  /** Ensure H(s, i, :) is cached for every requested (i, s) in req_aux_for_occ. */
  void ensure_orb_aux_map(const std::vector<std::vector<std::size_t>>& req_aux_for_occ,
                          std::size_t live_other_bytes, std::size_t& flops_acc);

  /** Convenience helper ensuring H(s, i, :) for all (s in aux_list, i in orb_list). */
  void ensure_aux_for_orbs(const std::vector<std::size_t>& aux_list,
                           const std::vector<std::size_t>& orb_list, std::size_t live_other_bytes,
                           std::size_t& flops_acc);

  /** Compute E_ov_local[m_aux, n_cols] = H(active_aux, i, :) * c_virt_ao [nbf, n_cols]
   *  using exact nonzero AO row sparsity of c_virt_ao. */
  void project_ov(std::size_t i, const std::vector<std::size_t>& active_aux,
                  const std::vector<double>& c_virt_ao, std::size_t n_cols,
                  std::vector<double>& out, std::size_t& flops_acc) const;

  /** Compute E_oo_local[m_aux] = H(active_aux, occ_l, :) * L[:, occ_o1]. */
  void project_oo_elem(std::size_t occ_l, std::size_t occ_o1,
                       const std::vector<std::size_t>& active_aux, std::vector<double>& out,
                       std::size_t& flops_acc) const;
};

/** Borrowed state bundle passed from compute_sparse_dlpno_cpu into Stage 5 (T0)/(T1) triples. */
struct SparseTriplesStageContext {
  const SparseDlpnoOptions& options;
  const tensor::CpuLinalgPlan& plan;
  const detail::SmoothDfRhfRef& ref;
  std::size_t nbf{0};
  std::size_t n_occ{0};
  std::size_t n_vir{0};
  std::size_t n_mo{0};
  std::size_t naux{0};
  std::size_t n_atoms{0};
  std::size_t oo{0};
  std::size_t vv{0};
  const std::vector<double>& c_vir;
  const std::vector<double>& eps_vir;
  const std::vector<double>& f_loc;
  const std::vector<double>& d_atom;
  const std::vector<int>& aux_atoms;
  const std::vector<double>& w_fit_atom;
  const SparseRetainedMetricSubspace& retained_sub;
  const std::vector<SparsePair>& pairs;
  const std::vector<std::size_t>& pair_lookup;
  const std::vector<std::size_t>& cc_pair_lookup;
  const std::vector<std::vector<std::size_t>>& cc_neighbors;
  bool need_global_b_mo{false};
  bool use_cc_lfit{false};
  const std::vector<double>& b_oo;
  const std::vector<double>& b_vv;
  const std::vector<std::vector<double>>& b_ov_by_occ;
  const std::vector<double>& t1;
  LocalThreeCenterProvider& local_3c;
  const SparseLocalCcContext& local_cc_ctx;
  std::size_t& base_df_bytes;
  std::size_t pno_state_bytes{0};
  std::size_t bvv_pno_bytes{0};
  std::size_t diag_retained_bytes{0};
  std::size_t persistent_force_bytes{0};
  std::size_t ref_live_bytes{0};
  std::size_t global_setup_bytes{0};
  std::vector<SparseTriple>& triples;
  std::map<std::tuple<std::size_t, std::size_t, std::size_t>, std::size_t>& triple_lookup;
  bool& use_trip_lfit;
  std::vector<std::vector<double>>& c_pno_ao_t;
  std::vector<std::vector<std::size_t>>& ao_pno_t;
  SparseDlpnoResult& result;
#if GENERATIVEQC_HAS_CUDA
  SparseCudaContext* ccsd_cuda_ctx{nullptr};
  SparseCudaTelemetry* fwd_cuda_tel{nullptr};
#endif
};

/** Execute Stage 5: Sparse Bounded TNO Perturbative Triples (T0) and Iterative (T1). */
void run_sparse_dlpno_triples_stage(SparseTriplesStageContext& ctx);

}  // namespace generativeqc::local_cc::sparse_detail

#endif  // GENERATIVEQC_POSTHF_SMOOTH_DLPNO_SPARSE_INTERNAL_HPP
