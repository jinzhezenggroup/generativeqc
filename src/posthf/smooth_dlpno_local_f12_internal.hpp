#ifndef GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_INTERNAL_HPP
#define GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_INTERNAL_HPP

#include <chrono>
#include <cstddef>
#include <optional>
#include <vector>

#include "generativeqc/generativeqc.hpp"
#include "posthf/f12_molecular.hpp"
#include "posthf/f12_runtime.hpp"
#include "posthf/smooth_dlpno.hpp"
#include "posthf/smooth_dlpno_internal.hpp"
#include "posthf/smooth_dlpno_local_f12_proj.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::local_cc::local_f12_ops {

using Clock = std::chrono::steady_clock;
inline double elapsed_sec(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double>(t1 - t0).count();
}
std::vector<std::size_t> build_ao_atom_map(const core::System& system);
std::vector<double> build_robust_df_pair_matrix_local(
    std::size_t n_aux, std::size_t n_ri, std::size_t n_left, std::size_t left_off,
    std::size_t n_right, std::size_t right_off, const std::vector<double>& fit_i,
    const std::vector<double>& fit_j, const std::vector<double>& raw_i,
    const std::vector<double>& raw_j, const std::vector<double>& metric, std::size_t& work_acc);
void pullback_robust_df_pair_matrix_local(
    std::size_t n_aux, std::size_t n_ri, std::size_t n_left, std::size_t left_off,
    std::size_t n_right, std::size_t right_off, const std::vector<double>& bar_m,
    const std::vector<double>& fit_i, const std::vector<double>& fit_j,
    const std::vector<double>& raw_i, const std::vector<double>& raw_j,
    const std::vector<double>& metric, std::vector<double>& bar_fit_i,
    std::vector<double>& bar_fit_j, std::vector<double>& bar_raw_i, std::vector<double>& bar_raw_j,
    std::vector<double>& bar_metric, std::size_t& work_acc);
std::vector<double> solve_localized_mp2_amplitudes(
    std::size_t n_act, std::size_t n_vir, const std::vector<double>& rhs,
    const std::vector<double>& u_loc, bool is_identity_u, const std::vector<double>& eps_act,
    const std::vector<double>& eps_vir, const tensor::CpuLinalgPlan& plan);

/** Smooth pair-local correlation fitting operator `K_p = W_p (W_p J W_p + gamma (I - W_p^2))^-1
 * W_p`, compressed exactly onto `active_aux = {p : w_aux[p] > 0}` (mathematically identical to the
 * full `n_aux x n_aux` operator because inactive rows/columns vanish identically in value and
 * first derivative). */
struct LocalFitPairOp {
  bool use_global_fit{true};
  std::size_t n_aux_full{0};
  std::vector<std::size_t> active_aux;  // [m_fit] (empty when use_global_fit)
  std::vector<double> w_act;            // [m_fit]
  std::vector<double> m_inv_act;        // [m_fit, m_fit]
  std::vector<double> k_fit_act;        // [m_fit, m_fit]
  double effective_rank{0.0};

  std::size_t m_aux() const noexcept { return use_global_fit ? n_aux_full : active_aux.size(); }
};
std::vector<double> gather_aux_submatrix(const std::vector<double>& full_mat, std::size_t n_aux,
                                         const LocalFitPairOp& fit_op);
void scatter_aux_submatrix_add(const double* sub_mat, const LocalFitPairOp& fit_op,
                               std::size_t n_aux, std::vector<double>& full_acc);
std::vector<double> gather_aux_rows(const std::vector<double>& full_slice, std::size_t n_ri,
                                    const LocalFitPairOp& fit_op);
void scatter_aux_rows_add(const double* sub_slice, std::size_t n_ri, const LocalFitPairOp& fit_op,
                          std::vector<double>& full_acc);

using f12_proj_detail::SmoothProjectorOp;
using f12_proj_detail::SmoothRiPairAdj;
using f12_proj_detail::SmoothRiPairProj;

struct RiProjBasisContext {
  bool active{false};
  const tensor::CpuSymmetricEigenResult* s_obs_eig{nullptr};
  const std::vector<double>* s_obs_half{nullptr};
  const tensor::CpuSymmetricEigenResult* s_ri_eig{nullptr};
  const std::vector<double>* s_ri_half{nullptr};
  const std::vector<double>* c_occ_rot{nullptr};  // [n_obs_ao, n_occ_full]
  const std::vector<double>* c_vir{nullptr};      // [n_obs_ao, n_vir]
  const std::vector<double>* c_cabs{nullptr};     // [n_ri_ao, n_cabs]
};

struct RiDomainOverlapContext {
  bool active{false};
  const std::vector<double>* d_atom{nullptr};      // [n_act, n_atoms]
  const std::vector<double>* g_atom_off{nullptr};  // [n_atoms, n_atoms] off-diag sum S_mu_nu^2
  const std::vector<double>* nbr_s_atom{nullptr};  // [n_act, n_atoms]
};
LocalFitPairOp build_local_fit_pair_op(const std::vector<double>& j_corr, std::size_t n_aux,
                                       const std::vector<double>& w_aux, double fit_gamma,
                                       bool enable_local_fitting,
                                       const tensor::CpuLinalgPlan& plan);
void pullback_local_fit_pair_op(const LocalFitPairOp& op, const std::vector<double>& j_corr,
                                std::size_t n_aux, double fit_gamma,
                                const std::vector<double>& bar_k_act,
                                std::vector<double>& bar_j_corr, std::vector<double>& bar_w_aux,
                                const tensor::CpuLinalgPlan& plan);

/** Basis-invariant symmetric pair-local CABS+ projector `M_cabs = sym(C_cabs^T W_ri S_ri C_cabs)`,
 * factored strictly on `active_ri = {mu : w_ri_ao[mu] > 0}` so applying/pulling back `M_cabs`
 * avoids `O(n_cabs^2)` dense assembly when `2 * d_ri < n_cabs`. */
struct LocalCabsPairOp {
  bool use_global_cabs{true};
  bool use_factored{false};
  std::size_t r_cabs{0};               // active CABS column count (n_cabs when uncompressed)
  std::vector<std::size_t> active_ri;  // [d_ri]
  std::vector<double> w_act;           // [d_ri]
  std::vector<double> c_act;           // [d_ri, r_cabs]
  std::vector<double> s_c_act;         // [d_ri, r_cabs]
  std::vector<double> b_act;           // [d_ri, r_cabs] = diag(w_act) * s_c_act
  std::vector<double> m_cabs;          // [r_cabs, r_cabs] (only when !use_factored && !use_global)
  double effective_rank{0.0};
};
LocalCabsPairOp build_local_cabs_pair_op(const std::vector<double>& c_cabs,
                                         const std::vector<double>& s_c_cabs, std::size_t n_ri_ao,
                                         std::size_t n_cabs, const std::vector<double>& w_ri_ao,
                                         bool enable_local_cabs,
                                         const std::vector<std::size_t>* cabs_cols,
                                         const tensor::CpuLinalgPlan& plan);
void pullback_local_cabs_pair_op(const LocalCabsPairOp& op, const std::vector<double>& c_cabs,
                                 const std::vector<double>& s_ri, std::size_t n_ri_ao,
                                 std::size_t n_cabs, const std::vector<std::size_t>* cabs_cols,
                                 const std::vector<double>& bar_m,
                                 const std::vector<double>& bar_dc_in,
                                 const std::vector<double>& bar_db_in,
                                 std::vector<double>& bar_c_cabs, std::vector<double>& bar_s_ri,
                                 std::vector<double>& bar_w_ri_ao,
                                 const tensor::CpuLinalgPlan& plan);
std::vector<double> apply_cabs_projector_to_ri_slice(
    const std::vector<double>& src, std::size_t m_aux, std::size_t n_mo_full, std::size_t n_cabs,
    std::size_t n_occ_dim, std::size_t n_vir_dim, const LocalCabsPairOp& cabs_op,
    std::vector<double>& aot_arena, const tensor::CpuLinalgPlan& plan, std::size_t& work_acc);
void pullback_cabs_projector_from_ri_slice(
    const std::vector<double>& src, const std::vector<double>& bar_dst, std::size_t m_aux,
    std::size_t n_mo_full, std::size_t n_cabs, std::size_t n_occ_dim, std::size_t n_vir_dim,
    const LocalCabsPairOp& cabs_op, std::vector<double>& bar_src, std::vector<double>& bar_m_cabs,
    std::vector<double>& bar_dc, std::vector<double>& bar_db, std::vector<double>& aot_arena,
    const tensor::CpuLinalgPlan& plan, std::size_t& work_acc);

/** Complete pair-local projected RI blocks for one unordered active pair (i <= j), stored
 * strictly on `m_fit = fit_op.m_aux()` active auxiliary rows (`[m_fit, n_ri]`). When
 * `skip_f12_blocks` is true (screened `w_pair == 0` pair), only `fit_loc_i`, `fit_i`,
 * `raw_coul_i`, and `raw_coul_j` are needed (zero CABS/F12 storage). */
struct PairProjectedBlocks {
  std::size_t m_aux{0};
  std::size_t r_obs{0};
  std::size_t r_cabs{0};
  std::size_t r_ri{0};
  bool has_f12_blocks{false};
  std::vector<double> fit_loc_i;       // [m_aux, r_ri] BEFORE CABS projection
  std::vector<double> fit_loc_j;       // [m_aux, r_ri] BEFORE CABS projection
  std::vector<double> fit_i;           // [m_aux, r_ri] AFTER CABS projection
  std::vector<double> fit_j;           // [m_aux, r_ri] AFTER CABS projection
  std::vector<double> raw_coul_i;      // [m_aux, r_ri] AFTER CABS projection
  std::vector<double> raw_coul_j;      // [m_aux, r_ri] AFTER CABS projection
  std::vector<double> raw_f12_i;       // [m_aux, r_ri] AFTER CABS projection
  std::vector<double> raw_f12_j;       // [m_aux, r_ri] AFTER CABS projection
  std::vector<double> raw_f12_sq_i;    // [m_aux, r_ri] AFTER CABS projection
  std::vector<double> raw_f12_sq_j;    // [m_aux, r_ri] AFTER CABS projection
  std::vector<double> raw_f12_over_i;  // [m_aux, r_ri] AFTER CABS projection
  std::vector<double> raw_f12_over_j;  // [m_aux, r_ri] AFTER CABS projection
  std::vector<double> raw_comm_i;      // [m_aux, r_ri] AFTER CABS projection
  std::vector<double> raw_comm_j;      // [m_aux, r_ri] AFTER CABS projection
};
PairProjectedBlocks build_pair_projected_blocks(
    std::size_t i_act, std::size_t j_act, std::size_t i_full, std::size_t j_full, bool diagonal,
    bool enable_f12, bool need_f12_blocks, std::size_t n_mo_full, std::size_t n_cabs,
    std::size_t n_occ_dim, std::size_t n_vir_dim, const LocalFitPairOp& fit_op,
    const LocalCabsPairOp& cabs_op, const SmoothRiPairProj* ri_proj,
    const std::vector<std::vector<double>>& fit_rot,
    const std::vector<std::vector<double>>& raw_coul_rot,
    const std::vector<std::vector<double>>& raw_f12_rot,
    const std::vector<std::vector<double>>& raw_f12_sq_rot,
    const std::vector<std::vector<double>>& raw_f12_over_rot,
    const std::vector<std::vector<double>>& raw_comm_rot, std::vector<double>& aot_arena,
    const tensor::CpuLinalgPlan& plan, std::size_t& work_acc,
    const f12_proj_detail::RiSliceAoCache* slice_cache = nullptr,
    const f12_proj_detail::RiAoBasisCache* basis_cache = nullptr);

/** Accumulated rotated-frame cotangents for one energy component (MP2-ord, MP2-F12, or ΔCCSD-F12b).
 * Un-rotated through `U_loc` + Pipek-Mezey CPL into canonical `MolecularF12RiCotangents`. */
struct RotatedCotangentAccum {
  std::vector<double> bar_fock_rot;                   // [n_ri, n_ri]
  std::vector<double> bar_exch_rot;                   // [n_ri, n_ri]
  std::vector<std::vector<double>> bar_fit_rot;       // [n_occ_full][n_aux * n_ri]
  std::vector<std::vector<double>> bar_raw_coul_rot;  // [n_occ_full][n_aux * n_ri]
  std::vector<std::vector<double>> bar_raw_f12_rot;   // [n_occ_full][n_aux * n_ri]
  std::vector<std::vector<double>> bar_raw_f12_sq;    // [n_occ_full][n_aux * n_ri]
  std::vector<std::vector<double>> bar_raw_f12_ovr;   // [n_occ_full][n_aux * n_ri]
  std::vector<std::vector<double>> bar_raw_comm;      // [n_occ_full][n_aux * n_ri]
  std::vector<double> bar_metric_f12;                 // [n_aux, n_aux]
  std::vector<double> bar_metric_f12_sq;              // [n_aux, n_aux]
  std::vector<double> bar_metric_f12_ovr;             // [n_aux, n_aux]
  std::vector<double> bar_metric_comm;                // [n_aux, n_aux]
  std::vector<double> bar_metric_corr_extra;          // [n_aux, n_aux]
  std::vector<double> bar_c_cabs;                     // [n_ri_ao, n_cabs]
  std::vector<double> bar_s_ri;                       // [n_ri_ao, n_ri_ao]
  std::vector<double> bar_d_atom;                     // [n_act, n_atoms]
  std::vector<double> bar_d_ri_atom;                  // [n_act, n_atoms] (fit/CABS domain score)
  std::vector<double> bar_c_obs_vir;                  // [n_obs_ao, n_vir] (PAO / sparse AO V-tile)
  std::vector<double> bar_c_obs_frz;                  // [n_obs_ao, n_occ_full] (RI proj / V-tile)
  std::vector<double> bar_s_obs_extra;                // [n_obs_ao, n_obs_ao] (S^{1/2} Frechet)
  std::vector<double> bar_l_act_extra;                // [n_obs_ao, n_act] (sparse CC / RI proj)
  std::vector<double> bar_3c_obs_ao_extra;            // [n_obs_ao, n_obs_ao, n_aux] (sparse CC)
  // Smooth O(1)-rank RI projector U = S^{1/2} C cotangents (pulled back once in finalize):
  std::vector<double> bar_u_occ_ri;   // [n_obs_ao, n_occ_full]
  std::vector<double> bar_u_vir_ri;   // [n_obs_ao, n_vir]
  std::vector<double> bar_u_cabs_ri;  // [n_ri_ao, n_cabs]
  // Optional OBS correlation DF cotangents in the rotated active occupied frame:
  std::vector<double> bar_b_mo_rot;          // [n_aux, n_mo_full, n_mo_full]
  std::vector<double> bar_fit_coul_obs_rot;  // [n_aux, n_mo_full, n_mo_full]
  std::vector<double> bar_raw_coul_obs_rot;  // [n_aux, n_mo_full, n_mo_full]

  RotatedCotangentAccum(std::size_t n_occ_full, std::size_t n_act, std::size_t n_atoms,
                        std::size_t n_ri, std::size_t n_ri_ao, std::size_t n_cabs,
                        std::size_t n_aux, std::size_t n_mo_full, std::size_t n_obs_ao,
                        std::size_t n_vir, bool with_obs_df, bool with_ri_proj = false)
      : bar_fock_rot(n_ri * n_ri, 0.0),
        bar_exch_rot(n_ri * n_ri, 0.0),
        bar_fit_rot(n_occ_full),
        bar_raw_coul_rot(n_occ_full),
        bar_raw_f12_rot(n_occ_full),
        bar_raw_f12_sq(n_occ_full),
        bar_raw_f12_ovr(n_occ_full),
        bar_raw_comm(n_occ_full),
        bar_metric_f12(n_aux * n_aux, 0.0),
        bar_metric_f12_sq(n_aux * n_aux, 0.0),
        bar_metric_f12_ovr(n_aux * n_aux, 0.0),
        bar_metric_comm(n_aux * n_aux, 0.0),
        bar_metric_corr_extra(n_aux * n_aux, 0.0),
        bar_c_cabs(n_ri_ao * n_cabs, 0.0),
        bar_s_ri(n_ri_ao * n_ri_ao, 0.0),
        bar_d_atom(n_act * n_atoms, 0.0),
        bar_d_ri_atom(n_act * n_atoms, 0.0),
        bar_c_obs_vir(n_obs_ao * n_vir, 0.0),
        bar_c_obs_frz(with_ri_proj ? (n_obs_ao * n_occ_full) : 0, 0.0),
        bar_s_obs_extra(n_obs_ao * n_obs_ao, 0.0),
        bar_u_occ_ri(with_ri_proj ? (n_obs_ao * n_occ_full) : 0, 0.0),
        bar_u_vir_ri(with_ri_proj ? (n_obs_ao * n_vir) : 0, 0.0),
        bar_u_cabs_ri(with_ri_proj ? (n_ri_ao * n_cabs) : 0, 0.0) {
    if (with_obs_df) {
      bar_b_mo_rot.assign(n_aux * n_mo_full * n_mo_full, 0.0);
      bar_fit_coul_obs_rot.assign(n_aux * n_mo_full * n_mo_full, 0.0);
      bar_raw_coul_obs_rot.assign(n_aux * n_mo_full * n_mo_full, 0.0);
    }
  }
};
void commit_ri_pair_adj(std::size_t i_act, std::size_t j_act, bool diagonal, std::size_t n_obs_ao,
                        std::size_t n_ri_ao, std::size_t n_atoms, double cabs_lo, double cabs_hi,
                        const std::vector<double>& d_ri_atom,
                        const std::vector<std::size_t>& obs_ao_atoms,
                        const std::vector<std::size_t>& ri_ao_atoms,
                        const SmoothRiPairProj& ri_proj, SmoothRiPairAdj& adj,
                        RotatedCotangentAccum& acc);
void pullback_pair_projected_blocks(
    std::size_t i_act, std::size_t j_act, std::size_t i_full, std::size_t j_full, bool diagonal,
    std::size_t n_aux, std::size_t n_mo_full, std::size_t n_cabs, std::size_t n_ri_ao,
    std::size_t n_atoms, std::size_t n_occ_dim, std::size_t n_vir_dim, double fit_gamma,
    double fit_lo, double fit_hi, double cabs_lo, double cabs_hi,
    const std::vector<double>& d_ri_atom, const std::vector<std::size_t>& aux_atoms,
    const std::vector<std::size_t>& ri_ao_atoms, const std::vector<double>& j_corr,
    const std::vector<double>& c_cabs, const std::vector<double>& s_ri,
    const LocalFitPairOp& fit_op, const LocalCabsPairOp& cabs_op, const SmoothRiPairProj* ri_proj,
    SmoothRiPairAdj* ri_adj, const PairProjectedBlocks& blk,
    const std::vector<std::vector<double>>& fit_rot,
    const std::vector<std::vector<double>>& raw_coul_rot,
    const std::vector<std::vector<double>>& raw_f12_rot,
    const std::vector<std::vector<double>>& raw_f12_sq_rot,
    const std::vector<std::vector<double>>& raw_f12_over_rot,
    const std::vector<std::vector<double>>& raw_comm_rot, const std::vector<double>& bar_fit_i,
    const std::vector<double>& bar_fit_j, const std::vector<double>& bar_raw_coul_i,
    const std::vector<double>& bar_raw_coul_j, const std::vector<double>& bar_raw_f12_i,
    const std::vector<double>& bar_raw_f12_j, const std::vector<double>& bar_raw_f12_sq_i,
    const std::vector<double>& bar_raw_f12_sq_j, const std::vector<double>& bar_raw_f12_over_i,
    const std::vector<double>& bar_raw_f12_over_j, const std::vector<double>& bar_raw_comm_i,
    const std::vector<double>& bar_raw_comm_j, RotatedCotangentAccum& acc,
    std::vector<double>& aot_arena, const tensor::CpuLinalgPlan& plan, std::size_t& work_acc,
    const f12_proj_detail::RiSliceAoCache* slice_cache = nullptr,
    const f12_proj_detail::RiAoBasisCache* basis_cache = nullptr,
    f12_proj_detail::RiSliceAoAdj* slice_adj = nullptr);
f12::MolecularF12RiCotangents finalize_canonical_cotangents(
    const RotatedCotangentAccum& acc, const f12::PreparedMolecularF12State& state,
    const std::vector<double>& fock_ri, const std::vector<double>& exchange_ri,
    const std::vector<double>& b_mo_corr, const std::vector<double>& fit_coul_obs,
    const std::vector<double>& raw_coul_obs, const std::vector<std::size_t>& active_occ,
    std::size_t n_act, std::size_t n_atoms, std::size_t n_ri_ao,
    const std::vector<std::size_t>& obs_ao_atoms, const std::vector<double>& l_act,
    const std::vector<double>& s_l_act, const std::vector<double>& u_loc,
    const std::vector<double>& u_full, const std::vector<double>& /*r_ri*/, bool localized_occupied,
    const std::optional<PipekMezeyResult>& pm_res, const tensor::CpuLinalgPlan& plan,
    double& cpl_res_max_out, const RiProjBasisContext* ri_proj_ctx = nullptr,
    const RiDomainOverlapContext* ri_dom_ctx = nullptr, double* cpl_sec_out = nullptr);

}  // namespace generativeqc::local_cc::local_f12_ops

#endif  // GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_INTERNAL_HPP
