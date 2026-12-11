#include "posthf/smooth_dlpno_local_f12.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "f12/generated_f12_cabs_singles_cpu.hpp"
#include "f12/generated_f12_ccsd_v_tile_cpu.hpp"
#include "f12/generated_f12_df_rccsd_core_cpu.hpp"
#include "f12/generated_f12_mp2_molecular_pair_cpu.hpp"
#include "f12/generated_f12_robust_df_pair_cpu.hpp"
#include "f12/generated_smooth_local_f12_cpu.hpp"
#include "f12/generated_smooth_spatial_cpu.hpp"
#include "generativeqc/generativeqc.hpp"
#include "integrals/s_integrals.hpp"
#include "posthf/f12_runtime.hpp"
#if GENERATIVEQC_HAS_CUDA
#include "posthf/f12_ccsd_cuda_kernels.hpp"
#include "posthf/smooth_dlpno_local_f12_cuda_ops.hpp"
#endif
#include "posthf/smooth_dlpno.hpp"
#include "posthf/smooth_dlpno_internal.hpp"
#include "posthf/smooth_dlpno_local_f12_proj.hpp"
#include "posthf/smooth_dlpno_sparse_internal.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::local_cc {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_sec(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double>(t1 - t0).count();
}

/** Build function-to-atom map for any core::System using its basis representation. */
std::vector<std::size_t> build_ao_atom_map(const core::System& system) {
  std::vector<std::size_t> atoms;
  for (const auto& shell : system.shells) {
    const std::size_t l = shell.angular_momentum;
    const std::size_t cnt = (system.basis_representation == GENERATIVEQC_BASIS_SPHERICAL)
                                ? (2 * l + 1)
                                : ((l + 1) * (l + 2) / 2);
    for (std::size_t k = 0; k < cnt; ++k) {
      atoms.push_back(shell.atom_index);
    }
  }
  return atoms;
}

/** Robust DF pair matrix `fit_i^T raw_j + raw_i^T fit_j - fit_i^T metric fit_j` via build-time
 * compiler-emitted `robust_df_pair_primal` AOT kernel. */
std::vector<double> build_robust_df_pair_matrix_local(
    std::size_t n_aux, std::size_t n_ri, std::size_t n_left, std::size_t left_off,
    std::size_t n_right, std::size_t right_off, const std::vector<double>& fit_i,
    const std::vector<double>& fit_j, const std::vector<double>& raw_i,
    const std::vector<double>& raw_j, const std::vector<double>& metric, std::size_t& work_acc) {
  std::vector<double> out(n_left * n_right, 0.0);
  if (n_left == 0 || n_right == 0 || n_aux == 0) return out;
  std::vector<double> fi(n_aux * n_left, 0.0), ri_s(n_aux * n_left, 0.0);
  std::vector<double> fj(n_aux * n_right, 0.0), rj_s(n_aux * n_right, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    std::copy_n(fit_i.data() + p * n_ri + left_off, n_left, fi.data() + p * n_left);
    std::copy_n(raw_i.data() + p * n_ri + left_off, n_left, ri_s.data() + p * n_left);
    std::copy_n(fit_j.data() + p * n_ri + right_off, n_right, fj.data() + p * n_right);
    std::copy_n(raw_j.data() + p * n_ri + right_off, n_right, rj_s.data() + p * n_right);
  }
  namespace rdf_aot = generativeqc::f12::robust_df_pair_aot;
  std::vector<double> arena(rdf_aot::robust_df_pair_primal_arena_elements(n_aux, n_left, n_right),
                            0.0);
  rdf_aot::robust_df_pair_primal_Inputs in{};
  in.fit_left = fi.data();
  in.fit_right = fj.data();
  in.metric = metric.data();
  in.raw_left = ri_s.data();
  in.raw_right = rj_s.data();
  const auto res = rdf_aot::run_robust_df_pair_primal_cpu(
      n_aux, n_left, n_right, in, arena.data(), arena.size(), &detail::dispatch_smooth_gemm);
  work_acc += rdf_aot::robust_df_pair_primal_contraction_work(n_aux, n_left, n_right);
  std::copy_n(res.matrix, n_left * n_right, out.data());
  return out;
}

/** Exact compiler-emitted reverse-mode pullback of `build_robust_df_pair_matrix_local` into
 * pair-local `[n_aux, n_ri]` slices and `[n_aux, n_aux]` metric cotangent. */
void pullback_robust_df_pair_matrix_local(
    std::size_t n_aux, std::size_t n_ri, std::size_t n_left, std::size_t left_off,
    std::size_t n_right, std::size_t right_off, const std::vector<double>& bar_m,
    const std::vector<double>& fit_i, const std::vector<double>& fit_j,
    const std::vector<double>& raw_i, const std::vector<double>& raw_j,
    const std::vector<double>& metric, std::vector<double>& bar_fit_i,
    std::vector<double>& bar_fit_j, std::vector<double>& bar_raw_i, std::vector<double>& bar_raw_j,
    std::vector<double>& bar_metric, std::size_t& work_acc) {
  if (n_left == 0 || n_right == 0 || n_aux == 0) return;
  std::vector<double> fi(n_aux * n_left, 0.0), ri_s(n_aux * n_left, 0.0);
  std::vector<double> fj(n_aux * n_right, 0.0), rj_s(n_aux * n_right, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    std::copy_n(fit_i.data() + p * n_ri + left_off, n_left, fi.data() + p * n_left);
    std::copy_n(raw_i.data() + p * n_ri + left_off, n_left, ri_s.data() + p * n_left);
    std::copy_n(fit_j.data() + p * n_ri + right_off, n_right, fj.data() + p * n_right);
    std::copy_n(raw_j.data() + p * n_ri + right_off, n_right, rj_s.data() + p * n_right);
  }
  namespace rdf_aot = generativeqc::f12::robust_df_pair_aot;
  std::vector<double> arena(rdf_aot::robust_df_pair_vjp_arena_elements(n_aux, n_left, n_right),
                            0.0);
  rdf_aot::robust_df_pair_vjp_Inputs in{};
  in.bar_matrix = bar_m.data();
  in.fit_left = fi.data();
  in.fit_right = fj.data();
  in.metric = metric.data();
  in.raw_left = ri_s.data();
  in.raw_right = rj_s.data();
  const auto res = rdf_aot::run_robust_df_pair_vjp_cpu(n_aux, n_left, n_right, in, arena.data(),
                                                       arena.size(), &detail::dispatch_smooth_gemm);
  work_acc += rdf_aot::robust_df_pair_vjp_contraction_work(n_aux, n_left, n_right);
  for (std::size_t p = 0; p < n_aux; ++p) {
    for (std::size_t l = 0; l < n_left; ++l) {
      bar_fit_i[p * n_ri + left_off + l] += res.bar_fit_left[p * n_left + l];
      bar_raw_i[p * n_ri + left_off + l] += res.bar_raw_left[p * n_left + l];
    }
    for (std::size_t r = 0; r < n_right; ++r) {
      bar_fit_j[p * n_ri + right_off + r] += res.bar_fit_right[p * n_right + r];
      bar_raw_j[p * n_ri + right_off + r] += res.bar_raw_right[p * n_right + r];
    }
  }
  for (std::size_t k = 0; k < n_aux * n_aux; ++k) {
    bar_metric[k] += res.bar_metric[k];
  }
}

/** Exact closed-form solution of `(eps_a + eps_b) T_{ij}^{ab} - sum_k (F_{ik} T_{kj}^{ab} +
 * F_{jk} T_{ik}^{ab}) = -rhs_{ij}^{ab}` using the known active occupied eigenframe
 * `F_oo = U_loc^T diag(eps_act) U_loc`. Zero iterations, machine-precision exact. */
std::vector<double> solve_localized_mp2_amplitudes(
    std::size_t n_act, std::size_t n_vir, const std::vector<double>& rhs,
    const std::vector<double>& u_loc, bool is_identity_u, const std::vector<double>& eps_act,
    const std::vector<double>& eps_vir, const tensor::CpuLinalgPlan& plan) {
  const std::size_t oo = n_act * n_act;
  const std::size_t vv = n_vir * n_vir;
  std::vector<double> t2(oo * vv, 0.0);
  if (n_act == 0 || n_vir == 0) return t2;

  if (is_identity_u) {
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t j = 0; j < n_act; ++j) {
        const double e_ij = eps_act[i] + eps_act[j];
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const std::size_t idx = (i * n_act + j) * vv + a * n_vir + b;
            t2[idx] = -rhs[idx] / (eps_vir[a] + eps_vir[b] - e_ij);
          }
        }
      }
    }
    return t2;
  }

  // Transform rhs from localized (i, j) to canonical (m, n):
  //   R_can[m, n, ab] = sum_{i, j} U[m, i] * U[n, j] * rhs[i, j, ab].
  std::vector<double> tmp1(oo * vv, 0.0);
  std::vector<double> r_can(oo * vv, 0.0);
  // First index: tmp1[m, j*vv] = sum_i U[m, i] * rhs[i, j*vv].
  tensor::cpu_gemm('N', 'N', n_act, n_act * vv, n_act, u_loc.data(), rhs.data(), tmp1.data(), 1.0,
                   0.0, plan);
  // Second index per m: r_can[m, n, vv] = sum_j U[n, j] * tmp1[m, j, vv].
  for (std::size_t m = 0; m < n_act; ++m) {
    tensor::cpu_gemm('N', 'N', n_act, vv, n_act, u_loc.data(), tmp1.data() + m * n_act * vv,
                     r_can.data() + m * n_act * vv, 1.0, 0.0, plan);
  }
  for (std::size_t m = 0; m < n_act; ++m) {
    for (std::size_t n = 0; n < n_act; ++n) {
      const double e_mn = eps_act[m] + eps_act[n];
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const std::size_t idx = (m * n_act + n) * vv + a * n_vir + b;
          r_can[idx] = -r_can[idx] / (eps_vir[a] + eps_vir[b] - e_mn);
        }
      }
    }
  }
  // Transform back from canonical (m, n) to localized (i, j):
  //   T[i, j, ab] = sum_{m, n} U[m, i] * U[n, j] * T_can[m, n, ab].
  for (std::size_t m = 0; m < n_act; ++m) {
    tensor::cpu_gemm('T', 'N', n_act, vv, n_act, u_loc.data(), r_can.data() + m * n_act * vv,
                     tmp1.data() + m * n_act * vv, 1.0, 0.0, plan);
  }
  tensor::cpu_gemm('T', 'N', n_act, n_act * vv, n_act, u_loc.data(), tmp1.data(), t2.data(), 1.0,
                   0.0, plan);
  return t2;
}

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

/** Gather `[m_fit, m_fit]` active-auxiliary sub-matrix from a full `[n_aux, n_aux]` metric. */
std::vector<double> gather_aux_submatrix(const std::vector<double>& full_mat, std::size_t n_aux,
                                         const LocalFitPairOp& fit_op) {
  if (fit_op.use_global_fit) return full_mat;
  const std::size_t m = fit_op.active_aux.size();
  std::vector<double> sub(m * m, 0.0);
  for (std::size_t a = 0; a < m; ++a) {
    const std::size_t pa = fit_op.active_aux[a];
    const double* src = full_mat.data() + pa * n_aux;
    double* dst = sub.data() + a * m;
    for (std::size_t b = 0; b < m; ++b) dst[b] = src[fit_op.active_aux[b]];
  }
  return sub;
}

/** Scatter `[m_fit, m_fit]` metric cotangent back into a full `[n_aux, n_aux]` accumulator. */
void scatter_aux_submatrix_add(const double* sub_mat, const LocalFitPairOp& fit_op,
                               std::size_t n_aux, std::vector<double>& full_acc) {
  if (fit_op.use_global_fit) {
    for (std::size_t k = 0; k < n_aux * n_aux; ++k) full_acc[k] += sub_mat[k];
    return;
  }
  const std::size_t m = fit_op.active_aux.size();
  for (std::size_t a = 0; a < m; ++a) {
    const std::size_t pa = fit_op.active_aux[a];
    double* dst = full_acc.data() + pa * n_aux;
    const double* src = sub_mat + a * m;
    for (std::size_t b = 0; b < m; ++b) dst[fit_op.active_aux[b]] += src[b];
  }
}

/** Gather `[m_fit, n_ri]` active-auxiliary rows from a full `[n_aux, n_ri]` RI slice. */
std::vector<double> gather_aux_rows(const std::vector<double>& full_slice, std::size_t n_ri,
                                    const LocalFitPairOp& fit_op) {
  if (fit_op.use_global_fit) return full_slice;
  const std::size_t m = fit_op.active_aux.size();
  std::vector<double> sub(m * n_ri, 0.0);
  for (std::size_t a = 0; a < m; ++a) {
    std::copy_n(full_slice.data() + fit_op.active_aux[a] * n_ri, n_ri, sub.data() + a * n_ri);
  }
  return sub;
}

/** Scatter `[m_fit, n_ri]` slice cotangent back into a full `[n_aux, n_ri]` accumulator. */
void scatter_aux_rows_add(const double* sub_slice, std::size_t n_ri, const LocalFitPairOp& fit_op,
                          std::vector<double>& full_acc) {
  if (fit_op.use_global_fit) {
    for (std::size_t k = 0; k < full_acc.size(); ++k) full_acc[k] += sub_slice[k];
    return;
  }
  const std::size_t m = fit_op.active_aux.size();
  for (std::size_t a = 0; a < m; ++a) {
    double* dst = full_acc.data() + fit_op.active_aux[a] * n_ri;
    const double* src = sub_slice + a * n_ri;
    for (std::size_t c = 0; c < n_ri; ++c) dst[c] += src[c];
  }
}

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
                                       const tensor::CpuLinalgPlan& plan) {
  LocalFitPairOp op{};
  op.n_aux_full = n_aux;
  double rank = 0.0;
  bool all_unit = !enable_local_fitting;
  if (!all_unit) {
    all_unit = true;
    op.active_aux.reserve(n_aux);
    op.w_act.reserve(n_aux);
    for (std::size_t p = 0; p < n_aux; ++p) {
      const double wp = w_aux[p];
      rank += wp;
      if (wp > 0.0) {
        op.active_aux.push_back(p);
        op.w_act.push_back(wp);
      }
      if (std::abs(wp - 1.0) > 1.0e-15) {
        all_unit = false;
      }
    }
  } else {
    rank = static_cast<double>(n_aux);
  }
  op.effective_rank = rank;
  op.use_global_fit = all_unit;
  if (all_unit || n_aux == 0) {
    op.active_aux.clear();
    op.w_act.clear();
    return op;
  }

  const std::size_t m = op.active_aux.size();
  if (m == 0) return op;
  std::vector<double> m_mat(m * m, 0.0);
  for (std::size_t a = 0; a < m; ++a) {
    const std::size_t pa = op.active_aux[a];
    const double wa = op.w_act[a];
    for (std::size_t b = 0; b < m; ++b) {
      m_mat[a * m + b] = wa * j_corr[pa * n_aux + op.active_aux[b]] * op.w_act[b];
    }
    m_mat[a * m + a] += fit_gamma * (1.0 - wa * wa);
  }
  const auto eig = tensor::cpu_symmetric_eigen(m_mat, m, plan);
  op.m_inv_act.assign(m * m, 0.0);
  std::vector<double> v_scaled(m * m, 0.0);
  double max_ev = 0.0;
  for (double ev : eig.values) max_ev = std::max(max_ev, ev);
  const double floor_ev = std::max(1.0e-14, 1.0e-14 * max_ev);
  for (std::size_t r = 0; r < m; ++r) {
    const double inv_ev = (eig.values[r] > floor_ev) ? (1.0 / eig.values[r]) : 0.0;
    for (std::size_t a = 0; a < m; ++a) {
      v_scaled[a * m + r] = eig.vectors[a * m + r] * inv_ev;
    }
  }
  tensor::cpu_gemm('N', 'T', m, m, m, v_scaled.data(), eig.vectors.data(), op.m_inv_act.data(), 1.0,
                   0.0, plan);
  op.k_fit_act.assign(m * m, 0.0);
  for (std::size_t a = 0; a < m; ++a) {
    for (std::size_t b = 0; b < m; ++b) {
      op.k_fit_act[a * m + b] = op.w_act[a] * op.m_inv_act[a * m + b] * op.w_act[b];
    }
  }
  return op;
}

/** Exact compressed VJP of `K_act = W_act M_act^-1 W_act` on `active_aux`. */
void pullback_local_fit_pair_op(const LocalFitPairOp& op, const std::vector<double>& j_corr,
                                std::size_t n_aux, double fit_gamma,
                                const std::vector<double>& bar_k_act,
                                std::vector<double>& bar_j_corr, std::vector<double>& bar_w_aux,
                                const tensor::CpuLinalgPlan& plan) {
  const std::size_t m = op.active_aux.size();
  if (op.use_global_fit || m == 0) return;
  std::vector<double> bar_k_sym(m * m, 0.0);
  std::vector<double> z_mat(m * m, 0.0);
  for (std::size_t a = 0; a < m; ++a) {
    for (std::size_t b = 0; b < m; ++b) {
      bar_k_sym[a * m + b] = 0.5 * (bar_k_act[a * m + b] + bar_k_act[b * m + a]);
      z_mat[a * m + b] = op.m_inv_act[a * m + b] * op.w_act[b];
    }
  }
  std::vector<double> zb(m * m, 0.0);
  std::vector<double> u_mat(m * m, 0.0);
  tensor::cpu_gemm('N', 'N', m, m, m, z_mat.data(), bar_k_sym.data(), zb.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('N', 'T', m, m, m, zb.data(), z_mat.data(), u_mat.data(), 1.0, 0.0, plan);

  for (std::size_t a = 0; a < m; ++a) {
    const std::size_t pa = op.active_aux[a];
    const double wa = op.w_act[a];
    double jwu_diag = 0.0;
    for (std::size_t b = 0; b < m; ++b) {
      const std::size_t pb = op.active_aux[b];
      const double wb = op.w_act[b];
      bar_j_corr[pa * n_aux + pb] -= wa * u_mat[a * m + b] * wb;
      jwu_diag += j_corr[pa * n_aux + pb] * wb * u_mat[b * m + a];
    }
    bar_w_aux[pa] += 2.0 * zb[a * m + a] - 2.0 * jwu_diag + 2.0 * fit_gamma * wa * u_mat[a * m + a];
  }
}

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
                                         const tensor::CpuLinalgPlan& plan) {
  LocalCabsPairOp op{};
  const std::size_t r_c = (cabs_cols != nullptr) ? cabs_cols->size() : n_cabs;
  op.r_cabs = r_c;
  bool all_unit = !enable_local_cabs || (n_cabs == 0);
  if (!all_unit) {
    all_unit = true;
    op.active_ri.reserve(n_ri_ao);
    op.w_act.reserve(n_ri_ao);
    for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
      const double wm = w_ri_ao[mu];
      if (wm > 0.0) {
        op.active_ri.push_back(mu);
        op.w_act.push_back(wm);
      }
      if (std::abs(wm - 1.0) > 1.0e-15) {
        all_unit = false;
      }
    }
  }
  op.use_global_cabs = all_unit;
  if (all_unit) {
    op.active_ri.clear();
    op.w_act.clear();
    op.effective_rank = static_cast<double>(n_cabs);
    return op;
  }

  const std::size_t d_ri = op.active_ri.size();
  if (d_ri == 0 || r_c == 0) {
    op.use_factored = true;
    op.effective_rank = 0.0;
    return op;
  }
  op.c_act.assign(d_ri * r_c, 0.0);
  op.s_c_act.assign(d_ri * r_c, 0.0);
  op.b_act.assign(d_ri * r_c, 0.0);
  double tr = 0.0;
  for (std::size_t u = 0; u < d_ri; ++u) {
    const std::size_t mu = op.active_ri[u];
    const double wm = op.w_act[u];
    const double* c_row = c_cabs.data() + mu * n_cabs;
    const double* sc_row = s_c_cabs.data() + mu * n_cabs;
    double* ca = op.c_act.data() + u * r_c;
    double* sca = op.s_c_act.data() + u * r_c;
    double* ba = op.b_act.data() + u * r_c;
    if (cabs_cols == nullptr) {
      for (std::size_t x = 0; x < r_c; ++x) {
        ca[x] = c_row[x];
        sca[x] = sc_row[x];
        ba[x] = wm * sc_row[x];
        tr += c_row[x] * ba[x];
      }
    } else {
      for (std::size_t k = 0; k < r_c; ++k) {
        const std::size_t x = (*cabs_cols)[k];
        ca[k] = c_row[x];
        sca[k] = sc_row[x];
        ba[k] = wm * sc_row[x];
        tr += c_row[x] * ba[k];
      }
    }
  }
  op.effective_rank = tr;
  op.use_factored = (2 * d_ri < r_c);
  if (!op.use_factored) {
    std::vector<double> h_mat(r_c * r_c, 0.0);
    tensor::cpu_gemm('T', 'N', r_c, r_c, d_ri, op.c_act.data(), op.b_act.data(), h_mat.data(), 1.0,
                     0.0, plan);
    op.m_cabs.assign(r_c * r_c, 0.0);
    for (std::size_t x = 0; x < r_c; ++x) {
      for (std::size_t y = 0; y < r_c; ++y) {
        op.m_cabs[x * r_c + y] = 0.5 * (h_mat[x * r_c + y] + h_mat[y * r_c + x]);
      }
    }
  }
  return op;
}

/** Exact active-RI VJP of `M_cabs = 0.5*(C_act^T B_act + B_act^T C_act)` into `bar_c_cabs`,
 * `bar_s_ri`, and `bar_w_ri_ao`. Supports optional compressed CABS column subset `cabs_cols`. */
void pullback_local_cabs_pair_op(const LocalCabsPairOp& op, const std::vector<double>& c_cabs,
                                 const std::vector<double>& s_ri, std::size_t n_ri_ao,
                                 std::size_t n_cabs, const std::vector<std::size_t>* cabs_cols,
                                 const std::vector<double>& bar_m,
                                 const std::vector<double>& bar_dc_in,
                                 const std::vector<double>& bar_db_in,
                                 std::vector<double>& bar_c_cabs, std::vector<double>& bar_s_ri,
                                 std::vector<double>& bar_w_ri_ao,
                                 const tensor::CpuLinalgPlan& plan) {
  const std::size_t d_ri = op.active_ri.size();
  const std::size_t r_c = op.r_cabs;
  if (op.use_global_cabs || n_cabs == 0 || d_ri == 0 || r_c == 0) return;
  std::vector<double> d_act(d_ri * r_c, 0.0);
  std::vector<double> b_bm(d_ri * r_c, 0.0);
  if (op.use_factored) {
    d_act = bar_dc_in;
    b_bm = bar_db_in;
  } else {
    std::vector<double> bar_m_sym(r_c * r_c, 0.0);
    for (std::size_t x = 0; x < r_c; ++x) {
      for (std::size_t y = 0; y < r_c; ++y) {
        bar_m_sym[x * r_c + y] = 0.5 * (bar_m[x * r_c + y] + bar_m[y * r_c + x]);
      }
    }
    tensor::cpu_gemm('N', 'N', d_ri, r_c, r_c, op.c_act.data(), bar_m_sym.data(), d_act.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'N', d_ri, r_c, r_c, op.b_act.data(), bar_m_sym.data(), b_bm.data(), 1.0,
                     0.0, plan);
  }
  std::vector<double> wd_act(d_ri * r_c, 0.0);
  for (std::size_t u = 0; u < d_ri; ++u) {
    const std::size_t mu = op.active_ri[u];
    const double wm = op.w_act[u];
    double acc_w = 0.0;
    const double* dr = d_act.data() + u * r_c;
    const double* scr = op.s_c_act.data() + u * r_c;
    const double* bbr = b_bm.data() + u * r_c;
    double* wdr = wd_act.data() + u * r_c;
    double* bcc = bar_c_cabs.data() + mu * n_cabs;
    if (cabs_cols == nullptr) {
      for (std::size_t x = 0; x < r_c; ++x) {
        acc_w += dr[x] * scr[x];
        wdr[x] = wm * dr[x];
        bcc[x] += bbr[x];
      }
    } else {
      for (std::size_t k = 0; k < r_c; ++k) {
        acc_w += dr[k] * scr[k];
        wdr[k] = wm * dr[k];
        bcc[(*cabs_cols)[k]] += bbr[k];
      }
    }
    bar_w_ri_ao[mu] += acc_w;
  }
  // bar_c_cabs[:, cabs_cols] += S_ri[:, active_ri] * wd_act.
  std::vector<double> s_ri_sub(n_ri_ao * d_ri, 0.0);
  for (std::size_t nu = 0; nu < n_ri_ao; ++nu) {
    const double* sr = s_ri.data() + nu * n_ri_ao;
    double* dst = s_ri_sub.data() + nu * d_ri;
    for (std::size_t u = 0; u < d_ri; ++u) dst[u] = sr[op.active_ri[u]];
  }
  if (cabs_cols == nullptr) {
    tensor::cpu_gemm('N', 'N', n_ri_ao, r_c, d_ri, s_ri_sub.data(), wd_act.data(),
                     bar_c_cabs.data(), 1.0, 1.0, plan);
    std::vector<double> ws_rows(d_ri * n_ri_ao, 0.0);
    tensor::cpu_gemm('N', 'T', d_ri, n_ri_ao, r_c, wd_act.data(), c_cabs.data(), ws_rows.data(),
                     0.5, 0.0, plan);
    for (std::size_t u = 0; u < d_ri; ++u) {
      const std::size_t mu = op.active_ri[u];
      const double* src = ws_rows.data() + u * n_ri_ao;
      double* dst_row = bar_s_ri.data() + mu * n_ri_ao;
      for (std::size_t nu = 0; nu < n_ri_ao; ++nu) {
        dst_row[nu] += src[nu];
        bar_s_ri[nu * n_ri_ao + mu] += src[nu];
      }
    }
  } else {
    std::vector<double> bcc_sub(n_ri_ao * r_c, 0.0);
    tensor::cpu_gemm('N', 'N', n_ri_ao, r_c, d_ri, s_ri_sub.data(), wd_act.data(), bcc_sub.data(),
                     1.0, 0.0, plan);
    std::vector<double> c_cabs_sub(n_ri_ao * r_c, 0.0);
    for (std::size_t nu = 0; nu < n_ri_ao; ++nu) {
      const double* cs = c_cabs.data() + nu * n_cabs;
      double* cd = c_cabs_sub.data() + nu * r_c;
      double* bd = bar_c_cabs.data() + nu * n_cabs;
      const double* bs = bcc_sub.data() + nu * r_c;
      for (std::size_t k = 0; k < r_c; ++k) {
        const std::size_t x = (*cabs_cols)[k];
        cd[k] = cs[x];
        bd[x] += bs[k];
      }
    }
    std::vector<double> ws_rows(d_ri * n_ri_ao, 0.0);
    tensor::cpu_gemm('N', 'T', d_ri, n_ri_ao, r_c, wd_act.data(), c_cabs_sub.data(), ws_rows.data(),
                     0.5, 0.0, plan);
    for (std::size_t u = 0; u < d_ri; ++u) {
      const std::size_t mu = op.active_ri[u];
      const double* src = ws_rows.data() + u * n_ri_ao;
      double* dst_row = bar_s_ri.data() + mu * n_ri_ao;
      for (std::size_t nu = 0; nu < n_ri_ao; ++nu) {
        dst_row[nu] += src[nu];
        bar_s_ri[nu * n_ri_ao + mu] += src[nu];
      }
    }
  }
}

/** Apply basis-invariant `M_cabs` to CABS columns `[n_mo_full .. n_ri-1]` of an `[m_aux, n_ri]`
 * tensor via either factored `active_ri` BLAS-3 (when `cabs_op.use_factored`) or compiler-generated
 * `pair_local_cabs_project`. */
std::vector<double> apply_cabs_projector_to_ri_slice(
    const std::vector<double>& src, std::size_t m_aux, std::size_t n_mo_full, std::size_t n_cabs,
    std::size_t n_occ_dim, std::size_t n_vir_dim, const LocalCabsPairOp& cabs_op,
    std::vector<double>& aot_arena, const tensor::CpuLinalgPlan& plan, std::size_t& work_acc) {
  std::vector<double> dst = src;
  if (cabs_op.use_global_cabs || n_cabs == 0 || m_aux == 0) return dst;
  const std::size_t n_ri = n_mo_full + n_cabs;
  if (cabs_op.use_factored) {
    const std::size_t d_ri = cabs_op.active_ri.size();
    if (d_ri == 0) {
      for (std::size_t p = 0; p < m_aux; ++p) {
        std::fill_n(dst.data() + p * n_ri + n_mo_full, n_cabs, 0.0);
      }
      return dst;
    }
    std::vector<double> x_cabs(m_aux * n_cabs, 0.0), y_cabs(m_aux * n_cabs, 0.0);
    for (std::size_t p = 0; p < m_aux; ++p) {
      std::copy_n(src.data() + p * n_ri + n_mo_full, n_cabs, x_cabs.data() + p * n_cabs);
    }
    std::vector<double> xc(m_aux * d_ri, 0.0), xb(m_aux * d_ri, 0.0);
    tensor::cpu_gemm('N', 'T', m_aux, d_ri, n_cabs, x_cabs.data(), cabs_op.c_act.data(), xc.data(),
                     1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', m_aux, d_ri, n_cabs, x_cabs.data(), cabs_op.b_act.data(), xb.data(),
                     1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', m_aux, n_cabs, d_ri, xc.data(), cabs_op.b_act.data(), y_cabs.data(),
                     0.5, 0.0, plan);
    tensor::cpu_gemm('N', 'N', m_aux, n_cabs, d_ri, xb.data(), cabs_op.c_act.data(), y_cabs.data(),
                     0.5, 1.0, plan);
    work_acc += 8 * m_aux * d_ri * n_cabs;
    for (std::size_t p = 0; p < m_aux; ++p) {
      std::copy_n(y_cabs.data() + p * n_cabs, n_cabs, dst.data() + p * n_ri + n_mo_full);
    }
    return dst;
  }
  std::vector<double> x_cabs(m_aux * n_cabs, 0.0);
  for (std::size_t p = 0; p < m_aux; ++p) {
    std::copy_n(src.data() + p * n_ri + n_mo_full, n_cabs, x_cabs.data() + p * n_cabs);
  }
  namespace lf12 = smooth_local_f12_aot;
  lf12::pair_local_cabs_project_Inputs in{};
  in.m_cabs = cabs_op.m_cabs.data();
  in.x_cabs = x_cabs.data();
  const auto out = lf12::run_pair_local_cabs_project_cpu(
      m_aux, n_ri, n_mo_full, n_cabs, n_occ_dim, n_vir_dim, in, aot_arena.data(), aot_arena.size(),
      &detail::dispatch_smooth_gemm);
  work_acc += lf12::pair_local_cabs_project_contraction_work(m_aux, n_ri, n_mo_full, n_cabs,
                                                             n_occ_dim, n_vir_dim);
  for (std::size_t p = 0; p < m_aux; ++p) {
    std::copy_n(out.y_cabs + p * n_cabs, n_cabs, dst.data() + p * n_ri + n_mo_full);
  }
  return dst;
}

/** Exact VJP of `apply_cabs_projector_to_ri_slice` on `[m_aux, n_ri]` slices. */
void pullback_cabs_projector_from_ri_slice(
    const std::vector<double>& src, const std::vector<double>& bar_dst, std::size_t m_aux,
    std::size_t n_mo_full, std::size_t n_cabs, std::size_t n_occ_dim, std::size_t n_vir_dim,
    const LocalCabsPairOp& cabs_op, std::vector<double>& bar_src, std::vector<double>& bar_m_cabs,
    std::vector<double>& bar_dc, std::vector<double>& bar_db, std::vector<double>& aot_arena,
    const tensor::CpuLinalgPlan& plan, std::size_t& work_acc) {
  const std::size_t n_ri = n_mo_full + n_cabs;
  if (cabs_op.use_global_cabs || n_cabs == 0 || m_aux == 0) {
    for (std::size_t k = 0; k < bar_dst.size(); ++k) bar_src[k] += bar_dst[k];
    return;
  }
  std::vector<double> x_cabs(m_aux * n_cabs, 0.0);
  std::vector<double> bar_y_cabs(m_aux * n_cabs, 0.0);
  for (std::size_t p = 0; p < m_aux; ++p) {
    for (std::size_t q = 0; q < n_mo_full; ++q) {
      bar_src[p * n_ri + q] += bar_dst[p * n_ri + q];
    }
    std::copy_n(src.data() + p * n_ri + n_mo_full, n_cabs, x_cabs.data() + p * n_cabs);
    std::copy_n(bar_dst.data() + p * n_ri + n_mo_full, n_cabs, bar_y_cabs.data() + p * n_cabs);
  }
  if (cabs_op.use_factored) {
    const std::size_t d_ri = cabs_op.active_ri.size();
    if (d_ri == 0) return;
    std::vector<double> xc(m_aux * d_ri, 0.0), xb(m_aux * d_ri, 0.0);
    std::vector<double> yc(m_aux * d_ri, 0.0), yb(m_aux * d_ri, 0.0);
    tensor::cpu_gemm('N', 'T', m_aux, d_ri, n_cabs, x_cabs.data(), cabs_op.c_act.data(), xc.data(),
                     1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', m_aux, d_ri, n_cabs, x_cabs.data(), cabs_op.b_act.data(), xb.data(),
                     1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', m_aux, d_ri, n_cabs, bar_y_cabs.data(), cabs_op.c_act.data(),
                     yc.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', m_aux, d_ri, n_cabs, bar_y_cabs.data(), cabs_op.b_act.data(),
                     yb.data(), 1.0, 0.0, plan);
    // bar_x_cabs = bar_y_cabs * M_cabs = 0.5 * (yc * B_act + yb * C_act).
    std::vector<double> bar_x_cabs(m_aux * n_cabs, 0.0);
    tensor::cpu_gemm('N', 'N', m_aux, n_cabs, d_ri, yc.data(), cabs_op.b_act.data(),
                     bar_x_cabs.data(), 0.5, 0.0, plan);
    tensor::cpu_gemm('N', 'N', m_aux, n_cabs, d_ri, yb.data(), cabs_op.c_act.data(),
                     bar_x_cabs.data(), 0.5, 1.0, plan);
    for (std::size_t p = 0; p < m_aux; ++p) {
      for (std::size_t x = 0; x < n_cabs; ++x) {
        bar_src[p * n_ri + n_mo_full + x] += bar_x_cabs[p * n_cabs + x];
      }
    }
    // bar_dc += C_act * bar_m_sym = 0.5 * (xc^T * bar_y_cabs + yc^T * x_cabs).
    // bar_db += B_act * bar_m_sym = 0.5 * (xb^T * bar_y_cabs + yb^T * x_cabs).
    tensor::cpu_gemm('T', 'N', d_ri, n_cabs, m_aux, xc.data(), bar_y_cabs.data(), bar_dc.data(),
                     0.5, 1.0, plan);
    tensor::cpu_gemm('T', 'N', d_ri, n_cabs, m_aux, yc.data(), x_cabs.data(), bar_dc.data(), 0.5,
                     1.0, plan);
    tensor::cpu_gemm('T', 'N', d_ri, n_cabs, m_aux, xb.data(), bar_y_cabs.data(), bar_db.data(),
                     0.5, 1.0, plan);
    tensor::cpu_gemm('T', 'N', d_ri, n_cabs, m_aux, yb.data(), x_cabs.data(), bar_db.data(), 0.5,
                     1.0, plan);
    work_acc += 20 * m_aux * d_ri * n_cabs;
    return;
  }
  namespace lf12 = smooth_local_f12_aot;
  lf12::pair_local_cabs_project_vjp_Inputs in{};
  in.bar_y_cabs = bar_y_cabs.data();
  in.m_cabs = cabs_op.m_cabs.data();
  in.x_cabs = x_cabs.data();
  const auto out = lf12::run_pair_local_cabs_project_vjp_cpu(
      m_aux, n_ri, n_mo_full, n_cabs, n_occ_dim, n_vir_dim, in, aot_arena.data(), aot_arena.size(),
      &detail::dispatch_smooth_gemm);
  work_acc += lf12::pair_local_cabs_project_vjp_contraction_work(m_aux, n_ri, n_mo_full, n_cabs,
                                                                 n_occ_dim, n_vir_dim);
  for (std::size_t p = 0; p < m_aux; ++p) {
    for (std::size_t x = 0; x < n_cabs; ++x) {
      bar_src[p * n_ri + n_mo_full + x] += out.bar_x_cabs[p * n_cabs + x];
    }
  }
  for (std::size_t k = 0; k < n_cabs * n_cabs; ++k) {
    bar_m_cabs[k] += out.bar_m_cabs[k];
  }
}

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

/** Build active-auxiliary (and optional O(1)-rank smooth RI projector) compressed pair-local
 * fitted + projected blocks via compiler AOT. */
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
    const f12_proj_detail::RiAoBasisCache* basis_cache = nullptr) {
  const std::size_t m_aux = fit_op.m_aux();
  const std::size_t n_ri_full = n_mo_full + n_cabs;
  const bool comp = (ri_proj != nullptr && ri_proj->active);
  const std::size_t r_obs = comp ? ri_proj->r_obs() : n_mo_full;
  const std::size_t r_cabs = comp ? ri_proj->r_cabs() : n_cabs;
  const std::size_t r_ri = comp ? ri_proj->r_ri() : n_ri_full;
  const std::size_t c_dim = std::max<std::size_t>(1, r_cabs);
  PairProjectedBlocks blk{};
  blk.m_aux = m_aux;
  blk.r_obs = r_obs;
  blk.r_cabs = r_cabs;
  blk.r_ri = r_ri;
  blk.has_f12_blocks = enable_f12 && need_f12_blocks && (r_cabs > 0);
  if (m_aux == 0 || r_ri == 0) return blk;
  namespace lf12 = smooth_local_f12_aot;

  if (comp) {
    // O(1)-rank exact smooth RI projector M_ri = diag(M_occ, M_vir, M_cabs) = Q_ri diag(lam)
    // Q_ri^T: K_fit_act acts on rows and M_ri acts on columns, so they commute: project columns
    // first to [m_aux, r_ri], then apply K_fit_act via compiler AOT in O(m_aux^2 * r_ri)!
    const bool use_fast_slice = (slice_cache != nullptr && slice_cache->active &&
                                 basis_cache != nullptr && basis_cache->active);
    auto proj_raw = [&](std::size_t orb_act, std::size_t fam,
                        const std::vector<double>& full_slice) -> std::vector<double> {
      if (use_fast_slice) {
        return f12_proj_detail::project_slice_right_ri_fast(
            orb_act, fam, full_slice, fit_op.active_aux, fit_op.use_global_fit, *ri_proj,
            *slice_cache, *basis_cache, plan, work_acc);
      }
      const auto sub = gather_aux_rows(full_slice, n_ri_full, fit_op);
      return f12_proj_detail::project_slice_right_ri(sub, m_aux, *ri_proj, plan, work_acc);
    };
    auto apply_fit_red = [&](std::size_t orb_act, std::size_t occ_idx,
                             const std::vector<double>& raw_coul_red) -> std::vector<double> {
      if (fit_op.use_global_fit) {
        if (use_fast_slice) {
          return f12_proj_detail::project_slice_right_ri_fast(
              orb_act, 0, fit_rot[occ_idx], fit_op.active_aux, true, *ri_proj, *slice_cache,
              *basis_cache, plan, work_acc);
        }
        return f12_proj_detail::project_slice_right_ri(fit_rot[occ_idx], m_aux, *ri_proj, plan,
                                                       work_acc);
      }
      lf12::pair_local_f12_fit_apply_Inputs in{};
      in.k_fit = fit_op.k_fit_act.data();
      in.raw_coul = raw_coul_red.data();
      const auto out = lf12::run_pair_local_f12_fit_apply_cpu(
          m_aux, r_ri, r_obs, c_dim, n_occ_dim, n_vir_dim, in, aot_arena.data(), aot_arena.size(),
          &detail::dispatch_smooth_gemm);
      work_acc += lf12::pair_local_f12_fit_apply_contraction_work(m_aux, r_ri, r_obs, c_dim,
                                                                  n_occ_dim, n_vir_dim);
      return std::vector<double>(out.fit_loc, out.fit_loc + m_aux * r_ri);
    };
    blk.raw_coul_i = proj_raw(i_act, 1, raw_coul_rot[i_full]);
    blk.fit_i = apply_fit_red(i_act, i_full, blk.raw_coul_i);
    if (!blk.has_f12_blocks) {
      if (!diagonal) blk.raw_coul_j = proj_raw(j_act, 1, raw_coul_rot[j_full]);
      return blk;
    }
    blk.raw_f12_i = proj_raw(i_act, 2, raw_f12_rot[i_full]);
    blk.raw_f12_sq_i = proj_raw(i_act, 3, raw_f12_sq_rot[i_full]);
    blk.raw_f12_over_i = proj_raw(i_act, 4, raw_f12_over_rot[i_full]);
    blk.raw_comm_i = proj_raw(i_act, 5, raw_comm_rot[i_full]);
    if (!diagonal) {
      blk.raw_coul_j = proj_raw(j_act, 1, raw_coul_rot[j_full]);
      blk.fit_j = apply_fit_red(j_act, j_full, blk.raw_coul_j);
      blk.raw_f12_j = proj_raw(j_act, 2, raw_f12_rot[j_full]);
      blk.raw_f12_sq_j = proj_raw(j_act, 3, raw_f12_sq_rot[j_full]);
      blk.raw_f12_over_j = proj_raw(j_act, 4, raw_f12_over_rot[j_full]);
      blk.raw_comm_j = proj_raw(j_act, 5, raw_comm_rot[j_full]);
    }
    return blk;
  }

  auto apply_fit = [&](std::size_t occ_idx) -> std::vector<double> {
    if (fit_op.use_global_fit) {
      return fit_rot[occ_idx];
    }
    const std::vector<double> raw_sub = gather_aux_rows(raw_coul_rot[occ_idx], n_ri_full, fit_op);
    lf12::pair_local_f12_fit_apply_Inputs in{};
    in.k_fit = fit_op.k_fit_act.data();
    in.raw_coul = raw_sub.data();
    const auto out = lf12::run_pair_local_f12_fit_apply_cpu(
        m_aux, n_ri_full, n_mo_full, c_dim, n_occ_dim, n_vir_dim, in, aot_arena.data(),
        aot_arena.size(), &detail::dispatch_smooth_gemm);
    work_acc += lf12::pair_local_f12_fit_apply_contraction_work(m_aux, n_ri_full, n_mo_full, c_dim,
                                                                n_occ_dim, n_vir_dim);
    return std::vector<double>(out.fit_loc, out.fit_loc + m_aux * n_ri_full);
  };
  blk.fit_loc_i = apply_fit(i_full);
  if (!blk.has_f12_blocks) {
    blk.fit_i = blk.fit_loc_i;
    blk.raw_coul_i = gather_aux_rows(raw_coul_rot[i_full], n_ri_full, fit_op);
    if (!diagonal) {
      blk.raw_coul_j = gather_aux_rows(raw_coul_rot[j_full], n_ri_full, fit_op);
    }
    return blk;
  }
  blk.fit_i = apply_cabs_projector_to_ri_slice(blk.fit_loc_i, m_aux, n_mo_full, n_cabs, n_occ_dim,
                                               n_vir_dim, cabs_op, aot_arena, plan, work_acc);
  blk.raw_coul_i = apply_cabs_projector_to_ri_slice(
      gather_aux_rows(raw_coul_rot[i_full], n_ri_full, fit_op), m_aux, n_mo_full, n_cabs, n_occ_dim,
      n_vir_dim, cabs_op, aot_arena, plan, work_acc);
  blk.raw_f12_i = apply_cabs_projector_to_ri_slice(
      gather_aux_rows(raw_f12_rot[i_full], n_ri_full, fit_op), m_aux, n_mo_full, n_cabs, n_occ_dim,
      n_vir_dim, cabs_op, aot_arena, plan, work_acc);
  blk.raw_f12_sq_i = apply_cabs_projector_to_ri_slice(
      gather_aux_rows(raw_f12_sq_rot[i_full], n_ri_full, fit_op), m_aux, n_mo_full, n_cabs,
      n_occ_dim, n_vir_dim, cabs_op, aot_arena, plan, work_acc);
  blk.raw_f12_over_i = apply_cabs_projector_to_ri_slice(
      gather_aux_rows(raw_f12_over_rot[i_full], n_ri_full, fit_op), m_aux, n_mo_full, n_cabs,
      n_occ_dim, n_vir_dim, cabs_op, aot_arena, plan, work_acc);
  blk.raw_comm_i = apply_cabs_projector_to_ri_slice(
      gather_aux_rows(raw_comm_rot[i_full], n_ri_full, fit_op), m_aux, n_mo_full, n_cabs, n_occ_dim,
      n_vir_dim, cabs_op, aot_arena, plan, work_acc);
  if (!diagonal) {
    blk.fit_loc_j = apply_fit(j_full);
    blk.fit_j = apply_cabs_projector_to_ri_slice(blk.fit_loc_j, m_aux, n_mo_full, n_cabs, n_occ_dim,
                                                 n_vir_dim, cabs_op, aot_arena, plan, work_acc);
    blk.raw_coul_j = apply_cabs_projector_to_ri_slice(
        gather_aux_rows(raw_coul_rot[j_full], n_ri_full, fit_op), m_aux, n_mo_full, n_cabs,
        n_occ_dim, n_vir_dim, cabs_op, aot_arena, plan, work_acc);
    blk.raw_f12_j = apply_cabs_projector_to_ri_slice(
        gather_aux_rows(raw_f12_rot[j_full], n_ri_full, fit_op), m_aux, n_mo_full, n_cabs,
        n_occ_dim, n_vir_dim, cabs_op, aot_arena, plan, work_acc);
    blk.raw_f12_sq_j = apply_cabs_projector_to_ri_slice(
        gather_aux_rows(raw_f12_sq_rot[j_full], n_ri_full, fit_op), m_aux, n_mo_full, n_cabs,
        n_occ_dim, n_vir_dim, cabs_op, aot_arena, plan, work_acc);
    blk.raw_f12_over_j = apply_cabs_projector_to_ri_slice(
        gather_aux_rows(raw_f12_over_rot[j_full], n_ri_full, fit_op), m_aux, n_mo_full, n_cabs,
        n_occ_dim, n_vir_dim, cabs_op, aot_arena, plan, work_acc);
    blk.raw_comm_j = apply_cabs_projector_to_ri_slice(
        gather_aux_rows(raw_comm_rot[j_full], n_ri_full, fit_op), m_aux, n_mo_full, n_cabs,
        n_occ_dim, n_vir_dim, cabs_op, aot_arena, plan, work_acc);
  }
  return blk;
}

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

/** Commit a pair's smooth RI projector adjoints `SmoothRiPairAdj` into
 * `acc.bar_u_{occ,vir,cabs}_ri` and `acc.bar_d_ri_atom`. */
void commit_ri_pair_adj(std::size_t i_act, std::size_t j_act, bool diagonal, std::size_t n_obs_ao,
                        std::size_t n_ri_ao, std::size_t n_atoms, double cabs_lo, double cabs_hi,
                        const std::vector<double>& d_ri_atom,
                        const std::vector<std::size_t>& obs_ao_atoms,
                        const std::vector<std::size_t>& ri_ao_atoms,
                        const SmoothRiPairProj& ri_proj, SmoothRiPairAdj& adj,
                        RotatedCotangentAccum& acc) {
  std::vector<double> bar_w_obs(n_obs_ao, 0.0);
  std::vector<double> bar_w_ri(n_ri_ao, 0.0);
  f12_proj_detail::finalize_smooth_projector_adj(ri_proj.occ, adj.u_bar_occ, adj.bar_w_occ,
                                                 acc.bar_u_occ_ri, bar_w_obs);
  f12_proj_detail::finalize_smooth_projector_adj(ri_proj.vir, adj.u_bar_vir, adj.bar_w_vir,
                                                 acc.bar_u_vir_ri, bar_w_obs);
  f12_proj_detail::finalize_smooth_projector_adj(ri_proj.cabs, adj.u_bar_cabs, adj.bar_w_cabs,
                                                 acc.bar_u_cabs_ri, bar_w_ri);
  std::vector<double> bar_w_atom(n_atoms, 0.0);
  const auto& obs_act =
      !ri_proj.occ.active_ao.empty() ? ri_proj.occ.active_ao : ri_proj.vir.active_ao;
  for (std::size_t mu : obs_act) bar_w_atom[obs_ao_atoms[mu]] += bar_w_obs[mu];
  for (std::size_t mu : ri_proj.cabs.active_ao) bar_w_atom[ri_ao_atoms[mu]] += bar_w_ri[mu];
  for (std::size_t a = 0; a < n_atoms; ++a) {
    const double bwa = bar_w_atom[a];
    if (bwa == 0.0) continue;
    const double wi = quintic_smoothstep(d_ri_atom[i_act * n_atoms + a], cabs_lo, cabs_hi);
    const double dwi = quintic_smoothstep_deriv(d_ri_atom[i_act * n_atoms + a], cabs_lo, cabs_hi);
    if (diagonal) {
      acc.bar_d_ri_atom[i_act * n_atoms + a] += bwa * 2.0 * (1.0 - wi) * dwi;
    } else {
      const double wj = quintic_smoothstep(d_ri_atom[j_act * n_atoms + a], cabs_lo, cabs_hi);
      const double dwj = quintic_smoothstep_deriv(d_ri_atom[j_act * n_atoms + a], cabs_lo, cabs_hi);
      acc.bar_d_ri_atom[i_act * n_atoms + a] += bwa * (1.0 - wj) * dwi;
      acc.bar_d_ri_atom[j_act * n_atoms + a] += bwa * (1.0 - wi) * dwj;
    }
  }
}

/** Pull back active-auxiliary (and optional O(1)-rank smooth RI projector) compressed pair-local
 * slice cotangents through `M_ri`/`M_cabs` and `K_act` into `RotatedCotangentAccum`. */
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
    f12_proj_detail::RiSliceAoAdj* slice_adj = nullptr) {
  const std::size_t m_aux = fit_op.m_aux();
  if (m_aux == 0 || blk.r_ri == 0) return;
  const std::size_t n_ri_full = n_mo_full + n_cabs;
  const bool comp = (ri_proj != nullptr && ri_proj->active);
  const std::size_t r_obs = blk.r_obs;
  const std::size_t r_cabs = blk.r_cabs;
  const std::size_t r_ri = blk.r_ri;
  const std::size_t c_dim = std::max<std::size_t>(1, r_cabs);

  if (comp) {
    namespace lf12 = smooth_local_f12_aot;
    std::vector<double> bar_rc_i_tot =
        bar_raw_coul_i.empty() ? std::vector<double>(m_aux * r_ri, 0.0) : bar_raw_coul_i;
    std::vector<double> bar_rc_j_tot =
        diagonal
            ? std::vector<double>{}
            : (bar_raw_coul_j.empty() ? std::vector<double>(m_aux * r_ri, 0.0) : bar_raw_coul_j);
    const bool use_fast_slice =
        (slice_cache != nullptr && slice_cache->active && basis_cache != nullptr &&
         basis_cache->active && slice_adj != nullptr && slice_adj->active);
    auto pull_proj_slice = [&](std::size_t orb_act, std::size_t fam,
                               const std::vector<double>& raw_full,
                               const std::vector<double>& bar_red, std::vector<double>& acc_full) {
      if (bar_red.empty()) return;
      if (!std::any_of(bar_red.begin(), bar_red.end(), [](double v) { return v != 0.0; })) return;
      if (use_fast_slice) {
        f12_proj_detail::pullback_slice_right_ri_fast(
            orb_act, fam, raw_full, bar_red, fit_op.active_aux, fit_op.use_global_fit, *ri_proj,
            *slice_cache, *basis_cache, acc_full, *ri_adj, *slice_adj, plan, work_acc);
        return;
      }
      const auto src_sub = gather_aux_rows(raw_full, n_ri_full, fit_op);
      std::vector<double> bar_x_sub(m_aux * n_ri_full, 0.0);
      f12_proj_detail::pullback_slice_right_ri(src_sub, bar_red, m_aux, *ri_proj, bar_x_sub,
                                               *ri_adj, plan, work_acc);
      if (acc_full.empty()) acc_full.assign(n_aux * n_ri_full, 0.0);
      scatter_aux_rows_add(bar_x_sub.data(), n_ri_full, fit_op, acc_full);
    };
    // 1. Pull back fit_i = K_fit_act * raw_coul_i_red (or fit_rot[i] * M_ri when global fit).
    if (fit_op.use_global_fit) {
      pull_proj_slice(i_act, 0, fit_rot[i_full], bar_fit_i, acc.bar_fit_rot[i_full]);
      if (!diagonal) pull_proj_slice(j_act, 0, fit_rot[j_full], bar_fit_j, acc.bar_fit_rot[j_full]);
    } else {
      std::vector<double> bar_k_act(m_aux * m_aux, 0.0);
      bool touched_fit = false;
      auto vjp_fit_red = [&](const std::vector<double>& raw_red, const std::vector<double>& b_fl,
                             std::vector<double>& b_rc_tot) {
        if (b_fl.empty()) return;
        if (!std::any_of(b_fl.begin(), b_fl.end(), [](double v) { return v != 0.0; })) return;
        touched_fit = true;
        lf12::pair_local_f12_fit_apply_vjp_Inputs in{};
        in.bar_fit_loc = b_fl.data();
        in.k_fit = fit_op.k_fit_act.data();
        in.raw_coul = raw_red.data();
        const auto out = lf12::run_pair_local_f12_fit_apply_vjp_cpu(
            m_aux, r_ri, r_obs, c_dim, n_occ_dim, n_vir_dim, in, aot_arena.data(), aot_arena.size(),
            &detail::dispatch_smooth_gemm);
        work_acc += lf12::pair_local_f12_fit_apply_vjp_contraction_work(m_aux, r_ri, r_obs, c_dim,
                                                                        n_occ_dim, n_vir_dim);
        for (std::size_t k = 0; k < m_aux * m_aux; ++k) bar_k_act[k] += out.bar_k_fit[k];
        for (std::size_t k = 0; k < m_aux * r_ri; ++k) b_rc_tot[k] += out.bar_raw_coul[k];
      };
      vjp_fit_red(blk.raw_coul_i, bar_fit_i, bar_rc_i_tot);
      if (!diagonal) vjp_fit_red(blk.raw_coul_j, bar_fit_j, bar_rc_j_tot);
      if (touched_fit) {
        std::vector<double> bar_w_aux(n_aux, 0.0);
        pullback_local_fit_pair_op(fit_op, j_corr, n_aux, fit_gamma, bar_k_act,
                                   acc.bar_metric_corr_extra, bar_w_aux, plan);
        std::vector<double> bar_w_atom(n_atoms, 0.0);
        for (std::size_t p : fit_op.active_aux) bar_w_atom[aux_atoms[p]] += bar_w_aux[p];
        for (std::size_t a = 0; a < n_atoms; ++a) {
          const double bwa = bar_w_atom[a];
          if (bwa == 0.0) continue;
          const double wi = quintic_smoothstep(d_ri_atom[i_act * n_atoms + a], fit_lo, fit_hi);
          const double dwi =
              quintic_smoothstep_deriv(d_ri_atom[i_act * n_atoms + a], fit_lo, fit_hi);
          if (diagonal) {
            acc.bar_d_ri_atom[i_act * n_atoms + a] += bwa * 2.0 * (1.0 - wi) * dwi;
          } else {
            const double wj = quintic_smoothstep(d_ri_atom[j_act * n_atoms + a], fit_lo, fit_hi);
            const double dwj =
                quintic_smoothstep_deriv(d_ri_atom[j_act * n_atoms + a], fit_lo, fit_hi);
            acc.bar_d_ri_atom[i_act * n_atoms + a] += bwa * (1.0 - wj) * dwi;
            acc.bar_d_ri_atom[j_act * n_atoms + a] += bwa * (1.0 - wi) * dwj;
          }
        }
      }
    }
    // 2. Pull back all raw_* projected slices through M_ri = diag(M_occ, M_vir, M_cabs).
    pull_proj_slice(i_act, 1, raw_coul_rot[i_full], bar_rc_i_tot, acc.bar_raw_coul_rot[i_full]);
    if (blk.has_f12_blocks) {
      pull_proj_slice(i_act, 2, raw_f12_rot[i_full], bar_raw_f12_i, acc.bar_raw_f12_rot[i_full]);
      pull_proj_slice(i_act, 3, raw_f12_sq_rot[i_full], bar_raw_f12_sq_i,
                      acc.bar_raw_f12_sq[i_full]);
      pull_proj_slice(i_act, 4, raw_f12_over_rot[i_full], bar_raw_f12_over_i,
                      acc.bar_raw_f12_ovr[i_full]);
      pull_proj_slice(i_act, 5, raw_comm_rot[i_full], bar_raw_comm_i, acc.bar_raw_comm[i_full]);
    }
    if (!diagonal) {
      pull_proj_slice(j_act, 1, raw_coul_rot[j_full], bar_rc_j_tot, acc.bar_raw_coul_rot[j_full]);
      if (blk.has_f12_blocks) {
        pull_proj_slice(j_act, 2, raw_f12_rot[j_full], bar_raw_f12_j, acc.bar_raw_f12_rot[j_full]);
        pull_proj_slice(j_act, 3, raw_f12_sq_rot[j_full], bar_raw_f12_sq_j,
                        acc.bar_raw_f12_sq[j_full]);
        pull_proj_slice(j_act, 4, raw_f12_over_rot[j_full], bar_raw_f12_over_j,
                        acc.bar_raw_f12_ovr[j_full]);
        pull_proj_slice(j_act, 5, raw_comm_rot[j_full], bar_raw_comm_j, acc.bar_raw_comm[j_full]);
      }
    }
    return;
  }

  const bool do_cabs = blk.has_f12_blocks && !cabs_op.use_global_cabs && (n_cabs > 0);
  const std::size_t d_ri = cabs_op.active_ri.size();
  std::vector<double> bar_m_cabs((do_cabs && !cabs_op.use_factored) ? (n_cabs * n_cabs) : 0, 0.0);
  std::vector<double> bar_dc((do_cabs && cabs_op.use_factored) ? (d_ri * n_cabs) : 0, 0.0);
  std::vector<double> bar_db((do_cabs && cabs_op.use_factored) ? (d_ri * n_cabs) : 0, 0.0);
  std::vector<double> bar_fit_loc_i(m_aux * n_ri_full, 0.0);
  std::vector<double> bar_fit_loc_j((!diagonal && !bar_fit_j.empty()) ? (m_aux * n_ri_full) : 0,
                                    0.0);

  auto pull_raw_slice = [&](const std::vector<double>& raw_full, const std::vector<double>& bar_sub,
                            std::vector<double>& acc_full) {
    if (bar_sub.empty()) return;
    if (!do_cabs) {
      if (acc_full.empty()) acc_full.assign(n_aux * n_ri_full, 0.0);
      scatter_aux_rows_add(bar_sub.data(), n_ri_full, fit_op, acc_full);
      return;
    }
    const std::vector<double> src_sub = gather_aux_rows(raw_full, n_ri_full, fit_op);
    std::vector<double> bar_src_sub(m_aux * n_ri_full, 0.0);
    pullback_cabs_projector_from_ri_slice(src_sub, bar_sub, m_aux, n_mo_full, n_cabs, n_occ_dim,
                                          n_vir_dim, cabs_op, bar_src_sub, bar_m_cabs, bar_dc,
                                          bar_db, aot_arena, plan, work_acc);
    if (acc_full.empty()) acc_full.assign(n_aux * n_ri_full, 0.0);
    scatter_aux_rows_add(bar_src_sub.data(), n_ri_full, fit_op, acc_full);
  };

  if (!bar_fit_i.empty()) {
    if (!do_cabs) {
      for (std::size_t k = 0; k < m_aux * n_ri_full; ++k) bar_fit_loc_i[k] += bar_fit_i[k];
    } else {
      pullback_cabs_projector_from_ri_slice(blk.fit_loc_i, bar_fit_i, m_aux, n_mo_full, n_cabs,
                                            n_occ_dim, n_vir_dim, cabs_op, bar_fit_loc_i,
                                            bar_m_cabs, bar_dc, bar_db, aot_arena, plan, work_acc);
    }
  }
  pull_raw_slice(raw_coul_rot[i_full], bar_raw_coul_i, acc.bar_raw_coul_rot[i_full]);
  if (blk.has_f12_blocks) {
    pull_raw_slice(raw_f12_rot[i_full], bar_raw_f12_i, acc.bar_raw_f12_rot[i_full]);
    pull_raw_slice(raw_f12_sq_rot[i_full], bar_raw_f12_sq_i, acc.bar_raw_f12_sq[i_full]);
    pull_raw_slice(raw_f12_over_rot[i_full], bar_raw_f12_over_i, acc.bar_raw_f12_ovr[i_full]);
    pull_raw_slice(raw_comm_rot[i_full], bar_raw_comm_i, acc.bar_raw_comm[i_full]);
  }
  if (!diagonal) {
    if (!bar_fit_j.empty()) {
      if (!do_cabs) {
        for (std::size_t k = 0; k < m_aux * n_ri_full; ++k) bar_fit_loc_j[k] += bar_fit_j[k];
      } else {
        pullback_cabs_projector_from_ri_slice(
            blk.fit_loc_j, bar_fit_j, m_aux, n_mo_full, n_cabs, n_occ_dim, n_vir_dim, cabs_op,
            bar_fit_loc_j, bar_m_cabs, bar_dc, bar_db, aot_arena, plan, work_acc);
      }
    }
    pull_raw_slice(raw_coul_rot[j_full], bar_raw_coul_j, acc.bar_raw_coul_rot[j_full]);
    if (blk.has_f12_blocks) {
      pull_raw_slice(raw_f12_rot[j_full], bar_raw_f12_j, acc.bar_raw_f12_rot[j_full]);
      pull_raw_slice(raw_f12_sq_rot[j_full], bar_raw_f12_sq_j, acc.bar_raw_f12_sq[j_full]);
      pull_raw_slice(raw_f12_over_rot[j_full], bar_raw_f12_over_j, acc.bar_raw_f12_ovr[j_full]);
      pull_raw_slice(raw_comm_rot[j_full], bar_raw_comm_j, acc.bar_raw_comm[j_full]);
    }
  }

  // Pull back CABS projector M_cabs -> bar_c_cabs, bar_s_ri, and bar_d_atom.
  if (do_cabs) {
    std::vector<double> bar_w_ri(n_ri_ao, 0.0);
    pullback_local_cabs_pair_op(cabs_op, c_cabs, s_ri, n_ri_ao, n_cabs, nullptr, bar_m_cabs, bar_dc,
                                bar_db, acc.bar_c_cabs, acc.bar_s_ri, bar_w_ri, plan);
    std::vector<double> bar_w_atom(n_atoms, 0.0);
    for (std::size_t mu : cabs_op.active_ri) {
      bar_w_atom[ri_ao_atoms[mu]] += bar_w_ri[mu];
    }
    for (std::size_t a = 0; a < n_atoms; ++a) {
      const double bwa = bar_w_atom[a];
      if (bwa == 0.0) continue;
      const double wi = quintic_smoothstep(d_ri_atom[i_act * n_atoms + a], cabs_lo, cabs_hi);
      const double dwi = quintic_smoothstep_deriv(d_ri_atom[i_act * n_atoms + a], cabs_lo, cabs_hi);
      if (diagonal) {
        acc.bar_d_ri_atom[i_act * n_atoms + a] += bwa * 2.0 * (1.0 - wi) * dwi;
      } else {
        const double wj = quintic_smoothstep(d_ri_atom[j_act * n_atoms + a], cabs_lo, cabs_hi);
        const double dwj =
            quintic_smoothstep_deriv(d_ri_atom[j_act * n_atoms + a], cabs_lo, cabs_hi);
        acc.bar_d_ri_atom[i_act * n_atoms + a] += bwa * (1.0 - wj) * dwi;
        acc.bar_d_ri_atom[j_act * n_atoms + a] += bwa * (1.0 - wi) * dwj;
      }
    }
  }

  // Pull back fit_loc_{i,j} through compressed K_act (or directly into bar_fit_rot when global).
  if (fit_op.use_global_fit) {
    if (!bar_fit_loc_i.empty()) {
      if (acc.bar_fit_rot[i_full].empty()) acc.bar_fit_rot[i_full].assign(n_aux * n_ri_full, 0.0);
      for (std::size_t k = 0; k < n_aux * n_ri_full; ++k) {
        acc.bar_fit_rot[i_full][k] += bar_fit_loc_i[k];
      }
    }
    if (!diagonal && !bar_fit_loc_j.empty()) {
      if (acc.bar_fit_rot[j_full].empty()) acc.bar_fit_rot[j_full].assign(n_aux * n_ri_full, 0.0);
      for (std::size_t k = 0; k < n_aux * n_ri_full; ++k) {
        acc.bar_fit_rot[j_full][k] += bar_fit_loc_j[k];
      }
    }
  } else {
    namespace lf12 = smooth_local_f12_aot;
    std::vector<double> bar_k_act(m_aux * m_aux, 0.0);
    bool touched_fit = false;
    auto vjp_fit = [&](std::size_t occ_idx, const std::vector<double>& bar_fl) {
      if (bar_fl.empty()) return;
      bool any_nz = std::any_of(bar_fl.begin(), bar_fl.end(), [](double v) { return v != 0.0; });
      if (!any_nz) return;
      touched_fit = true;
      const std::vector<double> raw_sub = gather_aux_rows(raw_coul_rot[occ_idx], n_ri_full, fit_op);
      lf12::pair_local_f12_fit_apply_vjp_Inputs in{};
      in.bar_fit_loc = bar_fl.data();
      in.k_fit = fit_op.k_fit_act.data();
      in.raw_coul = raw_sub.data();
      const auto out = lf12::run_pair_local_f12_fit_apply_vjp_cpu(
          m_aux, n_ri_full, n_mo_full, c_dim, n_occ_dim, n_vir_dim, in, aot_arena.data(),
          aot_arena.size(), &detail::dispatch_smooth_gemm);
      work_acc += lf12::pair_local_f12_fit_apply_vjp_contraction_work(m_aux, n_ri_full, n_mo_full,
                                                                      c_dim, n_occ_dim, n_vir_dim);
      for (std::size_t k = 0; k < m_aux * m_aux; ++k) bar_k_act[k] += out.bar_k_fit[k];
      if (acc.bar_raw_coul_rot[occ_idx].empty()) {
        acc.bar_raw_coul_rot[occ_idx].assign(n_aux * n_ri_full, 0.0);
      }
      scatter_aux_rows_add(out.bar_raw_coul, n_ri_full, fit_op, acc.bar_raw_coul_rot[occ_idx]);
    };
    vjp_fit(i_full, bar_fit_loc_i);
    if (!diagonal) vjp_fit(j_full, bar_fit_loc_j);
    if (!touched_fit) return;

    std::vector<double> bar_w_aux(n_aux, 0.0);
    pullback_local_fit_pair_op(fit_op, j_corr, n_aux, fit_gamma, bar_k_act,
                               acc.bar_metric_corr_extra, bar_w_aux, plan);
    std::vector<double> bar_w_atom(n_atoms, 0.0);
    for (std::size_t p : fit_op.active_aux) {
      bar_w_atom[aux_atoms[p]] += bar_w_aux[p];
    }
    for (std::size_t a = 0; a < n_atoms; ++a) {
      const double bwa = bar_w_atom[a];
      if (bwa == 0.0) continue;
      const double wi = quintic_smoothstep(d_ri_atom[i_act * n_atoms + a], fit_lo, fit_hi);
      const double dwi = quintic_smoothstep_deriv(d_ri_atom[i_act * n_atoms + a], fit_lo, fit_hi);
      if (diagonal) {
        acc.bar_d_ri_atom[i_act * n_atoms + a] += bwa * 2.0 * (1.0 - wi) * dwi;
      } else {
        const double wj = quintic_smoothstep(d_ri_atom[j_act * n_atoms + a], fit_lo, fit_hi);
        const double dwj = quintic_smoothstep_deriv(d_ri_atom[j_act * n_atoms + a], fit_lo, fit_hi);
        acc.bar_d_ri_atom[i_act * n_atoms + a] += bwa * (1.0 - wj) * dwi;
        acc.bar_d_ri_atom[j_act * n_atoms + a] += bwa * (1.0 - wi) * dwj;
      }
    }
  }
}

/** Un-rotate `RotatedCotangentAccum` from localized active occupied frame back into canonical
 * `MolecularF12RiCotangents`, including exact occupied Mulliken population pullback and
 * Coupled-Perturbed Pipek-Mezey Localization (CPL) when `localize_occupied == true`. */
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
    const RiDomainOverlapContext* ri_dom_ctx = nullptr, double* cpl_sec_out = nullptr) {
  const std::size_t n_occ_full = state.n_occ;
  const std::size_t n_vir = state.n_vir;
  const std::size_t n_cabs = state.n_cabs;
  const std::size_t n_mo_full = n_occ_full + n_vir;
  const std::size_t n_ri = state.n_ri;
  const std::size_t n_aux = state.n_aux;
  const std::size_t n_obs_ao = state.n_obs_ao;

  f12::MolecularF12RiCotangents cot{};
  cot.bar_fock.assign(n_ri * n_ri, 0.0);
  cot.bar_exchange.assign(n_ri * n_ri, 0.0);
  cot.bar_metric_f12 = acc.bar_metric_f12;
  cot.bar_metric_f12_sq = acc.bar_metric_f12_sq;
  cot.bar_metric_f12_over_r = acc.bar_metric_f12_ovr;
  cot.bar_metric_comm = acc.bar_metric_comm;
  cot.bar_metric_corr_extra = acc.bar_metric_corr_extra;

  std::vector<double> bar_u_full(n_occ_full * n_occ_full, 0.0);
  std::vector<double> bar_c_obs_extra(n_obs_ao * n_mo_full, 0.0);
  std::vector<double> bar_s_obs_extra = acc.bar_s_obs_extra;
  if (bar_s_obs_extra.size() != n_obs_ao * n_obs_ao) {
    bar_s_obs_extra.assign(n_obs_ao * n_obs_ao, 0.0);
  }
  std::vector<double> bar_c_cabs_eff = acc.bar_c_cabs;
  std::vector<double> bar_s_ri_eff = acc.bar_s_ri;
  std::vector<double> bar_l_act(n_obs_ao * n_act, 0.0);
  if (!acc.bar_l_act_extra.empty()) {
    for (std::size_t k = 0; k < n_obs_ao * n_act; ++k) bar_l_act[k] += acc.bar_l_act_extra[k];
  }
  // Exact Daleckii-Krein Frechet VJP for smooth RI projector U = S^{1/2} C cotangents.
  if (ri_proj_ctx != nullptr && ri_proj_ctx->active) {
    if (!acc.bar_u_occ_ri.empty()) {
      std::vector<double> bar_c_occ_rot(n_obs_ao * n_occ_full, 0.0);
      f12_proj_detail::pullback_s_half_u_cotangent(
          *ri_proj_ctx->s_obs_eig, *ri_proj_ctx->s_obs_half, *ri_proj_ctx->c_occ_rot,
          acc.bar_u_occ_ri, n_obs_ao, n_occ_full, bar_c_occ_rot, bar_s_obs_extra, plan);
      std::vector<int> occ_to_act(n_occ_full, -1);
      for (std::size_t i = 0; i < n_act; ++i) occ_to_act[active_occ[i]] = static_cast<int>(i);
      for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
        for (std::size_t o = 0; o < n_occ_full; ++o) {
          const double v = bar_c_occ_rot[mu * n_occ_full + o];
          if (v == 0.0) continue;
          if (occ_to_act[o] >= 0) {
            bar_l_act[mu * n_act + static_cast<std::size_t>(occ_to_act[o])] += v;
          } else {
            bar_c_obs_extra[mu * n_mo_full + o] += v;
          }
        }
      }
    }
    if (!acc.bar_u_vir_ri.empty()) {
      std::vector<double> bar_c_vir_ri(n_obs_ao * n_vir, 0.0);
      f12_proj_detail::pullback_s_half_u_cotangent(
          *ri_proj_ctx->s_obs_eig, *ri_proj_ctx->s_obs_half, *ri_proj_ctx->c_vir, acc.bar_u_vir_ri,
          n_obs_ao, n_vir, bar_c_vir_ri, bar_s_obs_extra, plan);
      for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          bar_c_obs_extra[mu * n_mo_full + (n_occ_full + a)] += bar_c_vir_ri[mu * n_vir + a];
        }
      }
    }
    if (!acc.bar_u_cabs_ri.empty() && n_cabs > 0) {
      f12_proj_detail::pullback_s_half_u_cotangent(*ri_proj_ctx->s_ri_eig, *ri_proj_ctx->s_ri_half,
                                                   *ri_proj_ctx->c_cabs, acc.bar_u_cabs_ri, n_ri_ao,
                                                   n_cabs, bar_c_cabs_eff, bar_s_ri_eff, plan);
    }
  }

  // Pull back neighbor-overlap augmentation of d_ri_atom:
  //   d_ri_atom[i, A] = d_pos(d_atom[i, A]) + s / (1 + s / tau),
  //   d_pos(d) = 0.5 * (d + sqrt(d^2 + eps^2)),
  //   s[i, A] = sum_{B != A} d_atom[i, B]^2 * G_off[B, A]^2,
  //   G_off[B, A] = sum_{mu in B, nu in A} S_obs[mu, nu]^2
  // into bar_d_tot (feeding bar_d_atom Mulliken pullback) and symmetric bar_s_obs_extra.
  constexpr double kNbrDomainOverlapTau = 0.012;
  constexpr double kDPosEps = 1.0e-5;
  const bool ri_dom_on = (ri_dom_ctx != nullptr && ri_dom_ctx->active && n_atoms > 1);
  std::vector<double> bar_d_tot(n_act * n_atoms, 0.0);
  if (ri_dom_on) {
    const auto& da = *ri_dom_ctx->d_atom;
    for (std::size_t k = 0; k < n_act * n_atoms; ++k) {
      const double d = da[k];
      const double dd_pos = 0.5 * (1.0 + d / std::hypot(d, kDPosEps));
      bar_d_tot[k] = acc.bar_d_atom[k] + acc.bar_d_ri_atom[k] * dd_pos;
    }
  } else {
    for (std::size_t k = 0; k < n_act * n_atoms; ++k) {
      bar_d_tot[k] = acc.bar_d_atom[k] + acc.bar_d_ri_atom[k];
    }
  }
  const bool any_d_ri_atom = std::any_of(acc.bar_d_ri_atom.begin(), acc.bar_d_ri_atom.end(),
                                         [](double v) { return v != 0.0; });
  if (any_d_ri_atom && ri_dom_on) {
    const auto& da = *ri_dom_ctx->d_atom;
    const auto& goff = *ri_dom_ctx->g_atom_off;
    const auto& s_atom = *ri_dom_ctx->nbr_s_atom;
    std::vector<double> bar_g(n_atoms * n_atoms, 0.0);
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t a = 0; a < n_atoms; ++a) {
        const double bd = acc.bar_d_ri_atom[i * n_atoms + a];
        if (bd == 0.0) continue;
        const double denom = 1.0 + s_atom[i * n_atoms + a] / kNbrDomainOverlapTau;
        const double bs = bd / (denom * denom);
        for (std::size_t b = 0; b < n_atoms; ++b) {
          if (b == a) continue;
          const double dib = da[i * n_atoms + b];
          const double gba = goff[b * n_atoms + a];
          if (gba != 0.0) {
            bar_d_tot[i * n_atoms + b] += 2.0 * bs * dib * gba * gba;
            bar_g[b * n_atoms + a] += 2.0 * bs * dib * dib * gba;
          }
        }
      }
    }
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      const std::size_t b = obs_ao_atoms[mu];
      for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
        const std::size_t a = obs_ao_atoms[nu];
        if (a == b) continue;
        const double w = bar_g[b * n_atoms + a] + bar_g[a * n_atoms + b];
        if (w != 0.0) {
          bar_s_obs_extra[mu * n_obs_ao + nu] += w * state.obs_overlap[mu * n_obs_ao + nu];
        }
      }
    }
  }

  // Forward any CABS+ projector cotangents into bar_c_ri_extra and bar_s_ri_ao_extra.
  bool any_cabs_extra =
      std::any_of(bar_c_cabs_eff.begin(), bar_c_cabs_eff.end(), [](double v) { return v != 0.0; });
  if (any_cabs_extra && n_cabs > 0) {
    cot.bar_c_ri_extra.assign(n_ri_ao * n_ri, 0.0);
    for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
      for (std::size_t x = 0; x < n_cabs; ++x) {
        cot.bar_c_ri_extra[mu * n_ri + n_mo_full + x] += bar_c_cabs_eff[mu * n_cabs + x];
      }
    }
  }
  bool any_s_ri_extra =
      std::any_of(bar_s_ri_eff.begin(), bar_s_ri_eff.end(), [](double v) { return v != 0.0; });
  if (any_s_ri_extra) {
    cot.bar_s_ri_ao_extra = std::move(bar_s_ri_eff);
  }

  if (acc.bar_c_obs_vir.size() == n_obs_ao * n_vir) {
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        bar_c_obs_extra[mu * n_mo_full + (n_occ_full + a)] += acc.bar_c_obs_vir[mu * n_vir + a];
      }
    }
  }
  if (acc.bar_c_obs_frz.size() == n_obs_ao * n_occ_full) {
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t i = 0; i < n_occ_full; ++i) {
        bar_c_obs_extra[mu * n_mo_full + i] += acc.bar_c_obs_frz[mu * n_occ_full + i];
      }
    }
  }

  // Pull back occupied Mulliken population cotangents bar_d_tot -> bar_l_act &
  // bar_s_obs_extra, and fold any direct bar_l_act_extra / RI projector occ cotangent into CPL.
  bool any_d_atom =
      std::any_of(bar_d_tot.begin(), bar_d_tot.end(), [](double v) { return v != 0.0; });
  const bool any_l_extra =
      std::any_of(bar_l_act.begin(), bar_l_act.end(), [](double v) { return v != 0.0; });
  if (any_d_atom) {
    // d_atom[i, A] = sum_{mu in A} L[mu, i] * (S L)[mu, i].
    std::vector<double> bar_sl(n_obs_ao * n_act, 0.0);
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      const std::size_t atom_mu = obs_ao_atoms[mu];
      for (std::size_t i = 0; i < n_act; ++i) {
        const double bd = bar_d_tot[i * n_atoms + atom_mu];
        if (bd == 0.0) continue;
        bar_l_act[mu * n_act + i] += bd * s_l_act[mu * n_act + i];
        bar_sl[mu * n_act + i] += bd * l_act[mu * n_act + i];
      }
    }
    tensor::cpu_gemm('N', 'N', n_obs_ao, n_act, n_obs_ao, state.obs_overlap.data(), bar_sl.data(),
                     bar_l_act.data(), 1.0, 1.0, plan);
    tensor::cpu_gemm('N', 'T', n_obs_ao, n_obs_ao, n_act, bar_sl.data(), l_act.data(),
                     bar_s_obs_extra.data(), 0.5, 1.0, plan);
    tensor::cpu_gemm('N', 'T', n_obs_ao, n_obs_ao, n_act, l_act.data(), bar_sl.data(),
                     bar_s_obs_extra.data(), 0.5, 1.0, plan);
  }

  // Un-rotate RI matrices A_rot = R^T A R where R = diag(U_full, I_{n_ri - n_occ_full}):
  // only the [0..n_occ_full) rows and columns rotate!
  auto unrot_mat = [&](const std::vector<double>& a_can, const std::vector<double>& bar_rot,
                       std::vector<double>& bar_can_out) {
    if (!localized_occupied) {
      bar_can_out = bar_rot;
      return;
    }
    const bool any_nz =
        std::any_of(bar_rot.begin(), bar_rot.end(), [](double v) { return v != 0.0; });
    if (!any_nz) {
      bar_can_out.assign(n_ri * n_ri, 0.0);
      return;
    }
    bar_can_out = bar_rot;
    // Top block [o, n_ri]: bar_can[0:o, :] = U_full * bar_rot[0:o, :]
    std::vector<double> tmp_top(n_occ_full * n_ri, 0.0);
    tensor::cpu_gemm('N', 'N', n_occ_full, n_ri, n_occ_full, u_full.data(), bar_rot.data(),
                     tmp_top.data(), 1.0, 0.0, plan);
    std::copy(tmp_top.begin(), tmp_top.end(), bar_can_out.begin());
    // Left block [n_ri, o]: bar_can[:, 0:o] = bar_can[:, 0:o] * U_full^T
    std::vector<double> left_in(n_ri * n_occ_full, 0.0), left_out(n_ri * n_occ_full, 0.0);
    for (std::size_t p = 0; p < n_ri; ++p) {
      std::copy_n(bar_can_out.data() + p * n_ri, n_occ_full, left_in.data() + p * n_occ_full);
    }
    tensor::cpu_gemm('N', 'T', n_ri, n_occ_full, n_occ_full, left_in.data(), u_full.data(),
                     left_out.data(), 1.0, 0.0, plan);
    for (std::size_t p = 0; p < n_ri; ++p) {
      std::copy_n(left_out.data() + p * n_occ_full, n_occ_full, bar_can_out.data() + p * n_ri);
    }
    // bar_U_full += (A * R)[0:o, :] * bar_rot[0:o, :]^T + (A^T * R)[0:o, :] * bar_rot[:, 0:o].
    std::vector<double> a_oo(n_occ_full * n_occ_full, 0.0);
    for (std::size_t i = 0; i < n_occ_full; ++i) {
      std::copy_n(a_can.data() + i * n_ri, n_occ_full, a_oo.data() + i * n_occ_full);
    }
    std::vector<double> ar_row(n_occ_full * n_ri, 0.0);
    std::copy_n(a_can.data(), n_occ_full * n_ri, ar_row.data());
    std::vector<double> aoo_u(n_occ_full * n_occ_full, 0.0);
    tensor::cpu_gemm('N', 'N', n_occ_full, n_occ_full, n_occ_full, a_oo.data(), u_full.data(),
                     aoo_u.data(), 1.0, 0.0, plan);
    for (std::size_t i = 0; i < n_occ_full; ++i) {
      std::copy_n(aoo_u.data() + i * n_occ_full, n_occ_full, ar_row.data() + i * n_ri);
    }
    tensor::cpu_gemm('N', 'T', n_occ_full, n_occ_full, n_ri, ar_row.data(), bar_rot.data(),
                     bar_u_full.data(), 1.0, 1.0, plan);
    // Second term: (A^T * R)[0:o, :] * bar_rot[:, 0:o].
    std::vector<double> atr_row(n_occ_full * n_ri, 0.0);
    for (std::size_t i = 0; i < n_occ_full; ++i) {
      for (std::size_t p = n_occ_full; p < n_ri; ++p) {
        atr_row[i * n_ri + p] = a_can[p * n_ri + i];
      }
    }
    tensor::cpu_gemm('T', 'N', n_occ_full, n_occ_full, n_occ_full, a_oo.data(), u_full.data(),
                     aoo_u.data(), 1.0, 0.0, plan);
    for (std::size_t i = 0; i < n_occ_full; ++i) {
      std::copy_n(aoo_u.data() + i * n_occ_full, n_occ_full, atr_row.data() + i * n_ri);
    }
    std::vector<double> br_left(n_ri * n_occ_full, 0.0);
    for (std::size_t p = 0; p < n_ri; ++p) {
      std::copy_n(bar_rot.data() + p * n_ri, n_occ_full, br_left.data() + p * n_occ_full);
    }
    tensor::cpu_gemm('N', 'N', n_occ_full, n_occ_full, n_ri, atr_row.data(), br_left.data(),
                     bar_u_full.data(), 1.0, 1.0, plan);
  };
  unrot_mat(fock_ri, acc.bar_fock_rot, cot.bar_fock);
  unrot_mat(exchange_ri, acc.bar_exch_rot, cot.bar_exchange);

  // Un-rotate per-occ RI slices (block-sparse: R_ri = diag(U_full, I) only rotates columns
  // [0..n_occ_full), and zero cotangent tensors are skipped immediately):
  //   mid[i] = src[i] * R_ri, dst[k] = sum_i U_full[i, k] * mid[i].
  auto unrot_by_occ = [&](const std::vector<std::vector<double>>& src_can,
                          const std::vector<std::vector<double>>& bar_dst,
                          std::vector<double>& bar_can_all) {
    if (src_can.empty()) return;
    bool any_nz = false;
    for (std::size_t i = 0; i < n_occ_full && !any_nz; ++i) {
      any_nz = std::any_of(bar_dst[i].begin(), bar_dst[i].end(), [](double v) { return v != 0.0; });
    }
    if (!any_nz) return;
    if (bar_can_all.empty()) bar_can_all.assign(n_aux * n_occ_full * n_ri, 0.0);
    if (!localized_occupied) {
      for (std::size_t i = 0; i < n_occ_full; ++i) {
        if (bar_dst[i].empty()) continue;
        for (std::size_t a = 0; a < n_aux; ++a) {
          std::copy_n(bar_dst[i].data() + a * n_ri, n_ri,
                      bar_can_all.data() + (a * n_occ_full + i) * n_ri);
        }
      }
      return;
    }
    const std::size_t n_slice = n_aux * n_ri;
    std::vector<int> occ_to_act_u(n_occ_full, -1);
    for (std::size_t i = 0; i < n_act; ++i) occ_to_act_u[active_occ[i]] = static_cast<int>(i);

    std::vector<double> mid_p(n_act * n_ri, 0.0);
    std::vector<double> src_po(n_act * n_act, 0.0), mid_po(n_act * n_act, 0.0);
    std::vector<double> bar_mid_p(n_act * n_ri, 0.0);
    std::vector<double> bm_o(n_act * n_act, 0.0), bs_o(n_act * n_act, 0.0);
    std::vector<double> bu_loc_acc(n_act * n_act, 0.0);
    std::vector<double> bd_p, u_sub, bu_sub;
    std::vector<std::size_t> orbs_p;
    orbs_p.reserve(n_act);

    // Fallback single-p buffers only if a frozen-core row ever carries nonzero cotangent.
    std::vector<double> full_mid_p, full_bd_p, full_bm_p, full_src_o, full_mid_o, full_bm_o,
        full_bs_o;

    for (std::size_t p = 0; p < n_aux; ++p) {
      bool any_frz_nz = false;
      orbs_p.clear();
      for (std::size_t k = 0; k < n_occ_full; ++k) {
        if (bar_dst[k].size() != n_slice) continue;
        const double* row = bar_dst[k].data() + p * n_ri;
        bool nz = false;
        for (std::size_t q = 0; q < n_ri; ++q) {
          if (row[q] != 0.0) {
            nz = true;
            break;
          }
        }
        if (!nz) continue;
        if (occ_to_act_u[k] >= 0) {
          orbs_p.push_back(static_cast<std::size_t>(occ_to_act_u[k]));
        } else {
          any_frz_nz = true;
        }
      }
      if (!any_frz_nz && orbs_p.empty()) continue;

      if (!any_frz_nz) {
        // Exact block-sparse active-only un-rotation for aux row p (O(k_p * n_act * n_ri)).
        const std::size_t k_p = orbs_p.size();
        for (std::size_t i = 0; i < n_act; ++i) {
          const double* sp = src_can[active_occ[i]].data() + p * n_ri;
          std::copy_n(sp, n_ri, mid_p.data() + i * n_ri);
          for (std::size_t j = 0; j < n_act; ++j) {
            src_po[i * n_act + j] = sp[active_occ[j]];
          }
        }
        tensor::cpu_gemm('N', 'N', n_act, n_act, n_act, src_po.data(), u_loc.data(), mid_po.data(),
                         1.0, 0.0, plan);
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j = 0; j < n_act; ++j) {
            mid_p[i * n_ri + active_occ[j]] = mid_po[i * n_act + j];
          }
        }
        bd_p.resize(k_p * n_ri);
        u_sub.resize(n_act * k_p);
        for (std::size_t c = 0; c < k_p; ++c) {
          const std::size_t o = orbs_p[c];
          std::copy_n(bar_dst[active_occ[o]].data() + p * n_ri, n_ri, bd_p.data() + c * n_ri);
          for (std::size_t i = 0; i < n_act; ++i) {
            u_sub[i * k_p + c] = u_loc[i * n_act + o];
          }
        }
        bu_sub.assign(n_act * k_p, 0.0);
        tensor::cpu_gemm('N', 'T', n_act, k_p, n_ri, mid_p.data(), bd_p.data(), bu_sub.data(), 1.0,
                         0.0, plan);
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t c = 0; c < k_p; ++c) {
            bu_loc_acc[i * n_act + orbs_p[c]] += bu_sub[i * k_p + c];
          }
        }
        tensor::cpu_gemm('N', 'N', n_act, n_ri, k_p, u_sub.data(), bd_p.data(), bar_mid_p.data(),
                         1.0, 0.0, plan);
        for (std::size_t i = 0; i < n_act; ++i) {
          const double* bmi = bar_mid_p.data() + i * n_ri;
          for (std::size_t j = 0; j < n_act; ++j) {
            bm_o[i * n_act + j] = bmi[active_occ[j]];
          }
        }
        tensor::cpu_gemm('N', 'T', n_act, n_act, n_act, bm_o.data(), u_loc.data(), bs_o.data(), 1.0,
                         0.0, plan);
        tensor::cpu_gemm('T', 'N', n_act, n_act, n_act, src_po.data(), bm_o.data(),
                         bu_loc_acc.data(), 1.0, 1.0, plan);
        for (std::size_t i = 0; i < n_act; ++i) {
          double* dst = bar_can_all.data() + (p * n_occ_full + active_occ[i]) * n_ri;
          const double* bmi = bar_mid_p.data() + i * n_ri;
          for (std::size_t q = 0; q < n_ri; ++q) {
            if (q < n_occ_full && occ_to_act_u[q] >= 0) {
              dst[q] += bs_o[i * n_act + static_cast<std::size_t>(occ_to_act_u[q])];
            } else {
              dst[q] += bmi[q];
            }
          }
        }
      } else {
        full_mid_p.assign(n_occ_full * n_ri, 0.0);
        full_bd_p.assign(n_occ_full * n_ri, 0.0);
        full_bm_p.assign(n_occ_full * n_ri, 0.0);
        full_src_o.assign(n_occ_full * n_occ_full, 0.0);
        full_mid_o.assign(n_occ_full * n_occ_full, 0.0);
        full_bm_o.assign(n_occ_full * n_occ_full, 0.0);
        full_bs_o.assign(n_occ_full * n_occ_full, 0.0);
        for (std::size_t i = 0; i < n_occ_full; ++i) {
          std::copy_n(src_can[i].data() + p * n_ri, n_ri, full_mid_p.data() + i * n_ri);
          if (bar_dst[i].size() == n_slice) {
            std::copy_n(bar_dst[i].data() + p * n_ri, n_ri, full_bd_p.data() + i * n_ri);
          }
          std::copy_n(src_can[i].data() + p * n_ri, n_occ_full, full_src_o.data() + i * n_occ_full);
        }
        tensor::cpu_gemm('N', 'N', n_occ_full, n_occ_full, n_occ_full, full_src_o.data(),
                         u_full.data(), full_mid_o.data(), 1.0, 0.0, plan);
        for (std::size_t i = 0; i < n_occ_full; ++i) {
          std::copy_n(full_mid_o.data() + i * n_occ_full, n_occ_full, full_mid_p.data() + i * n_ri);
        }
        tensor::cpu_gemm('N', 'T', n_occ_full, n_occ_full, n_ri, full_mid_p.data(),
                         full_bd_p.data(), bar_u_full.data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('N', 'N', n_occ_full, n_ri, n_occ_full, u_full.data(), full_bd_p.data(),
                         full_bm_p.data(), 1.0, 0.0, plan);
        for (std::size_t i = 0; i < n_occ_full; ++i) {
          std::copy_n(full_bm_p.data() + i * n_ri, n_occ_full, full_bm_o.data() + i * n_occ_full);
        }
        tensor::cpu_gemm('N', 'T', n_occ_full, n_occ_full, n_occ_full, full_bm_o.data(),
                         u_full.data(), full_bs_o.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', n_occ_full, n_occ_full, n_occ_full, full_src_o.data(),
                         full_bm_o.data(), bar_u_full.data(), 1.0, 1.0, plan);
        for (std::size_t i = 0; i < n_occ_full; ++i) {
          double* dst = bar_can_all.data() + (p * n_occ_full + i) * n_ri;
          const double* bso = full_bs_o.data() + i * n_occ_full;
          const double* bmr = full_bm_p.data() + i * n_ri;
          for (std::size_t q = 0; q < n_occ_full; ++q) dst[q] += bso[q];
          for (std::size_t q = n_occ_full; q < n_ri; ++q) dst[q] += bmr[q];
        }
      }
    }
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t j = 0; j < n_act; ++j) {
        bar_u_full[active_occ[i] * n_occ_full + active_occ[j]] += bu_loc_acc[i * n_act + j];
      }
    }
  };
  unrot_by_occ(state.fit_by_occ, acc.bar_fit_rot, cot.bar_fit_corr);
  unrot_by_occ(state.raw_coulomb_by_occ, acc.bar_raw_coul_rot, cot.bar_raw_coul_corr);
  unrot_by_occ(state.raw_f12_by_occ, acc.bar_raw_f12_rot, cot.bar_raw_f12);
  unrot_by_occ(state.raw_f12_squared_by_occ, acc.bar_raw_f12_sq, cot.bar_raw_f12_sq);
  unrot_by_occ(state.raw_f12_over_coulomb_by_occ, acc.bar_raw_f12_ovr, cot.bar_raw_f12_over_r);
  unrot_by_occ(state.raw_double_commutator_by_occ, acc.bar_raw_comm, cot.bar_raw_comm);

  // Un-rotate optional OBS correlation DF 3-index tensors (block-sparse: R_obs = diag(U_full, I)):
  auto unrot_obs_3c = [&](const std::vector<double>& x_can, const std::vector<double>& bar_rot,
                          std::vector<double>& bar_can_out) {
    if (bar_rot.empty()) return;
    const bool any_nz =
        std::any_of(bar_rot.begin(), bar_rot.end(), [](double v) { return v != 0.0; });
    if (!any_nz) return;
    if (!localized_occupied) {
      bar_can_out = bar_rot;
      return;
    }
    bar_can_out = bar_rot;
    const std::size_t mm = n_mo_full * n_mo_full;
    std::vector<double> tmp_top(n_occ_full * n_mo_full, 0.0);
    std::vector<double> left_in(n_mo_full * n_occ_full, 0.0), left_out(n_mo_full * n_occ_full, 0.0);
    std::vector<double> x_oo(n_occ_full * n_occ_full, 0.0), xoo_u(n_occ_full * n_occ_full, 0.0);
    std::vector<double> xr_row(n_occ_full * n_mo_full, 0.0), xtr_row(n_occ_full * n_mo_full, 0.0);
    std::vector<double> bp_left(n_mo_full * n_occ_full, 0.0);
    for (std::size_t a = 0; a < n_aux; ++a) {
      const double* xp = x_can.data() + a * mm;
      const double* bp = bar_rot.data() + a * mm;
      bool slice_nz = false;
      for (std::size_t k = 0; k < mm; ++k) {
        if (bp[k] != 0.0) {
          slice_nz = true;
          break;
        }
      }
      if (!slice_nz) continue;
      double* outp = bar_can_out.data() + a * mm;
      // bar_can[a] = R_obs * bp * R_obs^T
      tensor::cpu_gemm('N', 'N', n_occ_full, n_mo_full, n_occ_full, u_full.data(), bp,
                       tmp_top.data(), 1.0, 0.0, plan);
      std::copy(tmp_top.begin(), tmp_top.end(), outp);
      for (std::size_t p = 0; p < n_mo_full; ++p) {
        std::copy_n(outp + p * n_mo_full, n_occ_full, left_in.data() + p * n_occ_full);
      }
      tensor::cpu_gemm('N', 'T', n_mo_full, n_occ_full, n_occ_full, left_in.data(), u_full.data(),
                       left_out.data(), 1.0, 0.0, plan);
      for (std::size_t p = 0; p < n_mo_full; ++p) {
        std::copy_n(left_out.data() + p * n_occ_full, n_occ_full, outp + p * n_mo_full);
      }
      // bar_U_full += (X * R)[0:o, :] * bp[0:o, :]^T + (X^T * R)[0:o, :] * bp[:, 0:o]
      for (std::size_t i = 0; i < n_occ_full; ++i) {
        std::copy_n(xp + i * n_mo_full, n_occ_full, x_oo.data() + i * n_occ_full);
      }
      std::copy_n(xp, n_occ_full * n_mo_full, xr_row.data());
      tensor::cpu_gemm('N', 'N', n_occ_full, n_occ_full, n_occ_full, x_oo.data(), u_full.data(),
                       xoo_u.data(), 1.0, 0.0, plan);
      for (std::size_t i = 0; i < n_occ_full; ++i) {
        std::copy_n(xoo_u.data() + i * n_occ_full, n_occ_full, xr_row.data() + i * n_mo_full);
      }
      tensor::cpu_gemm('N', 'T', n_occ_full, n_occ_full, n_mo_full, xr_row.data(), bp,
                       bar_u_full.data(), 1.0, 1.0, plan);

      for (std::size_t i = 0; i < n_occ_full; ++i) {
        for (std::size_t p = n_occ_full; p < n_mo_full; ++p) {
          xtr_row[i * n_mo_full + p] = xp[p * n_mo_full + i];
        }
      }
      tensor::cpu_gemm('T', 'N', n_occ_full, n_occ_full, n_occ_full, x_oo.data(), u_full.data(),
                       xoo_u.data(), 1.0, 0.0, plan);
      for (std::size_t i = 0; i < n_occ_full; ++i) {
        std::copy_n(xoo_u.data() + i * n_occ_full, n_occ_full, xtr_row.data() + i * n_mo_full);
      }
      for (std::size_t p = 0; p < n_mo_full; ++p) {
        std::copy_n(bp + p * n_mo_full, n_occ_full, bp_left.data() + p * n_occ_full);
      }
      tensor::cpu_gemm('N', 'N', n_occ_full, n_occ_full, n_mo_full, xtr_row.data(), bp_left.data(),
                       bar_u_full.data(), 1.0, 1.0, plan);
    }
  };
  unrot_obs_3c(b_mo_corr, acc.bar_b_mo_rot, cot.bar_b_mo_corr);
  unrot_obs_3c(fit_coul_obs, acc.bar_fit_coul_obs_rot, cot.bar_fit_coul_obs);
  unrot_obs_3c(raw_coul_obs, acc.bar_raw_coul_obs_rot, cot.bar_raw_coul_obs);

  // Pull back L_act = C_act * U_loc -> bar_C_act += bar_L_act * U_loc^T, bar_U_loc += C_act^T *
  // bar_L_act.
  std::vector<double> bar_u_act(n_act * n_act, 0.0);
  if (localized_occupied) {
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t k = 0; k < n_act; ++k) {
        bar_u_act[i * n_act + k] = bar_u_full[active_occ[i] * n_occ_full + active_occ[k]];
      }
    }
  }
  if (any_d_atom || any_l_extra) {
    std::vector<double> c_act(n_obs_ao * n_act, 0.0);
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t i = 0; i < n_act; ++i) {
        c_act[mu * n_act + i] = state.mo_coefficients_obs[mu * n_mo_full + active_occ[i]];
      }
    }
    std::vector<double> bar_c_act(n_obs_ao * n_act, 0.0);
    tensor::cpu_gemm('N', 'T', n_obs_ao, n_act, n_act, bar_l_act.data(), u_loc.data(),
                     bar_c_act.data(), 1.0, 0.0, plan);
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t i = 0; i < n_act; ++i) {
        bar_c_obs_extra[mu * n_mo_full + active_occ[i]] += bar_c_act[mu * n_act + i];
      }
    }
    if (localized_occupied) {
      tensor::cpu_gemm('T', 'N', n_act, n_act, n_obs_ao, c_act.data(), bar_l_act.data(),
                       bar_u_act.data(), 1.0, 1.0, plan);
    }
  }
  if (localized_occupied && pm_res.has_value()) {
    const auto t_cpl0 = std::chrono::steady_clock::now();
    std::vector<double> bar_c_act_cpl(n_obs_ao * n_act, 0.0);
    const double cpl_res = detail::pullback_cpl_pipek_mezey(
        *pm_res, state.obs_overlap, bar_u_act, plan, bar_c_act_cpl, n_act, bar_s_obs_extra, 0);
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t i = 0; i < n_act; ++i) {
        bar_c_obs_extra[mu * n_mo_full + active_occ[i]] += bar_c_act_cpl[mu * n_act + i];
      }
    }
    cpl_res_max_out = std::max(cpl_res_max_out, cpl_res);
    if (cpl_sec_out != nullptr) {
      *cpl_sec_out +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cpl0).count();
    }
  }

  if (std::any_of(bar_c_obs_extra.begin(), bar_c_obs_extra.end(),
                  [](double v) { return v != 0.0; })) {
    cot.bar_c_obs_extra = std::move(bar_c_obs_extra);
  }
  if (std::any_of(bar_s_obs_extra.begin(), bar_s_obs_extra.end(),
                  [](double v) { return v != 0.0; })) {
    cot.bar_s_obs_ao_extra = std::move(bar_s_obs_extra);
  }
  if (!acc.bar_3c_obs_ao_extra.empty() &&
      std::any_of(acc.bar_3c_obs_ao_extra.begin(), acc.bar_3c_obs_ao_extra.end(),
                  [](double v) { return v != 0.0; })) {
    cot.bar_3c_obs_ao_extra = acc.bar_3c_obs_ao_extra;
  }
  return cot;
}

}  // namespace

SmoothPairLocalF12Result compute_smooth_pair_local_f12_impl(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const SmoothPairLocalF12Options& options, bool use_cuda,
    int device_id) {
#if !GENERATIVEQC_HAS_CUDA
  if (use_cuda) {
    throw std::runtime_error(
        "compute_smooth_pair_local_f12_cuda_device requires a CUDA-enabled build");
  }
#endif
  (void)device_id;
  if (obs_system.multiplicity != 1) {
    throw std::invalid_argument(
        "compute_smooth_pair_local_f12_cpu currently requires closed-shell RHF (multiplicity == "
        "1)");
  }
  if (!std::isfinite(options.slater_beta) || options.slater_beta <= 0.0) {
    throw std::invalid_argument("SmoothPairLocalF12Options::slater_beta must be positive finite");
  }
  if (!std::isfinite(options.fit_gamma) || options.fit_gamma <= 0.0) {
    throw std::invalid_argument("SmoothPairLocalF12Options::fit_gamma must be positive finite");
  }
  if (!std::isfinite(options.kappa) || options.kappa <= 0.0) {
    throw std::invalid_argument("SmoothPairLocalF12Options::kappa must be positive finite");
  }
  if (options.enable_triple_local_fitting && options.triples_model != SmoothTriplesModel::None) {
    throw std::invalid_argument(
        "SmoothPairLocalF12Options::enable_triple_local_fitting is not supported on pair-local "
        "F12 triples; disable enable_triple_local_fitting or use conventional spatial triples");
  }
  if (options.enable_tplus_scaling && !options.enable_f12) {
    throw std::invalid_argument(
        "SmoothPairLocalF12Options::enable_tplus_scaling requires enable_f12 = true");
  }
  if (options.triples_model != SmoothTriplesModel::None && !options.include_ccsd) {
    throw std::invalid_argument(
        "SmoothPairLocalF12Options::triples_model requires include_ccsd = true");
  }
  if (options.include_ccsd && options.triples_model == SmoothTriplesModel::LocalT1) {
    if (!std::isfinite(options.t1_tolerance) || options.t1_tolerance <= 0.0) {
      throw std::invalid_argument(
          "SmoothPairLocalF12Options::t1_tolerance must be positive finite for LocalT1");
    }
    if (options.t1_max_iterations == 0) {
      throw std::invalid_argument(
          "SmoothPairLocalF12Options::t1_max_iterations must be >= 1 for LocalT1");
    }
  }
  auto check_window = [](bool enabled, double lo, double hi, const char* name) {
    if (!enabled) return;
    if (!std::isfinite(lo) || !std::isfinite(hi) || !(lo < hi)) {
      throw std::invalid_argument(std::string("SmoothPairLocalF12Options ") + name +
                                  " requires finite lo < hi");
    }
  };
  check_window(options.enable_pair_screening, options.pair_lo, options.pair_hi, "pair window");
  check_window(options.enable_pao_domain, options.pao_lo, options.pao_hi, "PAO window");
  check_window(options.enable_pao_domain && options.use_pao_spectral_quintic, options.pao_spec_lo,
               options.pao_spec_hi, "PAO spectral window");
  check_window(options.enable_local_fitting, options.fit_lo, options.fit_hi, "fit window");
  check_window(options.enable_f12 && options.enable_local_cabs, options.cabs_lo, options.cabs_hi,
               "CABS window");
  check_window(options.enable_mp2_pno, options.mp2_n_lo, options.mp2_n_hi, "MP2-PNO window");
  check_window(options.include_ccsd && options.enable_pno_filter, options.pno_n_lo,
               options.pno_n_hi, "CC-PNO window");
  check_window(options.triples_model != SmoothTriplesModel::None && options.enable_tno_filter,
               options.tno_lo, options.tno_hi, "TNO window");
  check_window(options.triples_model != SmoothTriplesModel::None && options.enable_triple_screening,
               options.triple_lo, options.triple_hi, "triple screening window");

  const tensor::CpuLinalgPlan& plan = options.linalg_plan;
  detail::ScopedSmoothPlan scoped_plan(plan);
  std::size_t total_work = 0;
  std::size_t mean_field_work = 0;
  SmoothPairLocalF12TimingBreakdown timing{};
  const auto t_sess0 = Clock::now();

  // 1. Prepare shared DF-RHF reference, CABS+ frame, OBS correlation DF tensors, and geminals.
  f12::MolecularDfMp2F12Options f12_opts{};
  f12_opts.slater_beta = options.slater_beta;
  f12_opts.metric_relative_threshold = options.metric_relative_threshold;
  f12_opts.cabs_eigenvalue_threshold = options.cabs_eigenvalue_threshold;
  f12_opts.compute_forces = options.compute_forces;
  f12_opts.n_frozen_core = options.n_frozen_core;
  f12_opts.frozen_core_policy = options.frozen_core_policy;
  f12_opts.use_shell_character_frozen_core = options.use_shell_character_frozen_core;
  f12_opts.frozen_core_min_shell_gap_eh = options.frozen_core_min_shell_gap_eh;
  f12_opts.df_jk_aux_system = options.df_jk_aux_system;
  f12_opts.initial_density = options.initial_density;
  f12_opts.skip_f12_geminals = !options.enable_f12;
  f12_opts.allow_empty_cabs = !options.enable_f12;
  f12_opts.host_memory_budget_bytes = options.host_memory_budget_bytes;
  f12_opts.device_memory_budget_bytes = options.device_memory_budget_bytes;
  f12_opts.use_cuda = use_cuda;
  f12_opts.cuda_device_id = device_id;
  f12_opts.linalg_plan = plan;

  // Only retain the extra OBS-only 3-center panel when the sparse local-CC path can consume it
  // (never during triples runs, where sparse local-CC is inactive and host budgets remain tight).
  const bool want_sparse_cc_obs_3c =
      options.include_ccsd && options.enable_local_fitting &&
      (options.enable_pair_screening || options.enable_pno_filter || options.enable_pao_domain) &&
      (options.triples_model == SmoothTriplesModel::None);
  const auto session = f12::MolecularF12ForceSession::prepare(
      obs_system, cabs_system, df_aux_system, options.compute_forces, f12_opts,
      /*build_obs_corr_df=*/options.include_ccsd, /*retain_local_f12_domain_data=*/true,
      /*retain_obs_three_center_corr=*/want_sparse_cc_obs_3c);
#if GENERATIVEQC_HAS_CUDA
  f12::cuda_ops::MolF12CudaContext* cuda_ctx = use_cuda ? session.cuda_context() : nullptr;
#endif
  const auto& state = session.state();
  const std::size_t n_occ_full = state.n_occ;
  const auto occ_space = f12::resolve_molecular_occupied_space_cpu(
      obs_system, state.obs_overlap, state.mo_coefficients_obs, state.orbital_energies_obs,
      n_occ_full, options.n_frozen_core, {}, options.frozen_core_policy,
      options.use_shell_character_frozen_core, options.frozen_core_min_shell_gap_eh, plan,
      "compute_smooth_pair_local_f12_cpu", false, "rhf");
  const std::size_t n_frz = occ_space.frozen_indices.size();
  const std::size_t n_act = occ_space.active_indices.size();
  const std::size_t n_vir = state.n_vir;
  const std::size_t n_cabs = state.n_cabs;
  const std::size_t n_mo_full = n_occ_full + n_vir;
  const std::size_t n_ext = n_vir + n_cabs;
  const std::size_t n_ri = state.n_ri;
  const std::size_t n_aux = state.n_aux;
  const std::size_t n_aux_jk = state.n_aux_jk;
  const std::size_t n_obs_ao = state.n_obs_ao;
  const std::size_t n_ri_ao = session.n_ri_ao();
  const std::size_t n_atoms = obs_system.atoms.size();
  const std::size_t ncoord = n_atoms * 3;
  const std::size_t oo = n_act * n_act;
  const std::size_t ov = n_act * n_vir;
  const std::size_t vv = n_vir * n_vir;
  const std::size_t c_dim = std::max<std::size_t>(1, n_cabs);

  std::size_t estimated_retained_host_bytes = 0;
  if (options.host_memory_budget_bytes > 0) {
    auto checked_mul = [](std::size_t a, std::size_t b) -> std::size_t {
      if (a == 0 || b == 0) return 0;
      if (a > std::numeric_limits<std::size_t>::max() / b) {
        return std::numeric_limits<std::size_t>::max();
      }
      return a * b;
    };
    auto checked_add = [](std::size_t a, std::size_t b) -> std::size_t {
      if (a > std::numeric_limits<std::size_t>::max() - b) {
        return std::numeric_limits<std::size_t>::max();
      }
      return a + b;
    };
    const std::size_t n_pairs_est = n_act * (n_act + 1) / 2;
    const std::size_t f12_active_est = (options.enable_f12 && n_cabs > 0) ? 1U : 0U;
    // Retained session tensors + per-pair auxiliary/RI slices (7 per occupied side when F12 is
    // active, 1 otherwise) + active dense virtual projectors + O(O^2 V^2) integrals/amplitudes.
    const std::size_t session_elems =
        checked_add(checked_add(checked_mul(n_aux, checked_mul(n_mo_full, n_mo_full)),
                                checked_mul(n_aux, checked_mul(n_obs_ao, n_obs_ao))),
                    session.obs_three_center_corr().size());
    const std::size_t slices_per_pair = f12_active_est ? 7U : 1U;
    const std::size_t pair_slice_elems =
        checked_mul(n_pairs_est, checked_mul(slices_per_pair, checked_mul(n_aux, n_ri)));
    const std::size_t pair_gem_elems =
        f12_active_est ? checked_mul(n_pairs_est, checked_mul(n_mo_full, n_mo_full)) : 0U;
    const bool cc_pno_mat_est = options.include_ccsd && options.enable_pno_filter;
    const bool w_cc_est =
        options.include_ccsd && (options.enable_pao_domain || options.enable_pno_filter);
    const bool need_pd_est =
        options.enable_mp2_pno || options.enable_pno_filter ||
        (options.include_ccsd && options.triples_model != SmoothTriplesModel::None);
    const std::size_t n_proj_mats =
        (options.enable_pao_domain ? 1U : 0U) + (need_pd_est ? 1U : 0U) +
        (options.enable_mp2_pno ? 1U : 0U) + (cc_pno_mat_est ? 1U : 0U) +
        ((options.enable_pao_domain || options.enable_mp2_pno) ? 1U : 0U) + (w_cc_est ? 1U : 0U);
    const std::size_t proj_elems = checked_mul(n_pairs_est, checked_mul(n_proj_mats, vv));
    const std::size_t oovv_elems = checked_mul(2U, checked_mul(oo, vv));
    const std::size_t total_elems =
        checked_add(checked_add(session_elems, checked_add(pair_slice_elems, pair_gem_elems)),
                    checked_add(proj_elems, oovv_elems));
    const std::size_t req_bytes = checked_mul(total_elems, sizeof(double));
    estimated_retained_host_bytes = req_bytes;
    if (req_bytes > options.host_memory_budget_bytes) {
      throw generativeqc::Error(GENERATIVEQC_STATUS_OUT_OF_MEMORY,
                                "SmoothPairLocalF12 host memory budget exceeded: required ~" +
                                    std::to_string(req_bytes) + " bytes > budget " +
                                    std::to_string(options.host_memory_budget_bytes) + " bytes");
    }
  }

  const bool f12_active = options.enable_f12 && (n_cabs > 0);
  const bool f12_cc_active = f12_active && options.enable_f12_ccsd_coupling;
  const bool use_sparse_cc =
      options.include_ccsd && options.enable_local_fitting &&
      (options.enable_pair_screening || options.enable_pno_filter || options.enable_pao_domain) &&
      (options.triples_model == SmoothTriplesModel::None) &&
      (session.corr_coulomb_metric_rank() == n_aux) && !session.obs_three_center_corr().empty();
  const bool use_pair_screened_lmp2 = options.enable_pair_screening &&
                                      (options.triples_model == SmoothTriplesModel::None) &&
                                      (!options.include_ccsd || use_sparse_cc);
  const std::vector<double>& b_mo_corr = session.b_mo_corr();
  const std::vector<double>& fit_coul_obs = session.fit_coul_obs();
  const std::vector<double>& raw_coul_obs = session.raw_coul_obs();
  const std::vector<double>& j_corr = session.corr_coulomb_metric();
  const std::vector<double>& c_ri = session.c_ri();
  const std::vector<double>& s_ri = session.s_ri();
  timing.df_rhf_session_sec += elapsed_sec(t_sess0, Clock::now());

  // 2. Extended DF Fock, exchange, and CABS singles on the shared RI frame.
  const auto t_cabs0 = Clock::now();
  namespace cabs_aot = generativeqc::f12::cabs_generated;
  std::vector<double> fock_ri;
  std::vector<double> exchange_ri;
#if GENERATIVEQC_HAS_CUDA
  if (cuda_ctx != nullptr && !state.used_inverse_cholesky_whitening) {
    f12::cuda_ops::extended_df_fock_cuda(cuda_ctx, n_occ_full, n_ext, n_aux_jk, state.fit_occ,
                                         state.hcore_ri, state.raw_coulomb_all, fock_ri,
                                         exchange_ri, mean_field_work);
  } else
#endif
  {
    std::vector<double> fock_arena(
        cabs_aot::extended_df_fock_arena_elements(n_occ_full, n_ext, n_aux_jk), 0.0);
    cabs_aot::extended_df_fock_Inputs fock_in{};
    fock_in.fit = state.fit_occ.data();
    fock_in.hcore = state.hcore_ri.data();
    fock_in.raw_coulomb_all = state.raw_coulomb_all.data();
    const auto fock_out =
        cabs_aot::run_extended_df_fock_cpu(n_occ_full, n_ext, n_aux_jk, fock_in, fock_arena.data(),
                                           fock_arena.size(), &detail::dispatch_smooth_gemm);
    mean_field_work += cabs_aot::extended_df_fock_contraction_work(n_occ_full, n_ext, n_aux_jk);
    fock_ri.assign(fock_out.fock, fock_out.fock + n_ri * n_ri);
    exchange_ri.assign(fock_out.exchange, fock_out.exchange + n_ri * n_ri);
  }
  f12::validate_and_symmetrize_extended_df_fock_cpu(
      fock_ri, n_ri, n_occ_full, state.orbital_energies_obs, state.jk_metric_condition_number);

  f12::CabsSinglesResult cabs_res{};
  std::vector<double> cabs_singles_forces;
  const bool need_low_order_forces = options.compute_forces && !options.skip_low_order_forces;
  if (f12_active) {
#if GENERATIVEQC_HAS_CUDA
    if (cuda_ctx != nullptr) {
      cabs_res = f12::cuda_ops::solve_cabs_singles_ctx_cuda(cuda_ctx, n_occ_full, n_ri, fock_ri,
                                                            need_low_order_forces, plan);
    } else
#endif
    {
      cabs_res =
          f12::solve_cabs_singles_cpu(n_occ_full, n_ri, fock_ri, need_low_order_forces, plan);
    }
    mean_field_work += cabs_res.contraction_work;
    timing.cabs_singles_sec += elapsed_sec(t_cabs0, Clock::now());
    if (need_low_order_forces) {
      const auto t_cphf0 = Clock::now();
      f12::MolecularF12RiCotangents cabs_cot(n_occ_full, n_ri, n_aux);
      cabs_cot.bar_fock = cabs_res.bar_fock;
      cabs_singles_forces = session.pullback_forces(cabs_cot, mean_field_work);
      timing.reverse_cphf_sec += elapsed_sec(t_cphf0, Clock::now());
    } else if (options.compute_forces) {
      cabs_singles_forces.assign(ncoord, 0.0);
    }
  } else {
    timing.cabs_singles_sec += elapsed_sec(t_cabs0, Clock::now());
    if (options.compute_forces) {
      cabs_singles_forces.assign(ncoord, 0.0);
    }
  }
  const auto t_dom0 = Clock::now();

  // Canonical active-occupied and virtual orbital energies.
  const std::vector<std::size_t> active_occ = occ_space.active_indices;
  std::vector<std::size_t> vir_full(n_vir, 0);
  std::vector<double> eps_act(n_act, 0.0);
  std::vector<double> eps_vir(n_vir, 0.0);
  for (std::size_t i = 0; i < n_act; ++i) {
    eps_act[i] = fock_ri[active_occ[i] * n_ri + active_occ[i]];
  }
  for (std::size_t a = 0; a < n_vir; ++a) {
    vir_full[a] = n_occ_full + a;
    eps_vir[a] = fock_ri[vir_full[a] * n_ri + vir_full[a]];
  }

  // 3. Optional Pipek-Mezey active occupied localization L_act = C_act * U_loc.
  std::vector<double> c_act(n_obs_ao * n_act, 0.0);
  for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
    for (std::size_t i = 0; i < n_act; ++i) {
      c_act[mu * n_act + i] = state.mo_coefficients_obs[mu * n_mo_full + active_occ[i]];
    }
  }
  const bool localized_occupied = options.localize_occupied && (n_act > 1);
  std::vector<double> u_loc(n_act * n_act, 0.0);
  for (std::size_t i = 0; i < n_act; ++i) u_loc[i * n_act + i] = 1.0;
  std::vector<double> l_act = c_act;
  std::optional<PipekMezeyResult> pm_res;
  if (localized_occupied) {
    pm_res = localize_pipek_mezey_mulliken(obs_system, c_act, state.obs_overlap, n_act, 1.0e-12,
                                           400, {}, plan);
    u_loc = pm_res->rotation;
    l_act = pm_res->localized_occ;
  }

  std::vector<double> u_full(n_occ_full * n_occ_full, 0.0);
  for (std::size_t i = 0; i < n_occ_full; ++i) u_full[i * n_occ_full + i] = 1.0;
  for (std::size_t i = 0; i < n_act; ++i) {
    u_full[active_occ[i] * n_occ_full + active_occ[i]] = 0.0;
  }
  for (std::size_t i = 0; i < n_act; ++i) {
    for (std::size_t k = 0; k < n_act; ++k) {
      u_full[active_occ[i] * n_occ_full + active_occ[k]] = u_loc[i * n_act + k];
    }
  }
  std::vector<double> r_ri(n_ri * n_ri, 0.0);
  for (std::size_t i = 0; i < n_occ_full; ++i) {
    for (std::size_t k = 0; k < n_occ_full; ++k) r_ri[i * n_ri + k] = u_full[i * n_occ_full + k];
  }
  for (std::size_t p = n_occ_full; p < n_ri; ++p) r_ri[p * n_ri + p] = 1.0;

  // Block-sparse occupied-frame rotations: R_ri = diag(U_full, I) only mixes indices
  // [0..n_occ_full), leaving virtual and CABS indices untouched.
  auto rot_ri_mat = [&](const std::vector<double>& a) -> std::vector<double> {
    if (!localized_occupied) return a;
    std::vector<double> out = a;
    std::vector<double> top_rot(n_occ_full * n_ri, 0.0);
    tensor::cpu_gemm('T', 'N', n_occ_full, n_ri, n_occ_full, u_full.data(), a.data(),
                     top_rot.data(), 1.0, 0.0, plan);
    std::copy(top_rot.begin(), top_rot.end(), out.begin());
    std::vector<double> left_in(n_ri * n_occ_full, 0.0), left_rot(n_ri * n_occ_full, 0.0);
    for (std::size_t p = 0; p < n_ri; ++p) {
      std::copy_n(out.data() + p * n_ri, n_occ_full, left_in.data() + p * n_occ_full);
    }
    tensor::cpu_gemm('N', 'N', n_ri, n_occ_full, n_occ_full, left_in.data(), u_full.data(),
                     left_rot.data(), 1.0, 0.0, plan);
    for (std::size_t p = 0; p < n_ri; ++p) {
      std::copy_n(left_rot.data() + p * n_occ_full, n_occ_full, out.data() + p * n_ri);
    }
    return out;
  };
  // Per-aux-row sparse/dense active occupied frame rotation (zero huge flat allocations; O(N^3)
  // when orb_aux_mark is supplied so only O(1) active orbitals per aux function are formed).
  auto rot_by_occ = [&](const std::vector<std::vector<double>>& src,
                        const std::vector<std::vector<unsigned char>>* orb_aux_mark_ptr =
                            nullptr) -> std::vector<std::vector<double>> {
    if (!localized_occupied || src.empty()) return src;
    const std::size_t n_slice = n_aux * n_ri;
    if (orb_aux_mark_ptr != nullptr) {
      std::vector<std::vector<double>> dst(n_occ_full);
      for (std::size_t o = 0; o < n_act; ++o) {
        dst[active_occ[o]].assign(n_slice, 0.0);
      }
      std::vector<double> src_p(n_act * n_ri, 0.0);
      std::vector<double> src_po(n_act * n_act, 0.0), mid_po(n_act * n_act, 0.0);
      std::vector<double> u_sub, dst_p;
      std::vector<std::size_t> orbs_p;
      orbs_p.reserve(n_act);
      for (std::size_t p = 0; p < n_aux; ++p) {
        orbs_p.clear();
        for (std::size_t o = 0; o < n_act; ++o) {
          if ((*orb_aux_mark_ptr)[o][p]) orbs_p.push_back(o);
        }
        if (orbs_p.empty()) continue;
        const std::size_t k_p = orbs_p.size();
        for (std::size_t i = 0; i < n_act; ++i) {
          const double* sp = src[active_occ[i]].data() + p * n_ri;
          std::copy_n(sp, n_ri, src_p.data() + i * n_ri);
          for (std::size_t j = 0; j < n_act; ++j) {
            src_po[i * n_act + j] = sp[active_occ[j]];
          }
        }
        tensor::cpu_gemm('N', 'N', n_act, n_act, n_act, src_po.data(), u_loc.data(), mid_po.data(),
                         1.0, 0.0, plan);
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j = 0; j < n_act; ++j) {
            src_p[i * n_ri + active_occ[j]] = mid_po[i * n_act + j];
          }
        }
        u_sub.resize(n_act * k_p);
        for (std::size_t c = 0; c < k_p; ++c) {
          const std::size_t o = orbs_p[c];
          for (std::size_t i = 0; i < n_act; ++i) u_sub[i * k_p + c] = u_loc[i * n_act + o];
        }
        dst_p.assign(k_p * n_ri, 0.0);
        tensor::cpu_gemm('T', 'N', k_p, n_ri, n_act, u_sub.data(), src_p.data(), dst_p.data(), 1.0,
                         0.0, plan);
        for (std::size_t c = 0; c < k_p; ++c) {
          std::copy_n(dst_p.data() + c * n_ri, n_ri, dst[active_occ[orbs_p[c]]].data() + p * n_ri);
        }
      }
      return dst;
    }
    std::vector<std::vector<double>> dst(n_occ_full, std::vector<double>(n_slice, 0.0));
    std::vector<double> mid_p(n_occ_full * n_ri, 0.0), dst_p(n_occ_full * n_ri, 0.0);
    std::vector<double> src_o(n_occ_full * n_occ_full, 0.0), mid_o(n_occ_full * n_occ_full, 0.0);
    for (std::size_t p = 0; p < n_aux; ++p) {
      for (std::size_t i = 0; i < n_occ_full; ++i) {
        const double* sp = src[i].data() + p * n_ri;
        std::copy_n(sp, n_ri, mid_p.data() + i * n_ri);
        std::copy_n(sp, n_occ_full, src_o.data() + i * n_occ_full);
      }
      tensor::cpu_gemm('N', 'N', n_occ_full, n_occ_full, n_occ_full, src_o.data(), u_full.data(),
                       mid_o.data(), 1.0, 0.0, plan);
      for (std::size_t i = 0; i < n_occ_full; ++i) {
        std::copy_n(mid_o.data() + i * n_occ_full, n_occ_full, mid_p.data() + i * n_ri);
      }
      tensor::cpu_gemm('T', 'N', n_occ_full, n_ri, n_occ_full, u_full.data(), mid_p.data(),
                       dst_p.data(), 1.0, 0.0, plan);
      for (std::size_t k = 0; k < n_occ_full; ++k) {
        std::copy_n(dst_p.data() + k * n_ri, n_ri, dst[k].data() + p * n_ri);
      }
    }
    return dst;
  };
  auto rot_obs_3c = [&](const std::vector<double>& x_can) -> std::vector<double> {
    if (!localized_occupied || x_can.empty()) return x_can;
    std::vector<double> out = x_can;
    const std::size_t mm = n_mo_full * n_mo_full;
    std::vector<double> top_rot(n_occ_full * n_mo_full, 0.0);
    std::vector<double> left_in(n_mo_full * n_occ_full, 0.0), left_rot(n_mo_full * n_occ_full, 0.0);
    for (std::size_t a = 0; a < n_aux; ++a) {
      double* op = out.data() + a * mm;
      tensor::cpu_gemm('T', 'N', n_occ_full, n_mo_full, n_occ_full, u_full.data(),
                       x_can.data() + a * mm, top_rot.data(), 1.0, 0.0, plan);
      std::copy(top_rot.begin(), top_rot.end(), op);
      for (std::size_t p = 0; p < n_mo_full; ++p) {
        std::copy_n(op + p * n_mo_full, n_occ_full, left_in.data() + p * n_occ_full);
      }
      tensor::cpu_gemm('N', 'N', n_mo_full, n_occ_full, n_occ_full, left_in.data(), u_full.data(),
                       left_rot.data(), 1.0, 0.0, plan);
      for (std::size_t p = 0; p < n_mo_full; ++p) {
        std::copy_n(left_rot.data() + p * n_occ_full, n_occ_full, op + p * n_mo_full);
      }
    }
    return out;
  };

  const bool use_pair_compressed_ri = use_pair_screened_lmp2 && f12_active && localized_occupied &&
                                      options.enable_local_fitting && options.enable_local_cabs;
  const std::vector<double> fock_rot = rot_ri_mat(fock_ri);
  const std::vector<double> exch_rot = rot_ri_mat(exchange_ri);
  const std::vector<double> b_mo_rot =
      (options.include_ccsd &&
       (!use_sparse_cc || options.triples_model != SmoothTriplesModel::None))
          ? rot_obs_3c(b_mo_corr)
          : std::vector<double>{};
  const bool need_obs_3c_rot =
      options.include_ccsd && f12_cc_active && !(use_pair_compressed_ri && use_sparse_cc);
  const std::vector<double> fit_coul_obs_rot =
      need_obs_3c_rot ? rot_obs_3c(fit_coul_obs) : std::vector<double>{};
  const std::vector<double> raw_coul_obs_rot =
      need_obs_3c_rot ? rot_obs_3c(raw_coul_obs) : std::vector<double>{};

  std::vector<double> f_oo_act(oo, 0.0);
  for (std::size_t i = 0; i < n_act; ++i) {
    for (std::size_t j = 0; j < n_act; ++j) {
      f_oo_act[i * n_act + j] = fock_rot[active_occ[i] * n_ri + active_occ[j]];
    }
  }

  // 4. Occupied Mulliken atomic populations and smooth pair-local domain operators.
  const std::vector<std::size_t> obs_ao_atoms = build_ao_atom_map(obs_system);
  const std::vector<std::size_t> cabs_ao_atoms = build_ao_atom_map(cabs_system);
  const std::vector<std::size_t> aux_atoms = build_ao_atom_map(df_aux_system);
  std::vector<std::size_t> ri_ao_atoms = obs_ao_atoms;
  ri_ao_atoms.insert(ri_ao_atoms.end(), cabs_ao_atoms.begin(), cabs_ao_atoms.end());

  std::vector<double> s_l_act(n_obs_ao * n_act, 0.0);
  tensor::cpu_gemm('N', 'N', n_obs_ao, n_act, n_obs_ao, state.obs_overlap.data(), l_act.data(),
                   s_l_act.data(), 1.0, 0.0, plan);
  std::vector<double> d_atom(n_act * n_atoms, 0.0);
  for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
    const std::size_t atom_mu = obs_ao_atoms[mu];
    for (std::size_t i = 0; i < n_act; ++i) {
      d_atom[i * n_atoms + atom_mu] += l_act[mu * n_act + i] * s_l_act[mu * n_act + i];
    }
  }
  // Augment RI/DF/CABS atom scores with smooth bounded bonded-neighbor overlap
  //   d_ri_atom[i, A] = d_atom[i, A] + s / (1 + s / tau),
  //   s[i, A] = sum_{B != A} d_atom[i, B]^2 * sum_{mu in B, nu in A} S_obs[mu, nu]^2
  // so symmetry-nodal orbitals (e.g. O 2p_z lone pairs or pi bonds with zero OBS Mulliken overlap
  // onto bonded s-only H atoms) smoothly include directly bonded atoms' DF-aux and CABS functions
  // while preserving exponential spatial decay (zero domain inflation on distant fragments).
  std::vector<double> d_ri_atom = d_atom;
  std::vector<double> g_atom_off;
  std::vector<double> nbr_s_atom;
  RiDomainOverlapContext ri_dom_ctx{};
  if (n_atoms > 1 && (options.enable_local_fitting || (f12_active && options.enable_local_cabs))) {
    g_atom_off.assign(n_atoms * n_atoms, 0.0);
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      const std::size_t b = obs_ao_atoms[mu];
      for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
        const std::size_t a = obs_ao_atoms[nu];
        if (a == b) continue;
        const double sv = state.obs_overlap[mu * n_obs_ao + nu];
        g_atom_off[b * n_atoms + a] += sv * sv;
      }
    }
    nbr_s_atom.assign(n_act * n_atoms, 0.0);
    constexpr double kNbrDomainOverlapTau = 0.012;
    constexpr double kDPosEps = 1.0e-5;
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t a = 0; a < n_atoms; ++a) {
        double s = 0.0;
        for (std::size_t b = 0; b < n_atoms; ++b) {
          if (b == a) continue;
          const double dib = d_atom[i * n_atoms + b];
          const double gba = g_atom_off[b * n_atoms + a];
          s += dib * dib * gba * gba;
        }
        nbr_s_atom[i * n_atoms + a] = s;
        const double d = d_atom[i * n_atoms + a];
        const double d_pos = 0.5 * (d + std::hypot(d, kDPosEps));
        d_ri_atom[i * n_atoms + a] = d_pos + s / (1.0 + s / kNbrDomainOverlapTau);
      }
    }
    ri_dom_ctx.active = true;
    ri_dom_ctx.d_atom = &d_atom;
    ri_dom_ctx.g_atom_off = &g_atom_off;
    ri_dom_ctx.nbr_s_atom = &nbr_s_atom;
  }

  // Precompute C_cabs [n_ri_ao, n_cabs] and S_ri * C_cabs once for all pairs.
  std::vector<double> c_cabs(n_ri_ao * n_cabs, 0.0);
  std::vector<double> s_c_cabs(n_ri_ao * n_cabs, 0.0);
  if (n_cabs > 0 && !c_ri.empty() && !s_ri.empty()) {
    for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
      for (std::size_t x = 0; x < n_cabs; ++x) {
        c_cabs[mu * n_cabs + x] = c_ri[mu * n_ri + n_mo_full + x];
      }
    }
    tensor::cpu_gemm('N', 'N', n_ri_ao, n_cabs, n_ri_ao, s_ri.data(), c_cabs.data(),
                     s_c_cabs.data(), 1.0, 0.0, plan);
  }

  std::vector<int> occ_to_act(n_occ_full, -1);
  for (std::size_t i = 0; i < n_act; ++i) occ_to_act[active_occ[i]] = static_cast<int>(i);

  const std::size_t n_pairs = n_act * (n_act + 1) / 2;
  auto pair_id = [&](std::size_t i, std::size_t j) -> std::size_t {
    if (i > j) std::swap(i, j);
    return i * n_act - (i * (i - 1)) / 2 + (j - i);
  };

  std::vector<double> w_pair(n_pairs, 1.0);
  std::vector<double> dw_pair_ds(n_pairs, 0.0);
  std::vector<LocalFitPairOp> fit_ops(n_pairs);
  std::vector<LocalCabsPairOp> cabs_ops(n_pairs);
  std::vector<SmoothRiPairProj> pair_proj(use_pair_compressed_ri ? n_pairs : 0);
  std::vector<PairProjectedBlocks> pair_blocks(n_pairs);

  // Reusable AOT namespaces; arenas are allocated after Pass 2 so compressed pair-local RI runs
  // allocate O(1)-sized pair workspaces instead of global O(N^3..N^4) arenas.
  namespace lf12 = smooth_local_f12_aot;
  namespace pair_aot = generativeqc::f12::mp2_pair_generated;
  namespace sp_aot = generativeqc::cc::smooth_spatial_aot;
  const std::size_t occ_dim_lf = std::max<std::size_t>(2, n_occ_full);
  const std::size_t vir_dim_lf = std::max<std::size_t>(1, n_vir);

  // Smooth C2 PAO virtual projectors F_pao[pid] from U_v = S_obs^{1/2} C_vir (#3621 §3a),
  // and exact O(1)-rank smooth RI projector bases U = S^{1/2} C (#3621 §4).
  std::vector<double> c_vir_obs(n_obs_ao * n_vir, 0.0);
  tensor::CpuSymmetricEigenResult s_obs_eig{};
  std::vector<double> s_obs_half;
  std::vector<double> u_v_pao;
  std::vector<double> sp_arena;
  std::vector<std::vector<double>> w_pao_ao(options.enable_pao_domain ? n_pairs : 0);
  std::vector<std::vector<double>> f_pao(
      options.enable_pao_domain ? n_pairs : 0,
      options.enable_pao_domain ? std::vector<double>(vv, 0.0) : std::vector<double>{});
  std::vector<tensor::CpuSymmetricEigenResult> a_pao_eigs(options.enable_pao_domain ? n_pairs : 0);
  double sum_pao_rank = 0.0, min_pao_rank = static_cast<double>(n_vir);
  if (options.enable_pao_domain || use_pair_compressed_ri) {
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        c_vir_obs[mu * n_vir + a] = state.mo_coefficients_obs[mu * n_mo_full + (n_occ_full + a)];
      }
    }
    s_obs_eig = tensor::cpu_symmetric_eigen(state.obs_overlap, n_obs_ao, plan);
    s_obs_half.assign(n_obs_ao * n_obs_ao, 0.0);
    std::vector<double> vs(n_obs_ao * n_obs_ao, 0.0);
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t k = 0; k < n_obs_ao; ++k) {
        const double sk = s_obs_eig.values[k] > 1.0e-14 ? std::sqrt(s_obs_eig.values[k]) : 0.0;
        vs[mu * n_obs_ao + k] = s_obs_eig.vectors[mu * n_obs_ao + k] * sk;
      }
    }
    tensor::cpu_gemm('N', 'T', n_obs_ao, n_obs_ao, n_obs_ao, vs.data(), s_obs_eig.vectors.data(),
                     s_obs_half.data(), 1.0, 0.0, plan);
    u_v_pao.assign(n_obs_ao * n_vir, 0.0);
    tensor::cpu_gemm('N', 'N', n_obs_ao, n_vir, n_obs_ao, s_obs_half.data(), c_vir_obs.data(),
                     u_v_pao.data(), 1.0, 0.0, plan);
    if (options.enable_pao_domain) {
      const std::size_t sp_arena_sz =
          std::max(sp_aot::smooth_spatial_pao_gram_arena_elements(n_obs_ao, n_vir),
                   sp_aot::smooth_spatial_pao_gram_vjp_arena_elements(n_obs_ao, n_vir));
      sp_arena.assign(sp_arena_sz, 0.0);
    }
  }
  tensor::CpuSymmetricEigenResult s_ri_eig{};
  std::vector<double> s_ri_half;
  std::vector<double> c_occ_rot;
  std::vector<double> u_occ_ri;
  std::vector<double> u_cabs_ri;
  RiProjBasisContext ri_proj_ctx{};
  if (use_pair_compressed_ri) {
    c_occ_rot.assign(n_obs_ao * n_occ_full, 0.0);
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t o = 0; o < n_occ_full; ++o) {
        c_occ_rot[mu * n_occ_full + o] =
            (occ_to_act[o] >= 0) ? l_act[mu * n_act + static_cast<std::size_t>(occ_to_act[o])]
                                 : state.mo_coefficients_obs[mu * n_mo_full + o];
      }
    }
    u_occ_ri.assign(n_obs_ao * n_occ_full, 0.0);
    tensor::cpu_gemm('N', 'N', n_obs_ao, n_occ_full, n_obs_ao, s_obs_half.data(), c_occ_rot.data(),
                     u_occ_ri.data(), 1.0, 0.0, plan);
    s_ri_eig = tensor::cpu_symmetric_eigen(s_ri, n_ri_ao, plan);
    s_ri_half.assign(n_ri_ao * n_ri_ao, 0.0);
    std::vector<double> vs_ri(n_ri_ao * n_ri_ao, 0.0);
    for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
      for (std::size_t k = 0; k < n_ri_ao; ++k) {
        const double sk = s_ri_eig.values[k] > 1.0e-14 ? std::sqrt(s_ri_eig.values[k]) : 0.0;
        vs_ri[mu * n_ri_ao + k] = s_ri_eig.vectors[mu * n_ri_ao + k] * sk;
      }
    }
    tensor::cpu_gemm('N', 'T', n_ri_ao, n_ri_ao, n_ri_ao, vs_ri.data(), s_ri_eig.vectors.data(),
                     s_ri_half.data(), 1.0, 0.0, plan);
    u_cabs_ri.assign(n_ri_ao * n_cabs, 0.0);
    if (n_cabs > 0) {
      tensor::cpu_gemm('N', 'N', n_ri_ao, n_cabs, n_ri_ao, s_ri_half.data(), c_cabs.data(),
                       u_cabs_ri.data(), 1.0, 0.0, plan);
    }
    ri_proj_ctx.active = true;
    ri_proj_ctx.s_obs_eig = &s_obs_eig;
    ri_proj_ctx.s_obs_half = &s_obs_half;
    ri_proj_ctx.c_occ_rot = &c_occ_rot;
    ri_proj_ctx.c_vir = &c_vir_obs;
    ri_proj_ctx.s_ri_eig = &s_ri_eig;
    ri_proj_ctx.s_ri_half = &s_ri_half;
    ri_proj_ctx.c_cabs = &c_cabs;
  }

  double sum_w_pair = 0.0, min_w_pair = 1.0;
  double sum_fit_rank = 0.0, min_fit_rank = static_cast<double>(n_aux);
  double sum_cabs_rank = 0.0, min_cabs_rank = static_cast<double>(n_cabs);
  std::vector<std::pair<std::size_t, std::size_t>> active_pair_ij;
  std::vector<std::size_t> active_pids;
  std::vector<std::vector<std::size_t>> active_pair_nbrs(n_act);
  active_pair_ij.reserve(n_pairs);
  active_pids.reserve(n_pairs);

  for (std::size_t i = 0; i < n_act; ++i) {
    for (std::size_t j = i; j < n_act; ++j) {
      const std::size_t pid = pair_id(i, j);
      const bool diag = (i == j);
      if (!diag && options.enable_pair_screening) {
        double s_ij = 0.0;
        for (std::size_t a = 0; a < n_atoms; ++a) {
          s_ij += d_atom[i * n_atoms + a] * d_atom[j * n_atoms + a];
        }
        w_pair[pid] = quintic_smoothstep(s_ij, options.pair_lo, options.pair_hi);
        dw_pair_ds[pid] = quintic_smoothstep_deriv(s_ij, options.pair_lo, options.pair_hi);
      }
      sum_w_pair += w_pair[pid];
      min_w_pair = std::min(min_w_pair, w_pair[pid]);
      if (w_pair[pid] > 0.0) {
        active_pids.push_back(pid);
        active_pair_ij.emplace_back(i, j);
        active_pair_nbrs[i].push_back(j);
        if (!diag) active_pair_nbrs[j].push_back(i);
      } else if (use_pair_screened_lmp2) {
        // Screened pair (w_pair == 0): identically decoupled from PAO, fit, CABS, MP2, and CC.
        continue;
      }

      // Pair-local smooth PAO virtual domain projector F_pao[pid].
      if (!options.enable_pao_domain) {
        sum_pao_rank += static_cast<double>(n_vir);
      } else {
        w_pao_ao[pid].assign(n_obs_ao, 1.0);
        std::vector<double> w_a(n_atoms, 1.0);
        for (std::size_t a = 0; a < n_atoms; ++a) {
          const double wi =
              quintic_smoothstep(d_atom[i * n_atoms + a], options.pao_lo, options.pao_hi);
          const double wj =
              diag ? wi
                   : quintic_smoothstep(d_atom[j * n_atoms + a], options.pao_lo, options.pao_hi);
          w_a[a] = wi + wj - wi * wj;
        }
        for (std::size_t mu = 0; mu < n_obs_ao; ++mu) w_pao_ao[pid][mu] = w_a[obs_ao_atoms[mu]];
        std::vector<std::size_t> act_pao_ao;
        std::vector<double> w_pao_sub;
        act_pao_ao.reserve(n_obs_ao);
        w_pao_sub.reserve(n_obs_ao);
        for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
          if (w_pao_ao[pid][mu] > 0.0) {
            act_pao_ao.push_back(mu);
            w_pao_sub.push_back(w_pao_ao[pid][mu]);
          }
        }
        std::vector<double> a_mat(vv, 0.0);
        const std::size_t d_pao = act_pao_ao.size();
        if (d_pao > 0) {
          std::vector<double> u_sub(d_pao * n_vir, 0.0);
          for (std::size_t u = 0; u < d_pao; ++u) {
            std::copy_n(u_v_pao.data() + act_pao_ao[u] * n_vir, n_vir, u_sub.data() + u * n_vir);
          }
          sp_aot::smooth_spatial_pao_gram_Inputs gin{u_sub.data(), w_pao_sub.data()};
          const auto gout = sp_aot::run_smooth_spatial_pao_gram_cpu(
              d_pao, n_vir, gin, sp_arena.data(), sp_arena.size(), &detail::dispatch_smooth_gemm);
          total_work += sp_aot::smooth_spatial_pao_gram_contraction_work(d_pao, n_vir);
          a_mat.assign(gout.gram, gout.gram + vv);
        }
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = a + 1; b < n_vir; ++b) {
            const double s = 0.5 * (a_mat[a * n_vir + b] + a_mat[b * n_vir + a]);
            a_mat[a * n_vir + b] = s;
            a_mat[b * n_vir + a] = s;
          }
        }
        double pao_rank = 0.0;
        if (!options.use_pao_spectral_quintic) {
          f_pao[pid] = std::move(a_mat);
          for (std::size_t a = 0; a < n_vir; ++a) pao_rank += f_pao[pid][a * n_vir + a];
        } else {
          a_pao_eigs[pid] = tensor::cpu_symmetric_eigen(std::move(a_mat), n_vir, plan);
          std::vector<double> vw(vv, 0.0);
          for (std::size_t p = 0; p < n_vir; ++p) {
            const double fp = quintic_smoothstep(a_pao_eigs[pid].values[p], options.pao_spec_lo,
                                                 options.pao_spec_hi);
            pao_rank += fp;
            for (std::size_t a = 0; a < n_vir; ++a) {
              vw[a * n_vir + p] = a_pao_eigs[pid].vectors[a * n_vir + p] * fp;
            }
          }
          tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, vw.data(), a_pao_eigs[pid].vectors.data(),
                           f_pao[pid].data(), 1.0, 0.0, plan);
        }
        sum_pao_rank += pao_rank;
        min_pao_rank = std::min(min_pao_rank, pao_rank);
      }

      // Pair-local correlation fitting weights.
      std::vector<double> w_fit_aux(n_aux, 1.0);
      if (options.enable_local_fitting) {
        std::vector<double> w_a(n_atoms, 1.0);
        for (std::size_t a = 0; a < n_atoms; ++a) {
          const double wi =
              quintic_smoothstep(d_ri_atom[i * n_atoms + a], options.fit_lo, options.fit_hi);
          const double wj =
              diag ? wi
                   : quintic_smoothstep(d_ri_atom[j * n_atoms + a], options.fit_lo, options.fit_hi);
          w_a[a] = wi + wj - wi * wj;
        }
        for (std::size_t p = 0; p < n_aux; ++p) w_fit_aux[p] = w_a[aux_atoms[p]];
      }
      fit_ops[pid] = build_local_fit_pair_op(j_corr, n_aux, w_fit_aux, options.fit_gamma,
                                             options.enable_local_fitting, plan);
      sum_fit_rank += fit_ops[pid].effective_rank;
      min_fit_rank = std::min(min_fit_rank, fit_ops[pid].effective_rank);
    }
  }

  // Pass 2: Build pair-local O(1)-rank smooth RI projectors (or CABS+ projectors) and precomputed
  // AO-factorized operator & per-orbital slice caches, then build projected RI blocks.
  f12_proj_detail::RiAoBasisCache ri_ao_basis{};
  f12_proj_detail::RiMatAoCache fock_ao_cache{};
  f12_proj_detail::RiMatAoCache exch_ao_cache{};
  f12_proj_detail::RiSliceAoCache ri_slice_cache{};
  if (use_pair_compressed_ri) {
    ri_ao_basis = f12_proj_detail::build_ri_ao_basis_cache(
        u_occ_ri, u_v_pao, u_cabs_ri, n_obs_ao, n_ri_ao, n_occ_full, n_vir, n_cabs, plan);
    fock_ao_cache = f12_proj_detail::build_ri_mat_ao_cache(fock_rot, ri_ao_basis, plan);
    exch_ao_cache = f12_proj_detail::build_ri_mat_ao_cache(exch_rot, ri_ao_basis, plan);
  }
  const bool track_sparse_aux_rot =
      use_pair_compressed_ri ||
      (use_pair_screened_lmp2 && localized_occupied && options.enable_local_fitting && !f12_active);
  std::vector<std::vector<unsigned char>> orb_aux_mark(
      track_sparse_aux_rot ? n_act : 0,
      track_sparse_aux_rot ? std::vector<unsigned char>(n_aux, 0) : std::vector<unsigned char>{});
  std::vector<std::vector<unsigned char>> orb_obs_ao_mark(
      use_pair_compressed_ri ? n_act : 0, use_pair_compressed_ri
                                              ? std::vector<unsigned char>(n_obs_ao, 0)
                                              : std::vector<unsigned char>{});
  std::vector<std::vector<unsigned char>> orb_ri_ao_mark(
      use_pair_compressed_ri ? n_act : 0, use_pair_compressed_ri
                                              ? std::vector<unsigned char>(n_ri_ao, 0)
                                              : std::vector<unsigned char>{});
  bool any_global_fit_ri = false;

  for (std::size_t i = 0; i < n_act; ++i) {
    for (std::size_t j = i; j < n_act; ++j) {
      const std::size_t pid = pair_id(i, j);
      if (use_pair_screened_lmp2 && w_pair[pid] == 0.0) continue;
      const bool diag = (i == j);

      std::vector<double> w_a(n_atoms, 1.0);
      std::vector<double> w_ri(n_ri_ao, 1.0);
      if (f12_active && options.enable_local_cabs) {
        for (std::size_t a = 0; a < n_atoms; ++a) {
          const double wi =
              quintic_smoothstep(d_ri_atom[i * n_atoms + a], options.cabs_lo, options.cabs_hi);
          const double wj = diag ? wi
                                 : quintic_smoothstep(d_ri_atom[j * n_atoms + a], options.cabs_lo,
                                                      options.cabs_hi);
          w_a[a] = wi + wj - wi * wj;
        }
        for (std::size_t mu = 0; mu < n_ri_ao; ++mu) w_ri[mu] = w_a[ri_ao_atoms[mu]];
      }

      if (use_pair_compressed_ri) {
        std::vector<double> w_obs(n_obs_ao, 1.0);
        for (std::size_t mu = 0; mu < n_obs_ao; ++mu) w_obs[mu] = w_a[obs_ao_atoms[mu]];
        const std::vector<std::size_t> fixed_occ =
            diag ? std::vector<std::size_t>{active_occ[i]}
                 : std::vector<std::size_t>{active_occ[i], active_occ[j]};
        auto& proj = pair_proj[pid];
        proj.active = true;
        proj.occ = f12_proj_detail::build_smooth_projector_op(
            u_occ_ri, n_obs_ao, n_occ_full, w_obs, fixed_occ, true, plan, &ri_ao_basis.p_ao[0]);
        proj.vir = f12_proj_detail::build_smooth_projector_op(u_v_pao, n_obs_ao, n_vir, w_obs, {},
                                                              true, plan, &ri_ao_basis.p_ao[1]);
        proj.cabs = f12_proj_detail::build_smooth_projector_op(u_cabs_ri, n_ri_ao, n_cabs, w_ri, {},
                                                               true, plan, &ri_ao_basis.p_ao[2]);
        proj.local_i = proj.occ.use_global ? active_occ[i] : 0;
        proj.local_j = proj.occ.use_global ? active_occ[j] : (diag ? 0 : 1);
        sum_cabs_rank += proj.cabs.effective_rank;
        min_cabs_rank = std::min(min_cabs_rank, proj.cabs.effective_rank);

        const auto& fop = fit_ops[pid];
        if (fop.use_global_fit) any_global_fit_ri = true;
        auto mark_orb = [&](std::size_t o) {
          if (fop.use_global_fit) {
            std::fill(orb_aux_mark[o].begin(), orb_aux_mark[o].end(), 1);
          } else {
            for (std::size_t p : fop.active_aux) orb_aux_mark[o][p] = 1;
          }
          for (std::size_t mu : proj.occ.active_ao) orb_obs_ao_mark[o][mu] = 1;
          for (std::size_t mu : proj.vir.active_ao) orb_obs_ao_mark[o][mu] = 1;
          for (std::size_t mu : proj.cabs.active_ao) orb_ri_ao_mark[o][mu] = 1;
        };
        mark_orb(i);
        if (!diag) mark_orb(j);
      } else {
        if (track_sparse_aux_rot) {
          const auto& fop = fit_ops[pid];
          if (fop.use_global_fit) {
            any_global_fit_ri = true;
          } else {
            for (std::size_t p : fop.active_aux) {
              orb_aux_mark[i][p] = 1;
              if (!diag) orb_aux_mark[j][p] = 1;
            }
          }
        }
        cabs_ops[pid] =
            build_local_cabs_pair_op(c_cabs, s_c_cabs, n_ri_ao, n_cabs, w_ri,
                                     f12_active && options.enable_local_cabs, nullptr, plan);
        sum_cabs_rank += cabs_ops[pid].effective_rank;
        min_cabs_rank = std::min(min_cabs_rank, cabs_ops[pid].effective_rank);
      }
    }
  }
  // Rotate RI 3-center slices into localized active occupied frame AFTER Pass 2 so compressed
  // pair-local RI and screened local-fit non-F12 (e.g. local delta_cv) runs skip unused fit_rot
  // and rotate only O(1) active orbitals per aux row.
  const bool sparse_rot_ri = track_sparse_aux_rot && !any_global_fit_ri;
  // Precompute exact triangle-inequality active-occ support vtile_act_occ_pre for compressed
  // cc_f12_v_tile so BOTH raw_coul_rot sparse rotation and vtile/vtile_v share the exact O(1)
  // active occupied list without 3-hop boolean bloat.
  std::vector<std::vector<std::size_t>> vtile_act_occ_pre(
      (use_pair_compressed_ri && options.include_ccsd && f12_cc_active && use_sparse_cc) ? n_pairs
                                                                                         : 0);
  std::vector<std::vector<unsigned char>> orb_aux_mark_coul;
  if (use_pair_compressed_ri && options.include_ccsd && f12_cc_active && use_sparse_cc) {
    const auto& tc_ref = session.obs_three_center_corr();
    std::vector<std::vector<std::size_t>> tc_nbrs(n_obs_ao);
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t nu = mu; nu < n_obs_ao; ++nu) {
        const double* ptr = tc_ref.data() + (mu * n_obs_ao + nu) * n_aux;
        double mmax = 0.0;
        for (std::size_t s = 0; s < n_aux; ++s) mmax = std::max(mmax, std::abs(ptr[s]));
        if (mmax > 1.0e-11) {
          tc_nbrs[mu].push_back(nu);
          if (nu != mu) tc_nbrs[nu].push_back(mu);
        }
      }
    }
    std::vector<double> c_oq, c_vq, r_max(n_obs_ao, 0.0), sr_norm(n_obs_ao, 0.0);
    for (std::size_t p_idx = 0; p_idx < active_pids.size(); ++p_idx) {
      const std::size_t pid = active_pids[p_idx];
      const auto [pi, pj] = active_pair_ij[p_idx];
      const auto& fop = fit_ops[pid];
      const auto& proj = pair_proj[pid];
      const std::size_t ro = proj.r_occ(), rv = proj.r_vir();
      auto& act_v = vtile_act_occ_pre[pid];
      if (proj.occ.use_global) {
        act_v.resize(n_act);
        for (std::size_t k = 0; k < n_act; ++k) act_v[k] = k;
        continue;
      }
      c_oq.assign(n_obs_ao * ro, 0.0);
      if (ro > 0) {
        tensor::cpu_gemm('N', 'N', n_obs_ao, ro, n_occ_full, c_occ_rot.data(),
                         proj.occ.q_basis.data(), c_oq.data(), 1.0, 0.0, plan);
      }
      c_vq.assign(n_obs_ao * rv, 0.0);
      if (proj.vir.use_global) {
        c_vq = c_vir_obs;
      } else if (rv > 0) {
        tensor::cpu_gemm('N', 'N', n_obs_ao, rv, n_vir, c_vir_obs.data(), proj.vir.q_basis.data(),
                         c_vq.data(), 1.0, 0.0, plan);
      }
      std::fill(r_max.begin(), r_max.end(), 0.0);
      for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
        double rm = 0.0;
        for (std::size_t t = 0; t < ro; ++t) {
          rm = std::max(rm, std::abs(c_oq[nu * ro + t] * proj.occ.lam[t]));
        }
        for (std::size_t t = 0; t < rv; ++t) {
          const double lv = proj.vir.use_global ? 1.0 : proj.vir.lam[t];
          rm = std::max(rm, std::abs(c_vq[nu * rv + t] * lv));
        }
        r_max[nu] = rm;
      }
      // Exact pair-local triangle-inequality bound using ONLY fop.active_aux (O(1) per pair).
      std::fill(sr_norm.begin(), sr_norm.end(), 0.0);
      const std::size_t m_fit_p = fop.m_aux();
      for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
        const double rnu = r_max[nu];
        if (rnu <= 1.0e-11) continue;
        for (std::size_t mu : tc_nbrs[nu]) {
          const double* ptr = tc_ref.data() + (mu * n_obs_ao + nu) * n_aux;
          double mp = 0.0;
          if (fop.use_global_fit) {
            for (std::size_t s = 0; s < n_aux; ++s) mp = std::max(mp, std::abs(ptr[s]));
          } else {
            for (std::size_t q = 0; q < m_fit_p; ++q) {
              mp = std::max(mp, std::abs(ptr[fop.active_aux[q]]));
            }
          }
          sr_norm[mu] += mp * rnu;
        }
      }
      for (std::size_t k = 0; k < n_act; ++k) {
        bool keep = (k == pi || k == pj);
        if (!keep) {
          const double* qr = proj.occ.q_basis.data() + active_occ[k] * ro;
          for (std::size_t p = 0; p < ro; ++p) {
            if (std::abs(qr[p] * proj.occ.lam[p]) > 1.0e-10) {
              keep = true;
              break;
            }
          }
        }
        if (!keep) {
          double bnd = 0.0;
          for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
            const double lmk = std::abs(l_act[mu * n_act + k]);
            if (lmk > 1.0e-10 && sr_norm[mu] > 0.0) bnd += lmk * sr_norm[mu];
          }
          if (bnd > 1.0e-10) keep = true;
        }
        if (keep) act_v.push_back(k);
      }
    }
  }
  if (sparse_rot_ri) {
    orb_aux_mark_coul = orb_aux_mark;
    if (!vtile_act_occ_pre.empty()) {
      for (std::size_t pid : active_pids) {
        const auto& fop = fit_ops[pid];
        for (std::size_t k : vtile_act_occ_pre[pid]) {
          for (std::size_t p : fop.active_aux) orb_aux_mark_coul[k][p] = 1;
        }
      }
    }
  }
  const auto fit_rot =
      sparse_rot_ri ? std::vector<std::vector<double>>{} : rot_by_occ(state.fit_by_occ);
  const auto raw_coul_rot =
      rot_by_occ(state.raw_coulomb_by_occ, sparse_rot_ri ? &orb_aux_mark_coul : nullptr);
  const auto raw_f12_rot =
      rot_by_occ(state.raw_f12_by_occ, sparse_rot_ri ? &orb_aux_mark : nullptr);
  const auto raw_f12_sq_rot =
      rot_by_occ(state.raw_f12_squared_by_occ, sparse_rot_ri ? &orb_aux_mark : nullptr);
  const auto raw_f12_over_rot =
      rot_by_occ(state.raw_f12_over_coulomb_by_occ, sparse_rot_ri ? &orb_aux_mark : nullptr);
  const auto raw_comm_rot =
      rot_by_occ(state.raw_double_commutator_by_occ, sparse_rot_ri ? &orb_aux_mark : nullptr);

  // Allocate AOT arenas sized to actual max active-pair dimensions when use_pair_compressed_ri.
  std::size_t ar_aux = n_aux, ar_ri = n_ri, ar_mo = n_mo_full, ar_c = c_dim;
  std::size_t ar_occ = occ_dim_lf, ar_vir = vir_dim_lf;
  std::size_t pr_occ = n_occ_full, pr_vir = n_vir, pr_cabs = n_cabs, pr_aux = n_aux;
  if (use_pair_compressed_ri && !active_pids.empty()) {
    ar_aux = 1;
    ar_ri = 1;
    ar_mo = 1;
    ar_c = 1;
    ar_occ = 2;
    ar_vir = 1;
    pr_occ = 1;
    pr_vir = 1;
    pr_cabs = 1;
    pr_aux = 1;
    for (std::size_t pid : active_pids) {
      const std::size_t mf = fit_ops[pid].m_aux();
      const std::size_t ro = pair_proj[pid].r_occ();
      const std::size_t rv = pair_proj[pid].r_vir();
      const std::size_t rc = pair_proj[pid].r_cabs();
      ar_aux = std::max(ar_aux, mf);
      ar_occ = std::max(ar_occ, std::max<std::size_t>(2, ro));
      ar_vir = std::max(ar_vir, std::max<std::size_t>(1, rv));
      ar_c = std::max(ar_c, std::max<std::size_t>(1, rc));
      ar_mo = std::max(ar_mo, ro + rv);
      ar_ri = std::max(ar_ri, ro + rv + rc);
      pr_occ = std::max(pr_occ, ro);
      pr_vir = std::max(pr_vir, rv);
      pr_cabs = std::max(pr_cabs, rc);
      pr_aux = std::max(pr_aux, mf);
    }
  }
  const std::size_t lf12_singles_vir =
      (options.include_ccsd && !use_sparse_cc) ? vir_dim_lf : ar_vir;
  const std::size_t lf12_arena_sz = std::max({
      lf12::pair_local_f12_fit_apply_arena_elements(ar_aux, ar_ri, ar_mo, ar_c, ar_occ, ar_vir),
      lf12::pair_local_f12_fit_apply_vjp_arena_elements(ar_aux, ar_ri, ar_mo, ar_c, ar_occ, ar_vir),
      lf12::pair_local_cabs_project_arena_elements(ar_aux, ar_ri, ar_mo, ar_c, ar_occ, ar_vir),
      lf12::pair_local_cabs_project_vjp_arena_elements(ar_aux, ar_ri, ar_mo, ar_c, ar_occ, ar_vir),
      lf12::pair_local_f12_res_diag_arena_elements(ar_aux, ar_ri, ar_mo, ar_c, ar_occ, ar_vir),
      lf12::pair_local_f12_res_diag_vjp_arena_elements(ar_aux, ar_ri, ar_mo, ar_c, ar_occ, ar_vir),
      lf12::pair_local_f12_res_offdiag_arena_elements(ar_aux, ar_ri, ar_mo, ar_c, ar_occ, ar_vir),
      lf12::pair_local_f12_res_offdiag_vjp_arena_elements(ar_aux, ar_ri, ar_mo, ar_c, ar_occ,
                                                          ar_vir),
      lf12::pair_local_f12b_back_coupling_arena_elements(ar_aux, ar_ri, ar_mo, ar_c, ar_occ,
                                                         ar_vir),
      lf12::pair_local_f12b_back_coupling_vjp_arena_elements(ar_aux, ar_ri, ar_mo, ar_c, ar_occ,
                                                             ar_vir),
      lf12::pair_local_f12_c_energy_diag_arena_elements(ar_aux, ar_ri, ar_mo, ar_c, ar_occ, ar_vir),
      lf12::pair_local_f12_c_energy_diag_vjp_arena_elements(ar_aux, ar_ri, ar_mo, ar_c, ar_occ,
                                                            ar_vir),
      lf12::pair_local_f12_c_energy_offdiag_arena_elements(ar_aux, ar_ri, ar_mo, ar_c, ar_occ,
                                                           ar_vir),
      lf12::pair_local_f12_c_energy_offdiag_vjp_arena_elements(ar_aux, ar_ri, ar_mo, ar_c, ar_occ,
                                                               ar_vir),
      lf12::pair_local_f12_offdiag_fx_arena_elements(ar_aux, ar_ri, ar_mo, ar_c, ar_occ, ar_vir),
      lf12::pair_local_f12_offdiag_fx_vjp_arena_elements(ar_aux, ar_ri, ar_mo, ar_c, ar_occ,
                                                         ar_vir),
      lf12::pair_local_f12_anchored_singles_arena_elements(ar_aux, ar_ri, ar_mo, ar_c, ar_occ,
                                                           lf12_singles_vir),
      lf12::pair_local_f12_anchored_singles_vjp_arena_elements(ar_aux, ar_ri, ar_mo, ar_c, ar_occ,
                                                               lf12_singles_vir),
  });
  std::vector<double> lf12_arena(lf12_arena_sz, 0.0);
  std::size_t pair_arena_sz = 0;
  if (f12_active) {
    pair_arena_sz = std::max(
        pair_arena_sz, pair_aot::mp2_f12_diag_arena_elements(pr_occ, pr_vir, pr_cabs, pr_aux));
    if (pr_occ > 1) {
      pair_arena_sz = std::max(
          pair_arena_sz, pair_aot::mp2_f12_offdiag_arena_elements(pr_occ, pr_vir, pr_cabs, pr_aux));
    }
    if (options.compute_forces) {
      pair_arena_sz = std::max(pair_arena_sz, pair_aot::mp2_f12_diag_vjp_arena_elements(
                                                  pr_occ, pr_vir, pr_cabs, pr_aux));
      if (pr_occ > 1) {
        pair_arena_sz = std::max(pair_arena_sz, pair_aot::mp2_f12_offdiag_vjp_arena_elements(
                                                    pr_occ, pr_vir, pr_cabs, pr_aux));
      }
    }
  }
  std::vector<double> pair_arena(pair_arena_sz, 0.0);

  if (use_pair_compressed_ri) {
    std::vector<std::vector<std::size_t>> aux_unions(n_act), obs_ao_unions(n_act),
        ri_ao_unions(n_act);
    for (std::size_t o = 0; o < n_act; ++o) {
      for (std::size_t p = 0; p < n_aux; ++p) {
        if (orb_aux_mark[o][p]) aux_unions[o].push_back(p);
      }
      for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
        if (orb_obs_ao_mark[o][mu]) obs_ao_unions[o].push_back(mu);
      }
      for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
        if (orb_ri_ao_mark[o][mu]) ri_ao_unions[o].push_back(mu);
      }
    }
    const std::vector<std::vector<double>>* fam_ptrs[6] = {any_global_fit_ri ? &fit_rot : nullptr,
                                                           &raw_coul_rot,
                                                           &raw_f12_rot,
                                                           &raw_f12_sq_rot,
                                                           &raw_f12_over_rot,
                                                           &raw_comm_rot};
    ri_slice_cache = f12_proj_detail::build_ri_slice_ao_cache(
        n_act, n_aux, active_occ, aux_unions, obs_ao_unions, ri_ao_unions, ri_ao_basis, fam_ptrs,
        plan, total_work);
  }
  for (std::size_t i = 0; i < n_act; ++i) {
    for (std::size_t j = i; j < n_act; ++j) {
      const std::size_t pid = pair_id(i, j);
      if (use_pair_screened_lmp2 && w_pair[pid] == 0.0) continue;
      const bool diag = (i == j);
      const bool need_f12_blocks = f12_active && (w_pair[pid] > 0.0);
      const SmoothRiPairProj* pproj = use_pair_compressed_ri ? &pair_proj[pid] : nullptr;
      pair_blocks[pid] = build_pair_projected_blocks(
          i, j, active_occ[i], active_occ[j], diag, f12_active, need_f12_blocks, n_mo_full, n_cabs,
          occ_dim_lf, vir_dim_lf, fit_ops[pid], cabs_ops[pid], pproj, fit_rot, raw_coul_rot,
          raw_f12_rot, raw_f12_sq_rot, raw_f12_over_rot, raw_comm_rot, lf12_arena, plan, total_work,
          use_pair_compressed_ri ? &ri_slice_cache : nullptr,
          use_pair_compressed_ri ? &ri_ao_basis : nullptr);
    }
  }
  timing.domain_and_fit_sec += elapsed_sec(t_dom0, Clock::now());

  // 5. Evaluate pair-local 3C(FIX) blocks (g_pair, c_raw, e_f12_raw, e_f12_uncoupled).
  const auto t_mp20 = Clock::now();
  const std::size_t w_after_dom = total_work;
  std::vector<double> g_full(oo * vv, 0.0);
  std::vector<std::vector<double>> g_raw_pair(use_pair_screened_lmp2 ? n_pairs : 0);
  std::vector<std::vector<double>> g_loc_pair(use_pair_compressed_ri ? n_pairs : 0);
  std::vector<std::vector<double>> c_loc_pair(use_pair_compressed_ri ? n_pairs : 0);
  std::vector<std::vector<double>> inv_gap_loc_pair(use_pair_compressed_ri ? n_pairs : 0);
  std::vector<std::vector<double>> c_raw(
      n_pairs, use_pair_screened_lmp2 ? std::vector<double>{} : std::vector<double>(vv, 0.0));
  std::vector<double> c_sp_raw(f12_active ? (oo * vv) : 0, 0.0);
  std::vector<double> inv_gap_diagfock(use_pair_compressed_ri ? 0 : (n_pairs * vv), 0.0);
  std::vector<double> e_f12_raw_pair(n_pairs, 0.0);
  std::vector<double> e_f12_uncoupled_pair(n_pairs, 0.0);
  std::vector<double> e_f12_occ(n_act, 0.0);
  std::vector<double> select_i(n_occ_full, 0.0), select_j(n_occ_full, 0.0);

  double e_f12_uncoupled_total = 0.0;
  struct CudaPairMp2F12Out {
    bool valid{false};
    double pair_energy{0.0};
    std::vector<double> g;
    std::vector<double> c_direct;
    std::vector<double> inverse_gap;
  };
  auto consume_pair = [&](std::size_t i, std::size_t j, const CudaPairMp2F12Out* cuda_out) {
    const std::size_t i_full = active_occ[i];
    const std::size_t j_full = active_occ[j];
    const std::size_t pid = pair_id(i, j);
    if (use_pair_screened_lmp2 && w_pair[pid] == 0.0) return;
    const bool diag = (i == j);
    const auto& blk = pair_blocks[pid];
    const auto& fop = fit_ops[pid];
    const std::size_t m_fit = blk.m_aux;
    const SmoothRiPairProj* pproj = use_pair_compressed_ri ? &pair_proj[pid] : nullptr;
    const bool comp = (pproj != nullptr && pproj->active);

    if (use_pair_screened_lmp2) c_raw[pid].assign(vv, 0.0);
    std::vector<double> g_ij(vv, 0.0);
    double e_f12_raw = 0.0;
    double e_c_diagfock = 0.0;

    if (m_fit > 0 && blk.has_f12_blocks) {
      const std::size_t ro = comp ? pproj->r_occ() : n_occ_full;
      const std::size_t rv = comp ? pproj->r_vir() : n_vir;
      const std::size_t rc = comp ? pproj->r_cabs() : n_cabs;
      const bool have_cuda = (cuda_out != nullptr && cuda_out->valid);
      std::vector<double> m_f12_buf, m_f12_sq_buf, m_f12_ovr_buf, m_comm_buf;
      const double* p_f12 = state.metric_f12.data();
      const double* p_f12_sq = state.metric_f12_squared.data();
      const double* p_f12_ovr = state.metric_f12_over_coulomb.data();
      const double* p_comm = state.metric_double_commutator.data();
      std::vector<double> fock_sub, exch_sub, sel_i_sub, sel_j_sub;
      const double* p_fock = fock_rot.data();
      const double* p_exch = exch_rot.data();
      const double* p_seli = select_i.data();
      const double* p_selj = select_j.data();
      if (!have_cuda) {
        if (!fop.use_global_fit) {
          m_f12_buf = gather_aux_submatrix(state.metric_f12, n_aux, fop);
          m_f12_sq_buf = gather_aux_submatrix(state.metric_f12_squared, n_aux, fop);
          m_f12_ovr_buf = gather_aux_submatrix(state.metric_f12_over_coulomb, n_aux, fop);
          m_comm_buf = gather_aux_submatrix(state.metric_double_commutator, n_aux, fop);
          p_f12 = m_f12_buf.data();
          p_f12_sq = m_f12_sq_buf.data();
          p_f12_ovr = m_f12_ovr_buf.data();
          p_comm = m_comm_buf.data();
        }
        if (comp) {
          fock_sub = f12_proj_detail::project_mat_ri_fast(fock_ao_cache, ri_ao_basis, *pproj, plan,
                                                          total_work);
          exch_sub = f12_proj_detail::project_mat_ri_fast(exch_ao_cache, ri_ao_basis, *pproj, plan,
                                                          total_work);
          sel_i_sub.assign(ro, 0.0);
          sel_i_sub[pproj->local_i] = 1.0;
          if (!diag) {
            sel_j_sub.assign(ro, 0.0);
            sel_j_sub[pproj->local_j] = 1.0;
          }
          p_fock = fock_sub.data();
          p_exch = exch_sub.data();
          p_seli = sel_i_sub.data();
          p_selj = sel_j_sub.data();
        } else {
          std::fill(select_i.begin(), select_i.end(), 0.0);
          select_i[i_full] = 1.0;
          if (!diag) {
            std::fill(select_j.begin(), select_j.end(), 0.0);
            select_j[j_full] = 1.0;
          }
        }
      }
      auto unrot_vir_block = [&](const double* mat_loc, std::vector<double>& mat_can) {
        f12_proj_detail::unproject_sym_basis_mat(pproj->vir, mat_loc, mat_can, plan);
      };
      if (diag) {
        const double* g_ptr = nullptr;
        const double* c_ptr = nullptr;
        const double* invg_ptr = nullptr;
        if (have_cuda) {
          e_f12_raw = cuda_out->pair_energy;
          g_ptr = cuda_out->g.data();
          c_ptr = cuda_out->c_direct.data();
          invg_ptr = cuda_out->inverse_gap.data();
        } else {
          pair_aot::mp2_f12_diag_Inputs din{};
          din.exchange = p_exch;
          din.fit_i = blk.fit_i.data();
          din.fock = p_fock;
          din.metric_double_commutator = p_comm;
          din.metric_f12 = p_f12;
          din.metric_f12_over_coulomb = p_f12_ovr;
          din.metric_f12_squared = p_f12_sq;
          din.raw_coulomb_i = blk.raw_coul_i.data();
          din.raw_double_commutator_i = blk.raw_comm_i.data();
          din.raw_f12_i = blk.raw_f12_i.data();
          din.raw_f12_over_coulomb_i = blk.raw_f12_over_i.data();
          din.raw_f12_squared_i = blk.raw_f12_sq_i.data();
          din.select_i = p_seli;
          const auto dout =
              pair_aot::run_mp2_f12_diag_cpu(ro, rv, rc, m_fit, din, pair_arena.data(),
                                             pair_arena.size(), &detail::dispatch_smooth_gemm);
          total_work += pair_aot::mp2_f12_diag_contraction_work(ro, rv, rc, m_fit);
          e_f12_raw = dout.pair_energy[0];
          g_ptr = dout.g;
          c_ptr = dout.c_direct;
          invg_ptr = dout.inverse_gap;
        }
        if (comp) {
          g_loc_pair[pid].assign(g_ptr, g_ptr + rv * rv);
          c_loc_pair[pid].assign(c_ptr, c_ptr + rv * rv);
          inv_gap_loc_pair[pid].assign(invg_ptr, invg_ptr + rv * rv);
          for (std::size_t ab = 0; ab < rv * rv; ++ab) {
            const double gab = g_loc_pair[pid][ab];
            const double cv = 0.5 * c_loc_pair[pid][ab];
            e_c_diagfock -= (2.0 * gab * cv + cv * cv) * inv_gap_loc_pair[pid][ab];
          }
          unrot_vir_block(g_loc_pair[pid].data(), g_ij);
          unrot_vir_block(c_loc_pair[pid].data(), c_raw[pid]);
          for (std::size_t ab = 0; ab < vv; ++ab) {
            c_sp_raw[(i * n_act + i) * vv + ab] = 0.5 * c_raw[pid][ab];
          }
        } else {
          std::copy_n(g_ptr, vv, g_ij.data());
          std::copy_n(c_ptr, vv, c_raw[pid].data());
          std::copy_n(invg_ptr, vv, inv_gap_diagfock.data() + pid * vv);
          for (std::size_t ab = 0; ab < vv; ++ab) {
            const double gab = g_ij[ab];
            const double cv = 0.5 * c_raw[pid][ab];
            c_sp_raw[(i * n_act + i) * vv + ab] = cv;
            e_c_diagfock -= (2.0 * gab * cv + cv * cv) * inv_gap_diagfock[pid * vv + ab];
          }
        }
      } else {
        const double* g_ptr = nullptr;
        const double* c_ptr = nullptr;
        const double* invg_ptr = nullptr;
        if (have_cuda) {
          e_f12_raw = cuda_out->pair_energy;
          g_ptr = cuda_out->g.data();
          c_ptr = cuda_out->c_direct.data();
          invg_ptr = cuda_out->inverse_gap.data();
        } else {
          pair_aot::mp2_f12_offdiag_Inputs oin{};
          oin.exchange = p_exch;
          oin.fit_i = blk.fit_i.data();
          oin.fit_j = blk.fit_j.data();
          oin.fock = p_fock;
          oin.metric_double_commutator = p_comm;
          oin.metric_f12 = p_f12;
          oin.metric_f12_over_coulomb = p_f12_ovr;
          oin.metric_f12_squared = p_f12_sq;
          oin.raw_coulomb_j = blk.raw_coul_j.data();
          oin.raw_double_commutator_i = blk.raw_comm_i.data();
          oin.raw_double_commutator_j = blk.raw_comm_j.data();
          oin.raw_f12_i = blk.raw_f12_i.data();
          oin.raw_f12_j = blk.raw_f12_j.data();
          oin.raw_f12_over_coulomb_i = blk.raw_f12_over_i.data();
          oin.raw_f12_over_coulomb_j = blk.raw_f12_over_j.data();
          oin.raw_f12_squared_i = blk.raw_f12_sq_i.data();
          oin.raw_f12_squared_j = blk.raw_f12_sq_j.data();
          oin.select_i = p_seli;
          oin.select_j = p_selj;
          const auto oout =
              pair_aot::run_mp2_f12_offdiag_cpu(ro, rv, rc, m_fit, oin, pair_arena.data(),
                                                pair_arena.size(), &detail::dispatch_smooth_gemm);
          total_work += pair_aot::mp2_f12_offdiag_contraction_work(ro, rv, rc, m_fit);
          e_f12_raw = oout.pair_energy[0];
          g_ptr = oout.g;
          c_ptr = oout.c_direct;
          invg_ptr = oout.inverse_gap;
        }
        if (comp) {
          g_loc_pair[pid].assign(g_ptr, g_ptr + rv * rv);
          c_loc_pair[pid].assign(c_ptr, c_ptr + rv * rv);
          inv_gap_loc_pair[pid].assign(invg_ptr, invg_ptr + rv * rv);
          for (std::size_t a = 0; a < rv; ++a) {
            for (std::size_t b = 0; b < rv; ++b) {
              const std::size_t ab = a * rv + b;
              const std::size_t ba = b * rv + a;
              const double gab = g_loc_pair[pid][ab];
              const double gba = g_loc_pair[pid][ba];
              const double cab = 0.375 * c_loc_pair[pid][ab] + 0.125 * c_loc_pair[pid][ba];
              const double cba = 0.375 * c_loc_pair[pid][ba] + 0.125 * c_loc_pair[pid][ab];
              e_c_diagfock -=
                  2.0 *
                  ((2.0 * (gab + cab) - (gba + cba)) * (gab + cab) - (2.0 * gab - gba) * gab) *
                  inv_gap_loc_pair[pid][ab];
            }
          }
          unrot_vir_block(g_loc_pair[pid].data(), g_ij);
          unrot_vir_block(c_loc_pair[pid].data(), c_raw[pid]);
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const std::size_t ab = a * n_vir + b;
              const std::size_t ba = b * n_vir + a;
              const double cab = 0.375 * c_raw[pid][ab] + 0.125 * c_raw[pid][ba];
              c_sp_raw[(i * n_act + j) * vv + ab] = cab;
              c_sp_raw[(j * n_act + i) * vv + ba] = cab;
            }
          }
        } else {
          std::copy_n(g_ptr, vv, g_ij.data());
          std::copy_n(c_ptr, vv, c_raw[pid].data());
          std::copy_n(invg_ptr, vv, inv_gap_diagfock.data() + pid * vv);
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const std::size_t ab = a * n_vir + b;
              const std::size_t ba = b * n_vir + a;
              const double gab = g_ij[ab];
              const double gba = g_ij[ba];
              const double cab = 0.375 * c_raw[pid][ab] + 0.125 * c_raw[pid][ba];
              const double cba = 0.375 * c_raw[pid][ba] + 0.125 * c_raw[pid][ab];
              c_sp_raw[(i * n_act + j) * vv + ab] = cab;
              c_sp_raw[(j * n_act + i) * vv + ba] = cab;
              e_c_diagfock -=
                  2.0 *
                  ((2.0 * (gab + cab) - (gba + cba)) * (gab + cab) - (2.0 * gab - gba) * gab) *
                  inv_gap_diagfock[pid * vv + ab];
            }
          }
        }
      }
    } else if (m_fit > 0) {
      // Ordinary local MP2 pair integral g_ij = fit_i[:, vir]^T * raw_coul_j[:, vir].
      const std::size_t ro = comp ? pproj->r_occ() : n_occ_full;
      const std::size_t rv = comp ? pproj->r_vir() : n_vir;
      const std::size_t rri = comp ? pproj->r_ri() : n_ri;
      std::vector<double> fi(m_fit * rv, 0.0), rj(m_fit * rv, 0.0);
      const auto& rc_j = diag ? blk.raw_coul_i : blk.raw_coul_j;
      for (std::size_t p = 0; p < m_fit; ++p) {
        std::copy_n(blk.fit_i.data() + p * rri + ro, rv, fi.data() + p * rv);
        std::copy_n(rc_j.data() + p * rri + ro, rv, rj.data() + p * rv);
      }
      if (comp) {
        std::vector<double> g_loc(rv * rv, 0.0);
        tensor::cpu_gemm('T', 'N', rv, rv, m_fit, fi.data(), rj.data(), g_loc.data(), 1.0, 0.0,
                         plan);
        total_work += 2 * m_fit * rv * rv;
        f12_proj_detail::unproject_sym_basis_mat(pproj->vir, g_loc.data(), g_ij, plan);
      } else {
        tensor::cpu_gemm('T', 'N', n_vir, n_vir, m_fit, fi.data(), rj.data(), g_ij.data(), 1.0, 0.0,
                         plan);
        total_work += 2 * m_fit * vv;
      }
    }

    const double g_scale = use_pair_screened_lmp2 ? w_pair[pid] : 1.0;
    if (use_pair_screened_lmp2) g_raw_pair[pid] = g_ij;
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        const double gval = g_scale * g_ij[a * n_vir + b];
        g_full[(i * n_act + j) * vv + a * n_vir + b] = gval;
        if (!diag) {
          g_full[(j * n_act + i) * vv + b * n_vir + a] = gval;
        }
      }
    }
    e_f12_raw_pair[pid] = e_f12_raw;
    e_f12_uncoupled_pair[pid] = f12_active ? (e_f12_raw - e_c_diagfock) : 0.0;
    const double contrib_unc = w_pair[pid] * e_f12_uncoupled_pair[pid];
    e_f12_uncoupled_total += contrib_unc;
    if (diag) {
      e_f12_occ[i] += contrib_unc;
    } else {
      e_f12_occ[i] += 0.5 * contrib_unc;
      e_f12_occ[j] += 0.5 * contrib_unc;
    }
  };

#if GENERATIVEQC_HAS_CUDA
  // Windowed GPU execution of active pairs' MP2-F12/3C(FIX) forward AOT kernels (#3621 §5).
  // Each window's scratch and output buffers are consumed and released before admitting the next
  // window so peak host staging stays strictly bounded across windows while preserving canonical
  // (i, j) pair summation order.
  if (cuda_ctx != nullptr && f12_active) {
    struct CudaPairMp2Scratch {
      std::vector<double> m_f12, m_f12_sq, m_f12_ovr, m_comm;
      std::vector<double> fock_sub, exch_sub, sel_i, sel_j;
    };
    struct CudaFwdPairRef {
      std::size_t i{0};
      std::size_t j{0};
      std::size_t pid{0};
    };
    const std::size_t rem_host_fwd_budget =
        (options.host_memory_budget_bytes > 0)
            ? ((options.host_memory_budget_bytes > estimated_retained_host_bytes)
                   ? (options.host_memory_budget_bytes - estimated_retained_host_bytes)
                   : 0)
            : (64ULL << 20);
    const std::size_t kHostFwdWindowCapBytes =
        std::min<std::size_t>(64ULL << 20, rem_host_fwd_budget);
    std::vector<CudaFwdPairRef> win_refs;
    std::size_t acc_bytes = 0;

    auto flush_gpu_window = [&]() {
      if (win_refs.empty()) return;
      const std::size_t wlen = win_refs.size();
      std::vector<CudaPairMp2Scratch> scratches(wlen);
      std::vector<CudaPairMp2F12Out> win_outs(wlen);
      std::vector<cuda_ops::PairLocalMp2F12ForwardItem> gpu_items;
      gpu_items.reserve(wlen);
      for (std::size_t wi = 0; wi < wlen; ++wi) {
        const auto& ref = win_refs[wi];
        const std::size_t i = ref.i;
        const std::size_t j = ref.j;
        const std::size_t pid = ref.pid;
        const std::size_t i_full = active_occ[i];
        const std::size_t j_full = active_occ[j];
        const bool diag = (i == j);
        const auto& blk = pair_blocks[pid];
        const auto& fop = fit_ops[pid];
        const std::size_t m_fit = blk.m_aux;
        const SmoothRiPairProj* pproj = use_pair_compressed_ri ? &pair_proj[pid] : nullptr;
        const bool comp = (pproj != nullptr && pproj->active);
        const std::size_t ro = comp ? pproj->r_occ() : n_occ_full;
        const std::size_t rv = comp ? pproj->r_vir() : n_vir;
        const std::size_t rc = comp ? pproj->r_cabs() : n_cabs;

        auto& sc = scratches[wi];
        const double* p_f12 = state.metric_f12.data();
        const double* p_f12_sq = state.metric_f12_squared.data();
        const double* p_f12_ovr = state.metric_f12_over_coulomb.data();
        const double* p_comm = state.metric_double_commutator.data();
        if (!fop.use_global_fit) {
          sc.m_f12 = gather_aux_submatrix(state.metric_f12, n_aux, fop);
          sc.m_f12_sq = gather_aux_submatrix(state.metric_f12_squared, n_aux, fop);
          sc.m_f12_ovr = gather_aux_submatrix(state.metric_f12_over_coulomb, n_aux, fop);
          sc.m_comm = gather_aux_submatrix(state.metric_double_commutator, n_aux, fop);
          p_f12 = sc.m_f12.data();
          p_f12_sq = sc.m_f12_sq.data();
          p_f12_ovr = sc.m_f12_ovr.data();
          p_comm = sc.m_comm.data();
        }
        const double* p_fock = fock_rot.data();
        const double* p_exch = exch_rot.data();
        sc.sel_i.assign(ro, 0.0);
        if (comp) {
          sc.fock_sub = f12_proj_detail::project_mat_ri_fast(fock_ao_cache, ri_ao_basis, *pproj,
                                                             plan, total_work);
          sc.exch_sub = f12_proj_detail::project_mat_ri_fast(exch_ao_cache, ri_ao_basis, *pproj,
                                                             plan, total_work);
          sc.sel_i[pproj->local_i] = 1.0;
          if (!diag) {
            sc.sel_j.assign(ro, 0.0);
            sc.sel_j[pproj->local_j] = 1.0;
          }
          p_fock = sc.fock_sub.data();
          p_exch = sc.exch_sub.data();
        } else {
          sc.sel_i[i_full] = 1.0;
          if (!diag) {
            sc.sel_j.assign(ro, 0.0);
            sc.sel_j[j_full] = 1.0;
          }
        }
        auto& out_slot = win_outs[wi];
        out_slot.valid = true;
        out_slot.g.assign(rv * rv, 0.0);
        out_slot.c_direct.assign(rv * rv, 0.0);
        out_slot.inverse_gap.assign(rv * rv, 0.0);
        gpu_items.push_back(cuda_ops::PairLocalMp2F12ForwardItem{
            .diagonal = diag,
            .ro = ro,
            .rv = rv,
            .rc = rc,
            .m_fit = m_fit,
            .fock = p_fock,
            .exchange = p_exch,
            .fit_i = blk.fit_i.data(),
            .fit_j = diag ? nullptr : blk.fit_j.data(),
            .raw_coul_i = diag ? blk.raw_coul_i.data() : nullptr,
            .raw_coul_j = diag ? nullptr : blk.raw_coul_j.data(),
            .raw_f12_i = blk.raw_f12_i.data(),
            .raw_f12_j = diag ? nullptr : blk.raw_f12_j.data(),
            .raw_f12_sq_i = blk.raw_f12_sq_i.data(),
            .raw_f12_sq_j = diag ? nullptr : blk.raw_f12_sq_j.data(),
            .raw_f12_over_i = blk.raw_f12_over_i.data(),
            .raw_f12_over_j = diag ? nullptr : blk.raw_f12_over_j.data(),
            .raw_comm_i = blk.raw_comm_i.data(),
            .raw_comm_j = diag ? nullptr : blk.raw_comm_j.data(),
            .metric_f12 = p_f12,
            .metric_f12_sq = p_f12_sq,
            .metric_f12_over = p_f12_ovr,
            .metric_comm = p_comm,
            .select_i = sc.sel_i.data(),
            .select_j = diag ? nullptr : sc.sel_j.data(),
            .pair_energy_out = &out_slot.pair_energy,
            .g_out = out_slot.g.data(),
            .c_direct_out = out_slot.c_direct.data(),
            .inverse_gap_out = out_slot.inverse_gap.data(),
        });
      }
      cuda_ops::run_pair_local_mp2_f12_forward_batch_cuda(cuda_ctx, gpu_items, total_work);
      for (std::size_t wi = 0; wi < wlen; ++wi) {
        consume_pair(win_refs[wi].i, win_refs[wi].j, &win_outs[wi]);
      }
      win_refs.clear();
      acc_bytes = 0;
    };

    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t j = i; j < n_act; ++j) {
        const std::size_t pid = pair_id(i, j);
        if (use_pair_screened_lmp2 && w_pair[pid] == 0.0) continue;
        const bool diag = (i == j);
        const auto& blk = pair_blocks[pid];
        const auto& fop = fit_ops[pid];
        const std::size_t m_fit = blk.m_aux;
        if (m_fit == 0 || !blk.has_f12_blocks) {
          flush_gpu_window();
          consume_pair(i, j, nullptr);
          continue;
        }
        const SmoothRiPairProj* pproj = use_pair_compressed_ri ? &pair_proj[pid] : nullptr;
        const bool comp = (pproj != nullptr && pproj->active);
        const std::size_t ro = comp ? pproj->r_occ() : n_occ_full;
        const std::size_t rv = comp ? pproj->r_vir() : n_vir;
        const std::size_t rc = comp ? pproj->r_cabs() : n_cabs;
        const std::size_t r_ri_p = ro + rv + rc;
        // Charge per-pair scratch + simultaneously live packed host_in/host_out + window out_slot
        // + per-pair `in_off`/`out_off` offset entries (`2 * sizeof(std::size_t)`).
        const std::size_t host_elems = (comp ? 4 : 2) * r_ri_p * r_ri_p +
                                       (diag ? 6 : 11) * m_fit * r_ri_p +
                                       (fop.use_global_fit ? 4 : 8) * m_fit * m_fit +
                                       2 * (diag ? 1 : 2) * ro + 6 * rv * rv + 2;
        const std::size_t nb = host_elems * sizeof(double) + 2 * sizeof(std::size_t);
        if (options.host_memory_budget_bytes > 0 && nb > kHostFwdWindowCapBytes) {
          // Exceeds remaining host budget for GPU staging: consume on bounded CPU path in order.
          flush_gpu_window();
          consume_pair(i, j, nullptr);
          continue;
        }
        if (!win_refs.empty() && acc_bytes + nb > kHostFwdWindowCapBytes) {
          flush_gpu_window();
        }
        win_refs.push_back(CudaFwdPairRef{i, j, pid});
        acc_bytes += nb;
      }
    }
    flush_gpu_window();
  } else
#endif
  {
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t j = i; j < n_act; ++j) {
        consume_pair(i, j, nullptr);
      }
    }
  }

  const std::size_t w_after_pairf12 = total_work;
  const double t_pairf12_sec = elapsed_sec(t_mp20, Clock::now());
  // 5b. Off-diagonal active occupied Fock-X 3C(FIX) coupling (#3621 §2a):
  //     E_fx = -sum_{i < k} F_ik * sum_j w_pair(i, j) * w_pair(k, j) * (7/8 X_{kj,ij} + 1/8
  //     X_{kj,ji})
  //     Restores exact active occupied-orbital rotation invariance in full support.
  const bool run_offdiag_fx = f12_active && localized_occupied && (n_act > 1);
  std::vector<std::vector<double>> gem_obs_pair(run_offdiag_fx ? n_pairs : 0);
  std::vector<std::vector<double>> gem_oc_pair(run_offdiag_fx ? n_pairs : 0);
  std::vector<std::vector<double>> gem_co_pair(run_offdiag_fx ? n_pairs : 0);
  std::vector<std::vector<double>> f2_occ_pair(run_offdiag_fx ? n_pairs : 0);
  double e_f12_fx_offdiag_total = 0.0;

  auto orient_gem_blocks = [&](std::size_t p, std::size_t q, std::vector<double>& obs_out,
                               std::vector<double>& oc_out, std::vector<double>& co_out) {
    const std::size_t pid = pair_id(p, q);
    if (p <= q) {
      obs_out = gem_obs_pair[pid];
      oc_out = gem_oc_pair[pid];
      co_out = gem_co_pair[pid];
      return;
    }
    obs_out.assign(n_mo_full * n_mo_full, 0.0);
    for (std::size_t r = 0; r < n_mo_full; ++r) {
      for (std::size_t s = 0; s < n_mo_full; ++s) {
        obs_out[r * n_mo_full + s] = gem_obs_pair[pid][s * n_mo_full + r];
      }
    }
    oc_out.assign(n_occ_full * n_cabs, 0.0);
    co_out.assign(n_cabs * n_occ_full, 0.0);
    for (std::size_t m = 0; m < n_occ_full; ++m) {
      for (std::size_t x = 0; x < n_cabs; ++x) {
        oc_out[m * n_cabs + x] = gem_co_pair[pid][x * n_occ_full + m];
        co_out[x * n_occ_full + m] = gem_oc_pair[pid][m * n_cabs + x];
      }
    }
  };
  auto accum_oriented_bar_gem =
      [&](std::size_t p, std::size_t q, const double* b_obs, const double* b_oc, const double* b_co,
          std::vector<std::vector<double>>& bar_obs_p, std::vector<std::vector<double>>& bar_oc_p,
          std::vector<std::vector<double>>& bar_co_p) {
        const std::size_t pid = pair_id(p, q);
        if (p <= q) {
          for (std::size_t idx = 0; idx < n_mo_full * n_mo_full; ++idx)
            bar_obs_p[pid][idx] += b_obs[idx];
          for (std::size_t idx = 0; idx < n_occ_full * n_cabs; ++idx) {
            bar_oc_p[pid][idx] += b_oc[idx];
            bar_co_p[pid][idx] += b_co[idx];
          }
          return;
        }
        for (std::size_t r = 0; r < n_mo_full; ++r) {
          for (std::size_t s = 0; s < n_mo_full; ++s) {
            bar_obs_p[pid][s * n_mo_full + r] += b_obs[r * n_mo_full + s];
          }
        }
        for (std::size_t m = 0; m < n_occ_full; ++m) {
          for (std::size_t x = 0; x < n_cabs; ++x) {
            bar_co_p[pid][x * n_occ_full + m] += b_oc[m * n_cabs + x];
            bar_oc_p[pid][m * n_cabs + x] += b_co[x * n_occ_full + m];
          }
        }
      };

  if (run_offdiag_fx) {
    for (std::size_t p = 0; p < n_act; ++p) {
      for (std::size_t q = p; q < n_act; ++q) {
        const std::size_t pid = pair_id(p, q);
        if (use_pair_screened_lmp2 && w_pair[pid] == 0.0) continue;
        const bool diag = (p == q);
        const auto& blk = pair_blocks[pid];
        const auto& fop = fit_ops[pid];
        const std::size_t m_fit = blk.m_aux;
        if (!blk.has_f12_blocks || m_fit == 0) continue;
        const SmoothRiPairProj* pproj = use_pair_compressed_ri ? &pair_proj[pid] : nullptr;
        const bool comp = (pproj != nullptr && pproj->active);
        const std::size_t r_ri = blk.r_ri;
        const std::size_t r_obs = blk.r_obs;
        const std::size_t r_occ = comp ? pproj->r_occ() : n_occ_full;
        const std::size_t r_cabs = blk.r_cabs;
        const auto& fj = diag ? blk.fit_i : blk.fit_j;
        const auto& rf12_j = diag ? blk.raw_f12_i : blk.raw_f12_j;
        const auto& rf12_sq_j = diag ? blk.raw_f12_sq_i : blk.raw_f12_sq_j;
        const std::vector<double> m_f12_buf =
            fop.use_global_fit ? std::vector<double>{}
                               : gather_aux_submatrix(state.metric_f12, n_aux, fop);
        const std::vector<double> m_sq_buf =
            fop.use_global_fit ? std::vector<double>{}
                               : gather_aux_submatrix(state.metric_f12_squared, n_aux, fop);
        const auto& m_f12 = fop.use_global_fit ? state.metric_f12 : m_f12_buf;
        const auto& m_sq = fop.use_global_fit ? state.metric_f12_squared : m_sq_buf;
        gem_obs_pair[pid] =
            build_robust_df_pair_matrix_local(m_fit, r_ri, r_obs, 0, r_obs, 0, blk.fit_i, fj,
                                              blk.raw_f12_i, rf12_j, m_f12, total_work);
        gem_oc_pair[pid] =
            build_robust_df_pair_matrix_local(m_fit, r_ri, r_occ, 0, r_cabs, r_obs, blk.fit_i, fj,
                                              blk.raw_f12_i, rf12_j, m_f12, total_work);
        gem_co_pair[pid] =
            build_robust_df_pair_matrix_local(m_fit, r_ri, r_cabs, r_obs, r_occ, 0, blk.fit_i, fj,
                                              blk.raw_f12_i, rf12_j, m_f12, total_work);
        f2_occ_pair[pid] =
            build_robust_df_pair_matrix_local(m_fit, r_ri, r_occ, 0, r_occ, 0, blk.fit_i, fj,
                                              blk.raw_f12_sq_i, rf12_sq_j, m_sq, total_work);
      }
    }
    if (use_pair_compressed_ri) {
      auto orient_proj_gem = [&](std::size_t pid, std::size_t p, std::size_t q,
                                 std::vector<double>& obs_o, std::vector<double>& oc_o,
                                 std::vector<double>& co_o) {
        const auto& pr = pair_proj[pid];
        const std::size_t robs = pr.r_obs(), ro = pr.r_occ(), rc = pr.r_cabs();
        if (p <= q) {
          obs_o = gem_obs_pair[pid];
          oc_o = gem_oc_pair[pid];
          co_o = gem_co_pair[pid];
          return;
        }
        obs_o.assign(robs * robs, 0.0);
        for (std::size_t u = 0; u < robs; ++u) {
          for (std::size_t v = 0; v < robs; ++v)
            obs_o[u * robs + v] = gem_obs_pair[pid][v * robs + u];
        }
        oc_o.assign(ro * rc, 0.0);
        co_o.assign(rc * ro, 0.0);
        for (std::size_t m = 0; m < ro; ++m) {
          for (std::size_t x = 0; x < rc; ++x) {
            oc_o[m * rc + x] = gem_co_pair[pid][x * ro + m];
            co_o[x * ro + m] = gem_oc_pair[pid][m * rc + x];
          }
        }
      };
      auto eval_f2_proj = [&](std::size_t pid, std::size_t p, std::size_t q, std::size_t lf,
                              std::size_t rf) -> double {
        const auto& pr = pair_proj[pid];
        const std::size_t ro = pr.r_occ();
        const auto vl = f12_proj_detail::proj_basis_row(pr.occ, lf);
        const auto vr = f12_proj_detail::proj_basis_row(pr.occ, rf);
        double acc_v = 0.0;
        for (std::size_t u = 0; u < ro; ++u) {
          if (vl[u] == 0.0) continue;
          for (std::size_t v = 0; v < ro; ++v) {
            if (vr[v] == 0.0) continue;
            const double val =
                (p <= q) ? f2_occ_pair[pid][u * ro + v] : f2_occ_pair[pid][v * ro + u];
            acc_v += vl[u] * vr[v] * val;
          }
        }
        return acc_v;
      };
      std::vector<double> gi_obs, gi_oc, gi_co, gk_obs, gk_oc, gk_co;
      for (std::size_t j = 0; j < n_act; ++j) {
        const std::size_t j_f = active_occ[j];
        const auto& nbrs = active_pair_nbrs[j];
        for (std::size_t ni = 0; ni < nbrs.size(); ++ni) {
          for (std::size_t nk = ni + 1; nk < nbrs.size(); ++nk) {
            std::size_t i = nbrs[ni], k = nbrs[nk];
            if (i > k) std::swap(i, k);
            const double f_ik = f_oo_act[i * n_act + k];
            if (f_ik == 0.0) continue;
            const std::size_t i_f = active_occ[i], k_f = active_occ[k];
            const std::size_t pid_ij = pair_id(i, j), pid_kj = pair_id(k, j);
            if (w_pair[pid_ij] == 0.0 || w_pair[pid_kj] == 0.0) continue;
            const auto& pa = pair_proj[pid_ij];
            const auto& pb = pair_proj[pid_kj];
            const double f2_dir =
                0.5 * (eval_f2_proj(pid_kj, k, j, i_f, j_f) + eval_f2_proj(pid_ij, i, j, k_f, j_f));
            const double f2_exch =
                0.5 * (eval_f2_proj(pid_kj, k, j, j_f, i_f) + eval_f2_proj(pid_ij, i, j, j_f, k_f));
            orient_proj_gem(pid_ij, i, j, gi_obs, gi_oc, gi_co);
            orient_proj_gem(pid_kj, k, j, gk_obs, gk_oc, gk_co);

            const auto s_occ =
                f12_proj_detail::compute_proj_overlap_fast(pb.occ, pa.occ, 0, ri_ao_basis, plan);
            const auto s_vir =
                f12_proj_detail::compute_proj_overlap_fast(pb.vir, pa.vir, 1, ri_ao_basis, plan);
            const auto s_cabs =
                f12_proj_detail::compute_proj_overlap_fast(pb.cabs, pa.cabs, 2, ri_ao_basis, plan);
            const std::size_t ro_a = pa.r_occ(), rv_a = pa.r_vir(), rc_a = pa.r_cabs(),
                              robs_a = pa.r_obs();
            const std::size_t ro_b = pb.r_occ(), rv_b = pb.r_vir(), rc_b = pb.r_cabs(),
                              robs_b = pb.r_obs();
            std::vector<double> s_obs(robs_b * robs_a, 0.0);
            for (std::size_t u = 0; u < ro_b; ++u) {
              std::copy_n(s_occ.data() + u * ro_a, ro_a, s_obs.data() + u * robs_a);
            }
            for (std::size_t u = 0; u < rv_b; ++u) {
              std::copy_n(s_vir.data() + u * rv_a, rv_a, s_obs.data() + (ro_b + u) * robs_a + ro_a);
            }
            std::vector<double> tmp_obs(robs_b * robs_a, 0.0), gi_obs_b(robs_b * robs_b, 0.0);
            tensor::cpu_gemm('N', 'N', robs_b, robs_a, robs_a, s_obs.data(), gi_obs.data(),
                             tmp_obs.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'T', robs_b, robs_b, robs_a, tmp_obs.data(), s_obs.data(),
                             gi_obs_b.data(), 1.0, 0.0, plan);
            std::vector<double> tmp_oc(ro_b * rc_a, 0.0), gi_oc_b(ro_b * rc_b, 0.0);
            tensor::cpu_gemm('N', 'N', ro_b, rc_a, ro_a, s_occ.data(), gi_oc.data(), tmp_oc.data(),
                             1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'T', ro_b, rc_b, rc_a, tmp_oc.data(), s_cabs.data(),
                             gi_oc_b.data(), 1.0, 0.0, plan);
            std::vector<double> tmp_co(rc_b * ro_a, 0.0), gi_co_b(rc_b * ro_b, 0.0);
            tensor::cpu_gemm('N', 'N', rc_b, ro_a, rc_a, s_cabs.data(), gi_co.data(), tmp_co.data(),
                             1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'T', rc_b, ro_b, ro_a, tmp_co.data(), s_occ.data(),
                             gi_co_b.data(), 1.0, 0.0, plan);
            total_work +=
                2 * (robs_b * robs_a * robs_a + robs_b * robs_b * robs_a + ro_b * rc_a * ro_a +
                     ro_b * rc_b * rc_a + rc_b * ro_a * rc_a + rc_b * ro_b * ro_a);

            lf12::pair_local_f12_offdiag_fx_Inputs fxin{};
            fxin.f2_dir = &f2_dir;
            fxin.f2_exch = &f2_exch;
            fxin.f_ik = &f_ik;
            fxin.gem_ij_co = gi_co_b.data();
            fxin.gem_ij_obs = gi_obs_b.data();
            fxin.gem_ij_oc = gi_oc_b.data();
            fxin.gem_kj_co = gk_co.data();
            fxin.gem_kj_obs = gk_obs.data();
            fxin.gem_kj_oc = gk_oc.data();
            fxin.w_ij = &w_pair[pid_ij];
            fxin.w_kj = &w_pair[pid_kj];
            const auto fxout = lf12::run_pair_local_f12_offdiag_fx_cpu(
                1, robs_b + rc_b, robs_b, std::max<std::size_t>(1, rc_b), ro_b,
                std::max<std::size_t>(1, rv_b), fxin, lf12_arena.data(), lf12_arena.size(),
                &detail::dispatch_smooth_gemm);
            total_work += lf12::pair_local_f12_offdiag_fx_contraction_work(
                1, robs_b + rc_b, robs_b, std::max<std::size_t>(1, rc_b), ro_b,
                std::max<std::size_t>(1, rv_b));
            const double e_fx = fxout.energy[0];
            e_f12_fx_offdiag_total += e_fx;
            e_f12_occ[i] += 0.25 * e_fx;
            e_f12_occ[k] += 0.25 * e_fx;
            e_f12_occ[j] += 0.50 * e_fx;
          }
        }
      }
    } else {
      std::vector<double> gk_obs, gk_oc, gk_co, gi_obs, gi_oc, gi_co;
      for (std::size_t i = 0; i < n_act; ++i) {
        const std::size_t i_f = active_occ[i];
        for (std::size_t k = i + 1; k < n_act; ++k) {
          const std::size_t k_f = active_occ[k];
          const double f_ik = f_oo_act[i * n_act + k];
          if (f_ik == 0.0) continue;
          for (std::size_t j = 0; j < n_act; ++j) {
            const std::size_t j_f = active_occ[j];
            const std::size_t pid_ij = pair_id(i, j);
            const std::size_t pid_kj = pair_id(k, j);
            if (w_pair[pid_ij] == 0.0 || w_pair[pid_kj] == 0.0) continue;
            orient_gem_blocks(k, j, gk_obs, gk_oc, gk_co);
            orient_gem_blocks(i, j, gi_obs, gi_oc, gi_co);
            const double f2_kj_ij = (k <= j) ? f2_occ_pair[pid_kj][i_f * n_occ_full + j_f]
                                             : f2_occ_pair[pid_kj][j_f * n_occ_full + i_f];
            const double f2_ij_kj = (i <= j) ? f2_occ_pair[pid_ij][k_f * n_occ_full + j_f]
                                             : f2_occ_pair[pid_ij][j_f * n_occ_full + k_f];
            const double f2_kj_ji = (k <= j) ? f2_occ_pair[pid_kj][j_f * n_occ_full + i_f]
                                             : f2_occ_pair[pid_kj][i_f * n_occ_full + j_f];
            const double f2_ij_jk = (i <= j) ? f2_occ_pair[pid_ij][j_f * n_occ_full + k_f]
                                             : f2_occ_pair[pid_ij][k_f * n_occ_full + j_f];
            const double f2_dir = 0.5 * (f2_kj_ij + f2_ij_kj);
            const double f2_exch = 0.5 * (f2_kj_ji + f2_ij_jk);
            lf12::pair_local_f12_offdiag_fx_Inputs fxin{};
            fxin.f2_dir = &f2_dir;
            fxin.f2_exch = &f2_exch;
            fxin.f_ik = &f_ik;
            fxin.gem_ij_co = gi_co.data();
            fxin.gem_ij_obs = gi_obs.data();
            fxin.gem_ij_oc = gi_oc.data();
            fxin.gem_kj_co = gk_co.data();
            fxin.gem_kj_obs = gk_obs.data();
            fxin.gem_kj_oc = gk_oc.data();
            fxin.w_ij = &w_pair[pid_ij];
            fxin.w_kj = &w_pair[pid_kj];
            const auto fxout = lf12::run_pair_local_f12_offdiag_fx_cpu(
                n_aux, n_ri, n_mo_full, c_dim, n_occ_full, vir_dim_lf, fxin, lf12_arena.data(),
                lf12_arena.size(), &detail::dispatch_smooth_gemm);
            total_work += lf12::pair_local_f12_offdiag_fx_contraction_work(
                n_aux, n_ri, n_mo_full, c_dim, n_occ_full, vir_dim_lf);
            const double e_fx = fxout.energy[0];
            e_f12_fx_offdiag_total += e_fx;
            e_f12_occ[i] += 0.25 * e_fx;
            e_f12_occ[k] += 0.25 * e_fx;
            e_f12_occ[j] += 0.50 * e_fx;
          }
        }
      }
    }
  }

  const std::size_t w_after_fx = total_work;
  const double t_fx_sec = elapsed_sec(t_mp20, Clock::now()) - t_pairf12_sec;
  // 6. Layered smooth virtual projectors (PAO, independent MP2-PNO, CC-PNO) and exact localized
  //    low-order MP2 & coupled MP2-F12 amplitudes.
  //    Low-order MP2 and MP2-F12 depend ONLY on (F_pao, P_mp2), never on P_cc, so shifting the
  //    CC-PNO window preserves matched low-order MP2/MP2-F12 energy and forces identically.
  // Active-pair strictly-symmetric C2-smooth LMP2 linear solver:
  //   (eps_a + eps_b - F_ii - F_jj) T_ij - sum_{k!=i} w_ij w_kj F_ik T_kj
  //                                      - sum_{k!=j} w_ij w_ik F_jk T_ik = -rhs_ij.
  // Reduces identically to exact closed-form canonical/localized MP2 when w_pair == 1, and
  // identically decouples screened w_pair == 0 pairs (T_ij == 0) in O(N * V^2) work!
  auto solve_mp2_amplitudes = [&](const std::vector<double>& rhs_in,
                                  const std::vector<double>* t_init_guess =
                                      nullptr) -> std::vector<double> {
    if (!use_pair_screened_lmp2) {
      return solve_localized_mp2_amplitudes(n_act, n_vir, rhs_in, u_loc, !localized_occupied,
                                            eps_act, eps_vir, plan);
    }
    std::vector<double> t_out(oo * vv, 0.0);
    if (!localized_occupied) {
      for (std::size_t idx = 0; idx < active_pids.size(); ++idx) {
        const auto [i, j] = active_pair_ij[idx];
        const double e_ij = eps_act[i] + eps_act[j];
        const double* rptr = rhs_in.data() + (i * n_act + j) * vv;
        double* tij = t_out.data() + (i * n_act + j) * vv;
        double* tji = t_out.data() + (j * n_act + i) * vv;
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const double tv = -rptr[a * n_vir + b] / (eps_vir[a] + eps_vir[b] - e_ij);
            tij[a * n_vir + b] = tv;
            if (i != j) tji[b * n_vir + a] = tv;
          }
        }
      }
      return t_out;
    }
    if (active_pids.empty() || vv == 0) return t_out;

    // Decompose the active-pair graph into connected components. On any component C where all
    // internal pairs have w_pair == 1.0, the localized LMP2 equation decouples exactly to
    //   (eps_a + eps_b) T_C - F_C T_C - T_C F_C = -RHS_C,
    // solved in closed form via a tiny (|C| x |C|) eigendecomposition of F_C (zero iterations,
    // O(1) per localized unit). Any component with partial 0 < w_pair < 1 falls back to the
    // exact iterative DIIS solver on that component alone.
    std::vector<unsigned char> orb_vis(n_act, 0);
    std::vector<std::size_t> iter_pids;
    std::vector<std::pair<std::size_t, std::size_t>> iter_pair_ij;
    std::vector<std::size_t> iter_orbs;
    std::vector<double> rhs_c, tmp_c, eig_rhs;
    for (std::size_t start = 0; start < n_act; ++start) {
      if (orb_vis[start] || active_pair_nbrs[start].empty()) continue;
      std::vector<std::size_t> comp;
      std::vector<std::size_t> stack{start};
      orb_vis[start] = 1;
      while (!stack.empty()) {
        const std::size_t u = stack.back();
        stack.pop_back();
        comp.push_back(u);
        for (std::size_t v : active_pair_nbrs[u]) {
          if (!orb_vis[v]) {
            orb_vis[v] = 1;
            stack.push_back(v);
          }
        }
      }
      std::sort(comp.begin(), comp.end());
      const std::size_t nc = comp.size();
      bool all_unit_w = true;
      for (std::size_t u = 0; u < nc && all_unit_w; ++u) {
        for (std::size_t v = u; v < nc; ++v) {
          if (w_pair[pair_id(comp[u], comp[v])] != 1.0) {
            all_unit_w = false;
            break;
          }
        }
      }
      if (all_unit_w) {
        std::vector<double> f_c(nc * nc, 0.0);
        for (std::size_t u = 0; u < nc; ++u) {
          for (std::size_t v = 0; v < nc; ++v) {
            f_c[u * nc + v] =
                0.5 * (f_oo_act[comp[u] * n_act + comp[v]] + f_oo_act[comp[v] * n_act + comp[u]]);
          }
        }
        const auto eig_c = tensor::cpu_symmetric_eigen(std::move(f_c), nc, plan);
        rhs_c.assign(nc * nc * vv, 0.0);
        for (std::size_t u = 0; u < nc; ++u) {
          for (std::size_t v = 0; v < nc; ++v) {
            std::copy_n(rhs_in.data() + (comp[u] * n_act + comp[v]) * vv, vv,
                        rhs_c.data() + (u * nc + v) * vv);
          }
        }
        tmp_c.assign(nc * nc * vv, 0.0);
        eig_rhs.assign(nc * nc * vv, 0.0);
        tensor::cpu_gemm('T', 'N', nc, nc * vv, nc, eig_c.vectors.data(), rhs_c.data(),
                         tmp_c.data(), 1.0, 0.0, plan);
        for (std::size_t p = 0; p < nc; ++p) {
          tensor::cpu_gemm('T', 'N', nc, vv, nc, eig_c.vectors.data(), tmp_c.data() + p * nc * vv,
                           eig_rhs.data() + p * nc * vv, 1.0, 0.0, plan);
        }
        for (std::size_t p = 0; p < nc; ++p) {
          for (std::size_t q = 0; q < nc; ++q) {
            const double epq = eig_c.values[p] + eig_c.values[q];
            double* dst = eig_rhs.data() + (p * nc + q) * vv;
            for (std::size_t a = 0; a < n_vir; ++a) {
              const double ea = eps_vir[a] - epq;
              for (std::size_t b = 0; b < n_vir; ++b) {
                dst[a * n_vir + b] = -dst[a * n_vir + b] / (ea + eps_vir[b]);
              }
            }
          }
        }
        for (std::size_t p = 0; p < nc; ++p) {
          tensor::cpu_gemm('N', 'N', nc, vv, nc, eig_c.vectors.data(), eig_rhs.data() + p * nc * vv,
                           tmp_c.data() + p * nc * vv, 1.0, 0.0, plan);
        }
        tensor::cpu_gemm('N', 'N', nc, nc * vv, nc, eig_c.vectors.data(), tmp_c.data(),
                         rhs_c.data(), 1.0, 0.0, plan);
        for (std::size_t u = 0; u < nc; ++u) {
          for (std::size_t v = u; v < nc; ++v) {
            const std::size_t i = comp[u], j = comp[v];
            const double* src = rhs_c.data() + (u * nc + v) * vv;
            double* tij = t_out.data() + (i * n_act + j) * vv;
            if (i == j) {
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  tij[a * n_vir + b] = 0.5 * (src[a * n_vir + b] + src[b * n_vir + a]);
                }
              }
            } else {
              double* tji = t_out.data() + (j * n_act + i) * vv;
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  const double val = src[a * n_vir + b];
                  tij[a * n_vir + b] = val;
                  tji[b * n_vir + a] = val;
                }
              }
            }
          }
        }
      } else {
        for (std::size_t u : comp) iter_orbs.push_back(u);
        for (std::size_t u = 0; u < nc; ++u) {
          for (std::size_t v = u; v < nc; ++v) {
            const std::size_t pid = pair_id(comp[u], comp[v]);
            if (w_pair[pid] > 0.0) {
              iter_pids.push_back(pid);
              iter_pair_ij.emplace_back(comp[u], comp[v]);
            }
          }
        }
      }
    }
    if (iter_pids.empty()) return t_out;

    const std::size_t n_act_p = iter_pids.size();
    const std::size_t pack_len = n_act_p * vv;
    std::vector<std::size_t> pid_to_act(n_pairs, std::numeric_limits<std::size_t>::max());
    for (std::size_t p_idx = 0; p_idx < n_act_p; ++p_idx) pid_to_act[iter_pids[p_idx]] = p_idx;
    std::vector<double> t_pack(pack_len, 0.0);
    std::vector<double> rhs_pack(pack_len, 0.0);
    std::vector<double> inv_denom_pack(pack_len, 0.0);
    std::vector<double> denom_pack(pack_len, 0.0);
    for (std::size_t p_idx = 0; p_idx < n_act_p; ++p_idx) {
      const auto [i, j] = iter_pair_ij[p_idx];
      const double f_ij = f_oo_act[i * n_act + i] + f_oo_act[j * n_act + j];
      const double* rptr = rhs_in.data() + (i * n_act + j) * vv;
      double* rp = rhs_pack.data() + p_idx * vv;
      double* tp = t_pack.data() + p_idx * vv;
      double* dp = denom_pack.data() + p_idx * vv;
      double* idp = inv_denom_pack.data() + p_idx * vv;
      const double* init_ptr = (t_init_guess != nullptr && t_init_guess->size() == oo * vv)
                                   ? (t_init_guess->data() + (i * n_act + j) * vv)
                                   : nullptr;
      for (std::size_t a = 0; a < n_vir; ++a) {
        const double ea = eps_vir[a] - f_ij;
        for (std::size_t b = 0; b < n_vir; ++b) {
          const std::size_t ab = a * n_vir + b;
          const double d = ea + eps_vir[b];
          const double id = 1.0 / std::max(0.05, d);
          dp[ab] = d;
          idp[ab] = id;
          rp[ab] = rptr[ab];
          tp[ab] = (init_ptr != nullptr) ? init_ptr[ab] : (-rptr[ab] * id);
        }
      }
    }
    // Prebuild per-orbital off-diagonal coupling matrices C_j [deg_j, deg_j] for partial-weight
    // components only.
    std::vector<std::vector<double>> c_mat_j(n_act);
    std::size_t max_deg = 0;
    for (std::size_t j : iter_orbs) {
      const auto& nbrs = active_pair_nbrs[j];
      const std::size_t deg = nbrs.size();
      max_deg = std::max(max_deg, deg);
      c_mat_j[j].assign(deg * deg, 0.0);
      for (std::size_t u = 0; u < deg; ++u) {
        const std::size_t iu = nbrs[u];
        const double wuj = w_pair[pair_id(iu, j)];
        for (std::size_t v = 0; v < deg; ++v) {
          if (u == v) continue;
          const std::size_t kv = nbrs[v];
          c_mat_j[j][u * deg + v] = -wuj * w_pair[pair_id(kv, j)] * f_oo_act[iu * n_act + kv];
        }
      }
    }
    std::vector<double> t_col(max_deg * vv, 0.0);
    std::vector<double> r_col(max_deg * vv, 0.0);
    std::vector<double> res_pack(pack_len, 0.0);
    std::vector<double> dt_pack(pack_len, 0.0);
    std::vector<std::vector<double>> diis_v, diis_e;
    std::vector<double> diis_gram;  // incremental [m, m] dot-product matrix
    std::size_t diis_m = 0;
    for (std::size_t iter = 1; iter <= 128; ++iter) {
      // Diagonal Fock + RHS residual: res = rhs + (eps_a + eps_b - F_ii - F_jj) * T.
      for (std::size_t k = 0; k < pack_len; ++k) {
        res_pack[k] = rhs_pack[k] + denom_pack[k] * t_pack[k];
      }
      // Off-diagonal occupied Fock coupling via BLAS cpu_gemm per orbital j.
      for (std::size_t j : iter_orbs) {
        const auto& nbrs = active_pair_nbrs[j];
        const std::size_t deg = nbrs.size();
        if (deg <= 1) continue;
        for (std::size_t u = 0; u < deg; ++u) {
          const std::size_t k = nbrs[u];
          const std::size_t p_idx = pid_to_act[pair_id(k, j)];
          const double* src = t_pack.data() + p_idx * vv;
          double* dst = t_col.data() + u * vv;
          if (k <= j) {
            std::copy_n(src, vv, dst);
          } else {
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) dst[a * n_vir + b] = src[b * n_vir + a];
            }
          }
        }
        tensor::cpu_gemm('N', 'N', deg, vv, deg, c_mat_j[j].data(), t_col.data(), r_col.data(), 1.0,
                         0.0, plan);
        for (std::size_t u = 0; u < deg; ++u) {
          const std::size_t i = nbrs[u];
          const std::size_t p_idx = pid_to_act[pair_id(i, j)];
          const double* src = r_col.data() + u * vv;
          double* dst = res_pack.data() + p_idx * vv;
          if (i < j) {
            for (std::size_t ab = 0; ab < vv; ++ab) dst[ab] += src[ab];
          } else if (i == j) {
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                dst[a * n_vir + b] += src[a * n_vir + b] + src[b * n_vir + a];
              }
            }
          } else {
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) dst[a * n_vir + b] += src[b * n_vir + a];
            }
          }
        }
      }
      double rsq = 0.0;
      for (std::size_t k = 0; k < pack_len; ++k) {
        const double rv = res_pack[k];
        rsq += rv * rv;
        const double dt = -rv * inv_denom_pack[k];
        dt_pack[k] = dt;
        t_pack[k] += dt;
      }
      const double rms = std::sqrt(rsq / static_cast<double>(pack_len));
      if (rms < 1.0e-13) break;
      if (diis_m >= 8) {
        diis_v.erase(diis_v.begin());
        diis_e.erase(diis_e.begin());
        std::vector<double> next_g((diis_m - 1) * (diis_m - 1), 0.0);
        for (std::size_t p = 1; p < diis_m; ++p) {
          for (std::size_t q = 1; q < diis_m; ++q) {
            next_g[(p - 1) * (diis_m - 1) + (q - 1)] = diis_gram[p * diis_m + q];
          }
        }
        diis_gram = std::move(next_g);
        --diis_m;
      }
      diis_v.push_back(t_pack);
      diis_e.push_back(dt_pack);
      const std::size_t new_m = diis_m + 1;
      std::vector<double> next_g(new_m * new_m, 0.0);
      for (std::size_t p = 0; p < diis_m; ++p) {
        for (std::size_t q = 0; q < diis_m; ++q) next_g[p * new_m + q] = diis_gram[p * diis_m + q];
      }
      const double* en = diis_e.back().data();
      for (std::size_t p = 0; p < new_m; ++p) {
        const double* ep = diis_e[p].data();
        double dot = 0.0;
        for (std::size_t k = 0; k < pack_len; ++k) dot += ep[k] * en[k];
        next_g[p * new_m + diis_m] = dot;
        next_g[diis_m * new_m + p] = dot;
      }
      diis_gram = std::move(next_g);
      diis_m = new_m;
      while (diis_m >= 2) {
        const std::size_t dim = diis_m + 1;
        std::vector<double> inv_scale(diis_m, 1.0);
        double max_inv_scale = 0.0;
        for (std::size_t p = 0; p < diis_m; ++p) {
          const double diag_g = diis_gram[p * diis_m + p];
          inv_scale[p] = (diag_g > 1.0e-300) ? (1.0 / std::sqrt(diag_g)) : 1.0;
          max_inv_scale = std::max(max_inv_scale, inv_scale[p]);
        }
        if (max_inv_scale <= 0.0) max_inv_scale = 1.0;
        std::vector<double> bmat(dim * dim, 0.0), rhs_d(dim, 0.0);
        for (std::size_t p = 0; p < diis_m; ++p) {
          for (std::size_t q = 0; q < diis_m; ++q) {
            bmat[p * dim + q] = diis_gram[p * diis_m + q] * inv_scale[p] * inv_scale[q];
          }
          bmat[p * dim + p] += 1.0e-13;
          const double c = -inv_scale[p] / max_inv_scale;
          bmat[p * dim + diis_m] = c;
          bmat[diis_m * dim + p] = c;
        }
        rhs_d[diis_m] = -1.0 / max_inv_scale;
        // Small dim <= 9 Gaussian elimination with partial pivoting.
        bool solved = true;
        for (std::size_t col = 0; col < dim; ++col) {
          std::size_t piv = col;
          double best = std::abs(bmat[col * dim + col]);
          for (std::size_t r = col + 1; r < dim; ++r) {
            const double v = std::abs(bmat[r * dim + col]);
            if (v > best) {
              best = v;
              piv = r;
            }
          }
          if (best < 1.0e-18) {
            solved = false;
            break;
          }
          if (piv != col) {
            for (std::size_t c = col; c < dim; ++c) {
              std::swap(bmat[col * dim + c], bmat[piv * dim + c]);
            }
            std::swap(rhs_d[col], rhs_d[piv]);
          }
          const double inv_p = 1.0 / bmat[col * dim + col];
          for (std::size_t r = col + 1; r < dim; ++r) {
            const double f = bmat[r * dim + col] * inv_p;
            for (std::size_t c = col + 1; c < dim; ++c) {
              bmat[r * dim + c] -= f * bmat[col * dim + c];
            }
            rhs_d[r] -= f * rhs_d[col];
          }
        }
        if (solved) {
          for (std::size_t ii = dim; ii-- > 0;) {
            double s = rhs_d[ii];
            for (std::size_t c = ii + 1; c < dim; ++c) s -= bmat[ii * dim + c] * rhs_d[c];
            rhs_d[ii] = s / bmat[ii * dim + ii];
          }
          std::fill(t_pack.begin(), t_pack.end(), 0.0);
          for (std::size_t p = 0; p < diis_m; ++p) {
            const double w = rhs_d[p] * inv_scale[p];
            const double* vp = diis_v[p].data();
            for (std::size_t k = 0; k < pack_len; ++k) t_pack[k] += w * vp[k];
          }
          break;
        }
        diis_v.erase(diis_v.begin());
        diis_e.erase(diis_e.begin());
        std::vector<double> shrunk((diis_m - 1) * (diis_m - 1), 0.0);
        for (std::size_t p = 1; p < diis_m; ++p) {
          for (std::size_t q = 1; q < diis_m; ++q) {
            shrunk[(p - 1) * (diis_m - 1) + (q - 1)] = diis_gram[p * diis_m + q];
          }
        }
        diis_gram = std::move(shrunk);
        --diis_m;
      }
      for (std::size_t p_idx = 0; p_idx < n_act_p; ++p_idx) {
        const auto [i, j] = iter_pair_ij[p_idx];
        if (i == j) {
          double* tp = t_pack.data() + p_idx * vv;
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = a + 1; b < n_vir; ++b) {
              const double s = 0.5 * (tp[a * n_vir + b] + tp[b * n_vir + a]);
              tp[a * n_vir + b] = s;
              tp[b * n_vir + a] = s;
            }
          }
        }
      }
    }
    for (std::size_t p_idx = 0; p_idx < n_act_p; ++p_idx) {
      const auto [i, j] = iter_pair_ij[p_idx];
      const double* tp = t_pack.data() + p_idx * vv;
      double* tij = t_out.data() + (i * n_act + j) * vv;
      if (i == j) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            tij[a * n_vir + b] = 0.5 * (tp[a * n_vir + b] + tp[b * n_vir + a]);
          }
        }
      } else {
        double* tji = t_out.data() + (j * n_act + i) * vv;
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            tij[a * n_vir + b] = tp[a * n_vir + b];
            tji[b * n_vir + a] = tp[a * n_vir + b];
          }
        }
      }
    }
    return t_out;
  };

  // Accumulate <z, (dL) t> into bar_fock_rot and optional bar_w_pair (strictly O(N * V^2) when
  // use_pair_screened_lmp2 is active!).
  auto accum_lmp2_operator_vjp =
      [&](const std::vector<double>& z_in, const std::vector<double>& t_in,
          std::vector<double>& bar_fock_rot_out, std::vector<double>* bar_w_pair_opt) {
        if (!use_pair_screened_lmp2) {
          for (std::size_t i = 0; i < n_act; ++i) {
            for (std::size_t j = 0; j < n_act; ++j) {
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  const std::size_t idx = (i * n_act + j) * vv + a * n_vir + b;
                  const double zt = z_in[idx] * t_in[idx];
                  bar_fock_rot_out[(n_occ_full + a) * n_ri + (n_occ_full + a)] += zt;
                  bar_fock_rot_out[(n_occ_full + b) * n_ri + (n_occ_full + b)] += zt;
                }
              }
              for (std::size_t k = 0; k < n_act; ++k) {
                double dot = 0.0;
                for (std::size_t ab = 0; ab < vv; ++ab) {
                  dot += z_in[(i * n_act + j) * vv + ab] * t_in[(k * n_act + j) * vv + ab] +
                         z_in[(j * n_act + i) * vv + ab] * t_in[(j * n_act + k) * vv + ab];
                }
                bar_fock_rot_out[active_occ[i] * n_ri + active_occ[k]] -= dot;
              }
            }
          }
          return;
        }
        for (std::size_t p_idx = 0; p_idx < active_pids.size(); ++p_idx) {
          const auto [i, j] = active_pair_ij[p_idx];
          const double mult = (i == j) ? 1.0 : 2.0;
          const double* zp = z_in.data() + (i * n_act + j) * vv;
          const double* tp = t_in.data() + (i * n_act + j) * vv;
          double pair_dot = 0.0;
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const double zt = mult * zp[a * n_vir + b] * tp[a * n_vir + b];
              pair_dot += zt;
              bar_fock_rot_out[(n_occ_full + a) * n_ri + (n_occ_full + a)] += zt;
              bar_fock_rot_out[(n_occ_full + b) * n_ri + (n_occ_full + b)] += zt;
            }
          }
          bar_fock_rot_out[active_occ[i] * n_ri + active_occ[i]] -= pair_dot;
          bar_fock_rot_out[active_occ[j] * n_ri + active_occ[j]] -= pair_dot;
        }
        if (!localized_occupied) return;
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j : active_pair_nbrs[i]) {
            const std::size_t pid_ij = pair_id(i, j);
            const double wij = w_pair[pid_ij];
            const double* zij = z_in.data() + (i * n_act + j) * vv;
            for (std::size_t k : active_pair_nbrs[j]) {
              if (k == i) continue;
              const std::size_t pid_kj = pair_id(k, j);
              const double wkj = w_pair[pid_kj];
              const double* tkj = t_in.data() + (k * n_act + j) * vv;
              double d1 = 0.0;
              for (std::size_t ab = 0; ab < vv; ++ab) d1 += zij[ab] * tkj[ab];
              bar_fock_rot_out[active_occ[i] * n_ri + active_occ[k]] -= 2.0 * wij * wkj * d1;
              if (bar_w_pair_opt != nullptr) {
                const double fik = f_oo_act[i * n_act + k];
                (*bar_w_pair_opt)[pid_ij] -= 2.0 * wkj * fik * d1;
                (*bar_w_pair_opt)[pid_kj] -= 2.0 * wij * fik * d1;
              }
            }
          }
        }
      };

  auto apply_pair_sym_proj = [&](const std::vector<std::vector<double>>& proj,
                                 const std::vector<double>& src, bool active) {
    if (!active) return src;
    std::vector<double> dst(oo * vv, 0.0);
    std::vector<double> tmp_vv(vv, 0.0), out_vv(vv, 0.0);
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t j = i; j < n_act; ++j) {
        const std::size_t pid = pair_id(i, j);
        if (use_pair_screened_lmp2 && w_pair[pid] == 0.0) continue;
        const double* sptr = src.data() + (i * n_act + j) * vv;
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, proj[pid].data(), sptr, tmp_vv.data(), 1.0,
                         0.0, plan);
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp_vv.data(), proj[pid].data(),
                         out_vv.data(), 1.0, 0.0, plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            dst[(i * n_act + j) * vv + a * n_vir + b] = out_vv[a * n_vir + b];
            if (i != j) {
              dst[(j * n_act + i) * vv + b * n_vir + a] = out_vv[a * n_vir + b];
            }
          }
        }
      }
    }
    return dst;
  };

  const bool cc_pno_needed = options.include_ccsd && options.enable_pno_filter;
  const bool need_pair_dens =
      options.enable_mp2_pno || options.enable_pno_filter ||
      (options.include_ccsd && options.triples_model != SmoothTriplesModel::None);
  const bool need_pno_eigs = options.enable_mp2_pno || options.enable_pno_filter;
  const bool need_mp2_ord_solve =
      !(use_pair_screened_lmp2 && f12_active && !need_pair_dens && !options.include_ccsd &&
        !options.enable_mp2_pno && options.skip_separate_mp2_ord_forces &&
        !options.enable_tplus_scaling);
  const std::vector<double> g_pao_buf =
      options.enable_pao_domain ? apply_pair_sym_proj(f_pao, g_full, true) : std::vector<double>{};
  const std::vector<double>& g_pao = options.enable_pao_domain ? g_pao_buf : g_full;
  const std::vector<double> t2_seed =
      need_mp2_ord_solve ? solve_mp2_amplitudes(g_pao) : std::vector<double>{};

  // Pair densities D_p(t2_seed) and independent smooth MP2-PNO & CC-PNO spectral projectors.
  // Allocate per-pair dense matrices only when the corresponding filter or consumer is enabled;
  // inactive projectors share a single [n_vir, n_vir] identity matrix (#3621).
  const bool use_compressed_pno = use_pair_compressed_ri && use_sparse_cc &&
                                  !options.enable_pao_domain && !options.enable_mp2_pno &&
                                  options.enable_pno_filter;
  const bool w_lo_active = options.enable_pao_domain || options.enable_mp2_pno;
  const bool w_cc_active =
      options.include_ccsd && (options.enable_pao_domain || options.enable_pno_filter);
  const bool need_dense_p_cc = cc_pno_needed && (!use_sparse_cc || options.enable_pao_domain);
  std::vector<double> id_vv(vv, 0.0);
  for (std::size_t a = 0; a < n_vir; ++a) id_vv[a * n_vir + a] = 1.0;
  std::vector<std::vector<double>> pair_dens_p(
      (need_pair_dens && !use_compressed_pno) ? n_pairs : 0, (need_pair_dens && !use_compressed_pno)
                                                                 ? std::vector<double>(vv, 0.0)
                                                                 : std::vector<double>{});
  std::vector<tensor::CpuSymmetricEigenResult> pno_eigs(
      (need_pno_eigs && !use_compressed_pno) ? n_pairs : 0);
  std::vector<tensor::CpuSymmetricEigenResult> pno_loc_eigs(use_compressed_pno ? n_pairs : 0);
  std::vector<std::vector<double>> p_mp2(
      options.enable_mp2_pno ? n_pairs : 0,
      options.enable_mp2_pno ? std::vector<double>(vv, 0.0) : std::vector<double>{});
  std::vector<std::vector<double>> p_cc(
      need_dense_p_cc ? n_pairs : 0,
      need_dense_p_cc ? std::vector<double>(vv, 0.0) : std::vector<double>{});
  std::vector<std::vector<double>> w_lo(w_lo_active ? n_pairs : 0);
  std::vector<std::vector<double>> w_cc(
      (w_cc_active && (!use_sparse_cc || options.enable_pao_domain)) ? n_pairs : 0);
  auto w_lo_ref = [&](std::size_t pid) -> const std::vector<double>& {
    return w_lo_active ? w_lo[pid] : id_vv;
  };
  auto w_cc_ref = [&](std::size_t pid) -> const std::vector<double>& {
    return w_cc_active ? w_cc[pid] : id_vv;
  };
  double sum_mp2_pno_rank = 0.0, min_mp2_pno_rank = static_cast<double>(n_vir);
  double sum_pno_rank = 0.0, min_pno_rank = static_cast<double>(n_vir);

  // Symmetric Jordan composition W = 0.5 * (F * P + P * F): exact identity preservation when
  // either F = I or P = I (avoiding F^2 squaring when P = I), symmetric, and C-infinity smooth.
  auto compose_sym_f_p_f = [&](const std::vector<double>& fmat, const std::vector<double>& pmat,
                               bool f_on, bool p_on) {
    if (!f_on && !p_on) return id_vv;
    if (f_on && !p_on) return fmat;
    if (!f_on && p_on) return pmat;
    std::vector<double> fp(vv, 0.0), out(vv, 0.0);
    tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, fmat.data(), pmat.data(), fp.data(), 1.0, 0.0,
                     plan);
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        out[a * n_vir + b] = 0.5 * (fp[a * n_vir + b] + fp[b * n_vir + a]);
      }
    }
    return out;
  };

  for (std::size_t i = 0; i < n_act; ++i) {
    for (std::size_t j = i; j < n_act; ++j) {
      const std::size_t pid = pair_id(i, j);
      if (use_pair_screened_lmp2 && w_pair[pid] == 0.0) continue;
      if (use_compressed_pno) {
        // Exact O(1)-rank pair-local PNO compression: eigendecompose
        //   D_loc = L_p^T * D_p * L_p = (M_vir D_p M_vir) in Q_vir[pid] (r_v x r_v),
        // where L_p = Q_vir * diag(lam_vir). Nonzero eigenpairs of M_vir D_p M_vir equal
        // (n_k, Q_vir * v_k) identically, keeping PNO AO/pair support strictly O(1)!
        const auto& pv = pair_proj[pid].vir;
        const std::size_t rv = pv.r;
        const double scale_p = (i == j) ? 0.5 : 1.0;
        const double* t_ptr = t2_seed.data() + (i * n_act + j) * vv;
        if (rv > 0) {
          std::vector<double> a1(n_vir * rv, 0.0), a2(n_vir * rv, 0.0);
          if (pv.use_global) {
            std::copy_n(t_ptr, vv, a1.data());
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) a2[a * n_vir + b] = t_ptr[b * n_vir + a];
            }
          } else {
            std::vector<double> l_mat(n_vir * rv, 0.0);
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t u = 0; u < rv; ++u) {
                l_mat[a * rv + u] = pv.q_basis[a * rv + u] * pv.lam[u];
              }
            }
            tensor::cpu_gemm('N', 'N', n_vir, rv, n_vir, t_ptr, l_mat.data(), a1.data(), 1.0, 0.0,
                             plan);
            tensor::cpu_gemm('T', 'N', n_vir, rv, n_vir, t_ptr, l_mat.data(), a2.data(), 1.0, 0.0,
                             plan);
          }
          std::vector<double> a1_t(n_vir * rv, 0.0), a2_t(n_vir * rv, 0.0);
          for (std::size_t k = 0; k < n_vir * rv; ++k) {
            a1_t[k] = 2.0 * a1[k] - a2[k];
            a2_t[k] = 2.0 * a2[k] - a1[k];
          }
          std::vector<double> d_loc(rv * rv, 0.0);
          tensor::cpu_gemm('T', 'N', rv, rv, n_vir, a2_t.data(), a2.data(), d_loc.data(),
                           0.5 * scale_p, 0.0, plan);
          tensor::cpu_gemm('T', 'N', rv, rv, n_vir, a2.data(), a2_t.data(), d_loc.data(),
                           0.5 * scale_p, 1.0, plan);
          tensor::cpu_gemm('T', 'N', rv, rv, n_vir, a1_t.data(), a1.data(), d_loc.data(),
                           0.5 * scale_p, 1.0, plan);
          tensor::cpu_gemm('T', 'N', rv, rv, n_vir, a1.data(), a1_t.data(), d_loc.data(),
                           0.5 * scale_p, 1.0, plan);
          for (std::size_t u = 0; u < rv; ++u) {
            for (std::size_t v = u + 1; v < rv; ++v) {
              const double s = 0.5 * (d_loc[u * rv + v] + d_loc[v * rv + u]);
              d_loc[u * rv + v] = s;
              d_loc[v * rv + u] = s;
            }
          }
          pno_loc_eigs[pid] = tensor::cpu_symmetric_eigen(std::move(d_loc), rv, plan);
        }
        sum_mp2_pno_rank += static_cast<double>(n_vir);
        double rank = 0.0;
        for (double ev : pno_loc_eigs[pid].values) {
          rank += quintic_smoothstep(ev, options.pno_n_lo, options.pno_n_hi);
        }
        sum_pno_rank += rank;
        min_pno_rank = std::min(min_pno_rank, rank);
        continue;
      }
      if (need_pair_dens) {
        const double scale_p = (i == j) ? 0.5 : 1.0;
        const double* t_ptr = t2_seed.data() + (i * n_act + j) * vv;
        std::vector<double> t_tilde(vv, 0.0);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            t_tilde[a * n_vir + b] = 2.0 * t_ptr[a * n_vir + b] - t_ptr[b * n_vir + a];
          }
        }
        std::vector<double> d_mat(vv, 0.0);
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, t_tilde.data(), t_ptr, d_mat.data(),
                         0.5 * scale_p, 0.0, plan);
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, t_ptr, t_tilde.data(), d_mat.data(),
                         0.5 * scale_p, 1.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, t_tilde.data(), t_ptr, d_mat.data(),
                         0.5 * scale_p, 1.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, t_ptr, t_tilde.data(), d_mat.data(),
                         0.5 * scale_p, 1.0, plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = a + 1; b < n_vir; ++b) {
            const double s = 0.5 * (d_mat[a * n_vir + b] + d_mat[b * n_vir + a]);
            d_mat[a * n_vir + b] = s;
            d_mat[b * n_vir + a] = s;
          }
        }
        pair_dens_p[pid] = d_mat;
        if (need_pno_eigs) {
          pno_eigs[pid] = tensor::cpu_symmetric_eigen(d_mat, n_vir, plan);
        }
      }
      if (!options.enable_mp2_pno) {
        sum_mp2_pno_rank += static_cast<double>(n_vir);
      } else {
        std::vector<double> q_w(vv, 0.0);
        double rank = 0.0;
        for (std::size_t k = 0; k < n_vir; ++k) {
          const double wk =
              quintic_smoothstep(pno_eigs[pid].values[k], options.mp2_n_lo, options.mp2_n_hi);
          rank += wk;
          for (std::size_t a = 0; a < n_vir; ++a) {
            q_w[a * n_vir + k] = pno_eigs[pid].vectors[a * n_vir + k] * wk;
          }
        }
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, q_w.data(), pno_eigs[pid].vectors.data(),
                         p_mp2[pid].data(), 1.0, 0.0, plan);
        sum_mp2_pno_rank += rank;
        min_mp2_pno_rank = std::min(min_mp2_pno_rank, rank);
      }
      if (!options.enable_pno_filter) {
        sum_pno_rank += static_cast<double>(n_vir);
      } else if (!need_dense_p_cc || w_pair[pid] == 0.0) {
        // Compute scalar PNO rank without multiplying dense [n_vir, n_vir] p_cc/w_cc for
        // MP2-only, sparse-CC-without-PAO, or screened w_pair == 0 pairs.
        double rank = 0.0;
        for (std::size_t k = 0; k < n_vir; ++k) {
          rank += quintic_smoothstep(pno_eigs[pid].values[k], options.pno_n_lo, options.pno_n_hi);
        }
        sum_pno_rank += rank;
        min_pno_rank = std::min(min_pno_rank, rank);
      } else {
        std::vector<double> q_w(vv, 0.0);
        double rank = 0.0;
        for (std::size_t k = 0; k < n_vir; ++k) {
          const double wk =
              quintic_smoothstep(pno_eigs[pid].values[k], options.pno_n_lo, options.pno_n_hi);
          rank += wk;
          for (std::size_t a = 0; a < n_vir; ++a) {
            q_w[a * n_vir + k] = pno_eigs[pid].vectors[a * n_vir + k] * wk;
          }
        }
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, q_w.data(), pno_eigs[pid].vectors.data(),
                         p_cc[pid].data(), 1.0, 0.0, plan);
        sum_pno_rank += rank;
        min_pno_rank = std::min(min_pno_rank, rank);
      }
      if (w_lo_active) {
        w_lo[pid] = compose_sym_f_p_f(options.enable_pao_domain ? f_pao[pid] : id_vv,
                                      options.enable_mp2_pno ? p_mp2[pid] : id_vv,
                                      options.enable_pao_domain, options.enable_mp2_pno);
      }
      if (w_cc_active && (!use_sparse_cc || options.enable_pao_domain) && w_pair[pid] > 0.0) {
        w_cc[pid] = compose_sym_f_p_f(options.enable_pao_domain ? f_pao[pid] : id_vv,
                                      cc_pno_needed ? p_cc[pid] : id_vv, options.enable_pao_domain,
                                      cc_pno_needed);
      }
    }
  }

  const bool lo_vir_active = w_lo_active;
  const bool cc_vir_active = w_cc_active;
  const std::vector<double> g_mp2_buf =
      lo_vir_active ? apply_pair_sym_proj(w_lo, g_full, true) : std::vector<double>{};
  const std::vector<double>& g_mp2 = lo_vir_active ? g_mp2_buf : g_full;
  const std::vector<double> t2_mp2_ord_buf = (need_mp2_ord_solve && options.enable_mp2_pno)
                                                 ? solve_mp2_amplitudes(g_mp2)
                                                 : std::vector<double>{};
  const std::vector<double>& t2_mp2_ord =
      (need_mp2_ord_solve && options.enable_mp2_pno) ? t2_mp2_ord_buf : t2_seed;

  double mp2_ord_energy = 0.0;
  std::vector<double> e_mp2_occ(n_act, 0.0);
  if (need_mp2_ord_solve) {
    if (use_pair_screened_lmp2) {
      for (const auto& [i, j] : active_pair_ij) {
        const double mult = (i == j) ? 1.0 : 2.0;
        const double* tp = t2_mp2_ord.data() + (i * n_act + j) * vv;
        const double* gp = g_mp2.data() + (i * n_act + j) * vv;
        double e_ij = 0.0;
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            e_ij += (2.0 * tp[a * n_vir + b] - tp[b * n_vir + a]) * gp[a * n_vir + b];
          }
        }
        mp2_ord_energy += mult * e_ij;
        e_mp2_occ[i] += 0.5 * mult * e_ij;
        e_mp2_occ[j] += 0.5 * mult * e_ij;
      }
    } else {
      for (std::size_t i = 0; i < n_act; ++i) {
        for (std::size_t j = 0; j < n_act; ++j) {
          double e_ij = 0.0;
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const std::size_t ij_ab = (i * n_act + j) * vv + a * n_vir + b;
              const std::size_t ij_ba = (i * n_act + j) * vv + b * n_vir + a;
              e_ij += (2.0 * t2_mp2_ord[ij_ab] - t2_mp2_ord[ij_ba]) * g_mp2[ij_ab];
            }
          }
          mp2_ord_energy += e_ij;
          e_mp2_occ[i] += 0.5 * e_ij;
          e_mp2_occ[j] += 0.5 * e_ij;
        }
      }
    }
  }

  // Build smooth pair- & low-order-virtual-weighted C-coupling:
  //   c_eff_full[i, j] = w_pair[pid] * W_lo[pid] c_sp_raw[i, j] W_lo[pid],
  // and solve exact matched coupled MP2-F12 amplitudes `t2_mp2_f12`.
  const bool need_c_eff_full = f12_active && (!use_pair_screened_lmp2 || lo_vir_active ||
                                              (options.include_ccsd && !use_sparse_cc));
  std::vector<double> c_eff_full(need_c_eff_full ? (oo * vv) : 0, 0.0);
  std::vector<double> rhs_mp2_f12(f12_active ? (oo * vv) : 0, 0.0);
  if (f12_active) {
    if (!need_c_eff_full) {
      for (const auto& [i, j] : active_pair_ij) {
        const std::size_t pid = pair_id(i, j);
        const double wp = w_pair[pid];
        const std::size_t ij_off = (i * n_act + j) * vv;
        const double* gp = g_mp2.data() + ij_off;
        const double* cs = c_sp_raw.data() + ij_off;
        double* rp = rhs_mp2_f12.data() + ij_off;
        for (std::size_t ab = 0; ab < vv; ++ab) rp[ab] = gp[ab] + wp * cs[ab];
        if (i != j) {
          const std::size_t ji_off = (j * n_act + i) * vv;
          const double* gp_ji = g_mp2.data() + ji_off;
          const double* cs_ji = c_sp_raw.data() + ji_off;
          double* rp_ji = rhs_mp2_f12.data() + ji_off;
          for (std::size_t ab = 0; ab < vv; ++ab) rp_ji[ab] = gp_ji[ab] + wp * cs_ji[ab];
        }
      }
    } else {
      std::vector<double> tmp_vv(vv, 0.0), proj_vv(vv, 0.0);
      for (std::size_t i = 0; i < n_act; ++i) {
        for (std::size_t j = i; j < n_act; ++j) {
          const std::size_t pid = pair_id(i, j);
          const double wp = w_pair[pid];
          if (wp == 0.0) continue;
          const double* cs = c_sp_raw.data() + (i * n_act + j) * vv;
          if (!lo_vir_active) {
            for (std::size_t ab = 0; ab < vv; ++ab) proj_vv[ab] = wp * cs[ab];
          } else {
            tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, w_lo_ref(pid).data(), cs, tmp_vv.data(),
                             1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp_vv.data(), w_lo_ref(pid).data(),
                             proj_vv.data(), wp, 0.0, plan);
          }
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              c_eff_full[(i * n_act + j) * vv + a * n_vir + b] = proj_vv[a * n_vir + b];
              if (i != j) {
                c_eff_full[(j * n_act + i) * vv + b * n_vir + a] = proj_vv[a * n_vir + b];
              }
            }
          }
        }
      }
      for (std::size_t k = 0; k < oo * vv; ++k) rhs_mp2_f12[k] = g_mp2[k] + c_eff_full[k];
    }
  }
  const std::vector<double> t2_mp2_f12_buf =
      f12_active ? solve_mp2_amplitudes(rhs_mp2_f12, !t2_mp2_ord.empty() ? &t2_mp2_ord : nullptr)
                 : std::vector<double>{};
  const std::vector<double>& t2_mp2_f12 = f12_active ? t2_mp2_f12_buf : t2_mp2_ord;
  double e_mp2_coupled = mp2_ord_energy;
  if (f12_active) {
    e_mp2_coupled = 0.0;
    if (use_pair_screened_lmp2) {
      for (const auto& [i, j] : active_pair_ij) {
        const double mult = (i == j) ? 1.0 : 2.0;
        const double* tp = t2_mp2_f12.data() + (i * n_act + j) * vv;
        const double* rp = rhs_mp2_f12.data() + (i * n_act + j) * vv;
        double e_ij = 0.0;
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            e_ij += (2.0 * tp[a * n_vir + b] - tp[b * n_vir + a]) * rp[a * n_vir + b];
          }
        }
        e_mp2_coupled += mult * e_ij;
        e_f12_occ[i] += 0.5 * mult * e_ij;
        e_f12_occ[j] += 0.5 * mult * e_ij;
      }
    } else {
      for (std::size_t i = 0; i < n_act; ++i) {
        for (std::size_t j = 0; j < n_act; ++j) {
          double e_ij = 0.0;
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const std::size_t ij_ab = (i * n_act + j) * vv + a * n_vir + b;
              const std::size_t ij_ba = (i * n_act + j) * vv + b * n_vir + a;
              e_ij += (2.0 * t2_mp2_f12[ij_ab] - t2_mp2_f12[ij_ba]) * rhs_mp2_f12[ij_ab];
            }
          }
          e_mp2_coupled += e_ij;
          e_f12_occ[i] += 0.5 * e_ij;
          e_f12_occ[j] += 0.5 * e_ij;
        }
      }
    }
    for (std::size_t i = 0; i < n_act; ++i) e_f12_occ[i] -= e_mp2_occ[i];
  }
  const std::size_t w_after_lmp2 = total_work;
  const double t_lmp2_sec = elapsed_sec(t_mp20, Clock::now()) - t_pairf12_sec - t_fx_sec;
  const double local_mp2_f12_energy =
      f12_active ? (e_mp2_coupled + e_f12_uncoupled_total + e_f12_fx_offdiag_total)
                 : mp2_ord_energy;
  const double mp2_f12_correction_energy =
      f12_active ? (local_mp2_f12_energy - mp2_ord_energy) : 0.0;
  timing.mp2_f12_sec += elapsed_sec(t_mp20, Clock::now());

  // Helpers shared by MP2-ord, MP2-F12, and ΔCCSD-F12b force pullbacks:
  auto accum_bar_w_pair_to_d_atom = [&](std::size_t i, std::size_t j, std::size_t pid, double bw,
                                        RotatedCotangentAccum& acc) {
    if (i == j || !options.enable_pair_screening || bw == 0.0) return;
    const double coeff = bw * dw_pair_ds[pid];
    if (coeff == 0.0) return;
    for (std::size_t a = 0; a < n_atoms; ++a) {
      acc.bar_d_atom[i * n_atoms + a] += coeff * d_atom[j * n_atoms + a];
      acc.bar_d_atom[j * n_atoms + a] += coeff * d_atom[i * n_atoms + a];
    }
  };

  // Pull back purely Q-orthogonal low-rank cotangents B_L [r2, n1] (B_L * Q1 == 0) and/or
  // B_R [r1, n2] (B_R * Q2 == 0) of a robust DF pair matrix G[n1, n2] on blocks (b1, b2)
  // in {0=occ, 1=vir, 2=cabs} into adj.u_bar_{occ,vir,cabs}.
  auto pullback_robust_df_perp = [&](std::size_t p_act, std::size_t q_act, std::size_t p_full,
                                     std::size_t q_full, bool diag, const LocalFitPairOp& fop,
                                     const PairProjectedBlocks& blk, const SmoothRiPairProj& proj,
                                     SmoothRiPairAdj& adj, int b1, int b2, std::size_t raw_fam,
                                     const std::vector<double>& raw_op_p,
                                     const std::vector<double>& raw_op_q,
                                     const std::vector<double>& raw_op_red_p,
                                     const std::vector<double>& raw_op_red_q,
                                     const std::vector<double>& m_mat, const double* b_l_r2_n1,
                                     const double* b_r_r1_n2) {
    const std::size_t m_fit = blk.m_aux;
    const std::size_t r_ri = blk.r_ri;
    if (m_fit == 0 || r_ri == 0) return;
    const f12_proj_detail::SmoothProjectorOp* ops[3] = {&proj.occ, &proj.vir, &proj.cabs};
    std::vector<double>* ubs[3] = {&adj.u_bar_occ, &adj.u_bar_vir, &adj.u_bar_cabs};
    const std::size_t full_offs[3] = {0, n_occ_full, n_mo_full};
    const std::size_t red_offs[3] = {0, proj.r_occ(), proj.r_obs()};
    const std::size_t rdims[3] = {proj.r_occ(), proj.r_vir(), proj.r_cabs()};
    const std::size_t r1 = rdims[b1], r2 = rdims[b2];
    const std::size_t n1 = ops[b1]->n_orb, n2 = ops[b2]->n_orb;
    const auto& fq_red = diag ? blk.fit_i : blk.fit_j;
    const std::size_t fit_fam = fop.use_global_fit ? 0 : 1;
    const bool has_fit_cache = ri_slice_cache.active && ri_slice_cache.family_present[fit_fam] &&
                               !ri_slice_cache.aux_union[p_act].empty() &&
                               ops[b1]->fixed_indices.empty();
    const bool has_raw_cache = ri_slice_cache.active && ri_slice_cache.family_present[raw_fam] &&
                               !ri_slice_cache.aux_union[p_act].empty() &&
                               ops[b1]->fixed_indices.empty();
    if (b_l_r2_n1 != nullptr && r2 > 0 && n1 > 0 && !ops[b1]->use_global &&
        !ops[b1]->active_ao.empty() &&
        std::any_of(b_l_r2_n1, b_l_r2_n1 + r2 * n1, [](double v) { return v != 0.0; })) {
      std::vector<double> fq2(m_fit * r2, 0.0), rq2(m_fit * r2, 0.0);
      for (std::size_t p = 0; p < m_fit; ++p) {
        std::copy_n(fq_red.data() + p * r_ri + red_offs[b2], r2, fq2.data() + p * r2);
        std::copy_n(raw_op_red_q.data() + p * r_ri + red_offs[b2], r2, rq2.data() + p * r2);
      }
      std::vector<double> z2 = rq2;
      tensor::cpu_gemm('N', 'N', m_fit, r2, m_fit, m_mat.data(), fq2.data(), z2.data(), -1.0, 1.0,
                       plan);
      std::vector<double> a_fp;
      const double* a_fp_ptr = z2.data();
      std::vector<double> src_fp_buf;
      const double* src_fp_ptr =
          (fop.use_global_fit && !has_fit_cache) ? fit_rot[p_full].data() : nullptr;
      if (!fop.use_global_fit) {
        a_fp.assign(m_fit * r2, 0.0);
        tensor::cpu_gemm('T', 'N', m_fit, r2, m_fit, fop.k_fit_act.data(), z2.data(), a_fp.data(),
                         1.0, 0.0, plan);
        a_fp_ptr = a_fp.data();
        if (!has_fit_cache) {
          src_fp_buf = gather_aux_rows(raw_coul_rot[p_full], n_ri, fop);
          src_fp_ptr = src_fp_buf.data();
        }
      }
      f12_proj_detail::pullback_slice_right_block_perp_cached(
          p_act, fit_fam, b1, fop.active_aux, fop.use_global_fit, ri_slice_cache, src_fp_ptr, m_fit,
          n_ri, full_offs[b1], a_fp_ptr, b_l_r2_n1, r2, *ops[b1], *ubs[b1], plan, total_work);
      std::vector<double> src_rp;
      if (!has_raw_cache) src_rp = gather_aux_rows(raw_op_p, n_ri, fop);
      f12_proj_detail::pullback_slice_right_block_perp_cached(
          p_act, raw_fam, b1, fop.active_aux, fop.use_global_fit, ri_slice_cache,
          src_rp.empty() ? nullptr : src_rp.data(), m_fit, n_ri, full_offs[b1], fq2.data(),
          b_l_r2_n1, r2, *ops[b1], *ubs[b1], plan, total_work);
    }
    if (b_r_r1_n2 != nullptr && r1 > 0 && n2 > 0 && !ops[b2]->use_global &&
        !ops[b2]->active_ao.empty() &&
        std::any_of(b_r_r1_n2, b_r_r1_n2 + r1 * n2, [](double v) { return v != 0.0; })) {
      const bool has_fit_q = ri_slice_cache.active && ri_slice_cache.family_present[fit_fam] &&
                             !ri_slice_cache.aux_union[q_act].empty() &&
                             ops[b2]->fixed_indices.empty();
      const bool has_raw_q = ri_slice_cache.active && ri_slice_cache.family_present[raw_fam] &&
                             !ri_slice_cache.aux_union[q_act].empty() &&
                             ops[b2]->fixed_indices.empty();
      std::vector<double> fp1(m_fit * r1, 0.0), rp1(m_fit * r1, 0.0);
      for (std::size_t p = 0; p < m_fit; ++p) {
        std::copy_n(blk.fit_i.data() + p * r_ri + red_offs[b1], r1, fp1.data() + p * r1);
        std::copy_n(raw_op_red_p.data() + p * r_ri + red_offs[b1], r1, rp1.data() + p * r1);
      }
      std::vector<double> w1 = rp1;
      tensor::cpu_gemm('N', 'N', m_fit, r1, m_fit, m_mat.data(), fp1.data(), w1.data(), -1.0, 1.0,
                       plan);
      std::vector<double> src_rq;
      if (!has_raw_q) src_rq = gather_aux_rows(raw_op_q, n_ri, fop);
      f12_proj_detail::pullback_slice_right_block_perp_cached(
          q_act, raw_fam, b2, fop.active_aux, fop.use_global_fit, ri_slice_cache,
          src_rq.empty() ? nullptr : src_rq.data(), m_fit, n_ri, full_offs[b2], fp1.data(),
          b_r_r1_n2, r1, *ops[b2], *ubs[b2], plan, total_work);
      std::vector<double> a_fq;
      const double* a_fq_ptr = w1.data();
      std::vector<double> src_fq_buf;
      const double* src_fq_ptr =
          (fop.use_global_fit && !has_fit_q) ? fit_rot[q_full].data() : nullptr;
      if (!fop.use_global_fit) {
        a_fq.assign(m_fit * r1, 0.0);
        tensor::cpu_gemm('T', 'N', m_fit, r1, m_fit, fop.k_fit_act.data(), w1.data(), a_fq.data(),
                         1.0, 0.0, plan);
        a_fq_ptr = a_fq.data();
        if (!has_fit_q) {
          src_fq_buf = gather_aux_rows(raw_coul_rot[q_full], n_ri, fop);
          src_fq_ptr = src_fq_buf.data();
        }
      }
      f12_proj_detail::pullback_slice_right_block_perp_cached(
          q_act, fit_fam, b2, fop.active_aux, fop.use_global_fit, ri_slice_cache, src_fq_ptr, m_fit,
          n_ri, full_offs[b2], a_fq_ptr, b_r_r1_n2, r1, *ops[b2], *ubs[b2], plan, total_work);
    }
  };

  auto accum_bar_g_pair_to_slices = [&](const PairProjectedBlocks& blk,
                                        const SmoothRiPairProj* pproj, bool diag,
                                        const std::vector<double>& bar_g,
                                        std::vector<double>& bar_fit_i,
                                        std::vector<double>& bar_raw_coul_j_or_i) {
    const std::size_t m_fit = blk.m_aux;
    if (m_fit == 0) return;
    const bool comp = (pproj != nullptr && pproj->active);
    const std::size_t ro = comp ? pproj->r_occ() : n_occ_full;
    const std::size_t rv = comp ? pproj->r_vir() : n_vir;
    const std::size_t rri = blk.r_ri;
    std::vector<double> fi(m_fit * rv, 0.0), rj(m_fit * rv, 0.0);
    const auto& rc_j = diag ? blk.raw_coul_i : blk.raw_coul_j;
    for (std::size_t p = 0; p < m_fit; ++p) {
      std::copy_n(blk.fit_i.data() + p * rri + ro, rv, fi.data() + p * rv);
      std::copy_n(rc_j.data() + p * rri + ro, rv, rj.data() + p * rv);
    }
    std::vector<double> bfi(m_fit * rv, 0.0), brj(m_fit * rv, 0.0);
    tensor::cpu_gemm('N', 'T', m_fit, rv, rv, rj.data(), bar_g.data(), bfi.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', m_fit, rv, rv, fi.data(), bar_g.data(), brj.data(), 1.0, 0.0, plan);
    for (std::size_t p = 0; p < m_fit; ++p) {
      double* bf = bar_fit_i.data() + p * rri + ro;
      double* br = bar_raw_coul_j_or_i.data() + p * rri + ro;
      for (std::size_t a = 0; a < rv; ++a) {
        bf[a] += bfi[p * rv + a];
        br[a] += brj[p * rv + a];
      }
    }
  };

  // Pull back pair-local bar_c_raw[pid] -> bar_fock_rot, bar_fit_{i,j}, bar_raw_f12_{i,j},
  // bar_metric_f12 (using active-aux & optional smooth O(1)-rank RI projector).
  std::vector<double> f_vc_rot(n_vir * n_cabs, 0.0);
  if (f12_active) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t x = 0; x < n_cabs; ++x) {
        f_vc_rot[a * n_cabs + x] = fock_rot[(n_occ_full + a) * n_ri + (n_mo_full + x)];
      }
    }
  }
  auto pullback_pair_c_to_slices =
      [&](std::size_t i_full, std::size_t j_full, const LocalFitPairOp& fop,
          const PairProjectedBlocks& blk, const SmoothRiPairProj* pproj, SmoothRiPairAdj* padj,
          bool diag, const std::vector<double>& bar_c_dir, const std::vector<double>& bar_c_full,
          std::vector<double>& bar_fit_i, std::vector<double>& bar_fit_j,
          std::vector<double>& bar_raw_f12_i, std::vector<double>& bar_raw_f12_j,
          std::vector<double>& bar_fock_out, std::vector<double>& bar_metric_f12) {
        const std::size_t m_fit = blk.m_aux;
        if (!blk.has_f12_blocks || m_fit == 0) return;
        const bool any_dir =
            std::any_of(bar_c_dir.begin(), bar_c_dir.end(), [](double v) { return v != 0.0; });
        const bool any_full =
            !bar_c_full.empty() &&
            std::any_of(bar_c_full.begin(), bar_c_full.end(), [](double v) { return v != 0.0; });
        if (!any_dir && !any_full) return;
        const bool comp = (pproj != nullptr && pproj->active);
        const std::size_t ro = comp ? pproj->r_occ() : n_occ_full;
        const std::size_t rv = comp ? pproj->r_vir() : n_vir;
        const std::size_t rc = comp ? pproj->r_cabs() : n_cabs;
        const std::size_t robs = blk.r_obs;
        const std::size_t rri = blk.r_ri;
        const auto& fj = diag ? blk.fit_i : blk.fit_j;
        const auto& rfj = diag ? blk.raw_f12_i : blk.raw_f12_j;
        auto& bfj = diag ? bar_fit_i : bar_fit_j;
        auto& brfj = diag ? bar_raw_f12_i : bar_raw_f12_j;

        std::vector<double> f_vc_sub;
        const double* f_vc_ptr = f_vc_rot.data();
        if (comp) {
          f_vc_sub =
              f12_proj_detail::project_mat_block(fock_rot.data(), n_ri, n_occ_full, n_mo_full,
                                                 pproj->vir, pproj->cabs, plan, total_work);
          f_vc_ptr = f_vc_sub.data();
        }

        const std::vector<double> m_f12_buf =
            fop.use_global_fit ? std::vector<double>{}
                               : gather_aux_submatrix(state.metric_f12, n_aux, fop);
        const auto& m_f12 = fop.use_global_fit ? state.metric_f12 : m_f12_buf;
        std::vector<double> bar_m_f12_sub(fop.use_global_fit ? 0 : (m_fit * m_fit), 0.0);
        auto& bm_f12 = fop.use_global_fit ? bar_metric_f12 : bar_m_f12_sub;

        const auto gem_vc = build_robust_df_pair_matrix_local(
            m_fit, rri, rv, ro, rc, robs, blk.fit_i, fj, blk.raw_f12_i, rfj, m_f12, total_work);
        const auto gem_cv = build_robust_df_pair_matrix_local(
            m_fit, rri, rc, robs, rv, ro, blk.fit_i, fj, blk.raw_f12_i, rfj, m_f12, total_work);
        if (any_dir) {
          std::vector<double> bar_gem_vc(rv * rc, 0.0);
          std::vector<double> bar_gem_cv(rc * rv, 0.0);
          std::vector<double> bar_f_vc(rv * rc, 0.0);
          tensor::cpu_gemm('N', 'N', rv, rc, rv, bar_c_dir.data(), f_vc_ptr, bar_gem_vc.data(), 1.0,
                           0.0, plan);
          tensor::cpu_gemm('T', 'N', rv, rc, rv, bar_c_dir.data(), gem_vc.data(), bar_f_vc.data(),
                           1.0, 1.0, plan);
          tensor::cpu_gemm('N', 'T', rv, rc, rv, bar_c_dir.data(), gem_cv.data(), bar_f_vc.data(),
                           1.0, 1.0, plan);
          tensor::cpu_gemm('T', 'N', rc, rv, rv, f_vc_ptr, bar_c_dir.data(), bar_gem_cv.data(), 1.0,
                           0.0, plan);
          if (comp) {
            f12_proj_detail::pullback_mat_block(fock_rot.data(), n_ri, n_occ_full, n_mo_full,
                                                bar_f_vc.data(), rc, 0, 0, pproj->vir, pproj->cabs,
                                                bar_fock_out.data(), padj->u_bar_vir,
                                                padj->u_bar_cabs, plan, total_work);
          } else {
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t x = 0; x < n_cabs; ++x) {
                bar_fock_out[(n_occ_full + a) * n_ri + (n_mo_full + x)] += bar_f_vc[a * n_cabs + x];
              }
            }
          }
          pullback_robust_df_pair_matrix_local(m_fit, rri, rv, ro, rc, robs, bar_gem_vc, blk.fit_i,
                                               fj, blk.raw_f12_i, rfj, m_f12, bar_fit_i, bfj,
                                               bar_raw_f12_i, brfj, bm_f12, total_work);
          pullback_robust_df_pair_matrix_local(m_fit, rri, rc, robs, rv, ro, bar_gem_cv, blk.fit_i,
                                               fj, blk.raw_f12_i, rfj, m_f12, bar_fit_i, bfj,
                                               bar_raw_f12_i, brfj, bm_f12, total_work);
          if (!fop.use_global_fit) {
            scatter_aux_submatrix_add(bar_m_f12_sub.data(), fop, n_aux, bar_metric_f12);
          }
        }
        // Exact Q_vir-perp pullback from full-space bar_c_full into padj->u_bar_vir.
        if (comp && any_full && !pproj->vir.use_global && !pproj->vir.active_ao.empty()) {
          std::vector<double> bc_qv(n_vir * rv, 0.0), bcl_loc(rv * rv, 0.0);
          tensor::cpu_gemm('N', 'N', n_vir, rv, n_vir, bar_c_full.data(), pproj->vir.q_basis.data(),
                           bc_qv.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('T', 'N', rv, rv, n_vir, pproj->vir.q_basis.data(), bc_qv.data(),
                           bcl_loc.data(), 1.0, 0.0, plan);
          // D1 [n_vir, rv] = bar_c_full * Q_v - Q_v * bcl_loc (Q_v^T * D1 == 0)
          std::vector<double> d1 = bc_qv;
          tensor::cpu_gemm('N', 'N', n_vir, rv, rv, pproj->vir.q_basis.data(), bcl_loc.data(),
                           d1.data(), -1.0, 1.0, plan);
          // D2 [rv, n_vir] = Q_v^T * bar_c_full - bcl_loc * Q_v^T (D2 * Q_v == 0)
          std::vector<double> d2(rv * n_vir, 0.0);
          tensor::cpu_gemm('T', 'N', rv, n_vir, n_vir, pproj->vir.q_basis.data(), bar_c_full.data(),
                           d2.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'T', rv, n_vir, rv, bcl_loc.data(), pproj->vir.q_basis.data(),
                           d2.data(), -1.0, 1.0, plan);
          // 1. gem_vc left-perp: B_L [rc, n_vir] = f_vc_sub^T * D1^T
          std::vector<double> b_l_vc(rc * n_vir, 0.0);
          tensor::cpu_gemm('T', 'T', rc, n_vir, rv, f_vc_sub.data(), d1.data(), b_l_vc.data(), 1.0,
                           0.0, plan);
          const std::size_t i_act = static_cast<std::size_t>(occ_to_act[i_full]);
          const std::size_t j_act = static_cast<std::size_t>(occ_to_act[j_full]);
          pullback_robust_df_perp(i_act, j_act, i_full, j_full, diag, fop, blk, *pproj, *padj,
                                  /*b1=*/1, /*b2=*/2, /*raw_fam=*/2, raw_f12_rot[i_full],
                                  raw_f12_rot[j_full], blk.raw_f12_i, rfj, m_f12, b_l_vc.data(),
                                  nullptr);
          // 2. gem_cv right-perp: B_R [rc, n_vir] = f_vc_sub^T * D2
          std::vector<double> b_r_cv(rc * n_vir, 0.0);
          tensor::cpu_gemm('T', 'N', rc, n_vir, rv, f_vc_sub.data(), d2.data(), b_r_cv.data(), 1.0,
                           0.0, plan);
          pullback_robust_df_perp(i_act, j_act, i_full, j_full, diag, fop, blk, *pproj, *padj,
                                  /*b1=*/2, /*b2=*/1, /*raw_fam=*/2, raw_f12_rot[i_full],
                                  raw_f12_rot[j_full], blk.raw_f12_i, rfj, m_f12, nullptr,
                                  b_r_cv.data());
          // 3. F_vc left-perp: H_vc [n_vir, rc] = D2^T * gem_vc + D1 * gem_cv^T
          std::vector<double> h_vc(n_vir * rc, 0.0);
          tensor::cpu_gemm('T', 'N', n_vir, rc, rv, d2.data(), gem_vc.data(), h_vc.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', 'T', n_vir, rc, rv, d1.data(), gem_cv.data(), h_vc.data(), 1.0, 1.0,
                           plan);
          // F_vc_c [n_vir, rc] = F_vc * Q_c * L_c
          const auto f_vc_c = f12_proj_detail::project_slice_right_block(
              f_vc_rot.data(), n_vir, n_cabs, 0, pproj->cabs, plan, total_work);
          const std::size_t dv = pproj->vir.active_ao.size();
          std::vector<double> uh(dv * rc, 0.0), uf(dv * rc, 0.0);
          tensor::cpu_gemm('N', 'N', dv, rc, n_vir, pproj->vir.u_act.data(), h_vc.data(), uh.data(),
                           1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'T', dv, n_vir, rc, uh.data(), f_vc_c.data(),
                           padj->u_bar_vir.data(), 0.5, 1.0, plan);
          tensor::cpu_gemm('N', 'N', dv, rc, n_vir, pproj->vir.u_act.data(), f_vc_c.data(),
                           uf.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'T', dv, n_vir, rc, uf.data(), h_vc.data(), padj->u_bar_vir.data(),
                           0.5, 1.0, plan);
        }
      };

  // Pull back symmetric pair virtual filter `y[i,j] = proj[pid] * x[i,j] * proj[pid]` into
  // `bar_x` and symmetric `bar_proj[pid]`.
  auto pullback_pair_sym_proj =
      [&](const std::vector<std::vector<double>>& proj, const std::vector<double>& x_src,
          const std::vector<double>& bar_y, bool active, std::vector<double>& bar_x_out,
          std::vector<std::vector<double>>& bar_proj_out) {
        if (!active) {
          for (std::size_t k = 0; k < oo * vv; ++k) bar_x_out[k] += bar_y[k];
          return;
        }
        std::vector<double> tmp1(vv, 0.0), bp_raw(vv, 0.0), bx_ij(vv, 0.0);
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j = i; j < n_act; ++j) {
            const std::size_t pid = pair_id(i, j);
            if (use_pair_screened_lmp2 && w_pair[pid] == 0.0) continue;
            const bool diag = (i == j);
            std::vector<double> by_ij(vv, 0.0);
            bool nz = false;
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                const double val = bar_y[(i * n_act + j) * vv + a * n_vir + b] +
                                   (diag ? 0.0 : bar_y[(j * n_act + i) * vv + b * n_vir + a]);
                by_ij[a * n_vir + b] = val;
                if (val != 0.0) nz = true;
              }
            }
            if (!nz) continue;
            const double* x_ij = x_src.data() + (i * n_act + j) * vv;
            tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, proj[pid].data(), by_ij.data(),
                             tmp1.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp1.data(), proj[pid].data(),
                             bx_ij.data(), 1.0, 0.0, plan);
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                if (diag) {
                  bar_x_out[(i * n_act + i) * vv + a * n_vir + b] += bx_ij[a * n_vir + b];
                } else {
                  bar_x_out[(i * n_act + j) * vv + a * n_vir + b] += 0.5 * bx_ij[a * n_vir + b];
                  bar_x_out[(j * n_act + i) * vv + b * n_vir + a] += 0.5 * bx_ij[a * n_vir + b];
                }
              }
            }
            // tmp1 = proj * by_ij -> x_ij^T * tmp1
            tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, x_ij, tmp1.data(), bp_raw.data(), 1.0,
                             0.0, plan);
            // tmp1 = by_ij * proj -> tmp1 * x_ij^T
            tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, by_ij.data(), proj[pid].data(),
                             tmp1.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, tmp1.data(), x_ij, bp_raw.data(), 1.0,
                             1.0, plan);
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                bar_proj_out[pid][a * n_vir + b] +=
                    0.5 * (bp_raw[a * n_vir + b] + bp_raw[b * n_vir + a]);
              }
            }
          }
        }
      };

  // Pull back `compose_sym_f_p_f(f_pao, p_mat)` into `(bar_f_pao, bar_p_mat)`.
  auto pullback_compose_f_p_f = [&](const std::vector<std::vector<double>>& p_mat,
                                    const std::vector<std::vector<double>>& bar_w, bool f_on,
                                    bool p_on, std::vector<std::vector<double>>& bar_f_pao_out,
                                    std::vector<std::vector<double>>& bar_p_out) {
    if (!f_on && !p_on) return;
    std::vector<double> tmp1(vv, 0.0), tmp2(vv, 0.0), bf_raw(vv, 0.0);
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      bool nz =
          std::any_of(bar_w[pid].begin(), bar_w[pid].end(), [](double v) { return v != 0.0; });
      if (!nz) continue;
      if (f_on && !p_on) {
        for (std::size_t k = 0; k < vv; ++k) bar_f_pao_out[pid][k] += bar_w[pid][k];
      } else if (!f_on && p_on) {
        for (std::size_t k = 0; k < vv; ++k) bar_p_out[pid][k] += bar_w[pid][k];
      } else {
        std::vector<double> bw_sym(vv, 0.0);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            bw_sym[a * n_vir + b] = 0.5 * (bar_w[pid][a * n_vir + b] + bar_w[pid][b * n_vir + a]);
          }
        }
        // Adjoint of W = 0.5 * (F * P + P * F) for symmetric F, P:
        //   bar_P += 0.5 * (F * bw_sym + bw_sym * F)
        //   bar_F += 0.5 * (bw_sym * P + P * bw_sym)
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, f_pao[pid].data(), bw_sym.data(),
                         tmp1.data(), 1.0, 0.0, plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            bar_p_out[pid][a * n_vir + b] += 0.5 * (tmp1[a * n_vir + b] + tmp1[b * n_vir + a]);
          }
        }
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, bw_sym.data(), p_mat[pid].data(),
                         bf_raw.data(), 1.0, 0.0, plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            bar_f_pao_out[pid][a * n_vir + b] +=
                0.5 * (bf_raw[a * n_vir + b] + bf_raw[b * n_vir + a]);
          }
        }
      }
    }
  };

  // Pull back smooth PAO projectors `bar_f_pao` -> `acc.bar_d_atom`, `acc.bar_c_obs_vir`,
  // `acc.bar_s_obs_extra`.
  auto pullback_pao_projectors = [&](const std::vector<std::vector<double>>& bar_f_pao,
                                     RotatedCotangentAccum& acc) {
    if (!options.enable_pao_domain) return;
    std::vector<double> bar_u_v(n_obs_ao * n_vir, 0.0);
    bool any_pao = false;
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t j = i; j < n_act; ++j) {
        const std::size_t pid = pair_id(i, j);
        const bool diag = (i == j);
        bool nz = std::any_of(bar_f_pao[pid].begin(), bar_f_pao[pid].end(),
                              [](double v) { return v != 0.0; });
        if (!nz) continue;
        any_pao = true;
        std::vector<double> bar_a(vv, 0.0);
        if (!options.use_pao_spectral_quintic) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              bar_a[a * n_vir + b] =
                  0.5 * (bar_f_pao[pid][a * n_vir + b] + bar_f_pao[pid][b * n_vir + a]);
            }
          }
        } else {
          bar_a = detail::frechet_filter_vjp(a_pao_eigs[pid], bar_f_pao[pid], n_vir,
                                             options.pao_spec_lo, options.pao_spec_hi, plan);
        }
        std::vector<std::size_t> act_pao_ao;
        std::vector<double> w_pao_sub;
        act_pao_ao.reserve(n_obs_ao);
        w_pao_sub.reserve(n_obs_ao);
        for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
          if (w_pao_ao[pid][mu] > 0.0) {
            act_pao_ao.push_back(mu);
            w_pao_sub.push_back(w_pao_ao[pid][mu]);
          }
        }
        const std::size_t d_pao = act_pao_ao.size();
        std::vector<double> bar_w_atom(n_atoms, 0.0);
        if (d_pao > 0) {
          std::vector<double> u_sub(d_pao * n_vir, 0.0);
          for (std::size_t u = 0; u < d_pao; ++u) {
            std::copy_n(u_v_pao.data() + act_pao_ao[u] * n_vir, n_vir, u_sub.data() + u * n_vir);
          }
          sp_aot::smooth_spatial_pao_gram_vjp_Inputs gvin{bar_a.data(), u_sub.data(),
                                                          w_pao_sub.data()};
          const auto gvout = sp_aot::run_smooth_spatial_pao_gram_vjp_cpu(
              d_pao, n_vir, gvin, sp_arena.data(), sp_arena.size(), &detail::dispatch_smooth_gemm);
          total_work += sp_aot::smooth_spatial_pao_gram_vjp_contraction_work(d_pao, n_vir);
          for (std::size_t u = 0; u < d_pao; ++u) {
            const std::size_t mu = act_pao_ao[u];
            double* dst = bar_u_v.data() + mu * n_vir;
            const double* src = gvout.bar_u_v + u * n_vir;
            for (std::size_t a = 0; a < n_vir; ++a) dst[a] += src[a];
            bar_w_atom[obs_ao_atoms[mu]] += gvout.bar_w_pao[u];
          }
        }
        for (std::size_t a = 0; a < n_atoms; ++a) {
          const double bwa = bar_w_atom[a];
          if (bwa == 0.0) continue;
          const double wi =
              quintic_smoothstep(d_atom[i * n_atoms + a], options.pao_lo, options.pao_hi);
          const double dwi =
              quintic_smoothstep_deriv(d_atom[i * n_atoms + a], options.pao_lo, options.pao_hi);
          if (diag) {
            acc.bar_d_atom[i * n_atoms + a] += bwa * 2.0 * (1.0 - wi) * dwi;
          } else {
            const double wj =
                quintic_smoothstep(d_atom[j * n_atoms + a], options.pao_lo, options.pao_hi);
            const double dwj =
                quintic_smoothstep_deriv(d_atom[j * n_atoms + a], options.pao_lo, options.pao_hi);
            acc.bar_d_atom[i * n_atoms + a] += bwa * (1.0 - wj) * dwi;
            acc.bar_d_atom[j * n_atoms + a] += bwa * (1.0 - wi) * dwj;
          }
        }
      }
    }
    if (!any_pao) return;
    // Pull back U_v = S_obs^{1/2} C_vir -> acc.bar_c_obs_vir & exact S^{1/2} Frechet ->
    // acc.bar_s_obs_extra.
    tensor::cpu_gemm('N', 'N', n_obs_ao, n_vir, n_obs_ao, s_obs_half.data(), bar_u_v.data(),
                     acc.bar_c_obs_vir.data(), 1.0, 1.0, plan);
    const std::size_t nbf_sq = n_obs_ao * n_obs_ao;
    std::vector<double> bar_sh(nbf_sq, 0.0), bar_sh_sym(nbf_sq, 0.0);
    tensor::cpu_gemm('N', 'T', n_obs_ao, n_obs_ao, n_vir, bar_u_v.data(), c_vir_obs.data(),
                     bar_sh.data(), 1.0, 0.0, plan);
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
        bar_sh_sym[mu * n_obs_ao + nu] =
            0.5 * (bar_sh[mu * n_obs_ao + nu] + bar_sh[nu * n_obs_ao + mu]);
      }
    }
    std::vector<double> tmp_s(nbf_sq, 0.0), g_s(nbf_sq, 0.0);
    tensor::cpu_gemm('N', 'N', n_obs_ao, n_obs_ao, n_obs_ao, bar_sh_sym.data(),
                     s_obs_eig.vectors.data(), tmp_s.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', n_obs_ao, n_obs_ao, n_obs_ao, s_obs_eig.vectors.data(), tmp_s.data(),
                     g_s.data(), 1.0, 0.0, plan);
    for (std::size_t p = 0; p < n_obs_ao; ++p) {
      const double sp = s_obs_eig.values[p] > 1.0e-14 ? std::sqrt(s_obs_eig.values[p]) : 0.0;
      for (std::size_t q = 0; q < n_obs_ao; ++q) {
        const double sq = s_obs_eig.values[q] > 1.0e-14 ? std::sqrt(s_obs_eig.values[q]) : 0.0;
        const double denom = sp + sq;
        g_s[p * n_obs_ao + q] = (denom > 1.0e-14) ? (g_s[p * n_obs_ao + q] / denom) : 0.0;
      }
    }
    tensor::cpu_gemm('N', 'N', n_obs_ao, n_obs_ao, n_obs_ao, s_obs_eig.vectors.data(), g_s.data(),
                     tmp_s.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', n_obs_ao, n_obs_ao, n_obs_ao, tmp_s.data(), s_obs_eig.vectors.data(),
                     acc.bar_s_obs_extra.data(), 1.0, 1.0, plan);
  };

  // Pull back complete layered virtual domains:
  //   (bar_g_mp2, bar_w_lo, bar_w_cc, bar_pair_dens_extra) -> (bar_g_full, acc.bar_fock_rot, PAO).
  auto pullback_virtual_domains_and_seed =
      [&](const std::vector<double>& bar_g_mp2, std::vector<std::vector<double>> bar_w_lo,
          const std::vector<std::vector<double>>& bar_w_cc,
          const std::vector<std::vector<double>>& bar_pair_dens_extra,
          std::vector<double>& bar_g_full_out, RotatedCotangentAccum& acc,
          std::vector<double>* bar_w_pair_opt = nullptr) {
        pullback_pair_sym_proj(w_lo, g_full, bar_g_mp2, lo_vir_active, bar_g_full_out, bar_w_lo);
        const bool need_vdom_pb = options.enable_pao_domain || options.enable_mp2_pno ||
                                  (need_dense_p_cc && !bar_w_cc.empty()) ||
                                  !bar_pair_dens_extra.empty();
        if (!need_vdom_pb) return;

        std::vector<std::vector<double>> bar_f_pao(
            options.enable_pao_domain ? n_pairs : 0,
            options.enable_pao_domain ? std::vector<double>(vv, 0.0) : std::vector<double>{});
        std::vector<std::vector<double>> bar_p_mp2(
            options.enable_mp2_pno ? n_pairs : 0,
            options.enable_mp2_pno ? std::vector<double>(vv, 0.0) : std::vector<double>{});
        std::vector<std::vector<double>> bar_p_cc(
            (need_dense_p_cc && !bar_w_cc.empty()) ? n_pairs : 0,
            (need_dense_p_cc && !bar_w_cc.empty()) ? std::vector<double>(vv, 0.0)
                                                   : std::vector<double>{});
        pullback_compose_f_p_f(p_mp2, bar_w_lo, options.enable_pao_domain, options.enable_mp2_pno,
                               bar_f_pao, bar_p_mp2);
        if (!bar_w_cc.empty() && need_dense_p_cc) {
          pullback_compose_f_p_f(p_cc, bar_w_cc, options.enable_pao_domain, cc_pno_needed,
                                 bar_f_pao, bar_p_cc);
        }

        // Combine bar_p_mp2, bar_p_cc, and optional bar_pair_dens_extra -> bar_d_p -> bar_t2_seed.
        std::vector<double> bar_t2_seed(oo * vv, 0.0);
        bool any_d = false;
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j = i; j < n_act; ++j) {
            const std::size_t pid = pair_id(i, j);
            if (use_pair_screened_lmp2 && w_pair[pid] == 0.0) continue;
            std::vector<double> bar_d(vv, 0.0);
            bool pair_nz = false;
            if (options.enable_mp2_pno && std::any_of(bar_p_mp2[pid].begin(), bar_p_mp2[pid].end(),
                                                      [](double v) { return v != 0.0; })) {
              const auto bd = detail::frechet_filter_vjp(pno_eigs[pid], bar_p_mp2[pid], n_vir,
                                                         options.mp2_n_lo, options.mp2_n_hi, plan);
              for (std::size_t k = 0; k < vv; ++k) bar_d[k] += bd[k];
              pair_nz = true;
            }
            if (need_dense_p_cc && !bar_p_cc.empty() &&
                std::any_of(bar_p_cc[pid].begin(), bar_p_cc[pid].end(),
                            [](double v) { return v != 0.0; })) {
              const auto bd = detail::frechet_filter_vjp(pno_eigs[pid], bar_p_cc[pid], n_vir,
                                                         options.pno_n_lo, options.pno_n_hi, plan);
              for (std::size_t k = 0; k < vv; ++k) bar_d[k] += bd[k];
              pair_nz = true;
            }
            if (!bar_pair_dens_extra.empty() &&
                std::any_of(bar_pair_dens_extra[pid].begin(), bar_pair_dens_extra[pid].end(),
                            [](double v) { return v != 0.0; })) {
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  bar_d[a * n_vir + b] += 0.5 * (bar_pair_dens_extra[pid][a * n_vir + b] +
                                                 bar_pair_dens_extra[pid][b * n_vir + a]);
                }
              }
              pair_nz = true;
            }
            if (!pair_nz) continue;
            any_d = true;
            const double scale_p = (i == j) ? 0.5 : 1.0;
            const double* t_ptr = t2_seed.data() + (i * n_act + j) * vv;
            std::vector<double> t_tilde(vv, 0.0);
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                t_tilde[a * n_vir + b] = 2.0 * t_ptr[a * n_vir + b] - t_ptr[b * n_vir + a];
              }
            }
            std::vector<double> bar_tt(vv, 0.0), bar_td(vv, 0.0);
            tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, bar_d.data(), t_ptr, bar_tt.data(),
                             scale_p, 0.0, plan);
            tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, t_ptr, bar_d.data(), bar_tt.data(),
                             scale_p, 1.0, plan);
            tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, bar_d.data(), t_tilde.data(),
                             bar_td.data(), scale_p, 0.0, plan);
            tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, t_tilde.data(), bar_d.data(),
                             bar_td.data(), scale_p, 1.0, plan);
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                const double bt =
                    bar_td[a * n_vir + b] + 2.0 * bar_tt[a * n_vir + b] - bar_tt[b * n_vir + a];
                if (i == j) {
                  bar_t2_seed[(i * n_act + i) * vv + a * n_vir + b] += bt;
                } else {
                  bar_t2_seed[(i * n_act + j) * vv + a * n_vir + b] += 0.5 * bt;
                  bar_t2_seed[(j * n_act + i) * vv + b * n_vir + a] += 0.5 * bt;
                }
              }
            }
          }
        }
        if (any_d) {
          std::vector<double> z_mp2 = solve_mp2_amplitudes(bar_t2_seed);
          std::vector<double> bar_g_pao(oo * vv, 0.0);
          for (std::size_t k = 0; k < oo * vv; ++k) bar_g_pao[k] = z_mp2[k];
          pullback_pair_sym_proj(f_pao, g_full, bar_g_pao, options.enable_pao_domain,
                                 bar_g_full_out, bar_f_pao);
          accum_lmp2_operator_vjp(z_mp2, t2_seed, acc.bar_fock_rot, bar_w_pair_opt);
        }
        pullback_pao_projectors(bar_f_pao, acc);
      };

  // Pull back off-diagonal occupied Fock-X coupling via compiler-generated
  // `pair_local_f12_offdiag_fx_vjp` (with per-orbital weight function `fx_weight(i, k, j)`).
  auto pullback_offdiag_fx = [&](const auto& fx_weight_fn, std::vector<double>& bar_w_pair_out,
                                 RotatedCotangentAccum& acc) {
    if (!run_offdiag_fx) return;
    std::vector<std::vector<double>> bar_gem_obs_p(n_pairs);
    std::vector<std::vector<double>> bar_gem_oc_p(n_pairs);
    std::vector<std::vector<double>> bar_gem_co_p(n_pairs);
    std::vector<std::vector<double>> bar_f2_p(n_pairs);
    // Per-pair accumulated Q_perp cotangents when use_pair_compressed_ri is active.
    std::vector<std::vector<double>> perp_obs_l(use_pair_compressed_ri ? n_pairs : 0);
    std::vector<std::vector<double>> perp_obs_r(use_pair_compressed_ri ? n_pairs : 0);
    std::vector<std::vector<double>> perp_oc_l(use_pair_compressed_ri ? n_pairs : 0);
    std::vector<std::vector<double>> perp_oc_r(use_pair_compressed_ri ? n_pairs : 0);
    std::vector<std::vector<double>> perp_co_l(use_pair_compressed_ri ? n_pairs : 0);
    std::vector<std::vector<double>> perp_co_r(use_pair_compressed_ri ? n_pairs : 0);
    std::vector<std::vector<double>> perp_f2_l(use_pair_compressed_ri ? n_pairs : 0);
    std::vector<std::vector<double>> perp_f2_r(use_pair_compressed_ri ? n_pairs : 0);
    for (std::size_t pid = 0; pid < n_pairs; ++pid) {
      if (use_pair_screened_lmp2 && w_pair[pid] == 0.0) continue;
      const auto& blk = pair_blocks[pid];
      if (!blk.has_f12_blocks || blk.m_aux == 0) continue;
      const std::size_t ro = use_pair_compressed_ri ? pair_proj[pid].r_occ() : n_occ_full;
      bar_gem_obs_p[pid].assign(blk.r_obs * blk.r_obs, 0.0);
      bar_gem_oc_p[pid].assign(ro * blk.r_cabs, 0.0);
      bar_gem_co_p[pid].assign(blk.r_cabs * ro, 0.0);
      bar_f2_p[pid].assign(ro * ro, 0.0);
      if (use_pair_compressed_ri) {
        perp_obs_l[pid].assign(blk.r_obs * n_mo_full, 0.0);
        perp_obs_r[pid].assign(blk.r_obs * n_mo_full, 0.0);
        perp_oc_l[pid].assign(blk.r_cabs * n_occ_full, 0.0);
        perp_oc_r[pid].assign(ro * n_cabs, 0.0);
        perp_co_l[pid].assign(ro * n_cabs, 0.0);
        perp_co_r[pid].assign(blk.r_cabs * n_occ_full, 0.0);
        perp_f2_l[pid].assign(ro * n_occ_full, 0.0);
        perp_f2_r[pid].assign(ro * n_occ_full, 0.0);
      }
    }
    std::vector<bool> pair_touched(n_pairs, false);

    if (use_pair_compressed_ri) {
      auto orient_proj_gem = [&](std::size_t pid, std::size_t p, std::size_t q,
                                 std::vector<double>& obs_o, std::vector<double>& oc_o,
                                 std::vector<double>& co_o) {
        const auto& pr = pair_proj[pid];
        const std::size_t robs = pr.r_obs(), ro = pr.r_occ(), rc = pr.r_cabs();
        if (p <= q) {
          obs_o = gem_obs_pair[pid];
          oc_o = gem_oc_pair[pid];
          co_o = gem_co_pair[pid];
          return;
        }
        obs_o.assign(robs * robs, 0.0);
        for (std::size_t u = 0; u < robs; ++u) {
          for (std::size_t v = 0; v < robs; ++v)
            obs_o[u * robs + v] = gem_obs_pair[pid][v * robs + u];
        }
        oc_o.assign(ro * rc, 0.0);
        co_o.assign(rc * ro, 0.0);
        for (std::size_t m = 0; m < ro; ++m) {
          for (std::size_t x = 0; x < rc; ++x) {
            oc_o[m * rc + x] = gem_co_pair[pid][x * ro + m];
            co_o[x * ro + m] = gem_oc_pair[pid][m * rc + x];
          }
        }
      };
      auto accum_oriented_proj = [&](std::size_t pid, std::size_t p, std::size_t q,
                                     const double* b_obs, const double* b_oc, const double* b_co) {
        const auto& pr = pair_proj[pid];
        const std::size_t robs = pr.r_obs(), ro = pr.r_occ(), rc = pr.r_cabs();
        if (p <= q) {
          for (std::size_t idx = 0; idx < robs * robs; ++idx) bar_gem_obs_p[pid][idx] += b_obs[idx];
          for (std::size_t idx = 0; idx < ro * rc; ++idx) {
            bar_gem_oc_p[pid][idx] += b_oc[idx];
            bar_gem_co_p[pid][idx] += b_co[idx];
          }
          return;
        }
        for (std::size_t u = 0; u < robs; ++u) {
          for (std::size_t v = 0; v < robs; ++v)
            bar_gem_obs_p[pid][v * robs + u] += b_obs[u * robs + v];
        }
        for (std::size_t m = 0; m < ro; ++m) {
          for (std::size_t x = 0; x < rc; ++x) {
            bar_gem_co_p[pid][x * ro + m] += b_oc[m * rc + x];
            bar_gem_oc_p[pid][m * rc + x] += b_co[x * ro + m];
          }
        }
      };
      auto eval_f2_proj = [&](std::size_t pid, std::size_t p, std::size_t q, std::size_t lf,
                              std::size_t rf) -> double {
        const auto& pr = pair_proj[pid];
        const std::size_t ro = pr.r_occ();
        const auto vl = f12_proj_detail::proj_basis_row(pr.occ, lf);
        const auto vr = f12_proj_detail::proj_basis_row(pr.occ, rf);
        double acc_v = 0.0;
        for (std::size_t u = 0; u < ro; ++u) {
          if (vl[u] == 0.0) continue;
          for (std::size_t v = 0; v < ro; ++v) {
            if (vr[v] == 0.0) continue;
            const double val =
                (p <= q) ? f2_occ_pair[pid][u * ro + v] : f2_occ_pair[pid][v * ro + u];
            acc_v += vl[u] * vr[v] * val;
          }
        }
        return acc_v;
      };
      auto add_f2_proj = [&](std::size_t pid, std::size_t p, std::size_t q, std::size_t lf,
                             std::size_t rf, double val) {
        if (val == 0.0) return;
        const auto& pr = pair_proj[pid];
        const std::size_t ro = pr.r_occ();
        const auto vl = f12_proj_detail::proj_basis_row(pr.occ, lf);
        const auto vr = f12_proj_detail::proj_basis_row(pr.occ, rf);
        for (std::size_t u = 0; u < ro; ++u) {
          for (std::size_t v = 0; v < ro; ++v) {
            if (p <= q) {
              bar_f2_p[pid][u * ro + v] += val * vl[u] * vr[v];
            } else {
              bar_f2_p[pid][v * ro + u] += val * vl[u] * vr[v];
            }
          }
        }
        if (pr.occ.use_global) return;
        // e_{lf} - Q_occ * vl and e_{rf} - Q_occ * vr
        std::vector<double> pl(n_occ_full, 0.0), pr_v(n_occ_full, 0.0);
        pl[lf] = 1.0;
        pr_v[rf] = 1.0;
        for (std::size_t o = 0; o < n_occ_full; ++o) {
          const double* qrow = pr.occ.q_basis.data() + o * ro;
          double sl = 0.0, sr = 0.0;
          for (std::size_t u = 0; u < ro; ++u) {
            sl += qrow[u] * vl[u];
            sr += qrow[u] * vr[u];
          }
          pl[o] -= sl;
          pr_v[o] -= sr;
        }
        auto& bl_dst = (p <= q) ? perp_f2_l[pid] : perp_f2_r[pid];
        auto& br_dst = (p <= q) ? perp_f2_r[pid] : perp_f2_l[pid];
        for (std::size_t u = 0; u < ro; ++u) {
          const double svr = val * vr[u];
          const double svl = val * vl[u];
          for (std::size_t o = 0; o < n_occ_full; ++o) {
            bl_dst[u * n_occ_full + o] += svr * pl[o];
            br_dst[u * n_occ_full + o] += svl * pr_v[o];
          }
        }
      };
      std::vector<double> gi_obs, gi_oc, gi_co, gk_obs, gk_oc, gk_co;
      for (std::size_t j = 0; j < n_act; ++j) {
        const std::size_t j_f = active_occ[j];
        const auto& nbrs = active_pair_nbrs[j];
        for (std::size_t ni = 0; ni < nbrs.size(); ++ni) {
          for (std::size_t nk = ni + 1; nk < nbrs.size(); ++nk) {
            std::size_t i = nbrs[ni], k = nbrs[nk];
            if (i > k) std::swap(i, k);
            const double w_e = fx_weight_fn(i, k, j);
            if (w_e == 0.0) continue;
            const std::size_t i_f = active_occ[i], k_f = active_occ[k];
            const double f_ik = f_oo_act[i * n_act + k];
            const std::size_t pid_ij = pair_id(i, j), pid_kj = pair_id(k, j);
            if (w_pair[pid_ij] == 0.0 || w_pair[pid_kj] == 0.0) continue;
            const auto& pa = pair_proj[pid_ij];
            const auto& pb = pair_proj[pid_kj];
            const double f2_dir =
                0.5 * (eval_f2_proj(pid_kj, k, j, i_f, j_f) + eval_f2_proj(pid_ij, i, j, k_f, j_f));
            const double f2_exch =
                0.5 * (eval_f2_proj(pid_kj, k, j, j_f, i_f) + eval_f2_proj(pid_ij, i, j, j_f, k_f));
            orient_proj_gem(pid_ij, i, j, gi_obs, gi_oc, gi_co);
            orient_proj_gem(pid_kj, k, j, gk_obs, gk_oc, gk_co);

            const auto s_occ =
                f12_proj_detail::compute_proj_overlap_fast(pb.occ, pa.occ, 0, ri_ao_basis, plan);
            const auto s_vir =
                f12_proj_detail::compute_proj_overlap_fast(pb.vir, pa.vir, 1, ri_ao_basis, plan);
            const auto s_cabs =
                f12_proj_detail::compute_proj_overlap_fast(pb.cabs, pa.cabs, 2, ri_ao_basis, plan);
            const std::size_t ro_a = pa.r_occ(), rv_a = pa.r_vir(), rc_a = pa.r_cabs(),
                              robs_a = pa.r_obs();
            const std::size_t ro_b = pb.r_occ(), rv_b = pb.r_vir(), rc_b = pb.r_cabs(),
                              robs_b = pb.r_obs();
            std::vector<double> s_obs(robs_b * robs_a, 0.0);
            for (std::size_t u = 0; u < ro_b; ++u) {
              std::copy_n(s_occ.data() + u * ro_a, ro_a, s_obs.data() + u * robs_a);
            }
            for (std::size_t u = 0; u < rv_b; ++u) {
              std::copy_n(s_vir.data() + u * rv_a, rv_a, s_obs.data() + (ro_b + u) * robs_a + ro_a);
            }
            std::vector<double> tmp_obs(robs_b * robs_a, 0.0), gi_obs_b(robs_b * robs_b, 0.0);
            tensor::cpu_gemm('N', 'N', robs_b, robs_a, robs_a, s_obs.data(), gi_obs.data(),
                             tmp_obs.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'T', robs_b, robs_b, robs_a, tmp_obs.data(), s_obs.data(),
                             gi_obs_b.data(), 1.0, 0.0, plan);
            std::vector<double> tmp_oc(ro_b * rc_a, 0.0), gi_oc_b(ro_b * rc_b, 0.0);
            tensor::cpu_gemm('N', 'N', ro_b, rc_a, ro_a, s_occ.data(), gi_oc.data(), tmp_oc.data(),
                             1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'T', ro_b, rc_b, rc_a, tmp_oc.data(), s_cabs.data(),
                             gi_oc_b.data(), 1.0, 0.0, plan);
            std::vector<double> tmp_co(rc_b * ro_a, 0.0), gi_co_b(rc_b * ro_b, 0.0);
            tensor::cpu_gemm('N', 'N', rc_b, ro_a, rc_a, s_cabs.data(), gi_co.data(), tmp_co.data(),
                             1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'T', rc_b, ro_b, ro_a, tmp_co.data(), s_occ.data(),
                             gi_co_b.data(), 1.0, 0.0, plan);

            lf12::pair_local_f12_offdiag_fx_vjp_Inputs fvin{};
            fvin.bar_energy = &w_e;
            fvin.f2_dir = &f2_dir;
            fvin.f2_exch = &f2_exch;
            fvin.f_ik = &f_ik;
            fvin.gem_ij_co = gi_co_b.data();
            fvin.gem_ij_obs = gi_obs_b.data();
            fvin.gem_ij_oc = gi_oc_b.data();
            fvin.gem_kj_co = gk_co.data();
            fvin.gem_kj_obs = gk_obs.data();
            fvin.gem_kj_oc = gk_oc.data();
            fvin.w_ij = &w_pair[pid_ij];
            fvin.w_kj = &w_pair[pid_kj];
            const auto fvout = lf12::run_pair_local_f12_offdiag_fx_vjp_cpu(
                1, robs_b + rc_b, robs_b, std::max<std::size_t>(1, rc_b), ro_b,
                std::max<std::size_t>(1, rv_b), fvin, lf12_arena.data(), lf12_arena.size(),
                &detail::dispatch_smooth_gemm);
            total_work += lf12::pair_local_f12_offdiag_fx_vjp_contraction_work(
                1, robs_b + rc_b, robs_b, std::max<std::size_t>(1, rc_b), ro_b,
                std::max<std::size_t>(1, rv_b));
            acc.bar_fock_rot[i_f * n_ri + k_f] += 0.5 * fvout.bar_f_ik[0];
            acc.bar_fock_rot[k_f * n_ri + i_f] += 0.5 * fvout.bar_f_ik[0];
            if (f_ik == 0.0) continue;
            bar_w_pair_out[pid_ij] += fvout.bar_w_ij[0];
            bar_w_pair_out[pid_kj] += fvout.bar_w_kj[0];
            const double bf2_d = 0.5 * fvout.bar_f2_dir[0];
            const double bf2_x = 0.5 * fvout.bar_f2_exch[0];
            add_f2_proj(pid_kj, k, j, i_f, j_f, bf2_d);
            add_f2_proj(pid_ij, i, j, k_f, j_f, bf2_d);
            add_f2_proj(pid_kj, k, j, j_f, i_f, bf2_x);
            add_f2_proj(pid_ij, i, j, j_f, k_f, bf2_x);

            // In-subspace cotangents for pair b (kj) and pair a (ij).
            accum_oriented_proj(pid_kj, k, j, fvout.bar_gem_kj_obs, fvout.bar_gem_kj_oc,
                                fvout.bar_gem_kj_co);
            std::vector<double> tmp_a_obs(robs_a * robs_b, 0.0), bgi_obs(robs_a * robs_a, 0.0);
            tensor::cpu_gemm('T', 'N', robs_a, robs_b, robs_b, s_obs.data(), fvout.bar_gem_ij_obs,
                             tmp_a_obs.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'N', robs_a, robs_a, robs_b, tmp_a_obs.data(), s_obs.data(),
                             bgi_obs.data(), 1.0, 0.0, plan);
            std::vector<double> tmp_a_oc(ro_a * rc_b, 0.0), bgi_oc(ro_a * rc_a, 0.0);
            tensor::cpu_gemm('T', 'N', ro_a, rc_b, ro_b, s_occ.data(), fvout.bar_gem_ij_oc,
                             tmp_a_oc.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'N', ro_a, rc_a, rc_b, tmp_a_oc.data(), s_cabs.data(),
                             bgi_oc.data(), 1.0, 0.0, plan);
            std::vector<double> tmp_a_co(rc_a * ro_b, 0.0), bgi_co(rc_a * ro_a, 0.0);
            tensor::cpu_gemm('T', 'N', rc_a, ro_b, rc_b, s_cabs.data(), fvout.bar_gem_ij_co,
                             tmp_a_co.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'N', rc_a, ro_a, ro_b, tmp_a_co.data(), s_occ.data(),
                             bgi_co.data(), 1.0, 0.0, plan);
            accum_oriented_proj(pid_ij, i, j, bgi_obs.data(), bgi_oc.data(), bgi_co.data());

            // Exact Q_perp cotangents between pair a (ij) and pair b (kj).
            const double scale_fx = w_e * f_ik * w_pair[pid_ij] * w_pair[pid_kj];
            const double cd = scale_fx * (7.0 / 8.0);
            const double cx = scale_fx * (1.0 / 8.0);
            // Helper to accumulate Q_perp for target pair (p_t, q_t) from partner matrix M_src.
            auto build_s_ba_t = [](const std::vector<double>& s, std::size_t rb, std::size_t ra) {
              std::vector<double> st(ra * rb, 0.0);
              for (std::size_t u = 0; u < rb; ++u) {
                for (std::size_t v = 0; v < ra; ++v) st[v * rb + u] = s[u * ra + v];
              }
              return st;
            };
            const auto q_occ_a_perp =
                f12_proj_detail::compute_proj_perp_diff(pb.occ, pa.occ, s_occ, plan);
            const auto q_vir_a_perp =
                f12_proj_detail::compute_proj_perp_diff(pb.vir, pa.vir, s_vir, plan);
            const auto q_cabs_a_perp =
                f12_proj_detail::compute_proj_perp_diff(pb.cabs, pa.cabs, s_cabs, plan);
            const auto s_occ_t = build_s_ba_t(s_occ, ro_b, ro_a);
            const auto s_vir_t = build_s_ba_t(s_vir, rv_b, rv_a);
            const auto s_cabs_t = build_s_ba_t(s_cabs, rc_b, rc_a);
            const auto q_occ_b_perp =
                f12_proj_detail::compute_proj_perp_diff(pa.occ, pb.occ, s_occ_t, plan);
            const auto q_vir_b_perp =
                f12_proj_detail::compute_proj_perp_diff(pa.vir, pb.vir, s_vir_t, plan);
            const auto q_cabs_b_perp =
                f12_proj_detail::compute_proj_perp_diff(pa.cabs, pb.cabs, s_cabs_t, plan);

            auto accum_obs_perp = [&](std::size_t pid_dst, std::size_t p_arg, std::size_t q_arg,
                                      const std::vector<double>& m_src, std::size_t rs_o,
                                      std::size_t rs_v, std::size_t rd_o, std::size_t rd_v,
                                      const std::vector<double>& s_ds_o,
                                      const std::vector<double>& s_ds_v,
                                      const std::vector<double>& q_o_perp,
                                      const std::vector<double>& q_v_perp) {
              const std::size_t rs = rs_o + rs_v, rd = rd_o + rd_v;
              std::vector<double> s_ds(rd * rs, 0.0);
              for (std::size_t u = 0; u < rd_o; ++u)
                std::copy_n(s_ds_o.data() + u * rs_o, rs_o, s_ds.data() + u * rs);
              for (std::size_t u = 0; u < rd_v; ++u)
                std::copy_n(s_ds_v.data() + u * rs_v, rs_v, s_ds.data() + (rd_o + u) * rs + rs_o);
              std::vector<double> sm_t(rd * rs, 0.0), sm(rd * rs, 0.0);
              tensor::cpu_gemm('N', 'T', rd, rs, rs, s_ds.data(), m_src.data(), sm_t.data(), 1.0,
                               0.0, plan);
              tensor::cpu_gemm('N', 'N', rd, rs, rs, s_ds.data(), m_src.data(), sm.data(), 1.0, 0.0,
                               plan);
              auto& bl_dst = (p_arg <= q_arg) ? perp_obs_l[pid_dst] : perp_obs_r[pid_dst];
              auto& br_dst = (p_arg <= q_arg) ? perp_obs_r[pid_dst] : perp_obs_l[pid_dst];
              auto scatter_block = [&](const std::vector<double>& mat_rd_rs,
                                       std::vector<double>& dst_rd_nobs) {
                std::vector<double> sub_o(rd * rs_o, 0.0), sub_v(rd * rs_v, 0.0);
                for (std::size_t u = 0; u < rd; ++u) {
                  std::copy_n(mat_rd_rs.data() + u * rs, rs_o, sub_o.data() + u * rs_o);
                  std::copy_n(mat_rd_rs.data() + u * rs + rs_o, rs_v, sub_v.data() + u * rs_v);
                }
                std::vector<double> bo(rd * n_occ_full, 0.0), bv(rd * n_vir, 0.0);
                tensor::cpu_gemm('N', 'T', rd, n_occ_full, rs_o, sub_o.data(), q_o_perp.data(),
                                 bo.data(), 1.0, 0.0, plan);
                tensor::cpu_gemm('N', 'T', rd, n_vir, rs_v, sub_v.data(), q_v_perp.data(),
                                 bv.data(), 1.0, 0.0, plan);
                for (std::size_t u = 0; u < rd; ++u) {
                  double* row = dst_rd_nobs.data() + u * n_mo_full;
                  for (std::size_t o = 0; o < n_occ_full; ++o) row[o] += bo[u * n_occ_full + o];
                  for (std::size_t a = 0; a < n_vir; ++a) row[n_occ_full + a] += bv[u * n_vir + a];
                }
              };
              scatter_block(sm_t, bl_dst);
              scatter_block(sm, br_dst);
            };
            auto accum_oc_co_perp =
                [&](std::size_t pid_dst, std::size_t p_arg, std::size_t q_arg,
                    const std::vector<double>& m_oc, const std::vector<double>& m_co,
                    std::size_t rs_o, std::size_t rs_c, std::size_t rd_o, std::size_t rd_c,
                    const std::vector<double>& s_ds_o, const std::vector<double>& s_ds_c,
                    const std::vector<double>& q_o_perp, const std::vector<double>& q_c_perp) {
                  // oc: [n_occ, n_cabs] -> B_L [rd_c, n_occ] = (s_ds_c * m_oc^T) * q_o_perp^T
                  //                        B_R [rd_o, n_cabs] = (s_ds_o * m_oc) * q_c_perp^T
                  std::vector<double> t_oc_l(rd_c * rs_o, 0.0), t_oc_r(rd_o * rs_c, 0.0);
                  tensor::cpu_gemm('N', 'T', rd_c, rs_o, rs_c, s_ds_c.data(), m_oc.data(),
                                   t_oc_l.data(), 1.0, 0.0, plan);
                  tensor::cpu_gemm('N', 'N', rd_o, rs_c, rs_o, s_ds_o.data(), m_oc.data(),
                                   t_oc_r.data(), 1.0, 0.0, plan);
                  auto& oc_bl_dst = (p_arg <= q_arg) ? perp_oc_l[pid_dst] : perp_co_r[pid_dst];
                  auto& oc_br_dst = (p_arg <= q_arg) ? perp_oc_r[pid_dst] : perp_co_l[pid_dst];
                  tensor::cpu_gemm('N', 'T', rd_c, n_occ_full, rs_o, t_oc_l.data(), q_o_perp.data(),
                                   oc_bl_dst.data(), 1.0, 1.0, plan);
                  tensor::cpu_gemm('N', 'T', rd_o, n_cabs, rs_c, t_oc_r.data(), q_c_perp.data(),
                                   oc_br_dst.data(), 1.0, 1.0, plan);
                  // co: [n_cabs, n_occ] -> B_L [rd_o, n_cabs] = (s_ds_o * m_co^T) * q_c_perp^T
                  //                        B_R [rd_c, n_occ] = (s_ds_c * m_co) * q_o_perp^T
                  std::vector<double> t_co_l(rd_o * rs_c, 0.0), t_co_r(rd_c * rs_o, 0.0);
                  tensor::cpu_gemm('N', 'T', rd_o, rs_c, rs_o, s_ds_o.data(), m_co.data(),
                                   t_co_l.data(), 1.0, 0.0, plan);
                  tensor::cpu_gemm('N', 'N', rd_c, rs_o, rs_c, s_ds_c.data(), m_co.data(),
                                   t_co_r.data(), 1.0, 0.0, plan);
                  auto& co_bl_dst = (p_arg <= q_arg) ? perp_co_l[pid_dst] : perp_oc_r[pid_dst];
                  auto& co_br_dst = (p_arg <= q_arg) ? perp_co_r[pid_dst] : perp_oc_l[pid_dst];
                  tensor::cpu_gemm('N', 'T', rd_o, n_cabs, rs_c, t_co_l.data(), q_c_perp.data(),
                                   co_bl_dst.data(), 1.0, 1.0, plan);
                  tensor::cpu_gemm('N', 'T', rd_c, n_occ_full, rs_o, t_co_r.data(), q_o_perp.data(),
                                   co_br_dst.data(), 1.0, 1.0, plan);
                };

            // M_a (partner a -> target b = pid_kj)
            std::vector<double> ma_obs(robs_a * robs_a, 0.0), ma_oc(ro_a * rc_a, 0.0),
                ma_co(rc_a * ro_a, 0.0);
            for (std::size_t u = 0; u < robs_a; ++u)
              for (std::size_t v = 0; v < robs_a; ++v)
                ma_obs[u * robs_a + v] = cd * gi_obs[u * robs_a + v] + cx * gi_obs[v * robs_a + u];
            for (std::size_t m = 0; m < ro_a; ++m)
              for (std::size_t x = 0; x < rc_a; ++x) {
                ma_oc[m * rc_a + x] = cd * gi_oc[m * rc_a + x] + cx * gi_co[x * ro_a + m];
                ma_co[x * ro_a + m] = cd * gi_co[x * ro_a + m] + cx * gi_oc[m * rc_a + x];
              }
            accum_obs_perp(pid_kj, k, j, ma_obs, ro_a, rv_a, ro_b, rv_b, s_occ, s_vir, q_occ_a_perp,
                           q_vir_a_perp);
            accum_oc_co_perp(pid_kj, k, j, ma_oc, ma_co, ro_a, rc_a, ro_b, rc_b, s_occ, s_cabs,
                             q_occ_a_perp, q_cabs_a_perp);

            // M_b (partner b -> target a = pid_ij)
            std::vector<double> mb_obs(robs_b * robs_b, 0.0), mb_oc(ro_b * rc_b, 0.0),
                mb_co(rc_b * ro_b, 0.0);
            for (std::size_t u = 0; u < robs_b; ++u)
              for (std::size_t v = 0; v < robs_b; ++v)
                mb_obs[u * robs_b + v] = cd * gk_obs[u * robs_b + v] + cx * gk_obs[v * robs_b + u];
            for (std::size_t m = 0; m < ro_b; ++m)
              for (std::size_t x = 0; x < rc_b; ++x) {
                mb_oc[m * rc_b + x] = cd * gk_oc[m * rc_b + x] + cx * gk_co[x * ro_b + m];
                mb_co[x * ro_b + m] = cd * gk_co[x * ro_b + m] + cx * gk_oc[m * rc_b + x];
              }
            accum_obs_perp(pid_ij, i, j, mb_obs, ro_b, rv_b, ro_a, rv_a, s_occ_t, s_vir_t,
                           q_occ_b_perp, q_vir_b_perp);
            accum_oc_co_perp(pid_ij, i, j, mb_oc, mb_co, ro_b, rc_b, ro_a, rc_a, s_occ_t, s_cabs_t,
                             q_occ_b_perp, q_cabs_b_perp);

            pair_touched[pid_kj] = true;
            pair_touched[pid_ij] = true;
          }
        }
      }
    } else {
      std::vector<double> gk_obs, gk_oc, gk_co, gi_obs, gi_oc, gi_co;
      for (std::size_t i = 0; i < n_act; ++i) {
        const std::size_t i_f = active_occ[i];
        for (std::size_t k = i + 1; k < n_act; ++k) {
          const std::size_t k_f = active_occ[k];
          const double f_ik = f_oo_act[i * n_act + k];
          for (std::size_t j = 0; j < n_act; ++j) {
            const double w_e = fx_weight_fn(i, k, j);
            if (w_e == 0.0) continue;
            const std::size_t j_f = active_occ[j];
            const std::size_t pid_ij = pair_id(i, j);
            const std::size_t pid_kj = pair_id(k, j);
            if (w_pair[pid_ij] == 0.0 || w_pair[pid_kj] == 0.0) continue;
            orient_gem_blocks(k, j, gk_obs, gk_oc, gk_co);
            orient_gem_blocks(i, j, gi_obs, gi_oc, gi_co);
            const double f2_kj_ij = (k <= j) ? f2_occ_pair[pid_kj][i_f * n_occ_full + j_f]
                                             : f2_occ_pair[pid_kj][j_f * n_occ_full + i_f];
            const double f2_ij_kj = (i <= j) ? f2_occ_pair[pid_ij][k_f * n_occ_full + j_f]
                                             : f2_occ_pair[pid_ij][j_f * n_occ_full + k_f];
            const double f2_kj_ji = (k <= j) ? f2_occ_pair[pid_kj][j_f * n_occ_full + i_f]
                                             : f2_occ_pair[pid_kj][i_f * n_occ_full + j_f];
            const double f2_ij_jk = (i <= j) ? f2_occ_pair[pid_ij][j_f * n_occ_full + k_f]
                                             : f2_occ_pair[pid_ij][k_f * n_occ_full + j_f];
            const double f2_dir = 0.5 * (f2_kj_ij + f2_ij_kj);
            const double f2_exch = 0.5 * (f2_kj_ji + f2_ij_jk);
            lf12::pair_local_f12_offdiag_fx_vjp_Inputs fvin{};
            fvin.bar_energy = &w_e;
            fvin.f2_dir = &f2_dir;
            fvin.f2_exch = &f2_exch;
            fvin.f_ik = &f_ik;
            fvin.gem_ij_co = gi_co.data();
            fvin.gem_ij_obs = gi_obs.data();
            fvin.gem_ij_oc = gi_oc.data();
            fvin.gem_kj_co = gk_co.data();
            fvin.gem_kj_obs = gk_obs.data();
            fvin.gem_kj_oc = gk_oc.data();
            fvin.w_ij = &w_pair[pid_ij];
            fvin.w_kj = &w_pair[pid_kj];
            const auto fvout = lf12::run_pair_local_f12_offdiag_fx_vjp_cpu(
                n_aux, n_ri, n_mo_full, c_dim, n_occ_full, vir_dim_lf, fvin, lf12_arena.data(),
                lf12_arena.size(), &detail::dispatch_smooth_gemm);
            total_work += lf12::pair_local_f12_offdiag_fx_vjp_contraction_work(
                n_aux, n_ri, n_mo_full, c_dim, n_occ_full, vir_dim_lf);
            acc.bar_fock_rot[i_f * n_ri + k_f] += 0.5 * fvout.bar_f_ik[0];
            acc.bar_fock_rot[k_f * n_ri + i_f] += 0.5 * fvout.bar_f_ik[0];
            if (f_ik == 0.0) continue;
            bar_w_pair_out[pid_ij] += fvout.bar_w_ij[0];
            bar_w_pair_out[pid_kj] += fvout.bar_w_kj[0];
            const double bf2_d = 0.5 * fvout.bar_f2_dir[0];
            const double bf2_x = 0.5 * fvout.bar_f2_exch[0];
            bar_f2_p[pid_kj][(k <= j) ? (i_f * n_occ_full + j_f) : (j_f * n_occ_full + i_f)] +=
                bf2_d;
            bar_f2_p[pid_ij][(i <= j) ? (k_f * n_occ_full + j_f) : (j_f * n_occ_full + k_f)] +=
                bf2_d;
            bar_f2_p[pid_kj][(k <= j) ? (j_f * n_occ_full + i_f) : (i_f * n_occ_full + j_f)] +=
                bf2_x;
            bar_f2_p[pid_ij][(i <= j) ? (j_f * n_occ_full + k_f) : (k_f * n_occ_full + j_f)] +=
                bf2_x;
            accum_oriented_bar_gem(k, j, fvout.bar_gem_kj_obs, fvout.bar_gem_kj_oc,
                                   fvout.bar_gem_kj_co, bar_gem_obs_p, bar_gem_oc_p, bar_gem_co_p);
            accum_oriented_bar_gem(i, j, fvout.bar_gem_ij_obs, fvout.bar_gem_ij_oc,
                                   fvout.bar_gem_ij_co, bar_gem_obs_p, bar_gem_oc_p, bar_gem_co_p);
            pair_touched[pid_kj] = true;
            pair_touched[pid_ij] = true;
          }
        }
      }
    }

    const std::vector<double> empty_vec;
    f12_proj_detail::RiSliceAoAdj fx_slice_adj(ri_slice_cache, ri_ao_basis);
    for (std::size_t p = 0; p < n_act; ++p) {
      for (std::size_t q = p; q < n_act; ++q) {
        const std::size_t pid = pair_id(p, q);
        if (!pair_touched[pid]) continue;
        const bool diag = (p == q);
        const auto& blk = pair_blocks[pid];
        const auto& fop = fit_ops[pid];
        const std::size_t m_fit = blk.m_aux;
        if (!blk.has_f12_blocks || m_fit == 0) continue;
        const SmoothRiPairProj* pproj = use_pair_compressed_ri ? &pair_proj[pid] : nullptr;
        const std::size_t r_ri = blk.r_ri;
        const std::size_t r_obs = blk.r_obs;
        const std::size_t r_occ = use_pair_compressed_ri ? pproj->r_occ() : n_occ_full;
        const std::size_t r_cabs = blk.r_cabs;
        const auto& fj = diag ? blk.fit_i : blk.fit_j;
        const auto& rf12_j = diag ? blk.raw_f12_i : blk.raw_f12_j;
        const auto& rf12_sq_j = diag ? blk.raw_f12_sq_i : blk.raw_f12_sq_j;
        const std::vector<double> m_f12_buf =
            fop.use_global_fit ? std::vector<double>{}
                               : gather_aux_submatrix(state.metric_f12, n_aux, fop);
        const std::vector<double> m_sq_buf =
            fop.use_global_fit ? std::vector<double>{}
                               : gather_aux_submatrix(state.metric_f12_squared, n_aux, fop);
        const auto& m_f12 = fop.use_global_fit ? state.metric_f12 : m_f12_buf;
        const auto& m_sq = fop.use_global_fit ? state.metric_f12_squared : m_sq_buf;
        std::vector<double> bar_m_f12_sub(fop.use_global_fit ? 0 : (m_fit * m_fit), 0.0);
        std::vector<double> bar_m_sq_sub(fop.use_global_fit ? 0 : (m_fit * m_fit), 0.0);
        auto& bm_f12 = fop.use_global_fit ? acc.bar_metric_f12 : bar_m_f12_sub;
        auto& bm_sq = fop.use_global_fit ? acc.bar_metric_f12_sq : bar_m_sq_sub;

        std::vector<double> bf_i(m_fit * r_ri, 0.0), bf_j(diag ? 0 : m_fit * r_ri, 0.0);
        std::vector<double> br_f12_i(m_fit * r_ri, 0.0), br_f12_j(diag ? 0 : m_fit * r_ri, 0.0);
        std::vector<double> br_sq_i(m_fit * r_ri, 0.0), br_sq_j(diag ? 0 : m_fit * r_ri, 0.0);
        auto& bfj = diag ? bf_i : bf_j;
        auto& brf12j = diag ? br_f12_i : br_f12_j;
        auto& brsqj = diag ? br_sq_i : br_sq_j;
        pullback_robust_df_pair_matrix_local(m_fit, r_ri, r_obs, 0, r_obs, 0, bar_gem_obs_p[pid],
                                             blk.fit_i, fj, blk.raw_f12_i, rf12_j, m_f12, bf_i, bfj,
                                             br_f12_i, brf12j, bm_f12, total_work);
        pullback_robust_df_pair_matrix_local(
            m_fit, r_ri, r_occ, 0, r_cabs, r_obs, bar_gem_oc_p[pid], blk.fit_i, fj, blk.raw_f12_i,
            rf12_j, m_f12, bf_i, bfj, br_f12_i, brf12j, bm_f12, total_work);
        pullback_robust_df_pair_matrix_local(
            m_fit, r_ri, r_cabs, r_obs, r_occ, 0, bar_gem_co_p[pid], blk.fit_i, fj, blk.raw_f12_i,
            rf12_j, m_f12, bf_i, bfj, br_f12_i, brf12j, bm_f12, total_work);
        pullback_robust_df_pair_matrix_local(m_fit, r_ri, r_occ, 0, r_occ, 0, bar_f2_p[pid],
                                             blk.fit_i, fj, blk.raw_f12_sq_i, rf12_sq_j, m_sq, bf_i,
                                             bfj, br_sq_i, brsqj, bm_sq, total_work);
        if (!fop.use_global_fit) {
          scatter_aux_submatrix_add(bar_m_f12_sub.data(), fop, n_aux, acc.bar_metric_f12);
          scatter_aux_submatrix_add(bar_m_sq_sub.data(), fop, n_aux, acc.bar_metric_f12_sq);
        }
        std::optional<SmoothRiPairAdj> adj_opt;
        SmoothRiPairAdj* padj = nullptr;
        if (pproj != nullptr) {
          adj_opt.emplace(*pproj);
          padj = &(*adj_opt);
          const std::size_t rv = pproj->r_vir();
          // Split perp_obs_{l,r} [r_obs, n_mo_full] into (occ, vir) blocks for
          // pullback_robust_df_perp.
          auto extract_obs_sub = [&](const std::vector<double>& src, std::size_t r_off,
                                     std::size_t r_len, std::size_t c_off, std::size_t c_len) {
            std::vector<double> out(r_len * c_len, 0.0);
            for (std::size_t u = 0; u < r_len; ++u) {
              std::copy_n(src.data() + (r_off + u) * n_mo_full + c_off, c_len,
                          out.data() + u * c_len);
            }
            return out;
          };
          const auto ol_oo = extract_obs_sub(perp_obs_l[pid], 0, r_occ, 0, n_occ_full);
          const auto ol_ov = extract_obs_sub(perp_obs_l[pid], r_occ, rv, 0, n_occ_full);
          const auto ol_vo = extract_obs_sub(perp_obs_l[pid], 0, r_occ, n_occ_full, n_vir);
          const auto ol_vv = extract_obs_sub(perp_obs_l[pid], r_occ, rv, n_occ_full, n_vir);
          const auto or_oo = extract_obs_sub(perp_obs_r[pid], 0, r_occ, 0, n_occ_full);
          const auto or_ov = extract_obs_sub(perp_obs_r[pid], 0, r_occ, n_occ_full, n_vir);
          const auto or_vo = extract_obs_sub(perp_obs_r[pid], r_occ, rv, 0, n_occ_full);
          const auto or_vv = extract_obs_sub(perp_obs_r[pid], r_occ, rv, n_occ_full, n_vir);
          pullback_robust_df_perp(p, q, active_occ[p], active_occ[q], diag, fop, blk, *pproj, *padj,
                                  0, 0, /*raw_fam=*/2, raw_f12_rot[active_occ[p]],
                                  raw_f12_rot[active_occ[q]], blk.raw_f12_i, rf12_j, m_f12,
                                  ol_oo.data(), or_oo.data());
          pullback_robust_df_perp(p, q, active_occ[p], active_occ[q], diag, fop, blk, *pproj, *padj,
                                  0, 1, /*raw_fam=*/2, raw_f12_rot[active_occ[p]],
                                  raw_f12_rot[active_occ[q]], blk.raw_f12_i, rf12_j, m_f12,
                                  ol_ov.data(), or_ov.data());
          pullback_robust_df_perp(p, q, active_occ[p], active_occ[q], diag, fop, blk, *pproj, *padj,
                                  1, 0, /*raw_fam=*/2, raw_f12_rot[active_occ[p]],
                                  raw_f12_rot[active_occ[q]], blk.raw_f12_i, rf12_j, m_f12,
                                  ol_vo.data(), or_vo.data());
          pullback_robust_df_perp(p, q, active_occ[p], active_occ[q], diag, fop, blk, *pproj, *padj,
                                  1, 1, /*raw_fam=*/2, raw_f12_rot[active_occ[p]],
                                  raw_f12_rot[active_occ[q]], blk.raw_f12_i, rf12_j, m_f12,
                                  ol_vv.data(), or_vv.data());
          pullback_robust_df_perp(p, q, active_occ[p], active_occ[q], diag, fop, blk, *pproj, *padj,
                                  0, 2, /*raw_fam=*/2, raw_f12_rot[active_occ[p]],
                                  raw_f12_rot[active_occ[q]], blk.raw_f12_i, rf12_j, m_f12,
                                  perp_oc_l[pid].data(), perp_oc_r[pid].data());
          pullback_robust_df_perp(p, q, active_occ[p], active_occ[q], diag, fop, blk, *pproj, *padj,
                                  2, 0, /*raw_fam=*/2, raw_f12_rot[active_occ[p]],
                                  raw_f12_rot[active_occ[q]], blk.raw_f12_i, rf12_j, m_f12,
                                  perp_co_l[pid].data(), perp_co_r[pid].data());
          pullback_robust_df_perp(p, q, active_occ[p], active_occ[q], diag, fop, blk, *pproj, *padj,
                                  0, 0, /*raw_fam=*/3, raw_f12_sq_rot[active_occ[p]],
                                  raw_f12_sq_rot[active_occ[q]], blk.raw_f12_sq_i, rf12_sq_j, m_sq,
                                  perp_f2_l[pid].data(), perp_f2_r[pid].data());
        }
        pullback_pair_projected_blocks(
            p, q, active_occ[p], active_occ[q], diag, n_aux, n_mo_full, n_cabs, n_ri_ao, n_atoms,
            occ_dim_lf, vir_dim_lf, options.fit_gamma, options.fit_lo, options.fit_hi,
            options.cabs_lo, options.cabs_hi, d_ri_atom, aux_atoms, ri_ao_atoms, j_corr, c_cabs,
            s_ri, fop, cabs_ops[pid], pproj, padj, blk, fit_rot, raw_coul_rot, raw_f12_rot,
            raw_f12_sq_rot, raw_f12_over_rot, raw_comm_rot, bf_i, bf_j, empty_vec, empty_vec,
            br_f12_i, br_f12_j, br_sq_i, br_sq_j, empty_vec, empty_vec, empty_vec, empty_vec, acc,
            lf12_arena, plan, total_work, use_pair_compressed_ri ? &ri_slice_cache : nullptr,
            use_pair_compressed_ri ? &ri_ao_basis : nullptr,
            use_pair_compressed_ri ? &fx_slice_adj : nullptr);
        if (pproj != nullptr) {
          commit_ri_pair_adj(p, q, diag, n_obs_ao, n_ri_ao, n_atoms, options.cabs_lo,
                             options.cabs_hi, d_ri_atom, obs_ao_atoms, ri_ao_atoms, *pproj, *padj,
                             acc);
        }
      }
    }
    if (use_pair_compressed_ri) {
      const std::vector<std::vector<double>>* fam_ptrs[6] = {any_global_fit_ri ? &fit_rot : nullptr,
                                                             &raw_coul_rot,
                                                             &raw_f12_rot,
                                                             &raw_f12_sq_rot,
                                                             &raw_f12_over_rot,
                                                             &raw_comm_rot};
      std::vector<std::vector<double>>* acc_fam_ptrs[6] = {
          &acc.bar_fit_rot,    &acc.bar_raw_coul_rot, &acc.bar_raw_f12_rot,
          &acc.bar_raw_f12_sq, &acc.bar_raw_f12_ovr,  &acc.bar_raw_comm};
      f12_proj_detail::flush_ri_slice_ao_adj(fx_slice_adj, ri_slice_cache, ri_ao_basis, fam_ptrs,
                                             acc_fam_ptrs, acc.bar_u_occ_ri, acc.bar_u_vir_ri,
                                             acc.bar_u_cabs_ri, plan, total_work);
    }
  };

  // Pull back `bar_c_eff_full` -> `bar_c_raw`, `bar_w_pair`, `bar_w_lo`.
  auto pullback_c_eff_to_pair_terms = [&](const std::vector<double>& bar_c_eff_full,
                                          std::vector<std::vector<double>>& bar_c_raw_out,
                                          std::vector<double>& bar_w_pair_out,
                                          std::vector<std::vector<double>>& bar_w_lo_out) {
    if (!f12_active) return;
    std::vector<double> tmp1(vv, 0.0), tmp2(vv, 0.0), bp_raw(vv, 0.0);
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t j = i; j < n_act; ++j) {
        const std::size_t pid = pair_id(i, j);
        if (w_pair[pid] == 0.0) continue;
        const bool diag = (i == j);
        std::vector<double> bc_eff(vv, 0.0);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            bc_eff[a * n_vir + b] = bar_c_eff_full[(i * n_act + j) * vv + a * n_vir + b];
            if (!diag) {
              bc_eff[a * n_vir + b] += bar_c_eff_full[(j * n_act + i) * vv + b * n_vir + a];
            }
          }
        }
        const double* cs = c_sp_raw.data() + (i * n_act + j) * vv;
        const double wp = w_pair[pid];
        std::vector<double> bar_cs(vv, 0.0);
        if (!lo_vir_active) {
          double dot = 0.0;
          for (std::size_t ab = 0; ab < vv; ++ab) {
            dot += bc_eff[ab] * cs[ab];
            bar_cs[ab] = wp * bc_eff[ab];
          }
          bar_w_pair_out[pid] += dot;
        } else {
          // proj = W_lo cs W_lo -> bar_w = <bc_eff, proj>, bar_cs = wp * W_lo bc_eff W_lo,
          // bar_W_lo += wp * (bc_eff W_lo cs^T + cs^T W_lo bc_eff).
          tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, w_lo_ref(pid).data(), cs, tmp1.data(),
                           1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp1.data(), w_lo_ref(pid).data(),
                           tmp2.data(), 1.0, 0.0, plan);
          double dot = 0.0;
          for (std::size_t ab = 0; ab < vv; ++ab) dot += bc_eff[ab] * tmp2[ab];
          bar_w_pair_out[pid] += dot;

          tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, w_lo_ref(pid).data(), bc_eff.data(),
                           tmp1.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp1.data(), w_lo_ref(pid).data(),
                           bar_cs.data(), wp, 0.0, plan);

          tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, cs, tmp1.data(), bp_raw.data(), wp, 0.0,
                           plan);
          tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, bc_eff.data(), w_lo_ref(pid).data(),
                           tmp1.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, tmp1.data(), cs, bp_raw.data(), wp, 1.0,
                           plan);
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              bar_w_lo_out[pid][a * n_vir + b] +=
                  0.5 * (bp_raw[a * n_vir + b] + bp_raw[b * n_vir + a]);
            }
          }
        }
        // Pull back bar_cs -> bar_c_raw[pid].
        if (diag) {
          for (std::size_t ab = 0; ab < vv; ++ab) bar_c_raw_out[pid][ab] += 0.5 * bar_cs[ab];
        } else {
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const std::size_t ab = a * n_vir + b;
              const std::size_t ba = b * n_vir + a;
              bar_c_raw_out[pid][ab] += 0.375 * bar_cs[ab] + 0.125 * bar_cs[ba];
            }
          }
        }
      }
    }
  };

  // Helper: accumulate exact derivative of per-orbital weighted MP2 energy
  //   sum_{i,j} 0.5*(c_occ[i] + c_occ[j]) * <(2 T_ij - T_ij^T), rhs_ij>
  // where A(F_oo, eps_v) T + rhs = 0 (handles both stationary constant weights and non-stationary
  // per-orbital (T+) cotangents cleanly).
  auto accum_weighted_mp2_energy_vjp =
      [&](const std::vector<double>& c_occ, const std::vector<double>& rhs_in,
          const std::vector<double>& t2_sol, std::vector<double>& bar_rhs_out,
          std::vector<double>& bar_fock_rot_out) {
        std::vector<double> bar_t2(oo * vv, 0.0);
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j = 0; j < n_act; ++j) {
            const double cij = 0.5 * (c_occ[i] + c_occ[j]);
            if (cij == 0.0) continue;
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                const std::size_t ij_ab = (i * n_act + j) * vv + a * n_vir + b;
                const std::size_t ij_ba = (i * n_act + j) * vv + b * n_vir + a;
                bar_rhs_out[ij_ab] += cij * (2.0 * t2_sol[ij_ab] - t2_sol[ij_ba]);
                bar_t2[ij_ab] += cij * (2.0 * rhs_in[ij_ab] - rhs_in[ij_ba]);
              }
            }
          }
        }
        std::vector<double> z_mp2 = solve_localized_mp2_amplitudes(
            n_act, n_vir, bar_t2, u_loc, !localized_occupied, eps_act, eps_vir, plan);
        for (double& v : z_mp2) v = -v;
        for (std::size_t k = 0; k < oo * vv; ++k) bar_rhs_out[k] -= z_mp2[k];
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j = 0; j < n_act; ++j) {
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                const std::size_t idx = (i * n_act + j) * vv + a * n_vir + b;
                const double zt = z_mp2[idx] * t2_sol[idx];
                bar_fock_rot_out[(n_occ_full + a) * n_ri + (n_occ_full + a)] -= zt;
                bar_fock_rot_out[(n_occ_full + b) * n_ri + (n_occ_full + b)] -= zt;
              }
            }
            for (std::size_t k = 0; k < n_act; ++k) {
              double dot = 0.0;
              for (std::size_t ab = 0; ab < vv; ++ab) {
                dot += z_mp2[(i * n_act + j) * vv + ab] * t2_sol[(k * n_act + j) * vv + ab] +
                       z_mp2[(j * n_act + i) * vv + ab] * t2_sol[(j * n_act + k) * vv + ab];
              }
              bar_fock_rot_out[active_occ[i] * n_ri + active_occ[k]] += dot;
            }
          }
        }
      };

  auto accum_stationary_mp2_energy_vjp =
      [&](double scale, const std::vector<double>& rhs_in, const std::vector<double>& t2_sol,
          std::vector<double>& bar_rhs_out, std::vector<double>& bar_fock_rot_out,
          std::vector<double>* bar_w_pair_opt = nullptr) {
        if (!use_pair_screened_lmp2) {
          accum_weighted_mp2_energy_vjp(std::vector<double>(n_act, scale), rhs_in, t2_sol,
                                        bar_rhs_out, bar_fock_rot_out);
          return;
        }
        std::vector<double> z_stat(oo * vv, 0.0);
        for (std::size_t p_idx = 0; p_idx < active_pids.size(); ++p_idx) {
          const auto [i, j] = active_pair_ij[p_idx];
          const std::size_t ij = i * n_act + j;
          const std::size_t ji = j * n_act + i;
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const std::size_t ab = a * n_vir + b;
              const std::size_t ba = b * n_vir + a;
              const double u = scale * (2.0 * t2_sol[ij * vv + ab] - t2_sol[ij * vv + ba]);
              bar_rhs_out[ij * vv + ab] += 2.0 * u;
              z_stat[ij * vv + ab] = u;
              if (i != j) {
                bar_rhs_out[ji * vv + ba] += 2.0 * u;
                z_stat[ji * vv + ba] = u;
              }
            }
          }
        }
        accum_lmp2_operator_vjp(z_stat, t2_sol, bar_fock_rot_out, bar_w_pair_opt);
      };

  // Helper: fold full-pair bar_g_full [oo * vv] into per-pair slices and pull back all
  // pair-local blocks into `RotatedCotangentAccum`.
  auto pullback_pair_g_and_c_slices = [&](const std::vector<double>& bar_g_full,
                                          const std::vector<std::vector<double>>& bar_c_raw,
                                          const std::vector<double>& bar_w_pair_f12_unc,
                                          RotatedCotangentAccum& acc,
                                          const std::vector<std::vector<double>>& bar_g_raw_extra =
                                              {}) {
    f12_proj_detail::RiMatAoAdj fock_madj(ri_ao_basis);
    f12_proj_detail::RiMatAoAdj exch_madj(ri_ao_basis);
    f12_proj_detail::RiSliceAoAdj gc_slice_adj(ri_slice_cache, ri_ao_basis);
#if GENERATIVEQC_HAS_CUDA
    struct CudaPairVjpSlot {
      bool populated{false};
      std::vector<double> m_f12_buf, m_f12_sq_buf, m_f12_ovr_buf, m_comm_buf;
      std::vector<double> fock_sub, exch_sub, sel_i_sub, sel_j_sub;
      std::vector<double> bar_fock, bar_exchange;
      std::vector<double> bar_fit_i, bar_fit_j;
      std::vector<double> bar_rc_i, bar_rc_j;
      std::vector<double> bar_f12_i, bar_f12_j;
      std::vector<double> bar_f12_sq_i, bar_f12_sq_j;
      std::vector<double> bar_f12_ovr_i, bar_f12_ovr_j;
      std::vector<double> bar_comm_i, bar_comm_j;
      std::vector<double> bar_m_f12, bar_m_f12_sq, bar_m_f12_ovr, bar_m_comm;
    };
    struct CudaVjpPairRef {
      std::size_t i{0};
      std::size_t j{0};
      std::size_t pid{0};
      std::size_t est_host_bytes{0};
    };
    std::vector<CudaVjpPairRef> vjp_queue;
    std::vector<std::size_t> pid_to_queue_pos(n_pairs, std::numeric_limits<std::size_t>::max());
    if (cuda_ctx != nullptr && !bar_w_pair_f12_unc.empty()) {
      vjp_queue.reserve(n_pairs);
      for (std::size_t i = 0; i < n_act; ++i) {
        for (std::size_t j = i; j < n_act; ++j) {
          const std::size_t pid = pair_id(i, j);
          if (use_pair_screened_lmp2 && w_pair[pid] == 0.0) continue;
          const auto& blk = pair_blocks[pid];
          const std::size_t m_fit = blk.m_aux;
          const double w_unc = bar_w_pair_f12_unc[pid];
          if (m_fit == 0 || !blk.has_f12_blocks || w_unc == 0.0) continue;
          const bool diag = (i == j);
          const SmoothRiPairProj* pproj = use_pair_compressed_ri ? &pair_proj[pid] : nullptr;
          const bool comp = (pproj != nullptr && pproj->active);
          const std::size_t ro = comp ? pproj->r_occ() : n_occ_full;
          const std::size_t rv = comp ? pproj->r_vir() : n_vir;
          const std::size_t rc = comp ? pproj->r_cabs() : n_cabs;
          const std::size_t r_ri_p = ro + rv + rc;
          // Charge slot inputs/outputs AND simultaneously live packed `host_in` + `host_out`
          // staging inside `run_pair_local_mp2_f12_vjp_batch_cuda` (#3621 §5).
          const std::size_t host_elems =
              (comp ? 8 : 6) * r_ri_p * r_ri_p + 3 * (diag ? 6 : 11) * m_fit * r_ri_p +
              (fit_ops[pid].use_global_fit ? 12 : 16) * m_fit * m_fit + 2 * (diag ? 1 : 2) * ro;
          pid_to_queue_pos[pid] = vjp_queue.size();
          vjp_queue.push_back(CudaVjpPairRef{i, j, pid, host_elems * sizeof(double)});
        }
      }
    }
    const std::size_t rem_host_vjp_budget =
        (options.host_memory_budget_bytes > 0)
            ? ((options.host_memory_budget_bytes > estimated_retained_host_bytes)
                   ? (options.host_memory_budget_bytes - estimated_retained_host_bytes)
                   : 0)
            : (64ULL << 20);
    const std::size_t kHostVjpWindowCapBytes =
        std::min<std::size_t>(64ULL << 20, rem_host_vjp_budget);
    std::vector<CudaPairVjpSlot> cuda_vjp_window;
    std::size_t win_begin = 0;
    std::size_t win_end = 0;
    auto ensure_cuda_vjp_window = [&](std::size_t target_pid) -> CudaPairVjpSlot* {
      const std::size_t qpos = pid_to_queue_pos[target_pid];
      if (qpos == std::numeric_limits<std::size_t>::max()) return nullptr;
      if (options.host_memory_budget_bytes > 0 &&
          vjp_queue[qpos].est_host_bytes > kHostVjpWindowCapBytes) {
        // Fall back to exact single-pair CPU VJP when even one CUDA VJP staging item would
        // exceed the remaining host_memory_budget_bytes.
        return nullptr;
      }
      if (qpos < win_begin || qpos >= win_end) {
        cuda_vjp_window.clear();
        win_begin = qpos;
        std::size_t acc_bytes = 0;
        win_end = qpos;
        while (win_end < vjp_queue.size()) {
          const std::size_t nb = vjp_queue[win_end].est_host_bytes;
          if (win_end > win_begin && acc_bytes + nb > kHostVjpWindowCapBytes) break;
          if (options.host_memory_budget_bytes > 0 && acc_bytes + nb > kHostVjpWindowCapBytes) {
            break;
          }
          acc_bytes += nb;
          ++win_end;
        }
        if (win_end == win_begin) return nullptr;
        const std::size_t wlen = win_end - win_begin;
        cuda_vjp_window.resize(wlen);
        std::vector<cuda_ops::PairLocalMp2F12VjpItem> vjp_items;
        vjp_items.reserve(wlen);
        for (std::size_t wi = 0; wi < wlen; ++wi) {
          const auto& ref = vjp_queue[win_begin + wi];
          const std::size_t qi = ref.i;
          const std::size_t qj = ref.j;
          const std::size_t qpid = ref.pid;
          const std::size_t qi_full = active_occ[qi];
          const std::size_t qj_full = active_occ[qj];
          const bool qdiag = (qi == qj);
          const auto& qblk = pair_blocks[qpid];
          const std::size_t qm_fit = qblk.m_aux;
          const double qw_unc = bar_w_pair_f12_unc[qpid];
          const auto& qfop = fit_ops[qpid];
          const SmoothRiPairProj* qpproj = use_pair_compressed_ri ? &pair_proj[qpid] : nullptr;
          const bool qcomp = (qpproj != nullptr && qpproj->active);
          const std::size_t qro = qcomp ? qpproj->r_occ() : n_occ_full;
          const std::size_t qrv = qcomp ? qpproj->r_vir() : n_vir;
          const std::size_t qrc = qcomp ? qpproj->r_cabs() : n_cabs;
          auto& slot = cuda_vjp_window[wi];
          slot.populated = true;
          const double* p_f12 = state.metric_f12.data();
          const double* p_f12_sq = state.metric_f12_squared.data();
          const double* p_f12_ovr = state.metric_f12_over_coulomb.data();
          const double* p_comm = state.metric_double_commutator.data();
          if (!qfop.use_global_fit) {
            slot.m_f12_buf = gather_aux_submatrix(state.metric_f12, n_aux, qfop);
            slot.m_f12_sq_buf = gather_aux_submatrix(state.metric_f12_squared, n_aux, qfop);
            slot.m_f12_ovr_buf = gather_aux_submatrix(state.metric_f12_over_coulomb, n_aux, qfop);
            slot.m_comm_buf = gather_aux_submatrix(state.metric_double_commutator, n_aux, qfop);
            p_f12 = slot.m_f12_buf.data();
            p_f12_sq = slot.m_f12_sq_buf.data();
            p_f12_ovr = slot.m_f12_ovr_buf.data();
            p_comm = slot.m_comm_buf.data();
          }
          const double* p_fock = fock_rot.data();
          const double* p_exch = exch_rot.data();
          if (qcomp) {
            slot.fock_sub = f12_proj_detail::project_mat_ri_fast(fock_ao_cache, ri_ao_basis,
                                                                 *qpproj, plan, total_work);
            slot.exch_sub = f12_proj_detail::project_mat_ri_fast(exch_ao_cache, ri_ao_basis,
                                                                 *qpproj, plan, total_work);
            slot.sel_i_sub.assign(qro, 0.0);
            slot.sel_i_sub[qpproj->local_i] = 1.0;
            if (!qdiag) {
              slot.sel_j_sub.assign(qro, 0.0);
              slot.sel_j_sub[qpproj->local_j] = 1.0;
            }
            p_fock = slot.fock_sub.data();
            p_exch = slot.exch_sub.data();
          } else {
            slot.sel_i_sub.assign(qro, 0.0);
            slot.sel_i_sub[qi_full] = 1.0;
            if (!qdiag) {
              slot.sel_j_sub.assign(qro, 0.0);
              slot.sel_j_sub[qj_full] = 1.0;
            }
          }
          cuda_ops::PairLocalMp2F12VjpItem item{};
          item.diagonal = qdiag;
          item.ro = qro;
          item.rv = qrv;
          item.rc = qrc;
          item.m_fit = qm_fit;
          item.bar_pair_energy = qw_unc;
          item.fock = p_fock;
          item.exchange = p_exch;
          item.fit_i = qblk.fit_i.data();
          item.fit_j = qdiag ? nullptr : qblk.fit_j.data();
          item.raw_coul_i = qdiag ? qblk.raw_coul_i.data() : nullptr;
          item.raw_coul_j = qdiag ? nullptr : qblk.raw_coul_j.data();
          item.raw_f12_i = qblk.raw_f12_i.data();
          item.raw_f12_j = qdiag ? nullptr : qblk.raw_f12_j.data();
          item.raw_f12_sq_i = qblk.raw_f12_sq_i.data();
          item.raw_f12_sq_j = qdiag ? nullptr : qblk.raw_f12_sq_j.data();
          item.raw_f12_over_i = qblk.raw_f12_over_i.data();
          item.raw_f12_over_j = qdiag ? nullptr : qblk.raw_f12_over_j.data();
          item.raw_comm_i = qblk.raw_comm_i.data();
          item.raw_comm_j = qdiag ? nullptr : qblk.raw_comm_j.data();
          item.metric_f12 = p_f12;
          item.metric_f12_sq = p_f12_sq;
          item.metric_f12_over = p_f12_ovr;
          item.metric_comm = p_comm;
          item.select_i = slot.sel_i_sub.data();
          item.select_j = qdiag ? nullptr : slot.sel_j_sub.data();
          item.bar_fock_out = &slot.bar_fock;
          item.bar_exchange_out = &slot.bar_exchange;
          item.bar_fit_i_out = &slot.bar_fit_i;
          item.bar_fit_j_out = qdiag ? nullptr : &slot.bar_fit_j;
          item.bar_raw_coul_i_out = qdiag ? &slot.bar_rc_i : nullptr;
          item.bar_raw_coul_j_out = qdiag ? nullptr : &slot.bar_rc_j;
          item.bar_raw_f12_i_out = &slot.bar_f12_i;
          item.bar_raw_f12_j_out = qdiag ? nullptr : &slot.bar_f12_j;
          item.bar_raw_f12_sq_i_out = &slot.bar_f12_sq_i;
          item.bar_raw_f12_sq_j_out = qdiag ? nullptr : &slot.bar_f12_sq_j;
          item.bar_raw_f12_over_i_out = &slot.bar_f12_ovr_i;
          item.bar_raw_f12_over_j_out = qdiag ? nullptr : &slot.bar_f12_ovr_j;
          item.bar_raw_comm_i_out = &slot.bar_comm_i;
          item.bar_raw_comm_j_out = qdiag ? nullptr : &slot.bar_comm_j;
          item.bar_metric_f12_out = &slot.bar_m_f12;
          item.bar_metric_f12_sq_out = &slot.bar_m_f12_sq;
          item.bar_metric_f12_over_out = &slot.bar_m_f12_ovr;
          item.bar_metric_comm_out = &slot.bar_m_comm;
          vjp_items.push_back(item);
        }
        if (!vjp_items.empty()) {
          cuda_ops::run_pair_local_mp2_f12_vjp_batch_cuda(cuda_ctx, vjp_items, total_work);
        }
      }
      return &cuda_vjp_window[qpos - win_begin];
    };
#endif
    for (std::size_t i = 0; i < n_act; ++i) {
      const std::size_t i_full = active_occ[i];
      std::fill(select_i.begin(), select_i.end(), 0.0);
      select_i[i_full] = 1.0;
      for (std::size_t j = i; j < n_act; ++j) {
        const std::size_t j_full = active_occ[j];
        const std::size_t pid = pair_id(i, j);
        if (use_pair_screened_lmp2 && w_pair[pid] == 0.0) continue;
        const bool diag = (i == j);
        const auto& blk = pair_blocks[pid];
        const auto& fop = fit_ops[pid];
        const std::size_t m_fit = blk.m_aux;
        if (m_fit == 0) continue;

        const bool has_f12 = blk.has_f12_blocks;
        const SmoothRiPairProj* pproj = use_pair_compressed_ri ? &pair_proj[pid] : nullptr;
        const bool comp = (pproj != nullptr && pproj->active);
        std::optional<SmoothRiPairAdj> adj_opt;
        SmoothRiPairAdj* padj = nullptr;
        if (comp) {
          adj_opt.emplace(*pproj);
          padj = &(*adj_opt);
        }
        const std::size_t r_ri = blk.r_ri;
        std::vector<double> bar_fit_i(m_fit * r_ri, 0.0);
        std::vector<double> bar_fit_j((has_f12 && !diag) ? (m_fit * r_ri) : 0, 0.0);
        std::vector<double> bar_rc_i((diag || has_f12) ? (m_fit * r_ri) : 0, 0.0);
        std::vector<double> bar_rc_j(diag ? 0 : (m_fit * r_ri), 0.0);
        std::vector<double> bar_f12_i(has_f12 ? (m_fit * r_ri) : 0, 0.0);
        std::vector<double> bar_f12_j((has_f12 && !diag) ? (m_fit * r_ri) : 0, 0.0);
        std::vector<double> bar_f12_sq_i(has_f12 ? (m_fit * r_ri) : 0, 0.0);
        std::vector<double> bar_f12_sq_j((has_f12 && !diag) ? (m_fit * r_ri) : 0, 0.0);
        std::vector<double> bar_f12_ovr_i(has_f12 ? (m_fit * r_ri) : 0, 0.0);
        std::vector<double> bar_f12_ovr_j((has_f12 && !diag) ? (m_fit * r_ri) : 0, 0.0);
        std::vector<double> bar_comm_i(has_f12 ? (m_fit * r_ri) : 0, 0.0);
        std::vector<double> bar_comm_j((has_f12 && !diag) ? (m_fit * r_ri) : 0, 0.0);

        // Fold bar_g_full into pair [vv] (combining (i,j) and (j,i) when i < j).
        std::vector<double> bar_g_ij(vv, 0.0);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            bar_g_ij[a * n_vir + b] = bar_g_full[(i * n_act + j) * vv + a * n_vir + b];
            if (!diag) {
              bar_g_ij[a * n_vir + b] += bar_g_full[(j * n_act + i) * vv + b * n_vir + a];
            }
          }
        }
        if (use_pair_screened_lmp2) {
          double bw_g = 0.0;
          const double wp = w_pair[pid];
          for (std::size_t ab = 0; ab < vv; ++ab) {
            bw_g += bar_g_ij[ab] * g_raw_pair[pid][ab];
            bar_g_ij[ab] *= wp;
          }
          accum_bar_w_pair_to_d_atom(i, j, pid, bw_g, acc);
        }
        if (!bar_g_raw_extra.empty() && !bar_g_raw_extra[pid].empty()) {
          for (std::size_t ab = 0; ab < vv; ++ab) bar_g_ij[ab] += bar_g_raw_extra[pid][ab];
        }
        std::vector<double> bar_c_ij =
            bar_c_raw.empty() ? std::vector<double>(vv, 0.0) : bar_c_raw[pid];
        const std::size_t rv = comp ? pproj->r_vir() : n_vir;
        std::vector<double> bar_g_loc, bar_c_loc;
        if (comp) {
          f12_proj_detail::project_qt_mat_q(pproj->vir, bar_g_ij.data(), bar_g_loc, plan);
          if (std::any_of(bar_c_ij.begin(), bar_c_ij.end(), [](double v) { return v != 0.0; })) {
            f12_proj_detail::project_qt_mat_q(pproj->vir, bar_c_ij.data(), bar_c_loc, plan);
          } else {
            bar_c_loc.assign(rv * rv, 0.0);
          }
          // Exact Q_vir-perp pullback from full-space bar_g_ij into padj->u_bar_vir.
          if (!pproj->vir.use_global && !pproj->vir.active_ao.empty() &&
              std::any_of(bar_g_ij.begin(), bar_g_ij.end(), [](double v) { return v != 0.0; })) {
            const std::size_t ro = pproj->r_occ();
            std::vector<double> fi_v(m_fit * rv, 0.0), rj_v(m_fit * rv, 0.0);
            const auto& rc_j = diag ? blk.raw_coul_i : blk.raw_coul_j;
            for (std::size_t p = 0; p < m_fit; ++p) {
              std::copy_n(blk.fit_i.data() + p * r_ri + ro, rv, fi_v.data() + p * rv);
              std::copy_n(rc_j.data() + p * r_ri + ro, rv, rj_v.data() + p * rv);
            }
            // B_fi [rv, n_vir] = Q_v^T * bar_g_ij^T - bar_g_loc^T * Q_v^T
            std::vector<double> b_fi(rv * n_vir, 0.0);
            tensor::cpu_gemm('T', 'T', rv, n_vir, n_vir, pproj->vir.q_basis.data(), bar_g_ij.data(),
                             b_fi.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('T', 'T', rv, n_vir, rv, bar_g_loc.data(), pproj->vir.q_basis.data(),
                             b_fi.data(), -1.0, 1.0, plan);
            // B_rj [rv, n_vir] = Q_v^T * bar_g_ij - bar_g_loc * Q_v^T
            std::vector<double> b_rj(rv * n_vir, 0.0);
            tensor::cpu_gemm('T', 'N', rv, n_vir, n_vir, pproj->vir.q_basis.data(), bar_g_ij.data(),
                             b_rj.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'T', rv, n_vir, rv, bar_g_loc.data(), pproj->vir.q_basis.data(),
                             b_rj.data(), -1.0, 1.0, plan);
            const std::size_t fit_fam = fop.use_global_fit ? 0 : 1;
            const bool has_fi_cache = ri_slice_cache.active &&
                                      ri_slice_cache.family_present[fit_fam] &&
                                      !ri_slice_cache.aux_union[i].empty();
            const std::size_t j_eff = diag ? i : j;
            const bool has_rj_cache = ri_slice_cache.active && ri_slice_cache.family_present[1] &&
                                      !ri_slice_cache.aux_union[j_eff].empty();
            std::vector<double> a_fi;
            const double* a_fi_ptr = rj_v.data();
            std::vector<double> src_fi_buf;
            const double* src_fi_ptr =
                (fop.use_global_fit && !has_fi_cache) ? fit_rot[i_full].data() : nullptr;
            if (!fop.use_global_fit) {
              a_fi.assign(m_fit * rv, 0.0);
              tensor::cpu_gemm('T', 'N', m_fit, rv, m_fit, fop.k_fit_act.data(), rj_v.data(),
                               a_fi.data(), 1.0, 0.0, plan);
              a_fi_ptr = a_fi.data();
              if (!has_fi_cache) {
                src_fi_buf = gather_aux_rows(raw_coul_rot[i_full], n_ri, fop);
                src_fi_ptr = src_fi_buf.data();
              }
            }
            f12_proj_detail::pullback_slice_right_block_perp_cached(
                i, fit_fam, 1, fop.active_aux, fop.use_global_fit, ri_slice_cache, src_fi_ptr,
                m_fit, n_ri, n_occ_full, a_fi_ptr, b_fi.data(), rv, pproj->vir, padj->u_bar_vir,
                plan, total_work);
            std::vector<double> src_rj;
            if (!has_rj_cache)
              src_rj = gather_aux_rows(raw_coul_rot[diag ? i_full : j_full], n_ri, fop);
            f12_proj_detail::pullback_slice_right_block_perp_cached(
                j_eff, 1, 1, fop.active_aux, fop.use_global_fit, ri_slice_cache,
                src_rj.empty() ? nullptr : src_rj.data(), m_fit, n_ri, n_occ_full, fi_v.data(),
                b_rj.data(), rv, pproj->vir, padj->u_bar_vir, plan, total_work);
          }
        }
        auto& bar_g_eff = comp ? bar_g_loc : bar_g_ij;
        auto& bar_c_eff = comp ? bar_c_loc : bar_c_ij;

        // Optional pullback of `w_unc * (e_f12_raw - e_c_diagfock)` (for local MP2-F12!).
        const double w_unc = bar_w_pair_f12_unc.empty() ? 0.0 : bar_w_pair_f12_unc[pid];
        if (has_f12 && w_unc != 0.0) {
          const std::size_t ro = comp ? pproj->r_occ() : n_occ_full;
          const std::size_t rc = comp ? pproj->r_cabs() : n_cabs;
          std::vector<double> bar_fock_sub(comp ? (r_ri * r_ri) : 0, 0.0);
          std::vector<double> bar_exch_sub(comp ? (r_ri * r_ri) : 0, 0.0);
          auto accum_fe = [&](const double* bf_sub, const double* be_sub) {
            if (comp) {
              for (std::size_t k = 0; k < r_ri * r_ri; ++k) {
                bar_fock_sub[k] += bf_sub[k];
                bar_exch_sub[k] += be_sub[k];
              }
            } else {
              for (std::size_t k = 0; k < n_ri * n_ri; ++k) {
                acc.bar_fock_rot[k] += bf_sub[k];
                acc.bar_exch_rot[k] += be_sub[k];
              }
            }
          };
          bool used_cuda_vjp = false;
#if GENERATIVEQC_HAS_CUDA
          if (auto* slot_ptr = ensure_cuda_vjp_window(pid);
              slot_ptr != nullptr && slot_ptr->populated) {
            auto& slot = *slot_ptr;
            accum_fe(slot.bar_fock.data(), slot.bar_exchange.data());
            if (diag) {
              for (std::size_t k = 0; k < m_fit * r_ri; ++k) {
                bar_fit_i[k] += slot.bar_fit_i[k];
                bar_rc_i[k] += slot.bar_rc_i[k];
                bar_f12_i[k] += slot.bar_f12_i[k];
                bar_f12_sq_i[k] += slot.bar_f12_sq_i[k];
                bar_f12_ovr_i[k] += slot.bar_f12_ovr_i[k];
                bar_comm_i[k] += slot.bar_comm_i[k];
              }
            } else {
              for (std::size_t k = 0; k < m_fit * r_ri; ++k) {
                bar_fit_i[k] += slot.bar_fit_i[k];
                bar_fit_j[k] += slot.bar_fit_j[k];
                bar_rc_j[k] += slot.bar_rc_j[k];
                bar_f12_i[k] += slot.bar_f12_i[k];
                bar_f12_j[k] += slot.bar_f12_j[k];
                bar_f12_sq_i[k] += slot.bar_f12_sq_i[k];
                bar_f12_sq_j[k] += slot.bar_f12_sq_j[k];
                bar_f12_ovr_i[k] += slot.bar_f12_ovr_i[k];
                bar_f12_ovr_j[k] += slot.bar_f12_ovr_j[k];
                bar_comm_i[k] += slot.bar_comm_i[k];
                bar_comm_j[k] += slot.bar_comm_j[k];
              }
            }
            scatter_aux_submatrix_add(slot.bar_m_f12.data(), fop, n_aux, acc.bar_metric_f12);
            scatter_aux_submatrix_add(slot.bar_m_f12_sq.data(), fop, n_aux, acc.bar_metric_f12_sq);
            scatter_aux_submatrix_add(slot.bar_m_f12_ovr.data(), fop, n_aux,
                                      acc.bar_metric_f12_ovr);
            scatter_aux_submatrix_add(slot.bar_m_comm.data(), fop, n_aux, acc.bar_metric_comm);
            slot = CudaPairVjpSlot{};
            used_cuda_vjp = true;
          }
#endif
          if (!used_cuda_vjp) {
            std::vector<double> m_f12_buf, m_f12_sq_buf, m_f12_ovr_buf, m_comm_buf;
            const double* p_f12 = state.metric_f12.data();
            const double* p_f12_sq = state.metric_f12_squared.data();
            const double* p_f12_ovr = state.metric_f12_over_coulomb.data();
            const double* p_comm = state.metric_double_commutator.data();
            if (!fop.use_global_fit) {
              m_f12_buf = gather_aux_submatrix(state.metric_f12, n_aux, fop);
              m_f12_sq_buf = gather_aux_submatrix(state.metric_f12_squared, n_aux, fop);
              m_f12_ovr_buf = gather_aux_submatrix(state.metric_f12_over_coulomb, n_aux, fop);
              m_comm_buf = gather_aux_submatrix(state.metric_double_commutator, n_aux, fop);
              p_f12 = m_f12_buf.data();
              p_f12_sq = m_f12_sq_buf.data();
              p_f12_ovr = m_f12_ovr_buf.data();
              p_comm = m_comm_buf.data();
            }
            std::vector<double> fock_sub, exch_sub, sel_i_sub, sel_j_sub;
            const double* p_fock = fock_rot.data();
            const double* p_exch = exch_rot.data();
            const double* p_seli = select_i.data();
            const double* p_selj = select_j.data();
            if (comp) {
              fock_sub = f12_proj_detail::project_mat_ri_fast(fock_ao_cache, ri_ao_basis, *pproj,
                                                              plan, total_work);
              exch_sub = f12_proj_detail::project_mat_ri_fast(exch_ao_cache, ri_ao_basis, *pproj,
                                                              plan, total_work);
              sel_i_sub.assign(ro, 0.0);
              sel_i_sub[pproj->local_i] = 1.0;
              if (!diag) {
                sel_j_sub.assign(ro, 0.0);
                sel_j_sub[pproj->local_j] = 1.0;
              }
              p_fock = fock_sub.data();
              p_exch = exch_sub.data();
              p_seli = sel_i_sub.data();
              p_selj = sel_j_sub.data();
            } else if (!diag) {
              std::fill(select_j.begin(), select_j.end(), 0.0);
              select_j[j_full] = 1.0;
            }
            // Part A: +w_unc * d(e_f12_raw) via compiler-generated mp2_f12_{diag,offdiag}_vjp.
            if (diag) {
              pair_aot::mp2_f12_diag_vjp_Inputs dv{};
              dv.bar_pair_energy = &w_unc;
              dv.exchange = p_exch;
              dv.fit_i = blk.fit_i.data();
              dv.fock = p_fock;
              dv.metric_double_commutator = p_comm;
              dv.metric_f12 = p_f12;
              dv.metric_f12_over_coulomb = p_f12_ovr;
              dv.metric_f12_squared = p_f12_sq;
              dv.raw_coulomb_i = blk.raw_coul_i.data();
              dv.raw_double_commutator_i = blk.raw_comm_i.data();
              dv.raw_f12_i = blk.raw_f12_i.data();
              dv.raw_f12_over_coulomb_i = blk.raw_f12_over_i.data();
              dv.raw_f12_squared_i = blk.raw_f12_sq_i.data();
              dv.select_i = p_seli;
              const auto dvo = pair_aot::run_mp2_f12_diag_vjp_cpu(
                  ro, rv, rc, m_fit, dv, pair_arena.data(), pair_arena.size(),
                  &detail::dispatch_smooth_gemm);
              total_work += pair_aot::mp2_f12_diag_vjp_contraction_work(ro, rv, rc, m_fit);
              accum_fe(dvo.bar_fock, dvo.bar_exchange);
              for (std::size_t k = 0; k < m_fit * r_ri; ++k) {
                bar_fit_i[k] += dvo.bar_fit_i[k];
                bar_rc_i[k] += dvo.bar_raw_coulomb_i[k];
                bar_f12_i[k] += dvo.bar_raw_f12_i[k];
                bar_f12_sq_i[k] += dvo.bar_raw_f12_squared_i[k];
                bar_f12_ovr_i[k] += dvo.bar_raw_f12_over_coulomb_i[k];
                bar_comm_i[k] += dvo.bar_raw_double_commutator_i[k];
              }
              scatter_aux_submatrix_add(dvo.bar_metric_f12, fop, n_aux, acc.bar_metric_f12);
              scatter_aux_submatrix_add(dvo.bar_metric_f12_squared, fop, n_aux,
                                        acc.bar_metric_f12_sq);
              scatter_aux_submatrix_add(dvo.bar_metric_f12_over_coulomb, fop, n_aux,
                                        acc.bar_metric_f12_ovr);
              scatter_aux_submatrix_add(dvo.bar_metric_double_commutator, fop, n_aux,
                                        acc.bar_metric_comm);
            } else {
              pair_aot::mp2_f12_offdiag_vjp_Inputs ov_in{};
              ov_in.bar_pair_energy = &w_unc;
              ov_in.exchange = p_exch;
              ov_in.fit_i = blk.fit_i.data();
              ov_in.fit_j = blk.fit_j.data();
              ov_in.fock = p_fock;
              ov_in.metric_double_commutator = p_comm;
              ov_in.metric_f12 = p_f12;
              ov_in.metric_f12_over_coulomb = p_f12_ovr;
              ov_in.metric_f12_squared = p_f12_sq;
              ov_in.raw_coulomb_j = blk.raw_coul_j.data();
              ov_in.raw_double_commutator_i = blk.raw_comm_i.data();
              ov_in.raw_double_commutator_j = blk.raw_comm_j.data();
              ov_in.raw_f12_i = blk.raw_f12_i.data();
              ov_in.raw_f12_j = blk.raw_f12_j.data();
              ov_in.raw_f12_over_coulomb_i = blk.raw_f12_over_i.data();
              ov_in.raw_f12_over_coulomb_j = blk.raw_f12_over_j.data();
              ov_in.raw_f12_squared_i = blk.raw_f12_sq_i.data();
              ov_in.raw_f12_squared_j = blk.raw_f12_sq_j.data();
              ov_in.select_i = p_seli;
              ov_in.select_j = p_selj;
              const auto ovo = pair_aot::run_mp2_f12_offdiag_vjp_cpu(
                  ro, rv, rc, m_fit, ov_in, pair_arena.data(), pair_arena.size(),
                  &detail::dispatch_smooth_gemm);
              total_work += pair_aot::mp2_f12_offdiag_vjp_contraction_work(ro, rv, rc, m_fit);
              accum_fe(ovo.bar_fock, ovo.bar_exchange);
              for (std::size_t k = 0; k < m_fit * r_ri; ++k) {
                bar_fit_i[k] += ovo.bar_fit_i[k];
                bar_fit_j[k] += ovo.bar_fit_j[k];
                bar_rc_j[k] += ovo.bar_raw_coulomb_j[k];
                bar_f12_i[k] += ovo.bar_raw_f12_i[k];
                bar_f12_j[k] += ovo.bar_raw_f12_j[k];
                bar_f12_sq_i[k] += ovo.bar_raw_f12_squared_i[k];
                bar_f12_sq_j[k] += ovo.bar_raw_f12_squared_j[k];
                bar_f12_ovr_i[k] += ovo.bar_raw_f12_over_coulomb_i[k];
                bar_f12_ovr_j[k] += ovo.bar_raw_f12_over_coulomb_j[k];
                bar_comm_i[k] += ovo.bar_raw_double_commutator_i[k];
                bar_comm_j[k] += ovo.bar_raw_double_commutator_j[k];
              }
              scatter_aux_submatrix_add(ovo.bar_metric_f12, fop, n_aux, acc.bar_metric_f12);
              scatter_aux_submatrix_add(ovo.bar_metric_f12_squared, fop, n_aux,
                                        acc.bar_metric_f12_sq);
              scatter_aux_submatrix_add(ovo.bar_metric_f12_over_coulomb, fop, n_aux,
                                        acc.bar_metric_f12_ovr);
              scatter_aux_submatrix_add(ovo.bar_metric_double_commutator, fop, n_aux,
                                        acc.bar_metric_comm);
            }
          }
          // Part B: -w_unc * d(e_c_diagfock) cancels diagonal-Fock coupling in the exact same
          // reduced basis before pullback_mat_ri!
          if (diag) {
            const std::size_t li_f = comp ? pproj->local_i : i_full;
            auto& bf_diag = comp ? bar_fock_sub : acc.bar_fock_rot;
            const std::size_t f_ld = comp ? r_ri : n_ri;
            for (std::size_t a = 0; a < rv; ++a) {
              const std::size_t ga = ro + a;
              for (std::size_t b = 0; b < rv; ++b) {
                const std::size_t gb = ro + b;
                const std::size_t ab = a * rv + b;
                const double gab =
                    comp ? g_loc_pair[pid][ab]
                         : (use_pair_screened_lmp2 ? g_raw_pair[pid][ab]
                                                   : g_full[(i * n_act + i) * vv + ab]);
                const double cv =
                    comp ? (0.5 * c_loc_pair[pid][ab]) : c_sp_raw[(i * n_act + i) * vv + ab];
                const double inv_g =
                    comp ? inv_gap_loc_pair[pid][ab] : inv_gap_diagfock[pid * vv + ab];
                bar_g_eff[ab] += w_unc * 2.0 * cv * inv_g;
                bar_c_eff[ab] += w_unc * 0.5 * 2.0 * (gab + cv) * inv_g;
                const double bgap = -w_unc * (2.0 * gab * cv + cv * cv) * inv_g * inv_g;
                bf_diag[ga * f_ld + ga] += bgap;
                bf_diag[gb * f_ld + gb] += bgap;
                bf_diag[li_f * f_ld + li_f] -= 2.0 * bgap;
              }
            }
          } else {
            const std::size_t li_f = comp ? pproj->local_i : i_full;
            const std::size_t lj_f = comp ? pproj->local_j : j_full;
            auto& bf_diag = comp ? bar_fock_sub : acc.bar_fock_rot;
            const std::size_t f_ld = comp ? r_ri : n_ri;
            for (std::size_t a = 0; a < rv; ++a) {
              const std::size_t ga = ro + a;
              for (std::size_t b = 0; b < rv; ++b) {
                const std::size_t gb = ro + b;
                const std::size_t ab = a * rv + b;
                const std::size_t ba = b * rv + a;
                const double gab =
                    comp ? g_loc_pair[pid][ab]
                         : (use_pair_screened_lmp2 ? g_raw_pair[pid][ab]
                                                   : g_full[(i * n_act + j) * vv + ab]);
                const double gba =
                    comp ? g_loc_pair[pid][ba]
                         : (use_pair_screened_lmp2 ? g_raw_pair[pid][ba]
                                                   : g_full[(i * n_act + j) * vv + ba]);
                const double cab = comp
                                       ? (0.375 * c_loc_pair[pid][ab] + 0.125 * c_loc_pair[pid][ba])
                                       : c_sp_raw[(i * n_act + j) * vv + ab];
                const double cba = comp
                                       ? (0.375 * c_loc_pair[pid][ba] + 0.125 * c_loc_pair[pid][ab])
                                       : c_sp_raw[(i * n_act + j) * vv + ba];
                const double inv_g =
                    comp ? inv_gap_loc_pair[pid][ab] : inv_gap_diagfock[pid * vv + ab];
                const double mab = gab + cab;
                const double mba = gba + cba;
                bar_g_eff[ab] += w_unc * 2.0 * (4.0 * cab - 2.0 * cba) * inv_g;
                const double dm = w_unc * 2.0 * (4.0 * mab - 2.0 * mba) * inv_g;
                bar_c_eff[ab] += 0.375 * dm;
                bar_c_eff[ba] += 0.125 * dm;
                const double diff_q = (2.0 * mab - mba) * mab - (2.0 * gab - gba) * gab;
                const double bgap = -w_unc * 2.0 * diff_q * inv_g * inv_g;
                bf_diag[ga * f_ld + ga] += bgap;
                bf_diag[gb * f_ld + gb] += bgap;
                bf_diag[li_f * f_ld + li_f] -= bgap;
                bf_diag[lj_f * f_ld + lj_f] -= bgap;
              }
            }
          }
          if (comp) {
            f12_proj_detail::pullback_mat_ri_fast(fock_rot, fock_ao_cache, ri_ao_basis,
                                                  bar_fock_sub.data(), *pproj, acc.bar_fock_rot,
                                                  *padj, fock_madj, plan, total_work);
            f12_proj_detail::pullback_mat_ri_fast(exch_rot, exch_ao_cache, ri_ao_basis,
                                                  bar_exch_sub.data(), *pproj, acc.bar_exch_rot,
                                                  *padj, exch_madj, plan, total_work);
          }
        }

        accum_bar_g_pair_to_slices(blk, pproj, diag, bar_g_eff, bar_fit_i,
                                   diag ? bar_rc_i : bar_rc_j);
        pullback_pair_c_to_slices(i_full, j_full, fop, blk, pproj, padj, diag, bar_c_eff, bar_c_ij,
                                  bar_fit_i, bar_fit_j, bar_f12_i, bar_f12_j, acc.bar_fock_rot,
                                  acc.bar_metric_f12);

        pullback_pair_projected_blocks(
            i, j, i_full, j_full, diag, n_aux, n_mo_full, n_cabs, n_ri_ao, n_atoms, occ_dim_lf,
            vir_dim_lf, options.fit_gamma, options.fit_lo, options.fit_hi, options.cabs_lo,
            options.cabs_hi, d_ri_atom, aux_atoms, ri_ao_atoms, j_corr, c_cabs, s_ri, fop,
            cabs_ops[pid], pproj, padj, blk, fit_rot, raw_coul_rot, raw_f12_rot, raw_f12_sq_rot,
            raw_f12_over_rot, raw_comm_rot, bar_fit_i, bar_fit_j, bar_rc_i, bar_rc_j, bar_f12_i,
            bar_f12_j, bar_f12_sq_i, bar_f12_sq_j, bar_f12_ovr_i, bar_f12_ovr_j, bar_comm_i,
            bar_comm_j, acc, lf12_arena, plan, total_work,
            use_pair_compressed_ri ? &ri_slice_cache : nullptr,
            use_pair_compressed_ri ? &ri_ao_basis : nullptr,
            use_pair_compressed_ri ? &gc_slice_adj : nullptr);
        if (comp) {
          commit_ri_pair_adj(i, j, diag, n_obs_ao, n_ri_ao, n_atoms, options.cabs_lo,
                             options.cabs_hi, d_ri_atom, obs_ao_atoms, ri_ao_atoms, *pproj, *padj,
                             acc);
        }
      }
    }
    if (use_pair_compressed_ri) {
      f12_proj_detail::flush_ri_mat_ao_adj(fock_madj, fock_ao_cache, ri_ao_basis, acc.bar_fock_rot,
                                           acc.bar_u_occ_ri, acc.bar_u_vir_ri, acc.bar_u_cabs_ri,
                                           plan);
      f12_proj_detail::flush_ri_mat_ao_adj(exch_madj, exch_ao_cache, ri_ao_basis, acc.bar_exch_rot,
                                           acc.bar_u_occ_ri, acc.bar_u_vir_ri, acc.bar_u_cabs_ri,
                                           plan);
      const std::vector<std::vector<double>>* fam_ptrs[6] = {any_global_fit_ri ? &fit_rot : nullptr,
                                                             &raw_coul_rot,
                                                             &raw_f12_rot,
                                                             &raw_f12_sq_rot,
                                                             &raw_f12_over_rot,
                                                             &raw_comm_rot};
      std::vector<std::vector<double>>* acc_fam_ptrs[6] = {
          &acc.bar_fit_rot,    &acc.bar_raw_coul_rot, &acc.bar_raw_f12_rot,
          &acc.bar_raw_f12_sq, &acc.bar_raw_f12_ovr,  &acc.bar_raw_comm};
      f12_proj_detail::flush_ri_slice_ao_adj(gc_slice_adj, ri_slice_cache, ri_ao_basis, fam_ptrs,
                                             acc_fam_ptrs, acc.bar_u_occ_ri, acc.bar_u_vir_ri,
                                             acc.bar_u_cabs_ri, plan, total_work);
    }
  };

  // 7. Compute exact analytic forces for HF, ordinary local MP2, and matched pair-local MP2-F12.
  double cpl_res_max = 0.0;
  std::vector<double> hf_forces;
  std::vector<double> mp2_ord_forces;
  std::vector<double> local_mp2_f12_forces;
  std::vector<double> mp2_f12_corr_forces;
  if (options.compute_forces) {
    if (options.skip_hf_forces) {
      hf_forces.assign(ncoord, 0.0);
    } else {
      const auto t_hff = Clock::now();
      hf_forces = session.hf_forces();
      timing.df_rhf_session_sec += elapsed_sec(t_hff, Clock::now());
    }
    mp2_ord_forces.assign(ncoord, 0.0);
    local_mp2_f12_forces.assign(ncoord, 0.0);
    mp2_f12_corr_forces.assign(ncoord, 0.0);

    if (need_low_order_forces) {
      // 7a. Ordinary local MP2 force (skipped when F12 is active and caller only consumes
      //     local_mp2_f12_forces).
      const bool run_mp2_ord_forces = !(f12_active && options.skip_separate_mp2_ord_forces);
      if (run_mp2_ord_forces) {
        const auto t_rmp2 = Clock::now();
        RotatedCotangentAccum ord_acc(n_occ_full, n_act, n_atoms, n_ri, n_ri_ao, n_cabs, n_aux,
                                      n_mo_full, n_obs_ao, n_vir, false, use_pair_compressed_ri);
        std::vector<double> bar_g_mp2_ord(oo * vv, 0.0);
        std::vector<double> bar_w_pair_ord(n_pairs, 0.0);
        accum_stationary_mp2_energy_vjp(1.0, g_mp2, t2_mp2_ord, bar_g_mp2_ord, ord_acc.bar_fock_rot,
                                        &bar_w_pair_ord);
        std::vector<double> bar_g_ord(oo * vv, 0.0);
        std::vector<std::vector<double>> bar_w_lo_ord(n_pairs, std::vector<double>(vv, 0.0));
        pullback_virtual_domains_and_seed(bar_g_mp2_ord, std::move(bar_w_lo_ord), {}, {}, bar_g_ord,
                                          ord_acc, &bar_w_pair_ord);
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j = i; j < n_act; ++j) {
            const std::size_t pid = pair_id(i, j);
            accum_bar_w_pair_to_d_atom(i, j, pid, bar_w_pair_ord[pid], ord_acc);
          }
        }
        pullback_pair_g_and_c_slices(bar_g_ord, {}, {}, ord_acc);
        double cpl_sec = 0.0;
        const auto ord_cot = finalize_canonical_cotangents(
            ord_acc, state, fock_ri, exchange_ri, b_mo_corr, fit_coul_obs, raw_coul_obs, active_occ,
            n_act, n_atoms, n_ri_ao, obs_ao_atoms, l_act, s_l_act, u_loc, u_full, r_ri,
            localized_occupied, pm_res, plan, cpl_res_max,
            use_pair_compressed_ri ? &ri_proj_ctx : nullptr,
            ri_dom_ctx.active ? &ri_dom_ctx : nullptr, &cpl_sec);
        timing.reverse_mp2_f12_sec += std::max(0.0, elapsed_sec(t_rmp2, Clock::now()) - cpl_sec);
        timing.reverse_cphf_sec += cpl_sec;
        const auto t_cphf = Clock::now();
        mp2_ord_forces = session.pullback_forces(ord_cot, mean_field_work);
        timing.reverse_cphf_sec += elapsed_sec(t_cphf, Clock::now());
      }

      // 7b. Matched pair-local MP2-F12 force (equals mp2_ord_forces when !f12_active).
      if (!f12_active) {
        local_mp2_f12_forces = mp2_ord_forces;
      } else {
        const std::size_t w_rf12_0 = total_work;
        const auto t_rf12 = Clock::now();
        RotatedCotangentAccum f12_acc(n_occ_full, n_act, n_atoms, n_ri, n_ri_ao, n_cabs, n_aux,
                                      n_mo_full, n_obs_ao, n_vir, false, use_pair_compressed_ri);
        std::vector<double> bar_rhs_f12(oo * vv, 0.0);
        std::vector<double> bar_w_pair_f12(n_pairs, 0.0);
        accum_stationary_mp2_energy_vjp(1.0, rhs_mp2_f12, t2_mp2_f12, bar_rhs_f12,
                                        f12_acc.bar_fock_rot, &bar_w_pair_f12);
        std::vector<std::vector<double>> bar_c_raw_f12(n_pairs, std::vector<double>(vv, 0.0));
        std::vector<std::vector<double>> bar_w_lo_f12(n_pairs, std::vector<double>(vv, 0.0));
        pullback_c_eff_to_pair_terms(bar_rhs_f12, bar_c_raw_f12, bar_w_pair_f12, bar_w_lo_f12);
        std::vector<double> bar_g_f12(oo * vv, 0.0);
        pullback_virtual_domains_and_seed(bar_rhs_f12, std::move(bar_w_lo_f12), {}, {}, bar_g_f12,
                                          f12_acc, &bar_w_pair_f12);
        const std::size_t w_rf12_fx0 = total_work;
        pullback_offdiag_fx([](std::size_t, std::size_t, std::size_t) { return 1.0; },
                            bar_w_pair_f12, f12_acc);
        const std::size_t w_rf12_fx1 = total_work;
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j = i; j < n_act; ++j) {
            const std::size_t pid = pair_id(i, j);
            bar_w_pair_f12[pid] += e_f12_uncoupled_pair[pid];
            accum_bar_w_pair_to_d_atom(i, j, pid, bar_w_pair_f12[pid], f12_acc);
          }
        }
        pullback_pair_g_and_c_slices(bar_g_f12, bar_c_raw_f12, w_pair, f12_acc);
        const std::size_t w_rf12_gc1 = total_work;
        double cpl_sec = 0.0;
        const auto f12_cot = finalize_canonical_cotangents(
            f12_acc, state, fock_ri, exchange_ri, b_mo_corr, fit_coul_obs, raw_coul_obs, active_occ,
            n_act, n_atoms, n_ri_ao, obs_ao_atoms, l_act, s_l_act, u_loc, u_full, r_ri,
            localized_occupied, pm_res, plan, cpl_res_max,
            use_pair_compressed_ri ? &ri_proj_ctx : nullptr,
            ri_dom_ctx.active ? &ri_dom_ctx : nullptr, &cpl_sec);
        timing.reverse_mp2_f12_sec += std::max(0.0, elapsed_sec(t_rf12, Clock::now()) - cpl_sec);
        timing.reverse_cphf_sec += cpl_sec;
        (void)w_rf12_0;
        (void)w_rf12_fx0;
        (void)w_rf12_fx1;
        (void)w_rf12_gc1;
        const auto t_cphf = Clock::now();
        local_mp2_f12_forces = session.pullback_forces(f12_cot, mean_field_work);
        timing.reverse_cphf_sec += elapsed_sec(t_cphf, Clock::now());
        if (run_mp2_ord_forces) {
          for (std::size_t c = 0; c < ncoord; ++c) {
            mp2_f12_corr_forces[c] = local_mp2_f12_forces[c] - mp2_ord_forces[c];
          }
        }
      }
    }
  }

  // 8. Optional Local CCSD-F12b & exact matched subtraction `E_local_CCSD-F12b -
  // E_matched_local_MP2-F12`, plus optional single-pass local triples / per-orbital (T+).
  double delta_ccsd_f12b_energy = 0.0;
  double conventional_triples_energy = 0.0;
  double triples_energy = 0.0;
  f12::F12EffectiveTriplesModel effective_triples_model = f12::F12EffectiveTriplesModel::None;
  double tplus_scale_factor = 1.0;
  std::vector<double> tplus_orbital_scales;
  std::vector<double> triples_occ_energies;
  double tplus_c_mp2 = 0.0, tplus_c_f12 = 0.0, tplus_c_t = 0.0;
  std::vector<double> delta_ccsd_f12b_forces;
  std::vector<double> triples_forces;
  std::size_t ccsd_iters = 0;
  double ccsd_res_norm = 0.0;
  std::size_t lam_iters = 0;
  double lam_res_norm = 0.0;
  bool dense_cc_used_cpu_fallback = false;
  if (options.compute_forces) {
    delta_ccsd_f12b_forces.assign(ncoord, 0.0);
    triples_forces.assign(ncoord, 0.0);
  }

  if (options.include_ccsd) {
    if (use_sparse_cc) {
      // ==========================================================================================
      // 8-sparse. O(N) Active-Pair PNO-Compressed Local-Fit CCSD-F12b + Lambda (#3621 §4).
      // Reuses compiler-owned sparse_detail::eval_sparse_local_cc_residual(_vjp) with zero global
      // b_oo/b_ov/b_vv or O(N^7) dense virtual contractions, coupled to PNO-compressed F12b V
      // blocks and pair_local_f12_res_{diag,offdiag} / back_coupling AOT kernels.
      // ==========================================================================================
      const auto t_cc0 = Clock::now();
      sparse_detail::ScopedSparseCcLinalgPlan scoped_sp_plan(plan);
      const bool do_cc_forces = options.compute_forces && !options.skip_delta_ccsd_forces;
      const std::size_t n_mo_act = n_act + n_vir;

      // 8s-1. Build lightweight SmoothDfRhfRef, localized active Fock f_loc, c_vir, and w_fit_atom.
      detail::SmoothDfRhfRef ref_cc{};
      ref_cc.nbf = n_obs_ao;
      ref_cc.naux = n_aux;
      ref_cc.n_occ = n_act;
      ref_cc.n_vir = n_vir;
      ref_cc.n_mo = n_mo_act;
      ref_cc.one_e.overlap = state.obs_overlap;
      ref_cc.df.three_center = session.obs_three_center_corr();
      ref_cc.df.metric = j_corr;

      std::vector<double> c_vir_obs(n_obs_ao * n_vir, 0.0);
      for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          c_vir_obs[mu * n_vir + a] = state.mo_coefficients_obs[mu * n_mo_full + vir_full[a]];
        }
      }
      std::vector<double> f_loc(n_mo_act * n_mo_act, 0.0);
      for (std::size_t i = 0; i < n_act; ++i) {
        for (std::size_t j = 0; j < n_act; ++j) {
          f_loc[i * n_mo_act + j] = f_oo_act[i * n_act + j];
        }
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double fia = fock_rot[active_occ[i] * n_ri + vir_full[a]];
          f_loc[i * n_mo_act + (n_act + a)] = fia;
          f_loc[(n_act + a) * n_mo_act + i] = fia;
        }
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          f_loc[(n_act + a) * n_mo_act + (n_act + b)] = fock_rot[vir_full[a] * n_ri + vir_full[b]];
        }
      }

      std::vector<int> aux_atoms_int(n_aux, 0);
      for (std::size_t p = 0; p < n_aux; ++p) aux_atoms_int[p] = static_cast<int>(aux_atoms[p]);
      std::vector<double> w_fit_atom(n_act * n_atoms, 1.0);
      if (options.enable_local_fitting) {
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t a = 0; a < n_atoms; ++a) {
            w_fit_atom[i * n_atoms + a] =
                quintic_smoothstep(d_ri_atom[i * n_atoms + a], options.fit_lo, options.fit_hi);
          }
        }
      }
      sparse_detail::SparseRetainedMetricSubspace retained_sub{};
      retained_sub.truncated = false;
      retained_sub.naux = n_aux;
      retained_sub.r_kept = n_aux;

      SparseDlpnoOptions sp_opts{};
      sp_opts.mode = SmoothPnoMode::SmoothQuintic;
      sp_opts.enable_local_fitting = true;
      sp_opts.fit_gamma = options.fit_gamma;
      sp_opts.enable_pair_screening = options.enable_pair_screening;
      sp_opts.enable_pao_domain = options.enable_pao_domain;
      sp_opts.filter_singles = cc_vir_active;
      sp_opts.kappa = options.kappa;
      sp_opts.compute_forces = do_cc_forces;
      sp_opts.host_memory_budget_bytes = options.host_memory_budget_bytes;
      sp_opts.linalg_plan = plan;
#if GENERATIVEQC_HAS_CUDA
      sp_opts.use_cuda = (cuda_ctx != nullptr);
      std::size_t mol_live_before_sparse = 0;
      if (cuda_ctx != nullptr) {
        // Release releasable molecular scratch and any stale sparse context before sparse CC so
        // `mol_live_before_sparse` reflects only retained molecular allocations (#3621 §5).
        f12::cuda_ops::release_sparse_cuda_context(cuda_ctx);
        f12::cuda_ops::release_scratch_cuda(cuda_ctx);
        mol_live_before_sparse = f12::cuda_ops::allocated_bytes_cuda(cuda_ctx);
        if (options.device_memory_budget_bytes > 0) {
          if (mol_live_before_sparse >= options.device_memory_budget_bytes) {
            throw std::runtime_error(
                "SmoothPairLocalF12 device_memory_budget_bytes exhausted by retained molecular "
                "CUDA allocations before sparse CC");
          }
          sp_opts.device_memory_budget_bytes =
              options.device_memory_budget_bytes - mol_live_before_sparse;
        } else {
          sp_opts.device_memory_budget_bytes = 0;
        }
      }
      auto merge_sparse_cuda_tel = [&](const SparseCudaTelemetry& sp_tel, bool is_reverse) {
        if (cuda_ctx == nullptr) return;
        auto* dst = is_reverse ? f12::cuda_ops::reverse_telemetry_mut(cuda_ctx)
                               : f12::cuda_ops::forward_telemetry_mut(cuda_ctx);
        dst->batches += sp_tel.batches;
        dst->kernels += sp_tel.kernels;
        dst->flops += sp_tel.flops;
        dst->h2d_bytes += sp_tel.h2d_bytes;
        dst->d2h_bytes += sp_tel.d2h_bytes;
        dst->sync_count += sp_tel.sync_count;
        dst->h2d_sec += sp_tel.h2d_sec;
        dst->kernel_sec += sp_tel.kernel_sec;
        dst->d2h_sec += sp_tel.d2h_sec;
        dst->sync_sec += sp_tel.sync_sec;
        if (sp_tel.peak_device_bytes > 0) {
          f12::cuda_ops::record_external_peak_cuda(
              cuda_ctx, mol_live_before_sparse + sp_tel.peak_device_bytes, is_reverse);
        }
      };
#else
      sp_opts.use_cuda = false;
#endif

      // 8s-2. Compress W_cc[pid] -> orthonormal PNO basis (Q_p [n_vir, r_p], w_pno [r_p]) and
      // build pair LocalFitFactor for active pairs (w_pair[pid] > 0).
      const bool use_direct_pno_eigs = !options.enable_pao_domain && options.enable_pno_filter;
      const bool use_wcc_eigs = options.enable_pao_domain;
      std::vector<tensor::CpuSymmetricEigenResult> w_cc_eigs(use_wcc_eigs ? n_pairs : 0);
      std::vector<std::vector<std::size_t>> sp_kept_cols(n_pairs);
      std::vector<sparse_detail::SparsePair> sp_pairs(n_pairs);
      std::vector<std::vector<double>> rhs_pno(n_pairs);
      std::vector<std::vector<double>> c_eff_pno(n_pairs);
      std::vector<std::vector<double>> delta_g_pno(n_pairs);
      std::vector<std::size_t> cc_pair_lookup(oo, sparse_detail::kInvalidPair);
      std::vector<std::vector<std::size_t>> cc_neighbors(n_act);

      const std::vector<double>& rhs_cc_mp2 = f12_cc_active ? rhs_mp2_f12 : g_mp2;
      const std::vector<double>& t2_cc_init = f12_cc_active ? t2_mp2_f12 : t2_mp2_ord;
      std::vector<double> w_fit_ij(n_aux, 1.0);
      for (std::size_t i = 0; i < n_act; ++i) {
        for (std::size_t j = i; j < n_act; ++j) {
          const std::size_t pid = pair_id(i, j);
          auto& sp = sp_pairs[pid];
          sp.i = i;
          sp.j = j;
          sp.w_pair = w_pair[pid];
          sp.w_cc_pair = w_pair[pid];
          if (w_pair[pid] <= 0.0) continue;

          for (std::size_t p = 0; p < n_aux; ++p) {
            const double wi = w_fit_atom[i * n_atoms + aux_atoms[p]];
            const double wj = w_fit_atom[j * n_atoms + aux_atoms[p]];
            w_fit_ij[p] = wi + wj - wi * wj;
          }
          sp.fit = sparse_detail::build_local_fit_factor(
              j_corr, n_aux, w_fit_ij, options.fit_gamma, true, retained_sub, plan,
              /*allow_global_df_shortcut=*/false, /*record_reverse_cache=*/do_cc_forces);

          if (use_compressed_pno) {
            const auto& pv = pair_proj[pid].vir;
            const std::size_t rv = pv.r;
            const auto& eig = pno_loc_eigs[pid];
            std::vector<std::size_t> kept;
            std::vector<double> wv;
            kept.reserve(rv);
            wv.reserve(rv);
            for (std::size_t k = 0; k < rv; ++k) {
              const double wk =
                  quintic_smoothstep(eig.values[k], options.pno_n_lo, options.pno_n_hi);
              if (wk > 0.0) {
                kept.push_back(k);
                wv.push_back(wk);
              }
            }
            const std::size_t r = kept.size();
            sp.r_pno = r;
            sp.w_pno = std::move(wv);
            sp_kept_cols[pid] = kept;
            if (r > 0) {
              std::vector<double> v_kept(rv * r, 0.0);
              for (std::size_t u = 0; u < r; ++u) {
                const std::size_t k = kept[u];
                for (std::size_t row = 0; row < rv; ++row) {
                  v_kept[row * r + u] = eig.vectors[row * rv + k];
                }
              }
              sp.q_pno.assign(n_vir * r, 0.0);
              if (pv.use_global) {
                sp.q_pno = std::move(v_kept);
              } else {
                tensor::cpu_gemm('N', 'N', n_vir, r, rv, pv.q_basis.data(), v_kept.data(),
                                 sp.q_pno.data(), 1.0, 0.0, plan);
              }
              sp.eps_pno.assign(r, 0.0);
              for (std::size_t u = 0; u < r; ++u) {
                double ep = 0.0;
                for (std::size_t a = 0; a < n_vir; ++a) {
                  const double v = sp.q_pno[a * r + u];
                  ep += v * v * eps_vir[a];
                }
                sp.eps_pno[u] = ep;
              }
            }
          } else if (use_direct_pno_eigs) {
            const auto& eig = pno_eigs[pid];
            std::vector<std::size_t> kept;
            std::vector<double> wv;
            kept.reserve(n_vir);
            wv.reserve(n_vir);
            for (std::size_t k = 0; k < n_vir; ++k) {
              const double wk =
                  quintic_smoothstep(eig.values[k], options.pno_n_lo, options.pno_n_hi);
              if (wk > 0.0) {
                kept.push_back(k);
                wv.push_back(wk);
              }
            }
            const std::size_t r = kept.size();
            sp.r_pno = r;
            sp.w_pno = std::move(wv);
            sp_kept_cols[pid] = kept;
            if (r > 0) {
              sp.q_pno.assign(n_vir * r, 0.0);
              sp.eps_pno.assign(r, 0.0);
              for (std::size_t u = 0; u < r; ++u) {
                const std::size_t k = kept[u];
                double ep = 0.0;
                for (std::size_t a = 0; a < n_vir; ++a) {
                  const double v = eig.vectors[a * n_vir + k];
                  sp.q_pno[a * r + u] = v;
                  ep += v * v * eps_vir[a];
                }
                sp.eps_pno[u] = ep;
              }
            }
          } else if (use_wcc_eigs) {
            w_cc_eigs[pid] = tensor::cpu_symmetric_eigen(w_cc[pid], n_vir, plan);
            const auto& eig = w_cc_eigs[pid];
            std::vector<std::size_t> kept;
            std::vector<double> wv;
            kept.reserve(n_vir);
            wv.reserve(n_vir);
            for (std::size_t k = 0; k < n_vir; ++k) {
              if (std::abs(eig.values[k]) > 1.0e-14) {
                kept.push_back(k);
                wv.push_back(eig.values[k]);
              }
            }
            const std::size_t r = kept.size();
            sp.r_pno = r;
            sp.w_pno = std::move(wv);
            sp_kept_cols[pid] = kept;
            if (r > 0) {
              sp.q_pno.assign(n_vir * r, 0.0);
              sp.eps_pno.assign(r, 0.0);
              for (std::size_t u = 0; u < r; ++u) {
                const std::size_t k = kept[u];
                double ep = 0.0;
                for (std::size_t a = 0; a < n_vir; ++a) {
                  const double v = eig.vectors[a * n_vir + k];
                  sp.q_pno[a * r + u] = v;
                  ep += v * v * eps_vir[a];
                }
                sp.eps_pno[u] = ep;
              }
            }
          } else {
            sp.r_pno = n_vir;
            sp.q_pno = id_vv;
            sp.w_pno.assign(n_vir, 1.0);
            sp.eps_pno = eps_vir;
          }

          const std::size_t r = sp.r_pno;
          if (r > 0) {
            cc_pair_lookup[i * n_act + j] = pid;
            cc_pair_lookup[j * n_act + i] = pid;
            cc_neighbors[i].push_back(j);
            if (j != i) cc_neighbors[j].push_back(i);

            auto project_vv = [&](const double* mat_vv, std::vector<double>& out_rr) {
              out_rr.assign(r * r, 0.0);
              std::vector<double> tmp_vr(n_vir * r, 0.0);
              tensor::cpu_gemm('N', 'N', n_vir, r, n_vir, mat_vv, sp.q_pno.data(), tmp_vr.data(),
                               1.0, 0.0, plan);
              tensor::cpu_gemm('T', 'N', r, r, n_vir, sp.q_pno.data(), tmp_vr.data(), out_rr.data(),
                               1.0, 0.0, plan);
              total_work += 2 * (vv * r + n_vir * r * r);
            };
            project_vv(t2_cc_init.data() + (i * n_act + j) * vv, sp.t0_pno);
            sp.t2_pno = sp.t0_pno;
            project_vv(rhs_cc_mp2.data() + (i * n_act + j) * vv, rhs_pno[pid]);
            if (f12_cc_active) {
              if (!c_eff_full.empty()) {
                project_vv(c_eff_full.data() + (i * n_act + j) * vv, c_eff_pno[pid]);
              } else {
                const double wp = w_pair[pid];
                project_vv(c_sp_raw.data() + (i * n_act + j) * vv, c_eff_pno[pid]);
                for (double& v : c_eff_pno[pid]) v *= wp;
              }
            }
            if (lo_vir_active || use_pair_screened_lmp2) {
              std::vector<double> dg_vv(vv, 0.0);
              const double* gmp = g_mp2.data() + (i * n_act + j) * vv;
              const double* gfl = use_pair_screened_lmp2 ? g_raw_pair[pid].data()
                                                         : (g_full.data() + (i * n_act + j) * vv);
              for (std::size_t k = 0; k < vv; ++k) dg_vv[k] = gmp[k] - gfl[k];
              project_vv(dg_vv.data(), delta_g_pno[pid]);
            }
          }
        }
      }

      // 8s-3. Build AO overlap adjacency, overlapping_pairs, two_hop_neighbors,
      // SparseLocalCcContext, lazy ref_cc.w_metric (only if any fit factor uses full unit weights),
      // local 3-center cache, sp.b_vv_pno0, and static local CC caches.
      std::vector<std::vector<std::size_t>> ao_ovlp_nbrs(n_obs_ao);
      for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
        for (std::size_t nu = mu; nu < n_obs_ao; ++nu) {
          const double* ptr = ref_cc.df.three_center.data() + (mu * n_obs_ao + nu) * n_aux;
          double mmax = 0.0;
          for (std::size_t s = 0; s < n_aux; ++s) mmax = std::max(mmax, std::abs(ptr[s]));
          if (mmax > 1.0e-11) {
            ao_ovlp_nbrs[mu].push_back(nu);
            if (nu != mu) ao_ovlp_nbrs[nu].push_back(mu);
          }
        }
      }

      std::vector<std::vector<std::size_t>> overlapping_pairs(n_pairs);
      {
        std::vector<std::vector<double>> q_row_norms(n_pairs);
        for (std::size_t p = 0; p < n_pairs; ++p) {
          const std::size_t rp = sp_pairs[p].r_pno;
          if (rp == 0) continue;
          q_row_norms[p].assign(n_vir, 0.0);
          for (std::size_t a = 0; a < n_vir; ++a) {
            double sq = 0.0;
            const double* row = sp_pairs[p].q_pno.data() + a * rp;
            for (std::size_t u = 0; u < rp; ++u) sq += row[u] * row[u];
            q_row_norms[p][a] = std::sqrt(sq);
          }
        }
        std::vector<double> s_tmp;
        for (std::size_t p = 0; p < n_pairs; ++p) {
          const std::size_t rp = sp_pairs[p].r_pno;
          if (rp == 0) continue;
          const auto& rn_p = q_row_norms[p];
          for (std::size_t q = p; q < n_pairs; ++q) {
            const std::size_t rq = sp_pairs[q].r_pno;
            if (rq == 0) continue;
            if (q != p) {
              const auto& rn_q = q_row_norms[q];
              double cs_bound = 0.0;
              for (std::size_t a = 0; a < n_vir; ++a) cs_bound += rn_p[a] * rn_q[a];
              if (cs_bound <= 5.0e-9) continue;
              s_tmp.assign(rp * rq, 0.0);
              tensor::cpu_gemm('T', 'N', rp, rq, n_vir, sp_pairs[p].q_pno.data(),
                               sp_pairs[q].q_pno.data(), s_tmp.data(), 1.0, 0.0, plan);
              total_work += 2 * rp * rq * n_vir;
              double max_abs = 0.0;
              for (double v : s_tmp) max_abs = std::max(max_abs, std::abs(v));
              if (max_abs <= 5.0e-9) continue;
            }
            overlapping_pairs[p].push_back(q);
            if (q != p) overlapping_pairs[q].push_back(p);
          }
        }
        for (auto& vec : overlapping_pairs) std::sort(vec.begin(), vec.end());
      }

      std::vector<std::vector<std::size_t>> two_hop_neighbors(n_act);
      for (std::size_t j = 0; j < n_act; ++j) {
        std::vector<bool> mark(n_act, false);
        for (std::size_t i : cc_neighbors[j]) {
          for (std::size_t k : cc_neighbors[i]) mark[k] = true;
        }
        for (std::size_t k = 0; k < n_act; ++k) {
          if (mark[k]) two_hop_neighbors[j].push_back(k);
        }
      }

      std::vector<std::vector<std::size_t>> req_aux_for_occ;
      const std::vector<std::vector<std::size_t>> empty_ao_pno_u;
      sparse_detail::SparseLocalCcContext local_cc_ctx =
          sparse_detail::build_sparse_local_cc_context(
              ref_cc, l_act, c_vir_obs, w_fit_atom, aux_atoms_int, retained_sub, sp_pairs,
              cc_pair_lookup, cc_neighbors, two_hop_neighbors, overlapping_pairs,
              /*use_ao_ring=*/false, empty_ao_pno_u, ao_ovlp_nbrs, sp_opts, req_aux_for_occ,
              total_work);

      // Ensure pairs with w_pair > 0 (even if r_pno == 0, for t1*t1 energy) have aux slots cached.
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        const auto& sp = sp_pairs[pid];
        if (sp.w_cc_pair <= 0.0 || sp.fit.active_aux.empty()) continue;
        req_aux_for_occ[sp.i].insert(req_aux_for_occ[sp.i].end(), sp.fit.active_aux.begin(),
                                     sp.fit.active_aux.end());
        if (sp.j != sp.i) {
          req_aux_for_occ[sp.j].insert(req_aux_for_occ[sp.j].end(), sp.fit.active_aux.begin(),
                                       sp.fit.active_aux.end());
        }
      }
      for (auto& vec : req_aux_for_occ) {
        std::sort(vec.begin(), vec.end());
        vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
      }

      // Populate ref_cc.w_metric lazily only when any local fit factor hits all-unit global
      // shortcut.
      bool any_uses_ref_w_metric = false;
      for (const auto& sp : sp_pairs) {
        if (sp.fit.use_ref_w_metric) any_uses_ref_w_metric = true;
      }
      for (const auto& ofit : local_cc_ctx.orb_fit) {
        if (ofit.use_ref_w_metric) any_uses_ref_w_metric = true;
      }
      if (any_uses_ref_w_metric && n_aux > 0) {
        ref_cc.j_eig = tensor::cpu_symmetric_eigen(j_corr, n_aux, plan);
        ref_cc.j_kept.resize(n_aux);
        std::iota(ref_cc.j_kept.begin(), ref_cc.j_kept.end(), 0);
        ref_cc.w_metric.assign(n_aux * n_aux, 0.0);
        std::vector<double> vs(n_aux * n_aux, 0.0);
        for (std::size_t k = 0; k < n_aux; ++k) {
          const double inv_s =
              (ref_cc.j_eig.values[k] > 1.0e-15) ? (1.0 / std::sqrt(ref_cc.j_eig.values[k])) : 0.0;
          for (std::size_t p = 0; p < n_aux; ++p) {
            vs[p * n_aux + k] = ref_cc.j_eig.vectors[p * n_aux + k] * inv_s;
          }
        }
        tensor::cpu_gemm('N', 'T', n_aux, n_aux, n_aux, vs.data(), ref_cc.j_eig.vectors.data(),
                         ref_cc.w_metric.data(), 1.0, 0.0, plan);
        total_work += 2 * n_aux * n_aux * n_aux;
      }

      // Build compact local 3-center half-transformed cache H(s, i, mu) = sum_nu (mu nu|s) L[nu,
      // i].
      constexpr std::size_t kInvSlot = std::numeric_limits<std::size_t>::max();
      std::vector<std::size_t> orb_aux_slot(n_act * n_aux, kInvSlot);
      std::vector<std::vector<double>> orb_half_ao(n_act);
      std::vector<std::vector<std::size_t>> aux_to_orbs(n_aux);
      for (std::size_t o = 0; o < n_act; ++o) {
        orb_half_ao[o].assign(req_aux_for_occ[o].size() * n_obs_ao, 0.0);
        for (std::size_t sl = 0; sl < req_aux_for_occ[o].size(); ++sl) {
          const std::size_t s = req_aux_for_occ[o][sl];
          orb_aux_slot[o * n_aux + s] = sl;
          aux_to_orbs[s].push_back(o);
        }
      }
      {
        std::vector<std::vector<std::size_t>> ao_occ_loc(n_act);
        for (std::size_t o = 0; o < n_act; ++o) {
          for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
            if (std::abs(l_act[nu * n_act + o]) > 1.0e-10) ao_occ_loc[o].push_back(nu);
          }
        }
        std::vector<unsigned char> mark_nu(n_obs_ao, 0), mark_mu(n_obs_ao, 0);
        std::vector<std::size_t> ao_nu, ao_mu;
        ao_nu.reserve(n_obs_ao);
        ao_mu.reserve(n_obs_ao);
        std::vector<double> ao_sub, l_sub, half_sub;
        for (std::size_t s = 0; s < n_aux; ++s) {
          const auto& orbs = aux_to_orbs[s];
          const std::size_t ks = orbs.size();
          if (ks == 0) continue;
          ao_nu.clear();
          ao_mu.clear();
          for (std::size_t o : orbs) {
            for (std::size_t nu : ao_occ_loc[o]) {
              if (!mark_nu[nu]) {
                mark_nu[nu] = 1;
                ao_nu.push_back(nu);
                for (std::size_t mu : ao_ovlp_nbrs[nu]) {
                  if (!mark_mu[mu]) {
                    mark_mu[mu] = 1;
                    ao_mu.push_back(mu);
                  }
                }
              }
            }
          }
          const std::size_t d_l = ao_nu.size(), d_m = ao_mu.size();
          if (d_l > 0 && d_m > 0) {
            ao_sub.assign(d_m * d_l, 0.0);
            l_sub.assign(d_l * ks, 0.0);
            half_sub.assign(d_m * ks, 0.0);
            for (std::size_t v = 0; v < d_l; ++v) {
              const std::size_t nu = ao_nu[v];
              for (std::size_t c = 0; c < ks; ++c) l_sub[v * ks + c] = l_act[nu * n_act + orbs[c]];
            }
            for (std::size_t u = 0; u < d_m; ++u) {
              const std::size_t row_off = ao_mu[u] * n_obs_ao;
              double* dst = ao_sub.data() + u * d_l;
              for (std::size_t v = 0; v < d_l; ++v) {
                dst[v] = ref_cc.df.three_center[(row_off + ao_nu[v]) * n_aux + s];
              }
            }
            tensor::cpu_gemm('N', 'N', d_m, ks, d_l, ao_sub.data(), l_sub.data(), half_sub.data(),
                             1.0, 0.0, plan);
            total_work += 2 * d_m * d_l * ks;
            for (std::size_t c = 0; c < ks; ++c) {
              const std::size_t o = orbs[c];
              const std::size_t sl = orb_aux_slot[o * n_aux + s];
              double* dst = orb_half_ao[o].data() + sl * n_obs_ao;
              for (std::size_t u = 0; u < d_m; ++u) dst[ao_mu[u]] = half_sub[u * ks + c];
            }
          }
          for (std::size_t nu : ao_nu) mark_nu[nu] = 0;
          for (std::size_t mu : ao_mu) mark_mu[mu] = 0;
        }
      }

      // Build undressed pair-local b_vv_pno0 [m_fit, r_p, r_p] via sparse AO overlap adjacency.
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        auto& sp = sp_pairs[pid];
        const std::size_t r = sp.r_pno;
        const std::size_t m = sp.fit.active_aux.size();
        if (r == 0 || m == 0) continue;
        sp.b_vv_pno0.assign(m * r * r, 0.0);
        const auto& c_pno = local_cc_ctx.c_pno_ao[pid];
        const auto& ao_p = local_cc_ctx.ao_pno[pid];
        const std::size_t m_p = ao_p.size();
        if (m_p == 0) continue;
        std::vector<unsigned char> is_ao_p(n_obs_ao, 0);
        for (std::size_t mu : ao_p) is_ao_p[mu] = 1;
        const std::size_t m_r = m * r;
        std::vector<double> tmp_half(m_p * m_r, 0.0);
        std::vector<std::size_t> active_nbrs;
        std::vector<double> g_mat, cp_mat;
        active_nbrs.reserve(m_p);
        for (std::size_t u = 0; u < m_p; ++u) {
          const std::size_t mu = ao_p[u];
          active_nbrs.clear();
          for (std::size_t nu : ao_ovlp_nbrs[mu]) {
            if (is_ao_p[nu]) active_nbrs.push_back(nu);
          }
          const std::size_t deg = active_nbrs.size();
          if (deg == 0) continue;
          g_mat.resize(deg * m);
          cp_mat.resize(deg * r);
          const std::size_t row_off = mu * n_obs_ao;
          for (std::size_t d = 0; d < deg; ++d) {
            const std::size_t nu = active_nbrs[d];
            const double* src = ref_cc.df.three_center.data() + (row_off + nu) * n_aux;
            double* gd = g_mat.data() + d * m;
            for (std::size_t q = 0; q < m; ++q) gd[q] = src[sp.fit.active_aux[q]];
            std::copy_n(c_pno.data() + nu * r, r, cp_mat.data() + d * r);
          }
          tensor::cpu_gemm('T', 'N', m, r, deg, g_mat.data(), cp_mat.data(),
                           tmp_half.data() + u * m_r, 1.0, 0.0, plan);
          total_work += 2 * deg * m * r;
        }
        std::vector<double> c_u(m_p * r, 0.0);
        for (std::size_t u = 0; u < m_p; ++u) {
          std::copy_n(c_pno.data() + ao_p[u] * r, r, c_u.data() + u * r);
        }
        std::vector<double> e3_r_qr(r * m_r, 0.0), raw_m(m * r * r, 0.0);
        tensor::cpu_gemm('T', 'N', r, m_r, m_p, c_u.data(), tmp_half.data(), e3_r_qr.data(), 1.0,
                         0.0, plan);
        for (std::size_t a = 0; a < r; ++a) {
          for (std::size_t q = 0; q < m; ++q) {
            std::copy_n(e3_r_qr.data() + a * m_r + q * r, r, raw_m.data() + (q * r + a) * r);
          }
        }
        const double* l_ptr =
            sp.fit.use_ref_w_metric ? ref_cc.w_metric.data() : sp.fit.l_fit.data();
        tensor::cpu_gemm('N', 'N', m, r * r, m, l_ptr, raw_m.data(), sp.b_vv_pno0.data(), 1.0, 0.0,
                         plan);
        total_work += 2 * (m_p * r * m_r + m * m * r * r);
      }

      const std::size_t w_cc_start = total_work;
      sparse_detail::populate_sparse_local_cc_static_caches(
          ref_cc, orb_half_ao, orb_aux_slot, f_loc, sp_pairs, overlapping_pairs, cc_neighbors,
          two_hop_neighbors, sp_opts, local_cc_ctx, total_work);
      const std::size_t w_after_cc_ctx = total_work;
      // Bound the static PNO overlap cache from remaining host headroom (#3621 §5).
      auto set_sparse_cc_overlap_budget = [&](std::size_t extra_live_bytes) {
        if (options.host_memory_budget_bytes == 0) {
          local_cc_ctx.set_pno_overlap_budget(/*bounded=*/false, 0);
          return;
        }
        const std::size_t known_live =
            estimated_retained_host_bytes + local_cc_ctx.total_bytes + extra_live_bytes;
        const std::size_t rem = (options.host_memory_budget_bytes > known_live)
                                    ? (options.host_memory_budget_bytes - known_live)
                                    : 0;
        local_cc_ctx.set_pno_overlap_budget(/*bounded=*/true, rem);
      };
      set_sparse_cc_overlap_budget(0);

      // 8s-4. Build PNO-compressed F12b V_vv_pno [r_p, r_p], V_vo_pno [r_p, n_act], V_ov_pno
      // [n_act, r_p] via compiler-owned cc_f12_v_tile in each active pair's (m_fit, r_p) basis.
      namespace vtile_aot = generativeqc::f12::cc_v_tile_generated;
      std::vector<std::vector<double>> v_vv_pno(n_pairs);
      std::vector<std::vector<double>> v_vo_pno(n_pairs);
      std::vector<std::vector<double>> v_ov_pno(n_pairs);
      std::vector<std::vector<double>> diag_w_pno_mat(n_pairs);
      std::size_t max_r_pno = 0;
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        const std::size_t r = sp_pairs[pid].r_pno;
        max_r_pno = std::max(max_r_pno, r);
        if (r > 0) {
          diag_w_pno_mat[pid].assign(r * r, 0.0);
          for (std::size_t u = 0; u < r; ++u)
            diag_w_pno_mat[pid][u * r + u] = sp_pairs[pid].w_pno[u];
        }
      }
      std::size_t vtile_arena_sz = 0;
      if (f12_cc_active && max_r_pno > 0) {
        const std::size_t max_side = std::max(max_r_pno, n_act);
        vtile_arena_sz =
            vtile_aot::cc_f12_v_tile_arena_elements(n_mo_full, n_aux, max_side, max_side);
        if (do_cc_forces) {
          vtile_arena_sz = std::max(vtile_arena_sz, vtile_aot::cc_f12_v_tile_vjp_arena_elements(
                                                        n_mo_full, n_aux, max_side, max_side));
        }
      }
      std::vector<double> vtile_arena(vtile_arena_sz, 0.0);
      // Lazily build J_corr^{-1} only if use_pair_compressed_ri hits a global-fit pair.
      std::vector<double> j_corr_inv_v;
      bool any_global_fit_v = false;
      if (use_pair_compressed_ri && f12_cc_active) {
        for (std::size_t pid : active_pids) {
          if (fit_ops[pid].use_global_fit) {
            any_global_fit_v = true;
            break;
          }
        }
      }
      if (use_pair_compressed_ri && f12_cc_active && any_global_fit_v && n_aux > 0) {
        const auto jeig = tensor::cpu_symmetric_eigen(j_corr, n_aux, plan);
        std::vector<double> vs(n_aux * n_aux, 0.0);
        double max_ev = 0.0;
        for (double ev : jeig.values) max_ev = std::max(max_ev, ev);
        const double floor_ev = std::max(1.0e-14, 1.0e-14 * max_ev);
        for (std::size_t k = 0; k < n_aux; ++k) {
          const double inv_ev = (jeig.values[k] > floor_ev) ? (1.0 / jeig.values[k]) : 0.0;
          for (std::size_t p = 0; p < n_aux; ++p)
            vs[p * n_aux + k] = jeig.vectors[p * n_aux + k] * inv_ev;
        }
        j_corr_inv_v.assign(n_aux * n_aux, 0.0);
        tensor::cpu_gemm('N', 'T', n_aux, n_aux, n_aux, vs.data(), jeig.vectors.data(),
                         j_corr_inv_v.data(), 1.0, 0.0, plan);
      }

      // Per-pair O(1) active-occ support and sparse AO helpers for compressed cc_f12_v_tile(_vjp).
      std::vector<std::vector<std::size_t>> vtile_act_occ(
          (use_pair_compressed_ri && f12_cc_active) ? n_pairs : 0);
      std::vector<std::vector<double>> v_vo_sub_pno(
          (use_pair_compressed_ri && f12_cc_active) ? n_pairs : 0);
      std::vector<std::vector<double>> v_ov_sub_pno(
          (use_pair_compressed_ri && f12_cc_active) ? n_pairs : 0);
      auto build_c_obs_q_and_lam = [&](const SmoothRiPairProj& proj, std::vector<double>& c_obs_q,
                                       std::vector<double>& lam_obs,
                                       std::vector<unsigned char>& is_ao_obs) {
        const std::size_t ro = proj.r_occ(), rv = proj.r_vir(), robs = proj.r_obs();
        std::vector<double> c_oq(n_obs_ao * ro, 0.0), c_vq(n_obs_ao * rv, 0.0);
        if (proj.occ.use_global) {
          c_oq = c_occ_rot;
        } else if (ro > 0) {
          tensor::cpu_gemm('N', 'N', n_obs_ao, ro, n_occ_full, c_occ_rot.data(),
                           proj.occ.q_basis.data(), c_oq.data(), 1.0, 0.0, plan);
        }
        if (proj.vir.use_global) {
          c_vq = c_vir_obs;
        } else if (rv > 0) {
          tensor::cpu_gemm('N', 'N', n_obs_ao, rv, n_vir, c_vir_obs.data(), proj.vir.q_basis.data(),
                           c_vq.data(), 1.0, 0.0, plan);
        }
        lam_obs.assign(robs, 1.0);
        if (!proj.occ.use_global) {
          for (std::size_t t = 0; t < ro; ++t) lam_obs[t] = proj.occ.lam[t];
        }
        if (!proj.vir.use_global) {
          for (std::size_t t = 0; t < rv; ++t) lam_obs[ro + t] = proj.vir.lam[t];
        }
        c_obs_q.assign(n_obs_ao * robs, 0.0);
        is_ao_obs.assign(n_obs_ao, 0);
        for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
          double* dst = c_obs_q.data() + nu * robs;
          std::copy_n(c_oq.data() + nu * ro, ro, dst);
          std::copy_n(c_vq.data() + nu * rv, rv, dst + ro);
          double rmax = 0.0;
          for (std::size_t t = 0; t < robs; ++t)
            rmax = std::max(rmax, std::abs(dst[t] * lam_obs[t]));
          if (rmax > 1.0e-10) is_ao_obs[nu] = 1;
        }
      };
      auto contract_ao_3c_sub = [&](const std::vector<double>& l_ao,
                                    const std::vector<std::size_t>& ao_l, std::size_t n_left,
                                    const std::vector<double>& r_ao,
                                    const std::vector<unsigned char>& is_ao_r, std::size_t r_obs,
                                    const LocalFitPairOp& fop, std::vector<double>& out_qlt,
                                    std::vector<double>* tmp_half_save = nullptr) {
        const std::size_t m_fit = fop.m_aux();
        const std::size_t m_l = ao_l.size();
        out_qlt.assign(m_fit * n_left * r_obs, 0.0);
        if (m_fit == 0 || n_left == 0 || r_obs == 0 || m_l == 0) {
          if (tmp_half_save) tmp_half_save->clear();
          return;
        }
        // Contract the compact left dimension (n_left = r_pno ~ 5) inside the AO-neighbor
        // loop first, then multiply by r_ao (r_obs ~ 28) via one BLAS-3 GEMM!
        std::vector<unsigned char> is_ao_l(n_obs_ao, 0);
        for (std::size_t mu : ao_l) is_ao_l[mu] = 1;
        std::vector<std::size_t> ao_r;
        ao_r.reserve(n_obs_ao);
        for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
          if (is_ao_r[nu]) ao_r.push_back(nu);
        }
        const std::size_t m_r = ao_r.size();
        if (m_r == 0) {
          if (tmp_half_save) tmp_half_save->clear();
          return;
        }
        const std::size_t ml = m_fit * n_left;
        std::vector<double> tmp_half(m_r * ml, 0.0);
        std::vector<std::size_t> nbrs;
        std::vector<double> g_mat, l_mat;
        nbrs.reserve(n_obs_ao);
        for (std::size_t u = 0; u < m_r; ++u) {
          const std::size_t nu = ao_r[u];
          nbrs.clear();
          for (std::size_t mu : ao_ovlp_nbrs[nu]) {
            if (is_ao_l[mu]) nbrs.push_back(mu);
          }
          const std::size_t deg = nbrs.size();
          if (deg == 0) continue;
          g_mat.resize(deg * m_fit);
          l_mat.resize(deg * n_left);
          const std::size_t row_off = nu * n_obs_ao;
          for (std::size_t d = 0; d < deg; ++d) {
            const std::size_t mu = nbrs[d];
            const double* src = ref_cc.df.three_center.data() + (row_off + mu) * n_aux;
            double* gd = g_mat.data() + d * m_fit;
            if (fop.use_global_fit) {
              std::copy_n(src, m_fit, gd);
            } else {
              for (std::size_t q = 0; q < m_fit; ++q) gd[q] = src[fop.active_aux[q]];
            }
            std::copy_n(l_ao.data() + mu * n_left, n_left, l_mat.data() + d * n_left);
          }
          tensor::cpu_gemm('T', 'N', m_fit, n_left, deg, g_mat.data(), l_mat.data(),
                           tmp_half.data() + u * ml, 1.0, 0.0, plan);
          total_work += 2 * deg * ml;
        }
        std::vector<double> r_sub(m_r * r_obs, 0.0);
        for (std::size_t u = 0; u < m_r; ++u) {
          std::copy_n(r_ao.data() + ao_r[u] * r_obs, r_obs, r_sub.data() + u * r_obs);
        }
        tensor::cpu_gemm('T', 'N', ml, r_obs, m_r, tmp_half.data(), r_sub.data(), out_qlt.data(),
                         1.0, 0.0, plan);
        total_work += 2 * m_r * ml * r_obs;
        if (tmp_half_save) *tmp_half_save = std::move(tmp_half);
      };
      auto pullback_ao_3c_sub =
          [&](const std::vector<double>& l_ao, const std::vector<std::size_t>& ao_l,
              std::size_t n_left, const std::vector<double>& r_ao,
              const std::vector<unsigned char>& is_ao_r, std::size_t r_obs,
              const std::vector<double>& lam_obs, const LocalFitPairOp& fop,
              const std::vector<double>& tmp_half, const std::vector<double>& bar_qlt,
              std::vector<double>& bar_l_ao, std::vector<double>& bar_r_ao_unscaled,
              std::vector<double>& bar_3c_ao) {
            const std::size_t m_fit = fop.m_aux();
            const std::size_t m_l = ao_l.size();
            if (m_fit == 0 || n_left == 0 || r_obs == 0 || m_l == 0) return;
            std::vector<unsigned char> is_ao_l(n_obs_ao, 0);
            for (std::size_t mu : ao_l) is_ao_l[mu] = 1;
            std::vector<std::size_t> ao_r;
            ao_r.reserve(n_obs_ao);
            for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
              if (is_ao_r[nu]) ao_r.push_back(nu);
            }
            const std::size_t m_r = ao_r.size();
            if (m_r == 0) return;
            const std::size_t ml = m_fit * n_left;
            std::vector<double> bar_qlt_sc(ml * r_obs, 0.0);
            for (std::size_t kl = 0; kl < ml; ++kl) {
              const double* s = bar_qlt.data() + kl * r_obs;
              double* d = bar_qlt_sc.data() + kl * r_obs;
              for (std::size_t t = 0; t < r_obs; ++t) d[t] = s[t] * lam_obs[t];
            }
            std::vector<double> r_sub(m_r * r_obs, 0.0);
            for (std::size_t u = 0; u < m_r; ++u) {
              std::copy_n(r_ao.data() + ao_r[u] * r_obs, r_obs, r_sub.data() + u * r_obs);
            }
            std::vector<double> bar_r_sub(m_r * r_obs, 0.0);
            std::vector<double> bar_tmp_half(m_r * ml, 0.0);
            tensor::cpu_gemm('N', 'N', m_r, r_obs, ml, tmp_half.data(), bar_qlt.data(),
                             bar_r_sub.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'T', m_r, ml, r_obs, r_sub.data(), bar_qlt_sc.data(),
                             bar_tmp_half.data(), 1.0, 0.0, plan);
            total_work += 4 * m_r * ml * r_obs;
            for (std::size_t u = 0; u < m_r; ++u) {
              double* dst = bar_r_ao_unscaled.data() + ao_r[u] * r_obs;
              const double* src = bar_r_sub.data() + u * r_obs;
              for (std::size_t t = 0; t < r_obs; ++t) dst[t] += src[t];
            }
            std::vector<std::size_t> nbrs;
            std::vector<double> g_mat, l_mat, bar_g_mat, bar_l_mat;
            nbrs.reserve(n_obs_ao);
            for (std::size_t u = 0; u < m_r; ++u) {
              const std::size_t nu = ao_r[u];
              nbrs.clear();
              for (std::size_t mu : ao_ovlp_nbrs[nu]) {
                if (is_ao_l[mu]) nbrs.push_back(mu);
              }
              const std::size_t deg = nbrs.size();
              if (deg == 0) continue;
              g_mat.resize(deg * m_fit);
              l_mat.resize(deg * n_left);
              bar_g_mat.assign(deg * m_fit, 0.0);
              bar_l_mat.assign(deg * n_left, 0.0);
              const std::size_t row_off = nu * n_obs_ao;
              for (std::size_t d = 0; d < deg; ++d) {
                const std::size_t mu = nbrs[d];
                const double* src = ref_cc.df.three_center.data() + (row_off + mu) * n_aux;
                double* gd = g_mat.data() + d * m_fit;
                if (fop.use_global_fit) {
                  std::copy_n(src, m_fit, gd);
                } else {
                  for (std::size_t q = 0; q < m_fit; ++q) gd[q] = src[fop.active_aux[q]];
                }
                std::copy_n(l_ao.data() + mu * n_left, n_left, l_mat.data() + d * n_left);
              }
              const double* bth = bar_tmp_half.data() + u * ml;
              tensor::cpu_gemm('N', 'T', deg, m_fit, n_left, l_mat.data(), bth, bar_g_mat.data(),
                               1.0, 0.0, plan);
              tensor::cpu_gemm('N', 'N', deg, n_left, m_fit, g_mat.data(), bth, bar_l_mat.data(),
                               1.0, 0.0, plan);
              total_work += 4 * deg * ml;
              for (std::size_t d = 0; d < deg; ++d) {
                const std::size_t mu = nbrs[d];
                double* b3 = bar_3c_ao.data() + (row_off + mu) * n_aux;
                const double* bg = bar_g_mat.data() + d * m_fit;
                if (fop.use_global_fit) {
                  for (std::size_t q = 0; q < m_fit; ++q) b3[q] += bg[q];
                } else {
                  for (std::size_t q = 0; q < m_fit; ++q) b3[fop.active_aux[q]] += bg[q];
                }
                double* bl = bar_l_ao.data() + mu * n_left;
                const double* bs = bar_l_mat.data() + d * n_left;
                for (std::size_t l = 0; l < n_left; ++l) bl[l] += bs[l];
              }
            }
          };

      auto build_pair_obs_v_slices =
          [&](std::size_t pid, std::vector<double>& raw_vir_pno, std::vector<double>& fit_vir_pno,
              std::vector<double>& raw_occ, std::vector<double>& fit_occ) {
            const auto& fop = fit_ops[pid];
            const auto& sp = sp_pairs[pid];
            const std::size_t m_fit = fop.m_aux();
            const std::size_t r = sp.r_pno;
            const std::size_t mm = n_mo_full * n_mo_full;
            raw_vir_pno.assign(m_fit * r * n_mo_full, 0.0);
            raw_occ.assign(m_fit * n_act * n_mo_full, 0.0);
            for (std::size_t q = 0; q < m_fit; ++q) {
              const std::size_t aux_idx = fop.use_global_fit ? q : fop.active_aux[q];
              const double* rslice = raw_coul_obs_rot.data() + aux_idx * mm;
              tensor::cpu_gemm('T', 'N', r, n_mo_full, n_vir, sp.q_pno.data(),
                               rslice + n_occ_full * n_mo_full,
                               raw_vir_pno.data() + q * r * n_mo_full, 1.0, 0.0, plan);
              for (std::size_t k = 0; k < n_act; ++k) {
                std::copy_n(rslice + active_occ[k] * n_mo_full, n_mo_full,
                            raw_occ.data() + (q * n_act + k) * n_mo_full);
              }
            }
            total_work += 2 * m_fit * r * n_mo_full * n_vir;
            fit_vir_pno.assign(m_fit * r * n_mo_full, 0.0);
            fit_occ.assign(m_fit * n_act * n_mo_full, 0.0);
            if (fop.use_global_fit) {
              for (std::size_t q = 0; q < m_fit; ++q) {
                const double* fslice = fit_coul_obs_rot.data() + q * mm;
                tensor::cpu_gemm('T', 'N', r, n_mo_full, n_vir, sp.q_pno.data(),
                                 fslice + n_occ_full * n_mo_full,
                                 fit_vir_pno.data() + q * r * n_mo_full, 1.0, 0.0, plan);
                for (std::size_t k = 0; k < n_act; ++k) {
                  std::copy_n(fslice + active_occ[k] * n_mo_full, n_mo_full,
                              fit_occ.data() + (q * n_act + k) * n_mo_full);
                }
              }
              total_work += 2 * m_fit * r * n_mo_full * n_vir;
            } else {
              tensor::cpu_gemm('N', 'N', m_fit, r * n_mo_full, m_fit, fop.k_fit_act.data(),
                               raw_vir_pno.data(), fit_vir_pno.data(), 1.0, 0.0, plan);
              tensor::cpu_gemm('N', 'N', m_fit, n_act * n_mo_full, m_fit, fop.k_fit_act.data(),
                               raw_occ.data(), fit_occ.data(), 1.0, 0.0, plan);
              total_work += 2 * m_fit * m_fit * (r + n_act) * n_mo_full;
            }
          };

      if (f12_cc_active) {
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j = i; j < n_act; ++j) {
            const std::size_t pid = pair_id(i, j);
            const auto& sp = sp_pairs[pid];
            const std::size_t r = sp.r_pno;
            const auto& blk = pair_blocks[pid];
            const auto& fop = fit_ops[pid];
            const std::size_t m_fit = blk.m_aux;
            if (r == 0 || !blk.has_f12_blocks || m_fit == 0) continue;
            const bool diag = (i == j);
            const auto& fj = diag ? blk.fit_i : blk.fit_j;
            const auto& rf12_j = diag ? blk.raw_f12_i : blk.raw_f12_j;
            const auto& rf12_ovr_j = diag ? blk.raw_f12_over_i : blk.raw_f12_over_j;
            const std::vector<double> m_f12_buf =
                (fop.use_global_fit || run_offdiag_fx)
                    ? std::vector<double>{}
                    : gather_aux_submatrix(state.metric_f12, n_aux, fop);
            const std::vector<double> m_ovr_buf =
                fop.use_global_fit
                    ? std::vector<double>{}
                    : gather_aux_submatrix(state.metric_f12_over_coulomb, n_aux, fop);
            const auto& m_f12 = fop.use_global_fit ? state.metric_f12 : m_f12_buf;
            const auto& m_ovr = fop.use_global_fit ? state.metric_f12_over_coulomb : m_ovr_buf;

            if (use_pair_compressed_ri) {
              const auto& proj = pair_proj[pid];
              const std::size_t ro = proj.r_occ();
              const std::size_t rv = proj.r_vir();
              const std::size_t robs = proj.r_obs();
              const std::size_t rri = proj.r_ri();
              const std::vector<double> gem_obs =
                  run_offdiag_fx ? gem_obs_pair[pid]
                                 : build_robust_df_pair_matrix_local(m_fit, rri, robs, 0, robs, 0,
                                                                     blk.fit_i, fj, blk.raw_f12_i,
                                                                     rf12_j, m_f12, total_work);
              const auto fg_obs = build_robust_df_pair_matrix_local(
                  m_fit, rri, robs, 0, robs, 0, blk.fit_i, fj, blk.raw_f12_over_i, rf12_ovr_j,
                  m_ovr, total_work);

              std::vector<double> c_obs_q, lam_obs;
              std::vector<unsigned char> is_ao_obs;
              build_c_obs_q_and_lam(proj, c_obs_q, lam_obs, is_ao_obs);

              // Reuse exact triangle-inequality active occupied list precomputed for raw_coul_rot.
              auto& act_v = vtile_act_occ[pid];
              act_v = vtile_act_occ_pre[pid];
              const std::size_t r_act = act_v.size();

              std::vector<double> raw_vir_pno, fit_vir_pno, raw_occ, fit_occ;
              contract_ao_3c_sub(local_cc_ctx.c_pno_ao[pid], local_cc_ctx.ao_pno[pid], r, c_obs_q,
                                 is_ao_obs, robs, fop, raw_vir_pno);
              // Apply trailing M_obs eigenvalues lam_obs so raw_vir_pno carries exact M_obs.
              for (std::size_t kl = 0; kl < m_fit * r; ++kl) {
                double* row = raw_vir_pno.data() + kl * robs;
                for (std::size_t t = 0; t < robs; ++t) row[t] *= lam_obs[t];
              }
              // Build raw_occ directly by projecting precomputed raw_coul_rot[k] onto (proj.occ,
              // proj.vir) instead of re-contracting AO 3-center integrals!
              std::vector<double> raw_occ_src(m_fit * r_act * n_mo_full, 0.0);
              for (std::size_t ka = 0; ka < r_act; ++ka) {
                const auto& rslice = raw_coul_rot[active_occ[act_v[ka]]];
                for (std::size_t q = 0; q < m_fit; ++q) {
                  const std::size_t aux_idx = fop.use_global_fit ? q : fop.active_aux[q];
                  std::copy_n(rslice.data() + aux_idx * n_ri, n_mo_full,
                              raw_occ_src.data() + (q * r_act + ka) * n_mo_full);
                }
              }
              const auto occ_blk = f12_proj_detail::project_slice_right_block(
                  raw_occ_src.data(), m_fit * r_act, n_mo_full, 0, proj.occ, plan, total_work);
              const auto vir_blk = f12_proj_detail::project_slice_right_block(
                  raw_occ_src.data(), m_fit * r_act, n_mo_full, n_occ_full, proj.vir, plan,
                  total_work);
              raw_occ.assign(m_fit * r_act * robs, 0.0);
              for (std::size_t kl = 0; kl < m_fit * r_act; ++kl) {
                std::copy_n(occ_blk.data() + kl * ro, ro, raw_occ.data() + kl * robs);
                std::copy_n(vir_blk.data() + kl * rv, rv, raw_occ.data() + kl * robs + ro);
              }
              fit_vir_pno.assign(m_fit * r * robs, 0.0);
              fit_occ.assign(m_fit * r_act * robs, 0.0);
              const double* kptr = fop.use_global_fit ? j_corr_inv_v.data() : fop.k_fit_act.data();
              tensor::cpu_gemm('N', 'N', m_fit, r * robs, m_fit, kptr, raw_vir_pno.data(),
                               fit_vir_pno.data(), 1.0, 0.0, plan);
              tensor::cpu_gemm('N', 'N', m_fit, r_act * robs, m_fit, kptr, raw_occ.data(),
                               fit_occ.data(), 1.0, 0.0, plan);
              total_work += 2 * m_fit * m_fit * (r + r_act) * robs;

              // Project fg_obs [robs, robs] via q_pno_sub = Q_vir^T * sp.q_pno [rv, r] and
              // q_act_sub [ro, r_act].
              std::vector<double> q_pno_sub(rv * r, 0.0);
              if (proj.vir.use_global) {
                q_pno_sub = sp.q_pno;
              } else {
                tensor::cpu_gemm('T', 'N', rv, r, n_vir, proj.vir.q_basis.data(), sp.q_pno.data(),
                                 q_pno_sub.data(), 1.0, 0.0, plan);
              }
              std::vector<double> q_act_sub(ro * r_act, 0.0);
              for (std::size_t ka = 0; ka < r_act; ++ka) {
                const auto v_k = f12_proj_detail::proj_basis_row(proj.occ, active_occ[act_v[ka]]);
                for (std::size_t u = 0; u < ro; ++u) q_act_sub[u * r_act + ka] = v_k[u];
              }
              std::vector<double> fg_vv_sub(rv * rv, 0.0), fg_vo_occ(rv * ro, 0.0),
                  fg_ov_occ(ro * rv, 0.0);
              for (std::size_t a = 0; a < rv; ++a) {
                std::copy_n(fg_obs.data() + (ro + a) * robs + ro, rv, fg_vv_sub.data() + a * rv);
                std::copy_n(fg_obs.data() + (ro + a) * robs, ro, fg_vo_occ.data() + a * ro);
              }
              if (!diag) {
                for (std::size_t u = 0; u < ro; ++u) {
                  std::copy_n(fg_obs.data() + u * robs + ro, rv, fg_ov_occ.data() + u * rv);
                }
              }
              std::vector<double> tmp_vr(rv * r, 0.0), fg_vv_pno(r * r, 0.0),
                  fg_vo_sub(rv * r_act, 0.0), fg_vo_pno(r * r_act, 0.0), fg_ov_pno(r_act * r, 0.0);
              tensor::cpu_gemm('N', 'N', rv, r, rv, fg_vv_sub.data(), q_pno_sub.data(),
                               tmp_vr.data(), 1.0, 0.0, plan);
              tensor::cpu_gemm('T', 'N', r, r, rv, q_pno_sub.data(), tmp_vr.data(),
                               fg_vv_pno.data(), 1.0, 0.0, plan);
              tensor::cpu_gemm('N', 'N', rv, r_act, ro, fg_vo_occ.data(), q_act_sub.data(),
                               fg_vo_sub.data(), 1.0, 0.0, plan);
              tensor::cpu_gemm('T', 'N', r, r_act, rv, q_pno_sub.data(), fg_vo_sub.data(),
                               fg_vo_pno.data(), 1.0, 0.0, plan);
              if (!diag) {
                std::vector<double> fg_ov_sub(r_act * rv, 0.0);
                tensor::cpu_gemm('T', 'N', r_act, rv, ro, q_act_sub.data(), fg_ov_occ.data(),
                                 fg_ov_sub.data(), 1.0, 0.0, plan);
                tensor::cpu_gemm('N', 'N', r_act, r, rv, fg_ov_sub.data(), q_pno_sub.data(),
                                 fg_ov_pno.data(), 1.0, 0.0, plan);
              }

              auto run_v_sub = [&](std::size_t nl, std::size_t nr, const std::vector<double>& f_l,
                                   const std::vector<double>& r_r, const std::vector<double>& fg) {
                vtile_aot::cc_f12_v_tile_Inputs vin{};
                vin.fit_left = f_l.data();
                vin.geminal_coulomb = fg.data();
                vin.geminal_obs = gem_obs.data();
                vin.raw_coulomb_right = r_r.data();
                const auto vout = vtile_aot::run_cc_f12_v_tile_cpu(
                    robs, m_fit, nl, nr, vin, vtile_arena.data(), vtile_arena.size(),
                    &detail::dispatch_smooth_gemm);
                total_work += vtile_aot::cc_f12_v_tile_contraction_work(robs, m_fit, nl, nr);
                return std::vector<double>(vout.v, vout.v + nl * nr);
              };
              v_vv_pno[pid] = run_v_sub(r, r, fit_vir_pno, raw_vir_pno, fg_vv_pno);
              const auto v_vo_sub = run_v_sub(r, r_act, fit_vir_pno, raw_occ, fg_vo_pno);
              v_vo_sub_pno[pid] = v_vo_sub;
              v_vo_pno[pid].assign(r * n_act, 0.0);
              for (std::size_t u = 0; u < r; ++u) {
                for (std::size_t ka = 0; ka < r_act; ++ka) {
                  v_vo_pno[pid][u * n_act + act_v[ka]] = v_vo_sub[u * r_act + ka];
                }
              }
              v_ov_pno[pid].assign(n_act * r, 0.0);
              if (diag) {
                v_ov_sub_pno[pid].assign(r_act * r, 0.0);
                for (std::size_t ka = 0; ka < r_act; ++ka) {
                  const std::size_t k = act_v[ka];
                  for (std::size_t u = 0; u < r; ++u) {
                    const double val = v_vo_sub[u * r_act + ka];
                    v_ov_sub_pno[pid][ka * r + u] = val;
                    v_ov_pno[pid][k * r + u] = val;
                  }
                }
              } else {
                const auto v_ov_sub = run_v_sub(r_act, r, fit_occ, raw_vir_pno, fg_ov_pno);
                v_ov_sub_pno[pid] = v_ov_sub;
                for (std::size_t ka = 0; ka < r_act; ++ka) {
                  std::copy_n(v_ov_sub.data() + ka * r, r, v_ov_pno[pid].data() + act_v[ka] * r);
                }
              }
              continue;
            }

            const std::vector<double> gem_obs =
                run_offdiag_fx ? gem_obs_pair[pid]
                               : build_robust_df_pair_matrix_local(
                                     m_fit, n_ri, n_mo_full, 0, n_mo_full, 0, blk.fit_i, fj,
                                     blk.raw_f12_i, rf12_j, m_f12, total_work);
            const auto fg_obs = build_robust_df_pair_matrix_local(
                m_fit, n_ri, n_mo_full, 0, n_mo_full, 0, blk.fit_i, fj, blk.raw_f12_over_i,
                rf12_ovr_j, m_ovr, total_work);

            std::vector<double> raw_vir_pno, fit_vir_pno, raw_occ, fit_occ;
            build_pair_obs_v_slices(pid, raw_vir_pno, fit_vir_pno, raw_occ, fit_occ);

            // Project fg_obs onto (Q_p, Q_p), (Q_p, active_occ), (active_occ, Q_p).
            std::vector<double> fg_vv_raw(vv, 0.0), fg_vo_raw(n_vir * n_act, 0.0),
                fg_ov_raw(n_act * n_vir, 0.0);
            for (std::size_t a = 0; a < n_vir; ++a) {
              std::copy_n(fg_obs.data() + vir_full[a] * n_mo_full + n_occ_full, n_vir,
                          fg_vv_raw.data() + a * n_vir);
              for (std::size_t k = 0; k < n_act; ++k) {
                fg_vo_raw[a * n_act + k] = fg_obs[vir_full[a] * n_mo_full + active_occ[k]];
                if (!diag) {
                  fg_ov_raw[k * n_vir + a] = fg_obs[active_occ[k] * n_mo_full + vir_full[a]];
                }
              }
            }
            std::vector<double> tmp_vr(n_vir * r, 0.0), fg_vv_pno(r * r, 0.0),
                fg_vo_pno(r * n_act, 0.0), fg_ov_pno(n_act * r, 0.0);
            tensor::cpu_gemm('N', 'N', n_vir, r, n_vir, fg_vv_raw.data(), sp.q_pno.data(),
                             tmp_vr.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('T', 'N', r, r, n_vir, sp.q_pno.data(), tmp_vr.data(),
                             fg_vv_pno.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('T', 'N', r, n_act, n_vir, sp.q_pno.data(), fg_vo_raw.data(),
                             fg_vo_pno.data(), 1.0, 0.0, plan);
            if (!diag) {
              tensor::cpu_gemm('N', 'N', n_act, r, n_vir, fg_ov_raw.data(), sp.q_pno.data(),
                               fg_ov_pno.data(), 1.0, 0.0, plan);
            }

            auto run_v = [&](std::size_t nl, std::size_t nr, const std::vector<double>& f_l,
                             const std::vector<double>& r_r, const std::vector<double>& fg) {
              vtile_aot::cc_f12_v_tile_Inputs vin{};
              vin.fit_left = f_l.data();
              vin.geminal_coulomb = fg.data();
              vin.geminal_obs = gem_obs.data();
              vin.raw_coulomb_right = r_r.data();
              const auto vout = vtile_aot::run_cc_f12_v_tile_cpu(
                  n_mo_full, m_fit, nl, nr, vin, vtile_arena.data(), vtile_arena.size(),
                  &detail::dispatch_smooth_gemm);
              total_work += vtile_aot::cc_f12_v_tile_contraction_work(n_mo_full, m_fit, nl, nr);
              return std::vector<double>(vout.v, vout.v + nl * nr);
            };
            v_vv_pno[pid] = run_v(r, r, fit_vir_pno, raw_vir_pno, fg_vv_pno);
            v_vo_pno[pid] = run_v(r, n_act, fit_vir_pno, raw_occ, fg_vo_pno);
            if (diag) {
              v_ov_pno[pid].assign(n_act * r, 0.0);
              for (std::size_t k = 0; k < n_act; ++k) {
                for (std::size_t u = 0; u < r; ++u) {
                  v_ov_pno[pid][k * r + u] = v_vo_pno[pid][u * n_act + k];
                }
              }
            } else {
              v_ov_pno[pid] = run_v(n_act, r, fit_occ, raw_vir_pno, fg_ov_pno);
            }
          }
        }
      }

      const std::size_t w_after_vtile = total_work;
      std::size_t w_sparse_cc_tot = 0;
      std::size_t w_f12_res_tot = 0;
      // 8s-5. Converge O(N) sparse PNO CCSD-F12b amplitudes with DIIS.
      std::vector<std::size_t> t2_offsets(n_pairs, 0);
      std::size_t t2_packed_len = 0;
      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        t2_offsets[pid] = t2_packed_len;
        t2_packed_len += sp_pairs[pid].r_pno * sp_pairs[pid].r_pno;
      }

      auto eval_sparse_f12_residual = [&](const std::vector<double>& t1_in,
                                          std::vector<double>& r1_tot_out,
                                          std::vector<std::vector<double>>& r2_tot_pno_out,
                                          sparse_detail::SparseLocalCcForwardCache* cc_cache_out,
                                          std::vector<std::vector<double>>* f12_sm_save = nullptr,
                                          std::vector<std::vector<double>>* f12_sn_save = nullptr) {
        std::vector<double> f_oo_tmp;
        const std::vector<std::vector<double>> empty_u_pno;
        const std::size_t w_res0 = total_work;
#if GENERATIVEQC_HAS_CUDA
        SparseCudaTelemetry sp_fwd_tel{};
#endif
        sparse_detail::eval_sparse_local_cc_residual(
            ref_cc, local_cc_ctx, orb_half_ao, orb_aux_slot, l_act, c_vir_obs, f_loc, sp_pairs,
            cc_pair_lookup, cc_neighbors, two_hop_neighbors, overlapping_pairs,
            /*use_ao_ring=*/false, empty_u_pno, t1_in, sp_opts, r1_tot_out, r2_tot_pno_out,
            f_oo_tmp, /*stats_out=*/nullptr, total_work, cc_cache_out
#if GENERATIVEQC_HAS_CUDA
            ,
            cuda_ctx != nullptr ? f12::cuda_ops::get_sparse_cuda_context(cuda_ctx) : nullptr,
            cuda_ctx != nullptr ? &sp_fwd_tel : nullptr
#endif
        );
#if GENERATIVEQC_HAS_CUDA
        merge_sparse_cuda_tel(sp_fwd_tel, /*is_reverse=*/false);
#endif
        w_sparse_cc_tot += (total_work - w_res0);
        const std::size_t w_f12r0 = total_work;

        for (std::size_t pid = 0; pid < n_pairs; ++pid) {
          const std::size_t r = sp_pairs[pid].r_pno;
          if (r == 0) continue;
          if (f12_cc_active) {
            for (std::size_t k = 0; k < r * r; ++k) r2_tot_pno_out[pid][k] += c_eff_pno[pid][k];
          }
          if (lo_vir_active || use_pair_screened_lmp2) {
            for (std::size_t k = 0; k < r * r; ++k) {
              r2_tot_pno_out[pid][k] += delta_g_pno[pid][k];
            }
          }
        }

        if (f12_cc_active) {
          if (f12_sm_save != nullptr) f12_sm_save->assign(n_pairs, {});
          if (f12_sn_save != nullptr) f12_sn_save->assign(n_pairs, {});
          std::vector<double> act_sel_m(n_act, 0.0), act_sel_n(n_act, 0.0);
          for (std::size_t i = 0; i < n_act; ++i) {
            if (!use_pair_compressed_ri) {
              std::fill(act_sel_m.begin(), act_sel_m.end(), 0.0);
              act_sel_m[i] = 1.0;
            }
            for (std::size_t j = i; j < n_act; ++j) {
              const std::size_t pid = pair_id(i, j);
              const auto& sp = sp_pairs[pid];
              const std::size_t r = sp.r_pno;
              if (r == 0 || !pair_blocks[pid].has_f12_blocks || pair_blocks[pid].m_aux == 0) {
                continue;
              }
              const std::size_t n_o_loc =
                  use_pair_compressed_ri ? vtile_act_occ[pid].size() : n_act;
              std::vector<double> t1_q(n_o_loc * r, 0.0);
              std::vector<double> sel_m_sub, sel_n_sub;
              const double* p_sel_m = act_sel_m.data();
              const double* p_sel_n = act_sel_n.data();
              const double* p_v_ov = v_ov_pno[pid].data();
              const double* p_v_vo = v_vo_pno[pid].data();
              if (use_pair_compressed_ri) {
                const auto& act_v = vtile_act_occ[pid];
                std::vector<double> t1_sub(n_o_loc * n_vir, 0.0);
                sel_m_sub.assign(n_o_loc, 0.0);
                if (i != j) sel_n_sub.assign(n_o_loc, 0.0);
                for (std::size_t ka = 0; ka < n_o_loc; ++ka) {
                  const std::size_t k = act_v[ka];
                  std::copy_n(t1_in.data() + k * n_vir, n_vir, t1_sub.data() + ka * n_vir);
                  if (k == i) sel_m_sub[ka] = 1.0;
                  if (i != j && k == j) sel_n_sub[ka] = 1.0;
                }
                tensor::cpu_gemm('N', 'N', n_o_loc, r, n_vir, t1_sub.data(), sp.q_pno.data(),
                                 t1_q.data(), 1.0, 0.0, plan);
                total_work += 2 * n_o_loc * r * n_vir;
                p_sel_m = sel_m_sub.data();
                if (i != j) p_sel_n = sel_n_sub.data();
                p_v_ov = v_ov_sub_pno[pid].data();
                p_v_vo = v_vo_sub_pno[pid].data();
              } else {
                tensor::cpu_gemm('N', 'N', n_act, r, n_vir, t1_in.data(), sp.q_pno.data(),
                                 t1_q.data(), 1.0, 0.0, plan);
                total_work += 2 * n_act * r * n_vir;
              }
              std::vector<double> c_zero_rr(r * r, 0.0);
              if (i == j) {
                lf12::pair_local_f12_res_diag_Inputs din{};
                din.fock_coupling_vv = c_zero_rr.data();
                din.p_vir = diag_w_pno_mat[pid].data();
                din.select_m = p_sel_m;
                din.t1 = t1_q.data();
                din.v_ov = p_v_ov;
                din.v_vo = p_v_vo;
                din.v_vv = v_vv_pno[pid].data();
                din.w_pair = &w_pair[pid];
                const auto dout = lf12::run_pair_local_f12_res_diag_cpu(
                    1, 1, 1, 1, n_o_loc, r, din, lf12_arena.data(), lf12_arena.size(),
                    &detail::dispatch_smooth_gemm);
                total_work +=
                    lf12::pair_local_f12_res_diag_contraction_work(1, 1, 1, 1, n_o_loc, r);
                tensor::cpu_gemv('N', n_vir, r, sp.q_pno.data(), dout.singles_m,
                                 r1_tot_out.data() + i * n_vir, 1.0, 1.0, plan);
                for (std::size_t k = 0; k < r * r; ++k) {
                  r2_tot_pno_out[pid][k] += dout.doubles_mn[k];
                }
                if (f12_sm_save != nullptr) {
                  (*f12_sm_save)[pid].assign(dout.singles_m, dout.singles_m + r);
                }
              } else {
                if (!use_pair_compressed_ri) {
                  std::fill(act_sel_n.begin(), act_sel_n.end(), 0.0);
                  act_sel_n[j] = 1.0;
                }
                lf12::pair_local_f12_res_offdiag_Inputs oin{};
                oin.fock_coupling_vv = c_zero_rr.data();
                oin.p_vir = diag_w_pno_mat[pid].data();
                oin.select_m = p_sel_m;
                oin.select_n = p_sel_n;
                oin.t1 = t1_q.data();
                oin.v_ov = p_v_ov;
                oin.v_vo = p_v_vo;
                oin.v_vv = v_vv_pno[pid].data();
                oin.w_pair = &w_pair[pid];
                const auto oout = lf12::run_pair_local_f12_res_offdiag_cpu(
                    1, 1, 1, 1, n_o_loc, r, oin, lf12_arena.data(), lf12_arena.size(),
                    &detail::dispatch_smooth_gemm);
                total_work +=
                    lf12::pair_local_f12_res_offdiag_contraction_work(1, 1, 1, 1, n_o_loc, r);
                tensor::cpu_gemv('N', n_vir, r, sp.q_pno.data(), oout.singles_m,
                                 r1_tot_out.data() + i * n_vir, 1.0, 1.0, plan);
                tensor::cpu_gemv('N', n_vir, r, sp.q_pno.data(), oout.singles_n,
                                 r1_tot_out.data() + j * n_vir, 1.0, 1.0, plan);
                for (std::size_t k = 0; k < r * r; ++k) {
                  r2_tot_pno_out[pid][k] += oout.doubles_mn[k];
                }
                if (f12_sm_save != nullptr) {
                  (*f12_sm_save)[pid].assign(oout.singles_m, oout.singles_m + r);
                }
                if (f12_sn_save != nullptr) {
                  (*f12_sn_save)[pid].assign(oout.singles_n, oout.singles_n + r);
                }
              }
            }
          }
        }
        w_f12_res_tot += (total_work - w_f12r0);
      };

      auto eval_sparse_delta_energy = [&](const std::vector<double>& t1_in, double& e_t1_out,
                                          double& e_t1t1_out, double& e_t2_diff_out) -> double {
        e_t1_out = 0.0;
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            e_t1_out += 2.0 * f_loc[i * n_mo_act + (n_act + a)] * t1_in[i * n_vir + a];
          }
        }
        e_t1t1_out = sparse_detail::eval_sparse_local_cc_t1t1_energy(
            ref_cc, local_cc_ctx, orb_half_ao, orb_aux_slot, c_vir_obs, sp_pairs, t1_in, sp_opts,
            nullptr, nullptr, nullptr, nullptr, nullptr, total_work);
        e_t2_diff_out = 0.0;
        for (std::size_t pid = 0; pid < n_pairs; ++pid) {
          const auto& sp = sp_pairs[pid];
          const std::size_t r = sp.r_pno;
          if (r == 0) continue;
          const double mult = (sp.i == sp.j) ? 1.0 : 2.0;
          const auto& rhs_p = rhs_pno[pid];
          double acc = 0.0;
          for (std::size_t a = 0; a < r; ++a) {
            for (std::size_t b = 0; b < r; ++b) {
              const double dab = sp.t2_pno[a * r + b] - sp.t0_pno[a * r + b];
              const double dba = sp.t2_pno[b * r + a] - sp.t0_pno[b * r + a];
              acc += (2.0 * dab - dba) * rhs_p[a * r + b];
            }
          }
          e_t2_diff_out += mult * acc;
        }
        return e_t1_out + e_t1t1_out + e_t2_diff_out;
      };

      std::vector<double> t1(ov, 0.0);
      const double amp_tol = std::min(options.amplitude_tolerance, 1.0e-11);
      const double eng_tol = std::min(options.energy_tolerance, 1.0e-12);
      std::vector<std::vector<double>> diis_vecs, diis_errs;
      // Reserve full 8-pair DIIS history + residual/step vectors before permitting PNO overlap
      // caching during forward CCSD iterations (#3621 §5).
      const std::size_t fwd_cc_diis_bytes = 20 * (ov + t2_packed_len) * sizeof(double);
      set_sparse_cc_overlap_budget(fwd_cc_diis_bytes);
      double prev_e = std::numeric_limits<double>::quiet_NaN();
      bool converged = false;
      std::vector<double> final_r1_tot;
      std::vector<std::vector<double>> final_r2_tot;

      for (std::size_t iter = 1; iter <= options.max_iterations; ++iter) {
        std::vector<double> r1_tot;
        std::vector<std::vector<double>> r2_tot;
        eval_sparse_f12_residual(t1, r1_tot, r2_tot, nullptr);

        double rsq = 0.0;
        std::vector<double> dt1(ov, 0.0);
        for (std::size_t i = 0; i < n_act; ++i) {
          const double f_ii = f_oo_act[i * n_act + i];
          const std::size_t pid_ii = pair_id(i, i);
          if (!cc_vir_active) {
            for (std::size_t a = 0; a < n_vir; ++a) {
              const double fv = r1_tot[i * n_vir + a];
              rsq += fv * fv;
              dt1[i * n_vir + a] = -fv / std::max(0.05, eps_vir[a] - f_ii);
            }
          } else if (sp_pairs[pid_ii].r_pno == 0) {
            for (std::size_t a = 0; a < n_vir; ++a) {
              const double fv = options.kappa * t1[i * n_vir + a];
              rsq += fv * fv;
              dt1[i * n_vir + a] = -t1[i * n_vir + a];
            }
          } else {
            const auto& sp_ii = sp_pairs[pid_ii];
            const std::size_t r = sp_ii.r_pno;
            std::vector<double> t1_p(r, 0.0), r1_p(r, 0.0), dt1_p(r, 0.0);
            tensor::cpu_gemv('T', n_vir, r, sp_ii.q_pno.data(), t1.data() + i * n_vir, t1_p.data(),
                             1.0, 0.0, plan);
            tensor::cpu_gemv('T', n_vir, r, sp_ii.q_pno.data(), r1_tot.data() + i * n_vir,
                             r1_p.data(), 1.0, 0.0, plan);
            for (std::size_t u = 0; u < r; ++u) {
              const double w = sp_ii.w_pno[u];
              const double fv = (1.0 - w) * options.kappa * t1_p[u] + w * r1_p[u];
              rsq += fv * fv;
              const double wc = std::clamp(w, 0.0, 1.0);
              const double gap = std::max(0.05, sp_ii.eps_pno[u] - f_ii);
              dt1_p[u] = -fv / ((1.0 - wc) * options.kappa + wc * gap);
            }
            std::vector<double> t1_proj(n_vir, 0.0), dt1_proj(n_vir, 0.0);
            tensor::cpu_gemv('N', n_vir, r, sp_ii.q_pno.data(), t1_p.data(), t1_proj.data(), 1.0,
                             0.0, plan);
            tensor::cpu_gemv('N', n_vir, r, sp_ii.q_pno.data(), dt1_p.data(), dt1_proj.data(), 1.0,
                             0.0, plan);
            for (std::size_t a = 0; a < n_vir; ++a) {
              const double orth = t1[i * n_vir + a] - t1_proj[a];
              rsq += (options.kappa * orth) * (options.kappa * orth);
              dt1[i * n_vir + a] = -orth + dt1_proj[a];
            }
          }
        }

        std::vector<double> t2_packed(t2_packed_len, 0.0), dt2_packed(t2_packed_len, 0.0);
        for (std::size_t pid = 0; pid < n_pairs; ++pid) {
          const auto& sp = sp_pairs[pid];
          const std::size_t r = sp.r_pno;
          if (r == 0) continue;
          const double f_ii = f_oo_act[sp.i * n_act + sp.i];
          const double f_jj = f_oo_act[sp.j * n_act + sp.j];
          const std::size_t off = t2_offsets[pid];
          for (std::size_t a = 0; a < r; ++a) {
            for (std::size_t b = 0; b < r; ++b) {
              const std::size_t idx = a * r + b;
              const double w = sp.w_cc_pair * sp.w_pno[a] * sp.w_pno[b];
              const double fv = (1.0 - w) * options.kappa * (sp.t2_pno[idx] - sp.t0_pno[idx]) +
                                w * r2_tot[pid][idx];
              rsq += fv * fv;
              const double wc = std::clamp(w, 0.0, 1.0);
              const double gap = std::max(0.05, sp.eps_pno[a] + sp.eps_pno[b] - f_ii - f_jj);
              const double dt = -fv / ((1.0 - wc) * options.kappa + wc * gap);
              dt2_packed[off + idx] = dt;
              t2_packed[off + idx] = sp.t2_pno[idx] + dt;
            }
          }
        }

        const std::size_t total_dof = std::max<std::size_t>(1, ov + t2_packed_len);
        ccsd_res_norm = std::sqrt(rsq / static_cast<double>(total_dof));
        double e_t1_cur = 0.0, e_t1t1_cur = 0.0, e_t2_cur = 0.0;
        const double curr_e = eval_sparse_delta_energy(t1, e_t1_cur, e_t1t1_cur, e_t2_cur);
        const double de = std::isfinite(prev_e) ? std::abs(curr_e - prev_e) : 1.0;
        prev_e = curr_e;
        ccsd_iters = iter;
        if (ccsd_res_norm < amp_tol && de < eng_tol) {
          converged = true;
          final_r1_tot = std::move(r1_tot);
          final_r2_tot = std::move(r2_tot);
          break;
        }

        for (std::size_t k = 0; k < ov; ++k) t1[k] += dt1[k];
        std::vector<double> svec(ov + t2_packed_len, 0.0), evec(ov + t2_packed_len, 0.0);
        std::copy_n(t1.data(), ov, svec.data());
        std::copy_n(t2_packed.data(), t2_packed_len, svec.data() + ov);
        std::copy_n(dt1.data(), ov, evec.data());
        std::copy_n(dt2_packed.data(), t2_packed_len, evec.data() + ov);
        if (diis_vecs.size() >= 8) {
          diis_vecs.erase(diis_vecs.begin());
          diis_errs.erase(diis_errs.begin());
        }
        diis_vecs.push_back(std::move(svec));
        diis_errs.push_back(std::move(evec));
        if (diis_vecs.size() >= 2) {
          detail::extrapolate_pulay_diis(diis_vecs, diis_errs, t1, t2_packed, ov, t2_packed_len);
        }
        for (std::size_t pid = 0; pid < n_pairs; ++pid) {
          auto& sp = sp_pairs[pid];
          const std::size_t r = sp.r_pno;
          if (r == 0) continue;
          std::copy_n(t2_packed.data() + t2_offsets[pid], r * r, sp.t2_pno.data());
          if (sp.i == sp.j) {
            for (std::size_t a = 0; a < r; ++a) {
              for (std::size_t b = a + 1; b < r; ++b) {
                const double s = 0.5 * (sp.t2_pno[a * r + b] + sp.t2_pno[b * r + a]);
                sp.t2_pno[a * r + b] = s;
                sp.t2_pno[b * r + a] = s;
              }
            }
          }
        }
      }
      if (!converged) {
        throw std::runtime_error(
            "compute_smooth_pair_local_f12_cpu (sparse CC): local CCSD-F12b failed to converge");
      }
      // Release forward DIIS history immediately so it does not overlap force rebuild buffers.
      diis_vecs.clear();
      diis_vecs.shrink_to_fit();
      diis_errs.clear();
      diis_errs.shrink_to_fit();

      // 8s-6. Evaluate matched ΔE_CCSD-F12b = E_t1 + E_t1t1 + E_t2_diff + E_v_s_couple and
      // direct energy gradients wrt (t1, t2_pno, Q_p, w_pno, w_pair, V_pno, rhs_pno).
      double e_t1 = 0.0, e_t1t1 = 0.0, e_t2_diff = 0.0, e_v_s_couple = 0.0;
      std::vector<double> grad_t1(ov, 0.0);
      std::vector<std::vector<double>> grad_t2_pno(n_pairs);
      std::vector<std::vector<double>> bar_v_vv_pno(n_pairs);
      std::vector<std::vector<double>> bar_v_vo_pno(n_pairs);
      std::vector<std::vector<double>> bar_v_ov_pno(n_pairs);
      std::vector<std::vector<double>> bar_rhs_pno(n_pairs);
      std::vector<double> bar_w_pair_cc(n_pairs, 0.0);
      std::vector<std::vector<double>> bar_w_lo_cc(n_pairs, std::vector<double>(vv, 0.0));
      std::vector<std::vector<double>> bar_c_raw_cc(n_pairs, std::vector<double>(vv, 0.0));

      sparse_detail::SparseCcsdAdjointOut pno_adj{};
      sparse_detail::SparseOrbitalDomainCotangents sp_cot{};
      if (do_cc_forces) {
        pno_adj.bar_t1.assign(ov, 0.0);
        pno_adj.bar_t2_pno.resize(n_pairs);
        pno_adj.bar_q_pno.resize(n_pairs);
        pno_adj.bar_w_pno.resize(n_pairs);
        pno_adj.bar_t0_pno.resize(n_pairs);
        pno_adj.bar_w_cc_pair.assign(n_pairs, 0.0);
        for (std::size_t pid = 0; pid < n_pairs; ++pid) {
          const std::size_t r = sp_pairs[pid].r_pno;
          grad_t2_pno[pid].assign(r * r, 0.0);
          pno_adj.bar_t2_pno[pid].assign(r * r, 0.0);
          pno_adj.bar_q_pno[pid].assign(n_vir * r, 0.0);
          pno_adj.bar_w_pno[pid].assign(r, 0.0);
          pno_adj.bar_t0_pno[pid].assign(r * r, 0.0);
          bar_rhs_pno[pid].assign(r * r, 0.0);
          if (f12_cc_active && r > 0) {
            bar_v_vv_pno[pid].assign(r * r, 0.0);
            bar_v_vo_pno[pid].assign(r * n_act, 0.0);
            bar_v_ov_pno[pid].assign(n_act * r, 0.0);
          }
        }
        sp_cot.bar_f_loc.assign(n_mo_act * n_mo_act, 0.0);
        sp_cot.bar_eps_vir.assign(n_vir, 0.0);
        sp_cot.bar_l_occ.assign(n_obs_ao * n_act, 0.0);
        sp_cot.bar_c_vir.assign(n_obs_ao * n_vir, 0.0);
        sp_cot.bar_u_v.assign(n_obs_ao * n_vir, 0.0);
        sp_cot.bar_w_pao_i.assign(n_act * n_obs_ao, 0.0);
        sp_cot.bar_w_fit_atom.assign(n_act * n_atoms, 0.0);
        sp_cot.bar_w_pair.assign(n_pairs, 0.0);
        sp_cot.bar_d_atom_extra.assign(n_act * n_atoms, 0.0);
        sp_cot.bar_j_ao_extra.assign(n_aux * n_aux, 0.0);
        sp_cot.bar_3c_ao_extra.assign(n_obs_ao * n_obs_ao * n_aux, 0.0);
      }

      for (std::size_t i = 0; i < n_act; ++i) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double fia = f_loc[i * n_mo_act + (n_act + a)];
          e_t1 += 2.0 * fia * t1[i * n_vir + a];
          if (do_cc_forces) {
            grad_t1[i * n_vir + a] += 2.0 * fia;
            sp_cot.bar_f_loc[i * n_mo_act + (n_act + a)] += 2.0 * t1[i * n_vir + a];
          }
        }
      }
      e_t1t1 = sparse_detail::eval_sparse_local_cc_t1t1_energy(
          ref_cc, local_cc_ctx, orb_half_ao, orb_aux_slot, c_vir_obs, sp_pairs, t1, sp_opts,
          do_cc_forces ? &grad_t1 : nullptr, do_cc_forces ? &pno_adj : nullptr,
          do_cc_forces ? &sp_cot : nullptr, &aux_atoms_int, &w_fit_atom, total_work);

      for (std::size_t pid = 0; pid < n_pairs; ++pid) {
        const auto& sp = sp_pairs[pid];
        const std::size_t r = sp.r_pno;
        if (r == 0) continue;
        const double mult = (sp.i == sp.j) ? 1.0 : 2.0;
        const auto& rhs_p = rhs_pno[pid];
        double acc = 0.0;
        for (std::size_t a = 0; a < r; ++a) {
          for (std::size_t b = 0; b < r; ++b) {
            const double dab = sp.t2_pno[a * r + b] - sp.t0_pno[a * r + b];
            const double dba = sp.t2_pno[b * r + a] - sp.t0_pno[b * r + a];
            acc += (2.0 * dab - dba) * rhs_p[a * r + b];
            if (do_cc_forces) {
              const double gt = mult * (2.0 * rhs_p[a * r + b] - rhs_p[b * r + a]);
              grad_t2_pno[pid][a * r + b] += gt;
              pno_adj.bar_t0_pno[pid][a * r + b] -= gt;
              bar_rhs_pno[pid][a * r + b] += mult * (2.0 * dab - dba);
            }
          }
        }
        e_t2_diff += mult * acc;
      }

      if (f12_cc_active) {
        const std::array<double, 1> bar_bc_1{0.5};
        const std::array<double, 4> bar_bc_2{0.0, 1.25, -0.25, 0.0};
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j = i; j < n_act; ++j) {
            const std::size_t pid = pair_id(i, j);
            const auto& sp = sp_pairs[pid];
            const std::size_t r = sp.r_pno;
            if (r == 0 || !pair_blocks[pid].has_f12_blocks || pair_blocks[pid].m_aux == 0) continue;
            if (i == j) {
              std::vector<double> t1_1(r, 0.0), v_ov_1(r, 0.0), v_vo_1(r, 0.0);
              tensor::cpu_gemv('T', n_vir, r, sp.q_pno.data(), t1.data() + i * n_vir, t1_1.data(),
                               1.0, 0.0, plan);
              for (std::size_t u = 0; u < r; ++u) {
                v_ov_1[u] = v_ov_pno[pid][i * r + u];
                v_vo_1[u] = v_vo_pno[pid][u * n_act + i];
              }
              lf12::pair_local_f12b_back_coupling_Inputs bcin{};
              bcin.p_vir = diag_w_pno_mat[pid].data();
              bcin.t1 = t1_1.data();
              bcin.t2 = sp.t2_pno.data();
              bcin.v_ov = v_ov_1.data();
              bcin.v_vo = v_vo_1.data();
              bcin.v_vv = v_vv_pno[pid].data();
              bcin.w_pair = &w_pair[pid];
              const auto bcout = lf12::run_pair_local_f12b_back_coupling_cpu(
                  1, 1, 1, 1, 1, r, bcin, lf12_arena.data(), lf12_arena.size(),
                  &detail::dispatch_smooth_gemm);
              total_work += lf12::pair_local_f12b_back_coupling_contraction_work(1, 1, 1, 1, 1, r);
              e_v_s_couple += 0.5 * bcout.back_coupling[0];

              if (do_cc_forces) {
                lf12::pair_local_f12b_back_coupling_vjp_Inputs bvin{};
                bvin.bar_back_coupling = bar_bc_1.data();
                bvin.p_vir = bcin.p_vir;
                bvin.t1 = bcin.t1;
                bvin.t2 = bcin.t2;
                bvin.v_ov = bcin.v_ov;
                bvin.v_vo = bcin.v_vo;
                bvin.v_vv = bcin.v_vv;
                bvin.w_pair = bcin.w_pair;
                const auto bvout = lf12::run_pair_local_f12b_back_coupling_vjp_cpu(
                    1, 1, 1, 1, 1, r, bvin, lf12_arena.data(), lf12_arena.size(),
                    &detail::dispatch_smooth_gemm);
                total_work +=
                    lf12::pair_local_f12b_back_coupling_vjp_contraction_work(1, 1, 1, 1, 1, r);
                bar_w_pair_cc[pid] += bvout.bar_w_pair[0];
                for (std::size_t u = 0; u < r; ++u) {
                  pno_adj.bar_w_pno[pid][u] += bvout.bar_p_vir[u * r + u];
                  bar_v_ov_pno[pid][i * r + u] += bvout.bar_v_ov[u];
                  bar_v_vo_pno[pid][u * n_act + i] += bvout.bar_v_vo[u];
                }
                for (std::size_t k = 0; k < r * r; ++k) bar_v_vv_pno[pid][k] += bvout.bar_v_vv[k];
                for (std::size_t a = 0; a < r; ++a) {
                  for (std::size_t b = 0; b < r; ++b) {
                    grad_t2_pno[pid][a * r + b] +=
                        0.5 * (bvout.bar_t2[a * r + b] + bvout.bar_t2[b * r + a]);
                  }
                }
                tensor::cpu_gemv('N', n_vir, r, sp.q_pno.data(), bvout.bar_t1,
                                 grad_t1.data() + i * n_vir, 1.0, 1.0, plan);
                for (std::size_t a = 0; a < n_vir; ++a) {
                  const double ta = t1[i * n_vir + a];
                  for (std::size_t u = 0; u < r; ++u) {
                    pno_adj.bar_q_pno[pid][a * r + u] += ta * bvout.bar_t1[u];
                  }
                }
              }
            } else {
              const std::array<std::size_t, 2> loc{i, j};
              std::vector<double> t1_2(2 * r, 0.0), t2_2(4 * r * r, 0.0);
              std::vector<double> v_ov_2(2 * r, 0.0), v_vo_2(2 * r, 0.0);
              for (std::size_t p = 0; p < 2; ++p) {
                tensor::cpu_gemv('T', n_vir, r, sp.q_pno.data(), t1.data() + loc[p] * n_vir,
                                 t1_2.data() + p * r, 1.0, 0.0, plan);
                for (std::size_t u = 0; u < r; ++u) {
                  v_ov_2[p * r + u] = v_ov_pno[pid][loc[p] * r + u];
                  v_vo_2[u * 2 + p] = v_vo_pno[pid][u * n_act + loc[p]];
                }
              }
              std::copy_n(sp.t2_pno.data(), r * r, t2_2.data() + 1 * r * r);
              for (std::size_t a = 0; a < r; ++a) {
                for (std::size_t b = 0; b < r; ++b) {
                  t2_2[2 * r * r + a * r + b] = sp.t2_pno[b * r + a];
                }
              }
              lf12::pair_local_f12b_back_coupling_Inputs obcin{};
              obcin.p_vir = diag_w_pno_mat[pid].data();
              obcin.t1 = t1_2.data();
              obcin.t2 = t2_2.data();
              obcin.v_ov = v_ov_2.data();
              obcin.v_vo = v_vo_2.data();
              obcin.v_vv = v_vv_pno[pid].data();
              obcin.w_pair = &w_pair[pid];
              const auto obcout = lf12::run_pair_local_f12b_back_coupling_cpu(
                  1, 1, 1, 1, 2, r, obcin, lf12_arena.data(), lf12_arena.size(),
                  &detail::dispatch_smooth_gemm);
              total_work += lf12::pair_local_f12b_back_coupling_contraction_work(1, 1, 1, 1, 2, r);
              e_v_s_couple += 1.25 * obcout.back_coupling[1] - 0.25 * obcout.back_coupling[2];

              if (do_cc_forces) {
                lf12::pair_local_f12b_back_coupling_vjp_Inputs bvin{};
                bvin.bar_back_coupling = bar_bc_2.data();
                bvin.p_vir = obcin.p_vir;
                bvin.t1 = obcin.t1;
                bvin.t2 = obcin.t2;
                bvin.v_ov = obcin.v_ov;
                bvin.v_vo = obcin.v_vo;
                bvin.v_vv = obcin.v_vv;
                bvin.w_pair = obcin.w_pair;
                const auto bvout = lf12::run_pair_local_f12b_back_coupling_vjp_cpu(
                    1, 1, 1, 1, 2, r, bvin, lf12_arena.data(), lf12_arena.size(),
                    &detail::dispatch_smooth_gemm);
                total_work +=
                    lf12::pair_local_f12b_back_coupling_vjp_contraction_work(1, 1, 1, 1, 2, r);
                bar_w_pair_cc[pid] += bvout.bar_w_pair[0];
                for (std::size_t u = 0; u < r; ++u) {
                  pno_adj.bar_w_pno[pid][u] += bvout.bar_p_vir[u * r + u];
                }
                for (std::size_t k = 0; k < r * r; ++k) bar_v_vv_pno[pid][k] += bvout.bar_v_vv[k];
                for (std::size_t p = 0; p < 2; ++p) {
                  tensor::cpu_gemv('N', n_vir, r, sp.q_pno.data(), bvout.bar_t1 + p * r,
                                   grad_t1.data() + loc[p] * n_vir, 1.0, 1.0, plan);
                  for (std::size_t a = 0; a < n_vir; ++a) {
                    const double ta = t1[loc[p] * n_vir + a];
                    for (std::size_t u = 0; u < r; ++u) {
                      pno_adj.bar_q_pno[pid][a * r + u] += ta * bvout.bar_t1[p * r + u];
                    }
                  }
                  for (std::size_t u = 0; u < r; ++u) {
                    bar_v_ov_pno[pid][loc[p] * r + u] += bvout.bar_v_ov[p * r + u];
                    bar_v_vo_pno[pid][u * n_act + loc[p]] += bvout.bar_v_vo[u * 2 + p];
                  }
                }
                for (std::size_t a = 0; a < r; ++a) {
                  for (std::size_t b = 0; b < r; ++b) {
                    grad_t2_pno[pid][a * r + b] +=
                        bvout.bar_t2[1 * r * r + a * r + b] + bvout.bar_t2[2 * r * r + b * r + a];
                  }
                }
              }
            }
          }
        }
      }

      delta_ccsd_f12b_energy = e_t1 + e_t1t1 + e_t2_diff + e_v_s_couple;
      timing.ccsd_f12_sec += elapsed_sec(t_cc0, Clock::now());
      (void)w_after_dom;
      (void)w_after_pairf12;
      (void)w_after_fx;
      (void)w_after_lmp2;
      (void)w_cc_start;
      (void)w_after_cc_ctx;
      (void)w_after_vtile;
      (void)w_sparse_cc_tot;
      (void)w_f12_res_tot;
      (void)t_pairf12_sec;
      (void)t_fx_sec;
      (void)t_lmp2_sec;

      // 8s-7. O(N) Sparse PNO CCSD-F12b Lambda solver & exact reverse-mode pullback!
      local_cc_ctx.clear_pno_overlap_cache();
      if (!do_cc_forces) {
#if GENERATIVEQC_HAS_CUDA
        if (cuda_ctx != nullptr) f12::cuda_ops::release_sparse_cuda_context(cuda_ctx);
#endif
      }
      if (do_cc_forces) {
        const auto t_rcc0 = Clock::now();
        sparse_detail::SparseLocalCcForwardCache local_cc_cache{};
        std::vector<std::vector<double>> f12_sm_final, f12_sn_final;
        {
          // Charge converged-rebuild force cotangents and residual caches against remaining host
          // headroom before allowing PNO overlap caching during the converged rebuild (#3621 §5).
          std::size_t rebuild_extra_bytes =
              (n_obs_ao * n_obs_ao * n_aux + n_aux * n_aux + n_mo_act * n_mo_act +
               n_obs_ao * n_act + n_act * n_atoms + 2 * ov + 2 * t2_packed_len) *
              sizeof(double);
          set_sparse_cc_overlap_budget(rebuild_extra_bytes);
          std::vector<double> r1_chk;
          std::vector<std::vector<double>> r2_chk;
          eval_sparse_f12_residual(t1, r1_chk, r2_chk, &local_cc_cache, &f12_sm_final,
                                   &f12_sn_final);
          local_cc_ctx.clear_pno_overlap_cache();
          final_r1_tot = std::move(r1_chk);
          final_r2_tot = std::move(r2_chk);
        }

        sparse_detail::SparseReverseState sp_rev{};
        sp_rev.ref = &ref_cc;
        sp_rev.n_frz = 0;
        sp_rev.n_occ = n_act;
        sp_rev.n_vir = n_vir;
        sp_rev.n_mo = n_mo_act;
        sp_rev.n_mo_full = n_mo_act;
        sp_rev.nbf = n_obs_ao;
        sp_rev.naux = n_aux;
        sp_rev.n_atoms = n_atoms;
        sp_rev.l_occ = &l_act;
        sp_rev.c_vir = &c_vir_obs;
        sp_rev.eps_vir = &eps_vir;
        sp_rev.f_loc = &f_loc;
        sp_rev.aux_atoms = &aux_atoms_int;
        sp_rev.w_fit_atom = &w_fit_atom;
        sp_rev.retained_sub = &retained_sub;
        sp_rev.pairs = &sp_pairs;
        sp_rev.pair_lookup = &cc_pair_lookup;
        sp_rev.cc_pair_lookup = &cc_pair_lookup;
        sp_rev.cc_neighbors = &cc_neighbors;
        sp_rev.two_hop_neighbors = &two_hop_neighbors;
        sp_rev.overlapping_pairs = &overlapping_pairs;
        sp_rev.need_global_b_mo = false;
        sp_rev.use_ao_ring = false;
        sp_rev.use_cc_lfit = true;
        sp_rev.t1 = &t1;
        sp_rev.local_3c_orb_half_ao = &orb_half_ao;
        sp_rev.local_3c_orb_aux_slot = &orb_aux_slot;
        sp_rev.local_cc_ctx = &local_cc_ctx;
#if GENERATIVEQC_HAS_CUDA
        sp_rev.cuda_ctx =
            cuda_ctx != nullptr ? f12::cuda_ops::get_sparse_cuda_context(cuda_ctx) : nullptr;
#endif

        auto apply_res_weights =
            [&](const std::vector<double>& l1, const std::vector<std::vector<double>>& l2,
                std::vector<double>& br1, std::vector<std::vector<double>>& br2,
                std::vector<double>& diag_t1, std::vector<std::vector<double>>& diag_t2) {
              br1.assign(ov, 0.0);
              diag_t1.assign(ov, 0.0);
              for (std::size_t i = 0; i < n_act; ++i) {
                const std::size_t pid_ii = pair_id(i, i);
                if (!cc_vir_active) {
                  std::copy_n(l1.data() + i * n_vir, n_vir, br1.data() + i * n_vir);
                } else if (sp_pairs[pid_ii].r_pno == 0) {
                  for (std::size_t a = 0; a < n_vir; ++a) {
                    diag_t1[i * n_vir + a] = options.kappa * l1[i * n_vir + a];
                  }
                } else {
                  const auto& sp_ii = sp_pairs[pid_ii];
                  const std::size_t r = sp_ii.r_pno;
                  std::vector<double> l_p(r, 0.0), wl_p(r, 0.0), kl_p(r, 0.0);
                  tensor::cpu_gemv('T', n_vir, r, sp_ii.q_pno.data(), l1.data() + i * n_vir,
                                   l_p.data(), 1.0, 0.0, plan);
                  for (std::size_t u = 0; u < r; ++u) {
                    const double w = sp_ii.w_pno[u];
                    wl_p[u] = w * l_p[u];
                    kl_p[u] = (1.0 - w) * options.kappa * l_p[u];
                  }
                  std::vector<double> l_proj(n_vir, 0.0), wl_v(n_vir, 0.0), kl_v(n_vir, 0.0);
                  tensor::cpu_gemv('N', n_vir, r, sp_ii.q_pno.data(), l_p.data(), l_proj.data(),
                                   1.0, 0.0, plan);
                  tensor::cpu_gemv('N', n_vir, r, sp_ii.q_pno.data(), wl_p.data(), wl_v.data(), 1.0,
                                   0.0, plan);
                  tensor::cpu_gemv('N', n_vir, r, sp_ii.q_pno.data(), kl_p.data(), kl_v.data(), 1.0,
                                   0.0, plan);
                  for (std::size_t a = 0; a < n_vir; ++a) {
                    br1[i * n_vir + a] = wl_v[a];
                    diag_t1[i * n_vir + a] =
                        kl_v[a] + options.kappa * (l1[i * n_vir + a] - l_proj[a]);
                  }
                }
              }
              br2.resize(n_pairs);
              diag_t2.resize(n_pairs);
              for (std::size_t pid = 0; pid < n_pairs; ++pid) {
                const auto& sp = sp_pairs[pid];
                const std::size_t r = sp.r_pno;
                br2[pid].assign(r * r, 0.0);
                diag_t2[pid].assign(r * r, 0.0);
                for (std::size_t a = 0; a < r; ++a) {
                  for (std::size_t b = 0; b < r; ++b) {
                    const std::size_t idx = a * r + b;
                    const double w = sp.w_cc_pair * sp.w_pno[a] * sp.w_pno[b];
                    br2[pid][idx] = w * l2[pid][idx];
                    diag_t2[pid][idx] = (1.0 - w) * options.kappa * l2[pid][idx];
                  }
                }
              }
            };

        auto eval_f12_res_vjp = [&](const std::vector<double>& br1,
                                    const std::vector<std::vector<double>>& br2,
                                    std::vector<double>& bar_t1_io, bool need_int) {
          if (!f12_cc_active) return;
          std::vector<double> act_sel_m(n_act, 0.0), act_sel_n(n_act, 0.0);
          for (std::size_t i = 0; i < n_act; ++i) {
            if (!use_pair_compressed_ri) {
              std::fill(act_sel_m.begin(), act_sel_m.end(), 0.0);
              act_sel_m[i] = 1.0;
            }
            for (std::size_t j = i; j < n_act; ++j) {
              const std::size_t pid = pair_id(i, j);
              const auto& sp = sp_pairs[pid];
              const std::size_t r = sp.r_pno;
              if (r == 0 || !pair_blocks[pid].has_f12_blocks || pair_blocks[pid].m_aux == 0) {
                continue;
              }
              const std::size_t n_o_loc =
                  use_pair_compressed_ri ? vtile_act_occ[pid].size() : n_act;
              std::vector<double> t1_q(n_o_loc * r, 0.0);
              std::vector<double> t1_sub, sel_m_sub, sel_n_sub;
              const double* p_sel_m = act_sel_m.data();
              const double* p_sel_n = act_sel_n.data();
              const double* p_v_ov = v_ov_pno[pid].data();
              const double* p_v_vo = v_vo_pno[pid].data();
              if (use_pair_compressed_ri) {
                const auto& act_v = vtile_act_occ[pid];
                t1_sub.assign(n_o_loc * n_vir, 0.0);
                sel_m_sub.assign(n_o_loc, 0.0);
                if (i != j) sel_n_sub.assign(n_o_loc, 0.0);
                for (std::size_t ka = 0; ka < n_o_loc; ++ka) {
                  const std::size_t k = act_v[ka];
                  std::copy_n(t1.data() + k * n_vir, n_vir, t1_sub.data() + ka * n_vir);
                  if (k == i) sel_m_sub[ka] = 1.0;
                  if (i != j && k == j) sel_n_sub[ka] = 1.0;
                }
                tensor::cpu_gemm('N', 'N', n_o_loc, r, n_vir, t1_sub.data(), sp.q_pno.data(),
                                 t1_q.data(), 1.0, 0.0, plan);
                p_sel_m = sel_m_sub.data();
                if (i != j) p_sel_n = sel_n_sub.data();
                p_v_ov = v_ov_sub_pno[pid].data();
                p_v_vo = v_vo_sub_pno[pid].data();
              } else {
                tensor::cpu_gemm('N', 'N', n_act, r, n_vir, t1.data(), sp.q_pno.data(), t1_q.data(),
                                 1.0, 0.0, plan);
              }
              std::vector<double> c_zero_rr(r * r, 0.0);
              std::vector<double> bar_sm(r, 0.0);
              tensor::cpu_gemv('T', n_vir, r, sp.q_pno.data(), br1.data() + i * n_vir,
                               bar_sm.data(), 1.0, 0.0, plan);
              auto scatter_bar_t1_and_v = [&](const double* bt1_q, const double* bv_vo,
                                              const double* bv_ov) {
                if (use_pair_compressed_ri) {
                  const auto& act_v = vtile_act_occ[pid];
                  std::vector<double> bt1_sub(n_o_loc * n_vir, 0.0);
                  tensor::cpu_gemm('N', 'T', n_o_loc, n_vir, r, bt1_q, sp.q_pno.data(),
                                   bt1_sub.data(), 1.0, 0.0, plan);
                  for (std::size_t ka = 0; ka < n_o_loc; ++ka) {
                    double* dst = bar_t1_io.data() + act_v[ka] * n_vir;
                    const double* src = bt1_sub.data() + ka * n_vir;
                    for (std::size_t a = 0; a < n_vir; ++a) dst[a] += src[a];
                  }
                  if (need_int) {
                    for (std::size_t u = 0; u < r; ++u) {
                      for (std::size_t ka = 0; ka < n_o_loc; ++ka) {
                        bar_v_vo_pno[pid][u * n_act + act_v[ka]] += bv_vo[u * n_o_loc + ka];
                        bar_v_ov_pno[pid][act_v[ka] * r + u] += bv_ov[ka * r + u];
                      }
                    }
                    tensor::cpu_gemm('T', 'N', n_vir, r, n_o_loc, t1_sub.data(), bt1_q,
                                     pno_adj.bar_q_pno[pid].data(), 1.0, 1.0, plan);
                  }
                } else {
                  tensor::cpu_gemm('N', 'T', n_act, n_vir, r, bt1_q, sp.q_pno.data(),
                                   bar_t1_io.data(), 1.0, 1.0, plan);
                  if (need_int) {
                    for (std::size_t k = 0; k < r * n_act; ++k) bar_v_vo_pno[pid][k] += bv_vo[k];
                    for (std::size_t k = 0; k < n_act * r; ++k) bar_v_ov_pno[pid][k] += bv_ov[k];
                    tensor::cpu_gemm('T', 'N', n_vir, r, n_act, t1.data(), bt1_q,
                                     pno_adj.bar_q_pno[pid].data(), 1.0, 1.0, plan);
                  }
                }
              };
              if (i == j) {
                lf12::pair_local_f12_res_diag_vjp_Inputs dvin{};
                dvin.bar_doubles_mn = br2[pid].data();
                dvin.bar_singles_m = bar_sm.data();
                dvin.fock_coupling_vv = c_zero_rr.data();
                dvin.p_vir = diag_w_pno_mat[pid].data();
                dvin.select_m = p_sel_m;
                dvin.t1 = t1_q.data();
                dvin.v_ov = p_v_ov;
                dvin.v_vo = p_v_vo;
                dvin.v_vv = v_vv_pno[pid].data();
                dvin.w_pair = &w_pair[pid];
                const auto dvout = lf12::run_pair_local_f12_res_diag_vjp_cpu(
                    1, 1, 1, 1, n_o_loc, r, dvin, lf12_arena.data(), lf12_arena.size(),
                    &detail::dispatch_smooth_gemm);
                total_work +=
                    lf12::pair_local_f12_res_diag_vjp_contraction_work(1, 1, 1, 1, n_o_loc, r);
                scatter_bar_t1_and_v(dvout.bar_t1, dvout.bar_v_vo, dvout.bar_v_ov);
                if (need_int) {
                  bar_w_pair_cc[pid] += dvout.bar_w_pair[0];
                  for (std::size_t u = 0; u < r; ++u) {
                    pno_adj.bar_w_pno[pid][u] += dvout.bar_p_vir[u * r + u];
                  }
                  for (std::size_t k = 0; k < r * r; ++k) bar_v_vv_pno[pid][k] += dvout.bar_v_vv[k];
                  for (std::size_t a = 0; a < n_vir; ++a) {
                    const double brv = br1[i * n_vir + a];
                    for (std::size_t u = 0; u < r; ++u) {
                      pno_adj.bar_q_pno[pid][a * r + u] += brv * f12_sm_final[pid][u];
                    }
                  }
                }
              } else {
                if (!use_pair_compressed_ri) {
                  std::fill(act_sel_n.begin(), act_sel_n.end(), 0.0);
                  act_sel_n[j] = 1.0;
                }
                std::vector<double> bar_sn(r, 0.0);
                tensor::cpu_gemv('T', n_vir, r, sp.q_pno.data(), br1.data() + j * n_vir,
                                 bar_sn.data(), 1.0, 0.0, plan);
                lf12::pair_local_f12_res_offdiag_vjp_Inputs ovin{};
                ovin.bar_doubles_mn = br2[pid].data();
                ovin.bar_singles_m = bar_sm.data();
                ovin.bar_singles_n = bar_sn.data();
                ovin.fock_coupling_vv = c_zero_rr.data();
                ovin.p_vir = diag_w_pno_mat[pid].data();
                ovin.select_m = p_sel_m;
                ovin.select_n = p_sel_n;
                ovin.t1 = t1_q.data();
                ovin.v_ov = p_v_ov;
                ovin.v_vo = p_v_vo;
                ovin.v_vv = v_vv_pno[pid].data();
                ovin.w_pair = &w_pair[pid];
                const auto ovout = lf12::run_pair_local_f12_res_offdiag_vjp_cpu(
                    1, 1, 1, 1, n_o_loc, r, ovin, lf12_arena.data(), lf12_arena.size(),
                    &detail::dispatch_smooth_gemm);
                total_work +=
                    lf12::pair_local_f12_res_offdiag_vjp_contraction_work(1, 1, 1, 1, n_o_loc, r);
                scatter_bar_t1_and_v(ovout.bar_t1, ovout.bar_v_vo, ovout.bar_v_ov);
                if (need_int) {
                  bar_w_pair_cc[pid] += ovout.bar_w_pair[0];
                  for (std::size_t u = 0; u < r; ++u) {
                    pno_adj.bar_w_pno[pid][u] += ovout.bar_p_vir[u * r + u];
                  }
                  for (std::size_t k = 0; k < r * r; ++k) bar_v_vv_pno[pid][k] += ovout.bar_v_vv[k];
                  for (std::size_t a = 0; a < n_vir; ++a) {
                    const double brm = br1[i * n_vir + a];
                    const double brn = br1[j * n_vir + a];
                    for (std::size_t u = 0; u < r; ++u) {
                      pno_adj.bar_q_pno[pid][a * r + u] +=
                          brm * f12_sm_final[pid][u] + brn * f12_sn_final[pid][u];
                    }
                  }
                }
              }
            }
          }
        };

        const std::size_t w_lam0 = total_work;
        const auto t_lam0 = Clock::now();
        // Converge sparse Lambda (lam1, lam2_pno) with Pulay DIIS.
        std::vector<double> lam1(ov, 0.0);
        std::vector<std::vector<double>> lam2(n_pairs);
        for (std::size_t pid = 0; pid < n_pairs; ++pid) {
          lam2[pid].assign(sp_pairs[pid].r_pno * sp_pairs[pid].r_pno, 0.0);
        }
        std::vector<std::vector<double>> ldiis_vecs, ldiis_errs;
        bool lam_conv = false;
        const double lam_tol = std::min(options.amplitude_tolerance, 1.0e-11);
        for (std::size_t iter = 1; iter <= options.max_iterations; ++iter) {
          std::vector<double> br1, diag_t1, bar_t1;
          std::vector<std::vector<double>> br2, diag_t2, bar_t2;
          apply_res_weights(lam1, lam2, br1, br2, diag_t1, diag_t2);
#if GENERATIVEQC_HAS_CUDA
          SparseCudaTelemetry sp_rev_tel{};
#endif
          sparse_detail::eval_sparse_local_cc_residual_vjp(
              sp_rev, sp_opts, local_cc_cache, br1, br2, /*need_integral_vjp=*/false, bar_t1,
              bar_t2, nullptr, nullptr, total_work
#if GENERATIVEQC_HAS_CUDA
              ,
              cuda_ctx != nullptr ? &sp_rev_tel : nullptr
#endif
          );
#if GENERATIVEQC_HAS_CUDA
          merge_sparse_cuda_tel(sp_rev_tel, /*is_reverse=*/true);
#endif
          eval_f12_res_vjp(br1, br2, bar_t1, /*need_int=*/false);

          double rsq = 0.0;
          std::vector<double> dlam1(ov, 0.0), lam1_next(ov, 0.0);
          for (std::size_t i = 0; i < n_act; ++i) {
            const double f_ii = f_oo_act[i * n_act + i];
            const std::size_t pid_ii = pair_id(i, i);
            std::vector<double> res_i(n_vir, 0.0);
            for (std::size_t a = 0; a < n_vir; ++a) {
              res_i[a] = grad_t1[i * n_vir + a] + diag_t1[i * n_vir + a] + bar_t1[i * n_vir + a];
              rsq += res_i[a] * res_i[a];
            }
            if (!cc_vir_active) {
              for (std::size_t a = 0; a < n_vir; ++a) {
                dlam1[i * n_vir + a] = -res_i[a] / std::max(0.05, eps_vir[a] - f_ii);
                lam1_next[i * n_vir + a] = lam1[i * n_vir + a] + dlam1[i * n_vir + a];
              }
            } else if (sp_pairs[pid_ii].r_pno == 0) {
              for (std::size_t a = 0; a < n_vir; ++a) {
                dlam1[i * n_vir + a] = -res_i[a] / options.kappa;
                lam1_next[i * n_vir + a] = lam1[i * n_vir + a] + dlam1[i * n_vir + a];
              }
            } else {
              const auto& sp_ii = sp_pairs[pid_ii];
              const std::size_t r = sp_ii.r_pno;
              std::vector<double> rp(r, 0.0), dp(r, 0.0), r_proj(n_vir, 0.0), d_proj(n_vir, 0.0);
              tensor::cpu_gemv('T', n_vir, r, sp_ii.q_pno.data(), res_i.data(), rp.data(), 1.0, 0.0,
                               plan);
              for (std::size_t u = 0; u < r; ++u) {
                const double wc = std::clamp(sp_ii.w_pno[u], 0.0, 1.0);
                const double gap = std::max(0.05, sp_ii.eps_pno[u] - f_ii);
                dp[u] = -rp[u] / ((1.0 - wc) * options.kappa + wc * gap);
              }
              tensor::cpu_gemv('N', n_vir, r, sp_ii.q_pno.data(), rp.data(), r_proj.data(), 1.0,
                               0.0, plan);
              tensor::cpu_gemv('N', n_vir, r, sp_ii.q_pno.data(), dp.data(), d_proj.data(), 1.0,
                               0.0, plan);
              for (std::size_t a = 0; a < n_vir; ++a) {
                dlam1[i * n_vir + a] = d_proj[a] - (res_i[a] - r_proj[a]) / options.kappa;
                lam1_next[i * n_vir + a] = lam1[i * n_vir + a] + dlam1[i * n_vir + a];
              }
            }
          }

          std::vector<double> lam2_packed(t2_packed_len, 0.0), dlam2_packed(t2_packed_len, 0.0);
          for (std::size_t pid = 0; pid < n_pairs; ++pid) {
            const auto& sp = sp_pairs[pid];
            const std::size_t r = sp.r_pno;
            if (r == 0) continue;
            const double f_ii = f_oo_act[sp.i * n_act + sp.i];
            const double f_jj = f_oo_act[sp.j * n_act + sp.j];
            const std::size_t off = t2_offsets[pid];
            std::vector<double> res_p(r * r, 0.0);
            for (std::size_t idx = 0; idx < r * r; ++idx) {
              res_p[idx] = grad_t2_pno[pid][idx] + diag_t2[pid][idx] + bar_t2[pid][idx];
            }
            if (sp.i == sp.j) {
              for (std::size_t a = 0; a < r; ++a) {
                for (std::size_t b = a + 1; b < r; ++b) {
                  const double s = 0.5 * (res_p[a * r + b] + res_p[b * r + a]);
                  res_p[a * r + b] = s;
                  res_p[b * r + a] = s;
                }
              }
            }
            for (std::size_t a = 0; a < r; ++a) {
              for (std::size_t b = 0; b < r; ++b) {
                const std::size_t idx = a * r + b;
                rsq += res_p[idx] * res_p[idx];
                const double w = sp.w_cc_pair * sp.w_pno[a] * sp.w_pno[b];
                const double wc = std::clamp(w, 0.0, 1.0);
                const double gap = std::max(0.05, sp.eps_pno[a] + sp.eps_pno[b] - f_ii - f_jj);
                const double dl = -res_p[idx] / ((1.0 - wc) * options.kappa + wc * gap);
                dlam2_packed[off + idx] = dl;
                lam2_packed[off + idx] = lam2[pid][idx] + dl;
              }
            }
          }

          const std::size_t total_dof = std::max<std::size_t>(1, ov + t2_packed_len);
          lam_iters = iter;
          lam_res_norm = std::sqrt(rsq / static_cast<double>(total_dof));
          if (lam_res_norm < lam_tol) {
            lam_conv = true;
            break;
          }

          std::vector<double> vec(ov + t2_packed_len, 0.0), err(ov + t2_packed_len, 0.0);
          std::copy_n(lam1_next.data(), ov, vec.data());
          std::copy_n(lam2_packed.data(), t2_packed_len, vec.data() + ov);
          std::copy_n(dlam1.data(), ov, err.data());
          std::copy_n(dlam2_packed.data(), t2_packed_len, err.data() + ov);
          if (ldiis_vecs.size() >= 8) {
            ldiis_vecs.erase(ldiis_vecs.begin());
            ldiis_errs.erase(ldiis_errs.begin());
          }
          ldiis_vecs.push_back(std::move(vec));
          ldiis_errs.push_back(std::move(err));
          lam1 = lam1_next;
          if (ldiis_vecs.size() >= 2) {
            detail::extrapolate_pulay_diis(ldiis_vecs, ldiis_errs, lam1, lam2_packed, ov,
                                           t2_packed_len);
          }
          for (std::size_t pid = 0; pid < n_pairs; ++pid) {
            const auto& sp = sp_pairs[pid];
            const std::size_t r = sp.r_pno;
            if (r == 0) continue;
            std::copy_n(lam2_packed.data() + t2_offsets[pid], r * r, lam2[pid].data());
            if (sp.i == sp.j) {
              for (std::size_t a = 0; a < r; ++a) {
                for (std::size_t b = a + 1; b < r; ++b) {
                  const double s = 0.5 * (lam2[pid][a * r + b] + lam2[pid][b * r + a]);
                  lam2[pid][a * r + b] = s;
                  lam2[pid][b * r + a] = s;
                }
              }
            }
          }
        }
        if (!lam_conv) {
          throw std::runtime_error(
              "compute_smooth_pair_local_f12_cpu (sparse CC): Lambda failed to converge");
        }

        const std::size_t w_lam1 = total_work;
        const double t_lam_sec = elapsed_sec(t_lam0, Clock::now());
        // Final ONE integral/PNO/weight pullback pass at converged (lam1, lam2)!
        std::vector<double> br1, diag_t1, bar_t1_chk;
        std::vector<std::vector<double>> br2, diag_t2, bar_t2_chk;
        apply_res_weights(lam1, lam2, br1, br2, diag_t1, diag_t2);
#if GENERATIVEQC_HAS_CUDA
        SparseCudaTelemetry sp_rev_fin_tel{};
#endif
        sparse_detail::eval_sparse_local_cc_residual_vjp(
            sp_rev, sp_opts, local_cc_cache, br1, br2, /*need_integral_vjp=*/true, bar_t1_chk,
            bar_t2_chk, &pno_adj, &sp_cot, total_work
#if GENERATIVEQC_HAS_CUDA
            ,
            cuda_ctx != nullptr ? &sp_rev_fin_tel : nullptr
#endif
        );
#if GENERATIVEQC_HAS_CUDA
        merge_sparse_cuda_tel(sp_rev_fin_tel, /*is_reverse=*/true);
        // Release sparse device allocations before molecular OBS pullback_forces so combined
        // allocations cannot exceed device_memory_budget_bytes (#3621 §5).
        sp_rev.cuda_ctx = nullptr;
        if (cuda_ctx != nullptr) f12::cuda_ops::release_sparse_cuda_context(cuda_ctx);
#endif
        eval_f12_res_vjp(br1, br2, bar_t1_chk, /*need_int=*/true);
        const std::size_t w_fin1 = total_work;
        const auto t_vtile_v0 = Clock::now();

        // Pull back anchored singles & doubles weights, c_eff_pno, delta_g_pno, t0_pno.
        if (cc_vir_active) {
          for (std::size_t i = 0; i < n_act; ++i) {
            const std::size_t pid_ii = pair_id(i, i);
            const auto& sp_ii = sp_pairs[pid_ii];
            const std::size_t r = sp_ii.r_pno;
            if (r == 0) continue;
            std::vector<double> l_p(r, 0.0), t1_p(r, 0.0), r1_p(r, 0.0);
            tensor::cpu_gemv('T', n_vir, r, sp_ii.q_pno.data(), lam1.data() + i * n_vir, l_p.data(),
                             1.0, 0.0, plan);
            tensor::cpu_gemv('T', n_vir, r, sp_ii.q_pno.data(), t1.data() + i * n_vir, t1_p.data(),
                             1.0, 0.0, plan);
            tensor::cpu_gemv('T', n_vir, r, sp_ii.q_pno.data(), final_r1_tot.data() + i * n_vir,
                             r1_p.data(), 1.0, 0.0, plan);
            for (std::size_t u = 0; u < r; ++u) {
              const double w = sp_ii.w_pno[u];
              pno_adj.bar_w_pno[pid_ii][u] += l_p[u] * (r1_p[u] - options.kappa * t1_p[u]);
              for (std::size_t a = 0; a < n_vir; ++a) {
                const double d_a = final_r1_tot[i * n_vir + a] - options.kappa * t1[i * n_vir + a];
                const double l_a = lam1[i * n_vir + a];
                pno_adj.bar_q_pno[pid_ii][a * r + u] +=
                    w * (l_a * (r1_p[u] - options.kappa * t1_p[u]) + d_a * l_p[u]);
              }
            }
          }
        }
        for (std::size_t pid = 0; pid < n_pairs; ++pid) {
          const auto& sp = sp_pairs[pid];
          const std::size_t r = sp.r_pno;
          if (r == 0) continue;
          for (std::size_t a = 0; a < r; ++a) {
            for (std::size_t b = 0; b < r; ++b) {
              const std::size_t idx = a * r + b;
              const double w = sp.w_cc_pair * sp.w_pno[a] * sp.w_pno[b];
              const double lv = lam2[pid][idx];
              pno_adj.bar_t0_pno[pid][idx] += -(1.0 - w) * options.kappa * lv;
              const double df_dw =
                  lv * (final_r2_tot[pid][idx] - options.kappa * (sp.t2_pno[idx] - sp.t0_pno[idx]));
              pno_adj.bar_w_cc_pair[pid] += df_dw * sp.w_pno[a] * sp.w_pno[b];
              pno_adj.bar_w_pno[pid][a] += df_dw * sp.w_cc_pair * sp.w_pno[b];
              pno_adj.bar_w_pno[pid][b] += df_dw * sp.w_cc_pair * sp.w_pno[a];
            }
          }
        }

        // Assemble RotatedCotangentAccum from sp_cot, V_pno pullback, rhs/t0/c_eff/delta_g
        // pullbacks, and exact symmetric eigendecomposition VJP of (bar_q_pno, bar_w_pno).
        RotatedCotangentAccum cc_acc(
            n_occ_full, n_act, n_atoms, n_ri, n_ri_ao, n_cabs, n_aux, n_mo_full, n_obs_ao, n_vir,
            /*with_obs_df=*/f12_cc_active && !use_pair_compressed_ri, use_pair_compressed_ri);
        // Transfer sparse local CC cotangents into cc_acc!
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j = 0; j < n_act; ++j) {
            cc_acc.bar_fock_rot[active_occ[i] * n_ri + active_occ[j]] +=
                sp_cot.bar_f_loc[i * n_mo_act + j];
          }
          for (std::size_t a = 0; a < n_vir; ++a) {
            cc_acc.bar_fock_rot[active_occ[i] * n_ri + vir_full[a]] +=
                sp_cot.bar_f_loc[i * n_mo_act + (n_act + a)] +
                sp_cot.bar_f_loc[(n_act + a) * n_mo_act + i];
          }
        }
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            cc_acc.bar_fock_rot[vir_full[a] * n_ri + vir_full[b]] +=
                sp_cot.bar_f_loc[(n_act + a) * n_mo_act + (n_act + b)];
          }
        }
        cc_acc.bar_l_act_extra = std::move(sp_cot.bar_l_occ);
        for (std::size_t k = 0; k < n_obs_ao * n_vir; ++k) {
          cc_acc.bar_c_obs_vir[k] += sp_cot.bar_c_vir[k];
        }
        cc_acc.bar_3c_obs_ao_extra = std::move(sp_cot.bar_3c_ao_extra);
        for (std::size_t k = 0; k < n_aux * n_aux; ++k) {
          cc_acc.bar_metric_corr_extra[k] += sp_cot.bar_j_ao_extra[k];
        }
        if (!sp_cot.bar_w_metric_extra.empty() && n_aux > 0) {
          // Exact Daleckii-Krein Frechet VJP of W_metric = J^{-1/2} into bar_metric_corr_extra.
          std::vector<double> b_sym(n_aux * n_aux, 0.0), tmp_j(n_aux * n_aux, 0.0),
              g_j(n_aux * n_aux, 0.0);
          for (std::size_t p = 0; p < n_aux; ++p) {
            for (std::size_t q = 0; q < n_aux; ++q) {
              b_sym[p * n_aux + q] = 0.5 * (sp_cot.bar_w_metric_extra[p * n_aux + q] +
                                            sp_cot.bar_w_metric_extra[q * n_aux + p]);
            }
          }
          tensor::cpu_gemm('N', 'N', n_aux, n_aux, n_aux, b_sym.data(), ref_cc.j_eig.vectors.data(),
                           tmp_j.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('T', 'N', n_aux, n_aux, n_aux, ref_cc.j_eig.vectors.data(), tmp_j.data(),
                           g_j.data(), 1.0, 0.0, plan);
          for (std::size_t p = 0; p < n_aux; ++p) {
            const double sp = std::sqrt(ref_cc.j_eig.values[p]);
            for (std::size_t q = 0; q < n_aux; ++q) {
              const double sq = std::sqrt(ref_cc.j_eig.values[q]);
              g_j[p * n_aux + q] *= -1.0 / (sp * sq * (sp + sq));
            }
          }
          tensor::cpu_gemm('N', 'N', n_aux, n_aux, n_aux, ref_cc.j_eig.vectors.data(), g_j.data(),
                           tmp_j.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'T', n_aux, n_aux, n_aux, tmp_j.data(), ref_cc.j_eig.vectors.data(),
                           cc_acc.bar_metric_corr_extra.data(), 1.0, 1.0, plan);
        }
        if (options.enable_local_fitting) {
          for (std::size_t i = 0; i < n_act; ++i) {
            for (std::size_t a = 0; a < n_atoms; ++a) {
              const double bw = sp_cot.bar_w_fit_atom[i * n_atoms + a];
              if (bw != 0.0) {
                cc_acc.bar_d_ri_atom[i * n_atoms + a] +=
                    bw * quintic_smoothstep_deriv(d_ri_atom[i * n_atoms + a], options.fit_lo,
                                                  options.fit_hi);
              }
            }
          }
        }
        for (std::size_t pid = 0; pid < n_pairs; ++pid) {
          bar_w_pair_cc[pid] += pno_adj.bar_w_cc_pair[pid] + sp_cot.bar_w_pair[pid];
        }

        // Pull back PNO-compressed V_vv/V_vo/V_ov cotangents -> Q_p, K_act, OBS 3c, gem_obs,
        // fg_obs.
        if (f12_cc_active) {
          const std::size_t mm = n_mo_full * n_mo_full;
          f12_proj_detail::RiSliceAoAdj v_slice_adj(ri_slice_cache, ri_ao_basis);
          for (std::size_t i = 0; i < n_act; ++i) {
            for (std::size_t j = i; j < n_act; ++j) {
              const std::size_t pid = pair_id(i, j);
              const auto& sp = sp_pairs[pid];
              const std::size_t r = sp.r_pno;
              const auto& blk = pair_blocks[pid];
              const auto& fop = fit_ops[pid];
              const std::size_t m_fit = blk.m_aux;
              if (r == 0 || !blk.has_f12_blocks || m_fit == 0) continue;
              const bool diag = (i == j);
              const auto& fj = diag ? blk.fit_i : blk.fit_j;
              const auto& rf12_j = diag ? blk.raw_f12_i : blk.raw_f12_j;
              const auto& rf12_ovr_j = diag ? blk.raw_f12_over_i : blk.raw_f12_over_j;
              const std::vector<double> m_f12_buf =
                  fop.use_global_fit ? std::vector<double>{}
                                     : gather_aux_submatrix(state.metric_f12, n_aux, fop);
              const std::vector<double> m_ovr_buf =
                  fop.use_global_fit
                      ? std::vector<double>{}
                      : gather_aux_submatrix(state.metric_f12_over_coulomb, n_aux, fop);
              const auto& m_f12 = fop.use_global_fit ? state.metric_f12 : m_f12_buf;
              const auto& m_ovr = fop.use_global_fit ? state.metric_f12_over_coulomb : m_ovr_buf;
              std::vector<double> bar_m_f12_sub(fop.use_global_fit ? 0 : (m_fit * m_fit), 0.0);
              std::vector<double> bar_m_ovr_sub(fop.use_global_fit ? 0 : (m_fit * m_fit), 0.0);
              auto& bm_f12 = fop.use_global_fit ? cc_acc.bar_metric_f12 : bar_m_f12_sub;
              auto& bm_ovr = fop.use_global_fit ? cc_acc.bar_metric_f12_ovr : bar_m_ovr_sub;
              if (use_pair_compressed_ri) {
                const auto& proj = pair_proj[pid];
                SmoothRiPairAdj adj(proj);
                const std::size_t ro = proj.r_occ();
                const std::size_t rv = proj.r_vir();
                const std::size_t robs = proj.r_obs();
                const std::size_t rri = proj.r_ri();
                const auto& act_v = vtile_act_occ[pid];
                const std::size_t r_act = act_v.size();
                if (cc_acc.bar_3c_obs_ao_extra.empty()) {
                  cc_acc.bar_3c_obs_ao_extra.assign(n_obs_ao * n_obs_ao * n_aux, 0.0);
                }
                if (cc_acc.bar_l_act_extra.empty()) {
                  cc_acc.bar_l_act_extra.assign(n_obs_ao * n_act, 0.0);
                }
                const std::vector<double> gem_obs =
                    run_offdiag_fx ? gem_obs_pair[pid]
                                   : build_robust_df_pair_matrix_local(m_fit, rri, robs, 0, robs, 0,
                                                                       blk.fit_i, fj, blk.raw_f12_i,
                                                                       rf12_j, m_f12, total_work);
                const auto fg_obs = build_robust_df_pair_matrix_local(
                    m_fit, rri, robs, 0, robs, 0, blk.fit_i, fj, blk.raw_f12_over_i, rf12_ovr_j,
                    m_ovr, total_work);

                std::vector<double> c_obs_q, lam_obs;
                std::vector<unsigned char> is_ao_obs;
                build_c_obs_q_and_lam(proj, c_obs_q, lam_obs, is_ao_obs);

                std::vector<double> raw_vir_pno, fit_vir_pno, raw_occ, fit_occ;
                std::vector<double> tmp_half_vir;
                contract_ao_3c_sub(local_cc_ctx.c_pno_ao[pid], local_cc_ctx.ao_pno[pid], r, c_obs_q,
                                   is_ao_obs, robs, fop, raw_vir_pno, &tmp_half_vir);
                for (std::size_t kl = 0; kl < m_fit * r; ++kl) {
                  double* row = raw_vir_pno.data() + kl * robs;
                  for (std::size_t t = 0; t < robs; ++t) row[t] *= lam_obs[t];
                }
                std::vector<double> raw_occ_src(m_fit * r_act * n_mo_full, 0.0);
                for (std::size_t ka = 0; ka < r_act; ++ka) {
                  const auto& rslice = raw_coul_rot[active_occ[act_v[ka]]];
                  for (std::size_t q = 0; q < m_fit; ++q) {
                    const std::size_t aux_idx = fop.use_global_fit ? q : fop.active_aux[q];
                    std::copy_n(rslice.data() + aux_idx * n_ri, n_mo_full,
                                raw_occ_src.data() + (q * r_act + ka) * n_mo_full);
                  }
                }
                const auto occ_blk = f12_proj_detail::project_slice_right_block(
                    raw_occ_src.data(), m_fit * r_act, n_mo_full, 0, proj.occ, plan, total_work);
                const auto vir_blk = f12_proj_detail::project_slice_right_block(
                    raw_occ_src.data(), m_fit * r_act, n_mo_full, n_occ_full, proj.vir, plan,
                    total_work);
                raw_occ.assign(m_fit * r_act * robs, 0.0);
                for (std::size_t kl = 0; kl < m_fit * r_act; ++kl) {
                  std::copy_n(occ_blk.data() + kl * ro, ro, raw_occ.data() + kl * robs);
                  std::copy_n(vir_blk.data() + kl * rv, rv, raw_occ.data() + kl * robs + ro);
                }
                fit_vir_pno.assign(m_fit * r * robs, 0.0);
                fit_occ.assign(m_fit * r_act * robs, 0.0);
                const double* kptr =
                    fop.use_global_fit ? j_corr_inv_v.data() : fop.k_fit_act.data();
                tensor::cpu_gemm('N', 'N', m_fit, r * robs, m_fit, kptr, raw_vir_pno.data(),
                                 fit_vir_pno.data(), 1.0, 0.0, plan);
                tensor::cpu_gemm('N', 'N', m_fit, r_act * robs, m_fit, kptr, raw_occ.data(),
                                 fit_occ.data(), 1.0, 0.0, plan);
                total_work += 2 * m_fit * m_fit * (r + r_act) * robs;

                std::vector<double> bar_fit_vir_pno(m_fit * r * robs, 0.0);
                std::vector<double> bar_raw_vir_pno(m_fit * r * robs, 0.0);
                std::vector<double> bar_fit_occ(m_fit * r_act * robs, 0.0);
                std::vector<double> bar_raw_occ(m_fit * r_act * robs, 0.0);
                std::vector<double> bar_gem_obs(robs * robs, 0.0);
                std::vector<double> bar_fg_vv_pno(r * r, 0.0);
                std::vector<double> bar_fg_vo_pno(r * r_act, 0.0);
                std::vector<double> bar_fg_ov_pno(r_act * r, 0.0);
                auto run_v_vjp_sub = [&](std::size_t nl, std::size_t nr,
                                         const std::vector<double>& f_l,
                                         const std::vector<double>& r_r,
                                         const std::vector<double>& bar_v,
                                         std::vector<double>& bar_fl, std::vector<double>& bar_rr,
                                         std::vector<double>& bar_fg) {
                  vtile_aot::cc_f12_v_tile_vjp_Inputs vin{};
                  vin.bar_v = bar_v.data();
                  vin.fit_left = f_l.data();
                  vin.geminal_obs = gem_obs.data();
                  vin.raw_coulomb_right = r_r.data();
                  const auto vout = vtile_aot::run_cc_f12_v_tile_vjp_cpu(
                      robs, m_fit, nl, nr, vin, vtile_arena.data(), vtile_arena.size(),
                      &detail::dispatch_smooth_gemm);
                  total_work += vtile_aot::cc_f12_v_tile_vjp_contraction_work(robs, m_fit, nl, nr);
                  for (std::size_t k = 0; k < m_fit * nl * robs; ++k)
                    bar_fl[k] += vout.bar_fit_left[k];
                  for (std::size_t k = 0; k < m_fit * nr * robs; ++k) {
                    bar_rr[k] += vout.bar_raw_coulomb_right[k];
                  }
                  for (std::size_t k = 0; k < robs * robs; ++k)
                    bar_gem_obs[k] += vout.bar_geminal_obs[k];
                  for (std::size_t k = 0; k < nl * nr; ++k)
                    bar_fg[k] += vout.bar_geminal_coulomb[k];
                };
                run_v_vjp_sub(r, r, fit_vir_pno, raw_vir_pno, bar_v_vv_pno[pid], bar_fit_vir_pno,
                              bar_raw_vir_pno, bar_fg_vv_pno);
                std::vector<double> bvo_sub(r * r_act, 0.0), bov_sub(r_act * r, 0.0);
                for (std::size_t u = 0; u < r; ++u) {
                  for (std::size_t ka = 0; ka < r_act; ++ka) {
                    bvo_sub[u * r_act + ka] = bar_v_vo_pno[pid][u * n_act + act_v[ka]];
                    bov_sub[ka * r + u] = bar_v_ov_pno[pid][act_v[ka] * r + u];
                  }
                }
                if (diag) {
                  for (std::size_t u = 0; u < r; ++u) {
                    for (std::size_t ka = 0; ka < r_act; ++ka) {
                      bvo_sub[u * r_act + ka] += bov_sub[ka * r + u];
                    }
                  }
                  run_v_vjp_sub(r, r_act, fit_vir_pno, raw_occ, bvo_sub, bar_fit_vir_pno,
                                bar_raw_occ, bar_fg_vo_pno);
                } else {
                  run_v_vjp_sub(r, r_act, fit_vir_pno, raw_occ, bvo_sub, bar_fit_vir_pno,
                                bar_raw_occ, bar_fg_vo_pno);
                  run_v_vjp_sub(r_act, r, fit_occ, raw_vir_pno, bov_sub, bar_fit_occ,
                                bar_raw_vir_pno, bar_fg_ov_pno);
                }

                // Pull back fit_*_sub = K * raw_*_sub -> bar_raw_*_sub, bar_metric_corr_extra,
                // bar_d_atom.
                if (fop.use_global_fit) {
                  std::vector<double> jb_v(m_fit * r * robs, 0.0), jb_o(m_fit * r_act * robs, 0.0);
                  tensor::cpu_gemm('T', 'N', m_fit, r * robs, m_fit, kptr, bar_fit_vir_pno.data(),
                                   jb_v.data(), 1.0, 0.0, plan);
                  tensor::cpu_gemm('T', 'N', m_fit, r_act * robs, m_fit, kptr, bar_fit_occ.data(),
                                   jb_o.data(), 1.0, 0.0, plan);
                  for (std::size_t k = 0; k < jb_v.size(); ++k) bar_raw_vir_pno[k] += jb_v[k];
                  for (std::size_t k = 0; k < jb_o.size(); ++k) bar_raw_occ[k] += jb_o[k];
                  tensor::cpu_gemm('N', 'T', m_fit, m_fit, r * robs, jb_v.data(),
                                   fit_vir_pno.data(), cc_acc.bar_metric_corr_extra.data(), -0.5,
                                   1.0, plan);
                  tensor::cpu_gemm('N', 'T', m_fit, m_fit, r * robs, fit_vir_pno.data(),
                                   jb_v.data(), cc_acc.bar_metric_corr_extra.data(), -0.5, 1.0,
                                   plan);
                  tensor::cpu_gemm('N', 'T', m_fit, m_fit, r_act * robs, jb_o.data(),
                                   fit_occ.data(), cc_acc.bar_metric_corr_extra.data(), -0.5, 1.0,
                                   plan);
                  tensor::cpu_gemm('N', 'T', m_fit, m_fit, r_act * robs, fit_occ.data(),
                                   jb_o.data(), cc_acc.bar_metric_corr_extra.data(), -0.5, 1.0,
                                   plan);
                } else {
                  std::vector<double> bar_k_act(m_fit * m_fit, 0.0);
                  tensor::cpu_gemm('N', 'T', m_fit, m_fit, r * robs, bar_fit_vir_pno.data(),
                                   raw_vir_pno.data(), bar_k_act.data(), 1.0, 0.0, plan);
                  tensor::cpu_gemm('N', 'T', m_fit, m_fit, r_act * robs, bar_fit_occ.data(),
                                   raw_occ.data(), bar_k_act.data(), 1.0, 1.0, plan);
                  tensor::cpu_gemm('T', 'N', m_fit, r * robs, m_fit, fop.k_fit_act.data(),
                                   bar_fit_vir_pno.data(), bar_raw_vir_pno.data(), 1.0, 1.0, plan);
                  tensor::cpu_gemm('T', 'N', m_fit, r_act * robs, m_fit, fop.k_fit_act.data(),
                                   bar_fit_occ.data(), bar_raw_occ.data(), 1.0, 1.0, plan);
                  std::vector<double> bar_w_aux(n_aux, 0.0);
                  pullback_local_fit_pair_op(fop, j_corr, n_aux, options.fit_gamma, bar_k_act,
                                             cc_acc.bar_metric_corr_extra, bar_w_aux, plan);
                  std::vector<double> bar_w_atom(n_atoms, 0.0);
                  for (std::size_t p : fop.active_aux) bar_w_atom[aux_atoms[p]] += bar_w_aux[p];
                  for (std::size_t a = 0; a < n_atoms; ++a) {
                    const double bwa = bar_w_atom[a];
                    if (bwa == 0.0) continue;
                    const double wi = w_fit_atom[i * n_atoms + a];
                    const double dwi = quintic_smoothstep_deriv(d_ri_atom[i * n_atoms + a],
                                                                options.fit_lo, options.fit_hi);
                    if (diag) {
                      cc_acc.bar_d_ri_atom[i * n_atoms + a] += bwa * 2.0 * (1.0 - wi) * dwi;
                    } else {
                      const double wj = w_fit_atom[j * n_atoms + a];
                      const double dwj = quintic_smoothstep_deriv(d_ri_atom[j * n_atoms + a],
                                                                  options.fit_lo, options.fit_hi);
                      cc_acc.bar_d_ri_atom[i * n_atoms + a] += bwa * (1.0 - wj) * dwi;
                      cc_acc.bar_d_ri_atom[j * n_atoms + a] += bwa * (1.0 - wi) * dwj;
                    }
                  }
                }

                // Pull back raw_vir_pno via sparse AO 3c and raw_occ via direct slice pullback
                // into cc_acc.bar_raw_coul_rot and adj.u_bar_{occ,vir}.
                std::vector<double> bar_c_pno_ao(n_obs_ao * r, 0.0);
                std::vector<double> bar_r_ao_unscaled(n_obs_ao * robs, 0.0);
                pullback_ao_3c_sub(local_cc_ctx.c_pno_ao[pid], local_cc_ctx.ao_pno[pid], r, c_obs_q,
                                   is_ao_obs, robs, lam_obs, fop, tmp_half_vir, bar_raw_vir_pno,
                                   bar_c_pno_ao, bar_r_ao_unscaled, cc_acc.bar_3c_obs_ao_extra);
                std::vector<double> bar_raw_occ_src(m_fit * r_act * n_mo_full, 0.0);
                f12_proj_detail::pullback_slice_right_block(
                    raw_occ_src.data(), m_fit * r_act, n_mo_full, 0, bar_raw_occ.data(), robs, 0,
                    proj.occ, bar_raw_occ_src.data(), n_mo_full, 0, adj.u_bar_occ, plan,
                    total_work);
                f12_proj_detail::pullback_slice_right_block(
                    raw_occ_src.data(), m_fit * r_act, n_mo_full, n_occ_full, bar_raw_occ.data(),
                    robs, ro, proj.vir, bar_raw_occ_src.data(), n_mo_full, n_occ_full,
                    adj.u_bar_vir, plan, total_work);
                for (std::size_t ka = 0; ka < r_act; ++ka) {
                  auto& dst = cc_acc.bar_raw_coul_rot[active_occ[act_v[ka]]];
                  if (dst.empty()) dst.assign(n_aux * n_ri, 0.0);
                  for (std::size_t q = 0; q < m_fit; ++q) {
                    const std::size_t aux_idx = fop.use_global_fit ? q : fop.active_aux[q];
                    const double* src = bar_raw_occ_src.data() + (q * r_act + ka) * n_mo_full;
                    double* drow = dst.data() + aux_idx * n_ri;
                    for (std::size_t p = 0; p < n_mo_full; ++p) drow[p] += src[p];
                  }
                }
                // bar_c_pno_ao = C_vir * Q_pno -> bar_Q_pno, bar_C_vir.
                tensor::cpu_gemm('T', 'N', n_vir, r, n_obs_ao, c_vir_obs.data(),
                                 bar_c_pno_ao.data(), pno_adj.bar_q_pno[pid].data(), 1.0, 1.0,
                                 plan);
                tensor::cpu_gemm('N', 'T', n_obs_ao, n_vir, r, bar_c_pno_ao.data(), sp.q_pno.data(),
                                 cc_acc.bar_c_obs_vir.data(), 1.0, 1.0, plan);
                // Split bar_r_ao_unscaled into occ and vir blocks -> bar_C_obs and
                // adj.u_bar_{occ,vir}.
                std::vector<double> b_occ_un(n_obs_ao * ro, 0.0), b_occ_sc(n_obs_ao * ro, 0.0);
                std::vector<double> b_vir_un(n_obs_ao * rv, 0.0), b_vir_sc(n_obs_ao * rv, 0.0);
                for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
                  const double* s = bar_r_ao_unscaled.data() + mu * robs;
                  for (std::size_t t = 0; t < ro; ++t) {
                    b_occ_un[mu * ro + t] = s[t];
                    b_occ_sc[mu * ro + t] = s[t] * lam_obs[t];
                  }
                  for (std::size_t t = 0; t < rv; ++t) {
                    b_vir_un[mu * rv + t] = s[ro + t];
                    b_vir_sc[mu * rv + t] = s[ro + t] * lam_obs[ro + t];
                  }
                }
                std::vector<double> bar_c_occ_rot(n_obs_ao * n_occ_full, 0.0);
                if (proj.occ.use_global) {
                  bar_c_occ_rot = b_occ_sc;
                } else {
                  tensor::cpu_gemm('N', 'T', n_obs_ao, n_occ_full, ro, b_occ_sc.data(),
                                   proj.occ.q_basis.data(), bar_c_occ_rot.data(), 1.0, 0.0, plan);
                  if (!proj.occ.active_ao.empty()) {
                    const std::size_t d_o = proj.occ.active_ao.size();
                    std::vector<double> mb_o(n_occ_full * ro, 0.0), um_o(d_o * ro, 0.0);
                    tensor::cpu_gemm('T', 'N', n_occ_full, ro, n_obs_ao, c_occ_rot.data(),
                                     b_occ_un.data(), mb_o.data(), 1.0, 0.0, plan);
                    tensor::cpu_gemm('N', 'N', d_o, ro, n_occ_full, proj.occ.u_act.data(),
                                     mb_o.data(), um_o.data(), 1.0, 0.0, plan);
                    tensor::cpu_gemm('N', 'T', d_o, n_occ_full, ro, um_o.data(),
                                     proj.occ.q_basis.data(), adj.u_bar_occ.data(), 0.5, 1.0, plan);
                    tensor::cpu_gemm('N', 'T', d_o, n_occ_full, ro, proj.occ.u_q.data(),
                                     mb_o.data(), adj.u_bar_occ.data(), 0.5, 1.0, plan);
                  }
                }
                for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
                  for (std::size_t o = 0; o < n_occ_full; ++o) {
                    const double v = bar_c_occ_rot[mu * n_occ_full + o];
                    if (v == 0.0) continue;
                    const int act_k = occ_to_act[o];
                    if (act_k >= 0) {
                      cc_acc.bar_l_act_extra[mu * n_act + static_cast<std::size_t>(act_k)] += v;
                    } else {
                      cc_acc.bar_c_obs_frz[mu * n_occ_full + o] += v;
                    }
                  }
                }
                if (proj.vir.use_global) {
                  for (std::size_t k = 0; k < n_obs_ao * n_vir; ++k) {
                    cc_acc.bar_c_obs_vir[k] += b_vir_sc[k];
                  }
                } else {
                  tensor::cpu_gemm('N', 'T', n_obs_ao, n_vir, rv, b_vir_sc.data(),
                                   proj.vir.q_basis.data(), cc_acc.bar_c_obs_vir.data(), 1.0, 1.0,
                                   plan);
                  if (!proj.vir.active_ao.empty()) {
                    const std::size_t d_v = proj.vir.active_ao.size();
                    std::vector<double> mb_v(n_vir * rv, 0.0), um_v(d_v * rv, 0.0);
                    tensor::cpu_gemm('T', 'N', n_vir, rv, n_obs_ao, c_vir_obs.data(),
                                     b_vir_un.data(), mb_v.data(), 1.0, 0.0, plan);
                    tensor::cpu_gemm('N', 'N', d_v, rv, n_vir, proj.vir.u_act.data(), mb_v.data(),
                                     um_v.data(), 1.0, 0.0, plan);
                    tensor::cpu_gemm('N', 'T', d_v, n_vir, rv, um_v.data(), proj.vir.q_basis.data(),
                                     adj.u_bar_vir.data(), 0.5, 1.0, plan);
                    tensor::cpu_gemm('N', 'T', d_v, n_vir, rv, proj.vir.u_q.data(), mb_v.data(),
                                     adj.u_bar_vir.data(), 0.5, 1.0, plan);
                  }
                }

                // Pull back bar_fg_{vv,vo,ov}_pno -> bar_fg_obs [robs, robs], bar_q_pno[pid], and
                // exact Q_perp terms into adj.u_bar_{occ,vir}.
                std::vector<double> bar_fg_obs(robs * robs, 0.0);
                {
                  std::vector<double> q_pno_sub(rv * r, 0.0), bar_q_pno_sub(rv * r, 0.0);
                  if (proj.vir.use_global) {
                    q_pno_sub = sp.q_pno;
                  } else {
                    tensor::cpu_gemm('T', 'N', rv, r, n_vir, proj.vir.q_basis.data(),
                                     sp.q_pno.data(), q_pno_sub.data(), 1.0, 0.0, plan);
                  }
                  std::vector<double> q_act_sub(ro * r_act, 0.0);
                  for (std::size_t ka = 0; ka < r_act; ++ka) {
                    const auto v_k =
                        f12_proj_detail::proj_basis_row(proj.occ, active_occ[act_v[ka]]);
                    for (std::size_t u = 0; u < ro; ++u) q_act_sub[u * r_act + ka] = v_k[u];
                  }
                  std::vector<double> fg_vv_sub(rv * rv, 0.0), fg_vo_occ(rv * ro, 0.0),
                      fg_ov_occ(ro * rv, 0.0);
                  for (std::size_t a = 0; a < rv; ++a) {
                    std::copy_n(fg_obs.data() + (ro + a) * robs + ro, rv,
                                fg_vv_sub.data() + a * rv);
                    std::copy_n(fg_obs.data() + (ro + a) * robs, ro, fg_vo_occ.data() + a * ro);
                  }
                  if (!diag) {
                    for (std::size_t u = 0; u < ro; ++u) {
                      std::copy_n(fg_obs.data() + u * robs + ro, rv, fg_ov_occ.data() + u * rv);
                    }
                  }
                  std::vector<double> fg_vo_sub(rv * r_act, 0.0), fg_ov_sub(r_act * rv, 0.0);
                  tensor::cpu_gemm('N', 'N', rv, r_act, ro, fg_vo_occ.data(), q_act_sub.data(),
                                   fg_vo_sub.data(), 1.0, 0.0, plan);
                  if (!diag) {
                    tensor::cpu_gemm('T', 'N', r_act, rv, ro, q_act_sub.data(), fg_ov_occ.data(),
                                     fg_ov_sub.data(), 1.0, 0.0, plan);
                  }

                  // In-subspace bar_fg_obs and bar_q_pno_sub.
                  std::vector<double> tmp_vr(rv * r, 0.0), bfg_vv(rv * rv, 0.0);
                  tensor::cpu_gemm('N', 'N', rv, r, r, q_pno_sub.data(), bar_fg_vv_pno.data(),
                                   tmp_vr.data(), 1.0, 0.0, plan);
                  tensor::cpu_gemm('N', 'T', rv, rv, r, tmp_vr.data(), q_pno_sub.data(),
                                   bfg_vv.data(), 1.0, 0.0, plan);
                  for (std::size_t a = 0; a < rv; ++a) {
                    for (std::size_t b = 0; b < rv; ++b) {
                      bar_fg_obs[(ro + a) * robs + (ro + b)] += bfg_vv[a * rv + b];
                    }
                  }
                  std::vector<double> fgq(rv * r, 0.0), fgtq(rv * r, 0.0);
                  tensor::cpu_gemm('N', 'N', rv, r, rv, fg_vv_sub.data(), q_pno_sub.data(),
                                   fgq.data(), 1.0, 0.0, plan);
                  tensor::cpu_gemm('N', 'T', rv, r, r, fgq.data(), bar_fg_vv_pno.data(),
                                   bar_q_pno_sub.data(), 1.0, 1.0, plan);
                  tensor::cpu_gemm('T', 'N', rv, r, rv, fg_vv_sub.data(), q_pno_sub.data(),
                                   fgtq.data(), 1.0, 0.0, plan);
                  tensor::cpu_gemm('N', 'N', rv, r, r, fgtq.data(), bar_fg_vv_pno.data(),
                                   bar_q_pno_sub.data(), 1.0, 1.0, plan);

                  std::vector<double> bfg_vo_act(rv * r_act, 0.0), bfg_vo_o(rv * ro, 0.0);
                  tensor::cpu_gemm('N', 'N', rv, r_act, r, q_pno_sub.data(), bar_fg_vo_pno.data(),
                                   bfg_vo_act.data(), 1.0, 0.0, plan);
                  tensor::cpu_gemm('N', 'T', rv, ro, r_act, bfg_vo_act.data(), q_act_sub.data(),
                                   bfg_vo_o.data(), 1.0, 0.0, plan);
                  for (std::size_t a = 0; a < rv; ++a) {
                    for (std::size_t u = 0; u < ro; ++u) {
                      bar_fg_obs[(ro + a) * robs + u] += bfg_vo_o[a * ro + u];
                    }
                  }
                  tensor::cpu_gemm('N', 'T', rv, r, r_act, fg_vo_sub.data(), bar_fg_vo_pno.data(),
                                   bar_q_pno_sub.data(), 1.0, 1.0, plan);
                  if (!diag) {
                    std::vector<double> bfg_ov_act(r_act * rv, 0.0), bfg_ov_o(ro * rv, 0.0);
                    tensor::cpu_gemm('N', 'T', r_act, rv, r, bar_fg_ov_pno.data(), q_pno_sub.data(),
                                     bfg_ov_act.data(), 1.0, 0.0, plan);
                    tensor::cpu_gemm('N', 'N', ro, rv, r_act, q_act_sub.data(), bfg_ov_act.data(),
                                     bfg_ov_o.data(), 1.0, 0.0, plan);
                    for (std::size_t u = 0; u < ro; ++u) {
                      for (std::size_t a = 0; a < rv; ++a) {
                        bar_fg_obs[u * robs + (ro + a)] += bfg_ov_o[u * rv + a];
                      }
                    }
                    tensor::cpu_gemm('T', 'N', rv, r, r_act, fg_ov_sub.data(), bar_fg_ov_pno.data(),
                                     bar_q_pno_sub.data(), 1.0, 1.0, plan);
                  }
                  if (proj.vir.use_global) {
                    for (std::size_t k = 0; k < n_vir * r; ++k) {
                      pno_adj.bar_q_pno[pid][k] += bar_q_pno_sub[k];
                    }
                  } else {
                    tensor::cpu_gemm('N', 'N', n_vir, r, rv, proj.vir.q_basis.data(),
                                     bar_q_pno_sub.data(), pno_adj.bar_q_pno[pid].data(), 1.0, 1.0,
                                     plan);
                  }

                  // Exact Q_perp cotangents for fg_obs on (vv, vo, ov).
                  std::vector<double> q_pno_perp;
                  if (!proj.vir.use_global) {
                    q_pno_perp = sp.q_pno;
                    tensor::cpu_gemm('N', 'N', n_vir, r, rv, proj.vir.q_basis.data(),
                                     q_pno_sub.data(), q_pno_perp.data(), -1.0, 1.0, plan);
                  }
                  std::vector<double> q_act_perp;
                  if (!proj.occ.use_global) {
                    q_act_perp.assign(n_occ_full * r_act, 0.0);
                    for (std::size_t ka = 0; ka < r_act; ++ka) {
                      q_act_perp[active_occ[act_v[ka]] * r_act + ka] = 1.0;
                    }
                    tensor::cpu_gemm('N', 'N', n_occ_full, r_act, ro, proj.occ.q_basis.data(),
                                     q_act_sub.data(), q_act_perp.data(), -1.0, 1.0, plan);
                  }
                  // vv: b1=1, b2=1
                  if (!proj.vir.use_global) {
                    std::vector<double> t_l(rv * r, 0.0), bl_vv(rv * n_vir, 0.0),
                        br_vv(rv * n_vir, 0.0);
                    tensor::cpu_gemm('N', 'T', rv, r, r, q_pno_sub.data(), bar_fg_vv_pno.data(),
                                     t_l.data(), 1.0, 0.0, plan);
                    tensor::cpu_gemm('N', 'T', rv, n_vir, r, t_l.data(), q_pno_perp.data(),
                                     bl_vv.data(), 1.0, 0.0, plan);
                    tensor::cpu_gemm('N', 'T', rv, n_vir, r, tmp_vr.data(), q_pno_perp.data(),
                                     br_vv.data(), 1.0, 0.0, plan);
                    pullback_robust_df_perp(i, j, active_occ[i], active_occ[j], diag, fop, blk,
                                            proj, adj, 1, 1, /*raw_fam=*/4,
                                            raw_f12_over_rot[active_occ[i]],
                                            raw_f12_over_rot[active_occ[j]], blk.raw_f12_over_i,
                                            rf12_ovr_j, m_ovr, bl_vv.data(), br_vv.data());
                  }
                  // vo: b1=1 (vir), b2=0 (occ)
                  {
                    std::vector<double> bl_vo, br_vo;
                    if (!proj.vir.use_global) {
                      std::vector<double> t_l(ro * r, 0.0);
                      bl_vo.assign(ro * n_vir, 0.0);
                      tensor::cpu_gemm('N', 'T', ro, r, r_act, q_act_sub.data(),
                                       bar_fg_vo_pno.data(), t_l.data(), 1.0, 0.0, plan);
                      tensor::cpu_gemm('N', 'T', ro, n_vir, r, t_l.data(), q_pno_perp.data(),
                                       bl_vo.data(), 1.0, 0.0, plan);
                    }
                    if (!proj.occ.use_global) {
                      br_vo.assign(rv * n_occ_full, 0.0);
                      tensor::cpu_gemm('N', 'T', rv, n_occ_full, r_act, bfg_vo_act.data(),
                                       q_act_perp.data(), br_vo.data(), 1.0, 0.0, plan);
                    }
                    pullback_robust_df_perp(
                        i, j, active_occ[i], active_occ[j], diag, fop, blk, proj, adj, 1, 0,
                        /*raw_fam=*/4, raw_f12_over_rot[active_occ[i]],
                        raw_f12_over_rot[active_occ[j]], blk.raw_f12_over_i, rf12_ovr_j, m_ovr,
                        bl_vo.empty() ? nullptr : bl_vo.data(),
                        br_vo.empty() ? nullptr : br_vo.data());
                  }
                  // ov (only when !diag): b1=0 (occ), b2=1 (vir)
                  if (!diag) {
                    std::vector<double> bl_ov, br_ov;
                    if (!proj.occ.use_global) {
                      std::vector<double> t_l(rv * r_act, 0.0);
                      bl_ov.assign(rv * n_occ_full, 0.0);
                      tensor::cpu_gemm('N', 'T', rv, r_act, r, q_pno_sub.data(),
                                       bar_fg_ov_pno.data(), t_l.data(), 1.0, 0.0, plan);
                      tensor::cpu_gemm('N', 'T', rv, n_occ_full, r_act, t_l.data(),
                                       q_act_perp.data(), bl_ov.data(), 1.0, 0.0, plan);
                    }
                    if (!proj.vir.use_global) {
                      std::vector<double> t_r(ro * r, 0.0);
                      br_ov.assign(ro * n_vir, 0.0);
                      tensor::cpu_gemm('N', 'N', ro, r, r_act, q_act_sub.data(),
                                       bar_fg_ov_pno.data(), t_r.data(), 1.0, 0.0, plan);
                      tensor::cpu_gemm('N', 'T', ro, n_vir, r, t_r.data(), q_pno_perp.data(),
                                       br_ov.data(), 1.0, 0.0, plan);
                    }
                    pullback_robust_df_perp(
                        i, j, active_occ[i], active_occ[j], diag, fop, blk, proj, adj, 0, 1,
                        /*raw_fam=*/4, raw_f12_over_rot[active_occ[i]],
                        raw_f12_over_rot[active_occ[j]], blk.raw_f12_over_i, rf12_ovr_j, m_ovr,
                        bl_ov.empty() ? nullptr : bl_ov.data(),
                        br_ov.empty() ? nullptr : br_ov.data());
                  }
                }

                std::vector<double> bf_i(m_fit * rri, 0.0), bf_j(diag ? 0 : m_fit * rri, 0.0);
                std::vector<double> br_f12_i(m_fit * rri, 0.0),
                    br_f12_j(diag ? 0 : m_fit * rri, 0.0);
                std::vector<double> br_ovr_i(m_fit * rri, 0.0),
                    br_ovr_j(diag ? 0 : m_fit * rri, 0.0);
                pullback_robust_df_pair_matrix_local(
                    m_fit, rri, robs, 0, robs, 0, bar_gem_obs, blk.fit_i, fj, blk.raw_f12_i, rf12_j,
                    m_f12, bf_i, diag ? bf_i : bf_j, br_f12_i, diag ? br_f12_i : br_f12_j, bm_f12,
                    total_work);
                pullback_robust_df_pair_matrix_local(
                    m_fit, rri, robs, 0, robs, 0, bar_fg_obs, blk.fit_i, fj, blk.raw_f12_over_i,
                    rf12_ovr_j, m_ovr, bf_i, diag ? bf_i : bf_j, br_ovr_i,
                    diag ? br_ovr_i : br_ovr_j, bm_ovr, total_work);
                if (!fop.use_global_fit) {
                  scatter_aux_submatrix_add(bar_m_f12_sub.data(), fop, n_aux,
                                            cc_acc.bar_metric_f12);
                  scatter_aux_submatrix_add(bar_m_ovr_sub.data(), fop, n_aux,
                                            cc_acc.bar_metric_f12_ovr);
                }
                const std::vector<double> empty_vec;
                pullback_pair_projected_blocks(
                    i, j, active_occ[i], active_occ[j], diag, n_aux, n_mo_full, n_cabs, n_ri_ao,
                    n_atoms, occ_dim_lf, vir_dim_lf, options.fit_gamma, options.fit_lo,
                    options.fit_hi, options.cabs_lo, options.cabs_hi, d_ri_atom, aux_atoms,
                    ri_ao_atoms, j_corr, c_cabs, s_ri, fop, cabs_ops[pid], &proj, &adj, blk,
                    fit_rot, raw_coul_rot, raw_f12_rot, raw_f12_sq_rot, raw_f12_over_rot,
                    raw_comm_rot, bf_i, bf_j, empty_vec, empty_vec, br_f12_i, br_f12_j, empty_vec,
                    empty_vec, br_ovr_i, br_ovr_j, empty_vec, empty_vec, cc_acc, lf12_arena, plan,
                    total_work, &ri_slice_cache, &ri_ao_basis, &v_slice_adj);
                commit_ri_pair_adj(i, j, diag, n_obs_ao, n_ri_ao, n_atoms, options.cabs_lo,
                                   options.cabs_hi, d_ri_atom, obs_ao_atoms, ri_ao_atoms, proj, adj,
                                   cc_acc);
                continue;
              }
              const std::vector<double> gem_obs =
                  run_offdiag_fx ? gem_obs_pair[pid]
                                 : build_robust_df_pair_matrix_local(
                                       m_fit, n_ri, n_mo_full, 0, n_mo_full, 0, blk.fit_i, fj,
                                       blk.raw_f12_i, rf12_j, m_f12, total_work);
              const auto fg_obs = build_robust_df_pair_matrix_local(
                  m_fit, n_ri, n_mo_full, 0, n_mo_full, 0, blk.fit_i, fj, blk.raw_f12_over_i,
                  rf12_ovr_j, m_ovr, total_work);

              std::vector<double> raw_vir_pno, fit_vir_pno, raw_occ, fit_occ;
              build_pair_obs_v_slices(pid, raw_vir_pno, fit_vir_pno, raw_occ, fit_occ);

              std::vector<double> bar_fit_vir_pno(m_fit * r * n_mo_full, 0.0);
              std::vector<double> bar_raw_vir_pno(m_fit * r * n_mo_full, 0.0);
              std::vector<double> bar_fit_occ(m_fit * n_act * n_mo_full, 0.0);
              std::vector<double> bar_raw_occ(m_fit * n_act * n_mo_full, 0.0);
              std::vector<double> bar_gem_obs(mm, 0.0);
              std::vector<double> bar_fg_vv_pno(r * r, 0.0);
              std::vector<double> bar_fg_vo_pno(r * n_act, 0.0);
              std::vector<double> bar_fg_ov_pno(n_act * r, 0.0);

              auto run_v_vjp = [&](std::size_t nl, std::size_t nr, const std::vector<double>& f_l,
                                   const std::vector<double>& r_r, const std::vector<double>& bar_v,
                                   std::vector<double>& bar_fl, std::vector<double>& bar_rr,
                                   std::vector<double>& bar_fg) {
                vtile_aot::cc_f12_v_tile_vjp_Inputs vin{};
                vin.bar_v = bar_v.data();
                vin.fit_left = f_l.data();
                vin.geminal_obs = gem_obs.data();
                vin.raw_coulomb_right = r_r.data();
                const auto vout = vtile_aot::run_cc_f12_v_tile_vjp_cpu(
                    n_mo_full, m_fit, nl, nr, vin, vtile_arena.data(), vtile_arena.size(),
                    &detail::dispatch_smooth_gemm);
                total_work +=
                    vtile_aot::cc_f12_v_tile_vjp_contraction_work(n_mo_full, m_fit, nl, nr);
                for (std::size_t k = 0; k < m_fit * nl * n_mo_full; ++k) {
                  bar_fl[k] += vout.bar_fit_left[k];
                }
                for (std::size_t k = 0; k < m_fit * nr * n_mo_full; ++k) {
                  bar_rr[k] += vout.bar_raw_coulomb_right[k];
                }
                for (std::size_t k = 0; k < mm; ++k) bar_gem_obs[k] += vout.bar_geminal_obs[k];
                for (std::size_t k = 0; k < nl * nr; ++k) bar_fg[k] += vout.bar_geminal_coulomb[k];
              };

              run_v_vjp(r, r, fit_vir_pno, raw_vir_pno, bar_v_vv_pno[pid], bar_fit_vir_pno,
                        bar_raw_vir_pno, bar_fg_vv_pno);
              if (diag) {
                std::vector<double> bvo = bar_v_vo_pno[pid];
                for (std::size_t u = 0; u < r; ++u) {
                  for (std::size_t k = 0; k < n_act; ++k) {
                    bvo[u * n_act + k] += bar_v_ov_pno[pid][k * r + u];
                  }
                }
                run_v_vjp(r, n_act, fit_vir_pno, raw_occ, bvo, bar_fit_vir_pno, bar_raw_occ,
                          bar_fg_vo_pno);
              } else {
                run_v_vjp(r, n_act, fit_vir_pno, raw_occ, bar_v_vo_pno[pid], bar_fit_vir_pno,
                          bar_raw_occ, bar_fg_vo_pno);
                run_v_vjp(n_act, r, fit_occ, raw_vir_pno, bar_v_ov_pno[pid], bar_fit_occ,
                          bar_raw_vir_pno, bar_fg_ov_pno);
              }

              // Pull back fit_{vir_pno,occ} -> fit_coul_obs_rot (global) or K_act * raw (local).
              if (fop.use_global_fit) {
                for (std::size_t q = 0; q < m_fit; ++q) {
                  double* dst_f = cc_acc.bar_fit_coul_obs_rot.data() + q * mm;
                  const double* src_f = fit_coul_obs_rot.data() + q * mm;
                  const double* bfv = bar_fit_vir_pno.data() + q * r * n_mo_full;
                  tensor::cpu_gemm('N', 'N', n_vir, n_mo_full, r, sp.q_pno.data(), bfv,
                                   dst_f + n_occ_full * n_mo_full, 1.0, 1.0, plan);
                  tensor::cpu_gemm('N', 'T', n_vir, r, n_mo_full, src_f + n_occ_full * n_mo_full,
                                   bfv, pno_adj.bar_q_pno[pid].data(), 1.0, 1.0, plan);
                  for (std::size_t k = 0; k < n_act; ++k) {
                    const double* bfo = bar_fit_occ.data() + (q * n_act + k) * n_mo_full;
                    double* drow = dst_f + active_occ[k] * n_mo_full;
                    for (std::size_t s = 0; s < n_mo_full; ++s) drow[s] += bfo[s];
                  }
                }
              } else {
                std::vector<double> bar_k_act(m_fit * m_fit, 0.0);
                tensor::cpu_gemm('N', 'T', m_fit, m_fit, r * n_mo_full, bar_fit_vir_pno.data(),
                                 raw_vir_pno.data(), bar_k_act.data(), 1.0, 0.0, plan);
                tensor::cpu_gemm('N', 'T', m_fit, m_fit, n_act * n_mo_full, bar_fit_occ.data(),
                                 raw_occ.data(), bar_k_act.data(), 1.0, 1.0, plan);
                tensor::cpu_gemm('T', 'N', m_fit, r * n_mo_full, m_fit, fop.k_fit_act.data(),
                                 bar_fit_vir_pno.data(), bar_raw_vir_pno.data(), 1.0, 1.0, plan);
                tensor::cpu_gemm('T', 'N', m_fit, n_act * n_mo_full, m_fit, fop.k_fit_act.data(),
                                 bar_fit_occ.data(), bar_raw_occ.data(), 1.0, 1.0, plan);
                std::vector<double> bar_w_aux(n_aux, 0.0);
                pullback_local_fit_pair_op(fop, j_corr, n_aux, options.fit_gamma, bar_k_act,
                                           cc_acc.bar_metric_corr_extra, bar_w_aux, plan);
                std::vector<double> bar_w_atom(n_atoms, 0.0);
                for (std::size_t p : fop.active_aux) bar_w_atom[aux_atoms[p]] += bar_w_aux[p];
                for (std::size_t a = 0; a < n_atoms; ++a) {
                  const double bwa = bar_w_atom[a];
                  if (bwa == 0.0) continue;
                  const double wi = w_fit_atom[i * n_atoms + a];
                  const double dwi = quintic_smoothstep_deriv(d_ri_atom[i * n_atoms + a],
                                                              options.fit_lo, options.fit_hi);
                  if (diag) {
                    cc_acc.bar_d_ri_atom[i * n_atoms + a] += bwa * 2.0 * (1.0 - wi) * dwi;
                  } else {
                    const double wj = w_fit_atom[j * n_atoms + a];
                    const double dwj = quintic_smoothstep_deriv(d_ri_atom[j * n_atoms + a],
                                                                options.fit_lo, options.fit_hi);
                    cc_acc.bar_d_ri_atom[i * n_atoms + a] += bwa * (1.0 - wj) * dwi;
                    cc_acc.bar_d_ri_atom[j * n_atoms + a] += bwa * (1.0 - wi) * dwj;
                  }
                }
              }

              // Pull back raw_{vir_pno,occ} -> raw_coul_obs_rot & bar_q_pno[pid].
              for (std::size_t q = 0; q < m_fit; ++q) {
                const std::size_t aux_idx = fop.use_global_fit ? q : fop.active_aux[q];
                double* dst_r = cc_acc.bar_raw_coul_obs_rot.data() + aux_idx * mm;
                const double* src_r = raw_coul_obs_rot.data() + aux_idx * mm;
                const double* brv = bar_raw_vir_pno.data() + q * r * n_mo_full;
                tensor::cpu_gemm('N', 'N', n_vir, n_mo_full, r, sp.q_pno.data(), brv,
                                 dst_r + n_occ_full * n_mo_full, 1.0, 1.0, plan);
                tensor::cpu_gemm('N', 'T', n_vir, r, n_mo_full, src_r + n_occ_full * n_mo_full, brv,
                                 pno_adj.bar_q_pno[pid].data(), 1.0, 1.0, plan);
                for (std::size_t k = 0; k < n_act; ++k) {
                  const double* bro = bar_raw_occ.data() + (q * n_act + k) * n_mo_full;
                  double* drow = dst_r + active_occ[k] * n_mo_full;
                  for (std::size_t s = 0; s < n_mo_full; ++s) drow[s] += bro[s];
                }
              }

              // Pull back bar_fg_{vv,vo,ov}_pno -> bar_fg_obs & bar_q_pno[pid].
              std::vector<double> bar_fg_obs(mm, 0.0);
              {
                std::vector<double> fg_vv_raw(vv, 0.0), fg_vo_raw(n_vir * n_act, 0.0),
                    fg_ov_raw(n_act * n_vir, 0.0);
                for (std::size_t a = 0; a < n_vir; ++a) {
                  std::copy_n(fg_obs.data() + vir_full[a] * n_mo_full + n_occ_full, n_vir,
                              fg_vv_raw.data() + a * n_vir);
                  for (std::size_t k = 0; k < n_act; ++k) {
                    fg_vo_raw[a * n_act + k] = fg_obs[vir_full[a] * n_mo_full + active_occ[k]];
                    if (!diag) {
                      fg_ov_raw[k * n_vir + a] = fg_obs[active_occ[k] * n_mo_full + vir_full[a]];
                    }
                  }
                }
                std::vector<double> tmp_vr(n_vir * r, 0.0), bfg_vv(vv, 0.0);
                tensor::cpu_gemm('N', 'N', n_vir, r, r, sp.q_pno.data(), bar_fg_vv_pno.data(),
                                 tmp_vr.data(), 1.0, 0.0, plan);
                tensor::cpu_gemm('N', 'T', n_vir, n_vir, r, tmp_vr.data(), sp.q_pno.data(),
                                 bfg_vv.data(), 1.0, 0.0, plan);
                for (std::size_t a = 0; a < n_vir; ++a) {
                  for (std::size_t b = 0; b < n_vir; ++b) {
                    bar_fg_obs[vir_full[a] * n_mo_full + vir_full[b]] += bfg_vv[a * n_vir + b];
                  }
                }
                std::vector<double> fgq(n_vir * r, 0.0), fgtq(n_vir * r, 0.0);
                tensor::cpu_gemm('N', 'N', n_vir, r, n_vir, fg_vv_raw.data(), sp.q_pno.data(),
                                 fgq.data(), 1.0, 0.0, plan);
                tensor::cpu_gemm('N', 'T', n_vir, r, r, fgq.data(), bar_fg_vv_pno.data(),
                                 pno_adj.bar_q_pno[pid].data(), 1.0, 1.0, plan);
                tensor::cpu_gemm('T', 'N', n_vir, r, n_vir, fg_vv_raw.data(), sp.q_pno.data(),
                                 fgtq.data(), 1.0, 0.0, plan);
                tensor::cpu_gemm('N', 'N', n_vir, r, r, fgtq.data(), bar_fg_vv_pno.data(),
                                 pno_adj.bar_q_pno[pid].data(), 1.0, 1.0, plan);

                std::vector<double> bfg_vo(n_vir * n_act, 0.0);
                tensor::cpu_gemm('N', 'N', n_vir, n_act, r, sp.q_pno.data(), bar_fg_vo_pno.data(),
                                 bfg_vo.data(), 1.0, 0.0, plan);
                for (std::size_t a = 0; a < n_vir; ++a) {
                  for (std::size_t k = 0; k < n_act; ++k) {
                    bar_fg_obs[vir_full[a] * n_mo_full + active_occ[k]] += bfg_vo[a * n_act + k];
                  }
                }
                tensor::cpu_gemm('N', 'T', n_vir, r, n_act, fg_vo_raw.data(), bar_fg_vo_pno.data(),
                                 pno_adj.bar_q_pno[pid].data(), 1.0, 1.0, plan);
                if (!diag) {
                  std::vector<double> bfg_ov(n_act * n_vir, 0.0);
                  tensor::cpu_gemm('N', 'T', n_act, n_vir, r, bar_fg_ov_pno.data(), sp.q_pno.data(),
                                   bfg_ov.data(), 1.0, 0.0, plan);
                  for (std::size_t k = 0; k < n_act; ++k) {
                    for (std::size_t a = 0; a < n_vir; ++a) {
                      bar_fg_obs[active_occ[k] * n_mo_full + vir_full[a]] += bfg_ov[k * n_vir + a];
                    }
                  }
                  tensor::cpu_gemm('T', 'N', n_vir, r, n_act, fg_ov_raw.data(),
                                   bar_fg_ov_pno.data(), pno_adj.bar_q_pno[pid].data(), 1.0, 1.0,
                                   plan);
                }
              }

              std::vector<double> bf_i(m_fit * n_ri, 0.0), bf_j(diag ? 0 : m_fit * n_ri, 0.0);
              std::vector<double> br_f12_i(m_fit * n_ri, 0.0),
                  br_f12_j(diag ? 0 : m_fit * n_ri, 0.0);
              std::vector<double> br_ovr_i(m_fit * n_ri, 0.0),
                  br_ovr_j(diag ? 0 : m_fit * n_ri, 0.0);
              pullback_robust_df_pair_matrix_local(
                  m_fit, n_ri, n_mo_full, 0, n_mo_full, 0, bar_gem_obs, blk.fit_i, fj,
                  blk.raw_f12_i, rf12_j, m_f12, bf_i, diag ? bf_i : bf_j, br_f12_i,
                  diag ? br_f12_i : br_f12_j, bm_f12, total_work);
              pullback_robust_df_pair_matrix_local(
                  m_fit, n_ri, n_mo_full, 0, n_mo_full, 0, bar_fg_obs, blk.fit_i, fj,
                  blk.raw_f12_over_i, rf12_ovr_j, m_ovr, bf_i, diag ? bf_i : bf_j, br_ovr_i,
                  diag ? br_ovr_i : br_ovr_j, bm_ovr, total_work);
              if (!fop.use_global_fit) {
                scatter_aux_submatrix_add(bar_m_f12_sub.data(), fop, n_aux, cc_acc.bar_metric_f12);
                scatter_aux_submatrix_add(bar_m_ovr_sub.data(), fop, n_aux,
                                          cc_acc.bar_metric_f12_ovr);
              }
              const std::vector<double> empty_vec;
              pullback_pair_projected_blocks(
                  i, j, active_occ[i], active_occ[j], diag, n_aux, n_mo_full, n_cabs, n_ri_ao,
                  n_atoms, occ_dim_lf, vir_dim_lf, options.fit_gamma, options.fit_lo,
                  options.fit_hi, options.cabs_lo, options.cabs_hi, d_ri_atom, aux_atoms,
                  ri_ao_atoms, j_corr, c_cabs, s_ri, fop, cabs_ops[pid], nullptr, nullptr, blk,
                  fit_rot, raw_coul_rot, raw_f12_rot, raw_f12_sq_rot, raw_f12_over_rot,
                  raw_comm_rot, bf_i, bf_j, empty_vec, empty_vec, br_f12_i, br_f12_j, empty_vec,
                  empty_vec, br_ovr_i, br_ovr_j, empty_vec, empty_vec, cc_acc, lf12_arena, plan,
                  total_work);
            }
          }
          if (use_pair_compressed_ri) {
            const std::vector<std::vector<double>>* fam_ptrs[6] = {
                any_global_fit_ri ? &fit_rot : nullptr,
                &raw_coul_rot,
                &raw_f12_rot,
                &raw_f12_sq_rot,
                &raw_f12_over_rot,
                &raw_comm_rot};
            std::vector<std::vector<double>>* acc_fam_ptrs[6] = {
                &cc_acc.bar_fit_rot,    &cc_acc.bar_raw_coul_rot, &cc_acc.bar_raw_f12_rot,
                &cc_acc.bar_raw_f12_sq, &cc_acc.bar_raw_f12_ovr,  &cc_acc.bar_raw_comm};
            f12_proj_detail::flush_ri_slice_ao_adj(
                v_slice_adj, ri_slice_cache, ri_ao_basis, fam_ptrs, acc_fam_ptrs,
                cc_acc.bar_u_occ_ri, cc_acc.bar_u_vir_ri, cc_acc.bar_u_cabs_ri, plan, total_work);
          }
        }

        // Pull back bar_rhs_pno, bar_c_eff_pno (br2), bar_delta_g_pno (br2), and bar_t0_pno.
        std::vector<double> bar_g_mp2_cc(oo * vv, 0.0);
        std::vector<double> bar_g_full_cc(oo * vv, 0.0);
        std::vector<std::vector<double>> bar_g_raw_extra_cc(use_pair_screened_lmp2 ? n_pairs : 0);
        std::vector<double> bar_c_eff_full(f12_cc_active ? (oo * vv) : 0, 0.0);
        std::vector<double> bar_t2_cc_init(oo * vv, 0.0);
        bool any_t0 = false;
        auto pullback_q_proj_vv = [&](std::size_t pid, const double* mat_vv,
                                      const std::vector<double>& bar_rr, double* bar_mat_ij,
                                      double* bar_mat_ji) {
          const auto& sp = sp_pairs[pid];
          const std::size_t r = sp.r_pno;
          std::vector<double> tmp_vr(n_vir * r, 0.0), b_full(vv, 0.0);
          tensor::cpu_gemm('N', 'N', n_vir, r, r, sp.q_pno.data(), bar_rr.data(), tmp_vr.data(),
                           1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'T', n_vir, n_vir, r, tmp_vr.data(), sp.q_pno.data(), b_full.data(),
                           1.0, 0.0, plan);
          if (sp.i == sp.j) {
            for (std::size_t k = 0; k < vv; ++k) bar_mat_ij[k] += b_full[k];
          } else {
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                bar_mat_ij[a * n_vir + b] += 0.5 * b_full[a * n_vir + b];
                bar_mat_ji[b * n_vir + a] += 0.5 * b_full[a * n_vir + b];
              }
            }
          }
          std::vector<double> mq(n_vir * r, 0.0), mtq(n_vir * r, 0.0);
          tensor::cpu_gemm('N', 'N', n_vir, r, n_vir, mat_vv, sp.q_pno.data(), mq.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', 'T', n_vir, r, r, mq.data(), bar_rr.data(),
                           pno_adj.bar_q_pno[pid].data(), 1.0, 1.0, plan);
          tensor::cpu_gemm('T', 'N', n_vir, r, n_vir, mat_vv, sp.q_pno.data(), mtq.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('N', 'N', n_vir, r, r, mtq.data(), bar_rr.data(),
                           pno_adj.bar_q_pno[pid].data(), 1.0, 1.0, plan);
        };
        for (std::size_t pid = 0; pid < n_pairs; ++pid) {
          const auto& sp = sp_pairs[pid];
          const std::size_t r = sp.r_pno;
          if (r == 0) continue;
          const std::size_t ij = sp.i * n_act + sp.j;
          const std::size_t ji = sp.j * n_act + sp.i;
          pullback_q_proj_vv(pid, rhs_cc_mp2.data() + ij * vv, bar_rhs_pno[pid],
                             bar_g_mp2_cc.data() + ij * vv, bar_g_mp2_cc.data() + ji * vv);
          if (f12_cc_active) {
            // rhs_cc_mp2 = g_mp2 + c_eff_full -> also add bar_rhs_pno lift into bar_c_eff_full!
            std::vector<double> tmp_vr(n_vir * r, 0.0), b_full(vv, 0.0);
            tensor::cpu_gemm('N', 'N', n_vir, r, r, sp.q_pno.data(), bar_rhs_pno[pid].data(),
                             tmp_vr.data(), 1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'T', n_vir, n_vir, r, tmp_vr.data(), sp.q_pno.data(),
                             b_full.data(), 1.0, 0.0, plan);
            if (sp.i == sp.j) {
              for (std::size_t k = 0; k < vv; ++k) bar_c_eff_full[ij * vv + k] += b_full[k];
            } else {
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  bar_c_eff_full[ij * vv + a * n_vir + b] += 0.5 * b_full[a * n_vir + b];
                  bar_c_eff_full[ji * vv + b * n_vir + a] += 0.5 * b_full[a * n_vir + b];
                }
              }
            }
            // And from r2_tot_pno += c_eff_pno:
            if (!c_eff_full.empty()) {
              pullback_q_proj_vv(pid, c_eff_full.data() + ij * vv, br2[pid],
                                 bar_c_eff_full.data() + ij * vv, bar_c_eff_full.data() + ji * vv);
            } else {
              std::vector<double> ce_ij(vv, 0.0);
              const double wp = w_pair[pid];
              const double* cs = c_sp_raw.data() + ij * vv;
              for (std::size_t k = 0; k < vv; ++k) ce_ij[k] = wp * cs[k];
              pullback_q_proj_vv(pid, ce_ij.data(), br2[pid], bar_c_eff_full.data() + ij * vv,
                                 bar_c_eff_full.data() + ji * vv);
            }
          }
          if (lo_vir_active || use_pair_screened_lmp2) {
            std::vector<double> dg_vv(vv, 0.0);
            const double* gmp = g_mp2.data() + ij * vv;
            const double* gfl =
                use_pair_screened_lmp2 ? g_raw_pair[pid].data() : (g_full.data() + ij * vv);
            for (std::size_t k = 0; k < vv; ++k) dg_vv[k] = gmp[k] - gfl[k];
            std::vector<double> tmp_vr(n_vir * r, 0.0), b_full(vv, 0.0);
            tensor::cpu_gemm('N', 'N', n_vir, r, r, sp.q_pno.data(), br2[pid].data(), tmp_vr.data(),
                             1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'T', n_vir, n_vir, r, tmp_vr.data(), sp.q_pno.data(),
                             b_full.data(), 1.0, 0.0, plan);
            if (use_pair_screened_lmp2) {
              bar_g_raw_extra_cc[pid].assign(vv, 0.0);
              for (std::size_t k = 0; k < vv; ++k) bar_g_raw_extra_cc[pid][k] -= b_full[k];
            }
            if (sp.i == sp.j) {
              for (std::size_t k = 0; k < vv; ++k) {
                bar_g_mp2_cc[ij * vv + k] += b_full[k];
                if (!use_pair_screened_lmp2) bar_g_full_cc[ij * vv + k] -= b_full[k];
              }
            } else {
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  bar_g_mp2_cc[ij * vv + a * n_vir + b] += 0.5 * b_full[a * n_vir + b];
                  bar_g_mp2_cc[ji * vv + b * n_vir + a] += 0.5 * b_full[a * n_vir + b];
                  if (!use_pair_screened_lmp2) {
                    bar_g_full_cc[ij * vv + a * n_vir + b] -= 0.5 * b_full[a * n_vir + b];
                    bar_g_full_cc[ji * vv + b * n_vir + a] -= 0.5 * b_full[a * n_vir + b];
                  }
                }
              }
            }
            std::vector<double> mq(n_vir * r, 0.0), mtq(n_vir * r, 0.0);
            tensor::cpu_gemm('N', 'N', n_vir, r, n_vir, dg_vv.data(), sp.q_pno.data(), mq.data(),
                             1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'T', n_vir, r, r, mq.data(), br2[pid].data(),
                             pno_adj.bar_q_pno[pid].data(), 1.0, 1.0, plan);
            tensor::cpu_gemm('T', 'N', n_vir, r, n_vir, dg_vv.data(), sp.q_pno.data(), mtq.data(),
                             1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'N', n_vir, r, r, mtq.data(), br2[pid].data(),
                             pno_adj.bar_q_pno[pid].data(), 1.0, 1.0, plan);
          }
          if (std::any_of(pno_adj.bar_t0_pno[pid].begin(), pno_adj.bar_t0_pno[pid].end(),
                          [](double v) { return v != 0.0; })) {
            any_t0 = true;
            pullback_q_proj_vv(pid, t2_cc_init.data() + ij * vv, pno_adj.bar_t0_pno[pid],
                               bar_t2_cc_init.data() + ij * vv, bar_t2_cc_init.data() + ji * vv);
          }
        }
        if (any_t0) {
          std::vector<double> z_t0 = solve_mp2_amplitudes(bar_t2_cc_init);
          for (std::size_t k = 0; k < oo * vv; ++k) {
            bar_g_mp2_cc[k] += z_t0[k];
            if (f12_cc_active) bar_c_eff_full[k] += z_t0[k];
          }
          accum_lmp2_operator_vjp(z_t0, t2_cc_init, cc_acc.bar_fock_rot, &bar_w_pair_cc);
        }
        if (f12_cc_active) {
          // Pull back bar_c_eff_full into (bar_c_raw_cc, bar_w_pair_cc, bar_w_lo_cc).
          std::vector<double> tmp_vv(vv, 0.0), b_cs(vv, 0.0), bp_raw(vv, 0.0);
          for (std::size_t i = 0; i < n_act; ++i) {
            for (std::size_t j = i; j < n_act; ++j) {
              const std::size_t pid = pair_id(i, j);
              const double wp = w_pair[pid];
              if (wp == 0.0) continue;
              const bool diag = (i == j);
              std::vector<double> by(vv, 0.0);
              bool nz = false;
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  const double v =
                      bar_c_eff_full[(i * n_act + j) * vv + a * n_vir + b] +
                      (diag ? 0.0 : bar_c_eff_full[(j * n_act + i) * vv + b * n_vir + a]);
                  by[a * n_vir + b] = v;
                  if (v != 0.0) nz = true;
                }
              }
              if (!nz) continue;
              const double* cs = c_sp_raw.data() + (i * n_act + j) * vv;
              if (!lo_vir_active) {
                double dw = 0.0;
                for (std::size_t k = 0; k < vv; ++k) {
                  dw += by[k] * cs[k];
                  b_cs[k] = wp * by[k];
                }
                bar_w_pair_cc[pid] += dw;
              } else {
                const auto& wl = w_lo_ref(pid);
                tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, wl.data(), cs, tmp_vv.data(), 1.0,
                                 0.0, plan);
                std::vector<double> wcs(vv, 0.0);
                tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp_vv.data(), wl.data(),
                                 wcs.data(), 1.0, 0.0, plan);
                double dw = 0.0;
                for (std::size_t k = 0; k < vv; ++k) dw += by[k] * wcs[k];
                bar_w_pair_cc[pid] += dw;
                tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, wl.data(), by.data(), tmp_vv.data(),
                                 1.0, 0.0, plan);
                tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp_vv.data(), wl.data(),
                                 b_cs.data(), wp, 0.0, plan);
                tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, cs, tmp_vv.data(), bp_raw.data(),
                                 wp, 0.0, plan);
                tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, by.data(), wl.data(), tmp_vv.data(),
                                 1.0, 0.0, plan);
                tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, tmp_vv.data(), cs, bp_raw.data(),
                                 wp, 1.0, plan);
                for (std::size_t a = 0; a < n_vir; ++a) {
                  for (std::size_t b = 0; b < n_vir; ++b) {
                    bar_w_lo_cc[pid][a * n_vir + b] +=
                        0.5 * (bp_raw[a * n_vir + b] + bp_raw[b * n_vir + a]);
                  }
                }
              }
              if (diag) {
                for (std::size_t k = 0; k < vv; ++k) bar_c_raw_cc[pid][k] += 0.5 * b_cs[k];
              } else {
                for (std::size_t a = 0; a < n_vir; ++a) {
                  for (std::size_t b = 0; b < n_vir; ++b) {
                    bar_c_raw_cc[pid][a * n_vir + b] +=
                        0.375 * b_cs[a * n_vir + b] + 0.125 * b_cs[b * n_vir + a];
                  }
                }
              }
            }
          }
        }

        // Exact symmetric eigendecomposition VJP of (bar_q_pno, bar_w_pno) -> bar_pair_dens_extra
        // (or compressed M_vir D_p M_vir pullback into bar_t2_seed + SmoothRiPairAdj).
        std::vector<std::vector<double>> bar_pair_dens_extra(
            (use_direct_pno_eigs && !use_compressed_pno) ? n_pairs : 0,
            (use_direct_pno_eigs && !use_compressed_pno) ? std::vector<double>(vv, 0.0)
                                                         : std::vector<double>{});
        std::vector<std::vector<double>> bar_w_cc_sp(
            use_wcc_eigs ? n_pairs : 0,
            use_wcc_eigs ? std::vector<double>(vv, 0.0) : std::vector<double>{});
        if (use_compressed_pno) {
          std::vector<double> bar_t2_seed(oo * vv, 0.0);
          bool any_seed = false;
          for (std::size_t i = 0; i < n_act; ++i) {
            for (std::size_t j = i; j < n_act; ++j) {
              const std::size_t pid = pair_id(i, j);
              const std::size_t r = sp_pairs[pid].r_pno;
              if (r == 0) continue;
              const auto& proj = pair_proj[pid];
              const auto& pv = proj.vir;
              const std::size_t rv = pv.r;
              if (rv == 0) continue;
              const auto& eig = pno_loc_eigs[pid];
              const auto& kept = sp_kept_cols[pid];
              const bool diag = (i == j);
              const double scale_p = diag ? 0.5 : 1.0;

              // R1: In-subspace bar_d_loc [rv, rv] from Q_vir^T * bar_q_pno and bar_w_pno.
              std::vector<double> bar_v_sub(rv * r, 0.0);
              if (pv.use_global) {
                bar_v_sub = pno_adj.bar_q_pno[pid];
              } else {
                tensor::cpu_gemm('T', 'N', rv, r, n_vir, pv.q_basis.data(),
                                 pno_adj.bar_q_pno[pid].data(), bar_v_sub.data(), 1.0, 0.0, plan);
              }
              std::vector<double> m_sub(rv * r, 0.0);
              tensor::cpu_gemm('T', 'N', rv, r, rv, eig.vectors.data(), bar_v_sub.data(),
                               m_sub.data(), 1.0, 0.0, plan);
              std::vector<double> m_full(rv * rv, 0.0);
              for (std::size_t q = 0; q < rv; ++q) {
                for (std::size_t u = 0; u < r; ++u) m_full[q * rv + kept[u]] = m_sub[q * r + u];
              }
              std::vector<double> gamma_mat(rv * rv, 0.0);
              for (std::size_t u = 0; u < r; ++u) {
                const std::size_t k = kept[u];
                gamma_mat[k * rv + k] =
                    pno_adj.bar_w_pno[pid][u] *
                    quintic_smoothstep_deriv(eig.values[k], options.pno_n_lo, options.pno_n_hi);
              }
              for (std::size_t q = 0; q < rv; ++q) {
                for (std::size_t p = q + 1; p < rv; ++p) {
                  const double de = eig.values[p] - eig.values[q];
                  if (std::abs(de) > 1.0e-14) {
                    const double val = (m_full[q * rv + p] - m_full[p * rv + q]) / (2.0 * de);
                    gamma_mat[q * rv + p] = val;
                    gamma_mat[p * rv + q] = val;
                  }
                }
              }
              std::vector<double> tmp_rv(rv * rv, 0.0), bar_d_loc(rv * rv, 0.0);
              tensor::cpu_gemm('N', 'N', rv, rv, rv, eig.vectors.data(), gamma_mat.data(),
                               tmp_rv.data(), 1.0, 0.0, plan);
              tensor::cpu_gemm('N', 'T', rv, rv, rv, tmp_rv.data(), eig.vectors.data(),
                               bar_d_loc.data(), 1.0, 0.0, plan);

              // R2: Pull back bar_D = L_p * bar_d_loc * L_p^T -> bar_t2_seed[(i, j)].
              const double* t_ptr = t2_seed.data() + (i * n_act + j) * vv;
              std::vector<double> b1(n_vir * rv, 0.0), b2(n_vir * rv, 0.0);
              if (pv.use_global) {
                std::copy_n(t_ptr, vv, b1.data());
                for (std::size_t a = 0; a < n_vir; ++a) {
                  for (std::size_t b = 0; b < n_vir; ++b) b2[a * n_vir + b] = t_ptr[b * n_vir + a];
                }
              } else {
                tensor::cpu_gemm('N', 'N', n_vir, rv, n_vir, t_ptr, pv.q_basis.data(), b1.data(),
                                 1.0, 0.0, plan);
                tensor::cpu_gemm('T', 'N', n_vir, rv, n_vir, t_ptr, pv.q_basis.data(), b2.data(),
                                 1.0, 0.0, plan);
              }
              std::vector<double> b1_t(n_vir * rv, 0.0), b2_t(n_vir * rv, 0.0);
              for (std::size_t k = 0; k < n_vir * rv; ++k) {
                b1_t[k] = 2.0 * b1[k] - b2[k];
                b2_t[k] = 2.0 * b2[k] - b1[k];
              }
              std::vector<double> a1_t(n_vir * rv, 0.0), a2_t(n_vir * rv, 0.0);
              if (pv.use_global) {
                a1_t = b1_t;
                a2_t = b2_t;
              } else {
                for (std::size_t a = 0; a < n_vir; ++a) {
                  for (std::size_t u = 0; u < rv; ++u) {
                    a1_t[a * rv + u] = b1_t[a * rv + u] * pv.lam[u];
                    a2_t[a * rv + u] = b2_t[a * rv + u] * pv.lam[u];
                  }
                }
              }
              std::vector<double> bar_a1(n_vir * rv, 0.0), bar_a2(n_vir * rv, 0.0);
              tensor::cpu_gemm('N', 'N', n_vir, rv, rv, a1_t.data(), bar_d_loc.data(),
                               bar_a1.data(), 2.0 * scale_p, 0.0, plan);
              tensor::cpu_gemm('N', 'N', n_vir, rv, rv, a2_t.data(), bar_d_loc.data(),
                               bar_a2.data(), 2.0 * scale_p, 0.0, plan);
              std::vector<double> bt(vv, 0.0);
              if (pv.use_global) {
                for (std::size_t a = 0; a < n_vir; ++a) {
                  for (std::size_t b = 0; b < n_vir; ++b) {
                    bt[a * n_vir + b] = bar_a1[a * n_vir + b] + bar_a2[b * n_vir + a];
                  }
                }
              } else {
                std::vector<double> l_mat(n_vir * rv, 0.0);
                for (std::size_t a = 0; a < n_vir; ++a) {
                  for (std::size_t u = 0; u < rv; ++u) {
                    l_mat[a * rv + u] = pv.q_basis[a * rv + u] * pv.lam[u];
                  }
                }
                tensor::cpu_gemm('N', 'T', n_vir, n_vir, rv, bar_a1.data(), l_mat.data(), bt.data(),
                                 1.0, 0.0, plan);
                tensor::cpu_gemm('N', 'T', n_vir, n_vir, rv, l_mat.data(), bar_a2.data(), bt.data(),
                                 1.0, 1.0, plan);
              }
              any_seed = true;
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  const double v = bt[a * n_vir + b];
                  if (diag) {
                    bar_t2_seed[(i * n_act + i) * vv + a * n_vir + b] += v;
                  } else {
                    bar_t2_seed[(i * n_act + j) * vv + a * n_vir + b] += 0.5 * v;
                    bar_t2_seed[(j * n_act + i) * vv + b * n_vir + a] += 0.5 * v;
                  }
                }
              }

              // R3: Pull back M_vir = U_act^T diag(w_obs) U_act cotangent (parallel + Q_perp).
              if (!pv.use_global && !pv.active_ao.empty()) {
                // Y = Q_vir * (bar_d_loc * diag(lam)) + 0.5 * sum_u (bar_q_perp_u / n_k) * (v_k *
                // lam)^T
                std::vector<double> bd_lam(rv * rv, 0.0);
                for (std::size_t p = 0; p < rv; ++p) {
                  for (std::size_t q = 0; q < rv; ++q) {
                    bd_lam[p * rv + q] = bar_d_loc[p * rv + q] * pv.lam[q];
                  }
                }
                std::vector<double> y_mat(n_vir * rv, 0.0);
                tensor::cpu_gemm('N', 'N', n_vir, rv, rv, pv.q_basis.data(), bd_lam.data(),
                                 y_mat.data(), 1.0, 0.0, plan);
                // bar_q_perp = bar_q_pno - Q_vir * bar_v_sub [n_vir, r].
                std::vector<double> bq_perp = pno_adj.bar_q_pno[pid];
                tensor::cpu_gemm('N', 'N', n_vir, r, rv, pv.q_basis.data(), bar_v_sub.data(),
                                 bq_perp.data(), -1.0, 1.0, plan);
                std::vector<double> vl_scaled(r * rv, 0.0);
                for (std::size_t u = 0; u < r; ++u) {
                  const std::size_t k = kept[u];
                  const double nk = eig.values[k];
                  if (nk <= 1.0e-15) continue;
                  const double fac = 0.5 / nk;
                  for (std::size_t q = 0; q < rv; ++q) {
                    vl_scaled[u * rv + q] = fac * eig.vectors[q * rv + k] * pv.lam[q];
                  }
                }
                tensor::cpu_gemm('N', 'N', n_vir, rv, r, bq_perp.data(), vl_scaled.data(),
                                 y_mat.data(), 1.0, 1.0, plan);

                // Z = D_p * Q_vir = scale_p * (T * B2_tilde + T^T * B1_tilde) [n_vir, rv].
                std::vector<double> z_mat(n_vir * rv, 0.0);
                tensor::cpu_gemm('N', 'N', n_vir, rv, n_vir, t_ptr, b2_t.data(), z_mat.data(),
                                 scale_p, 0.0, plan);
                tensor::cpu_gemm('T', 'N', n_vir, rv, n_vir, t_ptr, b1_t.data(), z_mat.data(),
                                 scale_p, 1.0, plan);

                // bar_M = Y * Z^T + Z * Y^T -> u_bar_vir += (U_act * Y) * Z^T + (U_act * Z) * Y^T.
                const std::size_t d_v = pv.active_ao.size();
                SmoothRiPairAdj pno_ri_adj(proj);
                std::vector<double> uy(d_v * rv, 0.0), uz(d_v * rv, 0.0);
                tensor::cpu_gemm('N', 'N', d_v, rv, n_vir, pv.u_act.data(), y_mat.data(), uy.data(),
                                 1.0, 0.0, plan);
                tensor::cpu_gemm('N', 'N', d_v, rv, n_vir, pv.u_act.data(), z_mat.data(), uz.data(),
                                 1.0, 0.0, plan);
                tensor::cpu_gemm('N', 'T', d_v, n_vir, rv, uy.data(), z_mat.data(),
                                 pno_ri_adj.u_bar_vir.data(), 1.0, 1.0, plan);
                tensor::cpu_gemm('N', 'T', d_v, n_vir, rv, uz.data(), y_mat.data(),
                                 pno_ri_adj.u_bar_vir.data(), 1.0, 1.0, plan);
                commit_ri_pair_adj(i, j, diag, n_obs_ao, n_ri_ao, n_atoms, options.cabs_lo,
                                   options.cabs_hi, d_ri_atom, obs_ao_atoms, ri_ao_atoms, proj,
                                   pno_ri_adj, cc_acc);
              }
            }
          }
          if (any_seed) {
            std::vector<double> z_seed = solve_mp2_amplitudes(bar_t2_seed);
            for (const auto& [i, j] : active_pair_ij) {
              const std::size_t ij_off = (i * n_act + j) * vv;
              for (std::size_t ab = 0; ab < vv; ++ab)
                bar_g_mp2_cc[ij_off + ab] += z_seed[ij_off + ab];
              if (i != j) {
                const std::size_t ji_off = (j * n_act + i) * vv;
                for (std::size_t ab = 0; ab < vv; ++ab) {
                  bar_g_mp2_cc[ji_off + ab] += z_seed[ji_off + ab];
                }
              }
            }
            accum_lmp2_operator_vjp(z_seed, t2_seed, cc_acc.bar_fock_rot, &bar_w_pair_cc);
          }
        } else if (use_direct_pno_eigs || use_wcc_eigs) {
          for (std::size_t pid = 0; pid < n_pairs; ++pid) {
            const std::size_t r = sp_pairs[pid].r_pno;
            if (r == 0) continue;
            const auto& eig = use_direct_pno_eigs ? pno_eigs[pid] : w_cc_eigs[pid];
            const auto& kept = sp_kept_cols[pid];
            std::vector<double> m_full(vv, 0.0);
            // M[:, kept[u]] = V^T * bar_q_pno[:, u]
            std::vector<double> m_sub(n_vir * r, 0.0);
            tensor::cpu_gemm('T', 'N', n_vir, r, n_vir, eig.vectors.data(),
                             pno_adj.bar_q_pno[pid].data(), m_sub.data(), 1.0, 0.0, plan);
            for (std::size_t q = 0; q < n_vir; ++q) {
              for (std::size_t u = 0; u < r; ++u) {
                m_full[q * n_vir + kept[u]] = m_sub[q * r + u];
              }
            }
            std::vector<double> gamma_mat(vv, 0.0);
            for (std::size_t u = 0; u < r; ++u) {
              const std::size_t k = kept[u];
              const double bw = pno_adj.bar_w_pno[pid][u];
              gamma_mat[k * n_vir + k] =
                  use_direct_pno_eigs
                      ? (bw * quintic_smoothstep_deriv(eig.values[k], options.pno_n_lo,
                                                       options.pno_n_hi))
                      : bw;
            }
            for (std::size_t q = 0; q < n_vir; ++q) {
              for (std::size_t p = q + 1; p < n_vir; ++p) {
                const double de = eig.values[p] - eig.values[q];
                if (std::abs(de) > 1.0e-14) {
                  const double val = (m_full[q * n_vir + p] - m_full[p * n_vir + q]) / (2.0 * de);
                  gamma_mat[q * n_vir + p] = val;
                  gamma_mat[p * n_vir + q] = val;
                }
              }
            }
            std::vector<double> tmp_vv(vv, 0.0);
            tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, eig.vectors.data(), gamma_mat.data(),
                             tmp_vv.data(), 1.0, 0.0, plan);
            auto& dst_mat = use_direct_pno_eigs ? bar_pair_dens_extra[pid] : bar_w_cc_sp[pid];
            tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, tmp_vv.data(), eig.vectors.data(),
                             dst_mat.data(), 1.0, 0.0, plan);
          }
        }

        pullback_virtual_domains_and_seed(bar_g_mp2_cc, std::move(bar_w_lo_cc), bar_w_cc_sp,
                                          bar_pair_dens_extra, bar_g_full_cc, cc_acc,
                                          &bar_w_pair_cc);
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j = i; j < n_act; ++j) {
            const std::size_t pid = pair_id(i, j);
            accum_bar_w_pair_to_d_atom(i, j, pid, bar_w_pair_cc[pid], cc_acc);
          }
        }
        const std::size_t w_vtile_v1 = total_work;
        const double t_vtile_v_sec = elapsed_sec(t_vtile_v0, Clock::now());
        const auto t_gc_v0 = Clock::now();
        pullback_pair_g_and_c_slices(bar_g_full_cc, bar_c_raw_cc, {}, cc_acc, bar_g_raw_extra_cc);
        const std::size_t w_gc_v1 = total_work;
        const double t_gc_v_sec = elapsed_sec(t_gc_v0, Clock::now());

        const auto t_fcot0 = Clock::now();
        double cpl_sec = 0.0;
        const auto cc_cot = finalize_canonical_cotangents(
            cc_acc, state, fock_ri, exchange_ri, b_mo_corr, fit_coul_obs, raw_coul_obs, active_occ,
            n_act, n_atoms, n_ri_ao, obs_ao_atoms, l_act, s_l_act, u_loc, u_full, r_ri,
            localized_occupied, pm_res, plan, cpl_res_max,
            use_pair_compressed_ri ? &ri_proj_ctx : nullptr,
            ri_dom_ctx.active ? &ri_dom_ctx : nullptr, &cpl_sec);
        timing.reverse_ccsd_lambda_sec +=
            std::max(0.0, elapsed_sec(t_rcc0, Clock::now()) - cpl_sec);
        timing.reverse_cphf_sec += cpl_sec;
        (void)w_lam0;
        (void)w_lam1;
        (void)w_fin1;
        (void)w_vtile_v1;
        (void)w_gc_v1;
        (void)t_lam_sec;
        (void)t_vtile_v_sec;
        (void)t_gc_v_sec;
        (void)t_fcot0;
        const auto t_cphf = Clock::now();
        delta_ccsd_f12b_forces = session.pullback_forces(cc_cot, mean_field_work);
        timing.reverse_cphf_sec += elapsed_sec(t_cphf, Clock::now());
      }
    } else {
      const auto t_cc0 = Clock::now();
      // 8a. Build rotated-frame RCCSD integrals, overriding ovov/ovvo with pair-local g_mp2 so
      // MP2-F12 and CCSD-F12b share the identical pair-local Coulomb fitting and low-order virtual
      // domains.
      std::vector<double> g_foo(oo, 0.0), g_fov(ov, 0.0), g_fvv(vv, 0.0);
      for (std::size_t i = 0; i < n_act; ++i) {
        for (std::size_t j = 0; j < n_act; ++j) g_foo[i * n_act + j] = f_oo_act[i * n_act + j];
        for (std::size_t a = 0; a < n_vir; ++a) {
          g_fov[i * n_vir + a] = fock_rot[active_occ[i] * n_ri + vir_full[a]];
        }
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          g_fvv[a * n_vir + b] = fock_rot[vir_full[a] * n_ri + vir_full[b]];
        }
      }
      std::vector<double> b_oo(n_aux * oo, 0.0), b_ov(n_aux * ov, 0.0), b_vv(n_aux * vv, 0.0);
      for (std::size_t p = 0; p < n_aux; ++p) {
        const double* bp = b_mo_rot.data() + p * n_mo_full * n_mo_full;
        for (std::size_t i = 0; i < n_act; ++i) {
          const std::size_t i_f = active_occ[i];
          for (std::size_t j = 0; j < n_act; ++j) {
            b_oo[(p * n_act + i) * n_act + j] = bp[i_f * n_mo_full + active_occ[j]];
          }
          std::copy_n(bp + i_f * n_mo_full + n_occ_full, n_vir,
                      b_ov.data() + (p * n_act + i) * n_vir);
        }
        for (std::size_t a = 0; a < n_vir; ++a) {
          std::copy_n(bp + (n_occ_full + a) * n_mo_full + n_occ_full, n_vir,
                      b_vv.data() + (p * n_vir + a) * n_vir);
        }
      }
      std::vector<double> g_ovov(ov * ov, 0.0), g_ovvo(ov * ov, 0.0);
      for (std::size_t i = 0; i < n_act; ++i) {
        for (std::size_t j = 0; j < n_act; ++j) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const double val = g_mp2[(i * n_act + j) * vv + a * n_vir + b];
              g_ovov[(i * n_vir + a) * ov + (j * n_vir + b)] = val;
              g_ovvo[((i * n_vir + a) * n_vir + b) * n_act + j] = val;
            }
          }
        }
      }
      std::vector<double> g_oovv(oo * vv, 0.0), g_ovoo(ov * oo, 0.0), g_oooo(oo * oo, 0.0);
      if (n_aux > 0) {
        tensor::cpu_gemm('T', 'N', oo, vv, n_aux, b_oo.data(), b_vv.data(), g_oovv.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('T', 'N', ov, oo, n_aux, b_ov.data(), b_oo.data(), g_ovoo.data(), 1.0, 0.0,
                         plan);
        tensor::cpu_gemm('T', 'N', oo, oo, n_aux, b_oo.data(), b_oo.data(), g_oooo.data(), 1.0, 0.0,
                         plan);
      }

      // 8b. Build pair-local projected V_vv, V_vo, V_ov blocks via compiler-owned `cc_f12_v_tile`.
      namespace vtile_aot = generativeqc::f12::cc_v_tile_generated;
      const std::size_t tile_v = std::max<std::size_t>(1, options.v_tile_size);
      const std::size_t max_tile_dim =
          std::max<std::size_t>(1, std::min(tile_v, std::max(n_vir, n_act)));
      std::size_t vtile_arena_sz = 0;
      if (f12_cc_active) {
        vtile_arena_sz =
            vtile_aot::cc_f12_v_tile_arena_elements(n_mo_full, n_aux, max_tile_dim, max_tile_dim);
        if (options.compute_forces) {
          vtile_arena_sz =
              std::max(vtile_arena_sz, vtile_aot::cc_f12_v_tile_vjp_arena_elements(
                                           n_mo_full, n_aux, max_tile_dim, max_tile_dim));
        }
      }
      std::vector<double> vtile_arena(vtile_arena_sz, 0.0);

      auto eval_projected_v_block = [&](const std::vector<double>& gem_obs,
                                        const std::vector<double>& fg_obs,
                                        const std::vector<std::size_t>& left_idx,
                                        const std::vector<std::size_t>& right_idx) {
        const std::size_t nl = left_idx.size();
        const std::size_t nr = right_idx.size();
        std::vector<double> v_block(nl * nr, 0.0);
        for (std::size_t a0 = 0; a0 < nl; a0 += tile_v) {
          const std::size_t left = std::min(tile_v, nl - a0);
          std::vector<double> fit_left(n_aux * left * n_mo_full, 0.0);
          for (std::size_t p = 0; p < n_aux; ++p) {
            for (std::size_t al = 0; al < left; ++al) {
              std::copy_n(fit_coul_obs_rot.data() + (p * n_mo_full + left_idx[a0 + al]) * n_mo_full,
                          n_mo_full, fit_left.data() + (p * left + al) * n_mo_full);
            }
          }
          for (std::size_t b0 = 0; b0 < nr; b0 += tile_v) {
            const std::size_t right = std::min(tile_v, nr - b0);
            std::vector<double> raw_right(n_aux * right * n_mo_full, 0.0);
            for (std::size_t p = 0; p < n_aux; ++p) {
              for (std::size_t bl = 0; bl < right; ++bl) {
                std::copy_n(
                    raw_coul_obs_rot.data() + (p * n_mo_full + right_idx[b0 + bl]) * n_mo_full,
                    n_mo_full, raw_right.data() + (p * right + bl) * n_mo_full);
              }
            }
            std::vector<double> fg_tile(left * right, 0.0);
            for (std::size_t al = 0; al < left; ++al) {
              for (std::size_t bl = 0; bl < right; ++bl) {
                fg_tile[al * right + bl] =
                    fg_obs[left_idx[a0 + al] * n_mo_full + right_idx[b0 + bl]];
              }
            }
            vtile_aot::cc_f12_v_tile_Inputs vin{};
            vin.fit_left = fit_left.data();
            vin.geminal_coulomb = fg_tile.data();
            vin.geminal_obs = gem_obs.data();
            vin.raw_coulomb_right = raw_right.data();
            const auto vout = vtile_aot::run_cc_f12_v_tile_cpu(
                n_mo_full, n_aux, left, right, vin, vtile_arena.data(), vtile_arena.size(),
                &detail::dispatch_smooth_gemm);
            total_work += vtile_aot::cc_f12_v_tile_contraction_work(n_mo_full, n_aux, left, right);
            for (std::size_t al = 0; al < left; ++al) {
              for (std::size_t bl = 0; bl < right; ++bl) {
                v_block[(a0 + al) * nr + (b0 + bl)] = vout.v[al * right + bl];
              }
            }
          }
        }
        return v_block;
      };

      std::vector<std::vector<double>> v_vv_raw(n_pairs);
      std::vector<std::vector<double>> v_vo_raw(n_pairs);
      std::vector<std::vector<double>> v_ov_raw(n_pairs);
      if (f12_cc_active) {
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j = i; j < n_act; ++j) {
            const std::size_t pid = pair_id(i, j);
            const bool diag = (i == j);
            const auto& blk = pair_blocks[pid];
            const auto& fop = fit_ops[pid];
            const std::size_t m_fit = blk.m_aux;
            if (!blk.has_f12_blocks || m_fit == 0) continue;
            const auto& fj = diag ? blk.fit_i : blk.fit_j;
            const auto& rf12_j = diag ? blk.raw_f12_i : blk.raw_f12_j;
            const auto& rf12_ovr_j = diag ? blk.raw_f12_over_i : blk.raw_f12_over_j;
            const std::vector<double> m_f12_buf =
                (fop.use_global_fit || run_offdiag_fx)
                    ? std::vector<double>{}
                    : gather_aux_submatrix(state.metric_f12, n_aux, fop);
            const std::vector<double> m_ovr_buf =
                fop.use_global_fit
                    ? std::vector<double>{}
                    : gather_aux_submatrix(state.metric_f12_over_coulomb, n_aux, fop);
            const auto& m_f12 = fop.use_global_fit ? state.metric_f12 : m_f12_buf;
            const auto& m_ovr = fop.use_global_fit ? state.metric_f12_over_coulomb : m_ovr_buf;
            const std::vector<double> gem_obs =
                run_offdiag_fx ? gem_obs_pair[pid]
                               : build_robust_df_pair_matrix_local(
                                     m_fit, n_ri, n_mo_full, 0, n_mo_full, 0, blk.fit_i, fj,
                                     blk.raw_f12_i, rf12_j, m_f12, total_work);
            const auto fg_obs = build_robust_df_pair_matrix_local(
                m_fit, n_ri, n_mo_full, 0, n_mo_full, 0, blk.fit_i, fj, blk.raw_f12_over_i,
                rf12_ovr_j, m_ovr, total_work);
            v_vv_raw[pid] = eval_projected_v_block(gem_obs, fg_obs, vir_full, vir_full);
            v_vo_raw[pid] = eval_projected_v_block(gem_obs, fg_obs, vir_full, active_occ);
            if (diag) {
              v_ov_raw[pid].assign(n_act * n_vir, 0.0);
              for (std::size_t k = 0; k < n_act; ++k) {
                for (std::size_t a = 0; a < n_vir; ++a) {
                  v_ov_raw[pid][k * n_vir + a] = v_vo_raw[pid][a * n_act + k];
                }
              }
            } else {
              v_ov_raw[pid] = eval_projected_v_block(gem_obs, fg_obs, active_occ, vir_full);
            }
          }
        }
      }

      // 8c. Compiler-owned RCCSD + smooth pair/PNO-weighted F12b residual evaluator and VJP.
      namespace core_aot = generativeqc::cc::df_rccsd_core_aot;
      std::vector<double> virt_arena(
          std::max({core_aot::df_rccsd_virtual_primal_arena_elements(n_act, n_vir),
                    core_aot::df_rccsd_virtual_amplitude_vjp_arena_elements(n_act, n_vir),
                    core_aot::df_rccsd_virtual_factor_vjp_arena_elements(n_act, n_vir)}),
          0.0);
      std::vector<double> core_arena(
          std::max({core_aot::df_rccsd_core_primal_arena_elements(n_act, n_vir),
                    core_aot::df_rccsd_core_rhs_arena_elements(n_act, n_vir),
                    core_aot::df_rccsd_core_transpose_arena_elements(n_act, n_vir),
                    core_aot::df_rccsd_core_parameter_foo_arena_elements(n_act, n_vir),
                    core_aot::df_rccsd_core_parameter_fov_arena_elements(n_act, n_vir),
                    core_aot::df_rccsd_core_parameter_fvv_arena_elements(n_act, n_vir),
                    core_aot::df_rccsd_core_parameter_ovov_arena_elements(n_act, n_vir),
                    core_aot::df_rccsd_core_parameter_ovvo_arena_elements(n_act, n_vir),
                    core_aot::df_rccsd_core_parameter_oovv_arena_elements(n_act, n_vir),
                    core_aot::df_rccsd_core_parameter_ovoo_arena_elements(n_act, n_vir),
                    core_aot::df_rccsd_core_parameter_oooo_arena_elements(n_act, n_vir)}),
          0.0);

      // Evaluate `r2_mp2_lin(t2)` [oo * vv] = rhs_cc_mp2 + A(F_oo, eps_v) * t2.
      const std::vector<double>& rhs_cc_mp2 = f12_cc_active ? rhs_mp2_f12 : g_mp2;
      const std::vector<double>& t2_cc_init = f12_cc_active ? t2_mp2_f12 : t2_mp2_ord;
      const double e_cc_mp2_base = f12_cc_active ? e_mp2_coupled : mp2_ord_energy;
      const std::vector<double> c_zero_vv(vv, 0.0);
      const bool use_singles_anchor = cc_vir_active;
      const bool need_doubles_anchor = options.enable_pair_screening || cc_vir_active;

      // Pre-eigendecompose diagonal single-orbital virtual projectors W_cc[i, i] for the
      // dimensionally consistent anchored singles preconditioner (#3621 §2b).
      std::vector<tensor::CpuSymmetricEigenResult> w_cc_diag_eigs(use_singles_anchor ? n_act : 0);
      std::vector<std::vector<double>> w_cc_diag_evir(
          use_singles_anchor ? n_act : 0, std::vector<double>(use_singles_anchor ? n_vir : 0, 0.0));
      if (use_singles_anchor) {
        for (std::size_t i = 0; i < n_act; ++i) {
          w_cc_diag_eigs[i] = tensor::cpu_symmetric_eigen(w_cc_ref(pair_id(i, i)), n_vir, plan);
          for (std::size_t p = 0; p < n_vir; ++p) {
            double ep = 0.0;
            for (std::size_t a = 0; a < n_vir; ++a) {
              const double v = w_cc_diag_eigs[i].vectors[a * n_vir + p];
              ep += v * v * eps_vir[a];
            }
            w_cc_diag_evir[i][p] = ep;
          }
        }
      }

      auto eval_r2_mp2_lin = [&](const std::vector<double>& t2_in) -> std::vector<double> {
        std::vector<double> out = rhs_cc_mp2;
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j = 0; j < n_act; ++j) {
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                const std::size_t idx = (i * n_act + j) * vv + a * n_vir + b;
                out[idx] += (eps_vir[a] + eps_vir[b]) * t2_in[idx];
              }
            }
            for (std::size_t k = 0; k < n_act; ++k) {
              const double fik = f_oo_act[i * n_act + k];
              const double fjk = f_oo_act[j * n_act + k];
              const double* tkj = t2_in.data() + (k * n_act + j) * vv;
              const double* tik = t2_in.data() + (i * n_act + k) * vv;
              double* dst = out.data() + (i * n_act + j) * vv;
              for (std::size_t ab = 0; ab < vv; ++ab) dst[ab] -= fik * tkj[ab] + fjk * tik[ab];
            }
          }
        }
        return out;
      };

      std::vector<double> act_sel_m(n_act, 0.0), act_sel_n(n_act, 0.0);
#if GENERATIVEQC_HAS_CUDA
      std::unique_ptr<f12::detail::RhfCcsdCudaEngine> dense_cc_cuda;
      auto release_dense_cc_cuda = [&]() {
        if (dense_cc_cuda == nullptr) return;
        if (cuda_ctx != nullptr) {
          auto merge_dense_tel = [&](const f12::detail::DenseCcsdCudaTelemetry& src,
                                     bool is_reverse) {
            auto* dst = is_reverse ? f12::cuda_ops::reverse_telemetry_mut(cuda_ctx)
                                   : f12::cuda_ops::forward_telemetry_mut(cuda_ctx);
            dst->batches += src.batches;
            dst->kernels += src.kernels;
            dst->flops += src.flops;
            dst->h2d_bytes += src.h2d_bytes;
            dst->d2h_bytes += src.d2h_bytes;
            dst->sync_count += src.sync_count;
            dst->h2d_sec += src.h2d_sec;
            dst->kernel_sec += src.kernel_sec;
            dst->d2h_sec += src.d2h_sec;
            dst->sync_sec += src.sync_sec;
          };
          merge_dense_tel(dense_cc_cuda->forward_telemetry(), /*is_reverse=*/false);
          merge_dense_tel(dense_cc_cuda->reverse_telemetry(), /*is_reverse=*/true);
        }
        dense_cc_cuda.reset();
      };
      if (cuda_ctx != nullptr) {
        f12::cuda_ops::release_scratch_cuda(cuda_ctx);
        const std::size_t mol_live = f12::cuda_ops::allocated_bytes_cuda(cuda_ctx);
        const std::size_t dense_int_elems = g_foo.size() + g_fov.size() + g_fvv.size() +
                                            g_oooo.size() + g_oovv.size() + g_ovoo.size() +
                                            g_ovov.size() + g_ovvo.size() + b_oo.size() +
                                            b_ov.size() + b_vv.size() + 1;
        const bool dense_forces = options.compute_forces;
        const std::size_t dense_work_elems =
            (dense_forces ? 3 : 2) * (ov + oo * vv) +
            std::max({core_aot::df_rccsd_virtual_primal_arena_elements(n_act, n_vir),
                      core_aot::df_rccsd_core_primal_arena_elements(n_act, n_vir),
                      dense_forces ? core_aot::df_rccsd_core_transpose_arena_elements(n_act, n_vir)
                                   : std::size_t{0},
                      dense_forces
                          ? core_aot::df_rccsd_virtual_amplitude_vjp_arena_elements(n_act, n_vir)
                          : std::size_t{0}});
        // RhfCcsdCudaEngine creates its own CudaContractionContext (default 4 MiB optional
        // workspace) + nonfinite audit flag. Only construct it when within the caller budget;
        // otherwise fall back to the exact bounded CPU dense-CC path.
        constexpr std::size_t kDenseEngineFixedBytes = (4ULL << 20) + sizeof(int);
        const std::size_t dense_est_bytes =
            (dense_int_elems + dense_work_elems) * sizeof(double) + kDenseEngineFixedBytes;
        const bool dense_fits = (options.device_memory_budget_bytes == 0) ||
                                (mol_live <= options.device_memory_budget_bytes &&
                                 dense_est_bytes <= options.device_memory_budget_bytes - mol_live);
        if (dense_fits) {
          const f12::detail::RccsdDfIntegralsView view{n_act,  n_vir,  n_aux,  g_foo,  g_fov,
                                                       g_fvv,  g_oooo, g_oovv, g_ovoo, g_ovov,
                                                       g_ovvo, b_oo,   b_ov,   b_vv};
          dense_cc_cuda = std::make_unique<f12::detail::RhfCcsdCudaEngine>(device_id, view);
        } else {
          dense_cc_used_cpu_fallback = true;
        }
      }
#endif
      auto eval_local_ccsd_f12_residual = [&](const std::vector<double>& t1_in,
                                              const std::vector<double>& t2_in, double& e_conv_out,
                                              std::vector<double>& r1_out,
                                              std::vector<double>& r2_out,
                                              std::vector<double>* r1_tot_save = nullptr,
                                              std::vector<double>* inc_r2_save = nullptr) {
        std::vector<double> r1_tot;
        std::vector<double> r2_tot;
#if GENERATIVEQC_HAS_CUDA
        if (dense_cc_cuda != nullptr) {
          dense_cc_cuda->eval_residuals(t1_in, t2_in, e_conv_out, r1_tot, r2_tot, total_work);
          f12::cuda_ops::record_external_peak_cuda(cuda_ctx,
                                                   f12::cuda_ops::allocated_bytes_cuda(cuda_ctx) +
                                                       dense_cc_cuda->peak_forward_device_bytes(),
                                                   /*is_reverse=*/false);
        } else
#endif
        {
          std::vector<double> df_s(ov, 0.0), df_d(oo * vv, 0.0);
          for (std::size_t q = 0; q < n_aux; ++q) {
            core_aot::df_rccsd_virtual_primal_Inputs vin{};
            vin.bov = b_ov.data() + q * ov;
            vin.bvv = b_vv.data() + q * vv;
            vin.t1 = t1_in.data();
            vin.t2 = t2_in.data();
            const auto vout = core_aot::run_df_rccsd_virtual_primal_cpu(
                n_act, n_vir, vin, virt_arena.data(), virt_arena.size(),
                &detail::dispatch_smooth_gemm);
            for (std::size_t k = 0; k < ov; ++k) df_s[k] += vout.df_virtual_singles[k];
            for (std::size_t k = 0; k < oo * vv; ++k) df_d[k] += vout.df_virtual_doubles[k];
          }
          total_work += n_aux * core_aot::df_rccsd_virtual_primal_contraction_work(n_act, n_vir);

          core_aot::df_rccsd_core_primal_Inputs cin{};
          cin.df_virtual_doubles = df_d.data();
          cin.df_virtual_singles = df_s.data();
          cin.foo = g_foo.data();
          cin.fov = g_fov.data();
          cin.fvv = g_fvv.data();
          cin.oooo = g_oooo.data();
          cin.oovv = g_oovv.data();
          cin.ovoo = g_ovoo.data();
          cin.ovov = g_ovov.data();
          cin.ovvo = g_ovvo.data();
          cin.t1 = t1_in.data();
          cin.t2 = t2_in.data();
          const auto cout = core_aot::run_df_rccsd_core_primal_cpu(
              n_act, n_vir, cin, core_arena.data(), core_arena.size(),
              &detail::dispatch_smooth_gemm);
          total_work += core_aot::df_rccsd_core_primal_contraction_work(n_act, n_vir);
          e_conv_out = *cout.correlation_energy;
          r1_tot.assign(cout.singles_residual, cout.singles_residual + ov);
          r2_tot.assign(cout.doubles_residual, cout.doubles_residual + oo * vv);
        }

        if (f12_cc_active) {
          // Add matched low-order C-coupling `c_eff_full` directly so it cancels cleanly from
          // `r2_tot - r2_lin` and guarantees exact zero ΔCCSD-F12b at `W_cc = 0`.
          for (std::size_t k = 0; k < oo * vv; ++k) r2_tot[k] += c_eff_full[k];
          for (std::size_t i = 0; i < n_act; ++i) {
            std::fill(act_sel_m.begin(), act_sel_m.end(), 0.0);
            act_sel_m[i] = 1.0;
            {
              const std::size_t pid = pair_id(i, i);
              lf12::pair_local_f12_res_diag_Inputs din{};
              din.fock_coupling_vv = c_zero_vv.data();
              din.p_vir = w_cc_ref(pid).data();
              din.select_m = act_sel_m.data();
              din.t1 = t1_in.data();
              din.v_ov = v_ov_raw[pid].data();
              din.v_vo = v_vo_raw[pid].data();
              din.v_vv = v_vv_raw[pid].data();
              din.w_pair = &w_pair[pid];
              const auto dout = lf12::run_pair_local_f12_res_diag_cpu(
                  n_aux, n_ri, n_mo_full, c_dim, n_act, n_vir, din, lf12_arena.data(),
                  lf12_arena.size(), &detail::dispatch_smooth_gemm);
              total_work += lf12::pair_local_f12_res_diag_contraction_work(n_aux, n_ri, n_mo_full,
                                                                           c_dim, n_act, n_vir);
              for (std::size_t a = 0; a < n_vir; ++a) r1_tot[i * n_vir + a] += dout.singles_m[a];
              for (std::size_t ab = 0; ab < vv; ++ab)
                r2_tot[(i * n_act + i) * vv + ab] += dout.doubles_mn[ab];
            }
            for (std::size_t j = i + 1; j < n_act; ++j) {
              const std::size_t pid = pair_id(i, j);
              if (w_pair[pid] == 0.0) continue;
              std::fill(act_sel_n.begin(), act_sel_n.end(), 0.0);
              act_sel_n[j] = 1.0;
              lf12::pair_local_f12_res_offdiag_Inputs oin{};
              oin.fock_coupling_vv = c_zero_vv.data();
              oin.p_vir = w_cc_ref(pid).data();
              oin.select_m = act_sel_m.data();
              oin.select_n = act_sel_n.data();
              oin.t1 = t1_in.data();
              oin.v_ov = v_ov_raw[pid].data();
              oin.v_vo = v_vo_raw[pid].data();
              oin.v_vv = v_vv_raw[pid].data();
              oin.w_pair = &w_pair[pid];
              const auto oout = lf12::run_pair_local_f12_res_offdiag_cpu(
                  n_aux, n_ri, n_mo_full, c_dim, n_act, n_vir, oin, lf12_arena.data(),
                  lf12_arena.size(), &detail::dispatch_smooth_gemm);
              total_work += lf12::pair_local_f12_res_offdiag_contraction_work(
                  n_aux, n_ri, n_mo_full, c_dim, n_act, n_vir);
              for (std::size_t a = 0; a < n_vir; ++a) {
                r1_tot[i * n_vir + a] += oout.singles_m[a];
                r1_tot[j * n_vir + a] += oout.singles_n[a];
              }
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  const double dv = oout.doubles_mn[a * n_vir + b];
                  r2_tot[(i * n_act + j) * vv + a * n_vir + b] += dv;
                  r2_tot[(j * n_act + i) * vv + b * n_vir + a] += dv;
                }
              }
            }
          }
        }

        // Dimensionally consistent anchored singles residual (#3621 §2b):
        //   R1_loc[i] = (I - W_cc[i,i]) * (kappa * T1[i]) + W_cc[i,i] * R1_tot[i] = 0
        // via compiler-generated `pair_local_f12_anchored_singles`.
        if (!use_singles_anchor) {
          r1_out = r1_tot;
        } else {
          r1_out.assign(ov, 0.0);
          for (std::size_t i = 0; i < n_act; ++i) {
            lf12::pair_local_f12_anchored_singles_Inputs sin{};
            sin.kappa = &options.kappa;
            sin.p_vir = w_cc_ref(pair_id(i, i)).data();
            sin.r1_tot_i = r1_tot.data() + i * n_vir;
            sin.t1_i = t1_in.data() + i * n_vir;
            const auto sout = lf12::run_pair_local_f12_anchored_singles_cpu(
                n_aux, n_ri, n_mo_full, c_dim, occ_dim_lf, n_vir, sin, lf12_arena.data(),
                lf12_arena.size(), &detail::dispatch_smooth_gemm);
            total_work += lf12::pair_local_f12_anchored_singles_contraction_work(
                n_aux, n_ri, n_mo_full, c_dim, occ_dim_lf, n_vir);
            std::copy_n(sout.r1_loc, n_vir, r1_out.data() + i * n_vir);
          }
        }
        if (r1_tot_save != nullptr) *r1_tot_save = std::move(r1_tot);
        // Smooth MP2-anchored local doubles residual:
        //   R2_loc[i,j] = r2_mp2_lin[i,j] + w_pair[p] * W_cc[p] (r2_tot[i,j] - r2_mp2_lin[i,j])
        //   W_cc[p].
        if (!need_doubles_anchor) {
          r2_out = std::move(r2_tot);
          if (inc_r2_save != nullptr) inc_r2_save->clear();
          return;
        }
        const std::vector<double> r2_lin = eval_r2_mp2_lin(t2_in);
        std::vector<double> inc_r2(oo * vv, 0.0);
        for (std::size_t k = 0; k < oo * vv; ++k) inc_r2[k] = r2_tot[k] - r2_lin[k];
        r2_out = r2_lin;
        std::vector<double> tmp_vv(vv, 0.0), proj_vv(vv, 0.0);
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j = 0; j < n_act; ++j) {
            const std::size_t pid = pair_id(i, j);
            const double wp = w_pair[pid];
            if (wp == 0.0) continue;
            const double* src = inc_r2.data() + (i * n_act + j) * vv;
            double* dst = r2_out.data() + (i * n_act + j) * vv;
            if (!cc_vir_active) {
              for (std::size_t ab = 0; ab < vv; ++ab) dst[ab] += wp * src[ab];
            } else {
              tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, w_cc_ref(pid).data(), src,
                               tmp_vv.data(), 1.0, 0.0, plan);
              tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp_vv.data(), w_cc_ref(pid).data(),
                               proj_vv.data(), wp, 0.0, plan);
              for (std::size_t ab = 0; ab < vv; ++ab) dst[ab] += proj_vv[ab];
            }
          }
        }
        if (inc_r2_save != nullptr) *inc_r2_save = std::move(inc_r2);
      };

      // Exact preconditioner step for arbitrary localized U_loc and anchored singles:
      // solves A_1 dt1 = -r1 and A_2 dt2 = -r2 in closed form (strictly positive-definite across
      // w_p in [0, 1] when singles anchoring is enabled).
      auto precondition_step = [&](const std::vector<double>& r1_in,
                                   const std::vector<double>& r2_in, std::vector<double>& dt1_out,
                                   std::vector<double>& dt2_out) {
        dt1_out.assign(ov, 0.0);
        if (use_singles_anchor) {
          std::vector<double> tmp_v(n_vir, 0.0);
          for (std::size_t i = 0; i < n_act; ++i) {
            const double f_ii = f_oo_act[i * n_act + i];
            tensor::cpu_gemv('T', n_vir, n_vir, w_cc_diag_eigs[i].vectors.data(),
                             r1_in.data() + i * n_vir, tmp_v.data(), 1.0, 0.0, plan);
            for (std::size_t p = 0; p < n_vir; ++p) {
              const double wp = std::clamp(w_cc_diag_eigs[i].values[p], 0.0, 1.0);
              const double gap = std::max(0.05, w_cc_diag_evir[i][p] - f_ii);
              tmp_v[p] = -tmp_v[p] / ((1.0 - wp) * options.kappa + wp * gap);
            }
            tensor::cpu_gemv('N', n_vir, n_vir, w_cc_diag_eigs[i].vectors.data(), tmp_v.data(),
                             dt1_out.data() + i * n_vir, 1.0, 0.0, plan);
          }
        } else if (!localized_occupied) {
          for (std::size_t i = 0; i < n_act; ++i) {
            for (std::size_t a = 0; a < n_vir; ++a) {
              dt1_out[i * n_vir + a] = r1_in[i * n_vir + a] / (eps_act[i] - eps_vir[a]);
            }
          }
        } else {
          std::vector<double> r1_can(ov, 0.0);
          tensor::cpu_gemm('N', 'N', n_act, n_vir, n_act, u_loc.data(), r1_in.data(), r1_can.data(),
                           1.0, 0.0, plan);
          for (std::size_t m = 0; m < n_act; ++m) {
            for (std::size_t a = 0; a < n_vir; ++a) {
              r1_can[m * n_vir + a] /= (eps_act[m] - eps_vir[a]);
            }
          }
          tensor::cpu_gemm('T', 'N', n_act, n_vir, n_act, u_loc.data(), r1_can.data(),
                           dt1_out.data(), 1.0, 0.0, plan);
        }
        dt2_out = solve_localized_mp2_amplitudes(n_act, n_vir, r2_in, u_loc, !localized_occupied,
                                                 eps_act, eps_vir, plan);
      };

      // 8d. Converge smooth local CCSD-F12b amplitudes with DIIS.
      std::vector<double> t1(ov, 0.0);
      std::vector<double> t2 = t2_cc_init;
      const double amp_tol = std::min(options.amplitude_tolerance, 1.0e-11);
      const double eng_tol = std::min(options.energy_tolerance, 1.0e-12);
      std::vector<std::vector<double>> diis_vecs, diis_errs;
      double prev_e = std::numeric_limits<double>::quiet_NaN();
      double e_cc_conv = 0.0;
      bool converged = false;
      std::vector<double> final_r1_tot;
      std::vector<double> final_inc_r2;

      for (std::size_t iter = 1; iter <= options.max_iterations; ++iter) {
        std::vector<double> r1, r2;
        eval_local_ccsd_f12_residual(t1, t2, e_cc_conv, r1, r2, &final_r1_tot, &final_inc_r2);
        double rsq = 0.0;
        for (double v : r1) rsq += v * v;
        for (double v : r2) rsq += v * v;
        ccsd_res_norm =
            std::sqrt(rsq / static_cast<double>(std::max<std::size_t>(1, ov + oo * vv)));
        const double de = std::isfinite(prev_e) ? std::abs(e_cc_conv - prev_e) : 1.0;
        prev_e = e_cc_conv;
        ccsd_iters = iter;
        if (ccsd_res_norm < amp_tol && de < eng_tol) {
          converged = true;
          break;
        }
        std::vector<double> dt1, dt2;
        precondition_step(r1, r2, dt1, dt2);
        for (std::size_t k = 0; k < ov; ++k) t1[k] += dt1[k];
        for (std::size_t k = 0; k < oo * vv; ++k) t2[k] += dt2[k];

        std::vector<double> svec(ov + oo * vv, 0.0), evec(ov + oo * vv, 0.0);
        std::copy(t1.begin(), t1.end(), svec.begin());
        std::copy(t2.begin(), t2.end(), svec.begin() + static_cast<std::ptrdiff_t>(ov));
        std::copy(dt1.begin(), dt1.end(), evec.begin());
        std::copy(dt2.begin(), dt2.end(), evec.begin() + static_cast<std::ptrdiff_t>(ov));
        if (diis_vecs.size() >= 8) {
          diis_vecs.erase(diis_vecs.begin());
          diis_errs.erase(diis_errs.begin());
        }
        diis_vecs.push_back(std::move(svec));
        diis_errs.push_back(std::move(evec));
        if (diis_vecs.size() >= 2) {
          detail::extrapolate_pulay_diis(diis_vecs, diis_errs, t1, t2, ov, oo * vv);
        }
      }
      if (!converged) {
        throw std::runtime_error(
            "compute_smooth_pair_local_f12_cpu: local CCSD-F12b failed to converge");
      }

      // 8e. Evaluate pair-local F12b C*t2 & back-coupling energies via compiler-generated AOT.
      double e_c_couple = 0.0;
      double e_v_s_couple = 0.0;
      std::vector<double> grad_t1(ov, 0.0), grad_t2(oo * vv, 0.0);
      std::vector<std::vector<double>> bar_c_raw_cc(n_pairs, std::vector<double>(vv, 0.0));
      std::vector<std::vector<double>> bar_v_vv_cc(n_pairs);
      std::vector<std::vector<double>> bar_v_vo_cc(n_pairs);
      std::vector<std::vector<double>> bar_v_ov_cc(n_pairs);
      std::vector<double> bar_w_pair_cc(n_pairs, 0.0);
      std::vector<std::vector<double>> bar_w_lo_cc(n_pairs, std::vector<double>(vv, 0.0));
      std::vector<std::vector<double>> bar_w_cc_cc(n_pairs, std::vector<double>(vv, 0.0));
      if (options.compute_forces && f12_cc_active) {
        for (std::size_t p = 0; p < n_pairs; ++p) {
          bar_v_vv_cc[p].assign(vv, 0.0);
          bar_v_vo_cc[p].assign(n_vir * n_act, 0.0);
          bar_v_ov_cc[p].assign(n_act * n_vir, 0.0);
        }
      }

      if (f12_cc_active) {
        std::vector<double> t1_1(n_vir, 0.0), v_ov_1(n_vir, 0.0), v_vo_1(n_vir, 0.0);
        std::vector<double> t1_2(2 * n_vir, 0.0), t2_2(4 * vv, 0.0);
        std::vector<double> v_ov_2(2 * n_vir, 0.0), v_vo_2(2 * n_vir, 0.0);
        const double bar_one = 1.0;
        const std::array<double, 1> bar_bc_1{0.5};
        const std::array<double, 4> bar_bc_2{0.0, 1.25, -0.25, 0.0};

        for (std::size_t i = 0; i < n_act; ++i) {
          // Diagonal (i, i)
          {
            const std::size_t pid = pair_id(i, i);
            lf12::pair_local_f12_c_energy_diag_Inputs cein{};
            cein.c_vv = c_raw[pid].data();
            cein.p_vir = w_lo_ref(pid).data();
            cein.t2_ij = t2.data() + (i * n_act + i) * vv;
            cein.w_pair = &w_pair[pid];
            const auto ceout = lf12::run_pair_local_f12_c_energy_diag_cpu(
                n_aux, n_ri, n_mo_full, c_dim, 1, n_vir, cein, lf12_arena.data(), lf12_arena.size(),
                &detail::dispatch_smooth_gemm);
            total_work += lf12::pair_local_f12_c_energy_diag_contraction_work(
                n_aux, n_ri, n_mo_full, c_dim, 1, n_vir);
            e_c_couple += ceout.energy[0];

            for (std::size_t a = 0; a < n_vir; ++a) {
              t1_1[a] = t1[i * n_vir + a];
              v_ov_1[a] = v_ov_raw[pid][i * n_vir + a];
              v_vo_1[a] = v_vo_raw[pid][a * n_act + i];
            }
            lf12::pair_local_f12b_back_coupling_Inputs bcin{};
            bcin.p_vir = w_cc_ref(pid).data();
            bcin.t1 = t1_1.data();
            bcin.t2 = t2.data() + (i * n_act + i) * vv;
            bcin.v_ov = v_ov_1.data();
            bcin.v_vo = v_vo_1.data();
            bcin.v_vv = v_vv_raw[pid].data();
            bcin.w_pair = &w_pair[pid];
            const auto bcout = lf12::run_pair_local_f12b_back_coupling_cpu(
                n_aux, n_ri, n_mo_full, c_dim, 1, n_vir, bcin, lf12_arena.data(), lf12_arena.size(),
                &detail::dispatch_smooth_gemm);
            total_work += lf12::pair_local_f12b_back_coupling_contraction_work(
                n_aux, n_ri, n_mo_full, c_dim, 1, n_vir);
            e_v_s_couple += 0.5 * bcout.back_coupling[0];

            if (options.compute_forces) {
              lf12::pair_local_f12_c_energy_diag_vjp_Inputs cvin{};
              cvin.bar_energy = &bar_one;
              cvin.c_vv = cein.c_vv;
              cvin.p_vir = cein.p_vir;
              cvin.t2_ij = cein.t2_ij;
              cvin.w_pair = cein.w_pair;
              const auto cvout = lf12::run_pair_local_f12_c_energy_diag_vjp_cpu(
                  n_aux, n_ri, n_mo_full, c_dim, 1, n_vir, cvin, lf12_arena.data(),
                  lf12_arena.size(), &detail::dispatch_smooth_gemm);
              total_work += lf12::pair_local_f12_c_energy_diag_vjp_contraction_work(
                  n_aux, n_ri, n_mo_full, c_dim, 1, n_vir);
              bar_w_pair_cc[pid] += cvout.bar_w_pair[0];
              for (std::size_t k = 0; k < vv; ++k) {
                bar_w_lo_cc[pid][k] += cvout.bar_p_vir[k];
                bar_c_raw_cc[pid][k] += cvout.bar_c_vv[k];
                grad_t2[(i * n_act + i) * vv + k] += cvout.bar_t2_ij[k];
              }

              lf12::pair_local_f12b_back_coupling_vjp_Inputs bvin{};
              bvin.bar_back_coupling = bar_bc_1.data();
              bvin.p_vir = bcin.p_vir;
              bvin.t1 = bcin.t1;
              bvin.t2 = bcin.t2;
              bvin.v_ov = bcin.v_ov;
              bvin.v_vo = bcin.v_vo;
              bvin.v_vv = bcin.v_vv;
              bvin.w_pair = bcin.w_pair;
              const auto bvout = lf12::run_pair_local_f12b_back_coupling_vjp_cpu(
                  n_aux, n_ri, n_mo_full, c_dim, 1, n_vir, bvin, lf12_arena.data(),
                  lf12_arena.size(), &detail::dispatch_smooth_gemm);
              total_work += lf12::pair_local_f12b_back_coupling_vjp_contraction_work(
                  n_aux, n_ri, n_mo_full, c_dim, 1, n_vir);
              bar_w_pair_cc[pid] += bvout.bar_w_pair[0];
              for (std::size_t k = 0; k < vv; ++k) {
                bar_w_cc_cc[pid][k] += bvout.bar_p_vir[k];
                bar_v_vv_cc[pid][k] += bvout.bar_v_vv[k];
              }
              for (std::size_t a = 0; a < n_vir; ++a) {
                grad_t1[i * n_vir + a] += bvout.bar_t1[a];
                bar_v_ov_cc[pid][i * n_vir + a] += bvout.bar_v_ov[a];
                bar_v_vo_cc[pid][a * n_act + i] += bvout.bar_v_vo[a];
              }
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  grad_t2[(i * n_act + i) * vv + a * n_vir + b] +=
                      0.5 * (bvout.bar_t2[a * n_vir + b] + bvout.bar_t2[b * n_vir + a]);
                }
              }
            }
          }

          // Off-diagonal (i < j)
          for (std::size_t j = i + 1; j < n_act; ++j) {
            const std::size_t pid = pair_id(i, j);
            if (w_pair[pid] == 0.0) continue;
            lf12::pair_local_f12_c_energy_offdiag_Inputs cein{};
            cein.c_vv = c_raw[pid].data();
            cein.p_vir = w_lo_ref(pid).data();
            cein.t2_ij = t2.data() + (i * n_act + j) * vv;
            cein.w_pair = &w_pair[pid];
            const auto ceout = lf12::run_pair_local_f12_c_energy_offdiag_cpu(
                n_aux, n_ri, n_mo_full, c_dim, 2, n_vir, cein, lf12_arena.data(), lf12_arena.size(),
                &detail::dispatch_smooth_gemm);
            total_work += lf12::pair_local_f12_c_energy_offdiag_contraction_work(
                n_aux, n_ri, n_mo_full, c_dim, 2, n_vir);
            e_c_couple += ceout.energy[0];

            const std::array<std::size_t, 2> loc{i, j};
            for (std::size_t p = 0; p < 2; ++p) {
              for (std::size_t a = 0; a < n_vir; ++a) {
                t1_2[p * n_vir + a] = t1[loc[p] * n_vir + a];
                v_ov_2[p * n_vir + a] = v_ov_raw[pid][loc[p] * n_vir + a];
                v_vo_2[a * 2 + p] = v_vo_raw[pid][a * n_act + loc[p]];
              }
            }
            std::fill(t2_2.begin(), t2_2.end(), 0.0);
            std::copy_n(t2.data() + (i * n_act + j) * vv, vv, t2_2.data() + 1 * vv);
            std::copy_n(t2.data() + (j * n_act + i) * vv, vv, t2_2.data() + 2 * vv);
            lf12::pair_local_f12b_back_coupling_Inputs obcin{};
            obcin.p_vir = w_cc_ref(pid).data();
            obcin.t1 = t1_2.data();
            obcin.t2 = t2_2.data();
            obcin.v_ov = v_ov_2.data();
            obcin.v_vo = v_vo_2.data();
            obcin.v_vv = v_vv_raw[pid].data();
            obcin.w_pair = &w_pair[pid];
            const auto obcout = lf12::run_pair_local_f12b_back_coupling_cpu(
                n_aux, n_ri, n_mo_full, c_dim, 2, n_vir, obcin, lf12_arena.data(),
                lf12_arena.size(), &detail::dispatch_smooth_gemm);
            total_work += lf12::pair_local_f12b_back_coupling_contraction_work(
                n_aux, n_ri, n_mo_full, c_dim, 2, n_vir);
            e_v_s_couple += 1.25 * obcout.back_coupling[1] - 0.25 * obcout.back_coupling[2];

            if (options.compute_forces) {
              lf12::pair_local_f12_c_energy_offdiag_vjp_Inputs cvin{};
              cvin.bar_energy = &bar_one;
              cvin.c_vv = cein.c_vv;
              cvin.p_vir = cein.p_vir;
              cvin.t2_ij = cein.t2_ij;
              cvin.w_pair = cein.w_pair;
              const auto cvout = lf12::run_pair_local_f12_c_energy_offdiag_vjp_cpu(
                  n_aux, n_ri, n_mo_full, c_dim, 2, n_vir, cvin, lf12_arena.data(),
                  lf12_arena.size(), &detail::dispatch_smooth_gemm);
              total_work += lf12::pair_local_f12_c_energy_offdiag_vjp_contraction_work(
                  n_aux, n_ri, n_mo_full, c_dim, 2, n_vir);
              bar_w_pair_cc[pid] += cvout.bar_w_pair[0];
              for (std::size_t k = 0; k < vv; ++k) {
                bar_w_lo_cc[pid][k] += cvout.bar_p_vir[k];
                bar_c_raw_cc[pid][k] += cvout.bar_c_vv[k];
              }
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  const double gval = 0.5 * cvout.bar_t2_ij[a * n_vir + b];
                  grad_t2[(i * n_act + j) * vv + a * n_vir + b] += gval;
                  grad_t2[(j * n_act + i) * vv + b * n_vir + a] += gval;
                }
              }

              lf12::pair_local_f12b_back_coupling_vjp_Inputs bvin{};
              bvin.bar_back_coupling = bar_bc_2.data();
              bvin.p_vir = obcin.p_vir;
              bvin.t1 = obcin.t1;
              bvin.t2 = obcin.t2;
              bvin.v_ov = obcin.v_ov;
              bvin.v_vo = obcin.v_vo;
              bvin.v_vv = obcin.v_vv;
              bvin.w_pair = obcin.w_pair;
              const auto bvout = lf12::run_pair_local_f12b_back_coupling_vjp_cpu(
                  n_aux, n_ri, n_mo_full, c_dim, 2, n_vir, bvin, lf12_arena.data(),
                  lf12_arena.size(), &detail::dispatch_smooth_gemm);
              total_work += lf12::pair_local_f12b_back_coupling_vjp_contraction_work(
                  n_aux, n_ri, n_mo_full, c_dim, 2, n_vir);
              bar_w_pair_cc[pid] += bvout.bar_w_pair[0];
              for (std::size_t k = 0; k < vv; ++k) {
                bar_w_cc_cc[pid][k] += bvout.bar_p_vir[k];
                bar_v_vv_cc[pid][k] += bvout.bar_v_vv[k];
              }
              for (std::size_t p = 0; p < 2; ++p) {
                for (std::size_t a = 0; a < n_vir; ++a) {
                  grad_t1[loc[p] * n_vir + a] += bvout.bar_t1[p * n_vir + a];
                  bar_v_ov_cc[pid][loc[p] * n_vir + a] += bvout.bar_v_ov[p * n_vir + a];
                  bar_v_vo_cc[pid][a * n_act + loc[p]] += bvout.bar_v_vo[a * 2 + p];
                }
              }
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  const std::size_t ab = a * n_vir + b;
                  const std::size_t ba = b * n_vir + a;
                  const double sym = 0.5 * (bvout.bar_t2[1 * vv + ab] + bvout.bar_t2[2 * vv + ba]);
                  grad_t2[(i * n_act + j) * vv + ab] += sym;
                  grad_t2[(j * n_act + i) * vv + ba] += sym;
                }
              }
            }
          }
        }
      }

      // Exact matched subtraction at cardinal B_CC: E_f12_uncoupled & E_fx cancel identically!
      delta_ccsd_f12b_energy = (e_cc_conv + e_c_couple + e_v_s_couple) - e_cc_mp2_base;
      timing.ccsd_f12_sec += elapsed_sec(t_cc0, Clock::now());

      // 8f. Reusable local CCSD-F12b Lambda & integral/V/C/domain pullback engine (shared by
      //     delta_ccsd_f12b_forces and single-pass local triples / (T+) forces).
      auto solve_cc_lambda_and_pullback = [&](const std::vector<double>& g_t1_in,
                                              const std::vector<double>& g_t2_in, double bar_e_conv,
                                              std::vector<double>& bar_g_mp2_io,
                                              std::vector<std::vector<double>>& bar_c_raw_io,
                                              std::vector<std::vector<double>>& bar_v_vv_io,
                                              std::vector<std::vector<double>>& bar_v_vo_io,
                                              std::vector<std::vector<double>>& bar_v_ov_io,
                                              std::vector<double>& bar_w_pair_io,
                                              std::vector<std::vector<double>>& bar_w_lo_io,
                                              std::vector<std::vector<double>>& bar_w_cc_io,
                                              RotatedCotangentAccum& acc_io,
                                              std::size_t& lam_iters_out, double& lam_res_out) {
        auto eval_local_residual_vjp = [&](const std::vector<double>& bar_r1_loc,
                                           const std::vector<double>& bar_r2_loc,
                                           std::vector<double>& bar_t1_out,
                                           std::vector<double>& bar_t2_out,
                                           bool need_integral_vjp) {
          bar_t1_out.assign(ov, 0.0);
          bar_t2_out.assign(oo * vv, 0.0);

          // Split bar_r1_loc through compiler-generated anchored singles VJP (#3621 §2b).
          std::vector<double> bar_r1_tot = bar_r1_loc;
          if (use_singles_anchor) {
            bar_r1_tot.assign(ov, 0.0);
            for (std::size_t i = 0; i < n_act; ++i) {
              const std::size_t pid = pair_id(i, i);
              lf12::pair_local_f12_anchored_singles_vjp_Inputs svin{};
              svin.bar_r1_loc = bar_r1_loc.data() + i * n_vir;
              svin.kappa = &options.kappa;
              svin.p_vir = w_cc_ref(pid).data();
              svin.r1_tot_i = final_r1_tot.data() + i * n_vir;
              svin.t1_i = t1.data() + i * n_vir;
              const auto svout = lf12::run_pair_local_f12_anchored_singles_vjp_cpu(
                  n_aux, n_ri, n_mo_full, c_dim, occ_dim_lf, n_vir, svin, lf12_arena.data(),
                  lf12_arena.size(), &detail::dispatch_smooth_gemm);
              total_work += lf12::pair_local_f12_anchored_singles_vjp_contraction_work(
                  n_aux, n_ri, n_mo_full, c_dim, occ_dim_lf, n_vir);
              for (std::size_t a = 0; a < n_vir; ++a) {
                bar_r1_tot[i * n_vir + a] = svout.bar_r1_tot_i[a];
                bar_t1_out[i * n_vir + a] += svout.bar_t1_i[a];
              }
              if (need_integral_vjp) {
                for (std::size_t a = 0; a < n_vir; ++a) {
                  for (std::size_t b = 0; b < n_vir; ++b) {
                    bar_w_cc_io[pid][a * n_vir + b] +=
                        0.5 * (svout.bar_p_vir[a * n_vir + b] + svout.bar_p_vir[b * n_vir + a]);
                  }
                }
              }
            }
          }

          // Split bar_r2_loc through smooth MP2-anchor into (bar_r2_tot, bar_r2_lin).
          std::vector<double> bar_r2_tot = bar_r2_loc;
          std::vector<double> bar_r2_lin;
          if (need_doubles_anchor) {
            bar_r2_tot.assign(oo * vv, 0.0);
            bar_r2_lin.assign(oo * vv, 0.0);
            std::vector<double> tmp1(vv, 0.0), tmp2(vv, 0.0), bp_raw(vv, 0.0);
            for (std::size_t i = 0; i < n_act; ++i) {
              for (std::size_t j = 0; j < n_act; ++j) {
                const std::size_t pid = pair_id(i, j);
                const double wp = w_pair[pid];
                const double* br = bar_r2_loc.data() + (i * n_act + j) * vv;
                double* bt = bar_r2_tot.data() + (i * n_act + j) * vv;
                double* bl = bar_r2_lin.data() + (i * n_act + j) * vv;
                if (wp == 0.0) {
                  for (std::size_t ab = 0; ab < vv; ++ab) {
                    bt[ab] = 0.0;
                    bl[ab] = br[ab];
                  }
                } else if (!cc_vir_active) {
                  for (std::size_t ab = 0; ab < vv; ++ab) {
                    bt[ab] = wp * br[ab];
                    bl[ab] = br[ab] - bt[ab];
                  }
                  if (need_integral_vjp) {
                    const double* inc = final_inc_r2.data() + (i * n_act + j) * vv;
                    double dot = 0.0;
                    for (std::size_t ab = 0; ab < vv; ++ab) dot += br[ab] * inc[ab];
                    bar_w_pair_io[pid] += dot;
                  }
                } else {
                  tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, w_cc_ref(pid).data(), br,
                                   tmp1.data(), 1.0, 0.0, plan);
                  tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp1.data(), w_cc_ref(pid).data(),
                                   bt, wp, 0.0, plan);
                  for (std::size_t ab = 0; ab < vv; ++ab) bl[ab] = br[ab] - bt[ab];
                  if (need_integral_vjp) {
                    const double* inc = final_inc_r2.data() + (i * n_act + j) * vv;
                    tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, w_cc_ref(pid).data(), inc,
                                     tmp1.data(), 1.0, 0.0, plan);
                    tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp1.data(),
                                     w_cc_ref(pid).data(), tmp2.data(), 1.0, 0.0, plan);
                    double dot = 0.0;
                    for (std::size_t ab = 0; ab < vv; ++ab) dot += br[ab] * tmp2[ab];
                    bar_w_pair_io[pid] += dot;
                    tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, w_cc_ref(pid).data(), br,
                                     tmp1.data(), 1.0, 0.0, plan);
                    tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, inc, tmp1.data(), bp_raw.data(),
                                     wp, 0.0, plan);
                    tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, br, w_cc_ref(pid).data(),
                                     tmp1.data(), 1.0, 0.0, plan);
                    tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, tmp1.data(), inc, bp_raw.data(),
                                     wp, 1.0, plan);
                    for (std::size_t a = 0; a < n_vir; ++a) {
                      for (std::size_t b = 0; b < n_vir; ++b) {
                        bar_w_cc_io[pid][a * n_vir + b] +=
                            0.5 * (bp_raw[a * n_vir + b] + bp_raw[b * n_vir + a]);
                      }
                    }
                  }
                }
              }
            }

            // Pull back bar_r2_lin through r2_mp2_lin(t2) = rhs_cc_mp2 + A(F_oo, eps_v) * t2.
            for (std::size_t i = 0; i < n_act; ++i) {
              for (std::size_t j = 0; j < n_act; ++j) {
                for (std::size_t a = 0; a < n_vir; ++a) {
                  for (std::size_t b = 0; b < n_vir; ++b) {
                    const std::size_t idx = (i * n_act + j) * vv + a * n_vir + b;
                    bar_t2_out[idx] += (eps_vir[a] + eps_vir[b]) * bar_r2_lin[idx];
                  }
                }
                for (std::size_t k = 0; k < n_act; ++k) {
                  const double fki = f_oo_act[k * n_act + i];
                  const double fkj = f_oo_act[k * n_act + j];
                  const double* bkj = bar_r2_lin.data() + (k * n_act + j) * vv;
                  const double* bik = bar_r2_lin.data() + (i * n_act + k) * vv;
                  double* dst = bar_t2_out.data() + (i * n_act + j) * vv;
                  for (std::size_t ab = 0; ab < vv; ++ab) dst[ab] -= fki * bkj[ab] + fkj * bik[ab];
                }
              }
            }
            if (need_integral_vjp) {
              for (std::size_t k = 0; k < oo * vv; ++k) bar_g_mp2_io[k] += bar_r2_lin[k];
              for (std::size_t i = 0; i < n_act; ++i) {
                for (std::size_t j = 0; j < n_act; ++j) {
                  for (std::size_t a = 0; a < n_vir; ++a) {
                    for (std::size_t b = 0; b < n_vir; ++b) {
                      const std::size_t idx = (i * n_act + j) * vv + a * n_vir + b;
                      const double bt = bar_r2_lin[idx] * t2[idx];
                      acc_io.bar_fock_rot[(n_occ_full + a) * n_ri + (n_occ_full + a)] += bt;
                      acc_io.bar_fock_rot[(n_occ_full + b) * n_ri + (n_occ_full + b)] += bt;
                    }
                  }
                  for (std::size_t k = 0; k < n_act; ++k) {
                    double dot = 0.0;
                    for (std::size_t ab = 0; ab < vv; ++ab) {
                      dot += bar_r2_lin[(i * n_act + j) * vv + ab] * t2[(k * n_act + j) * vv + ab] +
                             bar_r2_lin[(j * n_act + i) * vv + ab] * t2[(j * n_act + k) * vv + ab];
                    }
                    acc_io.bar_fock_rot[active_occ[i] * n_ri + active_occ[k]] -= dot;
                  }
                }
              }
            }
          }

          // Direct matched C-coupling pullback: `c_eff_full` enters `r2_loc` with coefficient 1
          // (bar_r2_tot + bar_r2_lin == bar_r2_loc identically).
          if (need_integral_vjp && f12_cc_active) {
            pullback_c_eff_to_pair_terms(bar_r2_loc, bar_c_raw_io, bar_w_pair_io, bar_w_lo_io);
          }

          // Core DF-RCCSD amplitude transpose and optional parameter/integral pullbacks.
          if (!need_integral_vjp) {
#if GENERATIVEQC_HAS_CUDA
            if (dense_cc_cuda != nullptr) {
              std::vector<double> bt1_cuda(ov, 0.0), bt2_cuda(oo * vv, 0.0);
              dense_cc_cuda->eval_residual_vjp(t1, t2, /*bar_energy=*/0.0, bar_r1_tot, bar_r2_tot,
                                               bt1_cuda, bt2_cuda, /*cot_out=*/nullptr, active_occ,
                                               n_occ_full, n_mo_full, n_ri, plan, total_work);
              f12::cuda_ops::record_external_peak_cuda(
                  cuda_ctx,
                  f12::cuda_ops::allocated_bytes_cuda(cuda_ctx) +
                      dense_cc_cuda->peak_reverse_device_bytes(),
                  /*is_reverse=*/true);
              for (std::size_t k = 0; k < ov; ++k) bar_t1_out[k] += bt1_cuda[k];
              for (std::size_t k = 0; k < oo * vv; ++k) bar_t2_out[k] += bt2_cuda[k];
            } else
#endif
            {
              core_aot::df_rccsd_core_transpose_Inputs tin{};
              tin.bar_doubles_residual = bar_r2_tot.data();
              tin.bar_singles_residual = bar_r1_tot.data();
              tin.foo = g_foo.data();
              tin.fov = g_fov.data();
              tin.fvv = g_fvv.data();
              tin.oooo = g_oooo.data();
              tin.oovv = g_oovv.data();
              tin.ovoo = g_ovoo.data();
              tin.ovov = g_ovov.data();
              tin.ovvo = g_ovvo.data();
              tin.t1 = t1.data();
              tin.t2 = t2.data();
              const auto tout = core_aot::run_df_rccsd_core_transpose_cpu(
                  n_act, n_vir, tin, core_arena.data(), core_arena.size(),
                  &detail::dispatch_smooth_gemm);
              total_work += core_aot::df_rccsd_core_transpose_contraction_work(n_act, n_vir);
              for (std::size_t k = 0; k < ov; ++k) bar_t1_out[k] += tout.bar_t1[k];
              for (std::size_t k = 0; k < oo * vv; ++k) bar_t2_out[k] += tout.bar_t2[k];

              for (std::size_t q = 0; q < n_aux; ++q) {
                core_aot::df_rccsd_virtual_amplitude_vjp_Inputs vvin{};
                vvin.bar_df_virtual_doubles = bar_r2_tot.data();
                vvin.bar_df_virtual_singles = bar_r1_tot.data();
                vvin.bov = b_ov.data() + q * ov;
                vvin.bvv = b_vv.data() + q * vv;
                vvin.t1 = t1.data();
                vvin.t2 = t2.data();
                const auto vvout = core_aot::run_df_rccsd_virtual_amplitude_vjp_cpu(
                    n_act, n_vir, vvin, virt_arena.data(), virt_arena.size(),
                    &detail::dispatch_smooth_gemm);
                for (std::size_t k = 0; k < ov; ++k) bar_t1_out[k] += vvout.bar_t1[k];
                for (std::size_t k = 0; k < oo * vv; ++k) bar_t2_out[k] += vvout.bar_t2[k];
              }
              total_work +=
                  n_aux * core_aot::df_rccsd_virtual_amplitude_vjp_contraction_work(n_act, n_vir);
            }
          } else {
            {
              core_aot::df_rccsd_core_parameter_foo_Inputs in{};
              in.bar_doubles_residual = bar_r2_tot.data();
              in.bar_singles_residual = bar_r1_tot.data();
              in.t1 = t1.data();
              in.t2 = t2.data();
              const auto out = core_aot::run_df_rccsd_core_parameter_foo_cpu(
                  n_act, n_vir, in, core_arena.data(), core_arena.size(),
                  &detail::dispatch_smooth_gemm);
              total_work += core_aot::df_rccsd_core_parameter_foo_contraction_work(n_act, n_vir);
              for (std::size_t i = 0; i < n_act; ++i)
                for (std::size_t j = 0; j < n_act; ++j)
                  acc_io.bar_fock_rot[active_occ[i] * n_ri + active_occ[j]] +=
                      out.bar_foo[i * n_act + j];
            }
            {
              core_aot::df_rccsd_core_parameter_fov_Inputs in{};
              in.bar_correlation_energy = &bar_e_conv;
              in.bar_doubles_residual = bar_r2_tot.data();
              in.bar_singles_residual = bar_r1_tot.data();
              in.t1 = t1.data();
              in.t2 = t2.data();
              const auto out = core_aot::run_df_rccsd_core_parameter_fov_cpu(
                  n_act, n_vir, in, core_arena.data(), core_arena.size(),
                  &detail::dispatch_smooth_gemm);
              total_work += core_aot::df_rccsd_core_parameter_fov_contraction_work(n_act, n_vir);
              for (std::size_t i = 0; i < n_act; ++i) {
                for (std::size_t a = 0; a < n_vir; ++a) {
                  const double val = out.bar_fov[i * n_vir + a];
                  acc_io.bar_fock_rot[active_occ[i] * n_ri + vir_full[a]] += 0.5 * val;
                  acc_io.bar_fock_rot[vir_full[a] * n_ri + active_occ[i]] += 0.5 * val;
                }
              }
            }
            {
              core_aot::df_rccsd_core_parameter_fvv_Inputs in{};
              in.bar_doubles_residual = bar_r2_tot.data();
              in.bar_singles_residual = bar_r1_tot.data();
              in.t1 = t1.data();
              in.t2 = t2.data();
              const auto out = core_aot::run_df_rccsd_core_parameter_fvv_cpu(
                  n_act, n_vir, in, core_arena.data(), core_arena.size(),
                  &detail::dispatch_smooth_gemm);
              total_work += core_aot::df_rccsd_core_parameter_fvv_contraction_work(n_act, n_vir);
              for (std::size_t a = 0; a < n_vir; ++a)
                for (std::size_t b = 0; b < n_vir; ++b)
                  acc_io.bar_fock_rot[vir_full[a] * n_ri + vir_full[b]] +=
                      out.bar_fvv[a * n_vir + b];
            }
            {
              core_aot::df_rccsd_core_parameter_ovov_Inputs in{};
              in.bar_correlation_energy = &bar_e_conv;
              in.bar_doubles_residual = bar_r2_tot.data();
              in.bar_singles_residual = bar_r1_tot.data();
              in.t1 = t1.data();
              in.t2 = t2.data();
              const auto out = core_aot::run_df_rccsd_core_parameter_ovov_cpu(
                  n_act, n_vir, in, core_arena.data(), core_arena.size(),
                  &detail::dispatch_smooth_gemm);
              total_work += core_aot::df_rccsd_core_parameter_ovov_contraction_work(n_act, n_vir);
              for (std::size_t i = 0; i < n_act; ++i)
                for (std::size_t j = 0; j < n_act; ++j)
                  for (std::size_t a = 0; a < n_vir; ++a)
                    for (std::size_t b = 0; b < n_vir; ++b)
                      bar_g_mp2_io[(i * n_act + j) * vv + a * n_vir + b] +=
                          out.bar_ovov[(i * n_vir + a) * ov + (j * n_vir + b)];
            }
            {
              core_aot::df_rccsd_core_parameter_ovvo_Inputs in{};
              in.bar_doubles_residual = bar_r2_tot.data();
              in.bar_singles_residual = bar_r1_tot.data();
              in.t1 = t1.data();
              in.t2 = t2.data();
              const auto out = core_aot::run_df_rccsd_core_parameter_ovvo_cpu(
                  n_act, n_vir, in, core_arena.data(), core_arena.size(),
                  &detail::dispatch_smooth_gemm);
              total_work += core_aot::df_rccsd_core_parameter_ovvo_contraction_work(n_act, n_vir);
              for (std::size_t i = 0; i < n_act; ++i)
                for (std::size_t j = 0; j < n_act; ++j)
                  for (std::size_t a = 0; a < n_vir; ++a)
                    for (std::size_t b = 0; b < n_vir; ++b)
                      bar_g_mp2_io[(i * n_act + j) * vv + a * n_vir + b] +=
                          out.bar_ovvo[((i * n_vir + a) * n_vir + b) * n_act + j];
            }
            std::vector<double> bar_b_oo(n_aux * oo, 0.0), bar_b_ov(n_aux * ov, 0.0),
                bar_b_vv(n_aux * vv, 0.0);
            if (n_aux > 0) {
              {
                core_aot::df_rccsd_core_parameter_oovv_Inputs in{};
                in.bar_doubles_residual = bar_r2_tot.data();
                in.bar_singles_residual = bar_r1_tot.data();
                in.t1 = t1.data();
                in.t2 = t2.data();
                const auto out = core_aot::run_df_rccsd_core_parameter_oovv_cpu(
                    n_act, n_vir, in, core_arena.data(), core_arena.size(),
                    &detail::dispatch_smooth_gemm);
                total_work += core_aot::df_rccsd_core_parameter_oovv_contraction_work(n_act, n_vir);
                tensor::cpu_gemm('N', 'T', n_aux, oo, vv, b_vv.data(), out.bar_oovv,
                                 bar_b_oo.data(), 1.0, 1.0, plan);
                tensor::cpu_gemm('N', 'N', n_aux, vv, oo, b_oo.data(), out.bar_oovv,
                                 bar_b_vv.data(), 1.0, 1.0, plan);
              }
              {
                core_aot::df_rccsd_core_parameter_ovoo_Inputs in{};
                in.bar_doubles_residual = bar_r2_tot.data();
                in.bar_singles_residual = bar_r1_tot.data();
                in.t1 = t1.data();
                in.t2 = t2.data();
                const auto out = core_aot::run_df_rccsd_core_parameter_ovoo_cpu(
                    n_act, n_vir, in, core_arena.data(), core_arena.size(),
                    &detail::dispatch_smooth_gemm);
                total_work += core_aot::df_rccsd_core_parameter_ovoo_contraction_work(n_act, n_vir);
                tensor::cpu_gemm('N', 'T', n_aux, ov, oo, b_oo.data(), out.bar_ovoo,
                                 bar_b_ov.data(), 1.0, 1.0, plan);
                tensor::cpu_gemm('N', 'N', n_aux, oo, ov, b_ov.data(), out.bar_ovoo,
                                 bar_b_oo.data(), 1.0, 1.0, plan);
              }
              {
                core_aot::df_rccsd_core_parameter_oooo_Inputs in{};
                in.bar_doubles_residual = bar_r2_tot.data();
                in.t1 = t1.data();
                in.t2 = t2.data();
                const auto out = core_aot::run_df_rccsd_core_parameter_oooo_cpu(
                    n_act, n_vir, in, core_arena.data(), core_arena.size(),
                    &detail::dispatch_smooth_gemm);
                total_work += core_aot::df_rccsd_core_parameter_oooo_contraction_work(n_act, n_vir);
                std::vector<double> sym_oooo(oo * oo, 0.0);
                for (std::size_t p = 0; p < oo; ++p)
                  for (std::size_t q = 0; q < oo; ++q)
                    sym_oooo[p * oo + q] = out.bar_oooo[p * oo + q] + out.bar_oooo[q * oo + p];
                tensor::cpu_gemm('N', 'N', n_aux, oo, oo, b_oo.data(), sym_oooo.data(),
                                 bar_b_oo.data(), 1.0, 1.0, plan);
              }
              for (std::size_t q = 0; q < n_aux; ++q) {
                core_aot::df_rccsd_virtual_factor_vjp_Inputs vvin{};
                vvin.bar_df_virtual_doubles = bar_r2_tot.data();
                vvin.bar_df_virtual_singles = bar_r1_tot.data();
                vvin.bov = b_ov.data() + q * ov;
                vvin.bvv = b_vv.data() + q * vv;
                vvin.t1 = t1.data();
                vvin.t2 = t2.data();
                const auto vvout = core_aot::run_df_rccsd_virtual_factor_vjp_cpu(
                    n_act, n_vir, vvin, virt_arena.data(), virt_arena.size(),
                    &detail::dispatch_smooth_gemm);
                for (std::size_t k = 0; k < ov; ++k) bar_b_ov[q * ov + k] += vvout.bar_bov[k];
                for (std::size_t k = 0; k < vv; ++k) bar_b_vv[q * vv + k] += vvout.bar_bvv[k];
              }
              total_work +=
                  n_aux * core_aot::df_rccsd_virtual_factor_vjp_contraction_work(n_act, n_vir);
            }
            for (std::size_t p = 0; p < n_aux; ++p) {
              double* bdst = acc_io.bar_b_mo_rot.data() + p * n_mo_full * n_mo_full;
              for (std::size_t i = 0; i < n_act; ++i) {
                const std::size_t i_f = active_occ[i];
                for (std::size_t j = 0; j < n_act; ++j) {
                  bdst[i_f * n_mo_full + active_occ[j]] += bar_b_oo[(p * n_act + i) * n_act + j];
                }
                for (std::size_t a = 0; a < n_vir; ++a) {
                  bdst[i_f * n_mo_full + vir_full[a]] += bar_b_ov[(p * n_act + i) * n_vir + a];
                }
              }
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  bdst[vir_full[a] * n_mo_full + vir_full[b]] +=
                      bar_b_vv[(p * n_vir + a) * n_vir + b];
                }
              }
            }
          }

          // Smooth pair-local F12b residual VJP (`pair_local_f12_res_{diag,offdiag}_vjp`).
          if (f12_cc_active) {
            for (std::size_t i = 0; i < n_act; ++i) {
              std::fill(act_sel_m.begin(), act_sel_m.end(), 0.0);
              act_sel_m[i] = 1.0;
              {
                const std::size_t pid = pair_id(i, i);
                lf12::pair_local_f12_res_diag_vjp_Inputs din{};
                din.bar_doubles_mn = bar_r2_tot.data() + (i * n_act + i) * vv;
                din.bar_singles_m = bar_r1_tot.data() + i * n_vir;
                din.fock_coupling_vv = c_zero_vv.data();
                din.p_vir = w_cc_ref(pid).data();
                din.select_m = act_sel_m.data();
                din.t1 = t1.data();
                din.v_ov = v_ov_raw[pid].data();
                din.v_vo = v_vo_raw[pid].data();
                din.v_vv = v_vv_raw[pid].data();
                din.w_pair = &w_pair[pid];
                const auto dout = lf12::run_pair_local_f12_res_diag_vjp_cpu(
                    n_aux, n_ri, n_mo_full, c_dim, n_act, n_vir, din, lf12_arena.data(),
                    lf12_arena.size(), &detail::dispatch_smooth_gemm);
                total_work += lf12::pair_local_f12_res_diag_vjp_contraction_work(
                    n_aux, n_ri, n_mo_full, c_dim, n_act, n_vir);
                for (std::size_t k = 0; k < ov; ++k) bar_t1_out[k] += dout.bar_t1[k];
                if (need_integral_vjp) {
                  bar_w_pair_io[pid] += dout.bar_w_pair[0];
                  for (std::size_t k = 0; k < vv; ++k) {
                    bar_w_cc_io[pid][k] += dout.bar_p_vir[k];
                    bar_v_vv_io[pid][k] += dout.bar_v_vv[k];
                  }
                  for (std::size_t k = 0; k < n_act * n_vir; ++k) {
                    bar_v_ov_io[pid][k] += dout.bar_v_ov[k];
                    bar_v_vo_io[pid][k] += dout.bar_v_vo[k];
                  }
                }
              }
              for (std::size_t j = i + 1; j < n_act; ++j) {
                const std::size_t pid = pair_id(i, j);
                if (w_pair[pid] == 0.0) continue;
                std::fill(act_sel_n.begin(), act_sel_n.end(), 0.0);
                act_sel_n[j] = 1.0;
                std::vector<double> bar_d_mn(vv, 0.0);
                for (std::size_t a = 0; a < n_vir; ++a) {
                  for (std::size_t b = 0; b < n_vir; ++b) {
                    bar_d_mn[a * n_vir + b] = bar_r2_tot[(i * n_act + j) * vv + a * n_vir + b] +
                                              bar_r2_tot[(j * n_act + i) * vv + b * n_vir + a];
                  }
                }
                lf12::pair_local_f12_res_offdiag_vjp_Inputs oin{};
                oin.bar_doubles_mn = bar_d_mn.data();
                oin.bar_singles_m = bar_r1_tot.data() + i * n_vir;
                oin.bar_singles_n = bar_r1_tot.data() + j * n_vir;
                oin.fock_coupling_vv = c_zero_vv.data();
                oin.p_vir = w_cc_ref(pid).data();
                oin.select_m = act_sel_m.data();
                oin.select_n = act_sel_n.data();
                oin.t1 = t1.data();
                oin.v_ov = v_ov_raw[pid].data();
                oin.v_vo = v_vo_raw[pid].data();
                oin.v_vv = v_vv_raw[pid].data();
                oin.w_pair = &w_pair[pid];
                const auto oout = lf12::run_pair_local_f12_res_offdiag_vjp_cpu(
                    n_aux, n_ri, n_mo_full, c_dim, n_act, n_vir, oin, lf12_arena.data(),
                    lf12_arena.size(), &detail::dispatch_smooth_gemm);
                total_work += lf12::pair_local_f12_res_offdiag_vjp_contraction_work(
                    n_aux, n_ri, n_mo_full, c_dim, n_act, n_vir);
                for (std::size_t k = 0; k < ov; ++k) bar_t1_out[k] += oout.bar_t1[k];
                if (need_integral_vjp) {
                  bar_w_pair_io[pid] += oout.bar_w_pair[0];
                  for (std::size_t k = 0; k < vv; ++k) {
                    bar_w_cc_io[pid][k] += oout.bar_p_vir[k];
                    bar_v_vv_io[pid][k] += oout.bar_v_vv[k];
                  }
                  for (std::size_t k = 0; k < n_act * n_vir; ++k) {
                    bar_v_ov_io[pid][k] += oout.bar_v_ov[k];
                    bar_v_vo_io[pid][k] += oout.bar_v_vo[k];
                  }
                }
              }
            }
          }
        };

        // Solve linear Lambda equation in the simultaneous-pair-symmetric t2 subspace
        // (t2[i,j,a,b] == t2[j,i,b,a]) so the pair-symmetric transpose operator has zero
        // antisymmetric nullspace (matches f12_ccsd.cpp).
        auto symmetrize_oovv = [&](const std::vector<double>& src, std::vector<double>& dst) {
          dst.assign(oo * vv, 0.0);
          for (std::size_t i = 0; i < n_act; ++i) {
            for (std::size_t j = 0; j < n_act; ++j) {
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  const std::size_t idx = (i * n_act + j) * vv + a * n_vir + b;
                  const std::size_t mate = (j * n_act + i) * vv + b * n_vir + a;
                  dst[idx] = 0.5 * (src[idx] + src[mate]);
                }
              }
            }
          }
        };
        std::vector<double> g_t2_sym;
        symmetrize_oovv(g_t2_in, g_t2_sym);
        std::vector<double> lam1(ov, 0.0), lam2(oo * vv, 0.0);
        std::vector<std::vector<double>> l_vecs, l_errs;
        bool lam_conv = false;
        for (std::size_t iter = 1; iter <= options.max_iterations; ++iter) {
          std::vector<double> jt1, jt2, jt2_sym;
          eval_local_residual_vjp(lam1, lam2, jt1, jt2, false);
          symmetrize_oovv(jt2, jt2_sym);
          std::vector<double> lr1(ov, 0.0), lr2(oo * vv, 0.0);
          double rsq = 0.0;
          for (std::size_t k = 0; k < ov; ++k) {
            lr1[k] = g_t1_in[k] + jt1[k];
            rsq += lr1[k] * lr1[k];
          }
          for (std::size_t k = 0; k < oo * vv; ++k) {
            lr2[k] = g_t2_sym[k] + jt2_sym[k];
            rsq += lr2[k] * lr2[k];
          }
          lam_res_out =
              std::sqrt(rsq / static_cast<double>(std::max<std::size_t>(1, ov + oo * vv)));
          lam_iters_out = iter;
          if (lam_res_out < amp_tol) {
            lam_conv = true;
            break;
          }
          std::vector<double> dl1, dl2;
          precondition_step(lr1, lr2, dl1, dl2);
          for (std::size_t k = 0; k < ov; ++k) lam1[k] += dl1[k];
          for (std::size_t k = 0; k < oo * vv; ++k) lam2[k] += dl2[k];
          std::vector<double> svec(ov + oo * vv, 0.0), evec(ov + oo * vv, 0.0);
          std::copy(lam1.begin(), lam1.end(), svec.begin());
          std::copy(lam2.begin(), lam2.end(), svec.begin() + static_cast<std::ptrdiff_t>(ov));
          std::copy(dl1.begin(), dl1.end(), evec.begin());
          std::copy(dl2.begin(), dl2.end(), evec.begin() + static_cast<std::ptrdiff_t>(ov));
          if (l_vecs.size() >= 8) {
            l_vecs.erase(l_vecs.begin());
            l_errs.erase(l_errs.begin());
          }
          l_vecs.push_back(std::move(svec));
          l_errs.push_back(std::move(evec));
          if (l_vecs.size() >= 2) {
            detail::extrapolate_pulay_diis(l_vecs, l_errs, lam1, lam2, ov, oo * vv);
          }
        }
        if (!lam_conv) {
          throw std::runtime_error(
              "compute_smooth_pair_local_f12_cpu: local CCSD-F12b Lambda failed to converge "
              "(iters=" +
              std::to_string(lam_iters_out) + ", res=" + std::to_string(lam_res_out) +
              ", tol=" + std::to_string(amp_tol) + ", n_act=" + std::to_string(n_act) +
              ", n_vir=" + std::to_string(n_vir) + ")");
        }

        // Final integral/domain/V/C/PNO pullback at converged (lam1, lam2).
        {
          std::vector<double> dummy1, dummy2;
          eval_local_residual_vjp(lam1, lam2, dummy1, dummy2, true);
        }

        // Pull back pair-local bar_v_{vv,vo,ov}_io via compiler-generated `cc_f12_v_tile_vjp`
        // and pair-local robust DF + fit_op + cabs_op.
        if (f12_cc_active) {
          auto pullback_v_block = [&](const std::vector<double>& gem_obs,
                                      const std::vector<std::size_t>& left_idx,
                                      const std::vector<std::size_t>& right_idx,
                                      const std::vector<double>& bar_v_block,
                                      std::vector<double>& bar_gem_obs,
                                      std::vector<double>& bar_fg_obs) {
            const std::size_t nl = left_idx.size();
            const std::size_t nr = right_idx.size();
            for (std::size_t a0 = 0; a0 < nl; a0 += tile_v) {
              const std::size_t left = std::min(tile_v, nl - a0);
              std::vector<double> fit_left(n_aux * left * n_mo_full, 0.0);
              for (std::size_t p = 0; p < n_aux; ++p) {
                for (std::size_t al = 0; al < left; ++al) {
                  std::copy_n(
                      fit_coul_obs_rot.data() + (p * n_mo_full + left_idx[a0 + al]) * n_mo_full,
                      n_mo_full, fit_left.data() + (p * left + al) * n_mo_full);
                }
              }
              for (std::size_t b0 = 0; b0 < nr; b0 += tile_v) {
                const std::size_t right = std::min(tile_v, nr - b0);
                std::vector<double> raw_right(n_aux * right * n_mo_full, 0.0);
                for (std::size_t p = 0; p < n_aux; ++p) {
                  for (std::size_t bl = 0; bl < right; ++bl) {
                    std::copy_n(
                        raw_coul_obs_rot.data() + (p * n_mo_full + right_idx[b0 + bl]) * n_mo_full,
                        n_mo_full, raw_right.data() + (p * right + bl) * n_mo_full);
                  }
                }
                std::vector<double> bar_v_tile(left * right, 0.0);
                for (std::size_t al = 0; al < left; ++al) {
                  for (std::size_t bl = 0; bl < right; ++bl) {
                    bar_v_tile[al * right + bl] = bar_v_block[(a0 + al) * nr + (b0 + bl)];
                  }
                }
                vtile_aot::cc_f12_v_tile_vjp_Inputs vin{};
                vin.bar_v = bar_v_tile.data();
                vin.fit_left = fit_left.data();
                vin.geminal_obs = gem_obs.data();
                vin.raw_coulomb_right = raw_right.data();
                const auto vout = vtile_aot::run_cc_f12_v_tile_vjp_cpu(
                    n_mo_full, n_aux, left, right, vin, vtile_arena.data(), vtile_arena.size(),
                    &detail::dispatch_smooth_gemm);
                total_work +=
                    vtile_aot::cc_f12_v_tile_vjp_contraction_work(n_mo_full, n_aux, left, right);
                for (std::size_t p = 0; p < n_aux; ++p) {
                  for (std::size_t al = 0; al < left; ++al) {
                    double* dst = acc_io.bar_fit_coul_obs_rot.data() +
                                  (p * n_mo_full + left_idx[a0 + al]) * n_mo_full;
                    const double* src = vout.bar_fit_left + (p * left + al) * n_mo_full;
                    for (std::size_t q = 0; q < n_mo_full; ++q) dst[q] += src[q];
                  }
                  for (std::size_t bl = 0; bl < right; ++bl) {
                    double* dst = acc_io.bar_raw_coul_obs_rot.data() +
                                  (p * n_mo_full + right_idx[b0 + bl]) * n_mo_full;
                    const double* src = vout.bar_raw_coulomb_right + (p * right + bl) * n_mo_full;
                    for (std::size_t q = 0; q < n_mo_full; ++q) dst[q] += src[q];
                  }
                }
                for (std::size_t k = 0; k < n_mo_full * n_mo_full; ++k) {
                  bar_gem_obs[k] += vout.bar_geminal_obs[k];
                }
                for (std::size_t al = 0; al < left; ++al) {
                  for (std::size_t bl = 0; bl < right; ++bl) {
                    bar_fg_obs[left_idx[a0 + al] * n_mo_full + right_idx[b0 + bl]] +=
                        vout.bar_geminal_coulomb[al * right + bl];
                  }
                }
              }
            }
          };

          for (std::size_t i = 0; i < n_act; ++i) {
            for (std::size_t j = i; j < n_act; ++j) {
              const std::size_t pid = pair_id(i, j);
              const bool diag = (i == j);
              const auto& blk = pair_blocks[pid];
              const auto& fop = fit_ops[pid];
              const std::size_t m_fit = blk.m_aux;
              if (!blk.has_f12_blocks || m_fit == 0) continue;
              const auto& fj = diag ? blk.fit_i : blk.fit_j;
              const auto& rf12_j = diag ? blk.raw_f12_i : blk.raw_f12_j;
              const auto& rf12_ovr_j = diag ? blk.raw_f12_over_i : blk.raw_f12_over_j;
              const std::vector<double> m_f12_buf =
                  fop.use_global_fit ? std::vector<double>{}
                                     : gather_aux_submatrix(state.metric_f12, n_aux, fop);
              const std::vector<double> m_ovr_buf =
                  fop.use_global_fit
                      ? std::vector<double>{}
                      : gather_aux_submatrix(state.metric_f12_over_coulomb, n_aux, fop);
              const auto& m_f12 = fop.use_global_fit ? state.metric_f12 : m_f12_buf;
              const auto& m_ovr = fop.use_global_fit ? state.metric_f12_over_coulomb : m_ovr_buf;
              std::vector<double> bar_m_f12_sub(fop.use_global_fit ? 0 : (m_fit * m_fit), 0.0);
              std::vector<double> bar_m_ovr_sub(fop.use_global_fit ? 0 : (m_fit * m_fit), 0.0);
              auto& bm_f12 = fop.use_global_fit ? acc_io.bar_metric_f12 : bar_m_f12_sub;
              auto& bm_ovr = fop.use_global_fit ? acc_io.bar_metric_f12_ovr : bar_m_ovr_sub;
              const std::vector<double> gem_obs =
                  run_offdiag_fx ? gem_obs_pair[pid]
                                 : build_robust_df_pair_matrix_local(
                                       m_fit, n_ri, n_mo_full, 0, n_mo_full, 0, blk.fit_i, fj,
                                       blk.raw_f12_i, rf12_j, m_f12, total_work);
              std::vector<double> bar_gem_obs(n_mo_full * n_mo_full, 0.0);
              std::vector<double> bar_fg_obs(n_mo_full * n_mo_full, 0.0);
              pullback_v_block(gem_obs, vir_full, vir_full, bar_v_vv_io[pid], bar_gem_obs,
                               bar_fg_obs);
              if (diag) {
                std::vector<double> bvo = bar_v_vo_io[pid];
                for (std::size_t a = 0; a < n_vir; ++a) {
                  for (std::size_t k = 0; k < n_act; ++k) {
                    bvo[a * n_act + k] += bar_v_ov_io[pid][k * n_vir + a];
                  }
                }
                pullback_v_block(gem_obs, vir_full, active_occ, bvo, bar_gem_obs, bar_fg_obs);
              } else {
                pullback_v_block(gem_obs, vir_full, active_occ, bar_v_vo_io[pid], bar_gem_obs,
                                 bar_fg_obs);
                pullback_v_block(gem_obs, active_occ, vir_full, bar_v_ov_io[pid], bar_gem_obs,
                                 bar_fg_obs);
              }

              std::vector<double> bf_i(m_fit * n_ri, 0.0), bf_j(diag ? 0 : m_fit * n_ri, 0.0);
              std::vector<double> br_f12_i(m_fit * n_ri, 0.0),
                  br_f12_j(diag ? 0 : m_fit * n_ri, 0.0);
              std::vector<double> br_ovr_i(m_fit * n_ri, 0.0),
                  br_ovr_j(diag ? 0 : m_fit * n_ri, 0.0);
              pullback_robust_df_pair_matrix_local(
                  m_fit, n_ri, n_mo_full, 0, n_mo_full, 0, bar_gem_obs, blk.fit_i, fj,
                  blk.raw_f12_i, rf12_j, m_f12, bf_i, diag ? bf_i : bf_j, br_f12_i,
                  diag ? br_f12_i : br_f12_j, bm_f12, total_work);
              pullback_robust_df_pair_matrix_local(
                  m_fit, n_ri, n_mo_full, 0, n_mo_full, 0, bar_fg_obs, blk.fit_i, fj,
                  blk.raw_f12_over_i, rf12_ovr_j, m_ovr, bf_i, diag ? bf_i : bf_j, br_ovr_i,
                  diag ? br_ovr_i : br_ovr_j, bm_ovr, total_work);
              if (!fop.use_global_fit) {
                scatter_aux_submatrix_add(bar_m_f12_sub.data(), fop, n_aux, acc_io.bar_metric_f12);
                scatter_aux_submatrix_add(bar_m_ovr_sub.data(), fop, n_aux,
                                          acc_io.bar_metric_f12_ovr);
              }

              const std::vector<double> empty_vec;
              pullback_pair_projected_blocks(
                  i, j, active_occ[i], active_occ[j], diag, n_aux, n_mo_full, n_cabs, n_ri_ao,
                  n_atoms, occ_dim_lf, vir_dim_lf, options.fit_gamma, options.fit_lo,
                  options.fit_hi, options.cabs_lo, options.cabs_hi, d_ri_atom, aux_atoms,
                  ri_ao_atoms, j_corr, c_cabs, s_ri, fop, cabs_ops[pid], nullptr, nullptr, blk,
                  fit_rot, raw_coul_rot, raw_f12_rot, raw_f12_sq_rot, raw_f12_over_rot,
                  raw_comm_rot, bf_i, bf_j, empty_vec, empty_vec, br_f12_i, br_f12_j, empty_vec,
                  empty_vec, br_ovr_i, br_ovr_j, empty_vec, empty_vec, acc_io, lf12_arena, plan,
                  total_work);
            }
          }
        }
      };

      // 8f-1. Pull back delta_ccsd_f12b_forces.
      if (options.compute_forces && !options.skip_delta_ccsd_forces) {
        const auto t_rcc0 = Clock::now();
        RotatedCotangentAccum cc_acc(n_occ_full, n_act, n_atoms, n_ri, n_ri_ao, n_cabs, n_aux,
                                     n_mo_full, n_obs_ao, n_vir, true);
        std::vector<double> bar_g_mp2_cc(oo * vv, 0.0);

        // Direct energy gradient wrt (t1, t2) from `df_rccsd_core_rhs`.
        {
          const double bar_e = 1.0;
          core_aot::df_rccsd_core_rhs_Inputs rin{};
          rin.bar_correlation_energy = &bar_e;
          rin.fov = g_fov.data();
          rin.ovov = g_ovov.data();
          rin.t1 = t1.data();
          const auto rout =
              core_aot::run_df_rccsd_core_rhs_cpu(n_act, n_vir, rin, core_arena.data(),
                                                  core_arena.size(), &detail::dispatch_smooth_gemm);
          total_work += core_aot::df_rccsd_core_rhs_contraction_work(n_act, n_vir);
          for (std::size_t k = 0; k < ov; ++k) grad_t1[k] += rout.bar_t1[k];
          for (std::size_t k = 0; k < oo * vv; ++k) grad_t2[k] += rout.bar_t2[k];
        }

        // Subtract matched E_cc_mp2_base direct derivative (-1.0 * e_cc_mp2_base).
        {
          std::vector<double> bar_rhs_sub(oo * vv, 0.0);
          accum_stationary_mp2_energy_vjp(-1.0, rhs_cc_mp2, t2_cc_init, bar_rhs_sub,
                                          cc_acc.bar_fock_rot);
          for (std::size_t k = 0; k < oo * vv; ++k) bar_g_mp2_cc[k] += bar_rhs_sub[k];
          if (f12_cc_active) {
            pullback_c_eff_to_pair_terms(bar_rhs_sub, bar_c_raw_cc, bar_w_pair_cc, bar_w_lo_cc);
          }
        }

        solve_cc_lambda_and_pullback(grad_t1, grad_t2, /*bar_e_conv=*/1.0, bar_g_mp2_cc,
                                     bar_c_raw_cc, bar_v_vv_cc, bar_v_vo_cc, bar_v_ov_cc,
                                     bar_w_pair_cc, bar_w_lo_cc, bar_w_cc_cc, cc_acc, lam_iters,
                                     lam_res_norm);
#if GENERATIVEQC_HAS_CUDA
        // Merge dense CC CUDA telemetry and release the engine before molecular CUDA pullback work
        // so their device allocations never overlap against `device_memory_budget_bytes` (#3621
        // §5).
        release_dense_cc_cuda();
#endif

        std::vector<double> bar_g_full_cc(oo * vv, 0.0);
        pullback_virtual_domains_and_seed(bar_g_mp2_cc, std::move(bar_w_lo_cc), bar_w_cc_cc, {},
                                          bar_g_full_cc, cc_acc);

        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j = i; j < n_act; ++j) {
            const std::size_t pid = pair_id(i, j);
            accum_bar_w_pair_to_d_atom(i, j, pid, bar_w_pair_cc[pid], cc_acc);
          }
        }
        pullback_pair_g_and_c_slices(bar_g_full_cc, bar_c_raw_cc, {}, cc_acc);

        double cpl_sec = 0.0;
        const auto cc_cot = finalize_canonical_cotangents(
            cc_acc, state, fock_ri, exchange_ri, b_mo_corr, fit_coul_obs, raw_coul_obs, active_occ,
            n_act, n_atoms, n_ri_ao, obs_ao_atoms, l_act, s_l_act, u_loc, u_full, r_ri,
            localized_occupied, pm_res, plan, cpl_res_max, nullptr,
            ri_dom_ctx.active ? &ri_dom_ctx : nullptr, &cpl_sec);
        timing.reverse_ccsd_lambda_sec +=
            std::max(0.0, elapsed_sec(t_rcc0, Clock::now()) - cpl_sec);
        timing.reverse_cphf_sec += cpl_sec;
        const auto t_cphf = Clock::now();
        delta_ccsd_f12b_forces = session.pullback_forces(cc_cot, mean_field_work);
        timing.reverse_cphf_sec += elapsed_sec(t_cphf, Clock::now());
      }

      // 8g. Single-pass local perturbative triples / per-orbital Kállay (T+) on the same session
      //     (#3621 §3a): supports separate df_jk_aux_system and both TPlusF12CoupledAmplitudes and
      //     TPlusConventionalAmplitudes without any second hybrid slot evaluation.
#if GENERATIVEQC_HAS_CUDA
      release_dense_cc_cuda();
#endif
      if (options.triples_model != SmoothTriplesModel::None) {
        const auto t_tri0 = Clock::now();
        const std::size_t n_mo_act = n_act + n_vir;
        std::vector<double> f_loc_act(n_mo_act * n_mo_act, 0.0);
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j = 0; j < n_act; ++j) {
            f_loc_act[i * n_mo_act + j] = g_foo[i * n_act + j];
          }
          for (std::size_t a = 0; a < n_vir; ++a) {
            f_loc_act[i * n_mo_act + (n_act + a)] = g_fov[i * n_vir + a];
            f_loc_act[(n_act + a) * n_mo_act + i] = g_fov[i * n_vir + a];
          }
        }
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            f_loc_act[(n_act + a) * n_mo_act + (n_act + b)] = g_fvv[a * n_vir + b];
          }
        }
        std::vector<double> b_loc_act(n_aux * n_mo_act * n_mo_act, 0.0);
        for (std::size_t p = 0; p < n_aux; ++p) {
          const double* bp = b_mo_rot.data() + p * n_mo_full * n_mo_full;
          double* dst = b_loc_act.data() + p * n_mo_act * n_mo_act;
          for (std::size_t i = 0; i < n_act; ++i) {
            const std::size_t i_f = active_occ[i];
            for (std::size_t j = 0; j < n_act; ++j) {
              dst[i * n_mo_act + j] = bp[i_f * n_mo_full + active_occ[j]];
            }
            for (std::size_t a = 0; a < n_vir; ++a) {
              const double val = bp[i_f * n_mo_full + vir_full[a]];
              dst[i * n_mo_act + (n_act + a)] = val;
              dst[(n_act + a) * n_mo_act + i] = val;
            }
          }
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              dst[(n_act + a) * n_mo_act + (n_act + b)] = bp[vir_full[a] * n_mo_full + vir_full[b]];
            }
          }
        }
        std::vector<std::vector<double>> pair_dens_full(oo, std::vector<double>(vv, 0.0));
        std::vector<std::vector<double>> w_cc_full(oo, std::vector<double>(vv, 0.0));
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j = 0; j < n_act; ++j) {
            const std::size_t pid = pair_id(i, j);
            pair_dens_full[i * n_act + j] = pair_dens_p[pid];
            const double wp = w_pair[pid];
            if (wp == 0.0) continue;
            const auto& wc = w_cc_ref(pid);
            for (std::size_t ab = 0; ab < vv; ++ab) {
              w_cc_full[i * n_act + j][ab] = wp * wc[ab];
            }
          }
        }

        SmoothLocalTriplesOptions topts{};
        topts.model = options.triples_model;
        topts.enable_tno_filter = options.enable_tno_filter;
        topts.tno_lo = options.tno_lo;
        topts.tno_hi = options.tno_hi;
        topts.enable_triple_screening = options.enable_triple_screening;
        topts.triple_lo = options.triple_lo;
        topts.triple_hi = options.triple_hi;
        topts.enable_triple_local_fitting = false;
        topts.t1_tolerance = options.t1_tolerance;
        topts.t1_max_iterations = options.t1_max_iterations;

        detail::SmoothTriplesHookInput hin{};
        // Charge triples against the host memory budget remaining after still-live session and pair
        // buffers (keeping 0 as unbounded when the caller did not set a budget).
        hin.host_memory_budget_bytes =
            (options.host_memory_budget_bytes > 0)
                ? ((options.host_memory_budget_bytes > estimated_retained_host_bytes)
                       ? (options.host_memory_budget_bytes - estimated_retained_host_bytes)
                       : 1U)
                : 0U;
        hin.nbf = n_obs_ao;
        hin.n_atoms = n_atoms;
        hin.n_occ = n_act;
        hin.n_vir = n_vir;
        hin.naux = n_aux;
        hin.d_atom = &d_atom;
        hin.pair_densities = &pair_dens_full;
        hin.w_eff = &w_cc_full;
        hin.b_loc = &b_loc_act;
        hin.f_loc = &f_loc_act;
        hin.t1 = &t1;
        hin.t2 = &t2;
        hin.plan = &plan;
        hin.work_acc = &total_work;

        const bool want_tplus = options.enable_tplus_scaling && f12_active;
        auto tout = detail::evaluate_smooth_local_triples_stage(
            hin, topts, /*need_adjoints=*/!want_tplus && options.compute_forces);
        conventional_triples_energy = tout.triples_energy;
        triples_occ_energies = tout.orbital_triples_energies;

        std::vector<double> mp2_cot_full(n_act, 0.0);
        std::vector<double> f12_cot_full(n_act, 0.0);
        std::vector<double> tri_cot_full(n_act, 1.0);

        if (!want_tplus) {
          triples_energy = conventional_triples_energy;
          effective_triples_model = f12::F12EffectiveTriplesModel::ConventionalT;
        } else {
          effective_triples_model =
              f12_cc_active ? f12::F12EffectiveTriplesModel::TPlusF12CoupledAmplitudes
                            : f12::F12EffectiveTriplesModel::TPlusConventionalAmplitudes;
          tplus_orbital_scales.assign(n_act, 1.0);
          tri_cot_full.assign(n_act, 0.0);
          std::vector<std::size_t> active_idx;
          std::vector<double> p_mp2_v, p_f12_v, p_tri_v;
          for (std::size_t i = 0; i < n_act; ++i) {
            if (triples_occ_energies[i] == 0.0 && e_mp2_occ[i] == 0.0) {
              tplus_orbital_scales[i] = 1.0;
              continue;
            }
            if (!std::isfinite(e_mp2_occ[i]) || std::abs(e_mp2_occ[i]) <= 1.0e-15) {
              throw std::invalid_argument(
                  "compute_smooth_pair_local_f12_cpu per-orbital (T+) encountered zero MP2 "
                  "denominator on active orbital");
            }
            active_idx.push_back(i);
            p_mp2_v.push_back(e_mp2_occ[i]);
            p_f12_v.push_back(e_f12_occ[i]);
            p_tri_v.push_back(triples_occ_energies[i]);
          }
          if (!active_idx.empty()) {
            const auto tp = f12::evaluate_tplus_cpu(p_mp2_v, p_f12_v, p_tri_v, {},
                                                    /*compute_cotangents=*/options.compute_forces);
            triples_energy = tp.energy;
            total_work += tp.contraction_work;
            for (std::size_t idx = 0; idx < active_idx.size(); ++idx) {
              const std::size_t i = active_idx[idx];
              tplus_orbital_scales[i] = (p_mp2_v[idx] + p_f12_v[idx]) / p_mp2_v[idx];
              if (options.compute_forces) {
                mp2_cot_full[i] = tp.mp2_cotangent[idx];
                f12_cot_full[i] = tp.f12_cotangent[idx];
                tri_cot_full[i] = tp.triples_cotangent[idx];
              }
            }
          } else {
            triples_energy = 0.0;
          }
          tplus_scale_factor = (std::abs(conventional_triples_energy) > 1.0e-15)
                                   ? (triples_energy / conventional_triples_energy)
                                   : 1.0;
          if (options.compute_forces) {
            double c_mp2_s = 0.0, c_f12_s = 0.0, c_t_s = 0.0;
            for (std::size_t i = 0; i < n_act; ++i) {
              c_mp2_s += mp2_cot_full[i];
              c_f12_s += f12_cot_full[i];
              c_t_s += tri_cot_full[i];
            }
            tplus_c_mp2 = c_mp2_s;
            tplus_c_f12 = c_f12_s;
            tplus_c_t = (n_act > 0) ? (c_t_s / static_cast<double>(n_act)) : 1.0;
            hin.triples_orbital_weights = &tri_cot_full;
            tout = detail::evaluate_smooth_local_triples_stage(hin, topts, /*need_adjoints=*/true);
          }
        }
        timing.triples_sec += elapsed_sec(t_tri0, Clock::now());

        if (options.compute_forces) {
          const auto t_rtri0 = Clock::now();
          RotatedCotangentAccum tri_acc(n_occ_full, n_act, n_atoms, n_ri, n_ri_ao, n_cabs, n_aux,
                                        n_mo_full, n_obs_ao, n_vir, true);
          std::vector<double> bar_g_mp2_t(oo * vv, 0.0);
          std::vector<std::vector<double>> bar_c_raw_t(n_pairs, std::vector<double>(vv, 0.0));
          std::vector<std::vector<double>> bar_v_vv_t(n_pairs);
          std::vector<std::vector<double>> bar_v_vo_t(n_pairs);
          std::vector<std::vector<double>> bar_v_ov_t(n_pairs);
          if (f12_cc_active) {
            for (std::size_t p = 0; p < n_pairs; ++p) {
              bar_v_vv_t[p].assign(vv, 0.0);
              bar_v_vo_t[p].assign(n_vir * n_act, 0.0);
              bar_v_ov_t[p].assign(n_act * n_vir, 0.0);
            }
          }
          std::vector<double> bar_w_pair_t(n_pairs, 0.0);
          std::vector<std::vector<double>> bar_w_lo_t(n_pairs, std::vector<double>(vv, 0.0));
          std::vector<std::vector<double>> bar_w_cc_t(n_pairs, std::vector<double>(vv, 0.0));
          std::vector<std::vector<double>> bar_pair_dens_t(n_pairs, std::vector<double>(vv, 0.0));

          // 1. Fold direct triples stage parameter cotangents into tri_acc / bar_w_cc_t /
          //    bar_pair_dens_t.
          for (std::size_t i = 0; i < n_act; ++i) {
            for (std::size_t j = 0; j < n_act; ++j) {
              tri_acc.bar_fock_rot[active_occ[i] * n_ri + active_occ[j]] +=
                  tout.bar_f_loc[i * n_mo_act + j];
            }
            for (std::size_t a = 0; a < n_vir; ++a) {
              const double fov_bar = tout.bar_f_loc[i * n_mo_act + (n_act + a)] +
                                     tout.bar_f_loc[(n_act + a) * n_mo_act + i];
              tri_acc.bar_fock_rot[active_occ[i] * n_ri + vir_full[a]] += 0.5 * fov_bar;
              tri_acc.bar_fock_rot[vir_full[a] * n_ri + active_occ[i]] += 0.5 * fov_bar;
            }
            for (std::size_t atom = 0; atom < n_atoms; ++atom) {
              tri_acc.bar_d_atom[i * n_atoms + atom] += tout.bar_d_atom[i * n_atoms + atom];
            }
          }
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              tri_acc.bar_fock_rot[vir_full[a] * n_ri + vir_full[b]] +=
                  tout.bar_f_loc[(n_act + a) * n_mo_act + (n_act + b)];
            }
          }
          for (std::size_t p = 0; p < n_aux; ++p) {
            const double* bsrc = tout.bar_b_loc.data() + p * n_mo_act * n_mo_act;
            double* bdst = tri_acc.bar_b_mo_rot.data() + p * n_mo_full * n_mo_full;
            for (std::size_t i = 0; i < n_act; ++i) {
              const std::size_t i_f = active_occ[i];
              for (std::size_t j = 0; j < n_act; ++j) {
                bdst[i_f * n_mo_full + active_occ[j]] += bsrc[i * n_mo_act + j];
              }
              for (std::size_t a = 0; a < n_vir; ++a) {
                const double bv =
                    bsrc[i * n_mo_act + (n_act + a)] + bsrc[(n_act + a) * n_mo_act + i];
                bdst[i_f * n_mo_full + vir_full[a]] += 0.5 * bv;
                bdst[vir_full[a] * n_mo_full + i_f] += 0.5 * bv;
              }
            }
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                bdst[vir_full[a] * n_mo_full + vir_full[b]] +=
                    bsrc[(n_act + a) * n_mo_act + (n_act + b)];
              }
            }
          }
          for (std::size_t i = 0; i < n_act; ++i) {
            for (std::size_t j = 0; j < n_act; ++j) {
              const std::size_t ij = i * n_act + j;
              const std::size_t pid = pair_id(i, j);
              const double wp = w_pair[pid];
              for (std::size_t ab = 0; ab < vv; ++ab) {
                bar_pair_dens_t[pid][ab] += tout.bar_d_pair[ij * vv + ab];
              }
              if (wp == 0.0) continue;
              const auto& wc = w_cc_ref(pid);
              for (std::size_t ab = 0; ab < vv; ++ab) {
                const double bw = tout.bar_w_eff[ij * vv + ab];
                bar_w_cc_t[pid][ab] += wp * bw;
                bar_w_pair_t[pid] += bw * wc[ab];
              }
            }
          }

          // 2. Relax triples amplitude cotangents (tout.bar_t1, tout.bar_t2) through local CC
          // Lambda.
          std::size_t t_lam_it = 0;
          double t_lam_res = 0.0;
          solve_cc_lambda_and_pullback(tout.bar_t1, tout.bar_t2, /*bar_e_conv=*/0.0, bar_g_mp2_t,
                                       bar_c_raw_t, bar_v_vv_t, bar_v_vo_t, bar_v_ov_t,
                                       bar_w_pair_t, bar_w_lo_t, bar_w_cc_t, tri_acc, t_lam_it,
                                       t_lam_res);

          // 3. When (T+) is active, add exact per-orbital MP2 & F12 cotangent pullbacks:
          //    sum_i (mp2_cot[i] * e_mp2_occ[i] + f12_cot[i] * e_f12_occ[i])
          //    = sum_i ((mp2_cot[i] - f12_cot[i]) * e_mp2_occ[i] + f12_cot[i] *
          //    e_mp2_coupled_occ[i]
          //             + f12_cot[i] * (e_f12_unc_occ[i] + e_f12_fx_occ[i])).
          std::vector<double> bar_w_unc_t;
          if (want_tplus) {
            std::vector<double> c_ord(n_act, 0.0);
            for (std::size_t i = 0; i < n_act; ++i) c_ord[i] = mp2_cot_full[i] - f12_cot_full[i];
            accum_weighted_mp2_energy_vjp(c_ord, g_mp2, t2_mp2_ord, bar_g_mp2_t,
                                          tri_acc.bar_fock_rot);
            std::vector<double> bar_rhs_t(oo * vv, 0.0);
            accum_weighted_mp2_energy_vjp(f12_cot_full, rhs_mp2_f12, t2_mp2_f12, bar_rhs_t,
                                          tri_acc.bar_fock_rot);
            for (std::size_t k = 0; k < oo * vv; ++k) bar_g_mp2_t[k] += bar_rhs_t[k];
            pullback_c_eff_to_pair_terms(bar_rhs_t, bar_c_raw_t, bar_w_pair_t, bar_w_lo_t);
            bar_w_unc_t.assign(n_pairs, 0.0);
            for (std::size_t i = 0; i < n_act; ++i) {
              for (std::size_t j = i; j < n_act; ++j) {
                const std::size_t pid = pair_id(i, j);
                const double cij = 0.5 * (f12_cot_full[i] + f12_cot_full[j]);
                bar_w_pair_t[pid] += cij * e_f12_uncoupled_pair[pid];
                bar_w_unc_t[pid] = cij * w_pair[pid];
              }
            }
            pullback_offdiag_fx(
                [&](std::size_t i, std::size_t k, std::size_t j) {
                  return 0.25 * f12_cot_full[i] + 0.25 * f12_cot_full[k] + 0.50 * f12_cot_full[j];
                },
                bar_w_pair_t, tri_acc);
          }

          std::vector<double> bar_g_full_t(oo * vv, 0.0);
          pullback_virtual_domains_and_seed(bar_g_mp2_t, std::move(bar_w_lo_t), bar_w_cc_t,
                                            bar_pair_dens_t, bar_g_full_t, tri_acc);
          for (std::size_t i = 0; i < n_act; ++i) {
            for (std::size_t j = i; j < n_act; ++j) {
              const std::size_t pid = pair_id(i, j);
              accum_bar_w_pair_to_d_atom(i, j, pid, bar_w_pair_t[pid], tri_acc);
            }
          }
          pullback_pair_g_and_c_slices(bar_g_full_t, bar_c_raw_t, bar_w_unc_t, tri_acc);

          double cpl_sec = 0.0;
          const auto tri_cot = finalize_canonical_cotangents(
              tri_acc, state, fock_ri, exchange_ri, b_mo_corr, fit_coul_obs, raw_coul_obs,
              active_occ, n_act, n_atoms, n_ri_ao, obs_ao_atoms, l_act, s_l_act, u_loc, u_full,
              r_ri, localized_occupied, pm_res, plan, cpl_res_max, nullptr,
              ri_dom_ctx.active ? &ri_dom_ctx : nullptr, &cpl_sec);
          timing.reverse_ccsd_lambda_sec +=
              std::max(0.0, elapsed_sec(t_rtri0, Clock::now()) - cpl_sec);
          timing.reverse_cphf_sec += cpl_sec;
          const auto t_cphf = Clock::now();
          triples_forces = session.pullback_forces(tri_cot, mean_field_work);
          timing.reverse_cphf_sec += elapsed_sec(t_cphf, Clock::now());
        }
      }
    }  // end if (use_sparse_cc) / else
  }

  // 9. Populate complete result and method provenance.
  SmoothPairLocalF12Result res{};
  res.hf_energy = state.hf_energy;
  res.cabs_singles_energy = f12_active ? cabs_res.energy : 0.0;
  res.mp2_ordinary_energy = mp2_ord_energy;
  res.mp2_f12_correction_energy = mp2_f12_correction_energy;
  res.local_mp2_f12_energy = local_mp2_f12_energy;
  res.delta_local_ccsd_f12b_energy = delta_ccsd_f12b_energy;
  res.local_ccsd_f12b_corr_energy = local_mp2_f12_energy + delta_ccsd_f12b_energy;
  res.conventional_triples_energy = conventional_triples_energy;
  res.triples_energy = triples_energy;
  res.total_energy = res.hf_energy + res.cabs_singles_energy + res.local_ccsd_f12b_corr_energy +
                     res.triples_energy;

  if (options.compute_forces) {
    res.hf_forces = std::move(hf_forces);
    res.cabs_singles_forces = std::move(cabs_singles_forces);
    res.mp2_ordinary_forces = std::move(mp2_ord_forces);
    res.mp2_f12_correction_forces = std::move(mp2_f12_corr_forces);
    res.local_mp2_f12_forces = std::move(local_mp2_f12_forces);
    res.delta_local_ccsd_f12b_forces = std::move(delta_ccsd_f12b_forces);
    res.triples_forces = std::move(triples_forces);
    res.total_forces.assign(ncoord, 0.0);
    for (std::size_t c = 0; c < ncoord; ++c) {
      res.total_forces[c] = res.hf_forces[c] + res.cabs_singles_forces[c] +
                            res.local_mp2_f12_forces[c] + res.delta_local_ccsd_f12b_forces[c] +
                            res.triples_forces[c];
    }
  }

  res.n_occ_full = n_occ_full;
  res.n_frozen_core = n_frz;
  res.frozen_occupied_indices = occ_space.frozen_indices;
  res.has_boundary_shell_gap = occ_space.has_boundary_shell_gap;
  res.boundary_shell_gap_eh = occ_space.boundary_shell_gap_eh;
  res.n_act = n_act;
  res.n_vir = n_vir;
  res.n_cabs = n_cabs;
  res.n_aux = n_aux;
  res.n_aux_jk = n_aux_jk;
  res.n_obs_ao = n_obs_ao;
  res.separate_jk_fit = (options.df_jk_aux_system != nullptr);
  res.f12_active = f12_active;
  res.f12_ccsd_coupling_active = options.include_ccsd && f12_cc_active;
  res.ccsd_active = options.include_ccsd;
  res.localized_occupied = localized_occupied;
  res.pao_domain_active = options.enable_pao_domain;
  res.mp2_pno_active = options.enable_mp2_pno;
  res.cc_pno_active = options.include_ccsd && options.enable_pno_filter;
  res.corr_metric_rank = session.corr_coulomb_metric_rank();
  const double inv_pairs = n_pairs > 0 ? (1.0 / static_cast<double>(n_pairs)) : 0.0;
  const double inv_act_pairs = (use_pair_screened_lmp2 && !active_pids.empty())
                                   ? (1.0 / static_cast<double>(active_pids.size()))
                                   : inv_pairs;
  res.mean_pair_weight = sum_w_pair * inv_pairs;
  res.min_pair_weight = min_w_pair;
  res.mean_pao_rank = sum_pao_rank * inv_act_pairs;
  res.min_pao_rank = min_pao_rank;
  res.mean_local_fit_rank = sum_fit_rank * inv_act_pairs;
  res.min_local_fit_rank = min_fit_rank;
  res.mean_local_cabs_rank = sum_cabs_rank * inv_act_pairs;
  res.min_local_cabs_rank = min_cabs_rank;
  res.mean_mp2_pno_rank = sum_mp2_pno_rank * inv_act_pairs;
  res.min_mp2_pno_rank = min_mp2_pno_rank;
  res.mean_pno_rank = sum_pno_rank * inv_act_pairs;
  res.min_pno_rank = min_pno_rank;
  res.effective_triples_model = effective_triples_model;
  res.tplus_scale_factor = tplus_scale_factor;
  res.tplus_orbital_scales = std::move(tplus_orbital_scales);
  res.triples_occ_energies = std::move(triples_occ_energies);
  res.tplus_cotangent_mp2 = tplus_c_mp2;
  res.tplus_cotangent_f12 = tplus_c_f12;
  res.tplus_cotangent_triples = tplus_c_t;
  res.ccsd_iterations = ccsd_iters;
  res.ccsd_residual_norm = ccsd_res_norm;
  res.lambda_iterations = lam_iters;
  res.lambda_residual_norm = lam_res_norm;
  res.cpl_residual_norm = cpl_res_max;
  res.correlation_work = total_work;
  res.contraction_work = total_work + mean_field_work;
  if (f12_active) {
    if (options.include_ccsd) {
      res.method_identity =
          f12_cc_active ? "pair_local_ccsd_f12b_3c_fix" : "pair_local_mp2_f12_conventional_ccsd";
    } else {
      res.method_identity = "pair_local_mp2_f12_3c_fix";
    }
  } else {
    res.method_identity = options.include_ccsd ? "pair_local_ccsd" : "pair_local_mp2";
  }
  {
    std::string lo_tag = f12_active ? "pair_local_mp2_f12_3c_fix" : "pair_local_mp2";
    if (options.enable_pao_domain && options.enable_mp2_pno) {
      lo_tag += "[pao+mp2_pno]";
    } else if (options.enable_pao_domain) {
      lo_tag += "[pao_parent]";
    } else if (options.enable_mp2_pno) {
      lo_tag += "[mp2_pno]";
    } else {
      lo_tag += "[full_parent]";
    }
    res.low_order_model_identity = std::move(lo_tag);
  }
  res.mo_coefficients_obs = state.mo_coefficients_obs;
  res.obs_overlap = state.obs_overlap;
  res.localization_rotation = std::move(u_loc);
  res.mp2_occ_energies = std::move(e_mp2_occ);
  res.f12_occ_energies = std::move(e_f12_occ);
  res.timing = timing;
#if GENERATIVEQC_HAS_CUDA
  if (cuda_ctx != nullptr) {
    const auto& ft = f12::cuda_ops::forward_telemetry(cuda_ctx);
    const auto& rt = f12::cuda_ops::reverse_telemetry(cuda_ctx);
    res.cuda_forward_batches = ft.batches;
    res.cuda_forward_kernels = ft.kernels;
    res.cuda_reverse_batches = rt.batches;
    res.cuda_reverse_kernels = rt.kernels;
    res.cuda_h2d_bytes = ft.h2d_bytes + rt.h2d_bytes;
    res.cuda_d2h_bytes = ft.d2h_bytes + rt.d2h_bytes;
    res.cuda_sync_count = ft.sync_count + rt.sync_count;
    res.cuda_peak_device_bytes = std::max(ft.peak_device_bytes, rt.peak_device_bytes);
    if (options.compute_forces) {
      // Energy contractions/transforms ran on CUDA; nuclear AO derivatives run on CPU alongside
      // GPU VJP/MO<->AO/CPHF pullbacks (matching canonical f12_molecular_cuda convention).
      res.backend_name = "hybrid_cuda";
      res.execution_backends = f12::F12ExecutionBackends{
          core::kHybridCudaBackend,
          dense_cc_used_cpu_fallback ? core::kHybridCudaBackend : core::kCudaBackend,
          core::kHybridCudaBackend, core::kHybridCudaBackend};
      if (dense_cc_used_cpu_fallback) {
        res.cc_backend_name = "hybrid_cuda";
        res.cc_execution_backends =
            f12::F12ExecutionBackends{core::kHybridCudaBackend, core::kCpuReferenceBackend,
                                      core::kCpuReferenceBackend, core::kHybridCudaBackend};
      } else {
        res.cc_backend_name = res.backend_name;
        res.cc_execution_backends = res.execution_backends;
      }
    } else if (dense_cc_used_cpu_fallback) {
      res.backend_name = "hybrid_cuda";
      res.execution_backends =
          f12::F12ExecutionBackends{core::kHybridCudaBackend, core::kHybridCudaBackend,
                                    core::kCpuReferenceBackend, core::kCpuReferenceBackend};
      res.cc_backend_name = "cpu";
      res.cc_execution_backends =
          f12::F12ExecutionBackends{core::kCpuReferenceBackend, core::kCpuReferenceBackend,
                                    core::kCpuReferenceBackend, core::kCpuReferenceBackend};
    } else {
      res.backend_name = "cuda";
      res.execution_backends = f12::F12ExecutionBackends{
          core::kCudaBackend, core::kCudaBackend, core::kCudaBackend, core::kCpuReferenceBackend};
      res.cc_backend_name = res.backend_name;
      res.cc_execution_backends = res.execution_backends;
    }
  } else
#endif
  {
    res.backend_name = "cpu";
    res.execution_backends =
        f12::F12ExecutionBackends{core::kCpuReferenceBackend, core::kCpuReferenceBackend,
                                  core::kCpuReferenceBackend, core::kCpuReferenceBackend};
    res.cc_backend_name = res.backend_name;
    res.cc_execution_backends = res.execution_backends;
  }
  return res;
}

SmoothPairLocalF12Result compute_smooth_pair_local_f12_cpu(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const SmoothPairLocalF12Options& options) {
  return compute_smooth_pair_local_f12_impl(obs_system, cabs_system, df_aux_system, options, false,
                                            0);
}

#if GENERATIVEQC_HAS_CUDA
SmoothPairLocalF12Result compute_smooth_pair_local_f12_cuda_device(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, int device_id, const SmoothPairLocalF12Options& options) {
  return compute_smooth_pair_local_f12_impl(obs_system, cabs_system, df_aux_system, options, true,
                                            device_id);
}
#endif

}  // namespace generativeqc::local_cc
