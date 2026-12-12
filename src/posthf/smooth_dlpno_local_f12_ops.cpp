#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>

#include "f12/generated_f12_robust_df_pair_cpu.hpp"
#include "f12/generated_smooth_local_f12_cpu.hpp"
#include "posthf/smooth_dlpno_local_f12_internal.hpp"

namespace generativeqc::local_cc::local_f12_ops {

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
    const f12_proj_detail::RiSliceAoCache* slice_cache,
    const f12_proj_detail::RiAoBasisCache* basis_cache) {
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
    const f12_proj_detail::RiSliceAoCache* slice_cache,
    const f12_proj_detail::RiAoBasisCache* basis_cache, f12_proj_detail::RiSliceAoAdj* slice_adj) {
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
    double& cpl_res_max_out, const RiProjBasisContext* ri_proj_ctx,
    const RiDomainOverlapContext* ri_dom_ctx, double* cpl_sec_out) {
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

}  // namespace generativeqc::local_cc::local_f12_ops
