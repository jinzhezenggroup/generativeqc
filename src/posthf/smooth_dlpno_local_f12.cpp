#include "posthf/smooth_dlpno_local_f12.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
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
#include "integrals/s_integrals.hpp"
#include "posthf/f12_runtime.hpp"
#include "posthf/smooth_dlpno.hpp"
#include "posthf/smooth_dlpno_internal.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::local_cc {
namespace {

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
 * W_p`. */
struct LocalFitPairOp {
  bool use_global_fit{true};
  std::vector<double> w_aux;  // [n_aux]
  std::vector<double> m_inv;  // [n_aux, n_aux]
  std::vector<double> k_fit;  // [n_aux, n_aux]
  double effective_rank{0.0};
};

LocalFitPairOp build_local_fit_pair_op(const std::vector<double>& j_corr, std::size_t n_aux,
                                       const std::vector<double>& w_aux, double fit_gamma,
                                       bool enable_local_fitting,
                                       const tensor::CpuLinalgPlan& plan) {
  LocalFitPairOp op{};
  op.w_aux = w_aux;
  double rank = 0.0;
  bool all_unit = !enable_local_fitting;
  if (!all_unit) {
    all_unit = true;
    for (std::size_t p = 0; p < n_aux; ++p) {
      rank += w_aux[p];
      if (std::abs(w_aux[p] - 1.0) > 1.0e-15) {
        all_unit = false;
      }
    }
  } else {
    rank = static_cast<double>(n_aux);
  }
  op.effective_rank = rank;
  op.use_global_fit = all_unit;
  if (all_unit || n_aux == 0) {
    return op;
  }

  std::vector<double> m_mat(n_aux * n_aux, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    const double wp = w_aux[p];
    for (std::size_t q = 0; q < n_aux; ++q) {
      m_mat[p * n_aux + q] = wp * j_corr[p * n_aux + q] * w_aux[q];
    }
    m_mat[p * n_aux + p] += fit_gamma * (1.0 - wp * wp);
  }
  const auto eig = tensor::cpu_symmetric_eigen(m_mat, n_aux, plan);
  op.m_inv.assign(n_aux * n_aux, 0.0);
  std::vector<double> v_scaled(n_aux * n_aux, 0.0);
  double max_ev = 0.0;
  for (double ev : eig.values) max_ev = std::max(max_ev, ev);
  const double floor_ev = std::max(1.0e-14, 1.0e-14 * max_ev);
  for (std::size_t r = 0; r < n_aux; ++r) {
    const double inv_ev = (eig.values[r] > floor_ev) ? (1.0 / eig.values[r]) : 0.0;
    for (std::size_t p = 0; p < n_aux; ++p) {
      v_scaled[p * n_aux + r] = eig.vectors[p * n_aux + r] * inv_ev;
    }
  }
  tensor::cpu_gemm('N', 'T', n_aux, n_aux, n_aux, v_scaled.data(), eig.vectors.data(),
                   op.m_inv.data(), 1.0, 0.0, plan);
  op.k_fit.assign(n_aux * n_aux, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    for (std::size_t q = 0; q < n_aux; ++q) {
      op.k_fit[p * n_aux + q] = w_aux[p] * op.m_inv[p * n_aux + q] * w_aux[q];
    }
  }
  return op;
}

/** Exact VJP of `K_p = W_p M_p^-1 W_p` where `M_p = W_p J W_p + gamma (I - W_p^2)`. */
void pullback_local_fit_pair_op(const LocalFitPairOp& op, const std::vector<double>& j_corr,
                                std::size_t n_aux, double fit_gamma,
                                const std::vector<double>& bar_k, std::vector<double>& bar_j_corr,
                                std::vector<double>& bar_w_aux, const tensor::CpuLinalgPlan& plan) {
  if (op.use_global_fit || n_aux == 0) return;
  std::vector<double> bar_k_sym(n_aux * n_aux, 0.0);
  std::vector<double> z_mat(n_aux * n_aux, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    for (std::size_t q = 0; q < n_aux; ++q) {
      bar_k_sym[p * n_aux + q] = 0.5 * (bar_k[p * n_aux + q] + bar_k[q * n_aux + p]);
      z_mat[p * n_aux + q] = op.m_inv[p * n_aux + q] * op.w_aux[q];
    }
  }
  // zb = Z * bar_k_sym, u = zb * Z^T = M^-1 (W bar_k_sym W) M^-1.
  std::vector<double> zb(n_aux * n_aux, 0.0);
  std::vector<double> u_mat(n_aux * n_aux, 0.0);
  tensor::cpu_gemm('N', 'N', n_aux, n_aux, n_aux, z_mat.data(), bar_k_sym.data(), zb.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('N', 'T', n_aux, n_aux, n_aux, zb.data(), z_mat.data(), u_mat.data(), 1.0, 0.0,
                   plan);

  for (std::size_t p = 0; p < n_aux; ++p) {
    const double wp = op.w_aux[p];
    double jwu_diag = 0.0;
    for (std::size_t q = 0; q < n_aux; ++q) {
      const double wq = op.w_aux[q];
      bar_j_corr[p * n_aux + q] -= wp * u_mat[p * n_aux + q] * wq;
      jwu_diag += j_corr[p * n_aux + q] * wq * u_mat[q * n_aux + p];
    }
    bar_w_aux[p] +=
        2.0 * zb[p * n_aux + p] - 2.0 * jwu_diag + 2.0 * fit_gamma * wp * u_mat[p * n_aux + p];
  }
}

/** Basis-invariant symmetric pair-local CABS+ projector `M_cabs = sym(C_cabs^T W_ri S_ri C_cabs)`.
 */
struct LocalCabsPairOp {
  bool use_global_cabs{true};
  std::vector<double> w_ri_ao;  // [n_ri_ao]
  std::vector<double> b_mat;    // [n_ri_ao, n_cabs] = diag(w_ri_ao) * (S_ri * C_cabs)
  std::vector<double> m_cabs;   // [n_cabs, n_cabs] symmetric
  double effective_rank{0.0};
};

LocalCabsPairOp build_local_cabs_pair_op(const std::vector<double>& c_cabs,
                                         const std::vector<double>& s_c_cabs, std::size_t n_ri_ao,
                                         std::size_t n_cabs, const std::vector<double>& w_ri_ao,
                                         bool enable_local_cabs,
                                         const tensor::CpuLinalgPlan& plan) {
  LocalCabsPairOp op{};
  op.w_ri_ao = w_ri_ao;
  bool all_unit = !enable_local_cabs || (n_cabs == 0);
  if (!all_unit) {
    all_unit = true;
    for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
      if (std::abs(w_ri_ao[mu] - 1.0) > 1.0e-15) {
        all_unit = false;
        break;
      }
    }
  }
  op.use_global_cabs = all_unit;
  if (all_unit) {
    op.effective_rank = static_cast<double>(n_cabs);
    return op;
  }

  op.b_mat.assign(n_ri_ao * n_cabs, 0.0);
  for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
    const double wm = w_ri_ao[mu];
    for (std::size_t x = 0; x < n_cabs; ++x) {
      op.b_mat[mu * n_cabs + x] = wm * s_c_cabs[mu * n_cabs + x];
    }
  }
  std::vector<double> h_mat(n_cabs * n_cabs, 0.0);
  tensor::cpu_gemm('T', 'N', n_cabs, n_cabs, n_ri_ao, c_cabs.data(), op.b_mat.data(), h_mat.data(),
                   1.0, 0.0, plan);
  op.m_cabs.assign(n_cabs * n_cabs, 0.0);
  double tr = 0.0;
  for (std::size_t x = 0; x < n_cabs; ++x) {
    for (std::size_t y = 0; y < n_cabs; ++y) {
      op.m_cabs[x * n_cabs + y] = 0.5 * (h_mat[x * n_cabs + y] + h_mat[y * n_cabs + x]);
    }
    tr += op.m_cabs[x * n_cabs + x];
  }
  op.effective_rank = tr;
  return op;
}

/** Exact VJP of `M_cabs = sym(C_cabs^T diag(w_ri) S_ri C_cabs)` into `bar_c_cabs`, `bar_s_ri`,
 * and `bar_w_ri_ao`. */
void pullback_local_cabs_pair_op(const LocalCabsPairOp& op, const std::vector<double>& c_cabs,
                                 const std::vector<double>& s_ri,
                                 const std::vector<double>& s_c_cabs, std::size_t n_ri_ao,
                                 std::size_t n_cabs, const std::vector<double>& bar_m,
                                 std::vector<double>& bar_c_cabs, std::vector<double>& bar_s_ri,
                                 std::vector<double>& bar_w_ri_ao,
                                 const tensor::CpuLinalgPlan& plan) {
  if (op.use_global_cabs || n_cabs == 0) return;
  std::vector<double> bar_m_sym(n_cabs * n_cabs, 0.0);
  for (std::size_t x = 0; x < n_cabs; ++x) {
    for (std::size_t y = 0; y < n_cabs; ++y) {
      bar_m_sym[x * n_cabs + y] = 0.5 * (bar_m[x * n_cabs + y] + bar_m[y * n_cabs + x]);
    }
  }
  // D = C_cabs * bar_m_sym [n_ri_ao, n_cabs].
  std::vector<double> d_mat(n_ri_ao * n_cabs, 0.0);
  tensor::cpu_gemm('N', 'N', n_ri_ao, n_cabs, n_cabs, c_cabs.data(), bar_m_sym.data(), d_mat.data(),
                   1.0, 0.0, plan);
  std::vector<double> wd_mat(n_ri_ao * n_cabs, 0.0);
  for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
    double acc_w = 0.0;
    const double wm = op.w_ri_ao[mu];
    for (std::size_t x = 0; x < n_cabs; ++x) {
      const double dv = d_mat[mu * n_cabs + x];
      acc_w += dv * s_c_cabs[mu * n_cabs + x];
      wd_mat[mu * n_cabs + x] = wm * dv;
    }
    bar_w_ri_ao[mu] += acc_w;
  }
  // bar_c_cabs += B * bar_m_sym + S_ri * (W * D).
  tensor::cpu_gemm('N', 'N', n_ri_ao, n_cabs, n_cabs, op.b_mat.data(), bar_m_sym.data(),
                   bar_c_cabs.data(), 1.0, 1.0, plan);
  tensor::cpu_gemm('N', 'N', n_ri_ao, n_cabs, n_ri_ao, s_ri.data(), wd_mat.data(),
                   bar_c_cabs.data(), 1.0, 1.0, plan);
  // bar_s_ri += 0.5 * (W * D * C_cabs^T + C_cabs * (W * D)^T).
  tensor::cpu_gemm('N', 'T', n_ri_ao, n_ri_ao, n_cabs, wd_mat.data(), c_cabs.data(),
                   bar_s_ri.data(), 0.5, 1.0, plan);
  tensor::cpu_gemm('N', 'T', n_ri_ao, n_ri_ao, n_cabs, c_cabs.data(), wd_mat.data(),
                   bar_s_ri.data(), 0.5, 1.0, plan);
}

/** Apply basis-invariant `M_cabs` to CABS columns `[n_mo_full .. n_ri-1]` of an `[n_aux, n_ri]`
 * tensor via compiler-generated `pair_local_cabs_project`. */
std::vector<double> apply_cabs_projector_to_ri_slice(
    const std::vector<double>& src, std::size_t n_aux, std::size_t n_mo_full, std::size_t n_cabs,
    std::size_t n_occ_dim, std::size_t n_vir_dim, const LocalCabsPairOp& cabs_op,
    std::vector<double>& aot_arena, std::size_t& work_acc) {
  std::vector<double> dst = src;
  if (cabs_op.use_global_cabs || n_cabs == 0 || n_aux == 0) return dst;
  const std::size_t n_ri = n_mo_full + n_cabs;
  std::vector<double> x_cabs(n_aux * n_cabs, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    std::copy_n(src.data() + p * n_ri + n_mo_full, n_cabs, x_cabs.data() + p * n_cabs);
  }
  namespace lf12 = smooth_local_f12_aot;
  lf12::pair_local_cabs_project_Inputs in{};
  in.m_cabs = cabs_op.m_cabs.data();
  in.x_cabs = x_cabs.data();
  const auto out = lf12::run_pair_local_cabs_project_cpu(n_aux, n_ri, n_cabs, n_occ_dim, n_vir_dim,
                                                         in, aot_arena.data(), aot_arena.size(),
                                                         &detail::dispatch_smooth_gemm);
  work_acc +=
      lf12::pair_local_cabs_project_contraction_work(n_aux, n_ri, n_cabs, n_occ_dim, n_vir_dim);
  for (std::size_t p = 0; p < n_aux; ++p) {
    std::copy_n(out.y_cabs + p * n_cabs, n_cabs, dst.data() + p * n_ri + n_mo_full);
  }
  return dst;
}

/** Compiler-generated VJP of `apply_cabs_projector_to_ri_slice`. */
void pullback_cabs_projector_from_ri_slice(
    const std::vector<double>& src, const std::vector<double>& bar_dst, std::size_t n_aux,
    std::size_t n_mo_full, std::size_t n_cabs, std::size_t n_occ_dim, std::size_t n_vir_dim,
    const LocalCabsPairOp& cabs_op, std::vector<double>& bar_src, std::vector<double>& bar_m_cabs,
    std::vector<double>& aot_arena, std::size_t& work_acc) {
  const std::size_t n_ri = n_mo_full + n_cabs;
  if (cabs_op.use_global_cabs || n_cabs == 0 || n_aux == 0) {
    for (std::size_t k = 0; k < bar_dst.size(); ++k) bar_src[k] += bar_dst[k];
    return;
  }
  std::vector<double> x_cabs(n_aux * n_cabs, 0.0);
  std::vector<double> bar_y_cabs(n_aux * n_cabs, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    for (std::size_t q = 0; q < n_mo_full; ++q) {
      bar_src[p * n_ri + q] += bar_dst[p * n_ri + q];
    }
    std::copy_n(src.data() + p * n_ri + n_mo_full, n_cabs, x_cabs.data() + p * n_cabs);
    std::copy_n(bar_dst.data() + p * n_ri + n_mo_full, n_cabs, bar_y_cabs.data() + p * n_cabs);
  }
  namespace lf12 = smooth_local_f12_aot;
  lf12::pair_local_cabs_project_vjp_Inputs in{};
  in.bar_y_cabs = bar_y_cabs.data();
  in.m_cabs = cabs_op.m_cabs.data();
  in.x_cabs = x_cabs.data();
  const auto out = lf12::run_pair_local_cabs_project_vjp_cpu(
      n_aux, n_ri, n_cabs, n_occ_dim, n_vir_dim, in, aot_arena.data(), aot_arena.size(),
      &detail::dispatch_smooth_gemm);
  work_acc +=
      lf12::pair_local_cabs_project_vjp_contraction_work(n_aux, n_ri, n_cabs, n_occ_dim, n_vir_dim);
  for (std::size_t p = 0; p < n_aux; ++p) {
    for (std::size_t x = 0; x < n_cabs; ++x) {
      bar_src[p * n_ri + n_mo_full + x] += out.bar_x_cabs[p * n_cabs + x];
    }
  }
  for (std::size_t k = 0; k < n_cabs * n_cabs; ++k) {
    bar_m_cabs[k] += out.bar_m_cabs[k];
  }
}

/** Complete pair-local projected RI blocks for one unordered active pair (i <= j). */
struct PairProjectedBlocks {
  std::vector<double> fit_loc_i;       // [n_aux, n_ri] BEFORE CABS projection
  std::vector<double> fit_loc_j;       // [n_aux, n_ri] BEFORE CABS projection
  std::vector<double> fit_i;           // [n_aux, n_ri] AFTER CABS projection
  std::vector<double> fit_j;           // [n_aux, n_ri] AFTER CABS projection
  std::vector<double> raw_coul_i;      // [n_aux, n_ri] AFTER CABS projection
  std::vector<double> raw_coul_j;      // [n_aux, n_ri] AFTER CABS projection
  std::vector<double> raw_f12_i;       // [n_aux, n_ri] AFTER CABS projection
  std::vector<double> raw_f12_j;       // [n_aux, n_ri] AFTER CABS projection
  std::vector<double> raw_f12_sq_i;    // [n_aux, n_ri] AFTER CABS projection
  std::vector<double> raw_f12_sq_j;    // [n_aux, n_ri] AFTER CABS projection
  std::vector<double> raw_f12_over_i;  // [n_aux, n_ri] AFTER CABS projection
  std::vector<double> raw_f12_over_j;  // [n_aux, n_ri] AFTER CABS projection
  std::vector<double> raw_comm_i;      // [n_aux, n_ri] AFTER CABS projection
  std::vector<double> raw_comm_j;      // [n_aux, n_ri] AFTER CABS projection
};

/** Build pair-local fitted + CABS-projected blocks via compiler-generated AOT kernels. */
PairProjectedBlocks build_pair_projected_blocks(
    std::size_t i_full, std::size_t j_full, bool diagonal, bool enable_f12, std::size_t n_aux,
    std::size_t n_mo_full, std::size_t n_cabs, std::size_t n_occ_dim, std::size_t n_vir_dim,
    const LocalFitPairOp& fit_op, const LocalCabsPairOp& cabs_op,
    const std::vector<std::vector<double>>& fit_rot,
    const std::vector<std::vector<double>>& raw_coul_rot,
    const std::vector<std::vector<double>>& raw_f12_rot,
    const std::vector<std::vector<double>>& raw_f12_sq_rot,
    const std::vector<std::vector<double>>& raw_f12_over_rot,
    const std::vector<std::vector<double>>& raw_comm_rot, std::vector<double>& aot_arena,
    std::size_t& work_acc) {
  const std::size_t n_ri = n_mo_full + n_cabs;
  const std::size_t c_dim = std::max<std::size_t>(1, n_cabs);
  namespace lf12 = smooth_local_f12_aot;
  auto apply_fit = [&](std::size_t occ_idx) -> std::vector<double> {
    if (fit_op.use_global_fit || n_aux == 0) {
      return fit_rot[occ_idx];
    }
    lf12::pair_local_f12_fit_apply_Inputs in{};
    in.k_fit = fit_op.k_fit.data();
    in.raw_coul = raw_coul_rot[occ_idx].data();
    const auto out = lf12::run_pair_local_f12_fit_apply_cpu(
        n_aux, n_ri, c_dim, n_occ_dim, n_vir_dim, in, aot_arena.data(), aot_arena.size(),
        &detail::dispatch_smooth_gemm);
    work_acc +=
        lf12::pair_local_f12_fit_apply_contraction_work(n_aux, n_ri, c_dim, n_occ_dim, n_vir_dim);
    return std::vector<double>(out.fit_loc, out.fit_loc + n_aux * n_ri);
  };
  PairProjectedBlocks blk{};
  blk.fit_loc_i = apply_fit(i_full);
  blk.fit_i = apply_cabs_projector_to_ri_slice(blk.fit_loc_i, n_aux, n_mo_full, n_cabs, n_occ_dim,
                                               n_vir_dim, cabs_op, aot_arena, work_acc);
  blk.raw_coul_i =
      apply_cabs_projector_to_ri_slice(raw_coul_rot[i_full], n_aux, n_mo_full, n_cabs, n_occ_dim,
                                       n_vir_dim, cabs_op, aot_arena, work_acc);
  if (enable_f12 && n_cabs > 0) {
    blk.raw_f12_i =
        apply_cabs_projector_to_ri_slice(raw_f12_rot[i_full], n_aux, n_mo_full, n_cabs, n_occ_dim,
                                         n_vir_dim, cabs_op, aot_arena, work_acc);
    blk.raw_f12_sq_i =
        apply_cabs_projector_to_ri_slice(raw_f12_sq_rot[i_full], n_aux, n_mo_full, n_cabs,
                                         n_occ_dim, n_vir_dim, cabs_op, aot_arena, work_acc);
    blk.raw_f12_over_i =
        apply_cabs_projector_to_ri_slice(raw_f12_over_rot[i_full], n_aux, n_mo_full, n_cabs,
                                         n_occ_dim, n_vir_dim, cabs_op, aot_arena, work_acc);
    blk.raw_comm_i =
        apply_cabs_projector_to_ri_slice(raw_comm_rot[i_full], n_aux, n_mo_full, n_cabs, n_occ_dim,
                                         n_vir_dim, cabs_op, aot_arena, work_acc);
  }
  if (!diagonal) {
    blk.fit_loc_j = apply_fit(j_full);
    blk.fit_j = apply_cabs_projector_to_ri_slice(blk.fit_loc_j, n_aux, n_mo_full, n_cabs, n_occ_dim,
                                                 n_vir_dim, cabs_op, aot_arena, work_acc);
    blk.raw_coul_j =
        apply_cabs_projector_to_ri_slice(raw_coul_rot[j_full], n_aux, n_mo_full, n_cabs, n_occ_dim,
                                         n_vir_dim, cabs_op, aot_arena, work_acc);
    if (enable_f12 && n_cabs > 0) {
      blk.raw_f12_j =
          apply_cabs_projector_to_ri_slice(raw_f12_rot[j_full], n_aux, n_mo_full, n_cabs, n_occ_dim,
                                           n_vir_dim, cabs_op, aot_arena, work_acc);
      blk.raw_f12_sq_j =
          apply_cabs_projector_to_ri_slice(raw_f12_sq_rot[j_full], n_aux, n_mo_full, n_cabs,
                                           n_occ_dim, n_vir_dim, cabs_op, aot_arena, work_acc);
      blk.raw_f12_over_j =
          apply_cabs_projector_to_ri_slice(raw_f12_over_rot[j_full], n_aux, n_mo_full, n_cabs,
                                           n_occ_dim, n_vir_dim, cabs_op, aot_arena, work_acc);
      blk.raw_comm_j =
          apply_cabs_projector_to_ri_slice(raw_comm_rot[j_full], n_aux, n_mo_full, n_cabs,
                                           n_occ_dim, n_vir_dim, cabs_op, aot_arena, work_acc);
    }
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
  // Optional OBS correlation DF cotangents in the rotated active occupied frame:
  std::vector<double> bar_b_mo_rot;          // [n_aux, n_mo_full, n_mo_full]
  std::vector<double> bar_fit_coul_obs_rot;  // [n_aux, n_mo_full, n_mo_full]
  std::vector<double> bar_raw_coul_obs_rot;  // [n_aux, n_mo_full, n_mo_full]

  RotatedCotangentAccum(std::size_t n_occ_full, std::size_t n_act, std::size_t n_atoms,
                        std::size_t n_ri, std::size_t n_ri_ao, std::size_t n_cabs,
                        std::size_t n_aux, std::size_t n_mo_full, bool with_obs_df)
      : bar_fock_rot(n_ri * n_ri, 0.0),
        bar_exch_rot(n_ri * n_ri, 0.0),
        bar_fit_rot(n_occ_full, std::vector<double>(n_aux * n_ri, 0.0)),
        bar_raw_coul_rot(n_occ_full, std::vector<double>(n_aux * n_ri, 0.0)),
        bar_raw_f12_rot(n_occ_full, std::vector<double>(n_aux * n_ri, 0.0)),
        bar_raw_f12_sq(n_occ_full, std::vector<double>(n_aux * n_ri, 0.0)),
        bar_raw_f12_ovr(n_occ_full, std::vector<double>(n_aux * n_ri, 0.0)),
        bar_raw_comm(n_occ_full, std::vector<double>(n_aux * n_ri, 0.0)),
        bar_metric_f12(n_aux * n_aux, 0.0),
        bar_metric_f12_sq(n_aux * n_aux, 0.0),
        bar_metric_f12_ovr(n_aux * n_aux, 0.0),
        bar_metric_comm(n_aux * n_aux, 0.0),
        bar_metric_corr_extra(n_aux * n_aux, 0.0),
        bar_c_cabs(n_ri_ao * n_cabs, 0.0),
        bar_s_ri(n_ri_ao * n_ri_ao, 0.0),
        bar_d_atom(n_act * n_atoms, 0.0) {
    if (with_obs_df) {
      bar_b_mo_rot.assign(n_aux * n_mo_full * n_mo_full, 0.0);
      bar_fit_coul_obs_rot.assign(n_aux * n_mo_full * n_mo_full, 0.0);
      bar_raw_coul_obs_rot.assign(n_aux * n_mo_full * n_mo_full, 0.0);
    }
  }
};

/** Pull back pair-local projected slice cotangents through `M_cabs` and `K_p` into
 * `RotatedCotangentAccum`. */
void pullback_pair_projected_blocks(
    std::size_t i_act, std::size_t j_act, std::size_t i_full, std::size_t j_full, bool diagonal,
    bool enable_f12, std::size_t n_aux, std::size_t n_mo_full, std::size_t n_cabs,
    std::size_t n_ri_ao, std::size_t n_atoms, std::size_t n_occ_dim, std::size_t n_vir_dim,
    double fit_gamma, double fit_lo, double fit_hi, double cabs_lo, double cabs_hi,
    const std::vector<double>& d_atom, const std::vector<std::size_t>& aux_atoms,
    const std::vector<std::size_t>& ri_ao_atoms, const std::vector<double>& j_corr,
    const std::vector<double>& c_cabs, const std::vector<double>& s_ri,
    const std::vector<double>& s_c_cabs, const LocalFitPairOp& fit_op,
    const LocalCabsPairOp& cabs_op, const PairProjectedBlocks& blk,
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
    std::vector<double>& aot_arena, const tensor::CpuLinalgPlan& plan, std::size_t& work_acc) {
  const std::size_t n_ri = n_mo_full + n_cabs;
  const std::size_t c_dim = std::max<std::size_t>(1, n_cabs);
  std::vector<double> bar_m_cabs(n_cabs * n_cabs, 0.0);
  std::vector<double> bar_fit_loc_i(n_aux * n_ri, 0.0);
  std::vector<double> bar_fit_loc_j(diagonal ? 0 : n_aux * n_ri, 0.0);

  pullback_cabs_projector_from_ri_slice(blk.fit_loc_i, bar_fit_i, n_aux, n_mo_full, n_cabs,
                                        n_occ_dim, n_vir_dim, cabs_op, bar_fit_loc_i, bar_m_cabs,
                                        aot_arena, work_acc);
  if (!bar_raw_coul_i.empty()) {
    pullback_cabs_projector_from_ri_slice(
        raw_coul_rot[i_full], bar_raw_coul_i, n_aux, n_mo_full, n_cabs, n_occ_dim, n_vir_dim,
        cabs_op, acc.bar_raw_coul_rot[i_full], bar_m_cabs, aot_arena, work_acc);
  }
  if (enable_f12 && n_cabs > 0) {
    if (!bar_raw_f12_i.empty()) {
      pullback_cabs_projector_from_ri_slice(
          raw_f12_rot[i_full], bar_raw_f12_i, n_aux, n_mo_full, n_cabs, n_occ_dim, n_vir_dim,
          cabs_op, acc.bar_raw_f12_rot[i_full], bar_m_cabs, aot_arena, work_acc);
    }
    if (!bar_raw_f12_sq_i.empty()) {
      pullback_cabs_projector_from_ri_slice(
          raw_f12_sq_rot[i_full], bar_raw_f12_sq_i, n_aux, n_mo_full, n_cabs, n_occ_dim, n_vir_dim,
          cabs_op, acc.bar_raw_f12_sq[i_full], bar_m_cabs, aot_arena, work_acc);
    }
    if (!bar_raw_f12_over_i.empty()) {
      pullback_cabs_projector_from_ri_slice(
          raw_f12_over_rot[i_full], bar_raw_f12_over_i, n_aux, n_mo_full, n_cabs, n_occ_dim,
          n_vir_dim, cabs_op, acc.bar_raw_f12_ovr[i_full], bar_m_cabs, aot_arena, work_acc);
    }
    if (!bar_raw_comm_i.empty()) {
      pullback_cabs_projector_from_ri_slice(
          raw_comm_rot[i_full], bar_raw_comm_i, n_aux, n_mo_full, n_cabs, n_occ_dim, n_vir_dim,
          cabs_op, acc.bar_raw_comm[i_full], bar_m_cabs, aot_arena, work_acc);
    }
  }
  if (!diagonal) {
    pullback_cabs_projector_from_ri_slice(blk.fit_loc_j, bar_fit_j, n_aux, n_mo_full, n_cabs,
                                          n_occ_dim, n_vir_dim, cabs_op, bar_fit_loc_j, bar_m_cabs,
                                          aot_arena, work_acc);
    if (!bar_raw_coul_j.empty()) {
      pullback_cabs_projector_from_ri_slice(
          raw_coul_rot[j_full], bar_raw_coul_j, n_aux, n_mo_full, n_cabs, n_occ_dim, n_vir_dim,
          cabs_op, acc.bar_raw_coul_rot[j_full], bar_m_cabs, aot_arena, work_acc);
    }
    if (enable_f12 && n_cabs > 0) {
      if (!bar_raw_f12_j.empty()) {
        pullback_cabs_projector_from_ri_slice(
            raw_f12_rot[j_full], bar_raw_f12_j, n_aux, n_mo_full, n_cabs, n_occ_dim, n_vir_dim,
            cabs_op, acc.bar_raw_f12_rot[j_full], bar_m_cabs, aot_arena, work_acc);
      }
      if (!bar_raw_f12_sq_j.empty()) {
        pullback_cabs_projector_from_ri_slice(
            raw_f12_sq_rot[j_full], bar_raw_f12_sq_j, n_aux, n_mo_full, n_cabs, n_occ_dim,
            n_vir_dim, cabs_op, acc.bar_raw_f12_sq[j_full], bar_m_cabs, aot_arena, work_acc);
      }
      if (!bar_raw_f12_over_j.empty()) {
        pullback_cabs_projector_from_ri_slice(
            raw_f12_over_rot[j_full], bar_raw_f12_over_j, n_aux, n_mo_full, n_cabs, n_occ_dim,
            n_vir_dim, cabs_op, acc.bar_raw_f12_ovr[j_full], bar_m_cabs, aot_arena, work_acc);
      }
      if (!bar_raw_comm_j.empty()) {
        pullback_cabs_projector_from_ri_slice(
            raw_comm_rot[j_full], bar_raw_comm_j, n_aux, n_mo_full, n_cabs, n_occ_dim, n_vir_dim,
            cabs_op, acc.bar_raw_comm[j_full], bar_m_cabs, aot_arena, work_acc);
      }
    }
  }

  // Pull back CABS projector M_cabs -> bar_c_cabs, bar_s_ri, and bar_d_atom.
  if (!cabs_op.use_global_cabs && n_cabs > 0) {
    std::vector<double> bar_w_ri(n_ri_ao, 0.0);
    pullback_local_cabs_pair_op(cabs_op, c_cabs, s_ri, s_c_cabs, n_ri_ao, n_cabs, bar_m_cabs,
                                acc.bar_c_cabs, acc.bar_s_ri, bar_w_ri, plan);
    std::vector<double> bar_w_atom(n_atoms, 0.0);
    for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
      bar_w_atom[ri_ao_atoms[mu]] += bar_w_ri[mu];
    }
    for (std::size_t a = 0; a < n_atoms; ++a) {
      const double bwa = bar_w_atom[a];
      if (bwa == 0.0) continue;
      const double wi = quintic_smoothstep(d_atom[i_act * n_atoms + a], cabs_lo, cabs_hi);
      const double dwi = quintic_smoothstep_deriv(d_atom[i_act * n_atoms + a], cabs_lo, cabs_hi);
      if (diagonal) {
        // w_pair_atom = wi + wi - wi^2 -> dw/dwi = 2 * (1 - wi).
        acc.bar_d_atom[i_act * n_atoms + a] += bwa * 2.0 * (1.0 - wi) * dwi;
      } else {
        const double wj = quintic_smoothstep(d_atom[j_act * n_atoms + a], cabs_lo, cabs_hi);
        const double dwj = quintic_smoothstep_deriv(d_atom[j_act * n_atoms + a], cabs_lo, cabs_hi);
        acc.bar_d_atom[i_act * n_atoms + a] += bwa * (1.0 - wj) * dwi;
        acc.bar_d_atom[j_act * n_atoms + a] += bwa * (1.0 - wi) * dwj;
      }
    }
  }

  // Pull back fit_loc_{i,j} through K_p (or directly into bar_fit_rot when global fit).
  if (fit_op.use_global_fit || n_aux == 0) {
    for (std::size_t k = 0; k < n_aux * n_ri; ++k) {
      acc.bar_fit_rot[i_full][k] += bar_fit_loc_i[k];
      if (!diagonal) acc.bar_fit_rot[j_full][k] += bar_fit_loc_j[k];
    }
  } else {
    namespace lf12 = smooth_local_f12_aot;
    std::vector<double> bar_k(n_aux * n_aux, 0.0);
    auto vjp_fit = [&](std::size_t occ_idx, const std::vector<double>& bar_fl) {
      lf12::pair_local_f12_fit_apply_vjp_Inputs in{};
      in.bar_fit_loc = bar_fl.data();
      in.k_fit = fit_op.k_fit.data();
      in.raw_coul = raw_coul_rot[occ_idx].data();
      const auto out = lf12::run_pair_local_f12_fit_apply_vjp_cpu(
          n_aux, n_ri, c_dim, n_occ_dim, n_vir_dim, in, aot_arena.data(), aot_arena.size(),
          &detail::dispatch_smooth_gemm);
      work_acc += lf12::pair_local_f12_fit_apply_vjp_contraction_work(n_aux, n_ri, c_dim, n_occ_dim,
                                                                      n_vir_dim);
      for (std::size_t k = 0; k < n_aux * n_aux; ++k) bar_k[k] += out.bar_k_fit[k];
      for (std::size_t k = 0; k < n_aux * n_ri; ++k) {
        acc.bar_raw_coul_rot[occ_idx][k] += out.bar_raw_coul[k];
      }
    };
    vjp_fit(i_full, bar_fit_loc_i);
    if (!diagonal) vjp_fit(j_full, bar_fit_loc_j);

    std::vector<double> bar_w_aux(n_aux, 0.0);
    pullback_local_fit_pair_op(fit_op, j_corr, n_aux, fit_gamma, bar_k, acc.bar_metric_corr_extra,
                               bar_w_aux, plan);
    std::vector<double> bar_w_atom(n_atoms, 0.0);
    for (std::size_t p = 0; p < n_aux; ++p) {
      bar_w_atom[aux_atoms[p]] += bar_w_aux[p];
    }
    for (std::size_t a = 0; a < n_atoms; ++a) {
      const double bwa = bar_w_atom[a];
      if (bwa == 0.0) continue;
      const double wi = quintic_smoothstep(d_atom[i_act * n_atoms + a], fit_lo, fit_hi);
      const double dwi = quintic_smoothstep_deriv(d_atom[i_act * n_atoms + a], fit_lo, fit_hi);
      if (diagonal) {
        acc.bar_d_atom[i_act * n_atoms + a] += bwa * 2.0 * (1.0 - wi) * dwi;
      } else {
        const double wj = quintic_smoothstep(d_atom[j_act * n_atoms + a], fit_lo, fit_hi);
        const double dwj = quintic_smoothstep_deriv(d_atom[j_act * n_atoms + a], fit_lo, fit_hi);
        acc.bar_d_atom[i_act * n_atoms + a] += bwa * (1.0 - wj) * dwi;
        acc.bar_d_atom[j_act * n_atoms + a] += bwa * (1.0 - wi) * dwj;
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
    const std::vector<double>& raw_coul_obs, std::size_t n_frz, std::size_t n_act,
    std::size_t n_atoms, std::size_t n_ri_ao, const std::vector<std::size_t>& obs_ao_atoms,
    const std::vector<double>& l_act, const std::vector<double>& s_l_act,
    const std::vector<double>& u_loc, const std::vector<double>& u_full,
    const std::vector<double>& r_ri, bool localized_occupied,
    const std::optional<PipekMezeyResult>& pm_res, const tensor::CpuLinalgPlan& plan,
    double& cpl_res_max_out) {
  const std::size_t n_occ_full = state.n_occ;
  const std::size_t n_vir = state.n_vir;
  const std::size_t n_cabs = state.n_cabs;
  const std::size_t n_mo_full = n_occ_full + n_vir;
  const std::size_t n_ri = state.n_ri;
  const std::size_t n_aux = state.n_aux;
  const std::size_t n_obs_ao = state.n_obs_ao;

  f12::MolecularF12RiCotangents cot(n_occ_full, n_ri, n_aux);
  cot.bar_metric_f12 = acc.bar_metric_f12;
  cot.bar_metric_f12_sq = acc.bar_metric_f12_sq;
  cot.bar_metric_f12_over_r = acc.bar_metric_f12_ovr;
  cot.bar_metric_comm = acc.bar_metric_comm;
  cot.bar_metric_corr_extra = acc.bar_metric_corr_extra;

  // Forward any CABS+ projector cotangents into bar_c_ri_extra and bar_s_ri_ao_extra.
  bool any_cabs_extra =
      std::any_of(acc.bar_c_cabs.begin(), acc.bar_c_cabs.end(), [](double v) { return v != 0.0; });
  if (any_cabs_extra && n_cabs > 0) {
    cot.bar_c_ri_extra.assign(n_ri_ao * n_ri, 0.0);
    for (std::size_t mu = 0; mu < n_ri_ao; ++mu) {
      for (std::size_t x = 0; x < n_cabs; ++x) {
        cot.bar_c_ri_extra[mu * n_ri + n_mo_full + x] += acc.bar_c_cabs[mu * n_cabs + x];
      }
    }
  }
  bool any_s_ri_extra =
      std::any_of(acc.bar_s_ri.begin(), acc.bar_s_ri.end(), [](double v) { return v != 0.0; });
  if (any_s_ri_extra) {
    cot.bar_s_ri_ao_extra = acc.bar_s_ri;
  }

  std::vector<double> bar_u_full(n_occ_full * n_occ_full, 0.0);
  std::vector<double> bar_c_obs_extra(n_obs_ao * n_mo_full, 0.0);
  std::vector<double> bar_s_obs_extra(n_obs_ao * n_obs_ao, 0.0);

  // Pull back occupied Mulliken population cotangents bar_d_atom -> bar_l_act & bar_s_obs_extra.
  bool any_d_atom =
      std::any_of(acc.bar_d_atom.begin(), acc.bar_d_atom.end(), [](double v) { return v != 0.0; });
  std::vector<double> bar_l_act(n_obs_ao * n_act, 0.0);
  if (any_d_atom) {
    // d_atom[i, A] = sum_{mu in A} L[mu, i] * (S L)[mu, i].
    std::vector<double> bar_sl(n_obs_ao * n_act, 0.0);
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      const std::size_t atom_mu = obs_ao_atoms[mu];
      for (std::size_t i = 0; i < n_act; ++i) {
        const double bd = acc.bar_d_atom[i * n_atoms + atom_mu];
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

  // Un-rotate RI matrices A_rot = R^T A R -> bar_A = R bar_A_rot R^T,
  // bar_R += A R bar_A_rot^T + A^T R bar_A_rot.
  auto unrot_mat = [&](const std::vector<double>& a_can, const std::vector<double>& bar_rot,
                       std::vector<double>& bar_can_out) {
    if (!localized_occupied) {
      bar_can_out = bar_rot;
      return;
    }
    std::vector<double> tmp(n_ri * n_ri, 0.0);
    tensor::cpu_gemm('N', 'N', n_ri, n_ri, n_ri, r_ri.data(), bar_rot.data(), tmp.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('N', 'T', n_ri, n_ri, n_ri, tmp.data(), r_ri.data(), bar_can_out.data(), 1.0,
                     0.0, plan);
    // bar_R += A * R * bar_rot^T + A^T * R * bar_rot.
    std::vector<double> ar(n_ri * n_ri, 0.0), br_mat(n_ri * n_ri, 0.0);
    tensor::cpu_gemm('N', 'N', n_ri, n_ri, n_ri, a_can.data(), r_ri.data(), ar.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('N', 'T', n_ri, n_ri, n_ri, ar.data(), bar_rot.data(), br_mat.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_ri, a_can.data(), r_ri.data(), ar.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('N', 'N', n_ri, n_ri, n_ri, ar.data(), bar_rot.data(), br_mat.data(), 1.0, 1.0,
                     plan);
    for (std::size_t i = 0; i < n_occ_full; ++i) {
      for (std::size_t k = 0; k < n_occ_full; ++k) {
        bar_u_full[i * n_occ_full + k] += br_mat[i * n_ri + k];
      }
    }
  };
  unrot_mat(fock_ri, acc.bar_fock_rot, cot.bar_fock);
  unrot_mat(exchange_ri, acc.bar_exch_rot, cot.bar_exchange);

  // Un-rotate per-occ RI slices:
  //   mid[i] = src[i] * R_ri, dst[k] = sum_i U_full[i, k] * mid[i].
  auto unrot_by_occ = [&](const std::vector<std::vector<double>>& src_can,
                          const std::vector<std::vector<double>>& bar_dst,
                          std::vector<double>& bar_can_all) {
    if (src_can.empty()) return;
    if (!localized_occupied) {
      for (std::size_t a = 0; a < n_aux; ++a) {
        for (std::size_t i = 0; i < n_occ_full; ++i) {
          std::copy_n(bar_dst[i].data() + a * n_ri, n_ri,
                      bar_can_all.data() + (a * n_occ_full + i) * n_ri);
        }
      }
      return;
    }
    std::vector<std::vector<double>> mid(n_occ_full, std::vector<double>(n_aux * n_ri, 0.0));
    std::vector<std::vector<double>> bar_mid(n_occ_full, std::vector<double>(n_aux * n_ri, 0.0));
    for (std::size_t i = 0; i < n_occ_full; ++i) {
      tensor::cpu_gemm('N', 'N', n_aux, n_ri, n_ri, src_can[i].data(), r_ri.data(), mid[i].data(),
                       1.0, 0.0, plan);
    }
    for (std::size_t i = 0; i < n_occ_full; ++i) {
      for (std::size_t k = 0; k < n_occ_full; ++k) {
        double dot = 0.0;
        const double uik = u_full[i * n_occ_full + k];
        const double* m_ptr = mid[i].data();
        const double* bd_ptr = bar_dst[k].data();
        double* bm_ptr = bar_mid[i].data();
        for (std::size_t idx = 0; idx < n_aux * n_ri; ++idx) {
          dot += m_ptr[idx] * bd_ptr[idx];
          bm_ptr[idx] += uik * bd_ptr[idx];
        }
        bar_u_full[i * n_occ_full + k] += dot;
      }
    }
    std::vector<double> bar_src_i(n_aux * n_ri, 0.0);
    std::vector<double> bar_r_tmp(n_ri * n_ri, 0.0);
    for (std::size_t i = 0; i < n_occ_full; ++i) {
      tensor::cpu_gemm('N', 'T', n_aux, n_ri, n_ri, bar_mid[i].data(), r_ri.data(),
                       bar_src_i.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_aux, src_can[i].data(), bar_mid[i].data(),
                       bar_r_tmp.data(), 1.0, 1.0, plan);
      for (std::size_t a = 0; a < n_aux; ++a) {
        double* dst = bar_can_all.data() + (a * n_occ_full + i) * n_ri;
        const double* s = bar_src_i.data() + a * n_ri;
        for (std::size_t q = 0; q < n_ri; ++q) dst[q] += s[q];
      }
    }
    for (std::size_t i = 0; i < n_occ_full; ++i) {
      for (std::size_t k = 0; k < n_occ_full; ++k) {
        bar_u_full[i * n_occ_full + k] += bar_r_tmp[i * n_ri + k];
      }
    }
  };
  unrot_by_occ(state.fit_by_occ, acc.bar_fit_rot, cot.bar_fit_corr);
  unrot_by_occ(state.raw_coulomb_by_occ, acc.bar_raw_coul_rot, cot.bar_raw_coul_corr);
  unrot_by_occ(state.raw_f12_by_occ, acc.bar_raw_f12_rot, cot.bar_raw_f12);
  unrot_by_occ(state.raw_f12_squared_by_occ, acc.bar_raw_f12_sq, cot.bar_raw_f12_sq);
  unrot_by_occ(state.raw_f12_over_coulomb_by_occ, acc.bar_raw_f12_ovr, cot.bar_raw_f12_over_r);
  unrot_by_occ(state.raw_double_commutator_by_occ, acc.bar_raw_comm, cot.bar_raw_comm);

  // Un-rotate optional OBS correlation DF 3-index tensors:
  //   X_rot[p] = R_obs^T X_can[p] R_obs (where R_obs is top-left [n_mo_full, n_mo_full] of R_ri).
  auto unrot_obs_3c = [&](const std::vector<double>& x_can, const std::vector<double>& bar_rot,
                          std::vector<double>& bar_can_out) {
    if (bar_rot.empty()) return;
    bar_can_out.assign(bar_rot.size(), 0.0);
    if (!localized_occupied) {
      bar_can_out = bar_rot;
      return;
    }
    std::vector<double> r_obs(n_mo_full * n_mo_full, 0.0);
    for (std::size_t p = 0; p < n_mo_full; ++p) {
      for (std::size_t q = 0; q < n_mo_full; ++q) {
        r_obs[p * n_mo_full + q] = r_ri[p * n_ri + q];
      }
    }
    const std::size_t mm = n_mo_full * n_mo_full;
    std::vector<double> tmp(mm, 0.0), xr(mm, 0.0), bar_r(mm, 0.0);
    for (std::size_t a = 0; a < n_aux; ++a) {
      const double* xp = x_can.data() + a * mm;
      const double* bp = bar_rot.data() + a * mm;
      double* outp = bar_can_out.data() + a * mm;
      tensor::cpu_gemm('N', 'N', n_mo_full, n_mo_full, n_mo_full, r_obs.data(), bp, tmp.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('N', 'T', n_mo_full, n_mo_full, n_mo_full, tmp.data(), r_obs.data(), outp,
                       1.0, 0.0, plan);
      tensor::cpu_gemm('N', 'N', n_mo_full, n_mo_full, n_mo_full, xp, r_obs.data(), xr.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('N', 'T', n_mo_full, n_mo_full, n_mo_full, xr.data(), bp, bar_r.data(), 1.0,
                       1.0, plan);
      tensor::cpu_gemm('T', 'N', n_mo_full, n_mo_full, n_mo_full, xp, r_obs.data(), xr.data(), 1.0,
                       0.0, plan);
      tensor::cpu_gemm('N', 'N', n_mo_full, n_mo_full, n_mo_full, xr.data(), bp, bar_r.data(), 1.0,
                       1.0, plan);
    }
    for (std::size_t i = 0; i < n_occ_full; ++i) {
      for (std::size_t k = 0; k < n_occ_full; ++k) {
        bar_u_full[i * n_occ_full + k] += bar_r[i * n_mo_full + k];
      }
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
        bar_u_act[i * n_act + k] = bar_u_full[(n_frz + i) * n_occ_full + (n_frz + k)];
      }
    }
  }
  if (any_d_atom) {
    std::vector<double> c_act(n_obs_ao * n_act, 0.0);
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t i = 0; i < n_act; ++i) {
        c_act[mu * n_act + i] = state.mo_coefficients_obs[mu * n_mo_full + (n_frz + i)];
      }
    }
    std::vector<double> bar_c_act(n_obs_ao * n_act, 0.0);
    tensor::cpu_gemm('N', 'T', n_obs_ao, n_act, n_act, bar_l_act.data(), u_loc.data(),
                     bar_c_act.data(), 1.0, 0.0, plan);
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t i = 0; i < n_act; ++i) {
        bar_c_obs_extra[mu * n_mo_full + (n_frz + i)] += bar_c_act[mu * n_act + i];
      }
    }
    if (localized_occupied) {
      tensor::cpu_gemm('T', 'N', n_act, n_act, n_obs_ao, c_act.data(), bar_l_act.data(),
                       bar_u_act.data(), 1.0, 1.0, plan);
    }
  }
  if (localized_occupied && pm_res.has_value()) {
    const double cpl_res =
        detail::pullback_cpl_pipek_mezey(*pm_res, state.obs_overlap, bar_u_act, plan,
                                         bar_c_obs_extra, n_mo_full, bar_s_obs_extra, n_frz);
    cpl_res_max_out = std::max(cpl_res_max_out, cpl_res);
  }

  if (std::any_of(bar_c_obs_extra.begin(), bar_c_obs_extra.end(),
                  [](double v) { return v != 0.0; })) {
    cot.bar_c_obs_extra = std::move(bar_c_obs_extra);
  }
  if (std::any_of(bar_s_obs_extra.begin(), bar_s_obs_extra.end(),
                  [](double v) { return v != 0.0; })) {
    cot.bar_s_obs_ao_extra = std::move(bar_s_obs_extra);
  }
  return cot;
}

}  // namespace

SmoothPairLocalF12Result compute_smooth_pair_local_f12_cpu(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const SmoothPairLocalF12Options& options) {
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

  const tensor::CpuLinalgPlan& plan = options.linalg_plan;
  detail::ScopedSmoothPlan scoped_plan(plan);
  std::size_t total_work = 0;

  // 1. Prepare shared DF-RHF reference, CABS+ frame, OBS correlation DF tensors, and geminals.
  f12::MolecularDfMp2F12Options f12_opts{};
  f12_opts.slater_beta = options.slater_beta;
  f12_opts.metric_relative_threshold = options.metric_relative_threshold;
  f12_opts.cabs_eigenvalue_threshold = options.cabs_eigenvalue_threshold;
  f12_opts.compute_forces = options.compute_forces;
  f12_opts.n_frozen_core = options.n_frozen_core;
  f12_opts.df_jk_aux_system = options.df_jk_aux_system;
  f12_opts.initial_density = options.initial_density;
  f12_opts.skip_f12_geminals = !options.enable_f12;
  f12_opts.allow_empty_cabs = !options.enable_f12;
  f12_opts.linalg_plan = plan;

  const auto session = f12::MolecularF12ForceSession::prepare(
      obs_system, cabs_system, df_aux_system, options.compute_forces, f12_opts,
      /*build_obs_corr_df=*/true, /*retain_local_f12_domain_data=*/true);
  const auto& state = session.state();
  const std::size_t n_occ_full = state.n_occ;
  const std::size_t n_frz = options.n_frozen_core;
  if (n_frz >= n_occ_full) {
    throw std::invalid_argument(
        "SmoothPairLocalF12Options::n_frozen_core must be strictly less than n_occ");
  }
  const std::size_t n_act = n_occ_full - n_frz;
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

  const bool f12_active = options.enable_f12 && (n_cabs > 0);
  const std::vector<double>& b_mo_corr = session.b_mo_corr();
  const std::vector<double>& fit_coul_obs = session.fit_coul_obs();
  const std::vector<double>& raw_coul_obs = session.raw_coul_obs();
  const std::vector<double>& j_corr = session.corr_coulomb_metric();
  const std::vector<double>& c_ri = session.c_ri();
  const std::vector<double>& s_ri = session.s_ri();

  // 2. Extended DF Fock, exchange, and CABS singles on the shared RI frame.
  namespace cabs_aot = generativeqc::f12::cabs_generated;
  std::vector<double> fock_arena(
      cabs_aot::extended_df_fock_arena_elements(n_occ_full, n_ext, n_aux_jk), 0.0);
  cabs_aot::extended_df_fock_Inputs fock_in{};
  fock_in.fit = state.fit_occ.data();
  fock_in.hcore = state.hcore_ri.data();
  fock_in.raw_coulomb_all = state.raw_coulomb_all.data();
  const auto fock_out =
      cabs_aot::run_extended_df_fock_cpu(n_occ_full, n_ext, n_aux_jk, fock_in, fock_arena.data(),
                                         fock_arena.size(), &detail::dispatch_smooth_gemm);
  total_work += cabs_aot::extended_df_fock_contraction_work(n_occ_full, n_ext, n_aux_jk);
  std::vector<double> fock_ri(fock_out.fock, fock_out.fock + n_ri * n_ri);
  f12::validate_and_symmetrize_extended_df_fock_cpu(
      fock_ri, n_ri, n_occ_full, state.orbital_energies_obs, state.jk_metric_condition_number);
  const std::vector<double> exchange_ri(fock_out.exchange, fock_out.exchange + n_ri * n_ri);

  f12::CabsSinglesResult cabs_res{};
  std::vector<double> cabs_singles_forces;
  if (f12_active) {
    cabs_res = f12::solve_cabs_singles_cpu(n_occ_full, n_ri, fock_ri, options.compute_forces, plan);
    total_work += cabs_res.contraction_work;
    if (options.compute_forces) {
      f12::MolecularF12RiCotangents cabs_cot(n_occ_full, n_ri, n_aux);
      cabs_cot.bar_fock = cabs_res.bar_fock;
      cabs_singles_forces = session.pullback_forces(cabs_cot, total_work);
    }
  } else if (options.compute_forces) {
    cabs_singles_forces.assign(ncoord, 0.0);
  }

  // Canonical active-occupied and virtual orbital energies.
  std::vector<std::size_t> active_occ(n_act, 0);
  std::vector<std::size_t> vir_full(n_vir, 0);
  std::vector<double> eps_act(n_act, 0.0);
  std::vector<double> eps_vir(n_vir, 0.0);
  for (std::size_t i = 0; i < n_act; ++i) {
    active_occ[i] = n_frz + i;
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
      c_act[mu * n_act + i] = state.mo_coefficients_obs[mu * n_mo_full + (n_frz + i)];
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
  for (std::size_t i = 0; i < n_frz; ++i) u_full[i * n_occ_full + i] = 1.0;
  for (std::size_t i = 0; i < n_act; ++i) {
    for (std::size_t k = 0; k < n_act; ++k) {
      u_full[(n_frz + i) * n_occ_full + (n_frz + k)] = u_loc[i * n_act + k];
    }
  }
  std::vector<double> r_ri(n_ri * n_ri, 0.0);
  for (std::size_t i = 0; i < n_occ_full; ++i) {
    for (std::size_t k = 0; k < n_occ_full; ++k) r_ri[i * n_ri + k] = u_full[i * n_occ_full + k];
  }
  for (std::size_t p = n_occ_full; p < n_ri; ++p) r_ri[p * n_ri + p] = 1.0;

  auto rot_ri_mat = [&](const std::vector<double>& a) -> std::vector<double> {
    if (!localized_occupied) return a;
    std::vector<double> ar(n_ri * n_ri, 0.0), out(n_ri * n_ri, 0.0);
    tensor::cpu_gemm('N', 'N', n_ri, n_ri, n_ri, a.data(), r_ri.data(), ar.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_ri, r_ri.data(), ar.data(), out.data(), 1.0, 0.0,
                     plan);
    return out;
  };
  auto rot_by_occ =
      [&](const std::vector<std::vector<double>>& src) -> std::vector<std::vector<double>> {
    if (!localized_occupied || src.empty()) return src;
    std::vector<std::vector<double>> mid(n_occ_full, std::vector<double>(n_aux * n_ri, 0.0));
    for (std::size_t i = 0; i < n_occ_full; ++i) {
      tensor::cpu_gemm('N', 'N', n_aux, n_ri, n_ri, src[i].data(), r_ri.data(), mid[i].data(), 1.0,
                       0.0, plan);
    }
    std::vector<std::vector<double>> dst(n_occ_full, std::vector<double>(n_aux * n_ri, 0.0));
    for (std::size_t k = 0; k < n_occ_full; ++k) {
      for (std::size_t i = 0; i < n_occ_full; ++i) {
        const double uik = u_full[i * n_occ_full + k];
        if (uik == 0.0) continue;
        for (std::size_t idx = 0; idx < n_aux * n_ri; ++idx) dst[k][idx] += uik * mid[i][idx];
      }
    }
    return dst;
  };
  auto rot_obs_3c = [&](const std::vector<double>& x_can) -> std::vector<double> {
    if (!localized_occupied || x_can.empty()) return x_can;
    std::vector<double> r_obs(n_mo_full * n_mo_full, 0.0);
    for (std::size_t p = 0; p < n_mo_full; ++p)
      for (std::size_t q = 0; q < n_mo_full; ++q) r_obs[p * n_mo_full + q] = r_ri[p * n_ri + q];
    const std::size_t mm = n_mo_full * n_mo_full;
    std::vector<double> out(n_aux * mm, 0.0), tmp(mm, 0.0);
    for (std::size_t a = 0; a < n_aux; ++a) {
      tensor::cpu_gemm('N', 'N', n_mo_full, n_mo_full, n_mo_full, x_can.data() + a * mm,
                       r_obs.data(), tmp.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_mo_full, n_mo_full, n_mo_full, r_obs.data(), tmp.data(),
                       out.data() + a * mm, 1.0, 0.0, plan);
    }
    return out;
  };

  const std::vector<double> fock_rot = rot_ri_mat(fock_ri);
  const std::vector<double> exch_rot = rot_ri_mat(exchange_ri);
  const auto fit_rot = rot_by_occ(state.fit_by_occ);
  const auto raw_coul_rot = rot_by_occ(state.raw_coulomb_by_occ);
  const auto raw_f12_rot = rot_by_occ(state.raw_f12_by_occ);
  const auto raw_f12_sq_rot = rot_by_occ(state.raw_f12_squared_by_occ);
  const auto raw_f12_over_rot = rot_by_occ(state.raw_f12_over_coulomb_by_occ);
  const auto raw_comm_rot = rot_by_occ(state.raw_double_commutator_by_occ);
  const std::vector<double> b_mo_rot = rot_obs_3c(b_mo_corr);
  const std::vector<double> fit_coul_obs_rot = rot_obs_3c(fit_coul_obs);
  const std::vector<double> raw_coul_obs_rot = rot_obs_3c(raw_coul_obs);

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

  const std::size_t n_pairs = n_act * (n_act + 1) / 2;
  auto pair_id = [&](std::size_t i, std::size_t j) -> std::size_t {
    if (i > j) std::swap(i, j);
    return i * n_act - (i * (i - 1)) / 2 + (j - i);
  };

  std::vector<double> w_pair(n_pairs, 1.0);
  std::vector<double> dw_pair_ds(n_pairs, 0.0);
  std::vector<LocalFitPairOp> fit_ops(n_pairs);
  std::vector<LocalCabsPairOp> cabs_ops(n_pairs);
  std::vector<PairProjectedBlocks> pair_blocks(n_pairs);

  // Allocate reusable AOT arenas for smooth_local_f12_aot and mp2_pair_generated.
  namespace lf12 = smooth_local_f12_aot;
  namespace pair_aot = generativeqc::f12::mp2_pair_generated;
  const std::size_t occ_dim_lf = std::max<std::size_t>(2, n_act);
  const std::size_t vir_dim_lf = std::max<std::size_t>(1, n_vir);
  const std::size_t lf12_arena_sz = std::max({
      lf12::pair_local_f12_fit_apply_arena_elements(n_aux, n_ri, c_dim, occ_dim_lf, vir_dim_lf),
      lf12::pair_local_f12_fit_apply_vjp_arena_elements(n_aux, n_ri, c_dim, occ_dim_lf, vir_dim_lf),
      lf12::pair_local_cabs_project_arena_elements(n_aux, n_ri, c_dim, occ_dim_lf, vir_dim_lf),
      lf12::pair_local_cabs_project_vjp_arena_elements(n_aux, n_ri, c_dim, occ_dim_lf, vir_dim_lf),
      lf12::pair_local_f12_res_diag_arena_elements(n_aux, n_ri, c_dim, occ_dim_lf, vir_dim_lf),
      lf12::pair_local_f12_res_diag_vjp_arena_elements(n_aux, n_ri, c_dim, occ_dim_lf, vir_dim_lf),
      lf12::pair_local_f12_res_offdiag_arena_elements(n_aux, n_ri, c_dim, occ_dim_lf, vir_dim_lf),
      lf12::pair_local_f12_res_offdiag_vjp_arena_elements(n_aux, n_ri, c_dim, occ_dim_lf,
                                                          vir_dim_lf),
      lf12::pair_local_f12b_back_coupling_arena_elements(n_aux, n_ri, c_dim, occ_dim_lf,
                                                         vir_dim_lf),
      lf12::pair_local_f12b_back_coupling_vjp_arena_elements(n_aux, n_ri, c_dim, occ_dim_lf,
                                                             vir_dim_lf),
      lf12::pair_local_f12_c_energy_diag_arena_elements(n_aux, n_ri, c_dim, occ_dim_lf, vir_dim_lf),
      lf12::pair_local_f12_c_energy_diag_vjp_arena_elements(n_aux, n_ri, c_dim, occ_dim_lf,
                                                            vir_dim_lf),
      lf12::pair_local_f12_c_energy_offdiag_arena_elements(n_aux, n_ri, c_dim, occ_dim_lf,
                                                           vir_dim_lf),
      lf12::pair_local_f12_c_energy_offdiag_vjp_arena_elements(n_aux, n_ri, c_dim, occ_dim_lf,
                                                               vir_dim_lf),
  });
  std::vector<double> lf12_arena(lf12_arena_sz, 0.0);

  std::size_t pair_arena_sz = 0;
  if (f12_active) {
    pair_arena_sz = std::max(
        pair_arena_sz, pair_aot::mp2_f12_diag_arena_elements(n_occ_full, n_vir, n_cabs, n_aux));
    if (n_occ_full > 1) {
      pair_arena_sz = std::max(pair_arena_sz, pair_aot::mp2_f12_offdiag_arena_elements(
                                                  n_occ_full, n_vir, n_cabs, n_aux));
    }
    if (options.compute_forces) {
      pair_arena_sz = std::max(pair_arena_sz, pair_aot::mp2_f12_diag_vjp_arena_elements(
                                                  n_occ_full, n_vir, n_cabs, n_aux));
      if (n_occ_full > 1) {
        pair_arena_sz = std::max(pair_arena_sz, pair_aot::mp2_f12_offdiag_vjp_arena_elements(
                                                    n_occ_full, n_vir, n_cabs, n_aux));
      }
    }
  }
  std::vector<double> pair_arena(pair_arena_sz, 0.0);

  double sum_w_pair = 0.0, min_w_pair = 1.0;
  double sum_fit_rank = 0.0, min_fit_rank = static_cast<double>(n_aux);
  double sum_cabs_rank = 0.0, min_cabs_rank = static_cast<double>(n_cabs);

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

      // Pair-local correlation fitting weights.
      std::vector<double> w_fit_aux(n_aux, 1.0);
      if (options.enable_local_fitting) {
        std::vector<double> w_a(n_atoms, 1.0);
        for (std::size_t a = 0; a < n_atoms; ++a) {
          const double wi =
              quintic_smoothstep(d_atom[i * n_atoms + a], options.fit_lo, options.fit_hi);
          const double wj =
              diag ? wi
                   : quintic_smoothstep(d_atom[j * n_atoms + a], options.fit_lo, options.fit_hi);
          w_a[a] = wi + wj - wi * wj;
        }
        for (std::size_t p = 0; p < n_aux; ++p) w_fit_aux[p] = w_a[aux_atoms[p]];
      }
      fit_ops[pid] = build_local_fit_pair_op(j_corr, n_aux, w_fit_aux, options.fit_gamma,
                                             options.enable_local_fitting, plan);
      sum_fit_rank += fit_ops[pid].effective_rank;
      min_fit_rank = std::min(min_fit_rank, fit_ops[pid].effective_rank);

      // Pair-local basis-invariant CABS+ projector.
      std::vector<double> w_ri(n_ri_ao, 1.0);
      if (f12_active && options.enable_local_cabs) {
        std::vector<double> w_a(n_atoms, 1.0);
        for (std::size_t a = 0; a < n_atoms; ++a) {
          const double wi =
              quintic_smoothstep(d_atom[i * n_atoms + a], options.cabs_lo, options.cabs_hi);
          const double wj =
              diag ? wi
                   : quintic_smoothstep(d_atom[j * n_atoms + a], options.cabs_lo, options.cabs_hi);
          w_a[a] = wi + wj - wi * wj;
        }
        for (std::size_t mu = 0; mu < n_ri_ao; ++mu) w_ri[mu] = w_a[ri_ao_atoms[mu]];
      }
      cabs_ops[pid] = build_local_cabs_pair_op(c_cabs, s_c_cabs, n_ri_ao, n_cabs, w_ri,
                                               f12_active && options.enable_local_cabs, plan);
      sum_cabs_rank += cabs_ops[pid].effective_rank;
      min_cabs_rank = std::min(min_cabs_rank, cabs_ops[pid].effective_rank);

      pair_blocks[pid] = build_pair_projected_blocks(
          active_occ[i], active_occ[j], diag, f12_active, n_aux, n_mo_full, n_cabs, occ_dim_lf,
          vir_dim_lf, fit_ops[pid], cabs_ops[pid], fit_rot, raw_coul_rot, raw_f12_rot,
          raw_f12_sq_rot, raw_f12_over_rot, raw_comm_rot, lf12_arena, total_work);
    }
  }

  // 5. Evaluate pair-local 3C(FIX) blocks (g_pair, c_raw, e_f12_raw, e_f12_uncoupled).
  std::vector<double> g_full(oo * vv, 0.0);
  std::vector<std::vector<double>> c_raw(n_pairs, std::vector<double>(vv, 0.0));
  std::vector<double> c_sp_raw(oo * vv, 0.0);
  std::vector<double> inv_gap_diagfock(n_pairs * vv, 0.0);
  std::vector<double> e_f12_raw_pair(n_pairs, 0.0);
  std::vector<double> e_f12_uncoupled_pair(n_pairs, 0.0);
  std::vector<double> e_f12_occ(n_act, 0.0);
  std::vector<double> select_i(n_occ_full, 0.0), select_j(n_occ_full, 0.0);

  double e_f12_uncoupled_total = 0.0;
  for (std::size_t i = 0; i < n_act; ++i) {
    const std::size_t i_full = active_occ[i];
    std::fill(select_i.begin(), select_i.end(), 0.0);
    select_i[i_full] = 1.0;

    for (std::size_t j = i; j < n_act; ++j) {
      const std::size_t j_full = active_occ[j];
      const std::size_t pid = pair_id(i, j);
      const bool diag = (i == j);
      const auto& blk = pair_blocks[pid];

      std::vector<double> g_ij(vv, 0.0);
      double e_f12_raw = 0.0;
      double e_c_diagfock = 0.0;

      if (f12_active) {
        if (diag) {
          pair_aot::mp2_f12_diag_Inputs din{};
          din.exchange = exch_rot.data();
          din.fit_i = blk.fit_i.data();
          din.fock = fock_rot.data();
          din.metric_double_commutator = state.metric_double_commutator.data();
          din.metric_f12 = state.metric_f12.data();
          din.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
          din.metric_f12_squared = state.metric_f12_squared.data();
          din.raw_coulomb_i = blk.raw_coul_i.data();
          din.raw_double_commutator_i = blk.raw_comm_i.data();
          din.raw_f12_i = blk.raw_f12_i.data();
          din.raw_f12_over_coulomb_i = blk.raw_f12_over_i.data();
          din.raw_f12_squared_i = blk.raw_f12_sq_i.data();
          din.select_i = select_i.data();
          const auto dout = pair_aot::run_mp2_f12_diag_cpu(n_occ_full, n_vir, n_cabs, n_aux, din,
                                                           pair_arena.data(), pair_arena.size(),
                                                           &detail::dispatch_smooth_gemm);
          total_work += pair_aot::mp2_f12_diag_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
          e_f12_raw = dout.pair_energy[0];
          std::copy_n(dout.g, vv, g_ij.data());
          std::copy_n(dout.c_direct, vv, c_raw[pid].data());
          std::copy_n(dout.inverse_gap, vv, inv_gap_diagfock.data() + pid * vv);
          for (std::size_t ab = 0; ab < vv; ++ab) {
            const double gab = g_ij[ab];
            const double cv = 0.5 * c_raw[pid][ab];
            c_sp_raw[(i * n_act + i) * vv + ab] = cv;
            e_c_diagfock -= (2.0 * gab * cv + cv * cv) * inv_gap_diagfock[pid * vv + ab];
          }
        } else {
          std::fill(select_j.begin(), select_j.end(), 0.0);
          select_j[j_full] = 1.0;
          pair_aot::mp2_f12_offdiag_Inputs oin{};
          oin.exchange = exch_rot.data();
          oin.fit_i = blk.fit_i.data();
          oin.fit_j = blk.fit_j.data();
          oin.fock = fock_rot.data();
          oin.metric_double_commutator = state.metric_double_commutator.data();
          oin.metric_f12 = state.metric_f12.data();
          oin.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
          oin.metric_f12_squared = state.metric_f12_squared.data();
          oin.raw_coulomb_j = blk.raw_coul_j.data();
          oin.raw_double_commutator_i = blk.raw_comm_i.data();
          oin.raw_double_commutator_j = blk.raw_comm_j.data();
          oin.raw_f12_i = blk.raw_f12_i.data();
          oin.raw_f12_j = blk.raw_f12_j.data();
          oin.raw_f12_over_coulomb_i = blk.raw_f12_over_i.data();
          oin.raw_f12_over_coulomb_j = blk.raw_f12_over_j.data();
          oin.raw_f12_squared_i = blk.raw_f12_sq_i.data();
          oin.raw_f12_squared_j = blk.raw_f12_sq_j.data();
          oin.select_i = select_i.data();
          oin.select_j = select_j.data();
          const auto oout = pair_aot::run_mp2_f12_offdiag_cpu(n_occ_full, n_vir, n_cabs, n_aux, oin,
                                                              pair_arena.data(), pair_arena.size(),
                                                              &detail::dispatch_smooth_gemm);
          total_work +=
              pair_aot::mp2_f12_offdiag_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
          e_f12_raw = oout.pair_energy[0];
          std::copy_n(oout.g, vv, g_ij.data());
          std::copy_n(oout.c_direct, vv, c_raw[pid].data());
          std::copy_n(oout.inverse_gap, vv, inv_gap_diagfock.data() + pid * vv);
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
      } else {
        // Ordinary local MP2 pair integral g_ij = fit_i[:, vir]^T * raw_coul_j[:, vir].
        std::vector<double> fi(n_aux * n_vir, 0.0), rj(n_aux * n_vir, 0.0);
        const auto& rc_j = diag ? blk.raw_coul_i : blk.raw_coul_j;
        for (std::size_t p = 0; p < n_aux; ++p) {
          std::copy_n(blk.fit_i.data() + p * n_ri + n_occ_full, n_vir, fi.data() + p * n_vir);
          std::copy_n(rc_j.data() + p * n_ri + n_occ_full, n_vir, rj.data() + p * n_vir);
        }
        tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_aux, fi.data(), rj.data(), g_ij.data(), 1.0, 0.0,
                         plan);
      }

      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          g_full[(i * n_act + j) * vv + a * n_vir + b] = g_ij[a * n_vir + b];
          if (!diag) {
            g_full[(j * n_act + i) * vv + b * n_vir + a] = g_ij[a * n_vir + b];
          }
        }
      }
      e_f12_raw_pair[pid] = e_f12_raw;
      e_f12_uncoupled_pair[pid] = f12_active ? (e_f12_raw - e_c_diagfock) : 0.0;
      const double contrib_unc = w_pair[pid] * e_f12_uncoupled_pair[pid];
      e_f12_uncoupled_total += contrib_unc;
      if (diag) {
        e_f12_occ[i] += w_pair[pid] * e_f12_raw;
      } else {
        e_f12_occ[i] += 0.5 * w_pair[pid] * e_f12_raw;
        e_f12_occ[j] += 0.5 * w_pair[pid] * e_f12_raw;
      }
    }
  }

  // 6. Solve exact localized ordinary MP2 and build smooth PNO virtual projectors P_pno[pid].
  const std::vector<double> t2_mp2_ord = solve_localized_mp2_amplitudes(
      n_act, n_vir, g_full, u_loc, !localized_occupied, eps_act, eps_vir, plan);
  double mp2_ord_energy = 0.0;
  std::vector<double> e_mp2_occ(n_act, 0.0);
  for (std::size_t i = 0; i < n_act; ++i) {
    for (std::size_t j = 0; j < n_act; ++j) {
      double e_ij = 0.0;
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const std::size_t ij_ab = (i * n_act + j) * vv + a * n_vir + b;
          const std::size_t ij_ba = (i * n_act + j) * vv + b * n_vir + a;
          e_ij += (2.0 * t2_mp2_ord[ij_ab] - t2_mp2_ord[ij_ba]) * g_full[ij_ab];
        }
      }
      mp2_ord_energy += e_ij;
      e_mp2_occ[i] += 0.5 * e_ij;
      e_mp2_occ[j] += 0.5 * e_ij;
    }
  }

  // Smooth symmetric PNO virtual projectors P_pno[pid] [n_vir, n_vir] from ordinary MP2 pair
  // densities D_p (identity when enable_pno_filter == false).
  std::vector<std::vector<double>> p_pno(n_pairs, std::vector<double>(vv, 0.0));
  std::vector<tensor::CpuSymmetricEigenResult> pno_eigs(n_pairs);
  double sum_pno_rank = 0.0, min_pno_rank = static_cast<double>(n_vir);
  for (std::size_t i = 0; i < n_act; ++i) {
    for (std::size_t j = i; j < n_act; ++j) {
      const std::size_t pid = pair_id(i, j);
      if (!options.enable_pno_filter) {
        for (std::size_t a = 0; a < n_vir; ++a) p_pno[pid][a * n_vir + a] = 1.0;
        sum_pno_rank += static_cast<double>(n_vir);
        continue;
      }
      const double scale_p = (i == j) ? 0.5 : 1.0;
      const double* t_ptr = t2_mp2_ord.data() + (i * n_act + j) * vv;
      std::vector<double> t_tilde(vv, 0.0);
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          t_tilde[a * n_vir + b] = 2.0 * t_ptr[a * n_vir + b] - t_ptr[b * n_vir + a];
        }
      }
      // Symmetrized pair density D = 0.5 * scale_p * (T_t T^T + T T_t^T + T_t^T T + T^T T_t).
      std::vector<double> d_mat(vv, 0.0);
      tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, t_tilde.data(), t_ptr, d_mat.data(),
                       0.5 * scale_p, 0.0, plan);
      tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, t_ptr, t_tilde.data(), d_mat.data(),
                       0.5 * scale_p, 1.0, plan);
      tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, t_tilde.data(), t_ptr, d_mat.data(),
                       0.5 * scale_p, 1.0, plan);
      tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, t_ptr, t_tilde.data(), d_mat.data(),
                       0.5 * scale_p, 1.0, plan);
      pno_eigs[pid] = tensor::cpu_symmetric_eigen(d_mat, n_vir, plan);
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
                       p_pno[pid].data(), 1.0, 0.0, plan);
      sum_pno_rank += rank;
      min_pno_rank = std::min(min_pno_rank, rank);
    }
  }

  // Build smooth pair- & PNO-weighted C-coupling `c_eff[i, j] = w_pair[p] * P_pno[p] c_sp
  // P_pno[p]`, and solve exact matched coupled MP2-F12 amplitudes `t2_mp2_f12`.
  std::vector<double> c_eff_full(oo * vv, 0.0);
  if (f12_active) {
    std::vector<double> tmp_vv(vv, 0.0), proj_vv(vv, 0.0);
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t j = i; j < n_act; ++j) {
        const std::size_t pid = pair_id(i, j);
        const double wp = w_pair[pid];
        const double* cs = c_sp_raw.data() + (i * n_act + j) * vv;
        if (!options.enable_pno_filter) {
          for (std::size_t ab = 0; ab < vv; ++ab) proj_vv[ab] = wp * cs[ab];
        } else {
          tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, p_pno[pid].data(), cs, tmp_vv.data(), 1.0,
                           0.0, plan);
          tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp_vv.data(), p_pno[pid].data(),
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
  }

  std::vector<double> rhs_mp2_f12(oo * vv, 0.0);
  for (std::size_t k = 0; k < oo * vv; ++k) rhs_mp2_f12[k] = g_full[k] + c_eff_full[k];
  const std::vector<double> t2_mp2_f12 =
      f12_active ? solve_localized_mp2_amplitudes(n_act, n_vir, rhs_mp2_f12, u_loc,
                                                  !localized_occupied, eps_act, eps_vir, plan)
                 : t2_mp2_ord;
  double e_mp2_coupled = mp2_ord_energy;
  if (f12_active) {
    e_mp2_coupled = 0.0;
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t j = 0; j < n_act; ++j) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const std::size_t ij_ab = (i * n_act + j) * vv + a * n_vir + b;
            const std::size_t ij_ba = (i * n_act + j) * vv + b * n_vir + a;
            e_mp2_coupled += (2.0 * t2_mp2_f12[ij_ab] - t2_mp2_f12[ij_ba]) * rhs_mp2_f12[ij_ab];
          }
        }
      }
    }
  }
  const double local_mp2_f12_energy =
      f12_active ? (e_mp2_coupled + e_f12_uncoupled_total) : mp2_ord_energy;
  const double mp2_f12_correction_energy =
      f12_active ? (local_mp2_f12_energy - mp2_ord_energy) : 0.0;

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

  auto accum_bar_g_pair_to_slices =
      [&](const PairProjectedBlocks& blk, bool diag, const std::vector<double>& bar_g,
          std::vector<double>& bar_fit_i, std::vector<double>& bar_raw_coul_j_or_i) {
        for (std::size_t p = 0; p < n_aux; ++p) {
          const double* fp = blk.fit_i.data() + p * n_ri + n_occ_full;
          const double* rp =
              (diag ? blk.raw_coul_i.data() : blk.raw_coul_j.data()) + p * n_ri + n_occ_full;
          double* bf = bar_fit_i.data() + p * n_ri + n_occ_full;
          double* br = bar_raw_coul_j_or_i.data() + p * n_ri + n_occ_full;
          for (std::size_t a = 0; a < n_vir; ++a) {
            double acc_f = 0.0;
            for (std::size_t b = 0; b < n_vir; ++b) {
              const double bg = bar_g[a * n_vir + b];
              acc_f += bg * rp[b];
              br[b] += fp[a] * bg;
            }
            bf[a] += acc_f;
          }
        }
      };

  // Pull back pair-local bar_c_raw[pid] -> bar_fock_rot, bar_fit_{i,j}, bar_raw_f12_{i,j},
  // bar_metric_f12 (using pair-local projected blocks).
  std::vector<double> f_vc_rot(n_vir * n_cabs, 0.0);
  if (f12_active) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t x = 0; x < n_cabs; ++x) {
        f_vc_rot[a * n_cabs + x] = fock_rot[(n_occ_full + a) * n_ri + (n_mo_full + x)];
      }
    }
  }
  auto pullback_pair_c_to_slices =
      [&](const PairProjectedBlocks& blk, bool diag, const std::vector<double>& bar_c_dir,
          std::vector<double>& bar_fit_i, std::vector<double>& bar_fit_j,
          std::vector<double>& bar_raw_f12_i, std::vector<double>& bar_raw_f12_j,
          std::vector<double>& bar_fock_rot, std::vector<double>& bar_metric_f12) {
        if (!f12_active) return;
        bool any_nz =
            std::any_of(bar_c_dir.begin(), bar_c_dir.end(), [](double v) { return v != 0.0; });
        if (!any_nz) return;
        const auto& fj = diag ? blk.fit_i : blk.fit_j;
        const auto& rfj = diag ? blk.raw_f12_i : blk.raw_f12_j;
        auto& bfj = diag ? bar_fit_i : bar_fit_j;
        auto& brfj = diag ? bar_raw_f12_i : bar_raw_f12_j;

        const auto gem_vc = build_robust_df_pair_matrix_local(
            n_aux, n_ri, n_vir, n_occ_full, n_cabs, n_mo_full, blk.fit_i, fj, blk.raw_f12_i, rfj,
            state.metric_f12, total_work);
        const auto gem_cv = build_robust_df_pair_matrix_local(
            n_aux, n_ri, n_cabs, n_mo_full, n_vir, n_occ_full, blk.fit_i, fj, blk.raw_f12_i, rfj,
            state.metric_f12, total_work);
        std::vector<double> bar_gem_vc(n_vir * n_cabs, 0.0);
        std::vector<double> bar_gem_cv(n_cabs * n_vir, 0.0);
        std::vector<double> bar_f_vc(n_vir * n_cabs, 0.0);
        tensor::cpu_gemm('N', 'N', n_vir, n_cabs, n_vir, bar_c_dir.data(), f_vc_rot.data(),
                         bar_gem_vc.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, n_cabs, n_vir, bar_c_dir.data(), gem_vc.data(),
                         bar_f_vc.data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('N', 'T', n_vir, n_cabs, n_vir, bar_c_dir.data(), gem_cv.data(),
                         bar_f_vc.data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('T', 'N', n_cabs, n_vir, n_vir, f_vc_rot.data(), bar_c_dir.data(),
                         bar_gem_cv.data(), 1.0, 0.0, plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t x = 0; x < n_cabs; ++x) {
            bar_fock_rot[(n_occ_full + a) * n_ri + (n_mo_full + x)] += bar_f_vc[a * n_cabs + x];
          }
        }
        pullback_robust_df_pair_matrix_local(n_aux, n_ri, n_vir, n_occ_full, n_cabs, n_mo_full,
                                             bar_gem_vc, blk.fit_i, fj, blk.raw_f12_i, rfj,
                                             state.metric_f12, bar_fit_i, bfj, bar_raw_f12_i, brfj,
                                             bar_metric_f12, total_work);
        pullback_robust_df_pair_matrix_local(n_aux, n_ri, n_cabs, n_mo_full, n_vir, n_occ_full,
                                             bar_gem_cv, blk.fit_i, fj, blk.raw_f12_i, rfj,
                                             state.metric_f12, bar_fit_i, bfj, bar_raw_f12_i, brfj,
                                             bar_metric_f12, total_work);
      };

  // Pull back smooth PNO projector cotangents bar_p_pno[pid] -> bar_g_full and bar_fock_rot.
  auto pullback_pno_projectors = [&](const std::vector<std::vector<double>>& bar_p_pno,
                                     std::vector<double>& bar_g_full_out,
                                     std::vector<double>& bar_fock_rot_out) {
    if (!options.enable_pno_filter) return;
    std::vector<double> bar_t2_ord(oo * vv, 0.0);
    bool any_pno = false;
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t j = i; j < n_act; ++j) {
        const std::size_t pid = pair_id(i, j);
        bool nz = std::any_of(bar_p_pno[pid].begin(), bar_p_pno[pid].end(),
                              [](double v) { return v != 0.0; });
        if (!nz) continue;
        any_pno = true;
        const std::vector<double> bar_d = detail::frechet_filter_vjp(
            pno_eigs[pid], bar_p_pno[pid], n_vir, options.pno_n_lo, options.pno_n_hi, plan);
        const double scale_p = (i == j) ? 0.5 : 1.0;
        const double* t_ptr = t2_mp2_ord.data() + (i * n_act + j) * vv;
        std::vector<double> t_tilde(vv, 0.0);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            t_tilde[a * n_vir + b] = 2.0 * t_ptr[a * n_vir + b] - t_ptr[b * n_vir + a];
          }
        }
        std::vector<double> bar_tt(vv, 0.0), bar_td(vv, 0.0);
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, bar_d.data(), t_ptr, bar_tt.data(), scale_p,
                         0.0, plan);
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, t_ptr, bar_d.data(), bar_tt.data(), scale_p,
                         1.0, plan);
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, bar_d.data(), t_tilde.data(), bar_td.data(),
                         scale_p, 0.0, plan);
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, t_tilde.data(), bar_d.data(), bar_td.data(),
                         scale_p, 1.0, plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const double bt =
                bar_td[a * n_vir + b] + 2.0 * bar_tt[a * n_vir + b] - bar_tt[b * n_vir + a];
            if (i == j) {
              bar_t2_ord[(i * n_act + i) * vv + a * n_vir + b] += bt;
            } else {
              bar_t2_ord[(i * n_act + j) * vv + a * n_vir + b] += 0.5 * bt;
              bar_t2_ord[(j * n_act + i) * vv + b * n_vir + a] += 0.5 * bt;
            }
          }
        }
      }
    }
    if (!any_pno) return;
    // A z = bar_t2_ord  ==>  z = -solve_localized_mp2_amplitudes(bar_t2_ord).
    std::vector<double> z_mp2 = solve_localized_mp2_amplitudes(
        n_act, n_vir, bar_t2_ord, u_loc, !localized_occupied, eps_act, eps_vir, plan);
    for (double& v : z_mp2) v = -v;
    for (std::size_t k = 0; k < oo * vv; ++k) bar_g_full_out[k] -= z_mp2[k];
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t j = 0; j < n_act; ++j) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const std::size_t idx = (i * n_act + j) * vv + a * n_vir + b;
            const double zt = z_mp2[idx] * t2_mp2_ord[idx];
            bar_fock_rot_out[(n_occ_full + a) * n_ri + (n_occ_full + a)] -= zt;
            bar_fock_rot_out[(n_occ_full + b) * n_ri + (n_occ_full + b)] -= zt;
          }
        }
        for (std::size_t k = 0; k < n_act; ++k) {
          double dot_ik = 0.0;
          for (std::size_t ab = 0; ab < vv; ++ab) {
            dot_ik += z_mp2[(i * n_act + j) * vv + ab] * t2_mp2_ord[(k * n_act + j) * vv + ab] +
                      z_mp2[(j * n_act + i) * vv + ab] * t2_mp2_ord[(j * n_act + k) * vv + ab];
          }
          bar_fock_rot_out[active_occ[i] * n_ri + active_occ[k]] += dot_ik;
        }
      }
    }
  };

  // Pull back `bar_c_eff_full` -> `bar_c_raw`, `bar_w_pair`, `bar_p_pno`.
  auto pullback_c_eff_to_pair_terms = [&](const std::vector<double>& bar_c_eff_full,
                                          std::vector<std::vector<double>>& bar_c_raw_out,
                                          std::vector<double>& bar_w_pair_out,
                                          std::vector<std::vector<double>>& bar_p_pno_out) {
    if (!f12_active) return;
    std::vector<double> tmp1(vv, 0.0), tmp2(vv, 0.0), bp_raw(vv, 0.0);
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t j = i; j < n_act; ++j) {
        const std::size_t pid = pair_id(i, j);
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
        if (!options.enable_pno_filter) {
          double dot = 0.0;
          for (std::size_t ab = 0; ab < vv; ++ab) {
            dot += bc_eff[ab] * cs[ab];
            bar_cs[ab] = wp * bc_eff[ab];
          }
          bar_w_pair_out[pid] += dot;
        } else {
          // proj = P cs P -> bar_w = <bc_eff, proj>, bar_cs = wp * P bc_eff P,
          // bar_P += wp * (bc_eff P cs^T + cs^T P bc_eff).
          tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, p_pno[pid].data(), cs, tmp1.data(), 1.0,
                           0.0, plan);
          tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp1.data(), p_pno[pid].data(),
                           tmp2.data(), 1.0, 0.0, plan);
          double dot = 0.0;
          for (std::size_t ab = 0; ab < vv; ++ab) dot += bc_eff[ab] * tmp2[ab];
          bar_w_pair_out[pid] += dot;

          tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, p_pno[pid].data(), bc_eff.data(),
                           tmp1.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp1.data(), p_pno[pid].data(),
                           bar_cs.data(), wp, 0.0, plan);

          // tmp1 = P * bc_eff, tmp2 = cs^T * tmp1.
          tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, cs, tmp1.data(), bp_raw.data(), wp, 0.0,
                           plan);
          // tmp1 = bc_eff * P, bp_raw += wp * tmp1 * cs^T.
          tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, bc_eff.data(), p_pno[pid].data(),
                           tmp1.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, tmp1.data(), cs, bp_raw.data(), wp, 1.0,
                           plan);
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              bar_p_pno_out[pid][a * n_vir + b] +=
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

  // Helper: accumulate stationary derivative of `scale * E_mp2_coupled(rhs, t2)` into
  // `bar_rhs_out` and `bar_fock_rot_out`.
  auto accum_stationary_mp2_energy_vjp = [&](double scale, const std::vector<double>& t2_sol,
                                             std::vector<double>& bar_rhs_out,
                                             std::vector<double>& bar_fock_rot_out) {
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t j = 0; j < n_act; ++j) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const std::size_t ij_ab = (i * n_act + j) * vv + a * n_vir + b;
            const std::size_t ij_ba = (i * n_act + j) * vv + b * n_vir + a;
            const double m_val = 2.0 * t2_sol[ij_ab] - t2_sol[ij_ba];
            bar_rhs_out[ij_ab] += scale * 2.0 * m_val;
            const double mt = scale * 2.0 * m_val * t2_sol[ij_ab];
            bar_fock_rot_out[(n_occ_full + a) * n_ri + (n_occ_full + a)] += mt;
          }
        }
        for (std::size_t k = 0; k < n_act; ++k) {
          double dot = 0.0;
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const std::size_t ij_ab = (i * n_act + j) * vv + a * n_vir + b;
              const std::size_t ij_ba = (i * n_act + j) * vv + b * n_vir + a;
              const double m_val = 2.0 * t2_sol[ij_ab] - t2_sol[ij_ba];
              dot += m_val * t2_sol[(k * n_act + j) * vv + a * n_vir + b];
            }
          }
          bar_fock_rot_out[active_occ[i] * n_ri + active_occ[k]] -= scale * 2.0 * dot;
        }
      }
    }
  };

  // Helper: fold full-pair bar_g_full [oo * vv] into per-pair slices and pull back all
  // pair-local blocks into `RotatedCotangentAccum`.
  auto pullback_pair_g_and_c_slices = [&](const std::vector<double>& bar_g_full,
                                          const std::vector<std::vector<double>>& bar_c_raw,
                                          const std::vector<double>& bar_w_pair_f12_unc,
                                          RotatedCotangentAccum& acc) {
    for (std::size_t i = 0; i < n_act; ++i) {
      const std::size_t i_full = active_occ[i];
      std::fill(select_i.begin(), select_i.end(), 0.0);
      select_i[i_full] = 1.0;
      for (std::size_t j = i; j < n_act; ++j) {
        const std::size_t j_full = active_occ[j];
        const std::size_t pid = pair_id(i, j);
        const bool diag = (i == j);
        const auto& blk = pair_blocks[pid];

        std::vector<double> bar_fit_i(n_aux * n_ri, 0.0);
        std::vector<double> bar_fit_j(diag ? 0 : n_aux * n_ri, 0.0);
        std::vector<double> bar_rc_i(n_aux * n_ri, 0.0);
        std::vector<double> bar_rc_j(diag ? 0 : n_aux * n_ri, 0.0);
        std::vector<double> bar_f12_i(f12_active ? n_aux * n_ri : 0, 0.0);
        std::vector<double> bar_f12_j((f12_active && !diag) ? n_aux * n_ri : 0, 0.0);
        std::vector<double> bar_f12_sq_i(f12_active ? n_aux * n_ri : 0, 0.0);
        std::vector<double> bar_f12_sq_j((f12_active && !diag) ? n_aux * n_ri : 0, 0.0);
        std::vector<double> bar_f12_ovr_i(f12_active ? n_aux * n_ri : 0, 0.0);
        std::vector<double> bar_f12_ovr_j((f12_active && !diag) ? n_aux * n_ri : 0, 0.0);
        std::vector<double> bar_comm_i(f12_active ? n_aux * n_ri : 0, 0.0);
        std::vector<double> bar_comm_j((f12_active && !diag) ? n_aux * n_ri : 0, 0.0);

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
        std::vector<double> bar_c_ij =
            bar_c_raw.empty() ? std::vector<double>(vv, 0.0) : bar_c_raw[pid];

        // Optional pullback of `w_unc * (e_f12_raw - e_c_diagfock)` (for local MP2-F12!).
        const double w_unc = bar_w_pair_f12_unc.empty() ? 0.0 : bar_w_pair_f12_unc[pid];
        if (f12_active && w_unc != 0.0) {
          // Part A: +w_unc * d(e_f12_raw) via compiler-generated mp2_f12_{diag,offdiag}_vjp.
          if (diag) {
            pair_aot::mp2_f12_diag_vjp_Inputs dv{};
            dv.bar_pair_energy = &w_unc;
            dv.exchange = exch_rot.data();
            dv.fit_i = blk.fit_i.data();
            dv.fock = fock_rot.data();
            dv.metric_double_commutator = state.metric_double_commutator.data();
            dv.metric_f12 = state.metric_f12.data();
            dv.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
            dv.metric_f12_squared = state.metric_f12_squared.data();
            dv.raw_coulomb_i = blk.raw_coul_i.data();
            dv.raw_double_commutator_i = blk.raw_comm_i.data();
            dv.raw_f12_i = blk.raw_f12_i.data();
            dv.raw_f12_over_coulomb_i = blk.raw_f12_over_i.data();
            dv.raw_f12_squared_i = blk.raw_f12_sq_i.data();
            dv.select_i = select_i.data();
            const auto dvo = pair_aot::run_mp2_f12_diag_vjp_cpu(
                n_occ_full, n_vir, n_cabs, n_aux, dv, pair_arena.data(), pair_arena.size(),
                &detail::dispatch_smooth_gemm);
            total_work +=
                pair_aot::mp2_f12_diag_vjp_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
            for (std::size_t k = 0; k < n_ri * n_ri; ++k) {
              acc.bar_fock_rot[k] += dvo.bar_fock[k];
              acc.bar_exch_rot[k] += dvo.bar_exchange[k];
            }
            for (std::size_t k = 0; k < n_aux * n_ri; ++k) {
              bar_fit_i[k] += dvo.bar_fit_i[k];
              bar_rc_i[k] += dvo.bar_raw_coulomb_i[k];
              bar_f12_i[k] += dvo.bar_raw_f12_i[k];
              bar_f12_sq_i[k] += dvo.bar_raw_f12_squared_i[k];
              bar_f12_ovr_i[k] += dvo.bar_raw_f12_over_coulomb_i[k];
              bar_comm_i[k] += dvo.bar_raw_double_commutator_i[k];
            }
            for (std::size_t k = 0; k < n_aux * n_aux; ++k) {
              acc.bar_metric_f12[k] += dvo.bar_metric_f12[k];
              acc.bar_metric_f12_sq[k] += dvo.bar_metric_f12_squared[k];
              acc.bar_metric_f12_ovr[k] += dvo.bar_metric_f12_over_coulomb[k];
              acc.bar_metric_comm[k] += dvo.bar_metric_double_commutator[k];
            }
            // Part B: -w_unc * d(e_c_diagfock) where -e_c_diagfock = +(2 g c_sp + c_sp^2)*inv_g.
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                const std::size_t ab = a * n_vir + b;
                const double gab = g_full[(i * n_act + i) * vv + ab];
                const double cv = c_sp_raw[(i * n_act + i) * vv + ab];
                const double inv_g = inv_gap_diagfock[pid * vv + ab];
                bar_g_ij[ab] += w_unc * 2.0 * cv * inv_g;
                bar_c_ij[ab] += w_unc * 0.5 * 2.0 * (gab + cv) * inv_g;
                const double bgap = -w_unc * (2.0 * gab * cv + cv * cv) * inv_g * inv_g;
                acc.bar_fock_rot[(n_occ_full + a) * n_ri + (n_occ_full + a)] += bgap;
                acc.bar_fock_rot[(n_occ_full + b) * n_ri + (n_occ_full + b)] += bgap;
                acc.bar_fock_rot[i_full * n_ri + i_full] -= 2.0 * bgap;
              }
            }
          } else {
            std::fill(select_j.begin(), select_j.end(), 0.0);
            select_j[j_full] = 1.0;
            pair_aot::mp2_f12_offdiag_vjp_Inputs ov_in{};
            ov_in.bar_pair_energy = &w_unc;
            ov_in.exchange = exch_rot.data();
            ov_in.fit_i = blk.fit_i.data();
            ov_in.fit_j = blk.fit_j.data();
            ov_in.fock = fock_rot.data();
            ov_in.metric_double_commutator = state.metric_double_commutator.data();
            ov_in.metric_f12 = state.metric_f12.data();
            ov_in.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
            ov_in.metric_f12_squared = state.metric_f12_squared.data();
            ov_in.raw_coulomb_j = blk.raw_coul_j.data();
            ov_in.raw_double_commutator_i = blk.raw_comm_i.data();
            ov_in.raw_double_commutator_j = blk.raw_comm_j.data();
            ov_in.raw_f12_i = blk.raw_f12_i.data();
            ov_in.raw_f12_j = blk.raw_f12_j.data();
            ov_in.raw_f12_over_coulomb_i = blk.raw_f12_over_i.data();
            ov_in.raw_f12_over_coulomb_j = blk.raw_f12_over_j.data();
            ov_in.raw_f12_squared_i = blk.raw_f12_sq_i.data();
            ov_in.raw_f12_squared_j = blk.raw_f12_sq_j.data();
            ov_in.select_i = select_i.data();
            ov_in.select_j = select_j.data();
            const auto ovo = pair_aot::run_mp2_f12_offdiag_vjp_cpu(
                n_occ_full, n_vir, n_cabs, n_aux, ov_in, pair_arena.data(), pair_arena.size(),
                &detail::dispatch_smooth_gemm);
            total_work +=
                pair_aot::mp2_f12_offdiag_vjp_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
            for (std::size_t k = 0; k < n_ri * n_ri; ++k) {
              acc.bar_fock_rot[k] += ovo.bar_fock[k];
              acc.bar_exch_rot[k] += ovo.bar_exchange[k];
            }
            for (std::size_t k = 0; k < n_aux * n_ri; ++k) {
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
            for (std::size_t k = 0; k < n_aux * n_aux; ++k) {
              acc.bar_metric_f12[k] += ovo.bar_metric_f12[k];
              acc.bar_metric_f12_sq[k] += ovo.bar_metric_f12_squared[k];
              acc.bar_metric_f12_ovr[k] += ovo.bar_metric_f12_over_coulomb[k];
              acc.bar_metric_comm[k] += ovo.bar_metric_double_commutator[k];
            }
            // Part B: -w_unc * d(e_c_diagfock) for off-diagonal i < j:
            // -e_c_diagfock = +2 * sum_{a,b} [(2*(g+c)-(g^T+c^T))*(g+c) - (2*g-g^T)*g] * inv_g.
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                const std::size_t ab = a * n_vir + b;
                const std::size_t ba = b * n_vir + a;
                const double gab = g_full[(i * n_act + j) * vv + ab];
                const double gba = g_full[(i * n_act + j) * vv + ba];
                const double cab = c_sp_raw[(i * n_act + j) * vv + ab];
                const double cba = c_sp_raw[(i * n_act + j) * vv + ba];
                const double inv_g = inv_gap_diagfock[pid * vv + ab];
                const double mab = gab + cab;
                const double mba = gba + cba;
                bar_g_ij[ab] += w_unc * 2.0 * (4.0 * cab - 2.0 * cba) * inv_g;
                const double dm = w_unc * 2.0 * (4.0 * mab - 2.0 * mba) * inv_g;
                bar_c_ij[ab] += 0.375 * dm;
                bar_c_ij[ba] += 0.125 * dm;
                const double diff_q = (2.0 * mab - mba) * mab - (2.0 * gab - gba) * gab;
                const double bgap = -w_unc * 2.0 * diff_q * inv_g * inv_g;
                acc.bar_fock_rot[(n_occ_full + a) * n_ri + (n_occ_full + a)] += bgap;
                acc.bar_fock_rot[(n_occ_full + b) * n_ri + (n_occ_full + b)] += bgap;
                acc.bar_fock_rot[i_full * n_ri + i_full] -= bgap;
                acc.bar_fock_rot[j_full * n_ri + j_full] -= bgap;
              }
            }
          }
        }

        accum_bar_g_pair_to_slices(blk, diag, bar_g_ij, bar_fit_i, diag ? bar_rc_i : bar_rc_j);
        pullback_pair_c_to_slices(blk, diag, bar_c_ij, bar_fit_i, bar_fit_j, bar_f12_i, bar_f12_j,
                                  acc.bar_fock_rot, acc.bar_metric_f12);

        pullback_pair_projected_blocks(
            i, j, i_full, j_full, diag, f12_active, n_aux, n_mo_full, n_cabs, n_ri_ao, n_atoms,
            occ_dim_lf, vir_dim_lf, options.fit_gamma, options.fit_lo, options.fit_hi,
            options.cabs_lo, options.cabs_hi, d_atom, aux_atoms, ri_ao_atoms, j_corr, c_cabs, s_ri,
            s_c_cabs, fit_ops[pid], cabs_ops[pid], blk, raw_coul_rot, raw_f12_rot, raw_f12_sq_rot,
            raw_f12_over_rot, raw_comm_rot, bar_fit_i, bar_fit_j, bar_rc_i, bar_rc_j, bar_f12_i,
            bar_f12_j, bar_f12_sq_i, bar_f12_sq_j, bar_f12_ovr_i, bar_f12_ovr_j, bar_comm_i,
            bar_comm_j, acc, lf12_arena, plan, total_work);
      }
    }
  };

  // 7. Compute exact analytic forces for HF, ordinary local MP2, and matched pair-local MP2-F12.
  double cpl_res_max = 0.0;
  std::vector<double> hf_forces;
  std::vector<double> mp2_ord_forces;
  std::vector<double> local_mp2_f12_forces;
  std::vector<double> mp2_f12_corr_forces;
  if (options.compute_forces) {
    hf_forces = session.hf_forces();

    // 7a. Ordinary local MP2 force.
    {
      RotatedCotangentAccum ord_acc(n_occ_full, n_act, n_atoms, n_ri, n_ri_ao, n_cabs, n_aux,
                                    n_mo_full, false);
      std::vector<double> bar_g_ord(oo * vv, 0.0);
      accum_stationary_mp2_energy_vjp(1.0, t2_mp2_ord, bar_g_ord, ord_acc.bar_fock_rot);
      pullback_pair_g_and_c_slices(bar_g_ord, {}, {}, ord_acc);
      const auto ord_cot = finalize_canonical_cotangents(
          ord_acc, state, fock_ri, exchange_ri, b_mo_corr, fit_coul_obs, raw_coul_obs, n_frz, n_act,
          n_atoms, n_ri_ao, obs_ao_atoms, l_act, s_l_act, u_loc, u_full, r_ri, localized_occupied,
          pm_res, plan, cpl_res_max);
      mp2_ord_forces = session.pullback_forces(ord_cot, total_work);
    }

    // 7b. Matched pair-local MP2-F12 force (equals mp2_ord_forces when !f12_active).
    if (!f12_active) {
      local_mp2_f12_forces = mp2_ord_forces;
      mp2_f12_corr_forces.assign(ncoord, 0.0);
    } else {
      RotatedCotangentAccum f12_acc(n_occ_full, n_act, n_atoms, n_ri, n_ri_ao, n_cabs, n_aux,
                                    n_mo_full, false);
      std::vector<double> bar_rhs_f12(oo * vv, 0.0);
      accum_stationary_mp2_energy_vjp(1.0, t2_mp2_f12, bar_rhs_f12, f12_acc.bar_fock_rot);
      std::vector<double> bar_g_f12 = bar_rhs_f12;
      std::vector<std::vector<double>> bar_c_raw_f12(n_pairs, std::vector<double>(vv, 0.0));
      std::vector<double> bar_w_pair_f12(n_pairs, 0.0);
      std::vector<std::vector<double>> bar_p_pno_f12(n_pairs, std::vector<double>(vv, 0.0));
      pullback_c_eff_to_pair_terms(bar_rhs_f12, bar_c_raw_f12, bar_w_pair_f12, bar_p_pno_f12);
      pullback_pno_projectors(bar_p_pno_f12, bar_g_f12, f12_acc.bar_fock_rot);
      for (std::size_t i = 0; i < n_act; ++i) {
        for (std::size_t j = i; j < n_act; ++j) {
          const std::size_t pid = pair_id(i, j);
          bar_w_pair_f12[pid] += e_f12_uncoupled_pair[pid];
          accum_bar_w_pair_to_d_atom(i, j, pid, bar_w_pair_f12[pid], f12_acc);
        }
      }
      pullback_pair_g_and_c_slices(bar_g_f12, bar_c_raw_f12, w_pair, f12_acc);
      const auto f12_cot = finalize_canonical_cotangents(
          f12_acc, state, fock_ri, exchange_ri, b_mo_corr, fit_coul_obs, raw_coul_obs, n_frz, n_act,
          n_atoms, n_ri_ao, obs_ao_atoms, l_act, s_l_act, u_loc, u_full, r_ri, localized_occupied,
          pm_res, plan, cpl_res_max);
      local_mp2_f12_forces = session.pullback_forces(f12_cot, total_work);
      mp2_f12_corr_forces.assign(ncoord, 0.0);
      for (std::size_t c = 0; c < ncoord; ++c) {
        mp2_f12_corr_forces[c] = local_mp2_f12_forces[c] - mp2_ord_forces[c];
      }
    }
  }

  // 8. Optional Local CCSD-F12b & exact matched subtraction `E_local_CCSD-F12b -
  // E_matched_local_MP2-F12`.
  double delta_ccsd_f12b_energy = 0.0;
  std::vector<double> delta_ccsd_f12b_forces;
  std::size_t ccsd_iters = 0;
  double ccsd_res_norm = 0.0;
  std::size_t lam_iters = 0;
  double lam_res_norm = 0.0;
  if (options.compute_forces) {
    delta_ccsd_f12b_forces.assign(ncoord, 0.0);
  }

  if (options.include_ccsd) {
    // 8a. Build rotated-frame RCCSD integrals, overriding ovov/ovvo with pair-local g_full so
    // MP2-F12 and CCSD-F12b share the identical pair-local Coulomb fitting operator K_ij.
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
            const double val = g_full[(i * n_act + j) * vv + a * n_vir + b];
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
    if (f12_active) {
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
              fg_tile[al * right + bl] = fg_obs[left_idx[a0 + al] * n_mo_full + right_idx[b0 + bl]];
            }
          }
          vtile_aot::cc_f12_v_tile_Inputs vin{};
          vin.fit_left = fit_left.data();
          vin.geminal_coulomb = fg_tile.data();
          vin.geminal_obs = gem_obs.data();
          vin.raw_coulomb_right = raw_right.data();
          const auto vout = vtile_aot::run_cc_f12_v_tile_cpu(n_mo_full, n_aux, left, right, vin,
                                                             vtile_arena.data(), vtile_arena.size(),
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
    if (f12_active) {
      for (std::size_t i = 0; i < n_act; ++i) {
        for (std::size_t j = i; j < n_act; ++j) {
          const std::size_t pid = pair_id(i, j);
          const bool diag = (i == j);
          const auto& blk = pair_blocks[pid];
          const auto& fj = diag ? blk.fit_i : blk.fit_j;
          const auto& rf12_j = diag ? blk.raw_f12_i : blk.raw_f12_j;
          const auto& rf12_ovr_j = diag ? blk.raw_f12_over_i : blk.raw_f12_over_j;
          const auto gem_obs = build_robust_df_pair_matrix_local(
              n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, blk.fit_i, fj, blk.raw_f12_i, rf12_j,
              state.metric_f12, total_work);
          const auto fg_obs = build_robust_df_pair_matrix_local(
              n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, blk.fit_i, fj, blk.raw_f12_over_i,
              rf12_ovr_j, state.metric_f12_over_coulomb, total_work);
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

    // Evaluate `r2_mp2_lin(t2)` [oo * vv] = g_full + c_eff_full + A(F_oo, eps_v) * t2.
    auto eval_r2_mp2_lin = [&](const std::vector<double>& t2_in) -> std::vector<double> {
      std::vector<double> out = rhs_mp2_f12;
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
    auto eval_local_ccsd_f12_residual = [&](const std::vector<double>& t1_in,
                                            const std::vector<double>& t2_in, double& e_conv_out,
                                            std::vector<double>& r1_out,
                                            std::vector<double>& r2_out,
                                            std::vector<double>* inc_r2_save = nullptr) {
      std::vector<double> df_s(ov, 0.0), df_d(oo * vv, 0.0);
      for (std::size_t q = 0; q < n_aux; ++q) {
        core_aot::df_rccsd_virtual_primal_Inputs vin{};
        vin.bov = b_ov.data() + q * ov;
        vin.bvv = b_vv.data() + q * vv;
        vin.t1 = t1_in.data();
        vin.t2 = t2_in.data();
        const auto vout = core_aot::run_df_rccsd_virtual_primal_cpu(
            n_act, n_vir, vin, virt_arena.data(), virt_arena.size(), &detail::dispatch_smooth_gemm);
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
          n_act, n_vir, cin, core_arena.data(), core_arena.size(), &detail::dispatch_smooth_gemm);
      total_work += core_aot::df_rccsd_core_primal_contraction_work(n_act, n_vir);
      e_conv_out = *cout.correlation_energy;
      r1_out.assign(cout.singles_residual, cout.singles_residual + ov);
      std::vector<double> r2_tot(cout.doubles_residual, cout.doubles_residual + oo * vv);

      if (f12_active) {
        for (std::size_t i = 0; i < n_act; ++i) {
          std::fill(act_sel_m.begin(), act_sel_m.end(), 0.0);
          act_sel_m[i] = 1.0;
          {
            const std::size_t pid = pair_id(i, i);
            lf12::pair_local_f12_res_diag_Inputs din{};
            din.fock_coupling_vv = c_raw[pid].data();
            din.p_vir = p_pno[pid].data();
            din.select_m = act_sel_m.data();
            din.t1 = t1_in.data();
            din.v_ov = v_ov_raw[pid].data();
            din.v_vo = v_vo_raw[pid].data();
            din.v_vv = v_vv_raw[pid].data();
            din.w_pair = &w_pair[pid];
            const auto dout = lf12::run_pair_local_f12_res_diag_cpu(
                n_aux, n_ri, c_dim, n_act, n_vir, din, lf12_arena.data(), lf12_arena.size(),
                &detail::dispatch_smooth_gemm);
            total_work +=
                lf12::pair_local_f12_res_diag_contraction_work(n_aux, n_ri, c_dim, n_act, n_vir);
            for (std::size_t a = 0; a < n_vir; ++a) r1_out[i * n_vir + a] += dout.singles_m[a];
            for (std::size_t ab = 0; ab < vv; ++ab)
              r2_tot[(i * n_act + i) * vv + ab] += dout.doubles_mn[ab];
          }
          for (std::size_t j = i + 1; j < n_act; ++j) {
            std::fill(act_sel_n.begin(), act_sel_n.end(), 0.0);
            act_sel_n[j] = 1.0;
            const std::size_t pid = pair_id(i, j);
            lf12::pair_local_f12_res_offdiag_Inputs oin{};
            oin.fock_coupling_vv = c_raw[pid].data();
            oin.p_vir = p_pno[pid].data();
            oin.select_m = act_sel_m.data();
            oin.select_n = act_sel_n.data();
            oin.t1 = t1_in.data();
            oin.v_ov = v_ov_raw[pid].data();
            oin.v_vo = v_vo_raw[pid].data();
            oin.v_vv = v_vv_raw[pid].data();
            oin.w_pair = &w_pair[pid];
            const auto oout = lf12::run_pair_local_f12_res_offdiag_cpu(
                n_aux, n_ri, c_dim, n_act, n_vir, oin, lf12_arena.data(), lf12_arena.size(),
                &detail::dispatch_smooth_gemm);
            total_work +=
                lf12::pair_local_f12_res_offdiag_contraction_work(n_aux, n_ri, c_dim, n_act, n_vir);
            for (std::size_t a = 0; a < n_vir; ++a) {
              r1_out[i * n_vir + a] += oout.singles_m[a];
              r1_out[j * n_vir + a] += oout.singles_n[a];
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

      // Smooth MP2-anchored local doubles residual:
      //   R2_loc[i,j] = r2_mp2_lin[i,j] + w_pair[p] * P_pno[p] (r2_tot[i,j] - r2_mp2_lin[i,j])
      //   P_pno[p].
      const bool need_anchor = options.enable_pair_screening || options.enable_pno_filter;
      if (!need_anchor) {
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
          const double* src = inc_r2.data() + (i * n_act + j) * vv;
          double* dst = r2_out.data() + (i * n_act + j) * vv;
          if (!options.enable_pno_filter) {
            for (std::size_t ab = 0; ab < vv; ++ab) dst[ab] += wp * src[ab];
          } else {
            tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, p_pno[pid].data(), src, tmp_vv.data(),
                             1.0, 0.0, plan);
            tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp_vv.data(), p_pno[pid].data(),
                             proj_vv.data(), wp, 0.0, plan);
            for (std::size_t ab = 0; ab < vv; ++ab) dst[ab] += proj_vv[ab];
          }
        }
      }
      if (inc_r2_save != nullptr) *inc_r2_save = std::move(inc_r2);
    };

    // Exact canonical-frame Jacobi preconditioner step for arbitrary localized U_loc:
    // solves A_1 dt1 = -r1 and A_2 dt2 = -r2 in closed form.
    auto precondition_step = [&](const std::vector<double>& r1_in, const std::vector<double>& r2_in,
                                 std::vector<double>& dt1_out, std::vector<double>& dt2_out) {
      dt1_out.assign(ov, 0.0);
      if (!localized_occupied) {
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
        tensor::cpu_gemm('T', 'N', n_act, n_vir, n_act, u_loc.data(), r1_can.data(), dt1_out.data(),
                         1.0, 0.0, plan);
      }
      dt2_out = solve_localized_mp2_amplitudes(n_act, n_vir, r2_in, u_loc, !localized_occupied,
                                               eps_act, eps_vir, plan);
    };

    // 8d. Converge smooth local CCSD-F12b amplitudes with DIIS.
    std::vector<double> t1(ov, 0.0);
    std::vector<double> t2 = t2_mp2_f12;
    const double amp_tol = std::min(options.amplitude_tolerance, 1.0e-11);
    const double eng_tol = std::min(options.energy_tolerance, 1.0e-12);
    std::vector<std::vector<double>> diis_vecs, diis_errs;
    double prev_e = std::numeric_limits<double>::quiet_NaN();
    double e_cc_conv = 0.0;
    bool converged = false;
    std::vector<double> final_inc_r2;

    for (std::size_t iter = 1; iter <= options.max_iterations; ++iter) {
      std::vector<double> r1, r2;
      eval_local_ccsd_f12_residual(t1, t2, e_cc_conv, r1, r2, &final_inc_r2);
      double rsq = 0.0;
      for (double v : r1) rsq += v * v;
      for (double v : r2) rsq += v * v;
      ccsd_res_norm = std::sqrt(rsq / static_cast<double>(std::max<std::size_t>(1, ov + oo * vv)));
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
    std::vector<std::vector<double>> bar_p_pno_cc(n_pairs, std::vector<double>(vv, 0.0));
    if (options.compute_forces && f12_active) {
      for (std::size_t p = 0; p < n_pairs; ++p) {
        bar_v_vv_cc[p].assign(vv, 0.0);
        bar_v_vo_cc[p].assign(n_vir * n_act, 0.0);
        bar_v_ov_cc[p].assign(n_act * n_vir, 0.0);
      }
    }

    if (f12_active) {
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
          cein.p_vir = p_pno[pid].data();
          cein.t2_ij = t2.data() + (i * n_act + i) * vv;
          cein.w_pair = &w_pair[pid];
          const auto ceout = lf12::run_pair_local_f12_c_energy_diag_cpu(
              n_aux, n_ri, c_dim, 1, n_vir, cein, lf12_arena.data(), lf12_arena.size(),
              &detail::dispatch_smooth_gemm);
          total_work +=
              lf12::pair_local_f12_c_energy_diag_contraction_work(n_aux, n_ri, c_dim, 1, n_vir);
          e_c_couple += ceout.energy[0];

          for (std::size_t a = 0; a < n_vir; ++a) {
            t1_1[a] = t1[i * n_vir + a];
            v_ov_1[a] = v_ov_raw[pid][i * n_vir + a];
            v_vo_1[a] = v_vo_raw[pid][a * n_act + i];
          }
          lf12::pair_local_f12b_back_coupling_Inputs bcin{};
          bcin.p_vir = p_pno[pid].data();
          bcin.t1 = t1_1.data();
          bcin.t2 = t2.data() + (i * n_act + i) * vv;
          bcin.v_ov = v_ov_1.data();
          bcin.v_vo = v_vo_1.data();
          bcin.v_vv = v_vv_raw[pid].data();
          bcin.w_pair = &w_pair[pid];
          const auto bcout = lf12::run_pair_local_f12b_back_coupling_cpu(
              n_aux, n_ri, c_dim, 1, n_vir, bcin, lf12_arena.data(), lf12_arena.size(),
              &detail::dispatch_smooth_gemm);
          total_work +=
              lf12::pair_local_f12b_back_coupling_contraction_work(n_aux, n_ri, c_dim, 1, n_vir);
          e_v_s_couple += 0.5 * bcout.back_coupling[0];

          if (options.compute_forces) {
            lf12::pair_local_f12_c_energy_diag_vjp_Inputs cvin{};
            cvin.bar_energy = &bar_one;
            cvin.c_vv = cein.c_vv;
            cvin.p_vir = cein.p_vir;
            cvin.t2_ij = cein.t2_ij;
            cvin.w_pair = cein.w_pair;
            const auto cvout = lf12::run_pair_local_f12_c_energy_diag_vjp_cpu(
                n_aux, n_ri, c_dim, 1, n_vir, cvin, lf12_arena.data(), lf12_arena.size(),
                &detail::dispatch_smooth_gemm);
            total_work += lf12::pair_local_f12_c_energy_diag_vjp_contraction_work(n_aux, n_ri,
                                                                                  c_dim, 1, n_vir);
            bar_w_pair_cc[pid] += cvout.bar_w_pair[0];
            for (std::size_t k = 0; k < vv; ++k) {
              bar_p_pno_cc[pid][k] += cvout.bar_p_vir[k];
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
                n_aux, n_ri, c_dim, 1, n_vir, bvin, lf12_arena.data(), lf12_arena.size(),
                &detail::dispatch_smooth_gemm);
            total_work += lf12::pair_local_f12b_back_coupling_vjp_contraction_work(n_aux, n_ri,
                                                                                   c_dim, 1, n_vir);
            bar_w_pair_cc[pid] += bvout.bar_w_pair[0];
            for (std::size_t k = 0; k < vv; ++k) {
              bar_p_pno_cc[pid][k] += bvout.bar_p_vir[k];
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
          lf12::pair_local_f12_c_energy_offdiag_Inputs cein{};
          cein.c_vv = c_raw[pid].data();
          cein.p_vir = p_pno[pid].data();
          cein.t2_ij = t2.data() + (i * n_act + j) * vv;
          cein.w_pair = &w_pair[pid];
          const auto ceout = lf12::run_pair_local_f12_c_energy_offdiag_cpu(
              n_aux, n_ri, c_dim, 2, n_vir, cein, lf12_arena.data(), lf12_arena.size(),
              &detail::dispatch_smooth_gemm);
          total_work +=
              lf12::pair_local_f12_c_energy_offdiag_contraction_work(n_aux, n_ri, c_dim, 2, n_vir);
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
          obcin.p_vir = p_pno[pid].data();
          obcin.t1 = t1_2.data();
          obcin.t2 = t2_2.data();
          obcin.v_ov = v_ov_2.data();
          obcin.v_vo = v_vo_2.data();
          obcin.v_vv = v_vv_raw[pid].data();
          obcin.w_pair = &w_pair[pid];
          const auto obcout = lf12::run_pair_local_f12b_back_coupling_cpu(
              n_aux, n_ri, c_dim, 2, n_vir, obcin, lf12_arena.data(), lf12_arena.size(),
              &detail::dispatch_smooth_gemm);
          total_work +=
              lf12::pair_local_f12b_back_coupling_contraction_work(n_aux, n_ri, c_dim, 2, n_vir);
          e_v_s_couple += 1.25 * obcout.back_coupling[1] - 0.25 * obcout.back_coupling[2];

          if (options.compute_forces) {
            lf12::pair_local_f12_c_energy_offdiag_vjp_Inputs cvin{};
            cvin.bar_energy = &bar_one;
            cvin.c_vv = cein.c_vv;
            cvin.p_vir = cein.p_vir;
            cvin.t2_ij = cein.t2_ij;
            cvin.w_pair = cein.w_pair;
            const auto cvout = lf12::run_pair_local_f12_c_energy_offdiag_vjp_cpu(
                n_aux, n_ri, c_dim, 2, n_vir, cvin, lf12_arena.data(), lf12_arena.size(),
                &detail::dispatch_smooth_gemm);
            total_work += lf12::pair_local_f12_c_energy_offdiag_vjp_contraction_work(
                n_aux, n_ri, c_dim, 2, n_vir);
            bar_w_pair_cc[pid] += cvout.bar_w_pair[0];
            for (std::size_t k = 0; k < vv; ++k) {
              bar_p_pno_cc[pid][k] += cvout.bar_p_vir[k];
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
                n_aux, n_ri, c_dim, 2, n_vir, bvin, lf12_arena.data(), lf12_arena.size(),
                &detail::dispatch_smooth_gemm);
            total_work += lf12::pair_local_f12b_back_coupling_vjp_contraction_work(n_aux, n_ri,
                                                                                   c_dim, 2, n_vir);
            bar_w_pair_cc[pid] += bvout.bar_w_pair[0];
            for (std::size_t k = 0; k < vv; ++k) {
              bar_p_pno_cc[pid][k] += bvout.bar_p_vir[k];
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

    // Exact matched subtraction at cardinal B_CC: E_f12_uncoupled cancels identically!
    delta_ccsd_f12b_energy = (e_cc_conv + e_c_couple + e_v_s_couple) - e_mp2_coupled;

    // 8f. Solve exact local CCSD-F12b Lambda and pull back delta_ccsd_f12b forces.
    if (options.compute_forces) {
      RotatedCotangentAccum cc_acc(n_occ_full, n_act, n_atoms, n_ri, n_ri_ao, n_cabs, n_aux,
                                   n_mo_full, true);
      std::vector<double> bar_g_cc(oo * vv, 0.0);

      // Direct energy gradient wrt (t1, t2) from `df_rccsd_core_rhs` (integral energy terms
      // are accumulated together with Lambda terms via `df_rccsd_core_parameter_{fov,ovov}` below).
      {
        const double bar_e = 1.0;
        core_aot::df_rccsd_core_rhs_Inputs rin{};
        rin.bar_correlation_energy = &bar_e;
        rin.fov = g_fov.data();
        rin.ovov = g_ovov.data();
        rin.t1 = t1.data();
        const auto rout = core_aot::run_df_rccsd_core_rhs_cpu(
            n_act, n_vir, rin, core_arena.data(), core_arena.size(), &detail::dispatch_smooth_gemm);
        total_work += core_aot::df_rccsd_core_rhs_contraction_work(n_act, n_vir);
        for (std::size_t k = 0; k < ov; ++k) grad_t1[k] += rout.bar_t1[k];
        for (std::size_t k = 0; k < oo * vv; ++k) grad_t2[k] += rout.bar_t2[k];
      }

      // Subtract matched E_mp2_coupled direct derivative (-1.0 * E_mp2_coupled).
      {
        std::vector<double> bar_rhs_sub(oo * vv, 0.0);
        accum_stationary_mp2_energy_vjp(-1.0, t2_mp2_f12, bar_rhs_sub, cc_acc.bar_fock_rot);
        for (std::size_t k = 0; k < oo * vv; ++k) bar_g_cc[k] += bar_rhs_sub[k];
        pullback_c_eff_to_pair_terms(bar_rhs_sub, bar_c_raw_cc, bar_w_pair_cc, bar_p_pno_cc);
      }

      // VJP of local residual `(R1_loc, R2_loc)` wrt `(t1, t2)` and optionally integrals/domains.
      const bool need_anchor = options.enable_pair_screening || options.enable_pno_filter;
      auto eval_local_residual_vjp = [&](const std::vector<double>& bar_r1,
                                         const std::vector<double>& bar_r2_loc,
                                         std::vector<double>& bar_t1_out,
                                         std::vector<double>& bar_t2_out, bool need_integral_vjp) {
        bar_t1_out.assign(ov, 0.0);
        bar_t2_out.assign(oo * vv, 0.0);

        // Split bar_r2_loc through smooth MP2-anchor into (bar_r2_tot, bar_r2_lin).
        std::vector<double> bar_r2_tot = bar_r2_loc;
        std::vector<double> bar_r2_lin;
        if (need_anchor) {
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
              if (!options.enable_pno_filter) {
                for (std::size_t ab = 0; ab < vv; ++ab) {
                  bt[ab] = wp * br[ab];
                  bl[ab] = br[ab] - bt[ab];
                }
                if (need_integral_vjp) {
                  const double* inc = final_inc_r2.data() + (i * n_act + j) * vv;
                  double dot = 0.0;
                  for (std::size_t ab = 0; ab < vv; ++ab) dot += br[ab] * inc[ab];
                  bar_w_pair_cc[pid] += dot;
                }
              } else {
                tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, p_pno[pid].data(), br, tmp1.data(),
                                 1.0, 0.0, plan);
                tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp1.data(), p_pno[pid].data(), bt,
                                 wp, 0.0, plan);
                for (std::size_t ab = 0; ab < vv; ++ab) bl[ab] = br[ab] - bt[ab];
                if (need_integral_vjp) {
                  const double* inc = final_inc_r2.data() + (i * n_act + j) * vv;
                  // bar_w += <br, P inc P>
                  tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, p_pno[pid].data(), inc,
                                   tmp1.data(), 1.0, 0.0, plan);
                  tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp1.data(), p_pno[pid].data(),
                                   tmp2.data(), 1.0, 0.0, plan);
                  double dot = 0.0;
                  for (std::size_t ab = 0; ab < vv; ++ab) dot += br[ab] * tmp2[ab];
                  bar_w_pair_cc[pid] += dot;
                  // bar_P += wp * sym(br P inc^T + inc^T P br).
                  tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, p_pno[pid].data(), br,
                                   tmp1.data(), 1.0, 0.0, plan);
                  tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, inc, tmp1.data(), bp_raw.data(),
                                   wp, 0.0, plan);
                  tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, br, p_pno[pid].data(),
                                   tmp1.data(), 1.0, 0.0, plan);
                  tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, tmp1.data(), inc, bp_raw.data(),
                                   wp, 1.0, plan);
                  for (std::size_t a = 0; a < n_vir; ++a) {
                    for (std::size_t b = 0; b < n_vir; ++b) {
                      bar_p_pno_cc[pid][a * n_vir + b] +=
                          0.5 * (bp_raw[a * n_vir + b] + bp_raw[b * n_vir + a]);
                    }
                  }
                }
              }
            }
          }

          // Pull back bar_r2_lin through r2_mp2_lin(t2) = g_full + c_eff + A(F_oo, eps_v) * t2.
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
            for (std::size_t k = 0; k < oo * vv; ++k) bar_g_cc[k] += bar_r2_lin[k];
            pullback_c_eff_to_pair_terms(bar_r2_lin, bar_c_raw_cc, bar_w_pair_cc, bar_p_pno_cc);
            for (std::size_t i = 0; i < n_act; ++i) {
              for (std::size_t j = 0; j < n_act; ++j) {
                for (std::size_t a = 0; a < n_vir; ++a) {
                  for (std::size_t b = 0; b < n_vir; ++b) {
                    const std::size_t idx = (i * n_act + j) * vv + a * n_vir + b;
                    const double bt = bar_r2_lin[idx] * t2[idx];
                    cc_acc.bar_fock_rot[(n_occ_full + a) * n_ri + (n_occ_full + a)] += bt;
                    cc_acc.bar_fock_rot[(n_occ_full + b) * n_ri + (n_occ_full + b)] += bt;
                  }
                }
                for (std::size_t k = 0; k < n_act; ++k) {
                  double dot = 0.0;
                  for (std::size_t ab = 0; ab < vv; ++ab) {
                    dot += bar_r2_lin[(i * n_act + j) * vv + ab] * t2[(k * n_act + j) * vv + ab] +
                           bar_r2_lin[(j * n_act + i) * vv + ab] * t2[(j * n_act + k) * vv + ab];
                  }
                  cc_acc.bar_fock_rot[active_occ[i] * n_ri + active_occ[k]] -= dot;
                }
              }
            }
          }
        }

        // Core DF-RCCSD amplitude transpose (`df_rccsd_core_transpose` +
        // `df_rccsd_virtual_amplitude_vjp`) and optional parameter/integral pullbacks.
        if (!need_integral_vjp) {
          core_aot::df_rccsd_core_transpose_Inputs tin{};
          tin.bar_doubles_residual = bar_r2_tot.data();
          tin.bar_singles_residual = bar_r1.data();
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
            vvin.bar_df_virtual_singles = bar_r1.data();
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
        } else {
          const double bar_e = 1.0;
          {
            core_aot::df_rccsd_core_parameter_foo_Inputs in{};
            in.bar_doubles_residual = bar_r2_tot.data();
            in.bar_singles_residual = bar_r1.data();
            in.t1 = t1.data();
            in.t2 = t2.data();
            const auto out = core_aot::run_df_rccsd_core_parameter_foo_cpu(
                n_act, n_vir, in, core_arena.data(), core_arena.size(),
                &detail::dispatch_smooth_gemm);
            total_work += core_aot::df_rccsd_core_parameter_foo_contraction_work(n_act, n_vir);
            for (std::size_t i = 0; i < n_act; ++i)
              for (std::size_t j = 0; j < n_act; ++j)
                cc_acc.bar_fock_rot[active_occ[i] * n_ri + active_occ[j]] +=
                    out.bar_foo[i * n_act + j];
          }
          {
            core_aot::df_rccsd_core_parameter_fov_Inputs in{};
            in.bar_correlation_energy = &bar_e;
            in.bar_doubles_residual = bar_r2_tot.data();
            in.bar_singles_residual = bar_r1.data();
            in.t1 = t1.data();
            in.t2 = t2.data();
            const auto out = core_aot::run_df_rccsd_core_parameter_fov_cpu(
                n_act, n_vir, in, core_arena.data(), core_arena.size(),
                &detail::dispatch_smooth_gemm);
            total_work += core_aot::df_rccsd_core_parameter_fov_contraction_work(n_act, n_vir);
            for (std::size_t i = 0; i < n_act; ++i) {
              for (std::size_t a = 0; a < n_vir; ++a) {
                const double val = out.bar_fov[i * n_vir + a];
                cc_acc.bar_fock_rot[active_occ[i] * n_ri + vir_full[a]] += 0.5 * val;
                cc_acc.bar_fock_rot[vir_full[a] * n_ri + active_occ[i]] += 0.5 * val;
              }
            }
          }
          {
            core_aot::df_rccsd_core_parameter_fvv_Inputs in{};
            in.bar_doubles_residual = bar_r2_tot.data();
            in.bar_singles_residual = bar_r1.data();
            in.t1 = t1.data();
            in.t2 = t2.data();
            const auto out = core_aot::run_df_rccsd_core_parameter_fvv_cpu(
                n_act, n_vir, in, core_arena.data(), core_arena.size(),
                &detail::dispatch_smooth_gemm);
            total_work += core_aot::df_rccsd_core_parameter_fvv_contraction_work(n_act, n_vir);
            for (std::size_t a = 0; a < n_vir; ++a)
              for (std::size_t b = 0; b < n_vir; ++b)
                cc_acc.bar_fock_rot[vir_full[a] * n_ri + vir_full[b]] += out.bar_fvv[a * n_vir + b];
          }
          // Route bar_ovov + bar_ovvo directly into pair-local bar_g_cc!
          {
            core_aot::df_rccsd_core_parameter_ovov_Inputs in{};
            in.bar_correlation_energy = &bar_e;
            in.bar_doubles_residual = bar_r2_tot.data();
            in.bar_singles_residual = bar_r1.data();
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
                    bar_g_cc[(i * n_act + j) * vv + a * n_vir + b] +=
                        out.bar_ovov[(i * n_vir + a) * ov + (j * n_vir + b)];
          }
          {
            core_aot::df_rccsd_core_parameter_ovvo_Inputs in{};
            in.bar_doubles_residual = bar_r2_tot.data();
            in.bar_singles_residual = bar_r1.data();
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
                    bar_g_cc[(i * n_act + j) * vv + a * n_vir + b] +=
                        out.bar_ovvo[((i * n_vir + a) * n_vir + b) * n_act + j];
          }
          std::vector<double> bar_b_oo(n_aux * oo, 0.0), bar_b_ov(n_aux * ov, 0.0),
              bar_b_vv(n_aux * vv, 0.0);
          if (n_aux > 0) {
            {
              core_aot::df_rccsd_core_parameter_oovv_Inputs in{};
              in.bar_doubles_residual = bar_r2_tot.data();
              in.bar_singles_residual = bar_r1.data();
              in.t1 = t1.data();
              in.t2 = t2.data();
              const auto out = core_aot::run_df_rccsd_core_parameter_oovv_cpu(
                  n_act, n_vir, in, core_arena.data(), core_arena.size(),
                  &detail::dispatch_smooth_gemm);
              total_work += core_aot::df_rccsd_core_parameter_oovv_contraction_work(n_act, n_vir);
              tensor::cpu_gemm('N', 'T', n_aux, oo, vv, b_vv.data(), out.bar_oovv, bar_b_oo.data(),
                               1.0, 1.0, plan);
              tensor::cpu_gemm('N', 'N', n_aux, vv, oo, b_oo.data(), out.bar_oovv, bar_b_vv.data(),
                               1.0, 1.0, plan);
            }
            {
              core_aot::df_rccsd_core_parameter_ovoo_Inputs in{};
              in.bar_doubles_residual = bar_r2_tot.data();
              in.bar_singles_residual = bar_r1.data();
              in.t1 = t1.data();
              in.t2 = t2.data();
              const auto out = core_aot::run_df_rccsd_core_parameter_ovoo_cpu(
                  n_act, n_vir, in, core_arena.data(), core_arena.size(),
                  &detail::dispatch_smooth_gemm);
              total_work += core_aot::df_rccsd_core_parameter_ovoo_contraction_work(n_act, n_vir);
              tensor::cpu_gemm('N', 'T', n_aux, ov, oo, b_oo.data(), out.bar_ovoo, bar_b_ov.data(),
                               1.0, 1.0, plan);
              tensor::cpu_gemm('N', 'N', n_aux, oo, ov, b_ov.data(), out.bar_ovoo, bar_b_oo.data(),
                               1.0, 1.0, plan);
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
              vvin.bar_df_virtual_singles = bar_r1.data();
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
            double* bdst = cc_acc.bar_b_mo_rot.data() + p * n_mo_full * n_mo_full;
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
        if (f12_active) {
          for (std::size_t i = 0; i < n_act; ++i) {
            std::fill(act_sel_m.begin(), act_sel_m.end(), 0.0);
            act_sel_m[i] = 1.0;
            {
              const std::size_t pid = pair_id(i, i);
              lf12::pair_local_f12_res_diag_vjp_Inputs din{};
              din.bar_doubles_mn = bar_r2_tot.data() + (i * n_act + i) * vv;
              din.bar_singles_m = bar_r1.data() + i * n_vir;
              din.fock_coupling_vv = c_raw[pid].data();
              din.p_vir = p_pno[pid].data();
              din.select_m = act_sel_m.data();
              din.t1 = t1.data();
              din.v_ov = v_ov_raw[pid].data();
              din.v_vo = v_vo_raw[pid].data();
              din.v_vv = v_vv_raw[pid].data();
              din.w_pair = &w_pair[pid];
              const auto dout = lf12::run_pair_local_f12_res_diag_vjp_cpu(
                  n_aux, n_ri, c_dim, n_act, n_vir, din, lf12_arena.data(), lf12_arena.size(),
                  &detail::dispatch_smooth_gemm);
              total_work += lf12::pair_local_f12_res_diag_vjp_contraction_work(n_aux, n_ri, c_dim,
                                                                               n_act, n_vir);
              for (std::size_t k = 0; k < ov; ++k) bar_t1_out[k] += dout.bar_t1[k];
              if (need_integral_vjp) {
                bar_w_pair_cc[pid] += dout.bar_w_pair[0];
                for (std::size_t k = 0; k < vv; ++k) {
                  bar_p_pno_cc[pid][k] += dout.bar_p_vir[k];
                  bar_c_raw_cc[pid][k] += dout.bar_fock_coupling_vv[k];
                  bar_v_vv_cc[pid][k] += dout.bar_v_vv[k];
                }
                for (std::size_t k = 0; k < n_act * n_vir; ++k) {
                  bar_v_ov_cc[pid][k] += dout.bar_v_ov[k];
                  bar_v_vo_cc[pid][k] += dout.bar_v_vo[k];
                }
              }
            }
            for (std::size_t j = i + 1; j < n_act; ++j) {
              std::fill(act_sel_n.begin(), act_sel_n.end(), 0.0);
              act_sel_n[j] = 1.0;
              const std::size_t pid = pair_id(i, j);
              std::vector<double> bar_d_mn(vv, 0.0);
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  bar_d_mn[a * n_vir + b] = bar_r2_tot[(i * n_act + j) * vv + a * n_vir + b] +
                                            bar_r2_tot[(j * n_act + i) * vv + b * n_vir + a];
                }
              }
              lf12::pair_local_f12_res_offdiag_vjp_Inputs oin{};
              oin.bar_doubles_mn = bar_d_mn.data();
              oin.bar_singles_m = bar_r1.data() + i * n_vir;
              oin.bar_singles_n = bar_r1.data() + j * n_vir;
              oin.fock_coupling_vv = c_raw[pid].data();
              oin.p_vir = p_pno[pid].data();
              oin.select_m = act_sel_m.data();
              oin.select_n = act_sel_n.data();
              oin.t1 = t1.data();
              oin.v_ov = v_ov_raw[pid].data();
              oin.v_vo = v_vo_raw[pid].data();
              oin.v_vv = v_vv_raw[pid].data();
              oin.w_pair = &w_pair[pid];
              const auto oout = lf12::run_pair_local_f12_res_offdiag_vjp_cpu(
                  n_aux, n_ri, c_dim, n_act, n_vir, oin, lf12_arena.data(), lf12_arena.size(),
                  &detail::dispatch_smooth_gemm);
              total_work += lf12::pair_local_f12_res_offdiag_vjp_contraction_work(
                  n_aux, n_ri, c_dim, n_act, n_vir);
              for (std::size_t k = 0; k < ov; ++k) bar_t1_out[k] += oout.bar_t1[k];
              if (need_integral_vjp) {
                bar_w_pair_cc[pid] += oout.bar_w_pair[0];
                for (std::size_t k = 0; k < vv; ++k) {
                  bar_p_pno_cc[pid][k] += oout.bar_p_vir[k];
                  bar_c_raw_cc[pid][k] += oout.bar_fock_coupling_vv[k];
                  bar_v_vv_cc[pid][k] += oout.bar_v_vv[k];
                }
                for (std::size_t k = 0; k < n_act * n_vir; ++k) {
                  bar_v_ov_cc[pid][k] += oout.bar_v_ov[k];
                  bar_v_vo_cc[pid][k] += oout.bar_v_vo[k];
                }
              }
            }
          }
        }
      };

      // Solve exact linear local CCSD-F12b Lambda equation: grad_t + (dR_loc/dt)^T * lam = 0.
      std::vector<double> lam1(ov, 0.0), lam2(oo * vv, 0.0);
      std::vector<std::vector<double>> l_vecs, l_errs;
      bool lam_conv = false;
      for (std::size_t iter = 1; iter <= options.max_iterations; ++iter) {
        std::vector<double> jt1, jt2;
        eval_local_residual_vjp(lam1, lam2, jt1, jt2, false);
        std::vector<double> lr1(ov, 0.0), lr2(oo * vv, 0.0);
        double rsq = 0.0;
        for (std::size_t k = 0; k < ov; ++k) {
          lr1[k] = grad_t1[k] + jt1[k];
          rsq += lr1[k] * lr1[k];
        }
        for (std::size_t k = 0; k < oo * vv; ++k) {
          lr2[k] = grad_t2[k] + jt2[k];
          rsq += lr2[k] * lr2[k];
        }
        lam_res_norm = std::sqrt(rsq / static_cast<double>(std::max<std::size_t>(1, ov + oo * vv)));
        lam_iters = iter;
        if (lam_res_norm < amp_tol) {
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
            "compute_smooth_pair_local_f12_cpu: local CCSD-F12b Lambda failed to converge");
      }

      // Final integral/domain/V/C/PNO pullback at converged (lam1, lam2).
      {
        std::vector<double> dummy1, dummy2;
        eval_local_residual_vjp(lam1, lam2, dummy1, dummy2, true);
      }

      // Pull back smooth PNO projectors -> bar_g_cc & bar_fock_rot.
      pullback_pno_projectors(bar_p_pno_cc, bar_g_cc, cc_acc.bar_fock_rot);

      // Pull back w_pair -> bar_d_atom.
      for (std::size_t i = 0; i < n_act; ++i) {
        for (std::size_t j = i; j < n_act; ++j) {
          const std::size_t pid = pair_id(i, j);
          accum_bar_w_pair_to_d_atom(i, j, pid, bar_w_pair_cc[pid], cc_acc);
        }
      }

      // Pull back pair-local bar_v_{vv,vo,ov}_cc via compiler-generated `cc_f12_v_tile_vjp`
      // and pair-local robust DF + fit_op + cabs_op!
      if (f12_active) {
        auto pullback_v_block =
            [&](const std::vector<double>& gem_obs, const std::vector<std::size_t>& left_idx,
                const std::vector<std::size_t>& right_idx, const std::vector<double>& bar_v_block,
                std::vector<double>& bar_gem_obs, std::vector<double>& bar_fg_obs) {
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
                      std::copy_n(raw_coul_obs_rot.data() +
                                      (p * n_mo_full + right_idx[b0 + bl]) * n_mo_full,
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
                      double* dst = cc_acc.bar_fit_coul_obs_rot.data() +
                                    (p * n_mo_full + left_idx[a0 + al]) * n_mo_full;
                      const double* src = vout.bar_fit_left + (p * left + al) * n_mo_full;
                      for (std::size_t q = 0; q < n_mo_full; ++q) dst[q] += src[q];
                    }
                    for (std::size_t bl = 0; bl < right; ++bl) {
                      double* dst = cc_acc.bar_raw_coul_obs_rot.data() +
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
            const auto& fj = diag ? blk.fit_i : blk.fit_j;
            const auto& rf12_j = diag ? blk.raw_f12_i : blk.raw_f12_j;
            const auto& rf12_ovr_j = diag ? blk.raw_f12_over_i : blk.raw_f12_over_j;
            const auto gem_obs = build_robust_df_pair_matrix_local(
                n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, blk.fit_i, fj, blk.raw_f12_i, rf12_j,
                state.metric_f12, total_work);
            std::vector<double> bar_gem_obs(n_mo_full * n_mo_full, 0.0);
            std::vector<double> bar_fg_obs(n_mo_full * n_mo_full, 0.0);
            pullback_v_block(gem_obs, vir_full, vir_full, bar_v_vv_cc[pid], bar_gem_obs,
                             bar_fg_obs);
            if (diag) {
              std::vector<double> bvo = bar_v_vo_cc[pid];
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t k = 0; k < n_act; ++k) {
                  bvo[a * n_act + k] += bar_v_ov_cc[pid][k * n_vir + a];
                }
              }
              pullback_v_block(gem_obs, vir_full, active_occ, bvo, bar_gem_obs, bar_fg_obs);
            } else {
              pullback_v_block(gem_obs, vir_full, active_occ, bar_v_vo_cc[pid], bar_gem_obs,
                               bar_fg_obs);
              pullback_v_block(gem_obs, active_occ, vir_full, bar_v_ov_cc[pid], bar_gem_obs,
                               bar_fg_obs);
            }

            std::vector<double> bf_i(n_aux * n_ri, 0.0), bf_j(diag ? 0 : n_aux * n_ri, 0.0);
            std::vector<double> br_f12_i(n_aux * n_ri, 0.0), br_f12_j(diag ? 0 : n_aux * n_ri, 0.0);
            std::vector<double> br_ovr_i(n_aux * n_ri, 0.0), br_ovr_j(diag ? 0 : n_aux * n_ri, 0.0);
            pullback_robust_df_pair_matrix_local(
                n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, bar_gem_obs, blk.fit_i, fj, blk.raw_f12_i,
                rf12_j, state.metric_f12, bf_i, diag ? bf_i : bf_j, br_f12_i,
                diag ? br_f12_i : br_f12_j, cc_acc.bar_metric_f12, total_work);
            pullback_robust_df_pair_matrix_local(
                n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, bar_fg_obs, blk.fit_i, fj,
                blk.raw_f12_over_i, rf12_ovr_j, state.metric_f12_over_coulomb, bf_i,
                diag ? bf_i : bf_j, br_ovr_i, diag ? br_ovr_i : br_ovr_j, cc_acc.bar_metric_f12_ovr,
                total_work);

            const std::vector<double> empty_vec;
            pullback_pair_projected_blocks(
                i, j, active_occ[i], active_occ[j], diag, f12_active, n_aux, n_mo_full, n_cabs,
                n_ri_ao, n_atoms, occ_dim_lf, vir_dim_lf, options.fit_gamma, options.fit_lo,
                options.fit_hi, options.cabs_lo, options.cabs_hi, d_atom, aux_atoms, ri_ao_atoms,
                j_corr, c_cabs, s_ri, s_c_cabs, fit_ops[pid], cabs_ops[pid], blk, raw_coul_rot,
                raw_f12_rot, raw_f12_sq_rot, raw_f12_over_rot, raw_comm_rot, bf_i, bf_j, empty_vec,
                empty_vec, br_f12_i, br_f12_j, empty_vec, empty_vec, br_ovr_i, br_ovr_j, empty_vec,
                empty_vec, cc_acc, lf12_arena, plan, total_work);
          }
        }
      }

      // Pull back bar_g_cc and bar_c_raw_cc through pair-local projected blocks.
      pullback_pair_g_and_c_slices(bar_g_cc, bar_c_raw_cc, {}, cc_acc);

      const auto cc_cot = finalize_canonical_cotangents(
          cc_acc, state, fock_ri, exchange_ri, b_mo_corr, fit_coul_obs, raw_coul_obs, n_frz, n_act,
          n_atoms, n_ri_ao, obs_ao_atoms, l_act, s_l_act, u_loc, u_full, r_ri, localized_occupied,
          pm_res, plan, cpl_res_max);
      delta_ccsd_f12b_forces = session.pullback_forces(cc_cot, total_work);
    }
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
  res.total_energy = res.hf_energy + res.cabs_singles_energy + res.local_ccsd_f12b_corr_energy;

  if (options.compute_forces) {
    res.hf_forces = std::move(hf_forces);
    res.cabs_singles_forces = std::move(cabs_singles_forces);
    res.mp2_ordinary_forces = std::move(mp2_ord_forces);
    res.mp2_f12_correction_forces = std::move(mp2_f12_corr_forces);
    res.local_mp2_f12_forces = std::move(local_mp2_f12_forces);
    res.delta_local_ccsd_f12b_forces = std::move(delta_ccsd_f12b_forces);
    res.total_forces.assign(ncoord, 0.0);
    for (std::size_t c = 0; c < ncoord; ++c) {
      res.total_forces[c] = res.hf_forces[c] + res.cabs_singles_forces[c] +
                            res.local_mp2_f12_forces[c] + res.delta_local_ccsd_f12b_forces[c];
    }
  }

  res.n_occ_full = n_occ_full;
  res.n_frozen_core = n_frz;
  res.n_act = n_act;
  res.n_vir = n_vir;
  res.n_cabs = n_cabs;
  res.n_aux = n_aux;
  res.n_aux_jk = n_aux_jk;
  res.n_obs_ao = n_obs_ao;
  res.separate_jk_fit = (options.df_jk_aux_system != nullptr);
  res.f12_active = f12_active;
  res.ccsd_active = options.include_ccsd;
  res.localized_occupied = localized_occupied;
  res.corr_metric_rank = session.corr_coulomb_metric_rank();
  const double inv_pairs = n_pairs > 0 ? (1.0 / static_cast<double>(n_pairs)) : 0.0;
  res.mean_pair_weight = sum_w_pair * inv_pairs;
  res.min_pair_weight = min_w_pair;
  res.mean_local_fit_rank = sum_fit_rank * inv_pairs;
  res.min_local_fit_rank = min_fit_rank;
  res.mean_local_cabs_rank = sum_cabs_rank * inv_pairs;
  res.min_local_cabs_rank = min_cabs_rank;
  res.mean_pno_rank = sum_pno_rank * inv_pairs;
  res.min_pno_rank = min_pno_rank;
  res.ccsd_iterations = ccsd_iters;
  res.ccsd_residual_norm = ccsd_res_norm;
  res.lambda_iterations = lam_iters;
  res.lambda_residual_norm = lam_res_norm;
  res.cpl_residual_norm = cpl_res_max;
  res.contraction_work = total_work;
  if (f12_active) {
    res.method_identity =
        options.include_ccsd ? "pair_local_ccsd_f12b_3c_fix" : "pair_local_mp2_f12_3c_fix";
  } else {
    res.method_identity = options.include_ccsd ? "pair_local_ccsd" : "pair_local_mp2";
  }
  res.mo_coefficients_obs = state.mo_coefficients_obs;
  res.obs_overlap = state.obs_overlap;
  res.localization_rotation = std::move(u_loc);
  res.mp2_occ_energies = std::move(e_mp2_occ);
  res.f12_occ_energies = std::move(e_f12_occ);
  return res;
}

}  // namespace generativeqc::local_cc
