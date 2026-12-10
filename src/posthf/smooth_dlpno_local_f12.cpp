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
#include "f12/generated_smooth_spatial_cpu.hpp"
#include "generativeqc/generativeqc.hpp"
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
  const auto out = lf12::run_pair_local_cabs_project_cpu(
      n_aux, n_ri, n_mo_full, n_cabs, n_occ_dim, n_vir_dim, in, aot_arena.data(), aot_arena.size(),
      &detail::dispatch_smooth_gemm);
  work_acc += lf12::pair_local_cabs_project_contraction_work(n_aux, n_ri, n_mo_full, n_cabs,
                                                             n_occ_dim, n_vir_dim);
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
      n_aux, n_ri, n_mo_full, n_cabs, n_occ_dim, n_vir_dim, in, aot_arena.data(), aot_arena.size(),
      &detail::dispatch_smooth_gemm);
  work_acc += lf12::pair_local_cabs_project_vjp_contraction_work(n_aux, n_ri, n_mo_full, n_cabs,
                                                                 n_occ_dim, n_vir_dim);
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
        n_aux, n_ri, n_mo_full, c_dim, n_occ_dim, n_vir_dim, in, aot_arena.data(), aot_arena.size(),
        &detail::dispatch_smooth_gemm);
    work_acc += lf12::pair_local_f12_fit_apply_contraction_work(n_aux, n_ri, n_mo_full, c_dim,
                                                                n_occ_dim, n_vir_dim);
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
  std::vector<double> bar_c_obs_vir;                  // [n_obs_ao, n_vir] (PAO U_v = S^{1/2} C_v)
  std::vector<double> bar_s_obs_extra;                // [n_obs_ao, n_obs_ao] (PAO S^{1/2} Frechet)
  // Optional OBS correlation DF cotangents in the rotated active occupied frame:
  std::vector<double> bar_b_mo_rot;          // [n_aux, n_mo_full, n_mo_full]
  std::vector<double> bar_fit_coul_obs_rot;  // [n_aux, n_mo_full, n_mo_full]
  std::vector<double> bar_raw_coul_obs_rot;  // [n_aux, n_mo_full, n_mo_full]

  RotatedCotangentAccum(std::size_t n_occ_full, std::size_t n_act, std::size_t n_atoms,
                        std::size_t n_ri, std::size_t n_ri_ao, std::size_t n_cabs,
                        std::size_t n_aux, std::size_t n_mo_full, std::size_t n_obs_ao,
                        std::size_t n_vir, bool with_obs_df)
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
        bar_d_atom(n_act * n_atoms, 0.0),
        bar_c_obs_vir(n_obs_ao * n_vir, 0.0),
        bar_s_obs_extra(n_obs_ao * n_obs_ao, 0.0) {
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
          n_aux, n_ri, n_mo_full, c_dim, n_occ_dim, n_vir_dim, in, aot_arena.data(),
          aot_arena.size(), &detail::dispatch_smooth_gemm);
      work_acc += lf12::pair_local_f12_fit_apply_vjp_contraction_work(n_aux, n_ri, n_mo_full, c_dim,
                                                                      n_occ_dim, n_vir_dim);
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
    const std::vector<double>& raw_coul_obs, const std::vector<std::size_t>& active_occ,
    std::size_t n_act, std::size_t n_atoms, std::size_t n_ri_ao,
    const std::vector<std::size_t>& obs_ao_atoms, const std::vector<double>& l_act,
    const std::vector<double>& s_l_act, const std::vector<double>& u_loc,
    const std::vector<double>& u_full, const std::vector<double>& r_ri, bool localized_occupied,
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
  std::vector<double> bar_s_obs_extra = acc.bar_s_obs_extra;
  if (bar_s_obs_extra.size() != n_obs_ao * n_obs_ao) {
    bar_s_obs_extra.assign(n_obs_ao * n_obs_ao, 0.0);
  }
  if (acc.bar_c_obs_vir.size() == n_obs_ao * n_vir) {
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        bar_c_obs_extra[mu * n_mo_full + (n_occ_full + a)] += acc.bar_c_obs_vir[mu * n_vir + a];
      }
    }
  }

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
        bar_u_act[i * n_act + k] = bar_u_full[active_occ[i] * n_occ_full + active_occ[k]];
      }
    }
  }
  if (any_d_atom) {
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
    std::vector<double> bar_c_act_cpl(n_obs_ao * n_act, 0.0);
    const double cpl_res = detail::pullback_cpl_pipek_mezey(
        *pm_res, state.obs_overlap, bar_u_act, plan, bar_c_act_cpl, n_act, bar_s_obs_extra, 0);
    for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
      for (std::size_t i = 0; i < n_act; ++i) {
        bar_c_obs_extra[mu * n_mo_full + active_occ[i]] += bar_c_act_cpl[mu * n_act + i];
      }
    }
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
  f12_opts.linalg_plan = plan;

  const auto session = f12::MolecularF12ForceSession::prepare(
      obs_system, cabs_system, df_aux_system, options.compute_forces, f12_opts,
      /*build_obs_corr_df=*/true, /*retain_local_f12_domain_data=*/true);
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
        checked_add(checked_mul(n_aux, checked_mul(n_mo_full, n_mo_full)),
                    checked_mul(n_aux, checked_mul(n_obs_ao, n_obs_ao)));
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

  // Allocate reusable AOT arenas for smooth_local_f12_aot, smooth_spatial_aot, and
  // mp2_pair_generated.
  namespace lf12 = smooth_local_f12_aot;
  namespace pair_aot = generativeqc::f12::mp2_pair_generated;
  namespace sp_aot = generativeqc::cc::smooth_spatial_aot;
  const std::size_t occ_dim_lf = std::max<std::size_t>(2, n_occ_full);
  const std::size_t vir_dim_lf = std::max<std::size_t>(1, n_vir);
  const std::size_t lf12_arena_sz = std::max({
      lf12::pair_local_f12_fit_apply_arena_elements(n_aux, n_ri, n_mo_full, c_dim, occ_dim_lf,
                                                    vir_dim_lf),
      lf12::pair_local_f12_fit_apply_vjp_arena_elements(n_aux, n_ri, n_mo_full, c_dim, occ_dim_lf,
                                                        vir_dim_lf),
      lf12::pair_local_cabs_project_arena_elements(n_aux, n_ri, n_mo_full, c_dim, occ_dim_lf,
                                                   vir_dim_lf),
      lf12::pair_local_cabs_project_vjp_arena_elements(n_aux, n_ri, n_mo_full, c_dim, occ_dim_lf,
                                                       vir_dim_lf),
      lf12::pair_local_f12_res_diag_arena_elements(n_aux, n_ri, n_mo_full, c_dim, occ_dim_lf,
                                                   vir_dim_lf),
      lf12::pair_local_f12_res_diag_vjp_arena_elements(n_aux, n_ri, n_mo_full, c_dim, occ_dim_lf,
                                                       vir_dim_lf),
      lf12::pair_local_f12_res_offdiag_arena_elements(n_aux, n_ri, n_mo_full, c_dim, occ_dim_lf,
                                                      vir_dim_lf),
      lf12::pair_local_f12_res_offdiag_vjp_arena_elements(n_aux, n_ri, n_mo_full, c_dim, occ_dim_lf,
                                                          vir_dim_lf),
      lf12::pair_local_f12b_back_coupling_arena_elements(n_aux, n_ri, n_mo_full, c_dim, occ_dim_lf,
                                                         vir_dim_lf),
      lf12::pair_local_f12b_back_coupling_vjp_arena_elements(n_aux, n_ri, n_mo_full, c_dim,
                                                             occ_dim_lf, vir_dim_lf),
      lf12::pair_local_f12_c_energy_diag_arena_elements(n_aux, n_ri, n_mo_full, c_dim, occ_dim_lf,
                                                        vir_dim_lf),
      lf12::pair_local_f12_c_energy_diag_vjp_arena_elements(n_aux, n_ri, n_mo_full, c_dim,
                                                            occ_dim_lf, vir_dim_lf),
      lf12::pair_local_f12_c_energy_offdiag_arena_elements(n_aux, n_ri, n_mo_full, c_dim,
                                                           occ_dim_lf, vir_dim_lf),
      lf12::pair_local_f12_c_energy_offdiag_vjp_arena_elements(n_aux, n_ri, n_mo_full, c_dim,
                                                               occ_dim_lf, vir_dim_lf),
      lf12::pair_local_f12_offdiag_fx_arena_elements(n_aux, n_ri, n_mo_full, c_dim, occ_dim_lf,
                                                     vir_dim_lf),
      lf12::pair_local_f12_offdiag_fx_vjp_arena_elements(n_aux, n_ri, n_mo_full, c_dim, occ_dim_lf,
                                                         vir_dim_lf),
      lf12::pair_local_f12_anchored_singles_arena_elements(n_aux, n_ri, n_mo_full, c_dim,
                                                           occ_dim_lf, vir_dim_lf),
      lf12::pair_local_f12_anchored_singles_vjp_arena_elements(n_aux, n_ri, n_mo_full, c_dim,
                                                               occ_dim_lf, vir_dim_lf),
  });
  std::vector<double> lf12_arena(lf12_arena_sz, 0.0);

  // Smooth C2 PAO virtual projectors F_pao[pid] from U_v = S_obs^{1/2} C_vir (#3621 §3a).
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
  if (options.enable_pao_domain) {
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
    const std::size_t sp_arena_sz =
        std::max(sp_aot::smooth_spatial_pao_gram_arena_elements(n_obs_ao, n_vir),
                 sp_aot::smooth_spatial_pao_gram_vjp_arena_elements(n_obs_ao, n_vir));
    sp_arena.assign(sp_arena_sz, 0.0);
  }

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
        sp_aot::smooth_spatial_pao_gram_Inputs gin{u_v_pao.data(), w_pao_ao[pid].data()};
        const auto gout = sp_aot::run_smooth_spatial_pao_gram_cpu(
            n_obs_ao, n_vir, gin, sp_arena.data(), sp_arena.size(), &detail::dispatch_smooth_gemm);
        total_work += sp_aot::smooth_spatial_pao_gram_contraction_work(n_obs_ao, n_vir);
        std::vector<double> a_mat(gout.gram, gout.gram + vv);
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
        e_f12_occ[i] += contrib_unc;
      } else {
        e_f12_occ[i] += 0.5 * contrib_unc;
        e_f12_occ[j] += 0.5 * contrib_unc;
      }
    }
  }

  // 5b. Off-diagonal active occupied Fock-X 3C(FIX) coupling (#3621 §2a):
  //     E_fx = -sum_{i < k} F_ik * sum_j w_pair(i, j) * w_pair(k, j) * (7/8 X_{kj,ij} + 1/8
  //     X_{kj,ji})
  //     Restores exact active occupied-orbital rotation invariance in full support.
  const bool run_offdiag_fx = f12_active && (n_act > 1);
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
        const bool diag = (p == q);
        const auto& blk = pair_blocks[pid];
        const auto& fj = diag ? blk.fit_i : blk.fit_j;
        const auto& rf12_j = diag ? blk.raw_f12_i : blk.raw_f12_j;
        const auto& rf12_sq_j = diag ? blk.raw_f12_sq_i : blk.raw_f12_sq_j;
        gem_obs_pair[pid] = build_robust_df_pair_matrix_local(n_aux, n_ri, n_mo_full, 0, n_mo_full,
                                                              0, blk.fit_i, fj, blk.raw_f12_i,
                                                              rf12_j, state.metric_f12, total_work);
        gem_oc_pair[pid] = build_robust_df_pair_matrix_local(
            n_aux, n_ri, n_occ_full, 0, n_cabs, n_mo_full, blk.fit_i, fj, blk.raw_f12_i, rf12_j,
            state.metric_f12, total_work);
        gem_co_pair[pid] = build_robust_df_pair_matrix_local(
            n_aux, n_ri, n_cabs, n_mo_full, n_occ_full, 0, blk.fit_i, fj, blk.raw_f12_i, rf12_j,
            state.metric_f12, total_work);
        f2_occ_pair[pid] = build_robust_df_pair_matrix_local(
            n_aux, n_ri, n_occ_full, 0, n_occ_full, 0, blk.fit_i, fj, blk.raw_f12_sq_i, rf12_sq_j,
            state.metric_f12_squared, total_work);
      }
    }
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

  // 6. Layered smooth virtual projectors (PAO, independent MP2-PNO, CC-PNO) and exact localized
  //    low-order MP2 & coupled MP2-F12 amplitudes.
  //    Low-order MP2 and MP2-F12 depend ONLY on (F_pao, P_mp2), never on P_cc, so shifting the
  //    CC-PNO window preserves matched low-order MP2/MP2-F12 energy and forces identically.
  auto apply_pair_sym_proj = [&](const std::vector<std::vector<double>>& proj,
                                 const std::vector<double>& src, bool active) {
    if (!active) return src;
    std::vector<double> dst(oo * vv, 0.0);
    std::vector<double> tmp_vv(vv, 0.0), out_vv(vv, 0.0);
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t j = i; j < n_act; ++j) {
        const std::size_t pid = pair_id(i, j);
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

  const std::vector<double> g_pao = apply_pair_sym_proj(f_pao, g_full, options.enable_pao_domain);
  const std::vector<double> t2_seed = solve_localized_mp2_amplitudes(
      n_act, n_vir, g_pao, u_loc, !localized_occupied, eps_act, eps_vir, plan);

  // Pair densities D_p(t2_seed) and independent smooth MP2-PNO & CC-PNO spectral projectors.
  // Allocate per-pair dense matrices only when the corresponding filter or consumer is enabled;
  // inactive projectors share a single [n_vir, n_vir] identity matrix (#3621).
  const bool cc_pno_needed = options.include_ccsd && options.enable_pno_filter;
  const bool need_pair_dens =
      options.enable_mp2_pno || options.enable_pno_filter ||
      (options.include_ccsd && options.triples_model != SmoothTriplesModel::None);
  const bool need_pno_eigs = options.enable_mp2_pno || options.enable_pno_filter;
  const bool w_lo_active = options.enable_pao_domain || options.enable_mp2_pno;
  const bool w_cc_active =
      options.include_ccsd && (options.enable_pao_domain || options.enable_pno_filter);
  std::vector<double> id_vv(vv, 0.0);
  for (std::size_t a = 0; a < n_vir; ++a) id_vv[a * n_vir + a] = 1.0;
  std::vector<std::vector<double>> pair_dens_p(
      need_pair_dens ? n_pairs : 0,
      need_pair_dens ? std::vector<double>(vv, 0.0) : std::vector<double>{});
  std::vector<tensor::CpuSymmetricEigenResult> pno_eigs(need_pno_eigs ? n_pairs : 0);
  std::vector<std::vector<double>> p_mp2(
      options.enable_mp2_pno ? n_pairs : 0,
      options.enable_mp2_pno ? std::vector<double>(vv, 0.0) : std::vector<double>{});
  std::vector<std::vector<double>> p_cc(
      cc_pno_needed ? n_pairs : 0,
      cc_pno_needed ? std::vector<double>(vv, 0.0) : std::vector<double>{});
  std::vector<std::vector<double>> w_lo(w_lo_active ? n_pairs : 0);
  std::vector<std::vector<double>> w_cc(w_cc_active ? n_pairs : 0);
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
      } else if (!cc_pno_needed) {
        // MP2-only diagnostic: compute scalar PNO rank without allocating or multiplying p_cc/w_cc.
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
      if (w_cc_active) {
        w_cc[pid] = compose_sym_f_p_f(options.enable_pao_domain ? f_pao[pid] : id_vv,
                                      cc_pno_needed ? p_cc[pid] : id_vv, options.enable_pao_domain,
                                      cc_pno_needed);
      }
    }
  }

  const bool lo_vir_active = w_lo_active;
  const bool cc_vir_active = w_cc_active;
  const std::vector<double> g_mp2 = apply_pair_sym_proj(w_lo, g_full, lo_vir_active);
  const std::vector<double> t2_mp2_ord =
      options.enable_mp2_pno
          ? solve_localized_mp2_amplitudes(n_act, n_vir, g_mp2, u_loc, !localized_occupied, eps_act,
                                           eps_vir, plan)
          : t2_seed;

  double mp2_ord_energy = 0.0;
  std::vector<double> e_mp2_occ(n_act, 0.0);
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

  // Build smooth pair- & low-order-virtual-weighted C-coupling:
  //   c_eff_full[i, j] = w_pair[pid] * W_lo[pid] c_sp_raw[i, j] W_lo[pid],
  // and solve exact matched coupled MP2-F12 amplitudes `t2_mp2_f12`.
  std::vector<double> c_eff_full(oo * vv, 0.0);
  if (f12_active) {
    std::vector<double> tmp_vv(vv, 0.0), proj_vv(vv, 0.0);
    for (std::size_t i = 0; i < n_act; ++i) {
      for (std::size_t j = i; j < n_act; ++j) {
        const std::size_t pid = pair_id(i, j);
        const double wp = w_pair[pid];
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
  }

  std::vector<double> rhs_mp2_f12(oo * vv, 0.0);
  for (std::size_t k = 0; k < oo * vv; ++k) rhs_mp2_f12[k] = g_mp2[k] + c_eff_full[k];
  const std::vector<double> t2_mp2_f12 =
      f12_active ? solve_localized_mp2_amplitudes(n_act, n_vir, rhs_mp2_f12, u_loc,
                                                  !localized_occupied, eps_act, eps_vir, plan)
                 : t2_mp2_ord;
  double e_mp2_coupled = mp2_ord_energy;
  if (f12_active) {
    e_mp2_coupled = 0.0;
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
    for (std::size_t i = 0; i < n_act; ++i) e_f12_occ[i] -= e_mp2_occ[i];
  }
  const double local_mp2_f12_energy =
      f12_active ? (e_mp2_coupled + e_f12_uncoupled_total + e_f12_fx_offdiag_total)
                 : mp2_ord_energy;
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
        sp_aot::smooth_spatial_pao_gram_vjp_Inputs gvin{bar_a.data(), u_v_pao.data(),
                                                        w_pao_ao[pid].data()};
        const auto gvout = sp_aot::run_smooth_spatial_pao_gram_vjp_cpu(
            n_obs_ao, n_vir, gvin, sp_arena.data(), sp_arena.size(), &detail::dispatch_smooth_gemm);
        total_work += sp_aot::smooth_spatial_pao_gram_vjp_contraction_work(n_obs_ao, n_vir);
        for (std::size_t k = 0; k < n_obs_ao * n_vir; ++k) bar_u_v[k] += gvout.bar_u_v[k];
        std::vector<double> bar_w_atom(n_atoms, 0.0);
        for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
          bar_w_atom[obs_ao_atoms[mu]] += gvout.bar_w_pao[mu];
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
          std::vector<double>& bar_g_full_out, RotatedCotangentAccum& acc) {
        pullback_pair_sym_proj(w_lo, g_full, bar_g_mp2, lo_vir_active, bar_g_full_out, bar_w_lo);

        std::vector<std::vector<double>> bar_f_pao(n_pairs, std::vector<double>(vv, 0.0));
        std::vector<std::vector<double>> bar_p_mp2(n_pairs, std::vector<double>(vv, 0.0));
        std::vector<std::vector<double>> bar_p_cc(n_pairs, std::vector<double>(vv, 0.0));
        pullback_compose_f_p_f(p_mp2, bar_w_lo, options.enable_pao_domain, options.enable_mp2_pno,
                               bar_f_pao, bar_p_mp2);
        if (!bar_w_cc.empty()) {
          pullback_compose_f_p_f(p_cc, bar_w_cc, options.enable_pao_domain, cc_pno_needed,
                                 bar_f_pao, bar_p_cc);
        }

        // Combine bar_p_mp2, bar_p_cc, and optional bar_pair_dens_extra -> bar_d_p -> bar_t2_seed.
        std::vector<double> bar_t2_seed(oo * vv, 0.0);
        bool any_d = false;
        for (std::size_t i = 0; i < n_act; ++i) {
          for (std::size_t j = i; j < n_act; ++j) {
            const std::size_t pid = pair_id(i, j);
            std::vector<double> bar_d(vv, 0.0);
            bool pair_nz = false;
            if (options.enable_mp2_pno && std::any_of(bar_p_mp2[pid].begin(), bar_p_mp2[pid].end(),
                                                      [](double v) { return v != 0.0; })) {
              const auto bd = detail::frechet_filter_vjp(pno_eigs[pid], bar_p_mp2[pid], n_vir,
                                                         options.mp2_n_lo, options.mp2_n_hi, plan);
              for (std::size_t k = 0; k < vv; ++k) bar_d[k] += bd[k];
              pair_nz = true;
            }
            if (cc_pno_needed && std::any_of(bar_p_cc[pid].begin(), bar_p_cc[pid].end(),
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
          std::vector<double> z_mp2 = solve_localized_mp2_amplitudes(
              n_act, n_vir, bar_t2_seed, u_loc, !localized_occupied, eps_act, eps_vir, plan);
          for (double& v : z_mp2) v = -v;
          std::vector<double> bar_g_pao(oo * vv, 0.0);
          for (std::size_t k = 0; k < oo * vv; ++k) bar_g_pao[k] = -z_mp2[k];
          pullback_pair_sym_proj(f_pao, g_full, bar_g_pao, options.enable_pao_domain,
                                 bar_g_full_out, bar_f_pao);
          for (std::size_t i = 0; i < n_act; ++i) {
            for (std::size_t j = 0; j < n_act; ++j) {
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  const std::size_t idx = (i * n_act + j) * vv + a * n_vir + b;
                  const double zt = z_mp2[idx] * t2_seed[idx];
                  acc.bar_fock_rot[(n_occ_full + a) * n_ri + (n_occ_full + a)] -= zt;
                  acc.bar_fock_rot[(n_occ_full + b) * n_ri + (n_occ_full + b)] -= zt;
                }
              }
              for (std::size_t k = 0; k < n_act; ++k) {
                double dot_ik = 0.0;
                for (std::size_t ab = 0; ab < vv; ++ab) {
                  dot_ik += z_mp2[(i * n_act + j) * vv + ab] * t2_seed[(k * n_act + j) * vv + ab] +
                            z_mp2[(j * n_act + i) * vv + ab] * t2_seed[(j * n_act + k) * vv + ab];
                }
                acc.bar_fock_rot[active_occ[i] * n_ri + active_occ[k]] += dot_ik;
              }
            }
          }
        }
        pullback_pao_projectors(bar_f_pao, acc);
      };

  // Pull back off-diagonal occupied Fock-X coupling via compiler-generated
  // `pair_local_f12_offdiag_fx_vjp` (with per-orbital weight function `fx_weight(i, k, j)`).
  auto pullback_offdiag_fx = [&](const auto& fx_weight_fn, std::vector<double>& bar_w_pair_out,
                                 RotatedCotangentAccum& acc) {
    if (!run_offdiag_fx) return;
    std::vector<std::vector<double>> bar_gem_obs_p(n_pairs,
                                                   std::vector<double>(n_mo_full * n_mo_full, 0.0));
    std::vector<std::vector<double>> bar_gem_oc_p(n_pairs,
                                                  std::vector<double>(n_occ_full * n_cabs, 0.0));
    std::vector<std::vector<double>> bar_gem_co_p(n_pairs,
                                                  std::vector<double>(n_cabs * n_occ_full, 0.0));
    std::vector<std::vector<double>> bar_f2_p(n_pairs,
                                              std::vector<double>(n_occ_full * n_occ_full, 0.0));
    std::vector<bool> pair_touched(n_pairs, false);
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
          bar_f2_p[pid_kj][(k <= j) ? (i_f * n_occ_full + j_f) : (j_f * n_occ_full + i_f)] += bf2_d;
          bar_f2_p[pid_ij][(i <= j) ? (k_f * n_occ_full + j_f) : (j_f * n_occ_full + k_f)] += bf2_d;
          bar_f2_p[pid_kj][(k <= j) ? (j_f * n_occ_full + i_f) : (i_f * n_occ_full + j_f)] += bf2_x;
          bar_f2_p[pid_ij][(i <= j) ? (j_f * n_occ_full + k_f) : (k_f * n_occ_full + j_f)] += bf2_x;
          accum_oriented_bar_gem(k, j, fvout.bar_gem_kj_obs, fvout.bar_gem_kj_oc,
                                 fvout.bar_gem_kj_co, bar_gem_obs_p, bar_gem_oc_p, bar_gem_co_p);
          accum_oriented_bar_gem(i, j, fvout.bar_gem_ij_obs, fvout.bar_gem_ij_oc,
                                 fvout.bar_gem_ij_co, bar_gem_obs_p, bar_gem_oc_p, bar_gem_co_p);
          pair_touched[pid_kj] = true;
          pair_touched[pid_ij] = true;
        }
      }
    }

    const std::vector<double> empty_vec;
    for (std::size_t p = 0; p < n_act; ++p) {
      for (std::size_t q = p; q < n_act; ++q) {
        const std::size_t pid = pair_id(p, q);
        if (!pair_touched[pid]) continue;
        const bool diag = (p == q);
        const auto& blk = pair_blocks[pid];
        const auto& fj = diag ? blk.fit_i : blk.fit_j;
        const auto& rf12_j = diag ? blk.raw_f12_i : blk.raw_f12_j;
        const auto& rf12_sq_j = diag ? blk.raw_f12_sq_i : blk.raw_f12_sq_j;
        std::vector<double> bf_i(n_aux * n_ri, 0.0), bf_j(diag ? 0 : n_aux * n_ri, 0.0);
        std::vector<double> br_f12_i(n_aux * n_ri, 0.0), br_f12_j(diag ? 0 : n_aux * n_ri, 0.0);
        std::vector<double> br_sq_i(n_aux * n_ri, 0.0), br_sq_j(diag ? 0 : n_aux * n_ri, 0.0);
        auto& bfj = diag ? bf_i : bf_j;
        auto& brf12j = diag ? br_f12_i : br_f12_j;
        auto& brsqj = diag ? br_sq_i : br_sq_j;
        pullback_robust_df_pair_matrix_local(n_aux, n_ri, n_mo_full, 0, n_mo_full, 0,
                                             bar_gem_obs_p[pid], blk.fit_i, fj, blk.raw_f12_i,
                                             rf12_j, state.metric_f12, bf_i, bfj, br_f12_i, brf12j,
                                             acc.bar_metric_f12, total_work);
        pullback_robust_df_pair_matrix_local(n_aux, n_ri, n_occ_full, 0, n_cabs, n_mo_full,
                                             bar_gem_oc_p[pid], blk.fit_i, fj, blk.raw_f12_i,
                                             rf12_j, state.metric_f12, bf_i, bfj, br_f12_i, brf12j,
                                             acc.bar_metric_f12, total_work);
        pullback_robust_df_pair_matrix_local(n_aux, n_ri, n_cabs, n_mo_full, n_occ_full, 0,
                                             bar_gem_co_p[pid], blk.fit_i, fj, blk.raw_f12_i,
                                             rf12_j, state.metric_f12, bf_i, bfj, br_f12_i, brf12j,
                                             acc.bar_metric_f12, total_work);
        pullback_robust_df_pair_matrix_local(n_aux, n_ri, n_occ_full, 0, n_occ_full, 0,
                                             bar_f2_p[pid], blk.fit_i, fj, blk.raw_f12_sq_i,
                                             rf12_sq_j, state.metric_f12_squared, bf_i, bfj,
                                             br_sq_i, brsqj, acc.bar_metric_f12_sq, total_work);
        pullback_pair_projected_blocks(
            p, q, active_occ[p], active_occ[q], diag, f12_active, n_aux, n_mo_full, n_cabs, n_ri_ao,
            n_atoms, occ_dim_lf, vir_dim_lf, options.fit_gamma, options.fit_lo, options.fit_hi,
            options.cabs_lo, options.cabs_hi, d_atom, aux_atoms, ri_ao_atoms, j_corr, c_cabs, s_ri,
            s_c_cabs, fit_ops[pid], cabs_ops[pid], blk, raw_coul_rot, raw_f12_rot, raw_f12_sq_rot,
            raw_f12_over_rot, raw_comm_rot, bf_i, bf_j, empty_vec, empty_vec, br_f12_i, br_f12_j,
            br_sq_i, br_sq_j, empty_vec, empty_vec, empty_vec, empty_vec, acc, lf12_arena, plan,
            total_work);
      }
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
          std::vector<double>& bar_rhs_out, std::vector<double>& bar_fock_rot_out) {
        accum_weighted_mp2_energy_vjp(std::vector<double>(n_act, scale), rhs_in, t2_sol,
                                      bar_rhs_out, bar_fock_rot_out);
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
                                    n_mo_full, n_obs_ao, n_vir, false);
      std::vector<double> bar_g_mp2_ord(oo * vv, 0.0);
      accum_stationary_mp2_energy_vjp(1.0, g_mp2, t2_mp2_ord, bar_g_mp2_ord, ord_acc.bar_fock_rot);
      std::vector<double> bar_g_ord(oo * vv, 0.0);
      std::vector<std::vector<double>> bar_w_lo_ord(n_pairs, std::vector<double>(vv, 0.0));
      pullback_virtual_domains_and_seed(bar_g_mp2_ord, std::move(bar_w_lo_ord), {}, {}, bar_g_ord,
                                        ord_acc);
      pullback_pair_g_and_c_slices(bar_g_ord, {}, {}, ord_acc);
      const auto ord_cot = finalize_canonical_cotangents(
          ord_acc, state, fock_ri, exchange_ri, b_mo_corr, fit_coul_obs, raw_coul_obs, active_occ,
          n_act, n_atoms, n_ri_ao, obs_ao_atoms, l_act, s_l_act, u_loc, u_full, r_ri,
          localized_occupied, pm_res, plan, cpl_res_max);
      mp2_ord_forces = session.pullback_forces(ord_cot, total_work);
    }

    // 7b. Matched pair-local MP2-F12 force (equals mp2_ord_forces when !f12_active).
    if (!f12_active) {
      local_mp2_f12_forces = mp2_ord_forces;
      mp2_f12_corr_forces.assign(ncoord, 0.0);
    } else {
      RotatedCotangentAccum f12_acc(n_occ_full, n_act, n_atoms, n_ri, n_ri_ao, n_cabs, n_aux,
                                    n_mo_full, n_obs_ao, n_vir, false);
      std::vector<double> bar_rhs_f12(oo * vv, 0.0);
      accum_stationary_mp2_energy_vjp(1.0, rhs_mp2_f12, t2_mp2_f12, bar_rhs_f12,
                                      f12_acc.bar_fock_rot);
      std::vector<std::vector<double>> bar_c_raw_f12(n_pairs, std::vector<double>(vv, 0.0));
      std::vector<double> bar_w_pair_f12(n_pairs, 0.0);
      std::vector<std::vector<double>> bar_w_lo_f12(n_pairs, std::vector<double>(vv, 0.0));
      pullback_c_eff_to_pair_terms(bar_rhs_f12, bar_c_raw_f12, bar_w_pair_f12, bar_w_lo_f12);
      std::vector<double> bar_g_f12(oo * vv, 0.0);
      pullback_virtual_domains_and_seed(bar_rhs_f12, std::move(bar_w_lo_f12), {}, {}, bar_g_f12,
                                        f12_acc);
      pullback_offdiag_fx([](std::size_t, std::size_t, std::size_t) { return 1.0; }, bar_w_pair_f12,
                          f12_acc);
      for (std::size_t i = 0; i < n_act; ++i) {
        for (std::size_t j = i; j < n_act; ++j) {
          const std::size_t pid = pair_id(i, j);
          bar_w_pair_f12[pid] += e_f12_uncoupled_pair[pid];
          accum_bar_w_pair_to_d_atom(i, j, pid, bar_w_pair_f12[pid], f12_acc);
        }
      }
      pullback_pair_g_and_c_slices(bar_g_f12, bar_c_raw_f12, w_pair, f12_acc);
      const auto f12_cot = finalize_canonical_cotangents(
          f12_acc, state, fock_ri, exchange_ri, b_mo_corr, fit_coul_obs, raw_coul_obs, active_occ,
          n_act, n_atoms, n_ri_ao, obs_ao_atoms, l_act, s_l_act, u_loc, u_full, r_ri,
          localized_occupied, pm_res, plan, cpl_res_max);
      local_mp2_f12_forces = session.pullback_forces(f12_cot, total_work);
      mp2_f12_corr_forces.assign(ncoord, 0.0);
      for (std::size_t c = 0; c < ncoord; ++c) {
        mp2_f12_corr_forces[c] = local_mp2_f12_forces[c] - mp2_ord_forces[c];
      }
    }
  }

  // 8. Optional Local CCSD-F12b & exact matched subtraction `E_local_CCSD-F12b -
  // E_matched_local_MP2-F12`, plus optional single-pass local triples / per-orbital (T+).
  const bool f12_cc_active = f12_active && options.enable_f12_ccsd_coupling;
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
  if (options.compute_forces) {
    delta_ccsd_f12b_forces.assign(ncoord, 0.0);
    triples_forces.assign(ncoord, 0.0);
  }

  if (options.include_ccsd) {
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
    if (f12_cc_active) {
      for (std::size_t i = 0; i < n_act; ++i) {
        for (std::size_t j = i; j < n_act; ++j) {
          const std::size_t pid = pair_id(i, j);
          const bool diag = (i == j);
          const auto& blk = pair_blocks[pid];
          const auto& fj = diag ? blk.fit_i : blk.fit_j;
          const auto& rf12_j = diag ? blk.raw_f12_i : blk.raw_f12_j;
          const auto& rf12_ovr_j = diag ? blk.raw_f12_over_i : blk.raw_f12_over_j;
          const std::vector<double> gem_obs =
              run_offdiag_fx ? gem_obs_pair[pid]
                             : build_robust_df_pair_matrix_local(
                                   n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, blk.fit_i, fj,
                                   blk.raw_f12_i, rf12_j, state.metric_f12, total_work);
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
    auto eval_local_ccsd_f12_residual = [&](const std::vector<double>& t1_in,
                                            const std::vector<double>& t2_in, double& e_conv_out,
                                            std::vector<double>& r1_out,
                                            std::vector<double>& r2_out,
                                            std::vector<double>* r1_tot_save = nullptr,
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
      std::vector<double> r1_tot(cout.singles_residual, cout.singles_residual + ov);
      std::vector<double> r2_tot(cout.doubles_residual, cout.doubles_residual + oo * vv);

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
            std::fill(act_sel_n.begin(), act_sel_n.end(), 0.0);
            act_sel_n[j] = 1.0;
            const std::size_t pid = pair_id(i, j);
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
            total_work += lf12::pair_local_f12_res_offdiag_contraction_work(n_aux, n_ri, n_mo_full,
                                                                            c_dim, n_act, n_vir);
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
    auto precondition_step = [&](const std::vector<double>& r1_in, const std::vector<double>& r2_in,
                                 std::vector<double>& dt1_out, std::vector<double>& dt2_out) {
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
        tensor::cpu_gemm('T', 'N', n_act, n_vir, n_act, u_loc.data(), r1_can.data(), dt1_out.data(),
                         1.0, 0.0, plan);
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
          total_work += lf12::pair_local_f12_c_energy_diag_contraction_work(n_aux, n_ri, n_mo_full,
                                                                            c_dim, 1, n_vir);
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
          total_work += lf12::pair_local_f12b_back_coupling_contraction_work(n_aux, n_ri, n_mo_full,
                                                                             c_dim, 1, n_vir);
          e_v_s_couple += 0.5 * bcout.back_coupling[0];

          if (options.compute_forces) {
            lf12::pair_local_f12_c_energy_diag_vjp_Inputs cvin{};
            cvin.bar_energy = &bar_one;
            cvin.c_vv = cein.c_vv;
            cvin.p_vir = cein.p_vir;
            cvin.t2_ij = cein.t2_ij;
            cvin.w_pair = cein.w_pair;
            const auto cvout = lf12::run_pair_local_f12_c_energy_diag_vjp_cpu(
                n_aux, n_ri, n_mo_full, c_dim, 1, n_vir, cvin, lf12_arena.data(), lf12_arena.size(),
                &detail::dispatch_smooth_gemm);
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
                n_aux, n_ri, n_mo_full, c_dim, 1, n_vir, bvin, lf12_arena.data(), lf12_arena.size(),
                &detail::dispatch_smooth_gemm);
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
              n_aux, n_ri, n_mo_full, c_dim, 2, n_vir, obcin, lf12_arena.data(), lf12_arena.size(),
              &detail::dispatch_smooth_gemm);
          total_work += lf12::pair_local_f12b_back_coupling_contraction_work(n_aux, n_ri, n_mo_full,
                                                                             c_dim, 2, n_vir);
          e_v_s_couple += 1.25 * obcout.back_coupling[1] - 0.25 * obcout.back_coupling[2];

          if (options.compute_forces) {
            lf12::pair_local_f12_c_energy_offdiag_vjp_Inputs cvin{};
            cvin.bar_energy = &bar_one;
            cvin.c_vv = cein.c_vv;
            cvin.p_vir = cein.p_vir;
            cvin.t2_ij = cein.t2_ij;
            cvin.w_pair = cein.w_pair;
            const auto cvout = lf12::run_pair_local_f12_c_energy_offdiag_vjp_cpu(
                n_aux, n_ri, n_mo_full, c_dim, 2, n_vir, cvin, lf12_arena.data(), lf12_arena.size(),
                &detail::dispatch_smooth_gemm);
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
                n_aux, n_ri, n_mo_full, c_dim, 2, n_vir, bvin, lf12_arena.data(), lf12_arena.size(),
                &detail::dispatch_smooth_gemm);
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
                                         std::vector<double>& bar_t2_out, bool need_integral_vjp) {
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
              if (!cc_vir_active) {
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
                  tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp1.data(), w_cc_ref(pid).data(),
                                   tmp2.data(), 1.0, 0.0, plan);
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
                acc_io.bar_fock_rot[vir_full[a] * n_ri + vir_full[b]] += out.bar_fvv[a * n_vir + b];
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
              tensor::cpu_gemm('N', 'T', n_aux, oo, vv, b_vv.data(), out.bar_oovv, bar_b_oo.data(),
                               1.0, 1.0, plan);
              tensor::cpu_gemm('N', 'N', n_aux, vv, oo, b_oo.data(), out.bar_oovv, bar_b_vv.data(),
                               1.0, 1.0, plan);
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
        lam_res_out = std::sqrt(rsq / static_cast<double>(std::max<std::size_t>(1, ov + oo * vv)));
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
            const auto& fj = diag ? blk.fit_i : blk.fit_j;
            const auto& rf12_j = diag ? blk.raw_f12_i : blk.raw_f12_j;
            const auto& rf12_ovr_j = diag ? blk.raw_f12_over_i : blk.raw_f12_over_j;
            const std::vector<double> gem_obs =
                run_offdiag_fx ? gem_obs_pair[pid]
                               : build_robust_df_pair_matrix_local(
                                     n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, blk.fit_i, fj,
                                     blk.raw_f12_i, rf12_j, state.metric_f12, total_work);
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

            std::vector<double> bf_i(n_aux * n_ri, 0.0), bf_j(diag ? 0 : n_aux * n_ri, 0.0);
            std::vector<double> br_f12_i(n_aux * n_ri, 0.0), br_f12_j(diag ? 0 : n_aux * n_ri, 0.0);
            std::vector<double> br_ovr_i(n_aux * n_ri, 0.0), br_ovr_j(diag ? 0 : n_aux * n_ri, 0.0);
            pullback_robust_df_pair_matrix_local(
                n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, bar_gem_obs, blk.fit_i, fj, blk.raw_f12_i,
                rf12_j, state.metric_f12, bf_i, diag ? bf_i : bf_j, br_f12_i,
                diag ? br_f12_i : br_f12_j, acc_io.bar_metric_f12, total_work);
            pullback_robust_df_pair_matrix_local(
                n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, bar_fg_obs, blk.fit_i, fj,
                blk.raw_f12_over_i, rf12_ovr_j, state.metric_f12_over_coulomb, bf_i,
                diag ? bf_i : bf_j, br_ovr_i, diag ? br_ovr_i : br_ovr_j, acc_io.bar_metric_f12_ovr,
                total_work);

            const std::vector<double> empty_vec;
            pullback_pair_projected_blocks(
                i, j, active_occ[i], active_occ[j], diag, f12_active, n_aux, n_mo_full, n_cabs,
                n_ri_ao, n_atoms, occ_dim_lf, vir_dim_lf, options.fit_gamma, options.fit_lo,
                options.fit_hi, options.cabs_lo, options.cabs_hi, d_atom, aux_atoms, ri_ao_atoms,
                j_corr, c_cabs, s_ri, s_c_cabs, fit_ops[pid], cabs_ops[pid], blk, raw_coul_rot,
                raw_f12_rot, raw_f12_sq_rot, raw_f12_over_rot, raw_comm_rot, bf_i, bf_j, empty_vec,
                empty_vec, br_f12_i, br_f12_j, empty_vec, empty_vec, br_ovr_i, br_ovr_j, empty_vec,
                empty_vec, acc_io, lf12_arena, plan, total_work);
          }
        }
      }
    };

    // 8f-1. Pull back delta_ccsd_f12b_forces.
    if (options.compute_forces) {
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
        const auto rout = core_aot::run_df_rccsd_core_rhs_cpu(
            n_act, n_vir, rin, core_arena.data(), core_arena.size(), &detail::dispatch_smooth_gemm);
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

      solve_cc_lambda_and_pullback(grad_t1, grad_t2, /*bar_e_conv=*/1.0, bar_g_mp2_cc, bar_c_raw_cc,
                                   bar_v_vv_cc, bar_v_vo_cc, bar_v_ov_cc, bar_w_pair_cc,
                                   bar_w_lo_cc, bar_w_cc_cc, cc_acc, lam_iters, lam_res_norm);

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

      const auto cc_cot = finalize_canonical_cotangents(
          cc_acc, state, fock_ri, exchange_ri, b_mo_corr, fit_coul_obs, raw_coul_obs, active_occ,
          n_act, n_atoms, n_ri_ao, obs_ao_atoms, l_act, s_l_act, u_loc, u_full, r_ri,
          localized_occupied, pm_res, plan, cpl_res_max);
      delta_ccsd_f12b_forces = session.pullback_forces(cc_cot, total_work);
    }

    // 8g. Single-pass local perturbative triples / per-orbital Kállay (T+) on the same session
    //     (#3621 §3a): supports separate df_jk_aux_system and both TPlusF12CoupledAmplitudes and
    //     TPlusConventionalAmplitudes without any second hybrid slot evaluation.
    if (options.triples_model != SmoothTriplesModel::None) {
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
          const auto& wc = w_cc_ref(pid);
          const double wp = w_pair[pid];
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
        effective_triples_model = f12_cc_active
                                      ? f12::F12EffectiveTriplesModel::TPlusF12CoupledAmplitudes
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

      if (options.compute_forces) {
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
              const double bv = bsrc[i * n_mo_act + (n_act + a)] + bsrc[(n_act + a) * n_mo_act + i];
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
            const auto& wc = w_cc_ref(pid);
            const double wp = w_pair[pid];
            for (std::size_t ab = 0; ab < vv; ++ab) {
              const double bw = tout.bar_w_eff[ij * vv + ab];
              bar_w_cc_t[pid][ab] += wp * bw;
              bar_w_pair_t[pid] += bw * wc[ab];
              bar_pair_dens_t[pid][ab] += tout.bar_d_pair[ij * vv + ab];
            }
          }
        }

        // 2. Relax triples amplitude cotangents (tout.bar_t1, tout.bar_t2) through local CC Lambda.
        std::size_t t_lam_it = 0;
        double t_lam_res = 0.0;
        solve_cc_lambda_and_pullback(tout.bar_t1, tout.bar_t2, /*bar_e_conv=*/0.0, bar_g_mp2_t,
                                     bar_c_raw_t, bar_v_vv_t, bar_v_vo_t, bar_v_ov_t, bar_w_pair_t,
                                     bar_w_lo_t, bar_w_cc_t, tri_acc, t_lam_it, t_lam_res);

        // 3. When (T+) is active, add exact per-orbital MP2 & F12 cotangent pullbacks:
        //    sum_i (mp2_cot[i] * e_mp2_occ[i] + f12_cot[i] * e_f12_occ[i])
        //    = sum_i ((mp2_cot[i] - f12_cot[i]) * e_mp2_occ[i] + f12_cot[i] * e_mp2_coupled_occ[i]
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

        const auto tri_cot = finalize_canonical_cotangents(
            tri_acc, state, fock_ri, exchange_ri, b_mo_corr, fit_coul_obs, raw_coul_obs, active_occ,
            n_act, n_atoms, n_ri_ao, obs_ao_atoms, l_act, s_l_act, u_loc, u_full, r_ri,
            localized_occupied, pm_res, plan, cpl_res_max);
        triples_forces = session.pullback_forces(tri_cot, total_work);
      }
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
  res.mean_pair_weight = sum_w_pair * inv_pairs;
  res.min_pair_weight = min_w_pair;
  res.mean_pao_rank = sum_pao_rank * inv_pairs;
  res.min_pao_rank = min_pao_rank;
  res.mean_local_fit_rank = sum_fit_rank * inv_pairs;
  res.min_local_fit_rank = min_fit_rank;
  res.mean_local_cabs_rank = sum_cabs_rank * inv_pairs;
  res.min_local_cabs_rank = min_cabs_rank;
  res.mean_mp2_pno_rank = sum_mp2_pno_rank * inv_pairs;
  res.min_mp2_pno_rank = min_mp2_pno_rank;
  res.mean_pno_rank = sum_pno_rank * inv_pairs;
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
  res.contraction_work = total_work;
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
  return res;
}

}  // namespace generativeqc::local_cc
